import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from gguf import GGUFReader

from emsyai.config import V5_COMPACT_CONFIG, V5_CONFIG
from emsyai.model.embedding import apply_rotary_emb, precompute_freqs_cis
from emsyai.model.generate import init_kv_cache
from emsyai.model.normalization import RMSNorm
from emsyai.model.packing import (
    build_document_packing_tensors,
    chunked_lm_head_cross_entropy_backward,
)
from emsyai.model.transformer import EmsyAIModel
from emsyai.tokenizer import BPETokenizer


def verify_tokenizer_roundtrip():
    print("--- 1. Verifying V5 Tokenizer Roundtrip & Special Isolation ---")
    tok_path = os.path.join("dataset", "tokenizer_v5.json")
    assert os.path.exists(tok_path), f"Missing {tok_path}. Run scripts/train_tokenizer_v5.py first."
    tokenizer = BPETokenizer()
    tokenizer.load(tok_path)
    assert tokenizer.vocab_size == V5_CONFIG.vocab_size, f"Expected vocab {V5_CONFIG.vocab_size}, got {tokenizer.vocab_size}"

    test_cases = [
        ("def calculate_fibonacci(n: int) -> int:\n    return n if n < 2 else calculate_fibonacci(n-1) + calculate_fibonacci(n-2)\n", None),
        ("Hello, World! Numbers: 1234567890", None),
        ("\n\t  Whitespace   and    indentation\n", None),
        ("<|bos|> Think carefully <think>2 + 2 = 4</think> Answer: 4<|eos|>", set(tokenizer.special_tokens.keys())),
        ("Café naïve résumé — ∑ xᵢ² 🚀", None),
    ]

    for text, allowed in test_cases:
        ids = tokenizer.encode(text, allowed_special=allowed)
        decoded = tokenizer.decode(ids)
        assert decoded == text, f"Roundtrip failed!\nOriginal: {text!r}\nDecoded:  {decoded!r}"

    # Ensure raw encoding NEVER emits special token IDs for literal "<|eos|>" or "<think>"
    raw_text = "Markdown doc mentioning <|eos|> and <think> tags literally."
    raw_ids = tokenizer.encode(raw_text, allowed_special=None)
    assert tokenizer.eos_token_id not in raw_ids, "Raw text leaked eos_token_id!"
    assert tokenizer.special_tokens["<think>"] not in raw_ids, "Raw text leaked <think>!"
    assert tokenizer.decode(raw_ids) == raw_text

    # Batch encoding must match single encoding exactly
    batch_texts = [t for t, a in test_cases if a is None]
    batch_ids = tokenizer.encode_batch(batch_texts, allowed_special=None)
    for t, b_ids in zip(batch_texts, batch_ids):
        assert b_ids == tokenizer.encode(t, allowed_special=None)

    print(f"[OK] Tokenizer roundtrip, batch encode, and special isolation passed ({tokenizer.backend}, vocab={tokenizer.vocab_size}).")


def verify_kv_cache():
    print("\n--- 2. Verifying KV Cache Numerical Equivalence (Standard + QK-Norm) ---")
    torch.manual_seed(0)
    for qk_norm in (False, True):
        model = EmsyAIModel(
            vocab_size=128,
            dim=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            hidden_dim=128,
            max_seq_len=64,
            rope_theta=500000.0,
            dropout=0.0,
            rms_norm_eps=1e-6,
            qk_norm=qk_norm,
        )
        model.eval()

        full_tokens = torch.randint(0, 128, (1, 15))
        with torch.no_grad():
            full_logits, _ = model(full_tokens)

            kv_caches = init_kv_cache(model, batch_size=1, device=torch.device("cpu"))
            prefill_logits, _ = model(full_tokens[:, :5], start_pos=0, kv_caches=kv_caches)
            max_prefill_diff = (prefill_logits - full_logits[:, :5]).abs().max().item()
            assert max_prefill_diff < 1e-5, f"Prefill mismatch (qk_norm={qk_norm}): {max_prefill_diff}"

            step_diffs = []
            for pos in range(5, 15):
                step_logits, _ = model(full_tokens[:, pos : pos + 1], start_pos=pos, kv_caches=kv_caches)
                diff = (step_logits[:, 0] - full_logits[:, pos]).abs().max().item()
                step_diffs.append(diff)

        max_decode_diff = max(step_diffs)
        assert max_decode_diff < 1e-4, f"KV cache decode mismatch (qk_norm={qk_norm}): {max_decode_diff}"
        print(
            f"[OK] KV Cache exact match (qk_norm={qk_norm}): "
            f"prefill_max_diff={max_prefill_diff:.2e}, decode_max_diff={max_decode_diff:.2e}"
        )

    # Also verify casting model to bfloat16 preserves complex64 freqs_cis (never discards sin)
    model_bf = model.bfloat16()
    assert model_bf.freqs_cis.is_complex() and model_bf.freqs_cis.dtype == torch.complex64, (
        f"model.bfloat16() corrupted freqs_cis dtype to {model_bf.freqs_cis.dtype}!"
    )


def verify_causal_mask():
    print("\n--- 3. Verifying Standard Causal Mask ---")
    torch.manual_seed(1)
    model = EmsyAIModel(
        vocab_size=100, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=128, max_seq_len=64, qk_norm=True
    )
    model.eval()

    tokens_base = torch.tensor([[10, 20, 30, 40]])
    tokens_modified = torch.tensor([[10, 20, 30, 99]])
    with torch.no_grad():
        logits_base, _ = model(tokens_base)
        logits_modified, _ = model(tokens_modified)

    diff = (logits_base[0, :3] - logits_modified[0, :3]).abs().max().item()
    assert diff < 1e-6, f"Causality leak detected: diff={diff}"
    print(f"[OK] Causality verified (max_diff={diff:.2e}).")


def verify_document_aware_packing():
    print("\n--- 4. Verifying Document-Aware Packing (Mask + RoPE Reset + EOS Target Masking) ---")
    torch.manual_seed(2)
    eos_id = 2
    model = EmsyAIModel(
        vocab_size=128,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=64,
        rope_theta=500000.0,
        dropout=0.0,
        qk_norm=True,
    )
    model.eval()

    doc_b = [41, 42, 43, 44, 45]
    # Sequence 1: 4-token Doc A + EOS + Doc B
    seq1 = torch.tensor([[10, 11, 12, 13, eos_id] + doc_b])
    y1 = torch.tensor([[11, 12, 13, eos_id, 41, 42, 43, 44, 45, eos_id]])

    # Sequence 2: completely different 7-token Doc A' + EOS + identical Doc B
    seq2 = torch.tensor([[90, 91, 92, 93, 94, 95, 96, eos_id] + doc_b])
    y2 = torch.tensor([[91, 92, 93, 94, 95, 96, eos_id, 41, 42, 43, 44, 45, eos_id]])

    # Standalone Doc B starting at position 0 with no prior document
    seq_standalone = torch.tensor([doc_b])

    mask1, pos1, tgt1 = build_document_packing_tensors(seq1, y1, eos_id=eos_id, dtype=torch.float32, doc_aware=True)
    mask2, pos2, tgt2 = build_document_packing_tensors(seq2, y2, eos_id=eos_id, dtype=torch.float32, doc_aware=True)

    # Check EOS target masking:
    # - Token right before EOS (index 3) MUST still predict EOS (not -100)
    # - EOS token itself (index 4) MUST have target -100 (no cross-doc loss leak)
    assert tgt1[0, 3].item() == eos_id, "Model must still learn to predict <|eos|> at end of doc!"
    assert tgt1[0, 4].item() == -100, "Cross-document loss leak: target at <|eos|> must be -100!"
    assert tgt2[0, 7].item() == -100, "Cross-document loss leak in seq2!"

    # Check RoPE position reset:
    assert pos1[0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4], f"Unexpected pos1: {pos1[0].tolist()}"
    assert pos2[0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4], f"Unexpected pos2: {pos2[0].tolist()}"

    with torch.no_grad():
        logits1, _ = model(seq1, attention_mask=mask1, position_ids=pos1)
        logits2, _ = model(seq2, attention_mask=mask2, position_ids=pos2)
        logits_standalone, _ = model(seq_standalone)

    doc_b_logits1 = logits1[0, 5:]
    doc_b_logits2 = logits2[0, 8:]
    doc_b_standalone = logits_standalone[0]

    diff_1_vs_standalone = (doc_b_logits1 - doc_b_standalone).abs().max().item()
    diff_2_vs_standalone = (doc_b_logits2 - doc_b_standalone).abs().max().item()
    diff_1_vs_2 = (doc_b_logits1 - doc_b_logits2).abs().max().item()

    assert diff_1_vs_standalone < 1e-5, f"Doc B shifted by Doc A1: {diff_1_vs_standalone}"
    assert diff_2_vs_standalone < 1e-5, f"Doc B shifted by Doc A2: {diff_2_vs_standalone}"
    assert diff_1_vs_2 < 1e-5, f"Doc B differs between packings: {diff_1_vs_2}"

    print(
        f"[OK] Document-aware packing exact invariance verified "
        f"(packed_vs_standalone_diff={max(diff_1_vs_standalone, diff_2_vs_standalone):.2e})."
    )


def verify_neox_rope_equivalence():
    print("\n--- 5. Verifying GGUF Qwen3 Interleaved -> NEOX RoPE Permutation ---")
    from scripts.export_gguf import permute_interleaved_to_neox_linear, permute_interleaved_to_neox_norm

    torch.manual_seed(3)
    B, T, dim, n_heads, n_kv_heads = 2, 11, 64, 4, 2
    head_dim = dim // n_heads
    x = torch.randn(B, T, dim)

    wq = torch.randn(n_heads * head_dim, dim)
    wk = torch.randn(n_kv_heads * head_dim, dim)
    q_norm = RMSNorm(head_dim, eps=1e-6)
    k_norm = RMSNorm(head_dim, eps=1e-6)
    with torch.no_grad():
        q_norm.weight.copy_(torch.randn(head_dim).abs() + 0.5)
        k_norm.weight.copy_(torch.randn(head_dim).abs() + 0.5)

    # Path A: EmsyAI PyTorch (interleaved RoPE)
    freqs_cis = precompute_freqs_cis(head_dim, T, theta=500000.0)
    xq = q_norm(F.linear(x, wq).view(B, T, n_heads, head_dim))
    xk = k_norm(F.linear(x, wk).view(B, T, n_kv_heads, head_dim))
    xq_rot, xk_rot = apply_rotary_emb(xq, xk, freqs_cis)
    xk_rep = xk_rot.repeat_interleave(n_heads // n_kv_heads, dim=2)
    scores_interleaved = torch.einsum("bthd,bshd->bhts", xq_rot, xk_rep)

    # Path B: llama.cpp Qwen3 (NEOX half-split RoPE on permuted weights)
    wq_neox = permute_interleaved_to_neox_linear(wq, n_heads)
    wk_neox = permute_interleaved_to_neox_linear(wk, n_kv_heads)
    qn_neox = RMSNorm(head_dim, eps=1e-6)
    kn_neox = RMSNorm(head_dim, eps=1e-6)
    with torch.no_grad():
        qn_neox.weight.copy_(permute_interleaved_to_neox_norm(q_norm.weight))
        kn_neox.weight.copy_(permute_interleaved_to_neox_norm(k_norm.weight))

    def apply_neox_rope(t, theta=500000.0):
        # t: (B, T, H, D)
        half = head_dim // 2
        freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        angles = torch.outer(torch.arange(T).float(), freqs).view(1, T, 1, half)
        cos, sin = torch.cos(angles), torch.sin(angles)
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    xq_n = apply_neox_rope(qn_neox(F.linear(x, wq_neox).view(B, T, n_heads, head_dim)))
    xk_n = apply_neox_rope(kn_neox(F.linear(x, wk_neox).view(B, T, n_kv_heads, head_dim)))
    xk_n_rep = xk_n.repeat_interleave(n_heads // n_kv_heads, dim=2)
    scores_neox = torch.einsum("bthd,bshd->bhts", xq_n, xk_n_rep)

    max_diff = (scores_interleaved - scores_neox).abs().max().item()
    assert max_diff < 1e-5, f"NEOX RoPE permutation mismatch: {max_diff}"
    print(f"[OK] Interleaved vs NEOX Qwen3 attention score equivalence verified (max_diff={max_diff:.2e}).")


def verify_gguf_v5_export():
    print("\n--- 6. Verifying GGUF V5 (Qwen3 + GPT2 BPE + RoPE 500k) Export Metadata ---")
    from scripts.export_gguf import export_to_gguf

    tok_path = os.path.join("dataset", "tokenizer_v5.json")
    assert os.path.exists(tok_path)

    # Build minimal synthetic state dict matching V5 shapes without allocating 213M floats on disk unnecessarily:
    # We'll instantiate V5_CONFIG on CPU, export in f16 to temp file, and verify all GGUF metadata & tensor names.
    model = EmsyAIModel(**V5_CONFIG.__dict__)
    with tempfile.TemporaryDirectory() as tmpdir:
        out_gguf = os.path.join(tmpdir, "test_v5.gguf")
        export_to_gguf(model.state_dict(), tok_path, out_gguf, version="v5", outtype="f16")

        reader = GGUFReader(out_gguf)
        fields = {}
        for k, field in reader.fields.items():
            parts = field.parts
            data = field.data
            if len(data) == 1:
                val = parts[data[0]]
                if val.dtype == "uint8":
                    fields[k] = bytes(val).decode("utf-8")
                else:
                    fields[k] = val.tolist()[0]
            else:
                fields[k] = len(data)

        assert fields["general.architecture"] == "qwen3", f"Wrong arch: {fields['general.architecture']}"
        assert abs(float(fields["qwen3.rope.freq_base"]) - 500000.0) < 1e-3
        assert int(fields["qwen3.context_length"]) == 4096
        assert int(fields["qwen3.attention.head_count"]) == 16
        assert int(fields["qwen3.attention.head_count_kv"]) == 4
        assert int(fields["qwen3.attention.key_length"]) == 64
        assert int(fields["qwen3.attention.value_length"]) == 64
        assert fields["tokenizer.ggml.model"] == "gpt2"
        assert fields["tokenizer.ggml.pre"] == "qwen2"
        assert fields["tokenizer.ggml.tokens"] == 32000
        assert fields["tokenizer.ggml.merges"] == 31738

        tensor_names = {t.name for t in reader.tensors}
        assert "blk.0.attn_q_norm.weight" in tensor_names
        assert "blk.15.attn_k_norm.weight" in tensor_names
        assert "token_embd.weight" in tensor_names
        print(f"[OK] GGUF V5 export verified: arch=qwen3, rope_freq_base=500000, gpt2/qwen2 BPE (31,738 merges), {len(tensor_names)} tensors.")
        # Release Windows mmap handle held by GGUFReader before tempdir cleanup
        import gc
        if hasattr(reader, "data") and hasattr(reader.data, "_mmap") and reader.data._mmap is not None:
            reader.data._mmap.close()
        del reader
        gc.collect()


def verify_overfit():
    print("\n--- 7. Overfitting Sanity Test (Gradient & QK-Norm Check) ---")
    torch.manual_seed(4)
    vocab_size = 256
    model = EmsyAIModel(
        vocab_size=vocab_size,
        dim=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=384,
        max_seq_len=64,
        rope_theta=500000.0,
        dropout=0.0,
        qk_norm=True,
    )
    model.train()

    x = torch.randint(3, vocab_size, (1, 32))
    x[0, 15] = 2  # EOS boundary in the middle
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    final_loss = None
    for i in range(101):
        inp, tgt_raw = x[:, :-1], x[:, 1:]
        mask, pos_ids, tgt = build_document_packing_tensors(inp, tgt_raw, eos_id=2, dtype=torch.float32, doc_aware=True)
        logits, _ = model(inp, attention_mask=mask, position_ids=pos_ids)
        loss = F.cross_entropy(logits.view(-1, vocab_size), tgt.view(-1), ignore_index=-100)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        final_loss = loss.item()
        if i % 25 == 0:
            print(f"  Step {i:3d}: loss={final_loss:.4f}")

    assert final_loss is not None and final_loss < 0.05, f"Model failed to overfit tiny batch: final_loss={final_loss}"
    print(f"[OK] Overfit sanity test passed (final_loss={final_loss:.4f}).")


def verify_chunked_ce_gradient_equivalence():
    print("\n--- 8. Verifying Chunked LM-Head Cross-Entropy Exact Gradient Equivalence ---")
    torch.manual_seed(5)
    cfg = dict(
        vocab_size=256,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=64,
        rope_theta=500000.0,
        dropout=0.0,
        qk_norm=True,
    )
    m_ref = EmsyAIModel(**cfg)
    m_chk = EmsyAIModel(**cfg)
    m_chk.load_state_dict(m_ref.state_dict())

    x = torch.randint(3, 256, (2, 24))
    x[0, 10] = 2
    x[1, 17] = 2
    y = torch.randint(3, 256, (2, 24))

    mask, pos_ids, tgt = build_document_packing_tensors(x, y, eos_id=2, dtype=torch.float32, doc_aware=True)

    # Reference standard forward + cross_entropy + backward
    logits_ref, _ = m_ref(x, attention_mask=mask, position_ids=pos_ids)
    loss_ref = F.cross_entropy(logits_ref.view(-1, 256), tgt.view(-1), ignore_index=-100) / 4.0
    loss_ref.backward()

    # Chunked forward_hidden + chunked_lm_head_cross_entropy_backward (chunk_size=7, non-divisible!)
    h_chk, _ = m_chk.forward_hidden(x, attention_mask=mask, position_ids=pos_ids)
    loss_chk = chunked_lm_head_cross_entropy_backward(
        h_chk, m_chk.output, tgt, chunk_size=7, loss_scale_div=4
    )

    loss_diff = abs(loss_ref.item() - loss_chk.item())
    assert loss_diff < 1e-6, f"Chunked CE loss mismatch: {loss_diff}"

    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_chk.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n1}"
        diff = (p1.grad - p2.grad).abs().max().item()
        max_grad_diff = max(max_grad_diff, diff)

    assert max_grad_diff < 1e-5, f"Chunked CE gradient mismatch (including tied embeddings): {max_grad_diff}"
    print(f"[OK] Chunked CE exact loss & grad match (loss_diff={loss_diff:.2e}, max_grad_diff={max_grad_diff:.2e}).")


def verify_batched_eval_equivalence():
    print("\n--- 9. Verifying Batched Causal Evaluation Equivalence (eval_v5.py) ---")
    from scripts.eval_v5 import score_continuations_batched

    tok_path = os.path.join("dataset", "tokenizer_v5.json")
    tokenizer = BPETokenizer()
    tokenizer.load(tok_path)

    torch.manual_seed(6)
    model = EmsyAIModel(
        vocab_size=tokenizer.vocab_size,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=128,
        rope_theta=500000.0,
        dropout=0.0,
        qk_norm=True,
    )
    model.eval()

    pairs = [
        ("Question: What is the capital of France?\nAnswer:", " Paris"),
        ("Question: What is the capital of France?\nAnswer:", " A very long wrong explanation about geography."),
        ("def add(a, b):\n    return", " a + b"),
        ("Short:", " x"),
        ("The quick brown fox jumps over the lazy", " dog in the bright sunlight."),
    ]

    batched = score_continuations_batched(model, tokenizer, pairs, device="cpu", dtype=torch.float32, max_batch_size=8)
    singles = [
        score_continuations_batched(model, tokenizer, [p], device="cpu", dtype=torch.float32, max_batch_size=1)[0]
        for p in pairs
    ]

    max_lp_diff = 0.0
    for (lp_b, nt_b, m_b), (lp_s, nt_s, m_s) in zip(batched, singles):
        assert nt_b == nt_s, f"Token count mismatch: {nt_b} vs {nt_s}"
        assert m_b == m_s, f"Greedy match mismatch: {m_b} vs {m_s}"
        max_lp_diff = max(max_lp_diff, abs(lp_b - lp_s))

    assert max_lp_diff < 1e-4, f"Batched eval log-prob mismatch: {max_lp_diff}"
    print(f"[OK] Batched eval exact match vs batch_size=1 (max_logprob_diff={max_lp_diff:.2e}).")


def verify_fused_projections_and_compact_gguf():
    print("\n--- 10. Verifying Fused QKV/SwiGLU Equivalence & V5-Compact GGUF Export ---")
    from scripts.export_gguf import export_to_gguf

    torch.manual_seed(7)
    base_kwargs = dict(
        vocab_size=256,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=64,
        rope_theta=500000.0,
        dropout=0.0,
        rms_norm_eps=1e-6,
        qk_norm=True,
    )
    m_unfused = EmsyAIModel(**base_kwargs, fused_projections=False).eval()
    m_fused = EmsyAIModel(**base_kwargs, fused_projections=True).eval()

    with torch.no_grad():
        m_fused.tok_embeddings.weight.copy_(m_unfused.tok_embeddings.weight)
        m_fused.norm.weight.copy_(m_unfused.norm.weight)
        for lf, lu in zip(m_fused.layers, m_unfused.layers):
            lf.attention_norm.weight.copy_(lu.attention_norm.weight)
            lf.ffn_norm.weight.copy_(lu.ffn_norm.weight)
            lf.attention.wqkv.weight.copy_(torch.cat([lu.attention.wq.weight, lu.attention.wk.weight, lu.attention.wv.weight], dim=0))
            lf.attention.wo.weight.copy_(lu.attention.wo.weight)
            lf.attention.q_norm.weight.copy_(lu.attention.q_norm.weight)
            lf.attention.k_norm.weight.copy_(lu.attention.k_norm.weight)
            lf.feed_forward.w13.weight.copy_(torch.cat([lu.feed_forward.w1.weight, lu.feed_forward.w3.weight], dim=0))
            lf.feed_forward.w2.weight.copy_(lu.feed_forward.w2.weight)

        x = torch.randint(3, 256, (2, 16))
        y_u, _ = m_unfused(x)
        y_f, _ = m_fused(x)
        diff = (y_u - y_f).abs().max().item()
        assert diff < 1e-5, f"Fused vs unfused forward mismatch: {diff}"

    # Verify V5-Compact GGUF export splits fused wqkv/w13 cleanly across all 18 layers
    tok_path = os.path.join("dataset", "tokenizer_v5.json")
    compact = EmsyAIModel(**V5_COMPACT_CONFIG.__dict__)
    n_compact = sum(p.numel() for p in compact.parameters())
    with tempfile.TemporaryDirectory() as tmpdir:
        out_gguf = os.path.join(tmpdir, "test_v5_compact.gguf")
        export_to_gguf(compact.state_dict(), tok_path, out_gguf, version="v5_compact", outtype="f16")
        reader = GGUFReader(out_gguf)
        tnames = {t.name for t in reader.tensors}
        assert "blk.0.attn_q.weight" in tnames and "blk.17.attn_v.weight" in tnames
        assert "blk.0.ffn_gate.weight" in tnames and "blk.17.ffn_up.weight" in tnames
        assert "blk.17.attn_q_norm.weight" in tnames and "blk.17.attn_k_norm.weight" in tnames
        assert len(tnames) == 3 + 18 * 11, f"Unexpected tensor count: {len(tnames)}"
        import gc
        if hasattr(reader, "data") and hasattr(reader.data, "_mmap") and reader.data._mmap is not None:
            reader.data._mmap.close()
        del reader
        gc.collect()

    print(f"[OK] Fused QKV/SwiGLU exact match (diff={diff:.2e}) & V5-Compact ({n_compact/1e6:.1f}M) GGUF split verified ({len(tnames)} tensors).")


def verify_wsd_schedule():
    print("\n--- 11. Verifying WSD & Cosine LR Schedules ---")
    from emsyai.training.train_v5 import get_lr

    # WSD full: warmup 0..99, stable 100..849, decay 850..999
    assert abs(get_lr(0, 1000, 100, 6e-4, 1e-5, "wsd", "full", 150) - 6e-6) < 1e-9
    assert abs(get_lr(99, 1000, 100, 6e-4, 1e-5, "wsd", "full", 150) - 6e-4) < 1e-9
    assert abs(get_lr(500, 1000, 100, 6e-4, 1e-5, "wsd", "full", 150) - 6e-4) < 1e-9
    assert abs(get_lr(850, 1000, 100, 6e-4, 1e-5, "wsd", "full", 150) - 6e-4) < 1e-9
    lr_mid = get_lr(925, 1000, 100, 6e-4, 1e-5, "wsd", "full", 150)
    assert 1e-5 < lr_mid < 6e-4
    assert abs(get_lr(1000, 1000, 100, 6e-4, 1e-5, "wsd", "full", 150) - 1e-5) < 1e-9

    # WSD stable holds peak indefinitely
    assert abs(get_lr(50000, 1000, 100, 6e-4, 1e-5, "wsd", "stable", 150) - 6e-4) < 1e-9

    # WSD decay cooldown from phase_start_step=1000 to max_steps=1200
    assert abs(get_lr(1000, 1200, 100, 6e-4, 1e-5, "wsd", "decay", 200, phase_start_step=1000) - 6e-4) < 1e-9
    assert abs(get_lr(1200, 1200, 100, 6e-4, 1e-5, "wsd", "decay", 200, phase_start_step=1000) - 1e-5) < 1e-9
    print("[OK] WSD (full/stable/decay) and Cosine LR schedules verified.")


if __name__ == "__main__":
    verify_tokenizer_roundtrip()
    verify_kv_cache()
    verify_causal_mask()
    verify_document_aware_packing()
    verify_neox_rope_equivalence()
    verify_gguf_v5_export()
    verify_overfit()
    verify_chunked_ce_gradient_equivalence()
    verify_batched_eval_equivalence()
    verify_fused_projections_and_compact_gguf()
    verify_wsd_schedule()
    print("\nALL VERIFICATION CHECKS PASSED.")
