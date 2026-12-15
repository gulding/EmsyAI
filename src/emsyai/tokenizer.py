import re
import json
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

# Simple regex used by legacy pure-Python BPE (V2/V3/V4)
TOKEN_PATTERN = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z_]+| ?[0-9]+| ?[^\sA-Za-z0-9_]+|\s+(?!\S)|\s+""")

# Exact Qwen2 / Qwen3 pre-tokenization pattern (matches llama.cpp tokenizer.ggml.pre = "qwen2")
QWEN2_PRETOKENIZER_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

DEFAULT_V5_SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<think>",
    "</think>",
]


def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    """Standard GPT-2 bijection between raw byte values 0..255 and printable unicode chars."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class BPETokenizer:
    """
    Byte-level BPE tokenizer supporting two backends:
      - 'python': educational from-scratch pure-Python BPE (V2/V3/V4 legacy JSON format)
      - 'hf_rust': fast Rust `tokenizers` ByteLevel BPE (V5 JSON format, 1-to-1 GGUF gpt2 compatible)
    """

    def __init__(self, vocab_size: int = 8000):
        self.vocab_size = vocab_size
        self.backend = "python"
        self.merges: Dict[Tuple[int, int], int] = {}
        self.vocab: Dict[int, bytes] = {}
        self._hf_tokenizer = None
        self._hf_raw_tokenizer = None
        self._hf_json_path: Optional[str] = None

        # Special tokens for pure-Python mode (start at 256 to avoid colliding with raw bytes 0-255)
        self.special_tokens: Dict[str, int] = {
            "<|pad|>": 256,
            "<|bos|>": 257,
            "<|eos|>": 258,
            "<|unk|>": 259,
            "<think>": 260,
            "</think>": 261,
        }
        self.inverse_special_tokens: Dict[int, str] = {v: k for k, v in self.special_tokens.items()}

        # Initialize vocab with 256 byte values (IDs 0 to 255)
        self._init_byte_vocab()

    @property
    def pad_token_id(self) -> int:
        return self.special_tokens["<|pad|>"]

    @property
    def bos_token_id(self) -> int:
        return self.special_tokens["<|bos|>"]

    @property
    def eos_token_id(self) -> int:
        return self.special_tokens["<|eos|>"]

    @property
    def unk_token_id(self) -> int:
        return self.special_tokens["<|unk|>"]

    def _init_byte_vocab(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.next_id = 256 + len(self.special_tokens)

    def train(self, text: str):
        """Train the from-scratch pure-Python BPE tokenizer on a string of text."""
        self.backend = "python"
        self._hf_tokenizer = None
        self._hf_raw_tokenizer = None

        print("Splitting text into words...")
        words = TOKEN_PATTERN.findall(text)

        word_counts = defaultdict(int)
        for word in words:
            word_counts[word] += 1

        splits = {tuple(word.encode("utf-8")): count for word, count in word_counts.items()}
        num_merges = self.vocab_size - 256 - len(self.special_tokens)

        print(f"Starting pure-Python BPE training for {num_merges} merges...")
        for i in range(num_merges):
            pair_counts = defaultdict(int)
            for split, count in splits.items():
                if len(split) < 2:
                    continue
                for j in range(len(split) - 1):
                    pair = (split[j], split[j + 1])
                    pair_counts[pair] += count

            if not pair_counts:
                break

            best_pair = max(pair_counts, key=pair_counts.get)

            new_id = self.next_id
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.next_id += 1

            new_splits = {}
            for split, count in splits.items():
                if len(split) < 2:
                    new_splits[split] = count
                    continue

                new_split = []
                j = 0
                while j < len(split):
                    if j < len(split) - 1 and (split[j], split[j + 1]) == best_pair:
                        new_split.append(new_id)
                        j += 2
                    else:
                        new_split.append(split[j])
                        j += 1
                new_splits[tuple(new_split)] = count

            splits = new_splits

            if (i + 1) % 500 == 0:
                print(f"Merge {i + 1}/{num_merges}: {best_pair} -> {new_id} (count: {pair_counts[best_pair]})")

        print("Training complete.")

    def train_fast(
        self,
        text_iterator: Iterable[str],
        vocab_size: Optional[int] = None,
        min_frequency: int = 2,
        special_tokens: Optional[List[str]] = None,
    ):
        """
        Train a high-throughput Rust ByteLevel BPE tokenizer using HuggingFace `tokenizers`.
        Uses the Qwen2/Qwen3 pre-tokenization regex + ByteLevel alphabet so it maps 1-to-1
        to GGUF `tokenizer.ggml.model = "gpt2"` and `tokenizer.ggml.pre = "qwen2"`.
        """
        from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

        target_vocab = vocab_size or self.vocab_size
        specials = list(special_tokens) if special_tokens is not None else list(DEFAULT_V5_SPECIAL_TOKENS)

        hf_tok = Tokenizer(models.BPE())
        hf_tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(pattern=Regex(QWEN2_PRETOKENIZER_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ])
        hf_tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=target_vocab,
            min_frequency=min_frequency,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=specials,
            show_progress=True,
        )
        hf_tok.train_from_iterator(text_iterator, trainer=trainer)
        self._bind_hf_tokenizer(hf_tok)

    def _bind_hf_tokenizer(self, hf_tok):
        from tokenizers import Tokenizer

        self.backend = "hf_rust"
        self._hf_tokenizer = hf_tok

        # Build a twin instance without `added_tokens` so raw pretraining text containing
        # literal strings like "<|eos|>" or "<think>" is encoded as normal subwords unless
        # explicitly enabled via `allowed_special`.
        tok_json = json.loads(hf_tok.to_str())
        raw_json = dict(tok_json)
        raw_json["added_tokens"] = []
        self._hf_raw_tokenizer = Tokenizer.from_str(json.dumps(raw_json))

        self.vocab_size = hf_tok.get_vocab_size()
        self.special_tokens = {}
        for entry in tok_json.get("added_tokens", []):
            if entry.get("special", False):
                self.special_tokens[entry["content"]] = int(entry["id"])
        self.inverse_special_tokens = {v: k for k, v in self.special_tokens.items()}
        self.merges = {}
        self.vocab = {}

    def encode(self, text: str, allowed_special: Optional[set] = None) -> List[int]:
        """Convert string to token IDs, optionally recognizing `allowed_special` tokens."""
        if not text:
            return []

        if allowed_special is None:
            allowed_special = set()

        if self.backend == "hf_rust":
            if not allowed_special:
                return self._hf_raw_tokenizer.encode(text, add_special_tokens=False).ids

            valid_special = [s for s in allowed_special if s in self.special_tokens]
            if not valid_special:
                return self._hf_raw_tokenizer.encode(text, add_special_tokens=False).ids

            if set(valid_special) == set(self.special_tokens.keys()):
                return self._hf_tokenizer.encode(text, add_special_tokens=False).ids

            # Handle partial allowed_special sets without accidentally triggering disallowed specials
            special_pattern = re.compile("(" + "|".join(re.escape(s) for s in valid_special) + ")")
            ids: List[int] = []
            for chunk in special_pattern.split(text):
                if not chunk:
                    continue
                if chunk in valid_special:
                    ids.append(self.special_tokens[chunk])
                else:
                    ids.extend(self._hf_raw_tokenizer.encode(chunk, add_special_tokens=False).ids)
            return ids

        # Pure-Python backend
        ids = []
        if allowed_special:
            escaped_special = [re.escape(s) for s in allowed_special if s in self.special_tokens]
            if escaped_special:
                special_pattern = re.compile("(" + "|".join(escaped_special) + ")")
                chunks = special_pattern.split(text)
            else:
                chunks = [text]
        else:
            chunks = [text]

        for chunk in chunks:
            if chunk in allowed_special and chunk in self.special_tokens:
                ids.append(self.special_tokens[chunk])
                continue

            if not chunk:
                continue

            words = TOKEN_PATTERN.findall(chunk)
            for word in words:
                split = list(word.encode("utf-8"))
                while len(split) >= 2:
                    min_pair = None
                    min_id = float("inf")
                    for i in range(len(split) - 1):
                        pair = (split[i], split[i + 1])
                        if pair in self.merges and self.merges[pair] < min_id:
                            min_id = self.merges[pair]
                            min_pair = pair

                    if min_pair is None:
                        break

                    new_split = []
                    i = 0
                    while i < len(split):
                        if i < len(split) - 1 and (split[i], split[i + 1]) == min_pair:
                            new_split.append(min_id)
                            i += 2
                        else:
                            new_split.append(split[i])
                            i += 1
                    split = new_split

                ids.extend(split)
        return ids

    def encode_batch(self, texts: List[str], allowed_special: Optional[set] = None) -> List[List[int]]:
        """Batch-encode strings (multi-threaded in Rust when using the `hf_rust` backend)."""
        if self.backend == "hf_rust":
            if not allowed_special:
                return [enc.ids for enc in self._hf_raw_tokenizer.encode_batch(texts, add_special_tokens=False)]
            valid_special = {s for s in allowed_special if s in self.special_tokens}
            if valid_special == set(self.special_tokens.keys()):
                return [enc.ids for enc in self._hf_tokenizer.encode_batch(texts, add_special_tokens=False)]
        return [self.encode(t, allowed_special=allowed_special) for t in texts]

    def decode(self, ids: List[int]) -> str:
        """Convert token IDs back to string."""
        if not ids:
            return ""

        if self.backend == "hf_rust":
            return self._hf_tokenizer.decode(ids, skip_special_tokens=False)

        byte_list = []
        for idx in ids:
            if idx in self.inverse_special_tokens:
                byte_list.extend(self.inverse_special_tokens[idx].encode("utf-8"))
            elif idx in self.vocab:
                byte_list.extend(self.vocab[idx])
            else:
                byte_list.extend(self.inverse_special_tokens[self.special_tokens["<|unk|>"]].encode("utf-8"))

        return bytes(byte_list).decode("utf-8", errors="replace")

    def save(self, path: str):
        """Save tokenizer to disk in its native backend format."""
        if self.backend == "hf_rust":
            self._hf_tokenizer.save(path)
            self._hf_json_path = path
            return

        data = {
            "vocab_size": self.vocab_size,
            "merges": {f"{k[0]},{k[1]}": v for k, v in self.merges.items()},
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, path: str):
        """Load tokenizer from disk, auto-detecting Rust `tokenizers` JSON vs legacy Python BPE JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "model" in data and "version" in data:
            from tokenizers import Tokenizer

            hf_tok = Tokenizer.from_file(path)
            self._bind_hf_tokenizer(hf_tok)
            self._hf_json_path = path
            return

        self.backend = "python"
        self._hf_tokenizer = None
        self._hf_raw_tokenizer = None

        self.vocab_size = data["vocab_size"]
        self.special_tokens = data["special_tokens"]
        self.inverse_special_tokens = {v: k for k, v in self.special_tokens.items()}

        self.merges = {}
        for k_str, v in data["merges"].items():
            p1, p2 = k_str.split(",")
            self.merges[(int(p1), int(p2))] = int(v)

        self._init_byte_vocab()
        sorted_merges = sorted(self.merges.items(), key=lambda x: x[1])
        for pair, new_id in sorted_merges:
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            self.next_id = max(self.next_id, new_id + 1)

    def get_gguf_bpe_data(self) -> Tuple[List[str], List[str], List[int], str]:
        """
        Export vocabulary, ordered BPE merges, GGUF token types, and llama.cpp pre-tokenizer name
        for exact `tokenizer.ggml.model = "gpt2"` GGUF serialization.

        Token types follow gguf.TokenType:
          1 = NORMAL, 3 = CONTROL (special), 5 = UNUSED
        """
        if self.backend == "hf_rust":
            tok_json = json.loads(self._hf_tokenizer.to_str())
            vocab_map: Dict[str, int] = tok_json["model"]["vocab"]
            id_to_token: Dict[int, str] = {int(idx): tok for tok, idx in vocab_map.items()}
            for entry in tok_json.get("added_tokens", []):
                id_to_token[int(entry["id"])] = entry["content"]

            tokens: List[str] = []
            token_types: List[int] = []
            for idx in range(self.vocab_size):
                if idx in id_to_token:
                    tokens.append(id_to_token[idx])
                    token_types.append(3 if idx in self.inverse_special_tokens else 1)
                else:
                    tokens.append(f"<|unused_{idx}|>")
                    token_types.append(5)

            raw_merges = tok_json["model"].get("merges", [])
            merges: List[str] = []
            for m in raw_merges:
                if isinstance(m, str):
                    merges.append(m)
                elif isinstance(m, (list, tuple)) and len(m) == 2:
                    merges.append(f"{m[0]} {m[1]}")
                else:
                    raise ValueError(f"Unsupported merge format: {m!r}")

            return tokens, merges, token_types, "qwen2"

        # Legacy pure-Python backend: convert raw bytes to GPT-2 byte-level unicode strings
        b2u = _gpt2_bytes_to_unicode()

        def bytes_to_gpt2_str(b: bytes) -> str:
            return "".join(b2u[byte] for byte in b)

        tokens = []
        token_types = []
        id_to_gpt2: Dict[int, str] = {}

        for idx in range(self.vocab_size):
            if idx in self.inverse_special_tokens:
                s = self.inverse_special_tokens[idx]
                tokens.append(s)
                token_types.append(3)
                id_to_gpt2[idx] = s
            elif idx in self.vocab:
                s = bytes_to_gpt2_str(self.vocab[idx])
                tokens.append(s)
                token_types.append(1)
                id_to_gpt2[idx] = s
            else:
                s = f"<|unused_{idx}|>"
                tokens.append(s)
                token_types.append(5)
                id_to_gpt2[idx] = s

        sorted_merges = sorted(self.merges.items(), key=lambda x: x[1])
        merges = [f"{id_to_gpt2[p0]} {id_to_gpt2[p1]}" for (p0, p1), _ in sorted_merges]
        return tokens, merges, token_types, "gpt-2"
