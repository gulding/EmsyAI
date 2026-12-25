<#
.SYNOPSIS
  Build and launch EmsyAI V5 inside a Linux CUDA 12.4 + PyTorch 2.6 + Triton Docker container
  (via Docker Desktop + WSL2) to unlock `torch.compile` and block-sparse `flex_attention`.

.EXAMPLE
  # Stage 1 (V5 213M, WSD stable/full, compiled FlexAttention, T=1024 B=6):
  .\scripts\run_docker_train.ps1 --config v5 --seq-len 1024 --micro-batch-size 6 --grad-accum 22 --max-steps 14800

  # Stage 1 (V5-Compact ~138M, ~1.7x faster, higher tokens/param):
  .\scripts\run_docker_train.ps1 --config v5_compact --seq-len 1024 --micro-batch-size 8 --grad-accum 16 --max-steps 26000

  # Stage 2 (WSD decay cooldown + 4096 context extension on annealing shards):
  .\scripts\run_docker_train.ps1 --resume --reset-loader --phase decay --data-dir dataset/v5_anneal --seq-len 4096 --micro-batch-size 1 --grad-accum 32 --max-steps 16800
#>
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$TrainArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ImageName = "emsyai-train:cu124"

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Error "Docker CLI not found. Start Docker Desktop (WSL2 backend) and retry."
}

$exists = docker images -q $ImageName
if (-not $exists) {
    Write-Host "Building $ImageName from Dockerfile.train (one-time setup)..."
    docker build -f "$RepoRoot\Dockerfile.train" -t $ImageName "$RepoRoot"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$cmdArgs = @("python", "src/emsyai/training/train_v5.py", "--compile", "--attn-backend", "flex")
if ($TrainArgs) {
    $cmdArgs += $TrainArgs
}

Write-Host "Launching container ($ImageName) with RTX GPU + Triton..."
docker run --rm -it --gpus all --ipc=host `
    -v "${RepoRoot}:/workspace" `
    -w /workspace `
    $ImageName @cmdArgs
