#!/bin/sh
# Create the Python 3.12 environment and fetch the model checkpoints.
# Everything goes to git-ignored places: .venv/, third_party/, the Hugging Face cache.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

uv venv .venv --python 3.12

# The MLX port of the Haru model (haru-speech-mlx) is installed from its repository.
HARU_COMMIT=7fe6b7665f8bf035998f401f8cb779fbe53f2751
if [ ! -d third_party/Haru ]; then
    git clone https://github.com/higurashi-ai/Haru.git third_party/Haru
fi
git -C third_party/Haru checkout -q "$HARU_COMMIT"

# moshi-mlx 0.3.0 pins mlx < 0.27 and huggingface-hub < 0.29; haru-speech-mlx needs
# mlx >= 0.32. The overrides let both run in one environment (verified by the benchmarks).
uv pip install --python .venv/bin/python --override requirements-overrides.txt \
    -e third_party/Haru/haru_mlx -r requirements.txt

.venv/bin/python scripts/download_models.py
