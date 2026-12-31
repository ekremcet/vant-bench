#!/usr/bin/env python3
"""Fetch the model checkpoints into the Hugging Face cache (outside the repository)."""

from __future__ import annotations

from huggingface_hub import snapshot_download

MODELS = {
    # repository: (revision, files)
    "kyutai/stt-1b-en_fr-mlx": ("2b995724eef1e964b7ccb6a762b35a665c4abe0d", None),
    "kyutai/moshika-mlx-q4": ("ce562a51ae571c1a7b70e8230b9af53ecc0bee5b", None),
    "higurashi-ai/Haru-4B": (
        "8d6e83bcd3701a76fc27a764965665da1df7da78", ["config.json", "model.safetensors", "tokenizer.json"],
    ),
    "mlx-community/whisper-small.en-mlx": ("52a88bf6e98b114a210c21bb83e22d6e1505cb73", None),
}


def main() -> None:
    for repo, (revision, files) in MODELS.items():
        path = snapshot_download(repo, revision=revision, allow_patterns=files)
        print(f"{repo}@{revision[:12]} -> {path}")


if __name__ == "__main__":
    main()
