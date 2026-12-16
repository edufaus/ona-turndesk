"""Deploy Ona-36M live full-duplex WebSocket API to a free Hugging Face CPU Space,
keeping model weights in a separate PRIVATE model repo.

Usage:
  HF_TOKEN=... .venv-infer/bin/python scripts/deploy_hf_space.py
  # or reads /tmp/.hf_deploy_token automatically
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "space"
CKPT = Path("/Users/eduardfausgil/.t3faus/scratch/2026-11-18-can-you-look-for-how-731dfbac/saved_checkpoints/ona-36m/ona_volume_v3.pt")

WEIGHTS_REPO = "Eduard-Faus/ona-turndesk-weights"
SPACE_REPO = "Eduard-Faus/ona-turndesk-api"


def get_token() -> str:
    t = os.environ.get("HF_TOKEN", "").strip()
    if t:
        return t
    p = Path("/tmp/.hf_deploy_token")
    if p.exists():
        return p.read_text().strip()
    raise RuntimeError("No HF_TOKEN env var or /tmp/.hf_deploy_token file found.")


def main():
    token = get_token()
    api = HfApi(token=token)
    who = api.whoami()
    print(f"[hf] Authenticated as: {who.get('name')}", flush=True)

    # 1. Create PRIVATE model repo & upload ona_volume_v3.pt
    api.create_repo(repo_id=WEIGHTS_REPO, repo_type="model", private=True, exist_ok=True)
    print(f"[hf] Uploading {CKPT.name} ({CKPT.stat().st_size / 1e6:.1f} MB) to PRIVATE repo {WEIGHTS_REPO}...", flush=True)
    api.upload_file(
        path_or_fileobj=str(CKPT),
        path_in_repo="ona_volume_v3.pt",
        repo_id=WEIGHTS_REPO,
        repo_type="model",
        commit_message="Upload Ona-36M checkpoint for private Space inference",
    )
    print(f"[hf] Private weights uploaded to {WEIGHTS_REPO}", flush=True)

    # 2. Create PUBLIC free CPU Docker Space
    api.create_repo(
        repo_id=SPACE_REPO,
        repo_type="space",
        space_sdk="docker",
        private=False,
        exist_ok=True,
    )
    # Add HF_TOKEN secret + env vars so Space reads private weights securely
    api.add_space_secret(repo_id=SPACE_REPO, key="HF_TOKEN", value=token)
    api.add_space_variable(repo_id=SPACE_REPO, key="ONA_WEIGHTS_REPO", value=WEIGHTS_REPO)
    api.add_space_variable(repo_id=SPACE_REPO, key="ONA_WEIGHTS_FILE", value="ona_volume_v3.pt")
    print(f"[hf] Configured secrets & variables on {SPACE_REPO}", flush=True)

    # 3. Upload space/ directory (excluding __pycache__)
    api.upload_folder(
        folder_path=str(SPACE_DIR),
        repo_id=SPACE_REPO,
        repo_type="space",
        ignore_patterns=["__pycache__", "*.pyc", ".DS_Store"],
        commit_message="Deploy Ona-36M 25 Hz full-duplex WebSocket server",
    )
    print(f"[hf] Space pushed! Building at https://huggingface.co/spaces/{SPACE_REPO}", flush=True)
    print(f"[hf] Direct endpoint: https://eduard-faus-ona-turndesk-api.hf.space/health", flush=True)


if __name__ == "__main__":
    main()
