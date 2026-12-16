---
title: Ona TurnDesk Live API
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# Ona TurnDesk Live Inference API

Live FastAPI endpoint running **Ona-Large v6** (`Qwen3-ASR-0.6B` + LoRA, pure self-supervised continuous volume projection, 0 turn labels).

- `GET /health` — status & model readiness
- `POST /score` — accepts an audio recording (`.webm`/`.wav`/`.mp3`) + optional `context` (last agent utterance) and returns `P(turn over)` + the predicted 15-step future loudness trajectory (`+0.2s` to `+3.0s`, in dB).

Weights are loaded at startup from `ONA_WEIGHTS_REPO` (private Hugging Face model repo via `HF_TOKEN` secret) or `ONA_CKPT_PATH` locally.
