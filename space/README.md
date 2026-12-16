---
title: Ona TurnDesk Live API (Ona-36M)
emoji: 🎙️
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
---

# Ona-36M Live Full-Duplex WebSocket API

Real-time 25 Hz (40 ms) full-duplex turn-taking and continuous volume modulation server running **Ona-36M** (`ona_volume_v3.pt`, `#1` Sesame TurnBench) on CPU.

- `GET /health` — model readiness and available looping agent tracks
- `WS /ws` — streams 40 ms `int16` PCM mic audio (16 kHz) and returns real-time `agent_start`, continuous `gain_db` modulation, and `agent_yield` events.

Weights are loaded at startup from private repo `ONA_WEIGHTS_REPO` via `HF_TOKEN` secret (or `ONA_36M_CKPT` locally).
