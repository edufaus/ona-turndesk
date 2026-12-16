# Ona TurnDesk

**TO 301 Optional AI Project — Eduard Faus Gil (Section 001, Fall 2026)**

- **Live prototype:** https://edufaus.github.io/ona-turndesk/
- **Replication package:** https://github.com/edufaus/ona-turndesk

## What it does

Ona TurnDesk applies the TO 301 **predict, then decide** framework to voice-AI turn-taking:

1. **Hear the difference (`#compare`)**: A/B audio comparison on 3 real human calls from LiveKit's public `livekit/eot-bench-data` (`CC-BY-4.0`: subscription support wrap-up, urgent-care triage, and zero-shot Spanish) scored causally by the full 5-model **Ona-Large ensemble** (`v6` Shared Trio `1.7B LoRA + 1.7B Frozen + 0.6B` blended 50/50 in log-odds with `v4` AudioOnly `1.7B + 0.6B`). Clicking **Hear naive 700 ms bot** audibly interrupts the human caller mid-sentence; clicking **Hear Ona-Large** waits cleanly through every hesitation (0 cutoffs) and replies smoothly once the caller finishes.
2. **Test it live with your microphone (`#live`)**: Interactive full-duplex test with WebRTC hardware echo cancellation, looping agent audio (`"Blah blah"` loop or `Clinic` loop), live `"Agent starts speaking"` trigger, real-time volume modulation (`GainNode` ducking), and overlap yielding. Automatically connects to the CPU-friendly **Ona-36M** 25 Hz WebSocket server (`space/app.py`) when running, or falls back cleanly to a lightweight in-browser detector (with explicit disclosure that this live test uses a smaller model than Ona-Large).
3. **Decision engine (`#policy`)**: Clean TO 301 **Module 3** decision-making under uncertainty. Enter your business's cost of cutting a caller off (`C_cut`) vs. 1 second of awkward silence (`C_wait`) to compute the 2×2 payoff table (**EMV**, **Maximin**, **Maximax**, **Minimax Regret**), exact EMV break-even threshold `τ* = C_cut / (C_cut + C_wait)` (linked live to the A/B demo), and the cost-minimizing operating point across **71,654 real LiveKit `eot-bench` pauses**.

## Run locally (zero build step)

```bash
cd site && python3 -m http.server 8000
# Open http://localhost:8000
```

## Run the real Ona-36M 25 Hz WebSocket server locally

```bash
ONA_36M_CKPT=/path/to/ona_volume_v3.pt uvicorn space.app:app --port 7860
```

The live website automatically detects `http://127.0.0.1:7860` when running locally.

## Folder guide

- `site/` — static website (`index.html`, `data/data.js`, `data/traces_large.js`, `audio/`)
- `space/` — self-contained FastAPI + Docker 25 Hz full-duplex WebSocket server for Ona-36M
- `scripts/` — `infer_ona_large.py` (causal 5-model Ona-Large inference on CC-BY-4.0 calls), `make_data.py` (extracts real LiveKit Pareto curves)
- `docs/` — verified Ona benchmark report (`BENCHMARKS_AND_MODELS.md`)
- `chatlogs/` — redacted AI build & research transcripts
