# Ona TurnDesk

**TO 301 Optional AI Project — Eduard Faus Gil (Section 001, Fall 2026)**

- **Live prototype:** https://edufaus.github.io/ona-turndesk/
- **Replication package:** https://github.com/edufaus/ona-turndesk

## What it does

Ona TurnDesk applies the TO 301 **predict -> decide -> optimize** framework to voice-AI turn-taking:

1. **Live Demo (`#demo`)**: Plays 5 real human conversations from LiveKit's public `livekit/eot-bench-data` (`CC-BY-4.0`, 4 English + 1 Zero-Shot Spanish) scored causally frame-by-frame by the **#1 Ona-Large ensemble** (`v6` Shared Trio 1.7B LoRA + 1.7B Frozen + 0.6B LoRA blended 50/50 in log-odds with `v4` AudioOnly 1.7B + 0.6B; zero turn labels). Visualizes both `P(turn over)` and Ona's 15-step **Continuous Volume Projection** (`+0.2s .. +3.0s` predicted future loudness in dB for caller & agent). Across all 5 real calls (20 pauses), a naive 700 ms timer cuts callers off **8 times**, while TurnDesk + Ona-Large has **0 cutoffs** (`AUC = 1.0000`). Includes a live voice/upload tester connected to `space/app.py` (with an instant browser fallback meter).
2. **Predict (`#predict`)**: Displays Ona's verified LiveKit `eot-bench` accuracy/latency Pareto curves (71,654 English pause probes, `#1` at `734 ms` @ 5% cutoffs, `0.9916` ROC AUC, `0.9803` Zero-Shot Spanish AUC) alongside a seasonal multiple-regression hourly call-volume forecast (`R² = 0.969`, `MAPE = 11.4%` on held-out week 8) feeding Little's law + safety stock (`309` peak concurrent streams for 60 clinics).
3. **Decide (`#decide`)**: Editable payoff table under uncertainty (EMV, maximax, maximin, minimax regret) that derives the break-even threshold `τ` used in the Live Demo (`τ = 0.83` for the clinic preset) and finds the cost-minimizing operating point on each model's real Pareto curve.
4. **Deploy (`#deploy`)**: Live integer program (branch-and-bound via `javascript-lp-solver`) sizing the multi-tier model fleet to minimize hourly cost subject to GPU capacity, CPU capacity, and a latency SLA, with shadow-price sensitivity.

## Run locally (zero build step)

```bash
cd site && python3 -m http.server 8000
# Open http://localhost:8000
```

## Run the live Ona-Large API locally (or deploy to Hugging Face Spaces)

`space/` contains a self-contained Docker + FastAPI server (`space/app.py`) running real **Ona-Large v6 (0.6B)** on CPU (`~1.7s` per clip) or MPS/CUDA:

```bash
ONA_CKPT_PATH=/path/to/ona_volume_omni_06b_v6.pt uvicorn space.app:app --port 7860
```

The website's "Test your own voice" panel automatically detects `http://127.0.0.1:7860` or a deployed Hugging Face Space endpoint.

## Rebuild data & causal traces

- `scripts/make_data.py` — extracts real LiveKit Pareto curves from `scripts/pareto_curves_source.json`, generates clearly labeled simulated call-volume & pause CSVs, and builds `site/data/data.js`.
- `scripts/infer_ona_large.py` — downloads the 5 CC-BY-4.0 real human calls from `livekit/eot-bench-data` and runs the real 5-model Ona-Large (`v6 + v4`, 1.7B + 0.6B) ensemble causally to produce `site/data/traces_large.js` and `site/audio/real1..5.mp3`.

## Folder guide

- `site/` — static website (`index.html`, `data/`, `audio/`)
- `space/` — FastAPI + Docker bundle for live Ona-Large v6 inference (`app.py`, `Dockerfile`, runtime modules)
- `scripts/` — reproducible data & causal model inference scripts
- `docs/` — verified Ona benchmark documentation (`BENCHMARKS_AND_MODELS.md`)
- `chatlogs/` — redacted AI build & research transcripts
