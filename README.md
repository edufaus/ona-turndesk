# Ona TurnDesk

**Live site:** https://edufaus.github.io/ona-turndesk/

TO 301 (Fall 2026) optional AI project. A web prototype that helps companies running AI phone agents decide **when the agent should start talking**, using the course's predict-then-decide framework:

| Stage | What it does | Course link |
|---|---|---|
| Predict | Ona (my self-supervised turn-taking model) outputs P(the caller's turn is over) 25×/s. A seasonal multiple regression forecasts hourly call volume. | Modules 5–6 |
| Decide | Payoff table under uncertainty (EMV, maximax, maximin, minimax regret) → response threshold τ. Expected-cost minimization over Ona's real benchmark trade-off curve → operating point. | Module 3 |
| Optimize | Integer program assigning forecast peak call streams to model tiers to minimize cost under GPU, CPU and latency-SLA constraints. | Module 1 |

## Run it locally

No build step and no API keys. Everything runs in the browser.

```bash
cd site
python3 -m http.server 8000
# open http://localhost:8000
```

Opening `site/index.html` directly also works. Dependencies load from CDNs: Google Fonts and `javascript-lp-solver@0.4.24` from jsDelivr.

## Rebuild the data

```bash
python3 scripts/make_data.py      # standard library only
```

- Reads `scripts/pareto_curves_source.json`: **real** official LiveKit `eot-bench` threshold sweeps for five Ona models (unmodified harness, pinned commit `ae834af9`, 71,654 English pause probes).
- Writes `site/data/data.js`, plus two **simulated** CSVs: `call_volume_simulated.csv` (8 weeks of hourly calls for a hypothetical clinic line) and `pauses_simulated.csv` (3,000 labeled pauses used to fit the microphone-mode logistic model).

### Real Ona-36M demo traces (optional)

`site/data/traces.js` and `site/audio/` hold the real Ona-36M model's frame-by-frame P(end of turn) on short synthetic phone calls. They were computed offline, so the site needs no GPU server. To regenerate them, see `README_INFER.md` and `scripts/make_clips.py` / `scripts/infer_traces.py`. This needs the Ona-36M checkpoint (`ona_volume_v3.pt`, 148 MB). The checkpoint is not in this repo; it is available from the author on request.

## Layout

```
site/                 the website (index.html + data/ + audio/)
scripts/              data generation, trace inference, chat-log export
chatlogs/             AI chat logs (prompts, iterations, design decisions), redacted
docs/                 Ona benchmark report (source of the real curves)
```

## What is real, simulated, or missing

- **Real:** Ona models and their official benchmark curves; Ona-36M demo traces (when present); all regression/EMV/IP computations.
- **Simulated (labeled in the UI):** call volume, the pause dataset for the mic-mode model, dollar costs, hardware prices.
- **Missing:** no live telephony integration; the full Ona model isn't served online (it needs a GPU).

## AI tools used

Claude Code (Claude Opus 5.5) wrote and debugged the site and scripts. The Ona models were developed earlier with Claude, Gemini and Devin agents. Logs are in `chatlogs/`.
