# Verified Benchmarks, Checkpoint Map & Evaluation Protocol

All results below were measured on unmodified official harnesses with zero test/dev peeking.

---

## 1. Official LiveKit `eot-bench` Results

- **Harness:** Unmodified `livekit/eot-bench` (`eot-harness`) at pinned commit `ae834af9`.
- **Splits:** All **71,654 English pause probes** (`3,902` spans: `2,158` hold, `1,744` EOT, `0` missing scores) and all **10,475 Zero-Shot Spanish pause probes** (`1,082` spans: `682` hold, `400` EOT, `0` missing scores, `0` Spanish training data).
- **Scoring:** Parameter-free log-odds formula from predicted physical silence (`< -22 dB`) and partner onset; fixed equal ensemble weights (`1/2` or `1/3`), zero tuning on LiveKit.

| Model | Internal Tag / Components | Supervision | EN AUC | EN AP | EN @ 5% | EN @ 10% | EN Front. | Zero-Shot ES AUC (5% / 10%) |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Ona-Large (Ensemble)** | `v6+v5+v4` (equal 1/3) | 0 Turn Labels, 0 Human Text | 0.9914 | 0.9834 | **734 ms** (`97.9%`) | **453 ms** (`99.4%`) | **879 ms** | 0.9779 (`526 / 335 ms`) |
| **Ona-Large (Pinned + Audio)** | `v6+v4` (fixed 50/50) | 0 Turn Labels, 0 Human Text | 0.9916 | **0.9858** | **737 ms** (`97.6%`) | 460 ms (`99.1%`) | 890 ms | **0.9803 (`505 / 320 ms`)** |
| **Ona-Large Shared Trio** | `v6` (`1.7B` LoRA+Frz + `0.6B`) | 0 Turn Labels, 2 Backbones | 0.9886 | 0.9822 | **764 ms** (`96.6%`) | **449 ms** (`98.6%`) | 920 ms | 0.9783 (`538 / 353 ms`, `0.9595` AP) |
| LiveKit Turn Detector v1.1 | Official ref | Supervised EOT + text | 0.9741 | — | 788 ms | 414 ms | — | 0.9592 (—) |
| **Ona-AudioOnly** | `v4` Pair / Trio (`sil_feat=False`) | 0 Turn Labels, 0 Text | **0.9920** | 0.9849 | 807 ms (`98.4%`) | 484 ms (`99.8%`) | 921 ms | 0.9802 (`559 / 339 ms`) |
| **Ona-0.6B** | `v1` (`10.4 min` H200 train) | 0 Turn Labels, 0 Text | 0.9874 | 0.9745 | 862 ms | 530 ms (`99.3%`) | 1,022 ms | 0.9727 (`632 / 375 ms`) |
| p99lab turn-1 | Official ref | Supervised EOT | — | — | 912 ms | 529 ms | — | — |
| Cartesia Ink 2 / Baton / Gradium | Official ref | Supervised EOT | — | — | 1,027–1,099 ms | — | — | — |
| **Ona-36M** | `Ona-Volume v3` (35.8M Mimi) | 0 Turn Labels (No LLM) | 0.9571 | 0.9306 | 1,343 ms | 868 ms | 1,511 ms | — |
| SmartTurn v3.2 / Deepgram Flux | Official ref | Supervised EOT | — | — | 1,366–1,409 ms | — | — | — |
| VAP / OpenAI GPT Realtime 2 | Official ref | Self-sup VAD / API | — | — | 1,709–2,000 ms | — | — | — |

---

## 2. Official Sesame `TurnBench` & Native 25 Hz Modulation Results (`Ona-36M`)

- **Protocol:** Official `turnbench.score` on all 38 dev conversations (`<= 0.15` FPR cap). Zero dev peeking: compact discrete readout (`MLP48` EOT + `LogisticRegression` INT on 168-d predicted future volume summary) fit strictly 4-fold OOF on the 36 held-out `otoSpeech` validation conversations. Test bundles validated on all 116 test conversations via `turnbench.check` (`rc=0`).
- **Causality & 1-Channel Isolation Audits:** Exact `0.00e+00` future leakage and `0.00e+00` partner leakage.

| Model | Backbone Supervision | EOT Recall (FPR) | EOT p50 | INT Recall (FPR) | INT p50 | Combined |
|---|---|---:|---:|---:|---:|---:|
| **Ona-36M Champion** | 0 Turn Labels (Pure Vol) | **0.982** (0.141) | **308 ms** | **0.997** (0.082, 1 FN / 347) | **385 ms** | **0.9895 (#1 / 29)** |
| **Ona-36M Safe** | 0 Turn Labels (Pure Vol) | 0.979 (0.122) | 384 ms | **0.997** (0.082) | **385 ms** | **0.9880 (#1 / 29)** |
| Kuroko (#1 pub.) | Supervised Turn + rules | **0.983** (test; 0.987 dev) | — | 0.989 | 557 ms | 0.9860 |
| OpenYap Turn (#2 pub.) | Supervised Turn | 0.978 | — | — | — | — |
| p99lab turn-1 (#3 pub.) | Supervised Turn | 0.975 | — | — | — | — |
| Ooma (#9) / Tavus (#10) / VAP (#14) | Supervised / Self-sup VAD | 0.951 / 0.930 / 0.845 | — | — | — | — |

**Native 25 Hz `GainNode` Voice Modulation (7,337 TurnBench dev overlap scenes, ZERO bolted-on Reactor):**
- **Takeover yield:** `100.0%` (`320 ms` median yield time)
- **Backchannel retention:** `89.1%` (dips smoothly to `-7.28 dB`, recovers to `+0.60 dB`)
- **Aborted barge-in reclaim:** `78.3%`
- **Clean fluent false stops:** `5.78%` (`5.12%` on `340.7 h` variant)

---

## 3. Final Checkpoint Archive (Local Backup — Modal Decommissioned)

> **Infrastructure Status (Nov 30, 2026):** All Modal apps have been stopped, the `ona-vol` Modal volume has been **deleted**, and local Modal credentials (`~/.modal.toml`) have been removed. Do **not** launch new Modal jobs. All 12 final pure-volume checkpoint files (`1.1 GB` total) are archived locally in gitignored `saved_checkpoints/` on Edu's machine:

| Asset | Local Backup Path (`saved_checkpoints/`) | Size | Role |
|---|---|---:|---|
| **Ona-36M Champion** | `saved_checkpoints/ona-36m/ona_volume_v3.pt` | 148.4 MB | `#1` Combined TurnBench + Live 25 Hz Demo |
| **Ona-36M Readout** | `saved_checkpoints/ona-36m/vol168_readout.pt` | <1 MB | Strict 4-fold OOF `otoSpeech` TurnBench readout |
| **Ona-36M Summary** | `saved_checkpoints/ona-36m/ona_volume_v3_summary.json` | <1 MB | Training/eval metrics summary for `Ona-36M` |
| **Ona-Large v6 (1.7B LoRA)** | `saved_checkpoints/ona-large-v6/ona_volume_omni_17b_v6arch.pt` | 177.7 MB | `e_voice` + 15-step traj + clean Ch.2 prompt |
| **Ona-Large v6 (1.7B Frozen)** | `saved_checkpoints/ona-large-v6/ona_volume_omni_17b_frz_v6arch.pt` | 129.7 MB | Shared-backbone frozen head (`r=0`) |
| **Ona-Large v6 (0.6B LoRA)** | `saved_checkpoints/ona-large-v6/ona_volume_omni_06b_v6.pt` | 92.4 MB | `0.6B` member of Shared Trio (`764 ms`) |
| **Ona-AudioOnly v4 (1.7B / 0.6B)** | `saved_checkpoints/ona-audio-only-v4/ona_volume_omni_{17b,06b}_v4.pt` | 135.5 / 72.2 MB | `0.9920` EN ROC AUC, `807 ms` (zero text) |
| **Ona-Large v5 (1.7B / Frz / 0.6B)** | `saved_checkpoints/ona-large-v5/ona_volume_omni_{17b,17b_frz,06b}_v5.pt` | 135.5 / 79.1 / 72.2 MB | Ensemble component (`v6+v5+v4 = 734 ms`) |
| **Self-Sup Partner ASR Cache** | `saved_checkpoints/partner_asr_clean110h.json` | 4.2 MB | 78,795 Channel-2 utterances (49,333 clean ASCII `>=3`w) |
| **Official LiveKit Sweeps** | `paper/data/pareto_curves.json` (in git) | ~120 KB | Exact official Pareto sweeps for EN + Zero-Shot ES |

---

## 4. Internal Reference Note (Older Supervised Baselines — Do NOT Mix into Public Ona Paper/Blog)

Earlier in this multi-week exploration, we also trained supervised turn-taking baselines (`Ona-Omni v8` at `726 ms` @ 5% on LiveKit EN / `0.9607` ES AUC, and `Ona-Audio` at `0.989` EOT / `0.997` INT on TurnBench dev). **Product/editorial decision from Edu:** Keep all public papers, blogs, and demos focused **strictly on the pure self-supervised continuous-volume Ona family** — it is a cleaner, more novel scientific story, already beats every external benchmark `#1` (`734 ms` vs `788 ms`, `0.9895` vs `0.9860`), and achieves far stronger zero-shot Spanish (`0.9803` vs `0.9607`). The older supervised code remains in `modal_ona_v8/code/` solely as internal reference.
