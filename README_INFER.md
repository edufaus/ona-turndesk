## Ona-36M traces

`site/data/traces.js` holds **real** frame-by-frame predictions from Ona-36M (`ona_volume_v3.pt`) on 4 synthetic
clinic-scheduling calls, so the static site can replay each call's audio alongside what the model predicted. No server is needed.

**Setup (once, CPU only, ~1 GB):**

```bash
cd ~/Desktop/Projects/ona-turndesk
uv venv -p 3.12 .venv-infer            # gitignored
VIRTUAL_ENV=.venv-infer uv pip install torch torchaudio "transformers==4.57.6" numpy soundfile scipy safetensors silero-vad
```

`kyutai/mimi` downloads from Hugging Face on first run (public; no token needed). Pin transformers to 4.57.6, the
version the model was trained with, because the Mimi encoder internals changed in transformers 5.x.

**Run:**

```bash
.venv-infer/bin/python scripts/make_clips.py     # macOS `say` + ffmpeg -> build/clips/clipN.{wav,json}, site/audio/clipN.mp3
.venv-infer/bin/python scripts/infer_traces.py   # ~40 s on a Mac CPU -> site/data/traces.js, build/traces_report.json
```

The research repo is imported read-only from `ONA_REPO` (default: the 2026-11-18 scratch folder). No `__pycache__` gets written there.

**What the clips are:** two `say` voices: caller = Samantha on the user channel (L), agent = Daniel on the
partner channel (R), at 16 kHz with light phone-band coloring. Each caller turn is rendered as a *single* `say` call
with `[[slnc N]]` hesitation gaps, so the voice doesn't drop into a sentence-final tone before a hold. Ground truth is in
`build/clips/clipN.json`: 12 hold pauses (450–1190 ms) and 12 true end-of-turn gaps (750–1000 ms, ending when the agent
starts). The site mp3s are mono mixes.

**What the model runs:** this is the same batched causal path as the TurnBench test submission (`finalize_v3_champion.py`), in fp32 on CPU:
Silero VAD → causal loudness reference → Mimi (top-2 layers from the checkpoint) + log-mel + causal prosody → OnaVolumeV3
in dual-channel mode (`has_partner=1`). Assertiveness `alpha` is **fixed at 0.5** (the neutral prior), so no overlap
history is used. The 168-d predicted-future-volume summary of the caller channel feeds the EOT readout, and
`p[i]` is the output available at `t = i/25 s`.

**Checks:**
- Mimi's built-in look-ahead gate passes.
- Re-running each clip truncated at 7.0 / 13.4 / 21.0 s reproduces the full-run prefix to within ≤ 3e-7, so there is no future leakage.

**Sanity numbers.** The window for each pause runs from its start to the tick before the next speech onset.

| clip | mean max-P hold | mean max-P eot | mean P hold | mean P eot |
|---|---|---|---|---|
| clip1 | 0.465 | 0.556 | 0.401 | 0.466 |
| clip2 | 0.690 | 0.645 | 0.610 | 0.580 |
| clip3 | 0.409 | 0.533 | 0.356 | 0.457 |
| clip4 | 0.511 | 0.586 | 0.427 | 0.499 |
| all (12 + 12) | 0.500 | 0.580 | 0.431 | 0.501 |

The pairwise AUC (EOT pause vs hold pause) is 0.67 on max-P and 0.62 on mean-P.

**Caveats:**
- **Readout:** the published TurnBench numbers came from an MLP48 readout that was never saved to disk. These traces use the
  saved logistic readout, `vol168_readout.pt` (`eot_coef`/`eot_intercept`, from `train_v3`), which is fit on the same
  168-d features. It was trained class-balanced, so its baseline sits high: about 0.3 while the caller talks and about 0.75 while the agent
  talks, because "own silent, partner active" looks like a completed handover. Read P relative to those baselines, and don't treat 0.5 as a decision threshold.
- **Weak separation:** separation is clear after filled or unfinished hesitations ("to… um…", "because…", "I think I need to… uh…"),
  where P falls to 0.2–0.35, while true EOT gaps sit around 0.4–0.55. Clip 2 is the exception: its first hold comes right after a
  complete sentence ("Any weekday after three works." *pause* "And also…"), which really is ambiguous. On that clip the model
  scores the holds higher than the EOTs.
- **Max-P is coarse:** almost every pause starts with a bump about 200–300 ms after speech stops, so max-P and mean-P are both blunt
  summaries. The full curve is the honest view.
- **Out of domain:** the model was trained on real conversational speech (otoSpeech, etc.) and never heard macOS TTS.
- **mp3 delay:** mp3 encoding adds about 25 ms of encoder delay relative to the wav timeline, which doesn't matter at 25 Hz.
