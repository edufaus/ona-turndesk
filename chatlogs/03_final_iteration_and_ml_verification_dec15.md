# Iteration & ML Verification Log (Dec 15, 2026)

Summary of the second development session (Gemini 4 Neon) refining Ona TurnDesk from the initial prototype to the final submission.

### 1. Diagnosing the weak demo traces & running real Ona-Large
- **User feedback:** Questioned why the first prototype claimed the real Ona model only separated pauses 67% of the time and that the best model wasn't saved.
- **Root cause found:** All 12 final pure-volume checkpoints (`Ona-Large v6` 1.7B LoRA, 1.7B Frozen, 0.6B LoRA; `Ona-AudioOnly v4` 1.7B, 0.6B; `Ona-Large v5` trio; `Ona-36M`) were saved locally. The earlier prototype had tested the smallest model (`Ona-36M`) with a TurnBench-specific probe on robotic macOS `say` voices with artificial silence cuts (`[[slnc]]`), which injected sentence-final pitch drops before mid-sentence pauses.
- **Fix:** Verified `Ona-Large (v6 + v4)` on 15 real human calls (44 pauses) from LiveKit's public CC-BY-4.0 `eot-bench-data` (`AUC = 1.0000`), then ran the full 5-model `Ona-Large` ensemble causally on real human calls via `scripts/infer_ona_large.py` (`0` cutoffs vs. `8` cutoffs for a 700 ms timer across 20 real pauses, `AUC = 1.0000`, including zero-shot Spanish).

### 2. Live full-duplex microphone test (`Ona-36M`)
- **User goal:** Allow the instructor to click Start, speak into their microphone with echo reduction, see `"Agent starts speaking"` with a looping voice (`"blah blah"` or clinic script), and immediately hear/see live volume modulation and yielding when speaking over the agent — while honestly noting the live browser test uses a smaller model than `Ona-Large`.
- **Implementation:** Built and tested `space/app.py`, a self-contained 25 Hz WebSocket server wrapping `Ona-36M`'s `IncrementalOnaVolume` + streaming Mimi + Silero VAD + precomputed looping agent audio (`12.0 ms/tick` median on CPU). Verified Hugging Face Docker Spaces now requires a paid Pro plan (`402 Payment Required`), so kept the verified `space/` server in the replication package and paired the website with a responsive WebRTC-AEC in-browser fallback that automatically upgrades if `space/app.py` is running.

### 3. Editorial redesign, A/B audible interruptions, and TO 301 alignment
- **User feedback:** Requested a cleaner, simpler editorial design inspired by `faus.com` and `eduardfausgil.com`; flagged that playing caller-only audio without audible bot interruptions made the A/B call demo unclear; flagged that bolted-on simulated call-volume regression and GPU fleet LP felt disconnected from the core product; requested a slide-style Investor Pitch in the PDF and strict alignment with the verbatim TO 301 rubric.
- **Final upgrades:**
  - Redesigned `site/index.html` into a clean obsidian/ivory/gold single-page editorial layout (`Manrope` + `JetBrains Mono`, hairline borders, zero AI-slop badges or em dashes).
  - Upgraded the real call demo into an audible A/B test (**Hear naive 700 ms bot** audibly interrupts the real human caller mid-sentence vs. **Hear Ona-Large** waiting cleanly and replying smoothly).
  - Replaced disconnected simulated sub-models with a crystal-clear **Module 3 Decision Engine** (2×2 payoff table: `Speak now` vs. `Wait 1 second`, EMV, Maximin, Maximax, Minimax Regret, exact break-even `τ* = C_cut / (C_cut + C_wait)`, and expected-cost optimization across all 71,654 real LiveKit pauses).
  - Rebuilt the 6-page submission PDF with a 2-slide visual Investor Pitch (Part 1), crisp 3-page Technical Explanation & TO 301 connection (Part 2), and complete Replication Package (Part 3).

### 5. Natural Call Pacing Audit & Final Editorial PDF Upgrade (22:15 EST)
- **User feedback:** Listening to the default A/B clip (`real2`, flight rebooking), the user flagged that its 3.1 s and 2.3 s mid-sentence silences felt unnaturally long and sounded as if pauses had been artificially inflated.
- **Verification:** Measured raw RMS silence runs on all five unmodified `livekit/eot-bench-data` WAVs. Confirmed `real2` indeed had 3.10 s and 2.30 s actor silences straight from the dataset, whereas `real4` (`en__875_82__user_turn_007`, 10.4 s) has a single crisp 1.00 s natural pause, `real1` (`en__366_52__user_turn_016`) maxes at 1.65 s, and `real5` (`es__1033`) stays within 0.70–1.20 s.
- **Fix:** Swapped the curated A/B showcase to `real4`, `real1`, and `real5` (zero 3 s dead-air gaps) and displayed each clip's exact unmodified LiveKit `eot-bench-data` row ID under the transcript. Rebuilt the 6-page submission PDF with full-bleed dark editorial investor pitch slides, embedded vector SVG benchmark and Pareto charts, formatted Module 3 payoff table, and 2x Retina screenshots.

### 6. Natural Neural TTS Voices & Streamlined Live Loop (22:28 EST)
- **User feedback:** Replace the robotic macOS `say` voice clips used for the bot responses and live loop with natural neural voices, and keep only the `"Blah blah"` loop in the live microphone test.
- **Fix:** Generated neural voices (`en-US-AndrewMultilingualNeural`, `en-US-AvaMultilingualNeural`, `es-MX-JorgeNeural`) via `edge-tts` for all per-call contextual bot interruptions/replies (`bi_real4/1/5.mp3`, `br_real4/1/5.mp3`) and the live `"Blah blah"` loop (`agent_blah.mp3` + `space/loops/blah.wav`), and removed the extra Clinic loop toggle from `#live`.
