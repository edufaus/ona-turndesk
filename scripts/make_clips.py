"""Make 4 license-free synthetic clinic-scheduling phone calls for the Ona-36M trace demo.

Each clip is a two-party call (caller + scheduling agent) rendered with macOS `say`:
  - caller voice: Samantha (channel 0 / "user"), agent voice: Daniel (channel 1 / "agent")
  - caller turns contain mid-turn hesitation pauses ("hold", 400-1200 ms) inserted with
    `[[slnc N]]` inside ONE `say` utterance, so the TTS keeps phrase-internal prosody
    (no fake sentence-final fall before a hold)
  - after each caller turn there is a true end-of-turn gap ("eot", 700-1000 ms) before the agent replies

Outputs (in build/clips/, plus mono mp3s for the site):
  build/clips/clipN.wav        stereo 16 kHz int16, L = caller, R = agent  (model input)
  build/clips/clipN.json       ground truth: pauses [{start_s,end_s,type}], transcript segments
  site/audio/clipN.mp3         mono mix for the website

Run:  python3 scripts/make_clips.py     (needs macOS `say`, ffmpeg; numpy from .venv-infer)
      .venv-infer/bin/python scripts/make_clips.py
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "clips"
AUDIO = ROOT / "site" / "audio"
SR = 16000
CALLER_VOICE = "Samantha"
AGENT_VOICE = "Daniel"

# A caller turn is a list alternating text fragments and hold-pause lengths (ms).
# ("agent", text) or ("caller", [frag, ms, frag, ...], eot_gap_ms)
CLIPS = [
    dict(id="clip1", title="Moving an appointment to Thursday", script=[
        ("agent", "Thanks for calling Maple Street Clinic scheduling. How can I help you today?"),
        ("caller", ["Hi, yes. I need to move my appointment to", 800, "um", 600, "Thursday."], 900),
        ("agent", "Sure. Can I get your date of birth?"),
        ("caller", ["It's March", 500, "fourth", 450, "nineteen eighty two."], 800),
        ("agent", "Thank you. I have Thursday at ten fifteen or two thirty. Which works better?"),
        ("caller", ["Two thirty, please."], 750),
        ("agent", "Great, you're booked for Thursday at two thirty."),
    ]),
    dict(id="clip2", title="Booking a physical, and also a flu shot", script=[
        ("agent", "Maple Street Clinic scheduling, how can I help?"),
        ("caller", ["Hi, I'm calling to book a physical for my son."], 800),
        ("agent", "Of course. Does he have a preferred day?"),
        ("caller", ["Any weekday after three works.", 900, "And also", 700,
                    "I wanted to ask if he can get his flu shot at the same visit."], 900),
        ("agent", "Yes, we can do both. I have Monday at three forty five."),
        ("caller", ["Perfect. Monday works."], 750),
        ("agent", "You're all set. See you Monday."),
    ]),
    dict(id="clip3", title="Follow-up after blood work", script=[
        ("agent", "Hello, you've reached the clinic appointment line. What can I do for you?"),
        ("caller", ["I got a text about my blood work, and I think I need to", 1200, "uh", 700,
                    "schedule a follow up with doctor Patel."], 1000),
        ("agent", "I can help with that. Do mornings or afternoons work better?"),
        ("caller", ["Mornings are better, but not", 900, "not Wednesday."], 850),
        ("agent", "Okay. How about Tuesday at nine?"),
        ("caller", ["Tuesday at nine is fine."], 750),
        ("agent", "Done. We'll send you a confirmation text."),
    ]),
    dict(id="clip4", title="Cancel Friday, rebook next week", script=[
        ("agent", "Clinic scheduling, this is Sam."),
        ("caller", ["Hi Sam. I need to cancel my appointment on Friday, because", 1000,
                    "my car is in the shop."], 900),
        ("agent", "I'm sorry to hear that. Would you like to rebook?"),
        ("caller", ["Yes. Maybe", 600, "next week", 800, "sometime in the afternoon?"], 900),
        ("agent", "I have Tuesday at one, or Thursday at four."),
        ("caller", ["Let's do Thursday at four."], 750),
        ("agent", "Okay, you're rebooked for Thursday at four."),
    ]),
]


def say(text: str, voice: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "o.wav"
        subprocess.run(["say", "-v", voice, "-o", str(out), f"--data-format=LEI16@{SR}", text], check=True)
        with wave.open(str(out)) as w:
            assert w.getframerate() == SR and w.getnchannels() == 1
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    return x


def trim(x: np.ndarray, thr: float = 0.004) -> np.ndarray:
    idx = np.nonzero(np.abs(x) > thr)[0]
    return x[max(0, idx[0] - 80): idx[-1] + 160] if len(idx) else x


def silent_runs(x: np.ndarray, min_ms: int, thr: float = 0.003):
    """Return [(start_sample, end_sample)] of runs of 10 ms frames with peak < thr."""
    fr = 160
    n = len(x) // fr
    pk = np.abs(x[: n * fr]).reshape(n, fr).max(1)
    sil = pk < thr
    runs, i = [], 0
    while i < n:
        if sil[i]:
            j = i
            while j < n and sil[j]:
                j += 1
            if (j - i) * 10 >= min_ms:
                runs.append((i * fr, j * fr))
            i = j
        else:
            i += 1
    return runs


def render_caller_turn(parts):
    """Render one caller turn in a single `say` call; return audio + hold pauses + fragments (sample idx)."""
    frags = [p for p in parts if isinstance(p, str)]
    holds_ms = [p for p in parts if isinstance(p, int)]
    text = " ".join(p if isinstance(p, str) else f"[[slnc {p}]]" for p in parts)
    x = trim(say(text, CALLER_VOICE))
    # Find the inserted silences: the longest runs, kept in time order, one per marker.
    runs = silent_runs(x, 300)
    runs = sorted(sorted(runs, key=lambda r: r[1] - r[0], reverse=True)[: len(holds_ms)])
    assert len(runs) == len(holds_ms), f"found {len(runs)} pauses, expected {len(holds_ms)}: {text}"
    for (a, b), ms in zip(runs, holds_ms):
        got = (b - a) / SR * 1000
        assert got >= 0.8 * ms, f"pause {got:.0f} ms << {ms} ms in: {text}"
    bounds = [0] + [v for r in runs for v in r] + [len(x)]
    segs = [(bounds[2 * i], bounds[2 * i + 1], frags[i]) for i in range(len(frags))]
    return x, runs, segs


def phone(x: np.ndarray, rng) -> np.ndarray:
    """Light telephone coloring: 300-3400 Hz band-pass + faint line noise."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1.0 / (1 + (300 / np.maximum(f, 1)) ** 4) / (1 + (f / 3400) ** 8)
    y = np.fft.irfft(X, len(x)).astype(np.float32)
    return y + rng.normal(0, 10 ** (-62 / 20), len(y)).astype(np.float32)


def build(clip, rng):
    ch = [[], []]  # caller, agent sample lists (as segment placements)
    t = int(0.5 * SR)
    pauses, transcript = [], []
    placed = []  # (channel, start_sample, audio)
    pending_eot = None
    for item in clip["script"]:
        if item[0] == "agent":
            a = trim(say(item[1], AGENT_VOICE))
            if pending_eot is not None:
                t = pending_eot[0] + pending_eot[1]
                pauses.append(dict(start_s=pending_eot[0] / SR, end_s=t / SR, type="eot"))
                pending_eot = None
            placed.append((1, t, a))
            transcript.append(dict(speaker="agent", start_s=t / SR, end_s=(t + len(a)) / SR, text=item[1]))
            t += len(a) + int(0.45 * SR)  # agent -> caller gap
        else:
            x, runs, segs = render_caller_turn(item[1])
            placed.append((0, t, x))
            for a, b in runs:
                pauses.append(dict(start_s=(t + a) / SR, end_s=(t + b) / SR, type="hold"))
            for a, b, txt in segs:
                transcript.append(dict(speaker="caller", start_s=(t + a) / SR, end_s=(t + b) / SR, text=txt))
            t += len(x)
            pending_eot = (t, int(item[2] / 1000 * SR))
    n = t + int(0.8 * SR)
    n = n // 640 * 640
    st = np.zeros((2, n), np.float32)
    for c, s, a in placed:
        st[c, s:s + len(a)] += a
    st = np.stack([phone(st[0], rng), phone(st[1], rng)])
    st = np.clip(st, -1, 1)
    for d in (pauses, transcript):
        for e in d:
            e["start_s"], e["end_s"] = round(e["start_s"], 3), round(e["end_s"], 3)
    pauses.sort(key=lambda e: e["start_s"])
    return st, pauses, transcript, n / SR


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    AUDIO.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for clip in CLIPS:
        st, pauses, transcript, dur = build(clip, rng)
        wp = BUILD / f"{clip['id']}.wav"
        with wave.open(str(wp), "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((st.T * 32767).astype(np.int16).tobytes())
        meta = dict(id=clip["id"], title=clip["title"], duration_s=round(dur, 3), sr=SR,
                    channels=["caller", "agent"], pauses=pauses, transcript=transcript)
        (BUILD / f"{clip['id']}.json").write_text(json.dumps(meta, indent=1))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wp), "-ac", "1", "-ar", "22050",
                        "-b:a", "48k", str(AUDIO / f"{clip['id']}.mp3")], check=True)
        nh = sum(p["type"] == "hold" for p in pauses); ne = len(pauses) - nh
        print(f"{clip['id']}: {dur:.1f}s  holds={nh} eots={ne}  " +
              ", ".join(f"{p['type']}@{p['start_s']:.2f}+{(p['end_s']-p['start_s'])*1000:.0f}ms" for p in pauses))


if __name__ == "__main__":
    main()
