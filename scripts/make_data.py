"""Build site/data/data.js for Ona TurnDesk.

Two kinds of data go into the site:

1. REAL: official LiveKit eot-bench threshold sweeps for the Ona models
   (scripts/pareto_curves_source.json, copied from the ona-research repo).
   Each point is [cutoff_rate_percent, mean_latency_ms].

2. SIMULATED (clearly labeled in the UI):
   - 8 weeks of hourly inbound call volume for a hypothetical clinic
     scheduling line (used by the forecasting module).
   - 3,000 labeled pauses (used to fit the lightweight in-browser
     logistic model that drives the live demo).

Run:  python3 scripts/make_data.py
No third-party packages needed.
"""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "scripts" / "pareto_curves_source.json"
OUT = ROOT / "site" / "data" / "data.js"

random.seed(301)

# ---------------------------------------------------------------- real curves
src = json.loads(SRC.read_text())
MODELS = [
    ("official_out_vol_omni_v6v5v4_eq_en", "Ona-Large ensemble", "GPU, 3 x 0.6-1.7B heads"),
    ("official_out_vol_omni_v6v4_5050_en", "Ona-Large pinned", "GPU, 2 heads"),
    ("official_out_vol_omni_v4_pair_en", "Ona-AudioOnly", "GPU, audio only, no text"),
    ("official_out_vol_omni_en", "Ona-0.6B", "small GPU, single head"),
    ("official_out_vol_v3_livekit", "Ona-36M", "CPU-class, 36M params"),
]
curves = []
for key, name, hw in MODELS:
    d = src[key]
    s = d["summary"]
    ops = {k: {"threshold": v["threshold"], "cutoff": v["cutoff_rate"], "latency_ms": round(v["mean_latency"] * 1000, 1)}
           for k, v in s["operating_points"].items()}
    curves.append({
        "id": key, "name": name, "hw": hw,
        "auc": round(s["auc"], 4), "ap": round(s["ap"], 4),
        "n_hold": s["n_hold_spans"], "n_eot": s["n_eot_spans"],
        "ops": ops,
        "pareto": [[round(c, 3), round(l, 1)] for c, l in d["pareto"]],
    })

# Published reference points from the LiveKit eot-bench leaderboard
# (latency at a 5% and 10% cutoff budget). Only the points are public.
references = [
    {"name": "LiveKit Turn Detector v1.1", "at5": 788, "at10": 414},
    {"name": "p99lab turn-1", "at5": 912, "at10": 529},
    {"name": "SmartTurn v3.2 / Deepgram Flux (range low)", "at5": 1366, "at10": None},
    {"name": "VAP / GPT Realtime 2 (range low)", "at5": 1709, "at10": None},
]

# ------------------------------------------------- simulated call volume (8 wk)
# Hypothetical clinic scheduling line. Weekday shape peaks mid-morning and
# early afternoon; weekends are quiet; mild upward trend; Gaussian noise.
HOUR_SHAPE = [2, 1, 1, 1, 1, 2, 5, 14, 38, 62, 70, 64, 48, 55, 60, 52, 40, 26, 15, 9, 6, 4, 3, 2]
DOW_MULT = [1.00, 0.95, 0.93, 0.92, 0.85, 0.35, 0.22]  # Mon..Sun
volume = []
for day in range(56):
    dow = day % 7
    trend = 1 + 0.004 * day
    for h in range(24):
        mu = HOUR_SHAPE[h] * DOW_MULT[dow] * trend
        y = max(0, round(random.gauss(mu, 0.08 * mu + 1.5)))
        volume.append([day, dow, h, y])

# ------------------------------------------- simulated pauses for the demo model
# Features: silence so far (s), pitch/energy fall at the end of the phrase (0-1),
# trailing filler or conjunction ("and", "um", "so"), words in the utterance.
def sim_pause():
    is_eot = random.random() < 0.45
    if is_eot:
        sil = random.uniform(0.05, 1.6)
        fall = min(1, max(0, random.gauss(0.68, 0.18)))
        filler = 1 if random.random() < 0.08 else 0
        words = max(1, int(random.gauss(11, 5)))
    else:
        sil = random.expovariate(1 / 0.38)
        fall = min(1, max(0, random.gauss(0.36, 0.2)))
        filler = 1 if random.random() < 0.42 else 0
        words = max(1, int(random.gauss(7, 4)))
    return [round(sil, 3), round(fall, 3), filler, words, int(is_eot)]

pauses = [sim_pause() for _ in range(3000)]

# Fit logistic regression by plain gradient descent (standardized features).
X = [[p[0], p[1], p[2], math.log1p(p[3])] for p in pauses]
Y = [p[4] for p in pauses]
k = len(X[0])
mean = [sum(r[j] for r in X) / len(X) for j in range(k)]
std = [math.sqrt(sum((r[j] - mean[j]) ** 2 for r in X) / len(X)) or 1 for j in range(k)]
Z = [[(r[j] - mean[j]) / std[j] for j in range(k)] for r in X]
w = [0.0] * (k + 1)
for _ in range(1500):
    g = [0.0] * (k + 1)
    for z, y in zip(Z, Y):
        t = w[0] + sum(w[j + 1] * z[j] for j in range(k))
        p = 1 / (1 + math.exp(-t))
        e = p - y
        g[0] += e
        for j in range(k):
            g[j + 1] += e * z[j]
    w = [wi - 0.5 * gi / len(Z) for wi, gi in zip(w, g)]
# accuracy
correct = 0
for z, y in zip(Z, Y):
    t = w[0] + sum(w[j + 1] * z[j] for j in range(k))
    correct += int((t > 0) == bool(y))
demo_model = {
    "features": ["silence_s", "pitch_fall", "trailing_filler", "log1p_words"],
    "mean": [round(m, 5) for m in mean], "std": [round(s, 5) for s in std],
    "w": [round(x, 5) for x in w],
    "train_accuracy": round(correct / len(Z), 4), "n": len(Z),
}

data = {
    "curves": curves,
    "references": references,
    "volume": volume,
    "demo_model": demo_model,
    "pauses_sample": pauses[:400],
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("window.ONA_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
(ROOT / "site" / "data" / "call_volume_simulated.csv").write_text(
    "day,dow,hour,calls\n" + "\n".join(",".join(map(str, r)) for r in volume) + "\n")
(ROOT / "site" / "data" / "pauses_simulated.csv").write_text(
    "silence_s,pitch_fall,trailing_filler,words,is_end_of_turn\n" + "\n".join(",".join(map(str, r)) for r in pauses) + "\n")
print("wrote", OUT, "| demo model acc", demo_model["train_accuracy"], "| w", demo_model["w"])
