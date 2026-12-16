"""Run the real Ona-36M (ona_volume_v3.pt) causally on the demo clips and export 25 Hz P(end-of-turn) traces.

Pipeline (mirrors the TurnBench test path in the research repo's
modal_ona_volume/finalize_v3_champion.py + generate_tb_test_submission.py, but on CPU, fp32):
  1. stereo 16 kHz clip: ch0 = caller ("user", the speaker we score), ch1 = agent
  2. per channel: Silero VAD (512-sample steps -> 40 ms ticks), causal steady loudness ref
  3. Mimi encoder (kyutai/mimi, top-2 layers + downsample from the checkpoint) + log-mel + 12-d causal prosody
  4. OnaVolumeV3 dual-channel forward (has_partner=1), assertiveness alpha FIXED at 0.5 (neutral prior,
     no overlap-outcome history -> no leakage from the future/labels), 500-tick chunks with 500-tick left context
  5. 168-d predicted-future-volume summary (extract_vol_features_v3) for the caller channel
  6. EOT readout = the saved logistic readout vol168_readout.pt (eot_coef / eot_intercept):
       P(EOT) = sigmoid(f168 . w + b)
     (The MLP48 readout used for the published TurnBench numbers was never saved to disk; the saved
      vol168_readout.pt is the LR readout from train_v3 fit on the same 168-d features.)

Causality is checked empirically: the clip is re-run truncated at several cut points and P on the
truncated run must match the full run up to the cut (max abs diff printed; should be ~1e-5).

Each exported value p[i] is the model output available at time i/25 s (i.e. computed from audio up to
i*40 ms only); p[0] = 0.

Setup (once):
  cd ~/Desktop/Projects/ona-turndesk
  uv venv -p 3.12 .venv-infer
  VIRTUAL_ENV=.venv-infer uv pip install torch torchaudio "transformers==4.57.6" numpy soundfile scipy safetensors silero-vad
Run:
  .venv-infer/bin/python scripts/make_clips.py
  .venv-infer/bin/python scripts/infer_traces.py            # writes site/data/traces.js
Env overrides: ONA_REPO (research repo path), ONA_ALPHA (default 0.5).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import wave
from pathlib import Path

sys.dont_write_bytecode = True  # never write __pycache__ into the read-only research repo

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
REPO = Path(os.environ.get("ONA_REPO", "/Users/eduardfausgil/.t3faus/scratch/2026-11-18-can-you-look-for-how-731dfbac"))
CKPT = REPO / "saved_checkpoints/ona-36m/ona_volume_v3.pt"
READOUT = REPO / "saved_checkpoints/ona-36m/vol168_readout.pt"
CLIPS = ROOT / "build" / "clips"
OUT = ROOT / "site" / "data" / "traces.js"
ALPHA = float(os.environ.get("ONA_ALPHA", "0.5"))
DEV = "cpu"

sys.path.insert(0, str(REPO / "modal_ona_volume"))
import ona_vol_v3 as M  # noqa: E402  (imports ona_vol_v2 from the same folder)


def load_stereo(p: Path):
    with wave.open(str(p)) as w:
        assert w.getframerate() == M.SR and w.getnchannels() == 2
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2).astype(np.float32) / 32768.0
    return x[:, 0].copy(), x[:, 1].copy()


class Prep:
    def __init__(s):
        from silero_vad import load_silero_vad
        s.silero = load_silero_vad()

    def vad(s, x):
        T = len(x) // M.HOP
        nv = len(x) // 512
        s.silero.reset_states()
        xt = torch.from_numpy(x[:nv * 512].copy()).unsqueeze(0)
        with torch.inference_mode():
            p = torch.stack([s.silero(xt[:, t * 512:(t + 1) * 512], M.SR).squeeze() for t in range(nv)]).numpy()
        k = np.floor((np.arange(T) + 1) * M.HOP / 512).astype(int) - 1
        return (np.where(k >= 0, p[np.clip(k, 0, len(p) - 1)], 0.0) > 0.5).astype(np.float32)

    def ref(s, x, v):
        T = len(v)
        rms = np.sqrt(np.mean(x[:T * M.HOP].reshape(T, M.HOP) ** 2, axis=1))
        return M.steady_ref(np.log(np.maximum(rms, 1e-5)), v > 0.5).astype(np.float32)


class Ona36M:
    def __init__(s):
        torch.set_grad_enabled(False)
        ck = torch.load(CKPT, map_location=DEV, weights_only=False)
        assert ck["arch"] == "ona-volume-v3", ck["arch"]
        s.mimi = M.MimiEnc(dev=DEV, unfreeze_top=2)  # runs the built-in "MIMI LOOKS AHEAD" causality gate
        s.mimi.load_top_state_dict(ck["mimi_top"])
        s.mimi.train_mode(False)
        s.net = M.OnaVolumeV3(d=384, h=8, lower=8, upper=4).to(DEV).eval()
        s.net.load_state_dict(ck["weights"])  # strict
        r = torch.load(READOUT, map_location=DEV, weights_only=False)
        s.w = np.asarray(r["eot_coef"], np.float32)[0]
        s.b = float(np.asarray(r["eot_intercept"], np.float32)[0])
        s.centers = np.array(M.DB_CENTERS, dtype=np.float32)
        s.prep = Prep()

    def features(s, x1, x2):
        """Caller-channel 168-d features per 40 ms tick (finalize_v3_champion test path, fixed alpha)."""
        n = min(len(x1), len(x2)) // M.HOP * M.HOP
        x1, x2 = x1[:n], x2[:n]
        v1, v2 = s.prep.vad(x1), s.prep.vad(x2)
        r1, r2 = s.prep.ref(x1, v1), s.prep.ref(x2, v2)
        T = len(v1)
        a1 = np.full(T, ALPHA, np.float32)
        a2 = np.full(T, ALPHA, np.float32)
        step_t, ctx_t = 500, 500
        feat0 = np.zeros((T, 168), np.float32)
        for a in range(0, T, step_t):
            lo, hi = max(0, a - ctx_t), min(T, a + step_t)
            L = hi - lo
            alo = max(0, lo - M.LC)
            pad_l = M.LC - (lo - alo)
            A0 = np.zeros((1, (M.LC + L) * M.HOP), np.float32)
            A1 = np.zeros((1, (M.LC + L) * M.HOP), np.float32)
            A0[0, pad_l * M.HOP:pad_l * M.HOP + (hi - alo) * M.HOP] = x1[alo * M.HOP:hi * M.HOP]
            A1[0, pad_l * M.HOP:pad_l * M.HOP + (hi - alo) * M.HOP] = x2[alo * M.HOP:hi * M.HOP]
            ta0, ta1 = torch.from_numpy(A0), torch.from_numpy(A1)
            tv0, tv1 = torch.from_numpy(v1[None, lo:hi]), torch.from_numpy(v2[None, lo:hi])
            tr0, tr1 = torch.from_numpy(r1[None, lo:hi]), torch.from_numpy(r2[None, lo:hi])
            tal0, tal1 = torch.from_numpy(a1[None, lo:hi]), torch.from_numpy(a2[None, lo:hi])
            hp = torch.ones((1, 1, 1))
            M0, M1 = s.mimi(ta0, L, False), s.mimi(ta1, L, False)
            X0 = s.net.embed_one(ta0[:, M.LC * M.HOP:], M0, M.prosody_12(ta0[:, M.LC * M.HOP:], tv0, tr0))
            X1 = s.net.embed_one(ta1[:, M.LC * M.HOP:], M1, M.prosody_12(ta1[:, M.LC * M.HOP:], tv1, tr1))
            o0, _ = s.net(X0, X1, M.build_joint_ctx(tv0, tv1, hp, tal0, tr0, tr1),
                          M.build_joint_ctx(tv1, tv0, hp, tal1, tr1, tr0), hp)
            sm = lambda k: F.softmax(o0[k].float(), -1).numpy()[0]
            f0, w0, j0, rn0, rw0, rj0 = (sm(k) for k in ("fine", "win", "jnt", "raw_now", "raw_win", "raw_jnt"))
            sl = slice(a - lo, hi - lo)
            feat0[a:hi] = M.extract_vol_features_v3(f0[sl], w0[sl], j0[sl], rn0[sl], rw0[sl], rj0[sl], s.centers)
        return feat0, v1, v2

    def p_eot(s, x1, x2):
        f, v1, v2 = s.features(x1, x2)
        z = f @ s.w + s.b
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32), v1, v2


def pause_stats(p_disp, start_s, end_s, hz=25):
    """(max, mean) of P over ticks strictly inside the pause, excluding the last tick before the next
    speech onset (so the agent's onset in an EOT gap can never leak into the score)."""
    i0, i1 = int(math.ceil(start_s * hz)), int(math.floor(end_s * hz)) - 1
    seg = p_disp[i0:i1 + 1] if i1 >= i0 else np.array([np.nan])
    return float(seg.max()), float(seg.mean())


def main():
    t0 = time.time()
    model = Ona36M()
    print(f"[load] {time.time() - t0:.1f}s  alpha={ALPHA}", flush=True)
    traces, report = [], []
    metas = sorted(CLIPS.glob("clip*.json"))
    assert metas, "run scripts/make_clips.py first"
    for mp in metas:
        meta = json.loads(mp.read_text())
        x1, x2 = load_stereo(CLIPS / f"{meta['id']}.wav")
        t1 = time.time()
        p, v1, v2 = model.p_eot(x1, x2)
        # empirical causality check: truncated runs must reproduce the prefix of the full run
        diffs = []
        for cut_s in (7.0, 13.4, 21.0):
            c = int(cut_s * M.SR) // M.HOP * M.HOP
            pc, _, _ = model.p_eot(x1[:c], x2[:c])
            diffs.append(float(np.abs(pc - p[:len(pc)]).max()))
        disp = np.concatenate([[0.0], p])[: len(p)]  # p_disp[i] = output available at t = i/25 s
        st = {k: [pause_stats(disp, q["start_s"], q["end_s"]) for q in meta["pauses"] if q["type"] == k]
              for k in ("hold", "eot")}
        r = dict(id=meta["id"],
                 hold_maxP=[round(a, 3) for a, _ in st["hold"]], eot_maxP=[round(a, 3) for a, _ in st["eot"]],
                 mean_max_hold=round(float(np.mean([a for a, _ in st["hold"]])), 3),
                 mean_max_eot=round(float(np.mean([a for a, _ in st["eot"]])), 3),
                 hold_meanP=[round(b, 3) for _, b in st["hold"]], eot_meanP=[round(b, 3) for _, b in st["eot"]],
                 mean_mean_hold=round(float(np.mean([b for _, b in st["hold"]])), 3),
                 mean_mean_eot=round(float(np.mean([b for _, b in st["eot"]])), 3),
                 causality_maxdiff=max(diffs))
        report.append(r)
        print(f"[{meta['id']}] {time.time() - t1:.1f}s  {json.dumps(r)}", flush=True)
        traces.append(dict(
            id=meta["id"], title=meta["title"], audio=f"audio/{meta['id']}.mp3", duration_s=meta["duration_s"],
            hz=25, p=[round(float(v), 3) for v in disp], pauses=meta["pauses"], transcript=meta["transcript"],
            model="Ona-36M (ona_volume_v3.pt), causal, fixed alpha",
            note=(f"Real Ona-36M CPU inference on synthetic (macOS TTS) audio. Caller on the user channel, agent on the partner "
                  f"channel (dual-channel mode). P = saved logistic EOT readout (vol168_readout.pt) on the 168-d predicted-future-"
                  f"volume summary; alpha fixed at {ALPHA}. p[i] uses audio up to i/25 s only. "
                  f"Mean of per-pause max P: hold {r['mean_max_hold']}, eot {r['mean_max_eot']}; "
                  f"mean of per-pause mean P: hold {r['mean_mean_hold']}, eot {r['mean_mean_eot']}."),
        ))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("// Generated by scripts/infer_traces.py: real Ona-36M predictions, do not edit by hand.\n"
                   "window.ONA_TRACES = " + json.dumps(traces, separators=(",", ":")) + ";\n")
    (ROOT / "build" / "traces_report.json").write_text(json.dumps(report, indent=1))
    for key in ("maxP", "meanP"):
        allh = [h for r in report for h in r[f"hold_{key}"]]
        alle = [e for r in report for e in r[f"eot_{key}"]]
        print(f"[all] per-pause {key}: hold mean={np.mean(allh):.3f} (n={len(allh)})  eot mean={np.mean(alle):.3f} "
              f"(n={len(alle)})  min(eot)={min(alle):.3f}  max(hold)={max(allh):.3f}")
    print(f"wrote {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
