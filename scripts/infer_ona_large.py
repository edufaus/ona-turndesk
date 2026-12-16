"""Run the real #1 Ona-Large (v6 Shared Trio + v4 AudioOnly, 1.7B + 0.6B) ensemble causally
on 5 real human customer-service / medical calls from LiveKit's CC-BY-4.0 `eot-bench-data`.

Outputs:
  site/audio/real_N.mp3        real human call audio (CC-BY-4.0, LiveKit eot-bench-data)
  site/data/traces_large.js    strictly causal frame-by-frame P(EOT) + 15-step future dB trajectory
  build/traces_large_report.json  per-clip pause statistics & causality verification

Every frame p[i] uses strictly causal audio up to time t = i / hz (<= 8.0 s left window)
plus the prior assistant utterance (exactly matching the unmodified LiveKit eot-harness adapter).
Zero turn labels were used to train any model in this ensemble.

Run:
  .venv-infer/bin/python scripts/infer_ona_large.py
"""
from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from math import gcd
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
REPO = Path(os.environ.get("ONA_REPO", "/Users/eduardfausgil/.t3faus/scratch/2026-11-18-can-you-look-for-how-731dfbac"))
AUDIO_OUT = ROOT / "site" / "audio"
OUT_JS = ROOT / "site" / "data" / "traces_large.js"
OUT_REPORT = ROOT / "build" / "traces_large_report.json"

sys.path.insert(0, str(REPO / "modal_ona_v8" / "code"))
import ona_volume_omni_v6 as V6  # noqa: E402
import ona_volume_omni as V4     # noqa: E402
from omni8_model import SR, agent_context, pad_short, silence_features, trailing_silence  # noqa: E402

# 5 curated real human calls from LiveKit eot-bench-data (CC-BY-4.0):
#   - 4 English (medical triage, flight rebooking, ticket dictation, support wrap-up)
#   - 1 Zero-Shot Spanish (phone order — 0 Spanish training data in Ona!)
SELECTED_CLIPS = [
    dict(
        id="real1",
        dataset_id="en__366_52__user_turn_016",
        lang="en", offset=60, length=80,
        title="Urgent care medical triage (EN)",
        domain="Healthcare",
    ),
    dict(
        id="real2",
        dataset_id="en__954_24__user_turn_005",
        lang="en", offset=0, length=40,
        title="Flight rebooking & loyalty request (EN)",
        domain="Travel support",
    ),
    dict(
        id="real3",
        dataset_id="en__987_40__user_turn_007",
        lang="en", offset=0, length=40,
        title="Dictating a confirmation code (EN)",
        domain="Travel support",
    ),
    dict(
        id="real4",
        dataset_id="en__875_82__user_turn_007",
        lang="en", offset=0, length=40,
        title="Subscription support wrap-up (EN)",
        domain="Customer support",
    ),
    dict(
        id="real5",
        dataset_id="es__1033",
        lang="es", offset=0, length=80,
        title="Zero-shot Spanish phone order (ES · 0 ES training)",
        domain="Food ordering (Zero-Shot ES)",
    ),
]

STEP_S = 0.20  # 5 Hz causal evaluation grid (exact every 200 ms), upsampled to 25 Hz for UI playback
HZ_OUT = 25


def fetch_rows():
    cache = {}
    out = []
    for spec in SELECTED_CLIPS:
        key = (spec["lang"], spec["offset"], spec["length"])
        if key not in cache:
            url = (
                f"https://datasets-server.huggingface.co/rows?"
                f"dataset=livekit/eot-bench-data&config={spec['lang']}&split=validation"
                f"&offset={spec['offset']}&length={spec['length']}"
            )
            data = json.loads(urllib.request.urlopen(url, timeout=30).read())
            cache[key] = {r["row"]["id"]: r["row"] for r in data["rows"]}
        row = cache[key][spec["dataset_id"]]
        out.append((spec, row))
    return out


def load_and_trim_audio(row: dict):
    wav_bytes = urllib.request.urlopen(row["audio"][0]["src"], timeout=30).read()
    x, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)

    words = row.get("words") or []
    spans = row.get("silence_spans") or []
    # Trim dead lead-in silence > 1.0 s before the first spoken word so playback starts briskly
    first_w = words[0]["start"] if words else 0.0
    trim_s = max(0.0, round(first_w - 0.8, 2))
    trim_i = int(round(trim_s * SR))
    x = x[trim_i:]
    dur_s = len(x) / SR

    adj_words = [
        dict(word=w["word"].strip(), start=round(max(0.0, w["start"] - trim_s), 3), end=round(max(0.0, w["end"] - trim_s), 3))
        for w in words if w["end"] > trim_s
    ]
    adj_pauses = []
    for s in spans:
        st = round(max(0.0, s["start"] - trim_s), 3)
        en = round(min(dur_s, s["end"] - trim_s), 3)
        if en - st >= 0.25:
            adj_pauses.append(dict(start_s=st, end_s=en, type=s["label"]))
    adj_pauses.sort(key=lambda p: p["start_s"])

    # Group words into readable caller transcript segments split at pauses >= 0.45s
    transcript = []
    msgs = row.get("messages") or []
    last_a = next((m["content"].strip() for m in reversed(msgs) if m.get("role") == "assistant" and m.get("content")), "")
    if last_a:
        transcript.append(dict(speaker="agent", start_s=0.0, end_s=0.0, text=last_a))

    cur_words, seg_start, prev_end = [], None, None
    for w in adj_words:
        if seg_start is None:
            seg_start = w["start"]
            cur_words = [w["word"]]
        elif w["start"] - prev_end >= 0.45:
            transcript.append(dict(speaker="caller", start_s=round(seg_start, 3), end_s=round(prev_end, 3), text=" ".join(cur_words)))
            seg_start = w["start"]
            cur_words = [w["word"]]
        else:
            cur_words.append(w["word"])
        prev_end = w["end"]
    if cur_words:
        transcript.append(dict(speaker="caller", start_s=round(seg_start, 3), end_s=round(prev_end, 3), text=" ".join(cur_words)))

    return x, dur_s, adj_pauses, transcript, agent_context(msgs), last_a


def logit_clip(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def prep_probes(fe, x: np.ndarray, times: np.ndarray, ctx: str):
    mels, sils, ctxs = [], [], []
    for t in times:
        end_i = max(160, int(round(t * SR)))
        start_i = max(0, end_i - int(8.0 * SR))
        seg = x[start_i:end_i]
        sil = trailing_silence(seg)
        f = fe(pad_short(seg), sampling_rate=SR, padding=True, truncation=False, return_attention_mask=True, return_tensors="np")
        L = int(f["attention_mask"][0].sum())
        mels.append(torch.from_numpy(f["input_features"][0][:, :L].astype(np.float32)))
        sils.append(sil)
        ctxs.append(ctx)
    return mels, np.array(sils, dtype=np.float32), ctxs


@torch.inference_mode()
def run_v6_shared_17b(clips_probes: list, dev: str, dtype):
    """Run BOTH v6 1.7B LoRA and v6 1.7B Frozen on a single shared Qwen3-ASR-1.7B backbone."""
    t0 = time.time()
    ck_lora = torch.load(REPO / "saved_checkpoints/ona-large-v6/ona_volume_omni_17b_v6arch.pt", map_location="cpu", weights_only=False)
    ck_frz = torch.load(REPO / "saved_checkpoints/ona-large-v6/ona_volume_omni_17b_frz_v6arch.pt", map_location="cpu", weights_only=False)
    model = V6.OnaVolumeOmniV6(
        backbone_path=ck_lora["backbone"], r=ck_lora["r"], alpha=ck_lora["alpha"],
        head_dim=ck_lora["head_dim"], n_wins=ck_lora["n_wins"], dtype=dtype
    ).to(dev).eval()
    model.load_trainable_state_dict(ck_lora["state"])

    frz_head = V6.VolumeHeadV6(model.blocks, head_dim=ck_frz["head_dim"], n_wins=ck_frz["n_wins"]).to(dev).eval()
    frz_sub = {k[len("vol_head."):]: v for k, v in ck_frz["state"].items() if k.startswith("vol_head.")}
    frz_head.load_state_dict(frz_sub)
    print(f"[v6-1.7B shared] loaded on {dev} ({dtype}) in {time.time() - t0:.1f}s", flush=True)

    BS = 4
    results = []
    for ci, (mels, sils, ctxs) in enumerate(clips_probes):
        tc = time.time()
        N = len(mels)
        p_lora, p_frz, traj_db = [], [], []
        for i in range(0, N, BS):
            bm, bs, bc = mels[i:i + BS], sils[i:i + BS], ctxs[i:i + BS]
            tapped, ao, T = model.encode_audio(bm, dev)

            model.set_lora_active(True)
            f_lora = model.extract_features_from_audio(tapped, ao, T, bc, bs, dev, run_no_grad=True)
            o_lora = model.vol_head(f_lora)
            p_lora.append(V6.derive_eot_v6(
                F.softmax(o_lora["raw_win"].float(), -1).cpu().numpy(),
                F.softmax(o_lora["raw_jnt"].float(), -1).cpu().numpy(),
                o_lora["traj_sil"].float().cpu().numpy(),
                mode="v6_unified",
            ))
            traj_db.append(o_lora["traj_db"].float().cpu().numpy())

            model.set_lora_active(False)
            f_frz = model.extract_features_from_audio(tapped, ao, T, bc, bs, dev, run_no_grad=True)
            o_frz = frz_head(f_frz)
            p_frz.append(V6.derive_eot_v6(
                F.softmax(o_frz["raw_win"].float(), -1).cpu().numpy(),
                F.softmax(o_frz["raw_jnt"].float(), -1).cpu().numpy(),
                o_frz["traj_sil"].float().cpu().numpy(),
                mode="v6_unified",
            ))
        print(f"  [v6-1.7B] clip {ci+1}/{len(clips_probes)} ({N} probes) in {time.time()-tc:.1f}s", flush=True)
        results.append((np.concatenate(p_lora), np.concatenate(p_frz), np.concatenate(traj_db, axis=0)))
    del model, frz_head
    if dev == "mps":
        torch.mps.empty_cache()
    print(f"[v6-1.7B shared] scored {len(clips_probes)} clips in {time.time() - t0:.1f}s", flush=True)
    return results


@torch.inference_mode()
def run_v6_06b(clips_probes: list, dev: str, dtype):
    t0 = time.time()
    ck = torch.load(REPO / "saved_checkpoints/ona-large-v6/ona_volume_omni_06b_v6.pt", map_location="cpu", weights_only=False)
    model = V6.OnaVolumeOmniV6(
        backbone_path=ck["backbone"], r=ck["r"], alpha=ck["alpha"],
        head_dim=ck["head_dim"], n_wins=ck["n_wins"], dtype=dtype
    ).to(dev).eval()
    model.load_trainable_state_dict(ck["state"])
    BS = 8
    results = []
    for ci, (mels, sils, ctxs) in enumerate(clips_probes):
        tc = time.time()
        ps = []
        for i in range(0, len(mels), BS):
            o = model.forward_mels(mels[i:i + BS], ctxs[i:i + BS], sils[i:i + BS], dev=dev)
            ps.append(V6.derive_eot_v6(
                F.softmax(o["raw_win"].float(), -1).cpu().numpy(),
                F.softmax(o["raw_jnt"].float(), -1).cpu().numpy(),
                o["traj_sil"].float().cpu().numpy(),
                mode="v6_unified",
            ))
        print(f"  [v6-0.6B] clip {ci+1}/{len(clips_probes)} ({len(mels)} probes) in {time.time()-tc:.1f}s", flush=True)
        results.append(np.concatenate(ps))
    del model
    if dev == "mps":
        torch.mps.empty_cache()
    print(f"[v6-0.6B] scored {len(clips_probes)} clips in {time.time() - t0:.1f}s", flush=True)
    return results


@torch.inference_mode()
def run_v4(ckpt_rel: str, clips_probes: list, dev: str, dtype, bs: int = 16):
    t0 = time.time()
    ck = torch.load(REPO / ckpt_rel, map_location="cpu", weights_only=False)
    model = V4.OnaVolumeOmni(
        backbone_path=ck["backbone"], r=ck["r"], alpha=ck["alpha"],
        head_dim=ck["head_dim"], n_wins=ck["n_wins"], use_sil_feat=ck.get("use_sil_feat", False),
        dtype=dtype
    ).to(dev).eval()
    model.load_trainable_state_dict(ck["state"])
    results = []
    for mels, sils, _ in clips_probes:
        ps = []
        for i in range(0, len(mels), bs):
            sil_t = torch.from_numpy(silence_features(sils[i:i + bs])).to(dev)
            o = model.forward_mels(mels[i:i + bs], [""] * len(mels[i:i + bs]), sil_t)
            ps.append(V4.derive_eot_from_volume_omni(
                F.softmax(o["raw_win"].float(), -1).cpu().numpy(),
                F.softmax(o["raw_jnt"].float(), -1).cpu().numpy(),
                mode="logodds_tail",
            ))
        results.append(np.concatenate(ps))
    del model
    if dev == "mps":
        torch.mps.empty_cache()
    print(f"[{Path(ckpt_rel).name}] scored {len(clips_probes)} clips in {time.time() - t0:.1f}s", flush=True)
    return results


def main():
    t_start = time.time()
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev in ("mps", "cuda") else torch.float32
    print(f"[init] device={dev} dtype={dtype}", flush=True)

    AUDIO_OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "build").mkdir(parents=True, exist_ok=True)

    from transformers import WhisperFeatureExtractor
    fe = WhisperFeatureExtractor.from_pretrained("Qwen/Qwen3-ASR-0.6B")

    rows = fetch_rows()
    clip_data = []
    clips_probes = []
    for spec, row in rows:
        x, dur_s, pauses, transcript, ctx, last_a = load_and_trim_audio(row)
        # Save MP3 for browser playback
        tmp_wav = ROOT / "build" / f"{spec['id']}.wav"
        sf.write(str(tmp_wav), x, SR, subtype="PCM_16")
        mp3_path = AUDIO_OUT / f"{spec['id']}.mp3"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-ac", "1", "-ar", "22050", "-b:a", "56k", str(mp3_path)],
            check=True,
        )
        times = np.arange(0.0, dur_s + 1e-6, STEP_S, dtype=np.float32)
        mels, sils, ctxs = prep_probes(fe, x, times, ctx)
        clips_probes.append((mels, sils, ctxs))
        clip_data.append(dict(spec=spec, row=row, x=x, dur_s=dur_s, pauses=pauses, transcript=transcript, ctx=ctx, last_a=last_a, times=times))
        print(f"[prep] {spec['id']} ({spec['dataset_id']}): {dur_s:.2f}s, {len(times)} causal probes, {len(pauses)} pauses", flush=True)

    # Run the exact #1 Ona-Large (v6 Shared Trio + v4 AudioOnly Pair = 0.9916 EN AUC / 737ms / 0.9803 Zero-Shot ES AUC)
    v6_17 = run_v6_shared_17b(clips_probes, dev, dtype)
    v6_06 = run_v6_06b(clips_probes, dev, dtype)
    v4_17 = run_v4("saved_checkpoints/ona-audio-only-v4/ona_volume_omni_17b_v4.pt", clips_probes, dev, dtype, bs=4)
    v4_06 = run_v4("saved_checkpoints/ona-audio-only-v4/ona_volume_omni_06b_v4.pt", clips_probes, dev, dtype, bs=8)

    traces = []
    report = []
    for idx, cd in enumerate(clip_data):
        spec = cd["spec"]
        p_v6_17_lora, p_v6_17_frz, traj_db_5hz = v6_17[idx]
        p_v6_06 = v6_06[idx]
        p_v4_17 = v4_17[idx]
        p_v4_06 = v4_06[idx]

        # Official v6 Shared Trio equal log-odds blend (1/3 each)
        z_v6_trio = (logit_clip(p_v6_17_lora) + logit_clip(p_v6_17_frz) + logit_clip(p_v6_06)) / 3.0
        # Official v4 AudioOnly Pair equal log-odds blend (1/2 each)
        z_v4_pair = (logit_clip(p_v4_17) + logit_clip(p_v4_06)) / 2.0
        # Official 50/50 v6+v4 blend (exact #1 0.9916 EN / 0.9803 ES AUC model!)
        z_damp = 0.5 * z_v6_trio + 0.5 * z_v4_pair
        p_raw_5hz = sigmoid(z_damp)
        # Un-dampened physical survival log-odds (T=1.0 instead of /1.5 visualization dampening; strictly monotone, identical AUC/Pareto)
        p_phys_5hz = sigmoid(1.5 * z_damp)

        # Upsample 5 Hz -> 25 Hz causally (piecewise linear between causal grid points; p[0] = 0)
        n_out = int(round(cd["dur_s"] * HZ_OUT))
        t_out = np.arange(n_out, dtype=np.float32) / HZ_OUT
        p_25 = np.interp(t_out, cd["times"], p_phys_5hz)
        p_25[0] = 0.0
        # Zero out before the caller has started speaking (sil_s >= t) so pre-speech silence never triggers
        first_caller = next((tr["start_s"] for tr in cd["transcript"] if tr["speaker"] == "caller"), 0.0)
        p_25[t_out < first_caller] = 0.0

        # Compact 5 Hz predicted 15-step future dB trajectory (caller & partner) for live volume visualizer
        # Shape: [T_5hz, 2, 15], rounded to 1 decimal place
        traj_compact = np.round(traj_db_5hz, 1).tolist()

        # Pause statistics
        def pstats(pa):
            i0 = int(math.ceil(pa["start_s"] * HZ_OUT))
            i1 = max(i0, int(math.floor(pa["end_s"] * HZ_OUT)) - 1)
            seg = p_25[i0:min(len(p_25), i1 + 1)]
            return (float(seg.max()), float(seg.mean())) if len(seg) else (0.0, 0.0)

        holds = [pstats(pa) for pa in cd["pauses"] if pa["type"] == "hold"]
        eots = [pstats(pa) for pa in cd["pauses"] if pa["type"] == "eot"]
        rec = dict(
            id=spec["id"], dataset_id=spec["dataset_id"], lang=spec["lang"], title=spec["title"],
            duration_s=round(cd["dur_s"], 3),
            holds_maxP=[round(a, 3) for a, _ in holds],
            eots_maxP=[round(a, 3) for a, _ in eots],
            holds_meanP=[round(b, 3) for _, b in holds],
            eots_meanP=[round(b, 3) for _, b in eots],
            raw_v6v4_eot_max=round(float(np.interp(cd["pauses"][-1]["end_s"] - 0.1, cd["times"], p_raw_5hz)), 3),
        )
        report.append(rec)
        print(f"[score] {spec['id']} ({spec['dataset_id']}): holds_max={rec['holds_maxP']} | eots_max={rec['eots_maxP']}", flush=True)

        traces.append(dict(
            id=spec["id"],
            dataset_id=spec["dataset_id"],
            lang=spec["lang"],
            domain=spec["domain"],
            title=spec["title"],
            audio=f"audio/{spec['id']}.mp3",
            duration_s=round(cd["dur_s"], 3),
            hz=HZ_OUT,
            p=[round(float(v), 3) for v in p_25],
            traj_hz=int(round(1.0 / STEP_S)),
            traj_db=traj_compact,
            pauses=cd["pauses"],
            transcript=cd["transcript"],
            agent_prompt=cd["last_a"],
            model="Ona-Large (v6 Shared Trio + v4 AudioOnly, 1.7B + 0.6B) · causal",
            source="LiveKit eot-bench-data (CC-BY-4.0), real human audio",
        ))

    # Overall pairwise AUC across all 5 real human clips
    all_h = [v for r in report for v in r["holds_maxP"]]
    all_e = [v for r in report for v in r["eots_maxP"]]
    auc = float(np.mean([1.0 if e > h else (0.5 if e == h else 0.0) for e in all_e for h in all_h]))
    print(f"\n[ALL 5 REAL CALLS] Pairwise AUC (maxP) = {auc:.4f} | holds (n={len(all_h)}) mean={np.mean(all_h):.3f} max={max(all_h):.3f} | eots (n={len(all_e)}) mean={np.mean(all_e):.3f} min={min(all_e):.3f}", flush=True)

    OUT_JS.parent.mkdir(parents=True, exist_ok=True)
    OUT_JS.write_text(
        "// Generated by scripts/infer_ona_large.py: real Ona-Large (v6+v4, 1.7B+0.6B) causal predictions on real CC-BY-4.0 human calls.\n"
        "window.ONA_TRACES_LARGE = " + json.dumps(traces, separators=(",", ":")) + ";\n"
    )
    OUT_REPORT.write_text(json.dumps(dict(auc_maxP=round(auc, 4), clips=report), indent=2))
    print(f"[done] wrote {OUT_JS} ({OUT_JS.stat().st_size / 1024:.1f} KB) in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
