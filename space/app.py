"""Self-contained FastAPI live inference server for Ona-Large v6 (0.6B, Pure Continuous Volume).
Runs on CPU (free Hugging Face Space: 2 vCPU / 16 GB RAM) or Apple MPS / CUDA GPU.

Endpoints:
  GET  /health        -> status & model readiness
  POST /score         -> accepts browser audio (.webm/.wav/.mp3/.ogg) + optional `context`
                         returns real Ona-Large P(turn over) + 15-step future loudness trajectory (dB)
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ona_volume_omni_v6 as V6
from omni8_model import SR, norm_text, pad_short, trailing_silence

app = FastAPI(title="Ona TurnDesk Live API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE = {"ready": False, "error": None, "model": None, "dev": "cpu", "dtype": "bfloat16"}
LOCK = threading.Lock()


def resolve_ckpt() -> Path:
    local = os.environ.get("ONA_CKPT_PATH", "").strip()
    if local and Path(local).exists():
        return Path(local)
    bundled = Path(__file__).resolve().parent / "ona_volume_omni_06b_v6.pt"
    if bundled.exists():
        return bundled
    repo_id = os.environ.get("ONA_WEIGHTS_REPO", "Eduard-Faus/ona-turndesk-weights")
    filename = os.environ.get("ONA_WEIGHTS_FILE", "ona_volume_omni_06b_v6.pt")
    token = os.environ.get("HF_TOKEN") or None
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, token=token))


def load_model():
    try:
        t0 = time.time()
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.bfloat16
        ckpt_path = resolve_ckpt()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = V6.OnaVolumeOmniV6(
            backbone_path=ck["backbone"],
            r=ck["r"],
            alpha=ck["alpha"],
            head_dim=ck["head_dim"],
            n_wins=ck["n_wins"],
            dtype=dtype,
        ).to(dev).eval()
        model.load_trainable_state_dict(ck["state"])
        STATE.update(ready=True, model=model, dev=dev, dtype=str(dtype), load_s=round(time.time() - t0, 1))
        print(f"[ona-api] Ready on {dev} ({dtype}) in {STATE['load_s']}s", flush=True)
    except Exception as e:
        STATE["error"] = repr(e)
        print(f"[ona-api] Load failed: {e!r}", flush=True)


@app.on_event("startup")
def _startup():
    threading.Thread(target=load_model, daemon=True).start()


def decode_audio_to_16k(raw: bytes, filename: str = "audio.webm") -> np.ndarray:
    ext = Path(filename or "audio.webm").suffix or ".webm"
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / f"in{ext}"
        out = Path(td) / "out.wav"
        inp.write_bytes(raw)
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(inp), "-ac", "1", "-ar", str(SR), "-f", "wav", str(out)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0 or not out.exists():
            raise HTTPException(status_code=400, detail=f"Audio decode failed: {r.stderr[:200]}")
        x, sr = sf.read(str(out), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        return x


def _score_segments(model, dev: str, segments: list[np.ndarray], ctx: str):
    mels, sils, ctxs = [], [], []
    fe = model.fe
    for seg in segments:
        sil = trailing_silence(seg)
        f = fe(pad_short(seg), sampling_rate=SR, padding=True, truncation=False, return_attention_mask=True, return_tensors="np")
        L = int(f["attention_mask"][0].sum())
        mels.append(torch.from_numpy(f["input_features"][0][:, :L].astype(np.float32)))
        sils.append(sil)
        ctxs.append(ctx)
    with LOCK, torch.inference_mode():
        o = model.forward_mels(mels, ctxs, np.array(sils, dtype=np.float32), dev=dev)
        rw = F.softmax(o["raw_win"].float(), -1).cpu().numpy()
        rj = F.softmax(o["raw_jnt"].float(), -1).cpu().numpy()
        ts = o["traj_sil"].float().cpu().numpy()
        tdb = o["traj_db"].float().cpu().numpy()
    p_raw = V6.derive_eot_v6(rw, rj, ts, mode="v6_unified")
    eps = 1e-4
    pc = np.clip(p_raw, eps, 1.0 - eps)
    z_phys = 1.5 * np.log(pc / (1.0 - pc))
    p_eot = 1.0 / (1.0 + np.exp(-np.clip(z_phys, -20.0, 20.0)))
    return p_eot, p_raw, sils, tdb


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok" if STATE["ready"] else ("error" if STATE["error"] else "loading"),
        "ready": STATE["ready"],
        "model": "Ona-Large v6 (Qwen3-ASR-0.6B LoRA · Pure Continuous Volume)",
        "device": STATE["dev"],
        "error": STATE["error"],
    }


@app.post("/score")
async def score(
    file: UploadFile = File(...),
    context: str = Form(""),
    mode: str = Form("end"),
):
    if not STATE["ready"]:
        raise HTTPException(status_code=503, detail="Model is still warming up (~15s). Please retry.")
    raw = await file.read()
    if not raw or len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Audio file empty or >15 MB")
    t0 = time.time()
    x = decode_audio_to_16k(raw, file.filename or "audio.webm")
    dur_s = len(x) / SR
    ctx = norm_text(context)
    model, dev = STATE["model"], STATE["dev"]

    if mode == "trace":
        # Score at 2 Hz across up to 16 s for uploaded clips
        x = x[: int(16.0 * SR)]
        dur_s = len(x) / SR
        times = np.arange(0.5, dur_s + 1e-6, 0.5, dtype=np.float32)
        if len(times) == 0:
            times = np.array([dur_s], dtype=np.float32)
        segs = [x[max(0, int(t * SR) - int(8.0 * SR)) : max(160, int(t * SR))] for t in times]
        p_eot, p_raw, sils, tdb = _score_segments(model, dev, segs, ctx)
        return {
            "mode": "trace",
            "model": "Ona-Large v6 (0.6B)",
            "duration_s": round(dur_s, 2),
            "times_s": [round(float(t), 2) for t in times],
            "p_eot": [round(float(v), 3) for v in p_eot],
            "p_raw": [round(float(v), 3) for v in p_raw],
            "traj_db_end": {
                "caller": [round(float(v), 1) for v in tdb[-1, 0]],
                "partner": [round(float(v), 1) for v in tdb[-1, 1]],
            },
            "latency_ms": round((time.time() - t0) * 1000),
        }

    # Default: score the final causal 8.0s window (live microphone check)
    seg = x[-int(8.0 * SR) :]
    p_eot, p_raw, sils, tdb = _score_segments(model, dev, [seg], ctx)
    return {
        "mode": "end",
        "model": "Ona-Large v6 (0.6B)",
        "duration_s": round(dur_s, 2),
        "sil_s": round(float(sils[0]), 2),
        "p_eot": round(float(p_eot[0]), 3),
        "p_raw": round(float(p_raw[0]), 3),
        "traj_db_caller": [round(float(v), 1) for v in tdb[0, 0]],
        "traj_db_partner": [round(float(v), 1) for v in tdb[0, 1]],
        "latency_ms": round((time.time() - t0) * 1000),
    }
