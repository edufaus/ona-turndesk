"""Real-time 25 Hz Full-Duplex WebSocket Server for Ona-36M (ona_volume_v3.pt).

Runs on CPU (free Hugging Face Space: 2 vCPU, 16 GB RAM) or Apple MPS / CUDA:
  - Streams 40 ms (640 samples, int16 PCM @ 16 kHz) mic frames over WS /ws
  - Runs Silero VAD (with speaker-to-mic echo guard) + causal prosody + fine-tuned Mimi + IncrementalOnaVolume
  - Feeds precomputed looping agent speech (blah / clinic) as Channel 2 (0 ms Mimi overhead!)
  - Outputs real-time:
      * "agent_start" -> triggers browser "Agent starts speaking" + looping audio track
      * "tick"        -> live p_eot, agent_gain_db, linear GainNode level, ducking state
      * "agent_yield" -> triggers instant agent stop when caller interrupts
"""
from __future__ import annotations

import bisect
import json
import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ona_vol_v2 as V2
import ona_vol_v3 as V3

SR = 16000
HOP = 640          # 40 ms @ 16 kHz (25 Hz)
RS_DELAY = 48      # resample_poly(3, 2) causal alignment
MIMI_CTX_TICKS = 28  # 1.12 s rolling causal context (~39 ms on 2-vCPU CPU)

app = FastAPI(title="Ona-36M Live Full-Duplex API", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ENGINE = {
    "ready": False,
    "error": None,
    "dev": "cpu",
    "net": None,
    "mimi": None,
    "loops": {},       # name -> {"pcm": np.ndarray, "mimi": [Tensor], "vad": np.ndarray}
    "zero_mimi": torch.zeros(512, dtype=torch.float32),
    "load_s": 0.0,
}
MIMI_LOCK = threading.Lock()


class StreamVad:
    def __init__(self):
        from silero_vad import load_silero_vad
        self.m = load_silero_vad().eval()
        self.buf = np.zeros(0, np.float32)
        self.p = 0.0

    def reset(self):
        self.m.reset_states()
        self.buf = np.zeros(0, np.float32)
        self.p = 0.0

    def __call__(self, x: np.ndarray) -> float:
        self.buf = np.concatenate([self.buf, np.asarray(x, np.float32)])
        while len(self.buf) >= 512:
            with torch.inference_mode():
                self.p = float(self.m(torch.from_numpy(self.buf[:512].copy()), SR))
            self.buf = self.buf[512:]
        return self.p


class SteadyRef:
    def __init__(self, init=math.log(0.05)):
        self.win = []
        self.buf = deque()
        self.cur = init
        self.n = 0

    def step(self, lr: float, voiced: bool) -> float:
        if voiced:
            self.n += 1
            x = float(lr)
            self.cur = x if self.n == 1 else 0.98 * self.cur + 0.02 * x
            bisect.insort(self.win, x)
            self.buf.append(x)
            if len(self.buf) > 250:
                self.win.pop(bisect.bisect_left(self.win, self.buf.popleft()))
        return self.cur if self.n < 30 else self.win[len(self.win) // 2]


class ProsodyTracker:
    """Exact 12-d causal speaker-relative prosody matching Ona-36M training."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.st = SteadyRef()
        self.lref = math.log(0.05)
        self.env = 0.0
        self.prev_le = 0.0
        self.prev_db = 0.0
        self.prev_x = np.zeros(HOP, np.float32)
        self.f0m = math.log2(160.0)
        self.f0seen = False
        self.prev_f0 = 0.0
        self.run_v = 0
        self.run_s = 0
        self.vhist = deque(maxlen=50)
        self.first = True

    def step(self, x: np.ndarray, voiced: bool) -> np.ndarray:
        x = np.asarray(x, np.float32)
        rms = float(np.sqrt(np.mean(x * x)))
        lr = math.log(max(rms, 1e-5))
        self.lref = self.st.step(lr, voiced)
        ref = math.exp(self.lref)
        db = 20.0 * (lr - self.lref) / math.log(10.0)
        db_c = max(-30.0, min(20.0, db)) / 20.0
        ddb_c = 0.0 if self.first else (db_c - self.prev_db)
        r = rms / ref
        self.env = max(r, self.env * 0.7165313)
        le = math.log1p(self.env)
        dle = 0.0 if self.first else (le - self.prev_le)
        w = np.concatenate([self.prev_x, x])
        w = w - w.mean()
        S = np.abs(np.fft.rfft(w, n=2048)) ** 2
        rr = np.fft.irfft(S, n=2048)[:400]
        rr = rr / max(float(rr[0]), 1e-9)
        seg = rr[40:320]
        lag = int(np.argmax(seg)) + 40
        pk = float(seg[lag - 40])
        f0 = math.log2(float(SR) / lag)
        vo = pk > 0.45
        if vo:
            self.f0m = f0 if not self.f0seen else 0.98 * self.f0m + 0.02 * f0
            self.f0seen = True
        f0_rel = (f0 - self.f0m) if vo else 0.0
        df0 = 0.0 if self.first else (f0_rel - self.prev_f0)
        self.run_v = self.run_v + 1 if voiced else 0
        self.run_s = 0 if voiced else self.run_s + 1
        self.vhist.append(1.0 if voiced else 0.0)
        fr = lambda n: sum(list(self.vhist)[-n:]) / n
        pros = np.array([
            db_c, ddb_c, le, dle, max(0.0, min(1.0, pk)), f0_rel, df0,
            math.log1p(self.run_v * 0.04), math.log1p(self.run_s * 0.04),
            fr(12), fr(25), fr(50),
        ], np.float32)
        self.prev_x = x.copy()
        self.prev_db = db_c
        self.prev_le = le
        self.prev_f0 = f0_rel
        self.first = False
        return pros


class MimiFast:
    """0-lookahead streaming Mimi encoder with Ona-36M fine-tuned top-2 layers."""

    def __init__(self, mimi_top_sd, dev: str):
        from transformers import MimiModel
        self.dev = dev
        self.m = MimiModel.from_pretrained("kyutai/mimi").to(dev).eval()
        self._v5_api = hasattr(self.m.encoder, "encoder_transformer")
        if self._v5_api:
            self.tr = self.m.encoder.encoder_transformer
            self.ds = self.m.encoder.downsample
        else:
            self.tr = self.m.encoder_transformer
            self.ds = self.m.downsample
        if mimi_top_sd:
            self.ds.load_state_dict({k: v.to(dev) for k, v in mimi_top_sd["downsample"].items()})
            for idx_s, lsd in mimi_top_sd["layers"].items():
                self.tr.layers[int(idx_s)].load_state_dict({k: v.to(dev) for k, v in lsd.items()})

    @torch.inference_mode()
    def encode_seq(self, wav16: np.ndarray) -> torch.Tensor:
        w24 = resample_poly(wav16.astype(np.float32), 3, 2).astype(np.float32)
        if len(w24) > RS_DELAY:
            w24 = np.concatenate([np.zeros(RS_DELAY, np.float32), w24[:-RS_DELAY]])
        z = torch.from_numpy(w24)[None, None].to(self.dev)
        if self._v5_api:
            lat = self.m.encoder(z).latents
        else:
            h = self.m.encoder(z).transpose(1, 2)
            h = self.tr(h, use_cache=False)[0].transpose(1, 2)
            lat = self.ds(h)
        return lat[0].float().cpu()  # [512, T_12.5hz]


def resolve_ckpt() -> Path:
    local = os.environ.get("ONA_36M_CKPT", "").strip()
    if local and Path(local).exists():
        return Path(local)
    bundled = HERE / "ona_volume_v3.pt"
    if bundled.exists():
        return bundled
    repo_id = os.environ.get("ONA_WEIGHTS_REPO", "Eduard-Faus/ona-turndesk-weights")
    filename = os.environ.get("ONA_WEIGHTS_FILE", "ona_volume_v3.pt")
    token = os.environ.get("HF_TOKEN") or None
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, token=token))


def precompute_loop(mimi: MimiFast, wav_path: Path) -> dict:
    x, sr = sf.read(str(wav_path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, f"expected 16kHz, got {sr}"
    n_ticks = len(x) // HOP
    x = x[: n_ticks * HOP].copy()
    # Precompute 12.5 Hz Mimi latents -> repeat 2x to 25 Hz
    lat12 = mimi.encode_seq(x)  # [512, T12]
    mimi_25 = []
    for t in range(n_ticks):
        j = min(lat12.shape[1] - 1, t // 2)
        mimi_25.append(lat12[:, j].clone())
    # Precompute VAD flags for agent dry channel
    vad = StreamVad()
    vflags = np.array([vad(x[t * HOP : (t + 1) * HOP]) > 0.45 for t in range(n_ticks)], dtype=bool)
    return {"pcm": x, "mimi": mimi_25, "vad": vflags, "n_ticks": n_ticks}


def load_all():
    try:
        t0 = time.time()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 2))
        ckpt_path = resolve_ckpt()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg", {})
        net = V3.OnaVolumeV3(**{k: v for k, v in cfg.items() if k in ("d", "h", "lower", "upper")}).to(dev).eval()
        net.load_state_dict(ck["weights"])
        mimi = MimiFast(ck.get("mimi_top"), dev=dev)
        loops = {}
        for name in ("blah", "clinic"):
            lp = HERE / "loops" / f"{name}.wav"
            if lp.exists():
                loops[name] = precompute_loop(mimi, lp)
        ENGINE.update(
            ready=True, dev=dev, net=net, mimi=mimi, loops=loops,
            zero_mimi=mimi.encode_seq(np.zeros(MIMI_CTX_TICKS * HOP, np.float32))[:, -1],
            load_s=round(time.time() - t0, 1),
        )
        print(f"[ona-36m-ws] Ready on {dev} in {ENGINE['load_s']}s (loops={list(loops.keys())})", flush=True)
    except Exception as e:
        ENGINE["error"] = repr(e)
        print(f"[ona-36m-ws] Failed to load: {e!r}", flush=True)


@app.on_event("startup")
def _startup():
    threading.Thread(target=load_all, daemon=True).start()


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok" if ENGINE["ready"] else ("error" if ENGINE["error"] else "loading"),
        "ready": ENGINE["ready"],
        "model": "Ona-36M (ona_volume_v3.pt · 25 Hz full-duplex)",
        "device": ENGINE["dev"],
        "loops": list(ENGINE["loops"].keys()),
        "load_s": ENGINE["load_s"],
        "error": ENGINE["error"],
    }


@app.websocket("/ws")
async def ws_duplex(ws: WebSocket):
    await ws.accept()
    if not ENGINE["ready"]:
        await ws.send_json({"type": "error", "message": "Ona-36M is still warming up (~15s). Please retry."})
        await ws.close()
        return

    dev = ENGINE["dev"]
    inc = V2.IncrementalOnaVolume(ENGINE["net"], device=dev)
    vad_u = StreamVad()
    snd_u = ProsodyTracker()
    snd_a = ProsodyTracker()
    mimi_buf = deque([np.zeros(HOP, np.float32) for _ in range(MIMI_CTX_TICKS)], maxlen=MIMI_CTX_TICKS)
    mimi_u_last = ENGINE["zero_mimi"].clone()
    zero_mimi = ENGINE["zero_mimi"]

    cfg = {
        "thr": 0.62,
        "loop": "blah" if "blah" in ENGINE["loops"] else next(iter(ENGINE["loops"]), "blah"),
        "echo_rms": 0.015,
        "alpha": 0.5,
    }

    tick_i = 0
    mimi_stride = 2  # adaptive: 2 on fast CPU/GPU, increases to 3-4 if CPU is busy
    floor_held = False
    agent_tick = 0
    held_ticks = 0
    spoken_u = 0
    quiet_ticks = 0
    user_ov_ticks = 999
    user_ov_spoken = 0
    yield_streak = 0
    smooth_gain_db = 0.0

    def reset_state():
        nonlocal tick_i, floor_held, agent_tick, held_ticks, spoken_u, quiet_ticks
        nonlocal user_ov_ticks, user_ov_spoken, yield_streak, smooth_gain_db, mimi_u_last
        inc.reset()
        vad_u.reset()
        snd_u.reset()
        snd_a.reset()
        mimi_buf.clear()
        for _ in range(MIMI_CTX_TICKS):
            mimi_buf.append(np.zeros(HOP, np.float32))
        mimi_u_last = zero_mimi.clone()
        tick_i = 0
        floor_held = False
        agent_tick = 0
        held_ticks = 0
        spoken_u = 0
        quiet_ticks = 0
        user_ov_ticks = 999
        user_ov_spoken = 0
        yield_streak = 0
        smooth_gain_db = 0.0

    await ws.send_json({"type": "ready", "model": "Ona-36M", "device": dev, "loops": list(ENGINE["loops"].keys())})

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                data = json.loads(msg["text"])
                t = data.get("type")
                if t == "config":
                    if "thr" in data:
                        cfg["thr"] = max(0.25, min(0.95, float(data["thr"])))
                    if "loop" in data and data["loop"] in ENGINE["loops"]:
                        cfg["loop"] = data["loop"]
                    if "echo_rms" in data:
                        cfg["echo_rms"] = max(0.002, min(0.08, float(data["echo_rms"])))
                    if "alpha" in data:
                        cfg["alpha"] = max(0.1, min(0.9, float(data["alpha"])))
                elif t == "reset":
                    reset_state()
                    await ws.send_json({"type": "reset_ok"})
                elif t == "force_agent":
                    floor_held = True
                    agent_tick = 0
                    held_ticks = 0
                    yield_streak = 0
                    user_ov_ticks = 999
                    user_ov_spoken = 0
                    smooth_gain_db = 0.0
                    spoken_u = 0
                    quiet_ticks = 0
                    await ws.send_json({"type": "agent_start", "loop": cfg["loop"], "reason": "manual"})
                continue

            raw = msg.get("bytes")
            if not raw or len(raw) < HOP * 2:
                continue

            t0 = time.perf_counter()
            u = np.frombuffer(raw[: HOP * 2], dtype=np.int16).astype(np.float32) / 32768.0
            rms_u = float(np.sqrt(np.mean(u * u)))
            vad_p = vad_u(u)

            # Speaker-to-mic echo guard while agent audio is playing out loud
            if floor_held:
                vo_u = (vad_p > 0.65) and (rms_u > cfg["echo_rms"])
            else:
                vo_u = (vad_p > 0.48) and (rms_u > 0.004)

            pros_u = snd_u.step(u, vo_u)
            mimi_buf.append(u)
            tick_i += 1

            # Update Mimi latent causally on stride (adapts automatically on slower shared CPUs)
            if tick_i % mimi_stride == 1:
                w_m = np.concatenate(list(mimi_buf))
                with MIMI_LOCK:
                    mimi_u_last = ENGINE["mimi"].encode_seq(w_m)[:, -1]

            # Dry looping agent audio + precomputed Mimi latent on Channel 2 (0 ms compute!)
            loop_data = ENGINE["loops"].get(cfg["loop"])
            if floor_held and loop_data is not None:
                ti = agent_tick % loop_data["n_ticks"]
                ia = loop_data["pcm"][ti * HOP : (ti + 1) * HOP]
                a_mimi = loop_data["mimi"][ti]
                vo_a = bool(loop_data["vad"][ti])
                agent_tick += 1
            else:
                ia = np.zeros(HOP, np.float32)
                a_mimi = zero_mimi
                vo_a = False
            pros_a = snd_a.step(ia, vo_a)

            vout = inc.step(
                u, mimi_u_last, pros_u, vo_u, snd_u.lref,
                ia, a_mimi, pros_a, vo_a, snd_a.lref,
                has_partner=True, alpha_agent=cfg["alpha"],
            )
            p_eot = float(vout["p_eot_mono"])
            p_int = float(vout["p_int_user"])
            raw_vol_db = float(vout["agent_gain_db"])

            if vo_u:
                spoken_u += 1
                quiet_ticks = 0
                if floor_held:
                    user_ov_ticks = 0
                    user_ov_spoken += 1
            else:
                quiet_ticks += 1
                if floor_held:
                    user_ov_ticks += 1
                    if user_ov_ticks > 18:
                        user_ov_spoken = 0
            held_ticks = held_ticks + 1 if floor_held else 0

            # Live continuous voice modulation (GainNode target in dB) when user overlaps agent
            user_overlapping = floor_held and (user_ov_spoken >= 2) and (user_ov_ticks <= 18)
            target_db = min(0.0, raw_vol_db) if user_overlapping else 0.0
            k_s = 0.38 if target_db < smooth_gain_db else 0.18
            smooth_gain_db = (1.0 - k_s) * smooth_gain_db + k_s * target_db
            gain_db = smooth_gain_db

            yielded = False
            if user_overlapping and held_ticks >= 8:
                if (gain_db <= -16.5 and user_ov_spoken >= 4) or (gain_db <= -10.0 and user_ov_spoken >= 12):
                    yield_streak += 1
                else:
                    yield_streak = 0
                if yield_streak >= 3:
                    yielded = True
                    floor_held = False
                    held_ticks = 0
                    yield_streak = 0
                    user_ov_ticks = 999
                    user_ov_spoken = 0
                    smooth_gain_db = 0.0
                    await ws.send_json({"type": "agent_yield", "gain_db": round(gain_db, 1), "p_int": round(p_int, 3)})

            # Turn-end trigger: "Agent starts speaking"
            started = False
            if (not floor_held) and (not yielded) and spoken_u >= 4:
                thr = cfg["thr"]
                if (quiet_ticks >= 5 and p_eot >= thr) or (quiet_ticks >= 25 and p_eot >= max(0.32, thr - 0.22)) or (quiet_ticks >= 42):
                    floor_held = True
                    started = True
                    agent_tick = 0
                    held_ticks = 0
                    yield_streak = 0
                    user_ov_ticks = 999
                    user_ov_spoken = 0
                    smooth_gain_db = 0.0
                    spoken_u = 0
                    await ws.send_json({
                        "type": "agent_start",
                        "loop": cfg["loop"],
                        "p_eot": round(p_eot, 3),
                        "quiet_ms": quiet_ticks * 40,
                    })

            level = float(np.clip(10.0 ** (min(0.0, gain_db) / 20.0), 0.02, 1.0)) if floor_held else 0.0
            tick_ms = int(round((time.perf_counter() - t0) * 1000))
            if tick_i % 25 == 0 and tick_ms > 55 and mimi_stride < 4:
                mimi_stride += 1

            await ws.send_json({
                "type": "tick",
                "p_eot": round(p_eot, 3),
                "p_int": round(p_int, 3),
                "gain_db": round(gain_db, 1),
                "level": round(level, 3),
                "vo_u": bool(vo_u),
                "rms_u": round(rms_u, 4),
                "floor_held": floor_held,
                "ducking": bool(floor_held and gain_db < -2.5),
                "started": started,
                "yielded": yielded,
                "quiet_ms": quiet_ticks * 40,
                "tick_ms": tick_ms,
            })
    except WebSocketDisconnect:
        pass
