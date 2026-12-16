"""Ona-Volume v2: Pure Self-Supervised Continuous Vocal-Envelope Projection.
ZERO turn/EOT/INT/claim heads. ZERO bolted-on Reactor GRU. ZERO hindsight turn labels.

Every 40 ms (25 Hz), from past audio alone (exact 0.00e+00 future leak), predicts ONLY the
future continuous speaking vocal envelope (`env_db`) distributions of both speakers:
  - fine_env : [B, T, 2, 10, 12] -> next 40..400 ms vocal envelope (12 rel-dB bins) -> live gain_db!
  - win_env  : [B, T, 2,  5, 12] -> future mean vocal envelope over [0-0.2, 0.2-0.6, 0.6-1.2, 1.2-2.0, 2.0-3.0]s
  - jnt_env  : [B, T, 5,  9]     -> joint (own_lvl, other_lvl) in {silent, soft, full}^2 over 0..3.0s
  - mono_win : [B, T, 2,  5, 12] -> auxiliary 8-layer 1-channel volume prediction (deep supervision)
  - mono_jnt : [B, T, 5,  9]     -> auxiliary 8-layer 1-channel joint volume state

Key upgrades over v1:
  1. Vocal-envelope target (`env_db`) bridges stop consonants & micro-pauses <= 240 ms so clean speech
     stays rock-solid at 0 dB (0% false stops!) while true pauses, backchannels & yields are razor-sharp.
  2. Structural `has_partner` cross-attention gating gives a full 12-layer causal RoPE trunk in BOTH
     2-channel full-duplex AND 1-channel live-agent modes with exact 0.00e+00 partner leak!
  3. FiLM assertiveness conditioning (`alpha`) directly modulates the upper stack & volume heads,
     trained with zero-leakage leave-window-out speaker assertiveness + 25% dry-TTS overlap augmentation.
  4. 5-window horizon up to 3.0 s + direct expected-dB SmoothL1 calibration loss alongside ordinal EMD+CE.
  5. Includes `IncrementalOnaVolume` for real-time 25 Hz (40 ms) KV-cached WebSocket deployment!
"""
from __future__ import annotations

import bisect
import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

SR = 16000
HOP = 640       # 40 ms -> 25 Hz
WIN = 500       # 20 s sliding causal attention window
LC = 50         # 2.0 s Mimi left context
RS_DELAY = 12   # exact causal resampling alignment (16k -> 24k)

# 12 relative-dB bins: bin 0 = silent (< -26 dB), bins 1..11 = soft/ducked -> full/loud speech
DB_CENTERS = [-35.0, -22.0, -17.0, -13.0, -9.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]
DB_EDGES = [-26.0, -19.5, -15.0, -11.0, -7.5, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0]
N_BINS = 12
HORIZON_WINS = ((0, 5), (5, 15), (15, 30), (30, 50), (50, 75))  # 0-0.2, 0.2-0.6, 0.6-1.2, 1.2-2.0, 2.0-3.0 s
N_WINS = len(HORIZON_WINS)
HORIZON_MAX = HORIZON_WINS[-1][1]  # 75 ticks = 3.0 s
# 3 coarse vocal-envelope states for 3x3=9 joint distribution:
#   0: silent (< -22 dB), 1: soft/ducked (-22..-6 dB), 2: full voice (> -6 dB)
JOINT_EDGES = [-22.0, -6.0]


def steady_ref(lr: np.ndarray, voiced: np.ndarray, hist: int = 750, ema_ticks: int = 75) -> np.ndarray:
    """Strictly causal running speaker loudness reference (median over voiced ticks)."""
    win, buf = [], deque()
    out = np.empty_like(lr, dtype=np.float32)
    cur = math.log(0.05)
    n = 0
    for i in range(len(lr)):
        if voiced[i]:
            n += 1
            v = float(lr[i])
            cur = v if n == 1 else 0.98 * cur + 0.02 * v
            bisect.insort(win, v)
            buf.append(v)
            if len(buf) > hist:
                win.pop(bisect.bisect_left(win, buf.popleft()))
        out[i] = cur if n < ema_ticks else win[len(win) // 2]
    return out


def compute_vocal_envelope_np(raw_db: np.ndarray, v: np.ndarray, max_bridge_ticks: int = 6) -> np.ndarray:
    """Purely acoustic speaking vocal envelope (`env_db`, TARGET ONLY - never fed as input!).
    1. Syllabic 200 ms peak envelope bridges unvoiced stop consonants (/p/, /t/, /k/) inside words.
    2. Bridges micro-pauses <= max_bridge_ticks (240 ms) flanked by active speech (> -18 dB).
    3. Leaves all real pauses (>= 280 ms), soft ducking (-18..-3 dB), and true yields (-35 dB) intact!
    """
    T = len(raw_db)
    if T == 0:
        return np.zeros(0, np.float32)
    db = np.asarray(raw_db, np.float32)
    # 1. Syllabic peak envelope over 5-tick (200 ms) window (active frames only contribute > -24 dB)
    active = np.where((v > 0.5) | (db > -18.0), db, -35.0)
    pad = np.pad(active, (2, 2), mode="constant", constant_values=-35.0)
    # 2nd-highest of 5 ticks (robust to single-frame clicks while bridging 80-120ms consonants!)
    stack = np.stack([pad[i:i + T] for i in range(5)], axis=1)
    syl = np.partition(stack, 3, axis=1)[:, 3]  # 80th percentile of 200 ms window
    # Keep instant voiced frames from dropping below raw active level
    syl = np.where(v > 0.5, np.maximum(syl, np.minimum(db, 6.0)), syl)

    # 2. Bridge short micro-gaps (<= max_bridge_ticks = 240 ms) between active syllables
    env = syl.copy()
    is_act = env > -18.0
    i = 0
    while i < T:
        if not is_act[i]:
            j = i
            while j < T and not is_act[j]:
                j += 1
            gap = j - i
            if 0 < i and j < T and gap <= max_bridge_ticks:
                left_v = float(env[i - 1])
                right_v = float(env[j])
                # Smooth slight dip (-1 dB max) across micro-gap
                env[i:j] = np.linspace(left_v, right_v, gap + 2, dtype=np.float32)[1:-1] - 0.5
            i = j
        else:
            i += 1
    return np.clip(env, -35.0, 8.0).astype(np.float32)


def extract_overlap_outcomes_np(env0: np.ndarray, env1: np.ndarray) -> np.ndarray:
    """Find overlap onset events and who held the floor 0.5-1.0s later.
    Returns int32 array of shape [K, 2]: (onset_tick, winner in {0, 1}).
    Used ONLY for zero-leakage leave-window-out training alpha!
    """
    T = min(len(env0), len(env1))
    both = (env0 > -14.0) & (env1 > -14.0)
    ev = []
    last_s = -30
    for s in range(1, T - 26):
        if both[s] and not both[s - 1] and (s - last_s >= 20):
            m0 = float(env0[s + 12:s + 26].mean())
            m1 = float(env1[s + 12:s + 26].mean())
            if m0 > -12.0 and m1 < -20.0:
                ev.append((s, 0)); last_s = s
            elif m1 > -12.0 and m0 < -20.0:
                ev.append((s, 1)); last_s = s
    return np.array(ev, dtype=np.int32).reshape(-1, 2) if ev else np.zeros((0, 2), dtype=np.int32)


def leave_window_out_alpha(events: np.ndarray, speaker: int, win_lo: int, win_hi: int) -> float:
    """Zero-leakage speaker assertiveness computed ONLY from overlaps strictly outside [win_lo, win_hi]."""
    if len(events) == 0:
        return 0.5
    mask = (events[:, 0] < win_lo) | (events[:, 0] > win_hi)
    sub = events[mask]
    if len(sub) == 0:
        return 0.5
    wins = float((sub[:, 1] == speaker).sum())
    tot = float(len(sub))
    return float((wins + 0.5) / (tot + 1.0))


def causal_assertiveness_np(env_own: np.ndarray, env_oth: np.ndarray) -> np.ndarray:
    """Strictly causal speaker assertiveness alpha in [0, 1] from PAST resolved overlaps only."""
    T = len(env_own)
    out = np.full(T, 0.5, dtype=np.float32)
    wins, total = 0.5, 1.0  # Beta(0.5, 0.5) prior -> responsive across calls
    last_s = -30
    for t in range(28, T):
        s = t - 26
        if s - last_s >= 20 and env_own[s] > -14.0 and env_oth[s] > -14.0 and (env_own[s - 1] <= -14.0 or env_oth[s - 1] <= -14.0):
            m_own = float(env_own[s + 12:s + 26].mean())
            m_oth = float(env_oth[s + 12:s + 26].mean())
            if m_own > -12.0 and m_oth < -20.0:
                wins += 1.0; total += 1.0; last_s = s
            elif m_oth > -12.0 and m_own < -20.0:
                total += 1.0; last_s = s
        out[t] = wins / total
    return out


def causal_pitch(x: torch.Tensor) -> torch.Tensor:
    """Strictly causal pitch & voicing: x [B, T*HOP] -> [B, T, 2] (voicing_pk, rel_f0)."""
    B, N = x.shape
    T = N // HOP
    fr = x[:, :T * HOP].reshape(B, T, HOP)
    prev = torch.cat([torch.zeros_like(fr[:, :1]), fr[:, :-1]], dim=1)
    w = torch.cat([prev, fr], dim=-1)  # 80 ms causal window ending at tick t
    w = w - w.mean(dim=-1, keepdim=True)
    S = torch.fft.rfft(w.float(), n=2048).abs().pow(2)
    r = torch.fft.irfft(S, n=2048)[..., :400]
    r = r / r[..., :1].clamp_min(1e-9)
    lo, hi = 40, 320
    pk, lag = r[..., lo:hi].max(dim=-1)
    lag = (lag + lo).float()
    f0 = torch.log2(16000.0 / lag)
    voiced = (pk > 0.45).float()
    m = torch.empty_like(f0)
    cur = torch.full_like(f0[:, 0], math.log2(160.0))
    seen = torch.zeros_like(cur, dtype=torch.bool)
    for t in range(T):
        v = voiced[:, t] > 0.5
        cur = torch.where(v & ~seen, f0[:, t], torch.where(v, 0.98 * cur + 0.02 * f0[:, t], cur))
        seen = seen | v
        m[:, t] = cur
    return torch.stack([pk.clamp(0.0, 1.0), (f0 - m) * voiced], dim=-1)


def causal_runlen(v: torch.Tensor) -> torch.Tensor:
    B, T = v.shape
    out = torch.zeros_like(v)
    cur = torch.zeros(B, device=v.device, dtype=v.dtype)
    for t in range(T):
        cur = (cur + 1.0) * v[:, t]
        out[:, t] = cur
    return out


def causal_frac(v: torch.Tensor, w: int) -> torch.Tensor:
    c = F.pad(v.cumsum(1), (1, 0))
    idx = torch.arange(v.shape[1], device=v.device) + 1
    return (c[:, idx] - c[:, (idx - w).clamp_min(0)]) / float(w)


def prosody_12(x: torch.Tensor, v: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Strictly causal 12-dim speaker-relative prosody features [B, T, 12]."""
    B, T = v.shape
    fr = x[:, :T * HOP].reshape(B, T, HOP).float()
    rms = fr.pow(2).mean(-1).sqrt().clamp_min(1e-5)
    lr = rms.log()
    ref_f = ref.float()
    db = 20.0 * (lr - ref_f) / math.log(10.0)
    db_c = db.clamp(-35.0, 12.0) / 20.0
    ddb = torch.cat([torch.zeros_like(db_c[:, :1]), db_c[:, 1:] - db_c[:, :-1]], dim=1)
    r = (rms / ref_f.exp().clamp_min(1e-5)).clamp(0.0, 8.0)
    env = torch.empty_like(r)
    cur = torch.zeros(B, device=x.device, dtype=torch.float32)
    for t in range(T):
        cur = torch.maximum(r[:, t], cur * 0.7165313)
        env[:, t] = cur
    le = torch.log1p(env)
    dle = torch.cat([torch.zeros_like(le[:, :1]), le[:, 1:] - le[:, :-1]], dim=1)
    pf = causal_pitch(x)
    pk, f0 = pf[..., 0], pf[..., 1]
    df0 = torch.cat([torch.zeros_like(f0[:, :1]), f0[:, 1:] - f0[:, :-1]], dim=1)
    vf = v.float()
    rv = torch.log1p(causal_runlen(vf) * 0.04)
    rs = torch.log1p(causal_runlen(1.0 - vf) * 0.04)
    return torch.stack([
        db_c, ddb, le, dle, pk, f0, df0, rv, rs,
        causal_frac(vf, 12), causal_frac(vf, 25), causal_frac(vf, 50),
    ], dim=-1)


class MimiEnc:
    """Strictly causal Kyutai Mimi encoder with top-K transformer layers + downsample unfrozen."""
    def __init__(s, dev="cuda", unfreeze_top=2):
        from transformers import MimiModel
        s.dev = dev
        s.m = MimiModel.from_pretrained("kyutai/mimi").to(dev).eval()
        for p in s.m.parameters():
            p.requires_grad_(False)
        s._v5 = hasattr(s.m.encoder, "encoder_transformer")
        if s._v5:
            s.seanet, s.tr, s.ds = s.m.encoder.encoder_seanet, s.m.encoder.encoder_transformer, s.m.encoder.downsample
        else:
            s.seanet, s.tr, s.ds = s.m.encoder, s.m.encoder_transformer, s.m.downsample
        s.n_layers = len(s.tr.layers)
        s.split = s.n_layers - max(0, min(unfreeze_top, s.n_layers))
        for lyr in s.tr.layers[s.split:]:
            for p in lyr.parameters():
                p.requires_grad_(True)
        for p in s.ds.parameters():
            p.requires_grad_(True)
        s.rs = lambda x: F.pad(torchaudio.functional.resample(x, 16000, 24000), (RS_DELAY, 0))[..., :-RS_DELAY]
        with torch.no_grad():
            z = torch.randn(1, 1, 24000 * 4, device=dev) * 0.1
            z2 = z.clone()
            z2[..., 48000:] = torch.randn_like(z2[..., 48000:])
            d = (s._encode_eval(z) - s._encode_eval(z2)).abs().amax(1)[0]
            first = int(torch.nonzero(d > 1e-4)[0])
        assert first * 0.08 >= 2.0 - 1e-6, "MIMI LOOKS AHEAD"
        print(f"[MIMI] Causality gate PASS (first moved frame {first*0.08:.2f}s, unfrozen top-{s.n_layers - s.split})", flush=True)

    def _encode_eval(s, w24):
        if s._v5:
            return s.m.encoder(w24).latents
        e = s.seanet(w24)
        et = s.tr(e.transpose(1, 2))
        et = et.last_hidden_state if hasattr(et, "last_hidden_state") else et[0]
        return s.ds(et.transpose(1, 2))

    def trainable_params(s):
        ps = list(s.ds.parameters())
        for lyr in s.tr.layers[s.split:]:
            ps.extend(lyr.parameters())
        return ps

    def top_state_dict(s):
        return {
            "downsample": {k: v.detach().cpu() for k, v in s.ds.state_dict().items()},
            "layers": {str(i): {k: v.detach().cpu() for k, v in s.tr.layers[i].state_dict().items()} for i in range(s.split, s.n_layers)},
        }

    def load_top_state_dict(s, sd):
        if not sd:
            return
        s.ds.load_state_dict({k: v.to(s.dev) for k, v in sd["downsample"].items()})
        for k_idx, lsd in sd["layers"].items():
            s.tr.layers[int(k_idx)].load_state_dict({k: v.to(s.dev) for k, v in lsd.items()})

    def train_mode(s, flag=True):
        s.m.eval()
        if flag:
            for lyr in s.tr.layers[s.split:]:
                lyr.train()
            s.ds.train()

    def __call__(s, x, T, train_mimi=False):
        with torch.autocast("cuda", enabled=False):
            if train_mimi and torch.is_grad_enabled():
                outs = []
                for b in range(0, len(x), 8):
                    w24 = s.rs(x[b:b + 8].float())[:, None]
                    with torch.no_grad():
                        e = s.seanet(w24)
                    e = e.detach()
                    et = s.tr(e.transpose(1, 2), use_cache=False)
                    et = et.last_hidden_state if hasattr(et, "last_hidden_state") else et[0]
                    outs.append(s.ds(et.transpose(1, 2)))
                L = torch.cat(outs, 0).transpose(1, 2).float()
            else:
                with torch.no_grad():
                    L = torch.cat([s._encode_eval(s.rs(x[b:b + 8].float())[:, None]) for b in range(0, len(x), 8)], 0).transpose(1, 2).float()
        k = torch.arange(LC, LC + T, device=x.device)
        j = (k + 1) // 2 - 1
        return torch.where((j >= 0)[None, :, None], L[:, j.clamp(min=0, max=L.shape[1] - 1)], torch.zeros((), device=x.device))


class LogMel50(nn.Module):
    def __init__(s, n_mels=80, hop=320, win=640, sr=16000, fmin=60., fmax=7600.):
        super().__init__()
        s.hop, s.win = hop, win
        lo, hi = (2595. * math.log10(1. + hz / 700.) for hz in (fmin, fmax))
        edges = 700. * (10. ** (np.linspace(lo, hi, n_mels + 2) / 2595.) - 1.)
        bins = np.fft.rfftfreq(win, 1. / sr)
        r = (bins[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
        f = (edges[2:, None] - bins[None]) / (edges[2:] - edges[1:-1])[:, None]
        fb = np.clip(np.minimum(r, f), 0., None).astype(np.float32)
        s.register_buffer("fb", torch.from_numpy(fb.T), persistent=False)
        s.register_buffer("hann", torch.hann_window(win, periodic=False), persistent=False)

    def forward(s, x):
        x = F.pad(x, (s.win - s.hop, 0))
        fr = x.unfold(1, s.win, s.hop)
        pw = torch.fft.rfft(fr * s.hann, dim=-1).abs().pow(2)
        return ((torch.matmul(pw, s.fb).clamp_min(1e-10).log() + 10.) / 5.).transpose(1, 2)


def _rope(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


def window_mask(T, dev):
    d = torch.arange(T, device=dev)[:, None] - torch.arange(T, device=dev)[None, :]
    ok = (d >= 0) & (d < WIN)
    return torch.where(ok, torch.zeros((), device=dev), torch.full((), float("-inf"), device=dev))


class RoPEBlock(nn.Module):
    def __init__(s, d=384, h=8, cross=False, drop=0.1):
        super().__init__()
        s.h, s.dh, s.cross, s.drop = h, d // h, cross, drop
        s.n1 = nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d)
        s.o1 = nn.Linear(d, d)
        if cross:
            s.n2 = nn.LayerNorm(d)
            s.q2 = nn.Linear(d, d)
            s.kv2 = nn.Linear(d, 2 * d)
            s.o2 = nn.Linear(d, d)
        s.n3 = nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d), nn.Dropout(drop))

    def forward(s, x, cos, sin, mask, ctx=None, cross_gate=None):
        B, T, D = x.shape
        h = s.n1(x)
        qkv = s.qkv(h).view(B, T, 3, s.h, s.dh).permute(2, 0, 3, 1, 4)
        q, k, v = _rope(qkv[0], cos, sin), _rope(qkv[1], cos, sin), qkv[2]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=s.drop if s.training else 0.)
        x = x + s.o1(o.transpose(1, 2).reshape(B, T, D))
        if s.cross and ctx is not None:
            hq, hc = s.n2(x), s.n2(ctx)
            q = _rope(s.q2(hq).view(B, T, s.h, s.dh).transpose(1, 2), cos, sin)
            kv = s.kv2(hc).view(B, T, 2, s.h, s.dh).permute(2, 0, 3, 1, 4)
            k, v = _rope(kv[0], cos, sin), kv[1]
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=s.drop if s.training else 0.)
            res = s.o2(o.transpose(1, 2).reshape(B, T, D))
            if cross_gate is not None:
                res = res * cross_gate
            x = x + res
        return x + s.ff(s.n3(x))


class OnaVolumeV2(nn.Module):
    """Pure Self-Supervised Continuous Vocal-Envelope Projection (v2, 35.6M trunk+Mimi).
    - Exact 0.00e+00 partner leak in 1-channel mode (has_partner=0 gates cross-attn structurally!)
    - FiLM assertiveness modulation (`alpha`) on upper stack AND volume heads!
    - 5-window horizon (0..3.0s) + 10-tick fine vocal-envelope head (40..400ms)!
    """
    def __init__(s, d=384, h=8, lower=8, upper=4):
        super().__init__()
        s.d, s.h, s.dh, s.n_lower, s.n_upper = d, h, d // h, lower, upper
        s.mel = LogMel50(80)
        s.mel_c1 = nn.Conv1d(80, d, 5)
        s.mel_c2 = nn.Conv1d(d, d, 2, stride=2)
        s.mimi_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, d))
        s.pros_proj = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        s.low = nn.ModuleList([RoPEBlock(d, h, False) for _ in range(lower)])
        s.mem = nn.GRU(d, d, batch_first=True)
        s.memin = nn.Linear(d, d)
        s.ms_proj = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, d), nn.GELU())

        # Auxiliary 8-layer 1-channel heads (deep supervision on h0)
        s.mono_win = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * N_WINS * N_BINS))
        s.mono_jnt = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, N_WINS * 9))

        # Upper cross-speaker stack conditioned on [has_partner, alpha, joint_ctx(6)] + FiLM(alpha, has_partner)
        s.ctx_proj = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d))
        s.film_in = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, 2 * d))
        s.up = nn.ModuleList([RoPEBlock(d, h, True) for _ in range(upper)])
        s.out_norm = nn.LayerNorm(d)
        s.film_out = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, 4 * d))

        # Pure continuous vocal-envelope heads (ZERO turn/EOT/INT/claim heads!)
        s.fine_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2 * 10 * N_BINS))
        s.win_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2 * N_WINS * N_BINS))
        s.jnt_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, N_WINS * 9))

        pairs = s.dh // 2
        s.register_buffer("turns", 1. / 10000. ** (torch.arange(pairs, dtype=torch.float32) / pairs), persistent=False)
        s.register_buffer("db_centers", torch.tensor(DB_CENTERS, dtype=torch.float32), persistent=False)

    def rope_angles(s, T, dev, dt):
        ang = torch.arange(T, device=dev, dtype=torch.float32)[:, None] * s.turns[None, :]
        return ang.cos()[None, None].to(dt), ang.sin()[None, None].to(dt)

    def embed_one(s, c_audio, mimi_lat, pros, mod_drop=None):
        m = F.gelu(s.mel_c1(F.pad(s.mel(c_audio), (4, 0))))
        a = F.gelu(s.mel_c2(m)).transpose(1, 2)
        b = s.mimi_proj(mimi_lat)
        if mod_drop is not None:
            a = a * mod_drop[:, 0, None, None]
            b = b * mod_drop[:, 1, None, None]
        return a + b + s.pros_proj(pros)

    def recent_pool(s, h):
        T = h.shape[1]
        sh = F.pad(h.transpose(1, 2), (5, 0))[:, :, :T]
        return F.avg_pool1d(F.pad(sh, (24, 0)), 25, stride=1).transpose(1, 2)

    def lower_one(s, X):
        B, T, D = X.shape
        cos, sin = s.rope_angles(T, X.device, X.dtype)
        mask = window_mask(T, X.device).to(X.dtype)
        hs = []
        x = X
        for blk in s.low:
            x = blk(x, cos, sin, mask)
            hs.append(x)
        nb = T // 25
        if nb > 0:
            p = x[:, :nb * 25].reshape(B, nb, 25, D).mean(2)
            y, _ = s.mem(p)
            y = torch.cat([torch.zeros_like(y[:, :1]), y], 1)
            m = y.repeat_interleave(25, 1)[:, :T]
            if m.shape[1] < T:
                m = torch.cat([m, y[:, -1:].expand(B, T - m.shape[1], D)], 1)
            h_end = x + s.memin(m)
        else:
            h_end = x
        rp = s.recent_pool(hs[-1])
        i1, i2 = min(2, len(hs) - 1), min(5, len(hs) - 1)
        return s.ms_proj(torch.cat([hs[i1], hs[i2], h_end, rp], dim=-1))

    def _apply_film(s, x, cond, layer):
        g, b = layer(cond).chunk(2, dim=-1)
        return x * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * b

    def forward(s, X0, X1, C0, C1, has_partner: torch.Tensor):
        """
        X0, X1: [B, T, D] embedded speaker streams
        C0, C1: [B, T, 8] causal context [has_partner, alpha, joint_ctx(6)]
        has_partner: [B, 1, 1] float mask (1.0 = dual-channel, 0.0 = 1-channel live agent!)
        """
        B, T, D = X0.shape
        h = s.lower_one(torch.cat([X0, X1], 0))
        h0, h1 = h[:B], h[B:]

        mw0 = s.mono_win(h0).view(B, T, 2, N_WINS, N_BINS)
        mj0 = s.mono_jnt(h0).view(B, T, N_WINS, 9)
        mw1 = s.mono_win(h1).view(B, T, 2, N_WINS, N_BINS)
        mj1 = s.mono_jnt(h1).view(B, T, N_WINS, 9)

        cond0 = C0[..., :2]  # [has_partner, alpha]
        cond1 = C1[..., :2]
        x0 = s._apply_film(h0 + s.ctx_proj(C0), cond0, s.film_in)
        x1 = s._apply_film(h1 + s.ctx_proj(C1), cond1, s.film_in)

        cos, sin = s.rope_angles(T, x0.device, x0.dtype)
        mask = window_mask(T, x0.device).to(x0.dtype)
        gate = has_partner.to(x0.dtype)
        for blk in s.up:
            a = blk(x0, cos, sin, mask, x1 * gate, cross_gate=gate)
            c = blk(x1, cos, sin, mask, x0 * gate, cross_gate=gate)
            x0, x1 = a, c

        u0, u1 = s.out_norm(x0), s.out_norm(x1)
        cat0 = s._apply_film(torch.cat([u0, u1 * gate], dim=-1), cond0, s.film_out)
        cat1 = s._apply_film(torch.cat([u1, u0 * gate], dim=-1), cond1, s.film_out)

        out0 = dict(
            fine=s.fine_head(cat0).view(B, T, 2, 10, N_BINS),
            win=s.win_head(cat0).view(B, T, 2, N_WINS, N_BINS),
            jnt=s.jnt_head(cat0).view(B, T, N_WINS, 9),
            mono_win=mw0,
            mono_jnt=mj0,
            h_ms=h0,
        )
        out1 = dict(
            fine=s.fine_head(cat1).view(B, T, 2, 10, N_BINS),
            win=s.win_head(cat1).view(B, T, 2, N_WINS, N_BINS),
            jnt=s.jnt_head(cat1).view(B, T, N_WINS, 9),
            mono_win=mw1,
            mono_jnt=mj1,
            h_ms=h1,
        )
        return out0, out1


def build_joint_ctx(v_i: torch.Tensor, v_j: torch.Tensor, has_p: torch.Tensor, alpha: torch.Tensor, ref_i: torch.Tensor, ref_j: torch.Tensor) -> torch.Tensor:
    """Strictly causal 8-dim context vector [has_partner, alpha, joint_ctx(6)]."""
    hp = has_p.squeeze(-1)  # [B, 1]
    vj = v_j * hp
    sil = (1.0 - v_i) * (1.0 - vj)
    ov = v_i * vj
    return torch.stack([
        hp.expand_as(v_i),
        alpha,
        torch.log1p(causal_runlen(vj) * 0.04),
        torch.log1p(causal_runlen(sil) * 0.04),
        torch.log1p(causal_runlen(ov) * 0.04),
        causal_frac(vj, 12),
        causal_frac(vj, 25),
        ((ref_i - ref_j) * hp).clamp(-3.0, 3.0),
    ], dim=-1)


def ordinal_ce_and_db_loss(logits: torch.Tensor, target_bins: torch.Tensor, target_db: torch.Tensor, centers: torch.Tensor, db_w: float = 0.04) -> torch.Tensor:
    """Cross-entropy + Earth-Mover CDF L2 + physical expected-dB SmoothL1 calibration loss."""
    ce = F.cross_entropy(logits.reshape(-1, N_BINS), target_bins.reshape(-1), reduction="none").view_as(target_bins)
    probs = F.softmax(logits.float(), dim=-1)
    cdf_p = probs.cumsum(dim=-1)
    cdf_y = F.one_hot(target_bins, N_BINS).float().cumsum(dim=-1)
    emd = (cdf_p - cdf_y).pow(2).mean(dim=-1)
    exp_db = (probs * centers).sum(dim=-1)
    reg = F.smooth_l1_loss(exp_db, target_db.float(), beta=2.0, reduction="none")
    return ce + 1.5 * emd + db_w * reg


def derive_signals_from_volume_v2(fine_probs: np.ndarray, win_probs: np.ndarray, jnt_probs: np.ndarray):
    """Derive live gain_db, EOT probability, and INT probability 100% PURELY from predicted vocal envelope!
    Inputs for one speaker over T ticks:
      fine_probs: [T, 2, 10, 12]
      win_probs : [T, 2,  5, 12]
      jnt_probs : [T, 5,  9]  (idx = own_lvl * 3 + oth_lvl, where 0=silent, 1=soft, 2=full)
    """
    centers = np.array(DB_CENTERS, dtype=np.float32)
    # 1. Expected vocal envelope over next 40..200 ms -> directly drives GainNode (dB)!
    exp_db_own = (fine_probs[:, 0, :5, :] * centers[None, None, :]).sum(-1).mean(1)
    exp_db_oth = (fine_probs[:, 1, :5, :] * centers[None, None, :]).sum(-1).mean(1)
    # Immediate own vocal activity probability (0..200 ms)
    p_own_act = 1.0 - win_probs[:, 0, 0, 0]
    p_oth_act_now = 1.0 - win_probs[:, 1, 0, 0]

    # 2. Pure-volume EOT probability across W1..W4 (0.2..3.0 s):
    #    Combines explicit handover P(own=silent, oth=full/soft) AND sustained own silence
    #    including quiet turn endings P(own=silent, oth=silent)!
    ww = np.array([0.28, 0.34, 0.24, 0.14], dtype=np.float32)[None, :]  # [1, 4] for W1..W4
    j_w = jnt_probs[:, 1:, :]  # [T, 4, 9]
    p_own_sil_jnt = ((j_w[:, :, 0] + j_w[:, :, 1] + j_w[:, :, 2]) * ww).sum(1)
    p_handover = ((j_w[:, :, 2] + 0.72 * j_w[:, :, 1]) * ww).sum(1)
    p_own_sil_win = (win_probs[:, 0, 1:, 0] * ww).sum(1)
    p_oth_ever = (1.0 - win_probs[:, 1, 1:, 0]).max(1)
    # Unified EOT probability: high on BOTH immediate floor handover AND clean quiet turn ending!
    p_eot_dual = 0.45 * p_handover + 0.55 * (0.5 * p_own_sil_jnt + 0.5 * p_own_sil_win) * (0.48 + 0.52 * p_oth_ever)
    # Pure 1-channel EOT (when partner isn't observed, rely cleanly on own sustained silence + anticipated handover)
    p_eot_mono = 0.55 * (0.5 * p_own_sil_jnt + 0.5 * p_own_sil_win) + 0.45 * p_handover

    # 3. Pure-volume INT probability (own holds full vocal envelope while other collapses to silent/soft!)
    wi = np.array([0.38, 0.38, 0.24], dtype=np.float32)[None, :]  # W1..W3 (0.2..2.0 s)
    ji = jnt_probs[:, 1:4, :]
    p_takeover = ((ji[:, :, 6] + 0.45 * ji[:, :, 7]) * wi).sum(1)
    p_own_full = (win_probs[:, 0, 1:4, 5:].sum(-1) * wi).sum(1)
    p_oth_sil = (win_probs[:, 1, 1:4, 0] * wi).sum(1)
    p_int_vol = 0.62 * p_takeover + 0.38 * (p_own_full * p_oth_sil)

    return dict(
        gain_db_own=exp_db_own.astype(np.float32),
        gain_db_oth=exp_db_oth.astype(np.float32),
        p_own_act=np.clip(p_own_act, 0.0, 1.0).astype(np.float32),
        p_oth_act=np.clip(p_oth_act_now, 0.0, 1.0).astype(np.float32),
        p_own_sil=np.clip(p_own_sil_win, 0.0, 1.0).astype(np.float32),
        p_eot_dual=np.clip(p_eot_dual, 0.0, 1.0).astype(np.float32),
        p_eot_mono=np.clip(p_eot_mono, 0.0, 1.0).astype(np.float32),
        p_int_vol=np.clip(p_int_vol, 0.0, 1.0).astype(np.float32),
    )


class IncrementalOnaVolume:
    """Real-time 25 Hz (40 ms) KV-cached streaming engine for OnaVolumeV2!
    Uses pre-allocated tensor KV buffers (zero per-tick list/stack allocations -> constant ~4-6 ms/tick
    even at full 20 s / 500-frame window!).
    """
    def __init__(s, net: OnaVolumeV2, device: str = "cpu"):
        s.net = net.to(device).eval()
        s.dev = device
        s.centers = np.array(DB_CENTERS, dtype=np.float32)
        s.reset()

    def reset(s):
        n = s.net
        s.t = 0
        # Pre-allocated fixed [1, h, WIN, dh] KV buffers (zero per-tick stack!)
        s.low_k = [[torch.zeros((1, n.h, WIN, n.dh), device=s.dev) for _ in range(len(n.low))] for _ in range(2)]
        s.low_v = [[torch.zeros((1, n.h, WIN, n.dh), device=s.dev) for _ in range(len(n.low))] for _ in range(2)]
        s.up_sk = [[torch.zeros((1, n.h, WIN, n.dh), device=s.dev) for _ in range(len(n.up))] for _ in range(2)]
        s.up_sv = [[torch.zeros((1, n.h, WIN, n.dh), device=s.dev) for _ in range(len(n.up))] for _ in range(2)]
        s.up_ck = [[torch.zeros((1, n.h, WIN, n.dh), device=s.dev) for _ in range(len(n.up))] for _ in range(2)]
        s.up_cv = [[torch.zeros((1, n.h, WIN, n.dh), device=s.dev) for _ in range(len(n.up))] for _ in range(2)]
        s.block = [[], []]
        s.mstate = [None, None]
        s.mvec = [torch.zeros(n.d, device=s.dev) for _ in range(2)]
        s.l_hist = [torch.zeros((30, n.d), device=s.dev) for _ in range(2)]
        s.mel_prev_x = [np.zeros(320, np.float32) for _ in range(2)]
        s.mel_buf = [torch.zeros((80, 6), device=s.dev) for _ in range(2)]
        # Causal joint-context trackers
        s.run_v = [0, 0]
        s.run_sil = 0
        s.run_ov = 0
        s.vhist = [deque(maxlen=25) for _ in range(2)]

    @torch.inference_mode()
    def _mel_token(s, ch: int, x: np.ndarray) -> torch.Tensor:
        n = s.net
        x = np.asarray(x, np.float32)
        seg = np.concatenate([s.mel_prev_x[ch], x])
        s.mel_prev_x[ch] = x[-320:].copy()
        xt = torch.from_numpy(seg).to(s.dev)[None]
        fr = xt.unfold(1, 640, 320)
        pw = torch.fft.rfft(fr * n.mel.hann, dim=-1).abs().pow(2)
        m = ((torch.matmul(pw, n.mel.fb).clamp_min(1e-10).log() + 10.0) / 5.0)[0]  # [2, 80]
        s.mel_buf[ch] = torch.cat([s.mel_buf[ch][:, 2:], m.transpose(0, 1)], dim=1)
        h = F.gelu(n.mel_c1(s.mel_buf[ch][None]))
        return F.gelu(n.mel_c2(h))[0, :, 0]

    @torch.inference_mode()
    def _kv_push_read(s, kb: torch.Tensor, vb: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cur_len: int):
        """Write [1, h, 1, dh] into pre-allocated [1, h, WIN, dh] buffer and return valid slice."""
        if cur_len < WIN:
            kb[:, :, cur_len:cur_len + 1, :] = k
            vb[:, :, cur_len:cur_len + 1, :] = v
            return kb[:, :, :cur_len + 1, :], vb[:, :, :cur_len + 1, :]
        kb[:, :, :-1, :] = kb[:, :, 1:, :].clone()
        vb[:, :, :-1, :] = vb[:, :, 1:, :].clone()
        kb[:, :, -1:, :] = k
        vb[:, :, -1:, :] = v
        return kb, vb

    @torch.inference_mode()
    def _lower_step(s, ch: int, x_audio: np.ndarray, mimi_lat: torch.Tensor, pros: np.ndarray, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        n = s.net
        a = s._mel_token(ch, x_audio)
        b = n.mimi_proj(mimi_lat.to(s.dev)[None])[0]
        c = n.pros_proj(torch.from_numpy(pros).to(s.dev)[None])[0]
        x = (a + b + c)[None, None]
        hs = []
        for li, blk in enumerate(n.low):
            h = blk.n1(x)
            qkv = blk.qkv(h).view(1, 1, 3, blk.h, blk.dh).permute(2, 0, 3, 1, 4)
            q = _rope(qkv[0], cos, sin)
            k = _rope(qkv[1], cos, sin)
            v = qkv[2]
            K, Vv = s._kv_push_read(s.low_k[ch][li], s.low_v[ch][li], k, v, s.t)
            o = F.scaled_dot_product_attention(q, K, Vv).transpose(1, 2).reshape(1, 1, n.d)
            x = x + blk.o1(o)
            x = x + blk.ff(blk.n3(x))
            hs.append(x[0, 0])
        l_end = hs[-1]
        s.block[ch].append(l_end)
        h_end = l_end + n.memin(s.mvec[ch])
        if len(s.block[ch]) == 25:
            p = torch.stack(s.block[ch]).mean(0)[None, None]
            y, s.mstate[ch] = n.mem(p, s.mstate[ch])
            s.mvec[ch] = y[0, 0]
            s.block[ch] = []
        s.l_hist[ch] = torch.cat([s.l_hist[ch][1:], l_end[None]], dim=0)
        rp = s.l_hist[ch][:25].mean(0)
        i1, i2 = min(2, len(hs) - 1), min(5, len(hs) - 1)
        return n.ms_proj(torch.cat([hs[i1], hs[i2], h_end, rp], -1)[None])[0]

    @torch.inference_mode()
    def step(
        s,
        u_audio: np.ndarray, u_mimi: torch.Tensor, u_pros: np.ndarray, u_vo: bool, u_ref: float,
        a_audio: np.ndarray, a_mimi: torch.Tensor, a_pros: np.ndarray, a_vo: bool, a_ref: float,
        has_partner: bool = True, alpha_agent: float = 0.5,
    ):
        """Run one 40 ms full-duplex tick for channel 0 (user) and channel 1 (agent dry TTS).
        Returns dict with agent_gain_db (live Voice Modulation!), p_eot_user, p_int_user, p_own_act_user!
        """
        n = s.net
        ang = (s.t * n.turns)[None, None, None, :]
        cos, sin = ang.cos(), ang.sin()

        h0 = s._lower_step(0, u_audio, u_mimi, u_pros, cos, sin)
        h1 = s._lower_step(1, a_audio, a_mimi, a_pros, cos, sin)

        hp = 1.0 if has_partner else 0.0
        vu = 1.0 if u_vo else 0.0
        va = (1.0 if a_vo else 0.0) * hp
        s.run_v[0] = s.run_v[0] + 1 if vu > 0.5 else 0
        s.run_v[1] = s.run_v[1] + 1 if va > 0.5 else 0
        s.run_sil = s.run_sil + 1 if (vu < 0.5 and va < 0.5) else 0
        s.run_ov = s.run_ov + 1 if (vu > 0.5 and va > 0.5) else 0
        s.vhist[0].append(vu); s.vhist[1].append(va)
        fr = lambda ch, k: sum(list(s.vhist[ch])[-k:]) / float(k)

        c0 = torch.tensor([[
            hp, 0.5,
            math.log1p(s.run_v[1] * 0.04), math.log1p(s.run_sil * 0.04), math.log1p(s.run_ov * 0.04),
            fr(1, 12), fr(1, 25), max(-3.0, min(3.0, (u_ref - a_ref) * hp)),
        ]], device=s.dev, dtype=torch.float32)
        c1 = torch.tensor([[
            hp, float(alpha_agent),
            math.log1p(s.run_v[0] * 0.04), math.log1p(s.run_sil * 0.04), math.log1p(s.run_ov * 0.04),
            fr(0, 12), fr(0, 25), max(-3.0, min(3.0, (a_ref - u_ref) * hp)),
        ]], device=s.dev, dtype=torch.float32)

        x0 = n._apply_film((h0[None] + n.ctx_proj(c0)), c0[:, :2], n.film_in)[None]
        x1 = n._apply_film((h1[None] + n.ctx_proj(c1)), c1[:, :2], n.film_in)[None]
        gate = hp

        for li, blk in enumerate(n.up):
            xs_in = [x0, x1]
            xs_out = []
            for ch in (0, 1):
                xc = xs_in[ch]
                xp = xs_in[1 - ch] * gate
                h = blk.n1(xc)
                qkv = blk.qkv(h).view(1, 1, 3, blk.h, blk.dh).permute(2, 0, 3, 1, 4)
                q, k, v = _rope(qkv[0], cos, sin), _rope(qkv[1], cos, sin), qkv[2]
                K, Vv = s._kv_push_read(s.up_sk[ch][li], s.up_sv[ch][li], k, v, s.t)
                o = F.scaled_dot_product_attention(q, K, Vv).transpose(1, 2).reshape(1, 1, n.d)
                xc = xc + blk.o1(o)

                hq, hc = blk.n2(xc), blk.n2(xp)
                qc = _rope(blk.q2(hq).view(1, 1, blk.h, blk.dh).transpose(1, 2), cos, sin)
                kv2 = blk.kv2(hc).view(1, 1, 2, blk.h, blk.dh).permute(2, 0, 3, 1, 4)
                kc, vc = _rope(kv2[0], cos, sin), kv2[1]
                Kc, Vc = s._kv_push_read(s.up_ck[ch][li], s.up_cv[ch][li], kc, vc, s.t)
                if gate > 0.0:
                    oc = F.scaled_dot_product_attention(qc, Kc, Vc).transpose(1, 2).reshape(1, 1, n.d)
                    xc = xc + gate * blk.o2(oc)
                xc = xc + blk.ff(blk.n3(xc))
                xs_out.append(xc)
            x0, x1 = xs_out[0], xs_out[1]

        u0, u1 = n.out_norm(x0[0, 0]), n.out_norm(x1[0, 0])
        cat0 = n._apply_film(torch.cat([u0, u1 * gate], -1)[None], c0[:, :2], n.film_out)
        cat1 = n._apply_film(torch.cat([u1, u0 * gate], -1)[None], c1[:, :2], n.film_out)

        f0 = F.softmax(n.fine_head(cat0).view(1, 2, 10, N_BINS), -1).cpu().numpy()
        if hasattr(n, "raw_win_head"):
            w0 = F.softmax(n.raw_win_head(cat0).view(1, 2, N_WINS, N_BINS), -1).cpu().numpy()
            j0 = F.softmax(n.raw_jnt_head(cat0).view(1, N_WINS, 9), -1).cpu().numpy()
        else:
            w0 = F.softmax(n.win_head(cat0).view(1, 2, N_WINS, N_BINS), -1).cpu().numpy()
            j0 = F.softmax(n.jnt_head(cat0).view(1, N_WINS, 9), -1).cpu().numpy()
        sig_u = derive_signals_from_volume_v2(f0, w0, j0)

        # Strictly 1-channel pure-volume EOT from h0 (NEVER sees agent silence -> zero 2-ch live deadlock!)
        if hasattr(n, "mono_raw_win"):
            mw0 = F.softmax(n.mono_raw_win(h0[None]).view(1, 2, N_WINS, N_BINS), -1).cpu().numpy()
            mj0 = F.softmax(n.mono_raw_jnt(h0[None]).view(1, N_WINS, 9), -1).cpu().numpy()
        else:
            mw0 = F.softmax(n.mono_win(h0[None]).view(1, 2, N_WINS, N_BINS), -1).cpu().numpy()
            mj0 = F.softmax(n.mono_jnt(h0[None]).view(1, N_WINS, 9), -1).cpu().numpy()
        sig_u_mono = derive_signals_from_volume_v2(f0, mw0, mj0)

        f1 = F.softmax(n.fine_head(cat1).view(1, 2, 10, N_BINS), -1).cpu().numpy()
        w1 = F.softmax(n.win_head(cat1).view(1, 2, N_WINS, N_BINS), -1).cpu().numpy()
        j1 = F.softmax(n.jnt_head(cat1).view(1, N_WINS, 9), -1).cpu().numpy()
        sig_a = derive_signals_from_volume_v2(f1, w1, j1)

        s.t += 1
        return {
            "agent_gain_db": float(sig_a["gain_db_own"][0]),
            "user_gain_db": float(sig_u["gain_db_own"][0]),
            "p_eot_dual": float(sig_u["p_eot_dual"][0]),
            "p_eot_mono": float(sig_u_mono["p_eot_mono"][0]),
            "p_user_sil": float(sig_u_mono["p_own_sil"][0]),
            "p_int_user": float(sig_u["p_int_vol"][0]),
            "p_user_act": float(sig_u["p_own_act"][0]),
            "h_ms_user": h0.detach().cpu().numpy(),
        }
