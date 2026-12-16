"""Ona-Volume Omni: Pure Self-Supervised Semantic Continuous-Volume Projection (Qwen3-ASR-0.6B + LoRA).
ZERO turn/EOT/INT labels in training. ZERO Whisper STT. ZERO autoregressive decoding.

Combines EVERY winning design lesson from Ona-Omni (#1 LiveKit eot-bench) & Ona-Volume v3 (#1 TurnBench Combined):
  1. Direct raw-audio-to-LLM semantic+prosodic encoding via Qwen3-ASR-0.6B (frozen audio_tower + LoRA r=16 on LM)
  2. Multi-depth readout: 6 LM taps (mid + top x [last_prompt, last_audio, tail4]) + 3 audio_tower out tail pools
     + 6 mid/3q audio_tower tail pools (prosody/pitch/breath) + 6 fine-resolution causal trailing-silence features
  3. Per-block LayerNorm so semantic LM taps and acoustic prosody taps balance cleanly
  4. 100% Pure Self-Supervised Continuous-Volume Heads (predicts ONLY future volume in dB over +0.04s .. +3.0s!):
       - `raw_win`  [B, 2, 5, 12]: un-bridged mean dB across 5 horizons (0.04-0.2, 0.2-0.6, 0.6-1.2, 1.2-2.0, 2.0-3.0s)
       - `raw_jnt`  [B, 5, 9]    : joint {silent, soft, full}^2 across 5 horizons
       - `fine_env` [B, 2, 5, 12]: smooth vocal envelope over +40..+200ms (direct GainNode voice modulation!)
  5. Official unmodified `livekit/eot-bench` Batch Adapter (`OnaVolumeOmniLiveKitAdapter`)!
"""
from __future__ import annotations

import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from omni8_model import (
    BACKBONE_06,
    LORA_TARGETS,
    SIL_DIM,
    SR,
    LoRALinear,
    agent_context,
    build_mel_chunks,
    encode_audio_tower,
    llm_forward_hidden,
    llm_readout,
    load_qwen3_asr_classes,
    pad_short,
    pool_tail,
    prompt_ids,
    silence_features,
    trailing_silence,
)

# Shared continuous-volume physics constants (exact match to Ona-Volume v2/v3)
DB_EDGES = [-28.0, -22.0, -17.0, -13.0, -10.0, -7.0, -4.5, -2.0, 0.0, 2.0, 4.5]
DB_CENTERS = [-35.0, -25.0, -19.5, -15.0, -11.5, -8.5, -5.75, -3.25, -1.0, 1.0, 3.25, 6.0]
JOINT_EDGES = [-22.0, -9.0]  # 0=silent (<-22dB), 1=soft (-22..-9dB), 2=full (>-9dB)
N_BINS = 12
N_WINS = 5
# 5 future horizons in 25 Hz (40 ms) ticks: 0.04-0.20, 0.20-0.60, 0.60-1.20, 1.20-2.00, 2.00-3.00s
HORIZON_WINS = [(0, 5), (5, 15), (15, 30), (30, 50), (50, 75)]
HORIZON_MAX = 75  # 3.0 seconds

# v2 Extended 6-horizon physics out to +5.0s (kills long-hesitation false positives at 5% cut-off!)
HORIZON_WINS_V2 = [(0, 5), (5, 15), (15, 30), (30, 50), (50, 80), (80, 125)]
HORIZON_MAX_V2 = 125  # 5.0 seconds


def ordinal_ce_and_db_loss(logits: torch.Tensor, target_bins: torch.Tensor, target_db: torch.Tensor, centers: torch.Tensor, db_w: float = 0.03) -> torch.Tensor:
    """Cross-entropy + Earth-Mover CDF L2 + physical expected-dB SmoothL1 calibration loss."""
    ce = F.cross_entropy(logits.reshape(-1, N_BINS), target_bins.reshape(-1), reduction="none").view_as(target_bins)
    probs = F.softmax(logits.float(), dim=-1)
    cdf_p = probs.cumsum(dim=-1)
    cdf_y = F.one_hot(target_bins, N_BINS).float().cumsum(dim=-1)
    emd = (cdf_p - cdf_y).pow(2).mean(dim=-1)
    exp_db = (probs * centers).sum(dim=-1)
    reg = F.smooth_l1_loss(exp_db, target_db.float(), beta=2.0, reduction="none")
    return ce + 1.5 * emd + db_w * reg


def extract_pure_volume_logodds(raw_win_probs: np.ndarray, raw_jnt_probs: np.ndarray) -> np.ndarray:
    """Extract strictly physical, monotone per-horizon future-volume log-odds features [B, 2*W]:
      - logit(P(own silent in horizon w)) for w=0..W-1
      - logit(P(own silent & partner speaks in horizon w)) for w=0..W-1
    Zero turn labels, zero black-box features — pure survival & handover probabilities in log-odds space!
    """
    eps = 1e-4
    # Combined probability that own speaker is silent in horizon w (average of marginal & joint silence)
    p_sil_m = np.clip(raw_win_probs[:, 0, :, 0] + 0.5 * raw_win_probs[:, 0, :, 1], eps, 1.0 - eps)
    p_sil_j = np.clip(raw_jnt_probs[:, :, 0] + raw_jnt_probs[:, :, 1] + raw_jnt_probs[:, :, 2], eps, 1.0 - eps)
    p_sil = np.clip(0.5 * p_sil_m + 0.5 * p_sil_j, eps, 1.0 - eps)
    # Probability of explicit conversational handover (own silent + partner speaking soft/full)
    p_hov = np.clip(raw_jnt_probs[:, :, 2] + 0.72 * raw_jnt_probs[:, :, 1], eps, 1.0 - eps)
    lo_sil = np.log(p_sil / (1.0 - p_sil))
    lo_hov = np.log(p_hov / (1.0 - p_hov))
    return np.concatenate([lo_sil, lo_hov], axis=-1).astype(np.float32)


def derive_eot_from_volume_omni(
    raw_win_probs: np.ndarray,
    raw_jnt_probs: np.ndarray,
    mode: str = "unified",
    val_calib: dict | None = None,
) -> np.ndarray:
    """Derive 100% pure-volume EOT probability [B] strictly from predicted future continuous volume!
    Supports both 5-horizon (3.0s) and 6-horizon (5.0s) models.
    """
    W = raw_win_probs.shape[2]
    if mode == "val_calib" and val_calib is not None:
        X = extract_pure_volume_logodds(raw_win_probs, raw_jnt_probs)
        w = np.asarray(val_calib["w"], dtype=np.float32)
        b = float(val_calib["b"])
        z = np.clip(X @ w + b, -20.0, 20.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    if mode == "long_sil":
        # Pure physical survival past mid-turn hesitations: ONLY W2..W5 (0.6..5.0s) own_sil + light handover!
        # Zero W0/W1 (0.04..0.60s) short-silence contamination; temperature=1.5 keeps scores cleanly spread in [0.05, 0.95].
        X = extract_pure_volume_logodds(raw_win_probs, raw_jnt_probs)
        if W == 6:
            ws = np.array([0.00, 0.00, 0.30, 0.32, 0.24, 0.14], dtype=np.float32)
            wh = np.array([0.00, 0.00, 0.06, 0.06, 0.04, 0.02], dtype=np.float32)
        else:
            ws = np.array([0.00, 0.05, 0.35, 0.35, 0.25], dtype=np.float32)
            wh = np.array([0.00, 0.02, 0.06, 0.06, 0.04], dtype=np.float32)
        z = np.clip((X[:, :W] @ ws + X[:, W:] @ wh) / 1.5, -20.0, 20.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    if mode == "logodds_tail":
        # Horizon-weighted log-odds emphasizing hesitation-clearing horizons (0.6..5.0s) + partner handover!
        X = extract_pure_volume_logodds(raw_win_probs, raw_jnt_probs)
        if W == 6:
            ws = np.array([0.04, 0.12, 0.24, 0.26, 0.20, 0.14], dtype=np.float32)
            wh = np.array([0.04, 0.10, 0.14, 0.10, 0.06, 0.04], dtype=np.float32)
        else:
            ws = np.array([0.05, 0.15, 0.30, 0.30, 0.20], dtype=np.float32)
            wh = np.array([0.04, 0.10, 0.14, 0.10, 0.06], dtype=np.float32)
        z = np.clip((X[:, :W] @ ws + X[:, W:] @ wh) / 1.5, -20.0, 20.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    if W == 6:
        ww = np.array([0.08, 0.20, 0.26, 0.22, 0.14, 0.10], dtype=np.float32)[None, :]
    else:
        ww = np.array([0.14, 0.30, 0.28, 0.18, 0.10], dtype=np.float32)[None, :]

    p_own_sil_soft = ((raw_win_probs[:, 0, :, 0] + 0.5 * raw_win_probs[:, 0, :, 1]) * ww).sum(1)
    p_own_sil_jnt = ((raw_jnt_probs[:, :, 0] + raw_jnt_probs[:, :, 1] + raw_jnt_probs[:, :, 2]) * ww).sum(1)
    p_handover = ((raw_jnt_probs[:, :, 2] + 0.72 * raw_jnt_probs[:, :, 1]) * ww).sum(1)

    if mode == "own_sil":
        score = 0.50 * p_own_sil_jnt + 0.50 * p_own_sil_soft
    elif mode == "handover":
        score = 0.60 * p_handover + 0.40 * p_own_sil_jnt
    else:
        score = 0.65 * (0.50 * p_own_sil_jnt + 0.50 * p_own_sil_soft) + 0.35 * p_handover
    return np.clip(score, 0.0, 1.0).astype(np.float32)


def fit_monotone_volume_calibrator(raw_win_probs: np.ndarray, raw_jnt_probs: np.ndarray, y_val: np.ndarray) -> dict:
    """Fit a strictly non-negative (monotone) 2*W log-odds linear combination strictly on INTERNAL validation data!
    Optimizes focal/tail-weighted binary cross-entropy (heavier penalty on false positives to sharpen 5% FPR tail).
    ZERO LiveKit peeking, ZERO human turn labels (y_val is self-supervised future silence on held-out otoSpeech convs).
    """
    from scipy.optimize import minimize

    X = extract_pure_volume_logodds(raw_win_probs, raw_jnt_probs).astype(np.float64)
    y = np.asarray(y_val, dtype=np.float64)
    D = X.shape[1]
    # Upweight negative (mid-turn hesitation) errors slightly so upper-tail 5%-FPR ranking is razor-sharp!
    sw = np.where(y < 0.5, 2.2, 1.0)
    sw /= sw.mean()

    def loss_fn(params):
        w = params[:D]
        b = params[D]
        z = np.clip(X @ w + b, -25.0, 25.0)
        # Numerically stable logistic loss + gentle L2 regularization on w
        ll = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float((ll * sw).mean() + 0.015 * np.sum(w ** 2))

    x0 = np.zeros(D + 1, dtype=np.float64)
    x0[:D // 2] = 0.25
    x0[D // 2:D] = 0.10
    bounds = [(0.0, 4.0)] * D + [(-8.0, 8.0)]
    res = minimize(loss_fn, x0, method="L-BFGS-B", bounds=bounds)
    w_opt = res.x[:D].astype(float).tolist()
    b_opt = float(res.x[D])
    return {"w": w_opt, "b": b_opt}


class OnaVolumeOmni(nn.Module):
    """Direct Raw-Audio-to-LLM Pure Self-Supervised Continuous Volume Projection (Qwen3-ASR-0.6B + LoRA)."""

    def __init__(
        self,
        backbone_path: str = BACKBONE_06,
        r: int = 16,
        alpha: float = 32.0,
        lora_dropout: float = 0.05,
        head_dim: int = 512,
        n_wins: int = N_WINS,
        use_sil_feat: bool = True,
        grad_ckpt: bool = False,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        from transformers import AutoTokenizer, WhisperFeatureExtractor

        cls, self.out_len_fn = load_qwen3_asr_classes()
        model = cls.from_pretrained(backbone_path, dtype=dtype)
        self.thinker = model.thinker
        self.at = self.thinker.audio_tower
        self.llm = self.thinker.model
        self.rope_fn = self.thinker.get_rope_index
        self.backbone_path = backbone_path
        self.dtype = dtype
        self.r = r
        self.alpha = alpha
        self.head_dim = head_dim
        self.n_wins = int(n_wins)
        self.use_sil_feat = bool(use_sil_feat)

        for p in self.thinker.parameters():
            p.requires_grad_(False)

        if grad_ckpt and hasattr(self.llm, "gradient_checkpointing_enable"):
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        self.lora_modules: list[LoRALinear] = []
        if int(r) > 0:
            for li, layer in enumerate(self.llm.layers):
                for sub_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
                    for name in LORA_TARGETS:
                        base = getattr(parent, name, None)
                        if isinstance(base, nn.Linear):
                            wrapped = LoRALinear(base, r=r, alpha=alpha, dropout=lora_dropout)
                            setattr(parent, name, wrapped)
                            self.lora_modules.append(wrapped)

        self.tok = AutoTokenizer.from_pretrained(backbone_path, fix_mistral_regex=True)
        self.fe = WhisperFeatureExtractor.from_pretrained(backbone_path)
        self.ids = prompt_ids(self.tok)
        n_at = len(self.at.layers)
        n_lm = len(self.llm.layers)
        self.at_taps = (n_at // 2, (3 * n_at) // 4)
        self.llm_taps = (n_lm // 2, n_lm)

        d = self.llm.config.hidden_size
        o = self.at.config.output_dim
        a_d = int(self.at.layers[0].self_attn_layer_norm.normalized_shape[0])
        # Exact proven Ona-Omni v8 multi-depth block fusion!
        self.blocks = [d] * 6 + [o] * 3 + [a_d] * 6
        self.norms = nn.ModuleList([nn.LayerNorm(n) for n in self.blocks])
        tot = sum(self.blocks) + SIL_DIM

        # Shared semantic-prosodic bottleneck -> 100% pure self-supervised continuous volume heads!
        self.trunk = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(tot, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(head_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
        )
        # ZERO turn/EOT/INT heads! Predicts ONLY future continuous volume distributions in dB!
        self.raw_win_head = nn.Linear(head_dim, 2 * self.n_wins * N_BINS)
        self.raw_jnt_head = nn.Linear(head_dim, self.n_wins * 9)
        self.fine_env_head = nn.Linear(head_dim, 2 * 5 * N_BINS)
        self.register_buffer("db_centers", torch.tensor(DB_CENTERS, dtype=torch.float32), persistent=False)

    def forward_mels(self, mels_list: list[torch.Tensor], contexts: list[str], sil_feat: torch.Tensor) -> dict[str, torch.Tensor]:
        dev = sil_feat.device
        chunks, owner = build_mel_chunks(self.at, mels_list, dev, self.dtype)
        with torch.no_grad():
            tapped, ao, T = encode_audio_tower(self.at, self.out_len_fn, chunks, owner, len(mels_list), taps=self.at_taps)
        if len(self.lora_modules) == 0:
            with torch.no_grad():
                hs, e = llm_forward_hidden(self.llm, self.rope_fn, self.tok, self.ids, ao, T, contexts, dev)
        else:
            hs, e = llm_forward_hidden(self.llm, self.rope_fn, self.tok, self.ids, ao, T, contexts, dev)
        feats = llm_readout(hs, e, T, self.llm_taps) + [pool_tail(ao, T)]
        for li in self.at_taps:
            feats.append(pool_tail(tapped[li], T))
        parts = []
        idx = 0
        for f in feats:
            if f.shape[1] == self.blocks[idx]:
                parts.append(self.norms[idx](f))
                idx += 1
            else:
                for sub in f.chunk(3, dim=-1):
                    parts.append(self.norms[idx](sub))
                    idx += 1
        sil_in = sil_feat.float() if self.use_sil_feat else torch.zeros_like(sil_feat.float())
        h = self.trunk(torch.cat(parts + [sil_in], dim=-1))
        B = h.shape[0]
        return {
            "raw_win": self.raw_win_head(h).view(B, 2, self.n_wins, N_BINS),
            "raw_jnt": self.raw_jnt_head(h).view(B, self.n_wins, 9),
            "fine_env": self.fine_env_head(h).view(B, 2, 5, N_BINS),
            "h_sem": h,
        }

    def trainable_state_dict(self) -> dict:
        sd = {}
        for li, layer in enumerate(self.llm.layers):
            for sub_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
                for name in LORA_TARGETS:
                    m = getattr(parent, name, None)
                    if isinstance(m, LoRALinear):
                        k = f"llm.layers.{li}.{sub_name}.{name}"
                        sd[k + ".A"] = m.A.detach().cpu()
                        sd[k + ".B"] = m.B.detach().cpu()
        for pref, mod in (
            ("norms.", self.norms),
            ("trunk.", self.trunk),
            ("raw_win_head.", self.raw_win_head),
            ("raw_jnt_head.", self.raw_jnt_head),
            ("fine_env_head.", self.fine_env_head),
        ):
            for k, v in mod.state_dict().items():
                sd[pref + k] = v.detach().cpu()
        return sd

    def load_trainable_state_dict(self, sd: dict):
        for li, layer in enumerate(self.llm.layers):
            for sub_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
                for name in LORA_TARGETS:
                    m = getattr(parent, name, None)
                    if isinstance(m, LoRALinear):
                        k = f"llm.layers.{li}.{sub_name}.{name}"
                        m.A.data.copy_(sd[k + ".A"].to(m.A.device, m.A.dtype))
                        m.B.data.copy_(sd[k + ".B"].to(m.B.device, m.B.dtype))
        for pref, mod in (
            ("norms.", self.norms),
            ("trunk.", self.trunk),
            ("raw_win_head.", self.raw_win_head),
            ("raw_jnt_head.", self.raw_jnt_head),
            ("fine_env_head.", self.fine_env_head),
        ):
            sub = {k[len(pref):]: v for k, v in sd.items() if k.startswith(pref)}
            mod.load_state_dict(sub)


# ---------------------------------------------------------------------------
# Official LiveKit `eot-bench` Batch Adapter for Ona-Volume Omni
# ---------------------------------------------------------------------------
class OnaVolumeOmniLiveKitAdapter:
    """Strictly causal 1-channel pure self-supervised continuous-volume adapter (Qwen3-ASR-0.6B LoRA, 0 turn labels!)."""

    display_name = "Ona-Volume Omni (0.6B Pure Continuous Volume · 0 Turn Labels)"

    def __init__(
        self,
        *,
        ckpt_path: str | None = None,
        max_audio_sec: float = 8.0,
        device: str | None = None,
    ) -> None:
        from eot_harness.streaming_stt import SAMPLE_RATE, resample_audio
        from transformers import WhisperFeatureExtractor

        self._sr = SAMPLE_RATE
        self._resample = resample_audio
        self.ckpt_path = ckpt_path or os.environ.get("ONA_VOL_OMNI_CKPT", "/workspace/ona_volume_omni/ona_volume_omni_06b.pt")
        self.score_mode = os.environ.get("ONA_VOL_OMNI_MODE", "own_sil")
        self.max_audio_sec = float(max_audio_sec)
        self.adapter_id = f"ona-volume-omni-{self.score_mode}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32 if (os.environ.get("ONA_FP32", "0") == "1" or not self.device.startswith("cuda")) else torch.bfloat16

        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.val_calib = ck.get("val_calib", None)
        self.use_agent_context = bool(ck.get("use_agent_context", False))
        self.model = OnaVolumeOmni(
            backbone_path=ck.get("backbone", BACKBONE_06),
            r=ck.get("r", 16),
            alpha=ck.get("alpha", 32.0),
            head_dim=ck.get("head_dim", 512),
            n_wins=ck.get("n_wins", N_WINS),
            use_sil_feat=ck.get("use_sil_feat", True),
            dtype=self.dtype,
        ).to(self.device).eval()
        self.model.load_trainable_state_dict(ck["state"])
        self.fe = WhisperFeatureExtractor.from_pretrained(ck.get("backbone", BACKBONE_06))
        self._pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
        print(f"[OnaVolumeOmni-LiveKit] Loaded {self.ckpt_path} (backbone={ck.get('backbone')}, r={ck.get('r', 16)}, n_wins={ck.get('n_wins', N_WINS)}, sil={ck.get('use_sil_feat', True)}, ctx={self.use_agent_context}, step={ck.get('step')}, mode={self.score_mode}, dtype={self.dtype})", flush=True)

    def supports_language(self, lang_code: str) -> bool:
        from eot_harness.languages import supports_language_code
        if os.environ.get("ONA_ALL_LANGS") == "1":
            return True
        return supports_language_code(lang_code, frozenset({"en"}))

    def _prep_one(self, item: dict):
        w = self._resample(item["audio"]["array"], int(item["audio"]["sampling_rate"]), self._sr).astype(np.float32)
        sil = trailing_silence(w)
        w = pad_short(w)
        f = self.fe(w, sampling_rate=SR, padding=True, truncation=False, return_attention_mask=True, return_tensors="np")
        L = int(f["attention_mask"][0].sum())
        mel = torch.from_numpy(f["input_features"][0][:, :L].astype(np.float32))
        return mel, sil

    @torch.inference_mode()
    def predict_batch(self, batch: list[dict]) -> list[float]:
        if not batch:
            return []
        prepped = list(self._pool.map(self._prep_one, batch))
        mels = [p[0] for p in prepped]
        sils = np.array([p[1] for p in prepped], dtype=np.float32)
        sil_t = torch.from_numpy(silence_features(sils)).to(self.device)
        # Use last assistant message when trained with self-supervised partner context, else empty context!
        if self.use_agent_context:
            contexts = [agent_context(item.get("messages")) for item in batch]
        else:
            contexts = [""] * len(batch)
        out = self.model.forward_mels(mels, contexts, sil_t)
        rw = F.softmax(out["raw_win"].float(), dim=-1).cpu().numpy()
        rj = F.softmax(out["raw_jnt"].float(), dim=-1).cpu().numpy()
        scores = derive_eot_from_volume_omni(rw, rj, mode=self.score_mode, val_calib=self.val_calib)
        return [float(s) for s in scores]


class OnaVolumeOmniEnsembleLiveKitAdapter:
    """Pure Self-Supervised Continuous-Volume Multi-Scale Ensemble (e.g. 1.7B + 0.6B, 0 turn labels!).
    Computes exact equal-weight (or env-configured) average of pure-volume log-odds scores from 2 checkpoints.
    """

    display_name = "Ona-Volume Omni Ensemble (1.7B + 0.6B Pure Continuous Volume · 0 Turn Labels)"

    def __init__(self, *, device: str | None = None) -> None:
        from eot_harness.streaming_stt import SAMPLE_RATE, resample_audio
        from transformers import WhisperFeatureExtractor

        self._sr = SAMPLE_RATE
        self._resample = resample_audio
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32 if (os.environ.get("ONA_FP32", "0") == "1" or not self.device.startswith("cuda")) else torch.bfloat16
        self.score_mode = os.environ.get("ONA_VOL_OMNI_MODE", "long_sil")
        ckpts_env = os.environ.get("ONA_VOL_ENS_CKPTS", "").strip()
        if ckpts_env:
            ckpt_paths = [p.strip() for p in ckpts_env.split(",") if p.strip()]
            w_env = os.environ.get("ONA_VOL_ENS_WEIGHTS", "").strip()
            if w_env:
                self.weights = [float(x) for x in w_env.split(",") if x.strip()]
            else:
                self.weights = [1.0 / len(ckpt_paths)] * len(ckpt_paths)
        else:
            w_a = float(os.environ.get("ONA_VOL_ENS_WA", "0.55"))
            ckpt_paths = [
                os.environ.get("ONA_VOL_ENS_A", "/workspace/ona_volume_omni/ona_volume_omni_17b_v3.pt"),
                os.environ.get("ONA_VOL_ENS_B", "/workspace/ona_volume_omni/ona_volume_omni_06b.pt"),
            ]
            self.weights = [w_a, 1.0 - w_a]
        ws_sum = sum(self.weights)
        self.weights = [w / ws_sum for w in self.weights]
        self.adapter_id = f"ona-volume-omni-ens{len(ckpt_paths)}-{self.score_mode}"

        self.models = []
        self.calibs = []
        self.use_ctxs = []
        for path in ckpt_paths:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            m = OnaVolumeOmni(
                backbone_path=ck.get("backbone", BACKBONE_06),
                r=ck.get("r", 16),
                alpha=ck.get("alpha", 32.0),
                head_dim=ck.get("head_dim", 512),
                n_wins=ck.get("n_wins", N_WINS),
                use_sil_feat=ck.get("use_sil_feat", True),
                dtype=self.dtype,
            ).to(self.device).eval()
            m.load_trainable_state_dict(ck["state"])
            self.models.append(m)
            self.calibs.append(ck.get("val_calib", None))
            self.use_ctxs.append(bool(ck.get("use_agent_context", False)))
            print(f"[OnaVolumeOmni-Ens] Loaded {path} ({ck.get('backbone')}, r={ck.get('r', 16)}, n_wins={ck.get('n_wins', N_WINS)}, sil={ck.get('use_sil_feat', True)}, ctx={self.use_ctxs[-1]}, step={ck.get('step')})", flush=True)
        self.fe = WhisperFeatureExtractor.from_pretrained(BACKBONE_06)
        self._pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))

    def supports_language(self, lang_code: str) -> bool:
        from eot_harness.languages import supports_language_code
        if os.environ.get("ONA_ALL_LANGS") == "1":
            return True
        return supports_language_code(lang_code, frozenset({"en"}))

    def _prep_one(self, item: dict):
        w = self._resample(item["audio"]["array"], int(item["audio"]["sampling_rate"]), self._sr).astype(np.float32)
        sil = trailing_silence(w)
        w = pad_short(w)
        f = self.fe(w, sampling_rate=SR, padding=True, truncation=False, return_attention_mask=True, return_tensors="np")
        L = int(f["attention_mask"][0].sum())
        mel = torch.from_numpy(f["input_features"][0][:, :L].astype(np.float32))
        return mel, sil

    @torch.inference_mode()
    def predict_batch(self, batch: list[dict]) -> list[float]:
        if not batch:
            return []
        prepped = list(self._pool.map(self._prep_one, batch))
        mels = [p[0] for p in prepped]
        sils = np.array([p[1] for p in prepped], dtype=np.float32)
        sil_t = torch.from_numpy(silence_features(sils)).to(self.device)
        ctx_empty = [""] * len(batch)
        ctx_agent = [agent_context(item.get("messages")) for item in batch] if any(self.use_ctxs) else ctx_empty
        outs = []
        for m, cal, uctx in zip(self.models, self.calibs, self.use_ctxs):
            out = m.forward_mels(mels, ctx_agent if uctx else ctx_empty, sil_t)
            rw = F.softmax(out["raw_win"].float(), dim=-1).cpu().numpy()
            rj = F.softmax(out["raw_jnt"].float(), dim=-1).cpu().numpy()
            outs.append(derive_eot_from_volume_omni(rw, rj, mode=self.score_mode, val_calib=cal))
        # Blend in log-odds space so sharp confident tails reinforce cleanly!
        eps = 1e-4
        z = np.zeros_like(outs[0], dtype=np.float32)
        for o, w in zip(outs, self.weights):
            lo = np.log(np.clip(o, eps, 1 - eps) / np.clip(1 - o, eps, 1 - eps))
            z += float(w) * lo
        z = np.clip(z, -20.0, 20.0)
        sc = 1.0 / (1.0 + np.exp(-z))
        return [float(s) for s in sc]
