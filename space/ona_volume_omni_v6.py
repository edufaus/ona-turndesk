"""Ona-Volume Omni v6: First-Principles Pinned-Speech Continuous-Volume Architecture.
100% Pure Self-Supervised Continuous Volume — ZERO turn/EOT/INT labels, ZERO human transcripts, ZERO STT.

Four true architectural upgrades over v1-v5:
  1. Causal Last-Voiced-Frame (`e_voice`) Readout:
     Pins both LLM semantic taps AND audio_tower mid/3q prosody taps directly onto the LAST SPOKEN SYLLABLE
     (`v_end = max(1, T - round(trailing_silence / 0.08))`, strictly causal!) so semantic + intonational cues
     stay locked onto the last spoken word instead of washing out into dead silence during 0.5-1.2s hesitations!
  2. Fine-Grained 15-Step Continuous Volume Trajectory (`200 ms` steps out to `+3.0s`):
     In addition to 6-horizon `raw_win` / `raw_jnt` (+0.04..5.0s) and `fine_env` (+40..200ms GainNode),
     predicts continuous future dB (`traj_db [B, 2, 15]`) and physical silence (`mean_db < -22 dB`, `traj_sil [B, 2, 15]`)
     every 200ms out to +3.0s — giving razor-sharp time-resolved survival curves right through the 5% cut-off tail!
  3. Clean Substantive Partner Context (50% substantive >=3w English prompts / 50% audio-only dropout).
  4. Shared-Backbone Toggleable LoRA Inference (`OnaVolumeOmniV6SharedAdapter`):
     One single `Qwen3-ASR-1.7B` serves BOTH LoRA (`active=True`) and untouched pretrained Frozen (`active=False`)
     while sharing the frozen `audio_tower` encode!
"""
from __future__ import annotations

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
    BACKBONE_17,
    LORA_TARGETS,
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
    trailing_silence,
)
from ona_volume_omni import (
    DB_CENTERS,
    DB_EDGES,
    HORIZON_MAX_V2,
    HORIZON_WINS_V2,
    JOINT_EDGES,
    N_BINS,
    extract_pure_volume_logodds,
    ordinal_ce_and_db_loss,
)

N_WINS_V6 = len(HORIZON_WINS_V2)  # 6 horizons out to +5.0s
N_TRAJ = 15                        # 15 x 200ms (5 ticks @ 25Hz) = 3.0s fine continuous dB trajectory!
TRAJ_TICK_STEP = 5                 # 5 ticks = 200 ms


def pool_at_anchor(h: torch.Tensor, ends: list[int], frames=(1, 4)) -> torch.Tensor:
    """Strictly causal multi-scale pooling anchored at per-sample token index `ends[i]` (e.g. last voiced frame)."""
    return torch.stack([
        torch.cat([h[i, max(0, end - n):end].float().mean(0) for n in frames], dim=-1)
        for i, end in enumerate(ends)
    ], dim=0)


def llm_readout_voiced(hs, e: int, T: list[int], v_end: list[int], layers: tuple[int, ...]) -> list[torch.Tensor]:
    """Read LLM hidden states pinned strictly to the last voiced audio token `v_end[i]` (100% causal!)."""
    feats = []
    B = hs[layers[0]].shape[0]
    for L in layers:
        h = hs[L].float()
        last_v = []
        tail4_v = []
        for i in range(B):
            aud_start = e - T[i]
            ve = aud_start + v_end[i]  # strictly in [aud_start + 1, e]
            last_v.append(h[i, ve - 1])
            tail4_v.append(h[i, max(aud_start, ve - 4):ve].mean(0))
        feats += [torch.stack(last_v, dim=0), torch.stack(tail4_v, dim=0)]
    return feats


def compute_voiced_ends(T: list[int], sil_secs: np.ndarray) -> list[int]:
    """Map causal trailing silence (seconds) to last voiced audio_tower token index (1 token = 80ms)."""
    out = []
    for t_len, s in zip(T, sil_secs):
        sil_toks = int(round(max(0.0, float(s)) / 0.08))
        out.append(max(1, min(int(t_len), int(t_len) - sil_toks)))
    return out


def derive_eot_v6(
    raw_win_probs: np.ndarray,
    raw_jnt_probs: np.ndarray,
    traj_sil_logits: np.ndarray,
    mode: str = "v6_unified",
) -> np.ndarray:
    """Derive 100% pure-volume EOT score from BOTH 6-horizon volume distributions AND 15-step 200ms silence trajectory!
    Zero turn labels, zero learned LiveKit parameters — pure survival & handover log-odds!
    """
    eps = 1e-4
    # 1. 6-horizon log-odds tail (exact proven formula from v3-v5)
    X = extract_pure_volume_logodds(raw_win_probs, raw_jnt_probs)
    W = raw_win_probs.shape[2]
    ws = np.array([0.04, 0.12, 0.24, 0.26, 0.20, 0.14], dtype=np.float32)
    wh = np.array([0.04, 0.10, 0.14, 0.10, 0.06, 0.04], dtype=np.float32)
    z_hor = (X[:, :W] @ ws + X[:, W:] @ wh) / 1.5

    if mode == "logodds_tail":
        return (1.0 / (1.0 + np.exp(-np.clip(z_hor, -20.0, 20.0)))).astype(np.float32)

    # 2. Time-resolved 200ms survival trajectory over +0.6s..+3.0s (bins 3..14 = 12 steps!)
    #    traj_sil_logits[:, 0, k] is ALREADY exact log-odds of P(own_db < -22 dB in step k)!
    #    traj_sil_logits[:, 1, k] is log-odds of P(partner_db < -22 dB), so -traj_sil_logits[:, 1, k] = partner speech log-odds!
    lo_own_traj = np.clip(traj_sil_logits[:, 0, 3:], -10.0, 10.0)  # +0.6s .. +3.0s (12 steps)
    wt = np.array([0.08, 0.10, 0.11, 0.11, 0.10, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.05], dtype=np.float32)
    z_own_traj = (lo_own_traj @ wt) / 1.5

    # Partner speaking takeover over +0.2s..+2.2s (bins 1..10)
    lo_oth_sp = np.clip(-traj_sil_logits[:, 1, 1:11], -10.0, 10.0)
    wo = np.array([0.08, 0.12, 0.14, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07, 0.06], dtype=np.float32)
    z_oth_traj = (lo_oth_sp @ wo) / 1.8

    if mode == "traj_only":
        z = 0.80 * z_own_traj + 0.20 * z_oth_traj
    else:
        # v6_unified: combines coarse 5s horizons + fine 200ms survival/takeover trajectory!
        z = 0.50 * z_hor + 0.38 * z_own_traj + 0.12 * z_oth_traj
    return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)


class VolumeHeadV6(nn.Module):
    """Standalone multi-depth LayerNorm fusion + 100% pure continuous-volume heads (zero turn heads!)."""

    def __init__(self, blocks: list[int], head_dim: int = 640, n_wins: int = N_WINS_V6):
        super().__init__()
        self.blocks = list(blocks)
        self.head_dim = int(head_dim)
        self.n_wins = int(n_wins)
        self.norms = nn.ModuleList([nn.LayerNorm(n) for n in self.blocks])
        tot = sum(self.blocks)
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
        # 100% Pure Self-Supervised Continuous Volume Heads (ZERO turn/EOT/INT heads!)
        self.raw_win_head = nn.Linear(head_dim, 2 * self.n_wins * N_BINS)
        self.raw_jnt_head = nn.Linear(head_dim, self.n_wins * 9)
        self.fine_env_head = nn.Linear(head_dim, 2 * 5 * N_BINS)
        self.traj_db_head = nn.Linear(head_dim, 2 * N_TRAJ)
        self.traj_sil_head = nn.Linear(head_dim, 2 * N_TRAJ)

    def forward(self, raw_feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        parts = []
        idx = 0
        for f in raw_feats:
            if f.shape[1] == self.blocks[idx]:
                parts.append(self.norms[idx](f))
                idx += 1
            else:
                # Split concatenated multi-frame tail pools into equal per-frame blocks
                n_chunks = f.shape[1] // self.blocks[idx]
                for sub in f.chunk(n_chunks, dim=-1):
                    parts.append(self.norms[idx](sub))
                    idx += 1
        assert idx == len(self.blocks), f"block mismatch {idx} != {len(self.blocks)}"
        h = self.trunk(torch.cat(parts, dim=-1))
        B = h.shape[0]
        return {
            "raw_win": self.raw_win_head(h).view(B, 2, self.n_wins, N_BINS),
            "raw_jnt": self.raw_jnt_head(h).view(B, self.n_wins, 9),
            "fine_env": self.fine_env_head(h).view(B, 2, 5, N_BINS),
            "traj_db": self.traj_db_head(h).view(B, 2, N_TRAJ),
            "traj_sil": self.traj_sil_head(h).view(B, 2, N_TRAJ),
        }


class OnaVolumeOmniV6(nn.Module):
    """Pinned-Speech Direct Audio-to-LLM Continuous Volume Projection with Toggleable LoRA."""

    def __init__(
        self,
        backbone_path: str = BACKBONE_17,
        r: int = 16,
        alpha: float = 32.0,
        lora_dropout: float = 0.05,
        head_dim: int = 640,
        n_wins: int = N_WINS_V6,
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
        self.r = int(r)
        self.alpha = float(alpha)
        self.head_dim = int(head_dim)
        self.n_wins = int(n_wins)

        for p in self.thinker.parameters():
            p.requires_grad_(False)

        if grad_ckpt and hasattr(self.llm, "gradient_checkpointing_enable"):
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        self.lora_modules: list[LoRALinear] = []
        if self.r > 0:
            for li, layer in enumerate(self.llm.layers):
                for sub_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
                    for name in LORA_TARGETS:
                        base = getattr(parent, name, None)
                        if isinstance(base, nn.Linear):
                            wrapped = LoRALinear(base, r=self.r, alpha=self.alpha, dropout=lora_dropout)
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
        # 25 balanced semantic + prosodic blocks:
        #   6 end-of-seq LLM + 4 LAST-VOICED-FRAME LLM
        # + 3 end-of-seq audio_out + 6 end-of-seq audio_mid/3q
        # + 2 LAST-VOICED-FRAME audio_out + 4 LAST-VOICED-FRAME audio_mid/3q
        self.blocks = [d] * 6 + [d] * 4 + [o] * 3 + [a_d] * 6 + [o] * 2 + [a_d] * 4
        self.vol_head = VolumeHeadV6(self.blocks, head_dim=head_dim, n_wins=n_wins)
        self.register_buffer("db_centers", torch.tensor(DB_CENTERS, dtype=torch.float32), persistent=False)

    def set_lora_active(self, active: bool):
        for m in self.lora_modules:
            m.active = bool(active)

    def encode_audio(self, mels_list: list[torch.Tensor], dev):
        chunks, owner = build_mel_chunks(self.at, mels_list, dev, self.dtype)
        with torch.no_grad():
            return encode_audio_tower(self.at, self.out_len_fn, chunks, owner, len(mels_list), taps=self.at_taps)

    def extract_features_from_audio(self, tapped, ao, T: list[int], contexts: list[str], sil_secs: np.ndarray, dev, run_no_grad: bool = False) -> list[torch.Tensor]:
        v_end = compute_voiced_ends(T, sil_secs)
        if run_no_grad:
            with torch.no_grad():
                hs, e = llm_forward_hidden(self.llm, self.rope_fn, self.tok, self.ids, ao, T, contexts, dev)
        else:
            hs, e = llm_forward_hidden(self.llm, self.rope_fn, self.tok, self.ids, ao, T, contexts, dev)

        feats = (
            llm_readout(hs, e, T, self.llm_taps)
            + llm_readout_voiced(hs, e, T, v_end, self.llm_taps)
            + [pool_tail(ao, T)]
        )
        for li in self.at_taps:
            feats.append(pool_tail(tapped[li], T))
        # Pinned prosody/pitch/breath at LAST VOICED FRAME!
        feats.append(pool_at_anchor(ao, v_end, frames=(1, 4)))
        for li in self.at_taps:
            feats.append(pool_at_anchor(tapped[li], v_end, frames=(1, 4)))
        return feats

    def forward_mels(self, mels_list: list[torch.Tensor], contexts: list[str], sil_secs: np.ndarray, dev=None) -> dict[str, torch.Tensor]:
        if dev is None:
            dev = self.db_centers.device
        tapped, ao, T = self.encode_audio(mels_list, dev)
        feats = self.extract_features_from_audio(
            tapped, ao, T, contexts, sil_secs, dev, run_no_grad=(len(self.lora_modules) == 0),
        )
        return self.vol_head(feats)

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
        for k, v in self.vol_head.state_dict().items():
            sd["vol_head." + k] = v.detach().cpu()
        return sd

    def load_trainable_state_dict(self, sd: dict):
        for li, layer in enumerate(self.llm.layers):
            for sub_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
                for name in LORA_TARGETS:
                    m = getattr(parent, name, None)
                    if isinstance(m, LoRALinear):
                        k = f"llm.layers.{li}.{sub_name}.{name}"
                        if (k + ".A") in sd:
                            m.A.data.copy_(sd[k + ".A"].to(m.A.device, m.A.dtype))
                            m.B.data.copy_(sd[k + ".B"].to(m.B.device, m.B.dtype))
        sub = {k[len("vol_head."):]: v for k, v in sd.items() if k.startswith("vol_head.")}
        self.vol_head.load_state_dict(sub)


# ---------------------------------------------------------------------------
# Official LiveKit `eot-bench` Adapters for Ona-Volume Omni v6
# ---------------------------------------------------------------------------
class OnaVolumeOmniV6LiveKitAdapter:
    """Single-model official LiveKit adapter for Ona-Volume Omni v6 (Pinned-Speech Continuous Volume)."""

    display_name = "Ona-Volume Omni v6 (Pinned-Speech Pure Continuous Volume · 0 Turn Labels)"

    def __init__(self, *, ckpt_path: str | None = None, max_audio_sec: float = 8.0, device: str | None = None) -> None:
        from eot_harness.streaming_stt import SAMPLE_RATE, resample_audio
        from transformers import WhisperFeatureExtractor

        self._sr = SAMPLE_RATE
        self._resample = resample_audio
        self.ckpt_path = ckpt_path or os.environ.get("ONA_VOL_V6_CKPT", "/workspace/ona_volume_omni/ona_volume_omni_17b_v6.pt")
        self.score_mode = os.environ.get("ONA_VOL_V6_MODE", "v6_unified")
        self.max_audio_sec = float(max_audio_sec)
        self.adapter_id = f"ona-volume-omni-v6-{self.score_mode}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32 if (os.environ.get("ONA_FP32", "0") == "1" or not self.device.startswith("cuda")) else torch.bfloat16

        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.model = OnaVolumeOmniV6(
            backbone_path=ck.get("backbone", BACKBONE_17),
            r=ck.get("r", 16),
            alpha=ck.get("alpha", 32.0),
            head_dim=ck.get("head_dim", 640),
            n_wins=ck.get("n_wins", N_WINS_V6),
            dtype=self.dtype,
        ).to(self.device).eval()
        self.model.load_trainable_state_dict(ck["state"])
        self.fe = WhisperFeatureExtractor.from_pretrained(ck.get("backbone", BACKBONE_17))
        self._pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
        print(f"[OnaVolumeOmniV6] Loaded {self.ckpt_path} ({ck.get('backbone')}, r={ck.get('r')}, step={ck.get('step')}, mode={self.score_mode})", flush=True)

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
        ctxs = [agent_context(item.get("messages")) for item in batch]
        out = self.model.forward_mels(mels, ctxs, sils, dev=self.device)
        rw = F.softmax(out["raw_win"].float(), dim=-1).cpu().numpy()
        rj = F.softmax(out["raw_jnt"].float(), dim=-1).cpu().numpy()
        ts = out["traj_sil"].float().cpu().numpy()
        sc = derive_eot_v6(rw, rj, ts, mode=self.score_mode)
        return [float(s) for s in sc]


class OnaVolumeOmniV6SharedAdapter:
    """Shared-Backbone Pure-Volume Trio: ONE Qwen3-ASR-1.7B serves BOTH LoRA (active=True) & Frozen (active=False)
    sharing the exact same audio_tower forward pass + ONE Qwen3-ASR-0.6B LoRA! (Zero turn labels!)
    """

    display_name = "Ona-Volume Omni v6 Shared Trio (1.7B LoRA + 1.7B Frozen + 0.6B LoRA · 0 Turn Labels)"

    def __init__(self, *, max_audio_sec: float = 8.0, device: str | None = None) -> None:
        from eot_harness.streaming_stt import SAMPLE_RATE, resample_audio
        from transformers import WhisperFeatureExtractor

        self._sr = SAMPLE_RATE
        self._resample = resample_audio
        self.max_audio_sec = float(max_audio_sec)
        self.score_mode = os.environ.get("ONA_VOL_V6_MODE", "v6_unified")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32 if (os.environ.get("ONA_FP32", "0") == "1" or not self.device.startswith("cuda")) else torch.bfloat16
        self.adapter_id = f"ona-volume-omni-v6-shared-{self.score_mode}"

        ck17_p = os.environ.get("ONA_V6_CKPT_17", "/workspace/ona_volume_omni/ona_volume_omni_17b_v6.pt")
        ckfrz_p = os.environ.get("ONA_V6_CKPT_FRZ", "/workspace/ona_volume_omni/ona_volume_omni_17b_frz_v6.pt")
        ck06_p = os.environ.get("ONA_V6_CKPT_06", "/workspace/ona_volume_omni/ona_volume_omni_06b_v6.pt")
        w_env = os.environ.get("ONA_V6_WEIGHTS", "0.45,0.20,0.35")
        ws = [float(x) for x in w_env.split(",")]
        s_w = sum(ws)
        self.w17, self.wfrz, self.w06 = [w / s_w for w in ws]

        # Single shared Qwen3-ASR-1.7B backbone + toggleable LoRA + separate Frozen volume head!
        ck17 = torch.load(ck17_p, map_location="cpu", weights_only=False)
        self.model17 = OnaVolumeOmniV6(
            backbone_path=ck17.get("backbone", BACKBONE_17),
            r=ck17.get("r", 16), alpha=ck17.get("alpha", 32.0),
            head_dim=ck17.get("head_dim", 640), n_wins=ck17.get("n_wins", N_WINS_V6),
            dtype=self.dtype,
        ).to(self.device).eval()
        self.model17.load_trainable_state_dict(ck17["state"])

        ckfrz = torch.load(ckfrz_p, map_location="cpu", weights_only=False)
        self.head_frz = VolumeHeadV6(
            self.model17.blocks, head_dim=ckfrz.get("head_dim", 768), n_wins=ckfrz.get("n_wins", N_WINS_V6),
        ).to(self.device).eval()
        sub_frz = {k[len("vol_head."):]: v for k, v in ckfrz["state"].items() if k.startswith("vol_head.")}
        self.head_frz.load_state_dict(sub_frz)

        ck06 = torch.load(ck06_p, map_location="cpu", weights_only=False)
        self.model06 = OnaVolumeOmniV6(
            backbone_path=ck06.get("backbone", BACKBONE_06),
            r=ck06.get("r", 16), alpha=ck06.get("alpha", 32.0),
            head_dim=ck06.get("head_dim", 512), n_wins=ck06.get("n_wins", N_WINS_V6),
            dtype=self.dtype,
        ).to(self.device).eval()
        self.model06.load_trainable_state_dict(ck06["state"])

        self.fe = WhisperFeatureExtractor.from_pretrained(BACKBONE_06)
        self._pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
        print(
            f"[OnaVolumeOmniV6-Shared] Loaded 1.7B(step={ck17.get('step')}) + Frozen1.7B(step={ckfrz.get('step')}) "
            f"+ 0.6B(step={ck06.get('step')}) | weights=({self.w17:.2f},{self.wfrz:.2f},{self.w06:.2f}) | mode={self.score_mode}",
            flush=True,
        )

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

    def _score_out(self, out: dict[str, torch.Tensor]) -> np.ndarray:
        rw = F.softmax(out["raw_win"].float(), dim=-1).cpu().numpy()
        rj = F.softmax(out["raw_jnt"].float(), dim=-1).cpu().numpy()
        ts = out["traj_sil"].float().cpu().numpy()
        return derive_eot_v6(rw, rj, ts, mode=self.score_mode)

    @torch.inference_mode()
    def predict_batch(self, batch: list[dict]) -> list[float]:
        if not batch:
            return []
        prepped = list(self._pool.map(self._prep_one, batch))
        mels = [p[0] for p in prepped]
        sils = np.array([p[1] for p in prepped], dtype=np.float32)
        ctxs = [agent_context(item.get("messages")) for item in batch]

        # Shared audio_tower encode ONCE for both 1.7B LoRA AND 1.7B Frozen!
        tapped17, ao17, T17 = self.model17.encode_audio(mels, self.device)
        self.model17.set_lora_active(True)
        f17 = self.model17.extract_features_from_audio(tapped17, ao17, T17, ctxs, sils, self.device, run_no_grad=True)
        s17 = self._score_out(self.model17.vol_head(f17))

        self.model17.set_lora_active(False)
        ffrz = self.model17.extract_features_from_audio(tapped17, ao17, T17, ctxs, sils, self.device, run_no_grad=True)
        sfrz = self._score_out(self.head_frz(ffrz))
        self.model17.set_lora_active(True)

        s06 = self._score_out(self.model06.forward_mels(mels, ctxs, sils, dev=self.device))

        eps = 1e-4
        z = np.zeros_like(s17, dtype=np.float32)
        for s, w in ((s17, self.w17), (sfrz, self.wfrz), (s06, self.w06)):
            z += float(w) * np.log(np.clip(s, eps, 1 - eps) / np.clip(1 - s, eps, 1 - eps))
        sc = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        return [float(x) for x in sc]
