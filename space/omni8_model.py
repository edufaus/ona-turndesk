"""Ona-Omni v8 shared model architecture:
  - Direct raw-audio-to-LLM turn detection (ZERO Whisper STT, ZERO autoregressive decoding, ZERO Ona-Audio v8 overhead)
  - Supports BOTH Qwen/Qwen3-ASR-1.7B and Qwen/Qwen3-ASR-0.6B with toggleable LoRA (r=16, alpha=32)
  - Toggleable LoRA lets a single 1.7B backbone serve BOTH frozen multi-depth readout (Q17_MLP) AND LoRA-tuned 1.7B
    while sharing the frozen audio_tower forward pass!
  - Reads ONLY causal user audio (<= 8.0 s) + last assistant utterance (`agent_text`).
"""
from __future__ import annotations

import importlib.util
import math
import re
import sys
import types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

SR = 16000
WINDOW_S = 8.0
MAX_SAMPLES = int(WINDOW_S * SR)
MAX_CONTEXT_TOKENS = 64
SIL_DIM = 6
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

BACKBONE_06 = "Qwen/Qwen3-ASR-0.6B"
BACKBONE_17 = "Qwen/Qwen3-ASR-1.7B"


def norm_text(t: str) -> str:
    if not t:
        return ""
    s = re.sub(r"[^\w' ]+", " ", str(t).lower())
    return re.sub(r"\s+", " ", s).strip()


def agent_context(messages) -> str:
    for m in reversed(list(messages or [])):
        if m.get("role") == "assistant" and m.get("content"):
            return norm_text(m["content"])
    return ""


def bandlimit_4k(x: np.ndarray) -> np.ndarray:
    from scipy.signal import resample_poly
    if len(x) < 64:
        return x.astype(np.float32)
    return resample_poly(resample_poly(x, 1, 2), 2, 1)[:len(x)].astype(np.float32)


def trailing_silence(x: np.ndarray) -> float:
    """Causal trailing silence estimate in seconds (10 ms RMS steps, capped at 3.0 s)."""
    x = x[-6 * SR:]
    n = len(x) // 160
    if n < 5:
        return 0.0
    db = 10.0 * np.log10((x[:n * 160].reshape(n, 160) ** 2).mean(1) + 1e-10)
    thr = max(float(np.percentile(db, 95)) - 25.0, -65.0)
    sp = np.nonzero(db > thr)[0]
    return float(min(3.0, (n - 1 - sp[-1]) * 0.01 if len(sp) else n * 0.01))


def silence_features(s) -> np.ndarray:
    """Multi-scale causal silence features with fine resolution in the 0.05-0.30s decision zone."""
    s = np.asarray(s, np.float32)
    return np.stack([
        s,
        np.minimum(s, 0.15) / 0.15,
        np.minimum(s, 0.30) / 0.30,
        np.minimum(s, 0.60) / 0.60,
        np.minimum(s, 1.00),
        np.log1p(4.0 * s),
    ], axis=-1).astype(np.float32)


def pad_short(w: np.ndarray) -> np.ndarray:
    if len(w) >= 1600:
        return w
    return np.concatenate([np.zeros(1600 - len(w), np.float32), w])


def load_qwen3_asr_classes():
    if "qwen_asr" not in sys.modules:
        spec = importlib.util.find_spec("qwen_asr")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("qwen-asr==0.0.6 required: pip install --no-deps qwen-asr==0.0.6")
        pkg = types.ModuleType("qwen_asr")
        pkg.__path__ = list(spec.submodule_search_locations)
        sys.modules["qwen_asr"] = pkg
    from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import _get_feat_extract_output_lengths
    return Qwen3ASRForConditionalGeneration, _get_feat_extract_output_lengths


def prompt_ids(tok):
    ids = lambda s: tok(s, add_special_tokens=False).input_ids
    return (
        ids("<|im_start|>system\n"),
        ids("<|im_end|>\n<|im_start|>user\n<|audio_start|>"),
        ids("<|audio_end|><|im_end|>\n<|im_start|>assistant\n"),
    )


def build_mel_chunks(at, mels_list: list[torch.Tensor], device, dtype):
    step = at.n_window * 2
    chunks, owner = [], []
    for i, m in enumerate(mels_list):
        L = int(m.shape[1])
        if L > at.n_window_infer:
            m = m[:, -at.n_window_infer:]
            L = int(m.shape[1])
        m = m.to(device=device, dtype=dtype, non_blocking=True)
        for s in range(0, L, step):
            chunks.append(m[:, s:min(L, s + step)].T)
            owner.append(i)
    return chunks, owner


def encode_audio_tower(at, out_len_fn, chunks, owner, n, taps=()):
    clen = torch.tensor([c.shape[0] for c in chunks], dtype=torch.long)
    x = pad_sequence(chunks, batch_first=True).transpose(1, 2).unsqueeze(1)
    x = F.gelu(at.conv2d3(F.gelu(at.conv2d2(F.gelu(at.conv2d1(x))))))
    b, c, f, t = x.size()
    x = at.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
    x = x + at.positional_embedding.positional_embedding[:t, :].unsqueeze(0).to(x.dtype)
    tok = out_len_fn(clen).tolist()
    seqs = [[] for _ in range(n)]
    for j, i in enumerate(owner):
        seqs[i].append(x[j, :tok[j]])
    seqs = [torch.cat(s, dim=0) for s in seqs]
    T = [len(s) for s in seqs]
    h = pad_sequence(seqs, batch_first=True)
    B, Tm, _ = h.shape
    T_t = torch.tensor(T, device=h.device)
    mask = (torch.arange(Tm, device=h.device)[None] < T_t[:, None])[:, None, None, :]
    tapped = {}
    for li, layer in enumerate(at.layers, 1):
        sa = layer.self_attn
        y = layer.self_attn_layer_norm(h)
        q = sa.q_proj(y).view(B, Tm, sa.num_heads, -1).transpose(1, 2)
        k = sa.k_proj(y).view(B, Tm, sa.num_heads, -1).transpose(1, 2)
        v = sa.v_proj(y).view(B, Tm, sa.num_heads, -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        h = h + sa.out_proj(a.transpose(1, 2).reshape(B, Tm, -1))
        h = h + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(h))))
        if li in taps:
            tapped[li] = h
    out = at.proj2(at.act(at.proj1(at.ln_post(h))))
    return tapped, out, T


def pool_tail(h: torch.Tensor, T: list[int], frames=(1, 4, 16)) -> torch.Tensor:
    """Multi-scale tail pooling: 1 frame (~80ms), 4 frames (~320ms), 16 frames (~1.28s)."""
    return torch.stack([
        torch.cat([h[i, max(0, t - n):t].float().mean(0) for n in frames], dim=-1)
        for i, t in enumerate(T)
    ], dim=0)


def llm_forward_hidden(llm, rope_fn, tok, ids, audio_out, T, contexts, device):
    sys_ids, mid_ids, suf_ids = ids
    emb = llm.get_input_embeddings()
    seqs = []
    for i, c in enumerate(contexts):
        cids = tok(c, add_special_tokens=False).input_ids[-MAX_CONTEXT_TOKENS:] if c else []
        pre = torch.tensor(sys_ids + cids + mid_ids, device=device, dtype=torch.long)
        suf = torch.tensor(suf_ids, device=device, dtype=torch.long)
        seqs.append(torch.cat([emb(pre), audio_out[i, :T[i]].to(emb.weight.dtype), emb(suf)], dim=0))
    S = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), S, seqs[0].shape[1], device=device, dtype=seqs[0].dtype)
    am = torch.zeros(len(seqs), S, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        x[i, S - len(s):] = s
        am[i, S - len(s):] = 1
    pos, _ = rope_fn(am)
    hs = llm(inputs_embeds=x, attention_mask=am, position_ids=pos, use_cache=False, output_hidden_states=True).hidden_states
    return hs, S - len(suf_ids)


def llm_readout(hs, e: int, T: list[int], layers: tuple[int, ...]) -> list[torch.Tensor]:
    feats = []
    for L in layers:
        h = hs[L].float()
        feats += [
            h[:, -1],
            h[:, e - 1],
            torch.stack([h[i, max(e - 4, e - T[i]):e].mean(0) for i in range(h.shape[0])], dim=0),
        ]
    return feats


class LoRALinear(nn.Module):
    """Toggleable LoRA linear wrapper: when `active=False`, acts identically to the frozen base weight."""
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout)
        self.active = True
        in_f, out_f = base.in_features, base.out_features
        self.A = nn.Parameter(torch.empty(r, in_f, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        if not self.active:
            return y
        h = F.linear(self.drop(x.float()), self.A)
        delta = F.linear(h, self.B) * self.scale
        return y + delta.to(y.dtype)


class OmniV8LoRA(nn.Module):
    """Unified Direct Audio-to-LLM LoRA turn detector for Qwen3-ASR-0.6B or Qwen3-ASR-1.7B."""
    def __init__(
        self,
        backbone_path: str = BACKBONE_06,
        r: int = 16,
        alpha: float = 32.0,
        lora_dropout: float = 0.05,
        head_dim: int = 512,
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

        for p in self.thinker.parameters():
            p.requires_grad_(False)

        if grad_ckpt and hasattr(self.llm, "gradient_checkpointing_enable"):
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        self.lora_modules: list[LoRALinear] = []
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
        # 6 LM blocks + 3 audio_tower output tail pools + 6 mid/3q audio_tower tail pools
        self.blocks = [d] * 6 + [o] * 3 + [a_d] * 6
        self.norms = nn.ModuleList([nn.LayerNorm(n) for n in self.blocks])
        tot = sum(self.blocks) + SIL_DIM
        self.head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(tot, head_dim),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(head_dim, 1),
        )

    def set_lora_active(self, active: bool):
        for m in self.lora_modules:
            m.active = active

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
        for k, v in self.norms.state_dict().items():
            sd["norms." + k] = v.detach().cpu()
        for k, v in self.head.state_dict().items():
            sd["head." + k] = v.detach().cpu()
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
        self.norms.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("norms.")})
        self.head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("head.")})

    def encode_audio(self, mels_list: list[torch.Tensor]):
        dev = next(self.head.parameters()).device
        chunks, owner = build_mel_chunks(self.at, mels_list, dev, self.dtype)
        with torch.no_grad():
            tapped, out, T = encode_audio_tower(self.at, self.out_len_fn, chunks, owner, len(mels_list), taps=self.at_taps)
        return tapped, out.detach(), T

    def forward_from_audio(self, tapped, out, T, contexts: list[str], sil: torch.Tensor):
        dev = next(self.head.parameters()).device
        hs, e = llm_forward_hidden(self.llm, self.rope_fn, self.tok, self.ids, out, T, contexts, dev)
        feats = llm_readout(hs, e, T, self.llm_taps)
        for src in (out, tapped[self.at_taps[0]], tapped[self.at_taps[1]]):
            s_f = src.float()
            for n in (1, 4, 16):
                feats.append(torch.stack([s_f[i, max(0, T[i] - n):T[i]].mean(0) for i in range(len(T))], dim=0))
        normed = [norm(f) for norm, f in zip(self.norms, feats)]
        z = torch.cat(normed + [sil.float()], dim=-1)
        return self.head(z).squeeze(-1)

    def forward(self, mels_list: list[torch.Tensor], contexts: list[str], sil: torch.Tensor):
        tapped, out, T = self.encode_audio(mels_list)
        return self.forward_from_audio(tapped, out, T, contexts, sil)


class Q17MLPHead(nn.Module):
    """MLP head over standardized frozen Qwen3-ASR-1.7B multi-depth features + silence."""
    def __init__(self, q17_dim: int, hid: int = 512, drop: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(q17_dim + SIL_DIM, hid),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hid, hid // 2),
            nn.GELU(),
            nn.Dropout(drop * 0.6),
            nn.Linear(hid // 2, 1),
        )

    def forward(self, z_q17: torch.Tensor, sil: torch.Tensor):
        return self.net(torch.cat([z_q17, sil], dim=-1)).squeeze(-1)


@torch.no_grad()
def extract_q17_from_audio(thinker, tok, ids, tapped, out, T, contexts: list[str], device) -> torch.Tensor:
    at = thinker.audio_tower
    llm = thinker.model
    n_at = len(at.layers)
    n_lm = len(llm.layers)
    taps = (n_at // 2, (3 * n_at) // 4)
    lm_taps = (n_lm // 2, n_lm)
    enc = torch.cat([pool_tail(h, T) for h in (tapped[taps[0]], tapped[taps[1]], out)], dim=-1)
    hs, e = llm_forward_hidden(llm, thinker.get_rope_index, tok, ids, out, T, contexts, device)
    lm_f = torch.cat(llm_readout(hs, e, T, lm_taps), dim=-1)
    return torch.cat([enc, lm_f], dim=-1).float()


@torch.no_grad()
def extract_q17_batch(thinker, out_len_fn, tok, ids, mels_list: list[torch.Tensor], contexts: list[str],
                      device, dtype=torch.bfloat16) -> torch.Tensor:
    at = thinker.audio_tower
    n_at = len(at.layers)
    taps = (n_at // 2, (3 * n_at) // 4)
    chunks, owner = build_mel_chunks(at, mels_list, device, dtype)
    tapped, out, T = encode_audio_tower(at, out_len_fn, chunks, owner, len(mels_list), taps=taps)
    return extract_q17_from_audio(thinker, tok, ids, tapped, out, T, contexts, device)
