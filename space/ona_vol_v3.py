"""Ona-Volume v3/v4: Dual-Physics Pure Self-Supervised Continuous Volume Projection."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ona_vol_v2 import (
    DB_CENTERS, DB_EDGES, HOP, HORIZON_MAX, HORIZON_WINS, JOINT_EDGES, LC,
    N_BINS, N_WINS, RS_DELAY, SR, WIN, MimiEnc, OnaVolumeV2, IncrementalOnaVolume,
    build_joint_ctx, causal_assertiveness_np, compute_vocal_envelope_np,
    derive_signals_from_volume_v2, extract_overlap_outcomes_np,
    leave_window_out_alpha, ordinal_ce_and_db_loss, prosody_12, steady_ref, window_mask,
)


class OnaVolumeV3(OnaVolumeV2):
    """Extends OnaVolumeV2 with sharp un-bridged raw-volume heads alongside smooth vocal-envelope heads."""
    def __init__(s, d=384, h=8, lower=8, upper=4):
        super().__init__(d=d, h=h, lower=lower, upper=upper)
        s.raw_now_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2 * 5 * N_BINS))
        s.raw_win_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2 * N_WINS * N_BINS))
        s.raw_jnt_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, N_WINS * 9))
        s.mono_raw_win = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * N_WINS * N_BINS))
        s.mono_raw_jnt = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, N_WINS * 9))
