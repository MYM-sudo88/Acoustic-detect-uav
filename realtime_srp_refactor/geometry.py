from __future__ import annotations

import numpy as np


def build_mic_positions_xyz(cfg):
    if cfg.mic_xyz_m is not None:
        mic_xyz = np.asarray(cfg.mic_xyz_m, dtype=np.float64)
        expected_shape = (cfg.num_channels, 3)
        if mic_xyz.shape != expected_shape:
            raise ValueError(f"mic_xyz_m shape={mic_xyz.shape}, expected={expected_shape}")
        return mic_xyz

    pos = []
    rot = np.deg2rad(cfg.array_rotation_offset_deg)
    for spoke_idx in range(cfg.num_spokes):
        if cfg.array_clockwise:
            ang = rot - 2.0 * np.pi * spoke_idx / cfg.num_spokes
        else:
            ang = rot + 2.0 * np.pi * spoke_idx / cfg.num_spokes
        c = np.cos(ang)
        s = np.sin(ang)
        for r in cfg.spoke_radii_m:
            pos.append([r * c, r * s, 0.0])

    pos = np.asarray(pos, dtype=np.float64)
    pos_mapped = np.zeros_like(pos)
    for raw_ch, logical_ch in enumerate(cfg.channel_map):
        pos_mapped[raw_ch] = pos[logical_ch]
    return pos_mapped


def describe_channel_map(cfg, mic_pos_xyz):
    rows = []
    for raw_ch, logical_ch in enumerate(cfg.channel_map):
        spoke = int(logical_ch) // cfg.mics_per_spoke
        radius_idx = int(logical_ch) % cfg.mics_per_spoke
        x, y, z = mic_pos_xyz[raw_ch]
        rows.append(
            {
                "raw_ch": raw_ch,
                "logical_ch": int(logical_ch),
                "spoke": spoke,
                "radius_idx": radius_idx,
                "x": float(x),
                "y": float(y),
                "z": float(z),
            }
        )
    return rows
