from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .utils import (
    ang_diff_deg,
    bandpass_filter,
    clamp_el_deg,
    decimate_for_bf,
    safe_div,
    wrap_deg180,
)


class TDOACNN(nn.Module):
    def __init__(self, n_alpha, n_lags, base_channels=32, dropout=0.2):
        super().__init__()
        c = int(base_channels)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(c, c * 2, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c * 2), nn.ReLU(inplace=True), nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(c * 2, c * 2, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c * 2), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, int(n_lags)))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear((c * 2) * int(n_lags), 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, int(n_lags)),
        )

    def forward(self, x):
        z = self.encoder(x)
        z = self.pool(z)
        return self.head(z)


class TDOACNNRuntime:
    def __init__(self):
        self.model = None
        self.device = None
        self.mu = None
        self.sd = None
        self.n_alpha = None
        self.n_lags = None
        self.alpha_list = None
        self.lag_grid = None

    def load(self, cfg):
        if not cfg.use_cnn_tdoa_srp:
            return False
        model_path = Path(cfg.tdoa_cnn_model_path)
        norm_path = Path(cfg.tdoa_cnn_norm_path)
        if not model_path.exists() or not norm_path.exists():
            print(
                f"[WARN] CNN-TDOA disabled: model exists={model_path.exists()}, norm exists={norm_path.exists()}",
                flush=True,
            )
            return False

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(str(model_path), map_location=device)
        norm = np.load(str(norm_path), allow_pickle=True)
        n_alpha = int(ckpt.get("n_alpha", norm.get("n_alpha", len(cfg.soft_phat_alpha_list))))
        n_lags = int(ckpt.get("n_lags", norm.get("n_lags", 2 * cfg.tdoa_max_lag + 1)))
        base_channels = int(ckpt.get("base_channels", 32))
        dropout = float(ckpt.get("dropout", 0.2))
        if n_lags != 2 * cfg.tdoa_max_lag + 1:
            raise RuntimeError(f"TDOA_MAX_LAG mismatch: model n_lags={n_lags}, cfg={cfg.tdoa_max_lag}")

        model = TDOACNN(n_alpha=n_alpha, n_lags=n_lags, base_channels=base_channels, dropout=dropout).to(device)
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        model.eval()

        mu = norm["mu"].astype(np.float32)
        sd = norm["sd"].astype(np.float32)
        sd[sd < 1e-6] = 1.0
        if mu.shape != (n_alpha, n_lags):
            raise RuntimeError(f"TDOA norm shape mismatch: mu.shape={mu.shape}, expected={(n_alpha, n_lags)}")
        alpha_list = np.asarray(
            ckpt.get("alpha_list", norm.get("alpha_list", cfg.soft_phat_alpha_list)),
            dtype=np.float32,
        )
        lag_grid = np.asarray(
            ckpt.get("lag_grid", norm.get("lag_grid", np.arange(-cfg.tdoa_max_lag, cfg.tdoa_max_lag + 1))),
            dtype=np.float32,
        )
        cfg_alpha_list = np.asarray(cfg.soft_phat_alpha_list, dtype=np.float32)
        if alpha_list.shape != cfg_alpha_list.shape or not np.allclose(alpha_list, cfg_alpha_list, atol=1e-6):
            raise RuntimeError(
                f"TDOA alpha list mismatch: model={alpha_list.tolist()}, cfg={cfg_alpha_list.tolist()}"
            )
        if lag_grid.shape != (n_lags,) or not np.allclose(
            lag_grid, np.arange(-cfg.tdoa_max_lag, cfg.tdoa_max_lag + 1), atol=1e-6
        ):
            raise RuntimeError(f"TDOA lag grid mismatch: model lag_grid={lag_grid.tolist()}")

        self.model = model
        self.device = device
        self.mu = mu
        self.sd = sd
        self.n_alpha = n_alpha
        self.n_lags = n_lags
        self.alpha_list = alpha_list
        self.lag_grid = lag_grid
        print(f"[TDOA-CNN] loaded: {model_path} | device={device} | n_alpha={n_alpha} | n_lags={n_lags}", flush=True)
        return True


def compute_loc_bandpassed(cfg, frame_32ch, fs):
    x = frame_32ch.astype(np.float32, copy=True)
    x = x - np.mean(x, axis=1, keepdims=True)
    return np.asarray(
        [
            bandpass_filter(x[ch], fs, cfg.bf_low_hz, cfg.bf_high_hz, order=cfg.bf_filter_order).astype(np.float32)
            for ch in range(x.shape[0])
        ],
        dtype=np.float32,
    )


def preprocess_event_frame(cfg, frame_32ch, fs, fixed_good_mask=None):
    if cfg.loc_resample_before_filter:
        x_full = frame_32ch.astype(np.float32, copy=True)
        x_full = x_full - np.mean(x_full, axis=1, keepdims=True)
        x_full, proc_fs = decimate_for_bf(x_full, fs, cfg.bf_proc_fs)
        x_full = np.asarray(
            [
                bandpass_filter(
                    x_full[ch],
                    proc_fs,
                    cfg.bf_low_hz,
                    cfg.bf_high_hz,
                    order=cfg.bf_filter_order,
                ).astype(np.float32)
                for ch in range(x_full.shape[0])
            ],
            dtype=np.float32,
        )
        x_full = x_full - np.mean(x_full, axis=1, keepdims=True)
    else:
        x_full = compute_loc_bandpassed(cfg, frame_32ch, fs)
        proc_fs = fs
    rms_full = np.sqrt(np.mean(x_full * x_full, axis=1) + 1e-12)
    manual_mask = np.ones(cfg.num_channels, dtype=bool)
    for ch in cfg.manual_disabled_channels:
        if 0 <= ch < cfg.num_channels:
            manual_mask[ch] = False

    if cfg.loc_fixed_channels is not None:
        good_mask = np.zeros(cfg.num_channels, dtype=bool)
        for ch in cfg.loc_fixed_channels:
            if 0 <= int(ch) < cfg.num_channels:
                good_mask[int(ch)] = True
        good_mask &= manual_mask & (rms_full > 1e-5)
    elif cfg.use_fixed_loc_channels and fixed_good_mask is not None:
        good_mask = fixed_good_mask.copy() & manual_mask
        if int(np.sum(good_mask)) < cfg.loc_fixed_min_channels:
            med = np.median(rms_full[manual_mask]) + 1e-12 if np.any(manual_mask) else np.median(rms_full) + 1e-12
            good_mask = (rms_full <= (cfg.loc_bad_ch_rms_ratio * med)) & (rms_full > 1e-5) & manual_mask
    else:
        if fixed_good_mask is not None and cfg.startup_require_fixed_mask:
            good_mask = fixed_good_mask.copy() & manual_mask
        else:
            med = np.median(rms_full[manual_mask]) + 1e-12 if np.any(manual_mask) else np.median(rms_full) + 1e-12
            good_mask = (rms_full <= (cfg.loc_bad_ch_rms_ratio * med)) & (rms_full > 1e-5) & manual_mask

        if np.sum(good_mask) < cfg.min_good_channels:
            idx = np.argsort(rms_full)[::-1]
            backup = np.zeros_like(good_mask, dtype=bool)
            count = 0
            for i in idx:
                if not manual_mask[i]:
                    continue
                backup[i] = True
                count += 1
                if count >= cfg.min_good_channels:
                    break
            good_mask = backup

    if cfg.use_dynamic_loc_topk:
        good_idx = np.where(good_mask)[0]
        if len(good_idx) > cfg.max_loc_channels:
            sel_idx = good_idx[np.argsort(rms_full[good_idx])[::-1][:cfg.max_loc_channels]]
            limited_mask = np.zeros_like(good_mask, dtype=bool)
            limited_mask[sel_idx] = True
            good_mask = limited_mask

    x = x_full[good_mask]
    if cfg.enable_channel_normalize and x.shape[0] > 0:
        x = x / (np.sqrt(np.mean(x * x, axis=1, keepdims=True) + cfg.channel_norm_eps))
    if not cfg.loc_resample_before_filter:
        x, proc_fs = decimate_for_bf(x, fs, cfg.bf_proc_fs)
    return x.astype(np.float32), good_mask, float(proc_fs), rms_full


def steering_delays_samples_xyz(cfg, mic_pos_xyz, az_deg, el_deg, fs, range_m=None):
    az = np.deg2rad(wrap_deg180(az_deg))
    el = np.deg2rad(clamp_el_deg(el_deg))
    u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    if range_m is None:
        tau = cfg.steering_delay_sign * (mic_pos_xyz @ u) / float(cfg.sound_speed)
    else:
        source_xyz = float(range_m) * u
        distance = np.linalg.norm(source_xyz[None, :] - mic_pos_xyz, axis=1)
        tau = -cfg.steering_delay_sign * distance / float(cfg.sound_speed)
    tau = tau - np.min(tau)
    return tau * float(fs)


def _next_pow2(n):
    n_fft = 1
    while n_fft < int(n):
        n_fft <<= 1
    return n_fft


def _validate_alpha_list(cfg):
    if cfg.use_multi_alpha_srp:
        alphas = [float(a) for a in cfg.soft_phat_alpha_list] or [float(cfg.soft_phat_alpha)]
    else:
        alphas = [float(cfg.soft_phat_alpha)]
    alphas = [float(np.clip(a, 0.0, 1.0)) for a in alphas]

    if cfg.soft_phat_alpha_weights is None:
        weights = np.ones(len(alphas), dtype=np.float64)
    else:
        weights = np.asarray(cfg.soft_phat_alpha_weights, dtype=np.float64)
        if len(weights) != len(alphas):
            raise ValueError("soft_phat_alpha_weights length mismatch")
        weights = np.maximum(weights, 0.0)
        if np.sum(weights) <= 1e-12:
            weights = np.ones(len(alphas), dtype=np.float64)
    return alphas, weights / (np.sum(weights) + 1e-12)


def gcc_phat_corr(cfg, sig_i, sig_j, n_fft=None, alpha=None):
    sig_i = np.asarray(sig_i, dtype=np.float32)
    sig_j = np.asarray(sig_j, dtype=np.float32)
    if n_fft is None:
        n_fft = _next_pow2(len(sig_i) + len(sig_j))
    if alpha is None:
        alpha = cfg.soft_phat_alpha
    xi = np.fft.rfft(sig_i, n=n_fft)
    xj = np.fft.rfft(sig_j, n=n_fft)
    g = xi * np.conj(xj)
    g_abs = np.abs(g)
    if cfg.use_soft_phat:
        g = g / ((g_abs ** float(alpha)) + cfg.gcc_eps)
    else:
        g = g / (g_abs + cfg.gcc_eps)
    cc = np.fft.irfft(g, n=n_fft)
    cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))
    return cc_shifted.astype(np.float32), int(len(cc_shifted) // 2)


def gcc_multi_alpha_corr(cfg, sig_i, sig_j, n_fft=None):
    sig_i = np.asarray(sig_i, dtype=np.float32)
    sig_j = np.asarray(sig_j, dtype=np.float32)
    if n_fft is None:
        n_fft = _next_pow2(len(sig_i) + len(sig_j))
    alphas, weights = _validate_alpha_list(cfg)
    xi = np.fft.rfft(sig_i, n=n_fft)
    xj = np.fft.rfft(sig_j, n=n_fft)
    g0 = xi * np.conj(xj)
    g_abs = np.abs(g0)
    cc_fused = None
    center = None
    for alpha, weight in zip(alphas, weights):
        if cfg.use_soft_phat:
            g = g0 / ((g_abs ** float(alpha)) + cfg.gcc_eps)
        else:
            g = g0 / (g_abs + cfg.gcc_eps)
        cc = np.fft.irfft(g, n=n_fft)
        cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))
        if cfg.multi_alpha_normalize_each_cc:
            cc_shifted = cc_shifted / (np.max(np.abs(cc_shifted)) + cfg.gcc_eps)
        if cc_fused is None:
            cc_fused = float(weight) * cc_shifted
            center = len(cc_shifted) // 2
        else:
            cc_fused += float(weight) * cc_shifted
    if cfg.multi_alpha_normalize_fused_cc:
        cc_fused = cc_fused / (np.max(np.abs(cc_fused)) + cfg.gcc_eps)
    return cc_fused.astype(np.float32), int(center)


def gcc_multi_alpha_feature_fixed_lag(cfg, sig_i, sig_j, n_fft=None):
    sig_i = np.asarray(sig_i, dtype=np.float32) - np.mean(sig_i)
    sig_j = np.asarray(sig_j, dtype=np.float32) - np.mean(sig_j)
    if n_fft is None:
        n_fft = _next_pow2(len(sig_i) + len(sig_j))
    alphas, _ = _validate_alpha_list(cfg)
    xi = np.fft.rfft(sig_i, n=n_fft)
    xj = np.fft.rfft(sig_j, n=n_fft)
    g0 = xi * np.conj(xj)
    g_abs = np.abs(g0)
    rows = []
    for alpha in alphas:
        if cfg.use_soft_phat:
            g = g0 / ((g_abs ** float(alpha)) + cfg.gcc_eps)
        else:
            g = g0 / (g_abs + cfg.gcc_eps)
        cc = np.fft.irfft(g, n=n_fft)
        cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))
        center = len(cc_shifted) // 2
        lo = center - int(cfg.tdoa_max_lag)
        hi = center + int(cfg.tdoa_max_lag) + 1
        row = np.zeros(2 * int(cfg.tdoa_max_lag) + 1, dtype=np.float32)
        src_lo, src_hi = max(lo, 0), min(hi, len(cc_shifted))
        dst_lo = src_lo - lo
        if src_hi > src_lo:
            row[dst_lo:dst_lo + (src_hi - src_lo)] = cc_shifted[src_lo:src_hi]
        if cfg.tdoa_cnn_feature_normalization == "dataset_zscore_clip":
            row = row - np.mean(row)
            std = float(np.std(row))
            if std > 1e-8:
                row = row / std
            row = np.clip(row, -float(cfg.tdoa_cnn_feature_clip), float(cfg.tdoa_cnn_feature_clip))
        elif cfg.tdoa_cnn_feature_normalization == "max_abs":
            row = row / (np.max(np.abs(row)) + cfg.gcc_eps)
        else:
            raise ValueError(
                f"Unknown tdoa_cnn_feature_normalization: {cfg.tdoa_cnn_feature_normalization}"
            )
        rows.append(row.astype(np.float32))
    return np.stack(rows, axis=0).astype(np.float32)


def select_tdoa_cnn_pairs(cfg, c, mic_pos_xyz=None):
    pairs_all = list(itertools.combinations(range(c), 2))
    if cfg.tdoa_cnn_pair_mode == "all":
        return pairs_all
    max_pairs = int(cfg.tdoa_cnn_max_pairs)
    if max_pairs <= 0 or max_pairs >= len(pairs_all):
        return pairs_all
    if cfg.tdoa_cnn_pair_mode == "long_baseline" and mic_pos_xyz is not None:
        scored = []
        for i, j in pairs_all:
            d = float(np.linalg.norm(mic_pos_xyz[i] - mic_pos_xyz[j]))
            scored.append((d, i, j))
        scored.sort(reverse=True)
        return [(i, j) for _, i, j in scored[:max_pairs]]
    return pairs_all[:max_pairs]


def normalize_nonnegative_curve(curve, eps=1e-12):
    curve = np.asarray(curve, dtype=np.float32)
    curve = curve - float(np.min(curve))
    curve = np.maximum(curve, 0.0)
    total = float(np.sum(curve))
    if total <= float(eps):
        return np.full_like(curve, 1.0 / max(len(curve), 1))
    return (curve / total).astype(np.float32)


def fuse_cnn_phat_curve(cfg, cnn_curve, phat_curve):
    cnn_prob = normalize_nonnegative_curve(cnn_curve, eps=cfg.gcc_eps)
    phat_prob = normalize_nonnegative_curve(phat_curve, eps=cfg.gcc_eps)
    weight = float(np.clip(cfg.tdoa_cnn_phat_fusion_weight, 0.0, 1.0))
    if cfg.tdoa_cnn_phat_fusion_adaptive:
        confidence = float(np.max(cnn_prob))
        lo = float(cfg.tdoa_cnn_phat_confidence_low)
        hi = float(cfg.tdoa_cnn_phat_confidence_high)
        quality = float(np.clip((confidence - lo) / max(hi - lo, cfg.gcc_eps), 0.0, 1.0))
        min_weight = float(np.clip(cfg.tdoa_cnn_phat_fusion_min_weight, 0.0, 1.0))
        max_weight = float(np.clip(cfg.tdoa_cnn_phat_fusion_max_weight, min_weight, 1.0))
        weight = min_weight + quality * (max_weight - min_weight)
    return ((1.0 - weight) * phat_prob + weight * cnn_prob).astype(np.float32)


@torch.no_grad()
def build_cnn_tdoa_srp_cache(cfg, runtime, x, pair_weights_ch=None, mic_pos_xyz=None):
    if runtime.model is None:
        raise RuntimeError("CNN-TDOA runtime is not loaded")
    c, _ = x.shape
    if pair_weights_ch is None:
        pair_weights_ch = np.ones(c, dtype=np.float64)
    else:
        pair_weights_ch = np.asarray(pair_weights_ch, dtype=np.float64)
    n_fft = _next_pow2(2 * x.shape[1])
    pairs_all = select_tdoa_cnn_pairs(cfg, c, mic_pos_xyz=mic_pos_xyz)
    features, phat_curves, pair_weights = [], [], []
    alpha_arr = np.asarray(cfg.soft_phat_alpha_list, dtype=np.float32)
    phat_index = int(np.argmin(np.abs(alpha_arr - 1.0)))
    for i, j in pairs_all:
        r = gcc_multi_alpha_feature_fixed_lag(cfg, x[i], x[j], n_fft=n_fft)
        if r.shape != runtime.mu.shape:
            raise RuntimeError(f"CNN-TDOA feature shape mismatch: R.shape={r.shape}, norm.shape={runtime.mu.shape}")
        features.append(((r - runtime.mu) / runtime.sd).astype(np.float32))
        phat_curves.append(r[phat_index])
        pair_weights.append(_pair_weight(cfg, pair_weights_ch[i], pair_weights_ch[j]))

    curves = []
    if features:
        features_np = np.stack(features, axis=0)[:, None, :, :].astype(np.float32)
        for st in range(0, len(features_np), max(1, int(cfg.tdoa_cnn_batch_size))):
            xb = torch.from_numpy(features_np[st:st + cfg.tdoa_cnn_batch_size]).to(runtime.device, non_blocking=True)
            logits = runtime.model(xb)
            prob = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)
            curves.extend([p for p in prob])
    if cfg.tdoa_cnn_phat_fusion_enable:
        curves = [
            fuse_cnn_phat_curve(cfg, cnn_curve, phat_curve)
            for cnn_curve, phat_curve in zip(curves, phat_curves)
        ]
    centers = [int(cfg.tdoa_max_lag)] * len(pairs_all)
    return pairs_all, curves, centers, np.maximum(np.asarray(pair_weights, dtype=np.float64), cfg.loc_pair_weight_eps)


def _pair_weight(cfg, wi, wj):
    wi = float(wi)
    wj = float(wj)
    if cfg.loc_pair_weight_mode == "uniform":
        return 1.0
    if cfg.loc_pair_weight_mode == "rms_mean":
        return 0.5 * (wi + wj)
    if cfg.loc_pair_weight_mode == "rms_geom":
        return float(np.sqrt(max(wi, 0.0) * max(wj, 0.0)))
    raise ValueError(f"Unknown loc_pair_weight_mode: {cfg.loc_pair_weight_mode}")


def build_srp_phat_cache(cfg, runtime, x, pair_weights_ch=None, mic_pos_xyz=None):
    if cfg.use_cnn_tdoa_srp and runtime is not None and runtime.model is not None:
        return build_cnn_tdoa_srp_cache(cfg, runtime, x, pair_weights_ch=pair_weights_ch, mic_pos_xyz=mic_pos_xyz)

    c, _ = x.shape
    if pair_weights_ch is None:
        pair_weights_ch = np.ones(c, dtype=np.float64)
    else:
        pair_weights_ch = np.asarray(pair_weights_ch, dtype=np.float64)
    n_fft = _next_pow2(2 * x.shape[1])
    pairs, corrs, centers, pair_weights = [], [], [], []
    for i, j in itertools.combinations(range(c), 2):
        if cfg.use_multi_alpha_srp:
            cc, center = gcc_multi_alpha_corr(cfg, x[i], x[j], n_fft=n_fft)
        else:
            cc, center = gcc_phat_corr(cfg, x[i], x[j], n_fft=n_fft, alpha=cfg.soft_phat_alpha)
        pairs.append((i, j))
        corrs.append(cc)
        centers.append(center)
        pair_weights.append(_pair_weight(cfg, pair_weights_ch[i], pair_weights_ch[j]))
    return pairs, corrs, centers, np.maximum(np.asarray(pair_weights, dtype=np.float64), cfg.loc_pair_weight_eps)


def srp_score_from_cache(cfg, pairs, corrs, centers, pair_weights, fs, mic_pos_xyz, channel_delay_samples, az_deg, el_deg, range_m=None):
    delays = steering_delays_samples_xyz(cfg, mic_pos_xyz, az_deg, el_deg, fs, range_m=range_m)
    delays = delays + np.asarray(channel_delay_samples) * (fs / cfg.sample_rate)
    score = 0.0
    weight_sum = 0.0
    for (i, j), cc, center, w in zip(pairs, corrs, centers, pair_weights):
        lag_pos = float(center + (delays[i] - delays[j]))
        if cfg.srp_interpolate_lag and 0.0 <= lag_pos <= float(len(cc) - 1):
            lag_lo = int(np.floor(lag_pos))
            lag_hi = min(lag_lo + 1, len(cc) - 1)
            frac = lag_pos - lag_lo
            value = float((1.0 - frac) * cc[lag_lo] + frac * cc[lag_hi])
            score += float(w) * value
            weight_sum += float(w)
        else:
            lag_idx = int(round(lag_pos))
            if 0 <= lag_idx < len(cc):
                score += float(w) * float(cc[lag_idx])
                weight_sum += float(w)
    if weight_sum <= 0.0:
        return -1e9
    return float(score / weight_sum)


def _quantized_score_key(cfg, az_deg, el_deg, range_m):
    def quantize(value, step):
        return round(float(value) / float(step)) * float(step)

    az_key = quantize(wrap_deg180(az_deg), cfg.temporal_score_quantize_az_deg)
    el_key = quantize(el_deg, cfg.temporal_score_quantize_el_deg)
    if range_m is None:
        return az_key, el_key, None
    return az_key, el_key, quantize(range_m, cfg.temporal_score_quantize_range_m)


def _fuse_temporal_score(cfg, score, az_deg, el_deg, range_m, temporal_score_cache, temporal_score_generation):
    if not cfg.temporal_score_fusion_enable or temporal_score_cache is None:
        return float(score)
    key = _quantized_score_key(cfg, az_deg, el_deg, range_m)
    prev = temporal_score_cache.get(key)
    if prev is None:
        fused = float(score)
    elif prev[1] == temporal_score_generation:
        fused = float(prev[0])
    elif prev[1] == temporal_score_generation - 1:
        w = float(np.clip(cfg.temporal_score_current_weight, 0.0, 1.0))
        fused = w * float(score) + (1.0 - w) * float(prev[0])
    else:
        fused = float(score)
    temporal_score_cache[key] = (float(fused), int(temporal_score_generation))
    overflow = len(temporal_score_cache) - int(cfg.temporal_score_cache_max_points)
    if overflow > 0:
        prune_count = max(overflow, int(cfg.temporal_score_cache_max_points) // 10)
        for old_key in list(temporal_score_cache)[:prune_count]:
            temporal_score_cache.pop(old_key, None)
    return float(fused)


def eval_azel_grid(
    cfg,
    x,
    fs,
    mic_pos_xyz,
    channel_delay_samples,
    az_grid,
    el_grid,
    srp_cache,
    range_m=None,
    temporal_score_cache=None,
    temporal_score_generation=0,
):
    pairs, corrs, centers, pair_weights = srp_cache
    scores = np.zeros((len(el_grid), len(az_grid)), dtype=np.float64)
    best_score = -1e18
    best_iaz = 0
    best_iel = 0
    for ie, el in enumerate(el_grid):
        for ia, az in enumerate(az_grid):
            score = srp_score_from_cache(
                cfg,
                pairs,
                corrs,
                centers,
                pair_weights,
                fs,
                mic_pos_xyz,
                channel_delay_samples,
                az,
                el,
                range_m=range_m,
            )
            score = _fuse_temporal_score(
                cfg,
                score,
                az,
                el,
                range_m,
                temporal_score_cache,
                temporal_score_generation,
            )
            scores[ie, ia] = score
            if score > best_score:
                best_score = score
                best_iaz = ia
                best_iel = ie
    return scores, best_score, best_iaz, best_iel


def eval_azel_range_grid(
    cfg,
    x,
    fs,
    mic_pos_xyz,
    channel_delay_samples,
    az_grid,
    el_grid,
    range_grid,
    srp_cache,
    temporal_score_cache=None,
    temporal_score_generation=0,
):
    scores = np.zeros((len(range_grid), len(el_grid), len(az_grid)), dtype=np.float64)
    best_score = -1e18
    best_ir = 0
    best_iaz = 0
    best_iel = 0
    for ir, range_m in enumerate(range_grid):
        score2d, score, ia, ie = eval_azel_grid(
            cfg,
            x,
            fs,
            mic_pos_xyz,
            channel_delay_samples,
            az_grid,
            el_grid,
            srp_cache,
            range_m=float(range_m),
            temporal_score_cache=temporal_score_cache,
            temporal_score_generation=temporal_score_generation,
        )
        scores[ir] = score2d
        if score > best_score:
            best_score = score
            best_ir = ir
            best_iaz = ia
            best_iel = ie
    return scores, best_score, best_ir, best_iaz, best_iel


def parabolic_refine_1d(grid, values, idx):
    idx = int(idx)
    if idx <= 0 or idx >= len(grid) - 1:
        return float(grid[idx])
    y1, y2, y3 = float(values[idx - 1]), float(values[idx]), float(values[idx + 1])
    denom = y1 - 2.0 * y2 + y3
    if abs(denom) < 1e-12:
        return float(grid[idx])
    delta = 0.5 * (y1 - y3) / denom
    return float(grid[idx] + delta * float(grid[1] - grid[0]))


def compute_peak_metrics(scores, best_indices):
    flat = scores.ravel()
    order = np.argsort(flat)[::-1]
    best_indices = tuple(int(x) for x in best_indices)
    best_idx_flat = int(np.ravel_multi_index(best_indices, scores.shape))
    best_score = float(scores[best_indices])
    second_score = 0.0
    for idx in order:
        if int(idx) != best_idx_flat:
            second_score = float(flat[idx])
            break
    return best_score, second_score, safe_div(best_score, second_score), safe_div(best_score - second_score, abs(best_score) + 1e-12)


def compute_peak_metrics_2d(scores2d, best_iel, best_iaz):
    return compute_peak_metrics(scores2d, (best_iel, best_iaz))


def refine_2d_peak(scores2d, az_grid, el_grid, best_iel, best_iaz):
    az_refined = float(az_grid[best_iaz])
    el_refined = float(el_grid[best_iel])
    if 0 < best_iaz < len(az_grid) - 1:
        az_refined = parabolic_refine_1d(az_grid, scores2d[best_iel, :], best_iaz)
    if 0 < best_iel < len(el_grid) - 1:
        el_refined = parabolic_refine_1d(el_grid, scores2d[:, best_iaz], best_iel)
    return wrap_deg180(az_refined), clamp_el_deg(el_refined)


def refine_3d_peak(scores3d, range_grid, az_grid, el_grid, best_ir, best_iel, best_iaz):
    scores2d = scores3d[int(best_ir)]
    az_refined, el_refined = refine_2d_peak(scores2d, az_grid, el_grid, best_iel, best_iaz)
    range_refined = float(range_grid[best_ir])
    if 0 < best_ir < len(range_grid) - 1:
        range_refined = parabolic_refine_1d(range_grid, scores3d[:, best_iel, best_iaz], best_ir)
    return az_refined, el_refined, float(range_refined)


def extract_top_indices_2d(scores2d, az_grid, el_grid, topk, min_sep_az, min_sep_el):
    flat = scores2d.ravel()
    order = np.argsort(flat)[::-1]
    picked = []
    n_el, n_az = scores2d.shape
    for idx in order:
        ie = int(idx // n_az)
        ia = int(idx % n_az)
        az = wrap_deg180(az_grid[ia])
        el = float(el_grid[ie])
        keep = True
        for pe, pa in picked:
            paz = wrap_deg180(az_grid[pa])
            pel = float(el_grid[pe])
            if abs(ang_diff_deg(az, paz)) < min_sep_az and abs(el - pel) < min_sep_el:
                keep = False
                break
        if keep:
            picked.append((ie, ia))
        if len(picked) >= topk:
            break
    return picked


def extract_top_indices_3d(scores3d, az_grid, el_grid, range_grid, topk, min_sep_az, min_sep_el):
    flat = scores3d.ravel()
    order = np.argsort(flat)[::-1]
    picked = []
    n_range, n_el, n_az = scores3d.shape
    for idx in order:
        ir, rem = divmod(int(idx), n_el * n_az)
        ie, ia = divmod(rem, n_az)
        az = wrap_deg180(az_grid[ia])
        el = float(el_grid[ie])
        keep = True
        for _, pe, pa in picked:
            paz = wrap_deg180(az_grid[pa])
            pel = float(el_grid[pe])
            if abs(ang_diff_deg(az, paz)) < min_sep_az and abs(el - pel) < min_sep_el:
                keep = False
                break
        if keep:
            picked.append((ir, ie, ia))
        if len(picked) >= topk:
            break
    return picked


def make_local_grid_1d(center_deg, half_range_deg, step_deg, wrap=False, lo=None, hi=None):
    grid = np.arange(
        float(center_deg) - float(half_range_deg),
        float(center_deg) + float(half_range_deg) + 0.5 * step_deg,
        step_deg,
        dtype=np.float64,
    )
    if wrap:
        grid = np.array([wrap_deg180(x) for x in grid], dtype=np.float64)
    if lo is not None or hi is not None:
        lo = -np.inf if lo is None else lo
        hi = np.inf if hi is None else hi
        grid = np.clip(grid, lo, hi)
        grid = np.unique(np.round(grid, 10))
    return grid


def make_nearfield_range_grid(cfg, center_range_m=None, track=False):
    if center_range_m is None:
        return np.arange(
            cfg.nearfield_range_min_m,
            cfg.nearfield_range_max_m + 0.5 * cfg.nearfield_range_coarse_step_m,
            cfg.nearfield_range_coarse_step_m,
            dtype=np.float64,
        )
    half_range = cfg.nearfield_track_half_range_m if track else cfg.nearfield_range_refine_half_m
    step = cfg.nearfield_track_step_m if track else cfg.nearfield_range_fine_step_m
    return make_local_grid_1d(
        center_range_m,
        half_range,
        step,
        lo=cfg.nearfield_range_min_m,
        hi=cfg.nearfield_range_max_m,
    )


def method_name(cfg, runtime):
    if cfg.use_cnn_tdoa_srp and runtime is not None and runtime.model is not None:
        return "cnn_tdoa_srp"
    return "multi_alpha_srp_phat" if cfg.use_multi_alpha_srp else "srp_phat"


def build_candidate_from_local_2d(
    cfg,
    runtime,
    x,
    fs,
    mic_pos_xyz,
    ch_delay,
    good_mask,
    center_az,
    center_el,
    half_az,
    half_el,
    step_az,
    step_el,
    search_mode,
    srp_cache,
    center_range_m=None,
    track_range=False,
    temporal_score_cache=None,
    temporal_score_generation=0,
):
    az_grid = make_local_grid_1d(center_az, half_az, step_az, wrap=True)
    el_grid = make_local_grid_1d(center_el, half_el, step_el, wrap=False, lo=0.0, hi=90.0)
    if cfg.nearfield_enable:
        range_grid = make_nearfield_range_grid(cfg, center_range_m=center_range_m, track=track_range)
        scores, _, best_ir, best_iaz, best_iel = eval_azel_range_grid(
            cfg,
            x,
            fs,
            mic_pos_xyz,
            ch_delay,
            az_grid,
            el_grid,
            range_grid,
            srp_cache,
            temporal_score_cache=temporal_score_cache,
            temporal_score_generation=temporal_score_generation,
        )
        az_refined, el_refined, range_refined = refine_3d_peak(
            scores,
            range_grid,
            az_grid,
            el_grid,
            best_ir,
            best_iel,
            best_iaz,
        )
        best_score, second_score, peak_ratio, peak_margin = compute_peak_metrics(scores, (best_ir, best_iel, best_iaz))
    else:
        scores, _, best_iaz, best_iel = eval_azel_grid(
            cfg,
            x,
            fs,
            mic_pos_xyz,
            ch_delay,
            az_grid,
            el_grid,
            srp_cache,
            temporal_score_cache=temporal_score_cache,
            temporal_score_generation=temporal_score_generation,
        )
        az_refined, el_refined = refine_2d_peak(scores, az_grid, el_grid, best_iel, best_iaz)
        range_refined = None
        best_score, second_score, peak_ratio, peak_margin = compute_peak_metrics_2d(scores, best_iel, best_iaz)
    global_el_lo = float(cfg.el_scan_coarse_start) - float(cfg.el_refine_half_range)
    global_el_hi = float(cfg.el_scan_coarse_end) + float(cfg.el_refine_half_range)
    el_boundary_hit = bool(
        el_refined <= global_el_lo + float(cfg.reject_el_search_boundary_margin_deg)
        or el_refined >= global_el_hi - float(cfg.reject_el_search_boundary_margin_deg)
    )
    confident = best_score >= cfg.bf_score_min and peak_ratio >= cfg.bf_peak_ratio_min and peak_margin >= cfg.bf_peak_margin_min
    if cfg.reject_el_search_boundary_enable and el_boundary_hit:
        confident = False
    return {
        "az_refined": float(az_refined),
        "el_refined": float(el_refined),
        "range_refined_m": None if range_refined is None else float(range_refined),
        "best_score": float(best_score),
        "second_score": float(second_score),
        "peak_ratio": float(peak_ratio),
        "peak_margin": float(peak_margin),
        "confident": bool(confident),
        "num_good_ch": int(np.sum(good_mask)),
        "good_channels": np.where(good_mask)[0].tolist(),
        "reason": "ok" if confident else "low_confidence",
        "el_boundary_hit": bool(el_boundary_hit),
        "search_mode": str(search_mode),
        "proc_fs": float(fs),
        "method": method_name(cfg, runtime),
    }


def build_global_or_locked_candidates(
    cfg,
    runtime,
    x,
    fs,
    mic_pos_xyz,
    ch_delay,
    good_mask,
    prev_az=None,
    force_global=False,
    srp_cache=None,
    temporal_score_cache=None,
    temporal_score_generation=0,
):
    el_grid = np.arange(cfg.el_scan_coarse_start, cfg.el_scan_coarse_end + 0.5 * cfg.el_scan_coarse_step, cfg.el_scan_coarse_step, dtype=np.float64)
    if cfg.hemisphere_lock_enable and prev_az is not None and not force_global:
        az_grid = make_local_grid_1d(prev_az, cfg.hemisphere_lock_half_range_az, cfg.hemisphere_lock_step_az, wrap=True)
        coarse_mode = "hemi_lock"
    else:
        az_grid = np.arange(cfg.az_scan_coarse_start, cfg.az_scan_coarse_end + 0.5 * cfg.az_scan_coarse_step, cfg.az_scan_coarse_step, dtype=np.float64)
        coarse_mode = "global"

    if cfg.nearfield_enable:
        range_grid = make_nearfield_range_grid(cfg)
        scores, _, _, _, _ = eval_azel_range_grid(
            cfg,
            x,
            fs,
            mic_pos_xyz,
            ch_delay,
            az_grid,
            el_grid,
            range_grid,
            srp_cache,
            temporal_score_cache=temporal_score_cache,
            temporal_score_generation=temporal_score_generation,
        )
        coarse_idx_list = extract_top_indices_3d(
            scores,
            az_grid,
            el_grid,
            range_grid,
            topk=cfg.global_coarse_topk,
            min_sep_az=cfg.global_coarse_min_sep_az_deg,
            min_sep_el=cfg.global_coarse_min_sep_el_deg,
        )
        centers = [(float(range_grid[ir]), float(el_grid[ie]), float(az_grid[ia])) for ir, ie, ia in coarse_idx_list]
    else:
        scores, _, _, _ = eval_azel_grid(
            cfg,
            x,
            fs,
            mic_pos_xyz,
            ch_delay,
            az_grid,
            el_grid,
            srp_cache,
            temporal_score_cache=temporal_score_cache,
            temporal_score_generation=temporal_score_generation,
        )
        coarse_idx_list = extract_top_indices_2d(
            scores,
            az_grid,
            el_grid,
            topk=cfg.global_coarse_topk,
            min_sep_az=cfg.global_coarse_min_sep_az_deg,
            min_sep_el=cfg.global_coarse_min_sep_el_deg,
        )
        centers = [(None, float(el_grid[ie]), float(az_grid[ia])) for ie, ia in coarse_idx_list]
    return [
        build_candidate_from_local_2d(
            cfg,
            runtime,
            x,
            fs,
            mic_pos_xyz,
            ch_delay,
            good_mask,
            center_az,
            center_el,
            cfg.az_refine_half_range,
            cfg.el_refine_half_range,
            cfg.az_scan_fine_step,
            cfg.el_scan_fine_step,
            coarse_mode,
            srp_cache,
            center_range_m=center_range,
            temporal_score_cache=temporal_score_cache,
            temporal_score_generation=temporal_score_generation,
        )
        for center_range, center_el, center_az in centers
    ]


def candidate_total_score(cfg, c, prev_az=None, prev_el=None, prev_range_m=None):
    s = float(c["best_score"])
    if prev_az is not None:
        az_jump = abs(ang_diff_deg(c["az_refined"], prev_az))
        s -= cfg.candidate_az_penalty * az_jump
        if az_jump > 15.0:
            s -= 0.03 * (az_jump - 15.0)
    if prev_el is not None:
        el_jump = abs(float(c["el_refined"]) - float(prev_el))
        s -= cfg.candidate_el_penalty * el_jump
        if el_jump > 10.0:
            s -= 0.02 * (el_jump - 10.0)
    if prev_range_m is not None and c.get("range_refined_m") is not None:
        s -= cfg.candidate_range_penalty * abs(float(c["range_refined_m"]) - float(prev_range_m))
    return s


def srp_localize_azel_realtime(
    cfg,
    runtime,
    frame_32ch,
    fs,
    mic_pos_xyz_full,
    fixed_good_mask=None,
    track_center_az=None,
    track_center_el=None,
    track_center_range_m=None,
    track_mode=False,
    prev_good_az=None,
    prev_good_el=None,
    prev_good_range_m=None,
    force_global_reacquire=False,
    temporal_score_cache=None,
    temporal_score_generation=0,
):
    x, good_mask, proc_fs, rms_full = preprocess_event_frame(cfg, frame_32ch, fs, fixed_good_mask=fixed_good_mask)
    mic_pos_xyz = mic_pos_xyz_full[good_mask]
    ch_delay = np.asarray(cfg.channel_delay_samples, dtype=np.float64)[good_mask]

    if x.shape[0] < cfg.min_good_channels or x.shape[1] < int(0.04 * proc_fs):
        return None, {
            "confident": False,
            "reason": "too_short_or_too_few_channels",
            "num_good_ch": int(x.shape[0]),
            "proc_fs": float(proc_fs),
            "method": method_name(cfg, runtime),
        }

    rms_good = np.asarray(rms_full[good_mask], dtype=np.float64)
    if cfg.loc_use_pair_weight:
        rms_good = rms_good / (np.max(rms_good) + cfg.loc_pair_weight_eps)
        pair_weights_ch = np.maximum(rms_good, cfg.loc_pair_weight_eps)
    else:
        pair_weights_ch = np.ones(len(rms_good), dtype=np.float64)

    srp_cache = build_srp_phat_cache(cfg, runtime, x, pair_weights_ch=pair_weights_ch, mic_pos_xyz=mic_pos_xyz)

    if track_mode and track_center_az is not None and track_center_el is not None:
        track_cand = build_candidate_from_local_2d(
            cfg,
            runtime,
            x,
            proc_fs,
            mic_pos_xyz,
            ch_delay,
            good_mask,
            track_center_az,
            track_center_el,
            cfg.track_half_range_az,
            cfg.track_half_range_el,
            cfg.track_step_az,
            cfg.track_step_el,
            "track",
            srp_cache,
            center_range_m=track_center_range_m,
            track_range=True,
            temporal_score_cache=temporal_score_cache,
            temporal_score_generation=temporal_score_generation,
        )
        track_ok = (
            track_cand["best_score"] >= cfg.bf_score_min
            and track_cand["peak_ratio"] >= cfg.track_reacquire_ratio
            and track_cand["peak_margin"] >= cfg.track_reacquire_margin
        )
        if track_ok:
            return (track_cand["az_refined"], track_cand["el_refined"]), track_cand

    candidates = build_global_or_locked_candidates(
        cfg,
        runtime,
        x,
        proc_fs,
        mic_pos_xyz,
        ch_delay,
        good_mask,
        prev_az=prev_good_az,
        force_global=force_global_reacquire,
        srp_cache=srp_cache,
        temporal_score_cache=temporal_score_cache,
        temporal_score_generation=temporal_score_generation,
    )
    if not candidates:
        return None, {
            "confident": False,
            "reason": "no_candidate",
            "num_good_ch": int(np.sum(good_mask)),
            "proc_fs": float(proc_fs),
            "method": method_name(cfg, runtime),
        }

    best = max(candidates, key=lambda c: candidate_total_score(cfg, c, prev_good_az, prev_good_el, prev_good_range_m))
    return (best["az_refined"], best["el_refined"]), best
