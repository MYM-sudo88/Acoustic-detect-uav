# -*- coding: utf-8 -*-
"""
test_real_absolute_m1_m6_full32.py

Offline end-to-end M1-M6 CNN-SRP ablation on the REAL RTK test set,
using the COMPLETE 32-channel array.

Main design
-----------
1) The test windows and RTK DOA truth are taken from test_*.npz so that
   train / val / test split and window timing remain exactly the same as
   the dataset used for training.
2) For each selected test window, the original 32-channel WAV is read and
   preprocessed with dataset_meta.json settings (same fs_proc and band).
3) Multi-PHAT features are recomputed for ALL 32-channel microphone pairs:
       C(32, 2) = 496 pairs   [default --pair_set all]
4) M1-M6 are evaluated with the same pair set and the same SRP search grid.
5) No RMS pair weighting, no temporal fusion, no CNN-PHAT curve fusion,
   no tracking/fallback/smoothing. This isolates the six CNN ablation models.

M1: Standard PHAT (alpha=1) + hard-label CE
M2: Multi-PHAT + hard-label CE
M3: Standard PHAT (alpha=1) + Gaussian soft-label CE
M4: Standard PHAT (alpha=1) + Gaussian soft-label CE + expected-lag regression
M5: Multi-PHAT + Gaussian soft-label CE
M6: Multi-PHAT + Gaussian soft-label CE + expected-lag regression (full model)

Important
---------
- This script intentionally uses dataset_meta.json band_low_hz / band_high_hz.
  It does NOT silently change 80-6000 Hz to 500-1949 Hz, because the already
  trained M1-M6 checkpoints were trained from that dataset.
- --pair_set all is the paper-oriented full-array setting (496 pairs).
- --pair_set dataset is provided only as a diagnostic option and uses pairs.npy
  (for example the 160 long-baseline candidate pairs used by the dataset builder).

Outputs
-------
  ablation_doa_predictions.csv
  ablation_doa_summary.csv
  ablation_doa_by_file.csv
  ablation_doa_report.json

Example (Ubuntu / Bash)
-----------------------
python3 test_real_absolute_m1_m6_full32.py \
  --data_dir real_rtk_absolute_dataset_6_8_2 \
  --models_dir real_rtk_ablation_M1_M6 \
  --out_dir real_rtk_ablation_doa_test_M1_M6_full32 \
  --test_names 6_8_test_1,6_8_test_2 \
  --wav_root real_uav_records \
  --pair_set all \
  --az_step 1.0 \
  --el_min 0 \
  --el_max 60 \
  --el_step 1.0 \
  --feature_window_batch 4 \
  --cnn_batch_size 4096 \
  --score_chunk 4096
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

import torch
import torch.nn as nn


# ============================================================
# 1. Basic utilities
# ============================================================


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def next_pow2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def parse_names(text: str) -> Optional[set[str]]:
    text = str(text).strip()
    if not text or text.lower() == "all":
        return None
    return {x.strip() for x in text.split(",") if x.strip()}


def parse_models(text: str) -> List[str]:
    out = []
    for x in str(text).split(","):
        x = x.strip().upper()
        if not x:
            continue
        if x not in {"M1", "M2", "M3", "M4", "M5", "M6"}:
            raise ValueError(f"Unsupported model {x}; only M1,M2,M3,M4,M5,M6 are allowed")
        if x not in out:
            out.append(x)
    if not out:
        raise ValueError("--models is empty")
    return out


def parse_model_map(text: str) -> Dict[str, Path]:
    """Parse labels and checkpoint directories for same-architecture comparisons."""
    result: Dict[str, Path] = {}
    for item in text.split(","):
        label, separator, directory = item.strip().partition("=")
        if not separator or not label.strip() or not directory.strip():
            raise ValueError("--model_map expects LABEL=MODEL_DIR entries separated by commas")
        label = label.strip()
        if label in result:
            raise ValueError(f"Duplicate --model_map label: {label}")
        result[label] = Path(directory.strip())
    if not result:
        raise ValueError("--model_map is empty")
    return result


def wrap_deg180(x):
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def direction_unit(az_deg, el_deg):
    az = np.deg2rad(np.asarray(az_deg, dtype=np.float64))
    el = np.deg2rad(np.asarray(el_deg, dtype=np.float64))
    ce = np.cos(el)
    return np.stack(
        [ce * np.cos(az), ce * np.sin(az), np.sin(el)], axis=-1
    )


def angular_error_deg(az_pred, el_pred, az_true, el_true):
    up = direction_unit(az_pred, el_pred)
    ut = direction_unit(az_true, el_true)
    dot = np.sum(up * ut, axis=-1)
    dot = np.clip(dot, -1.0, 1.0)
    return np.rad2deg(np.arccos(dot))


def metric_pack(err: np.ndarray, signed: bool) -> Dict[str, float]:
    e = np.asarray(err, dtype=np.float64)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {"mae": np.nan, "rmse": np.nan, "p95": np.nan, "bias": np.nan}
    a = np.abs(e)
    return {
        "mae": float(np.mean(a)),
        "rmse": float(np.sqrt(np.mean(e * e))),
        "p95": float(np.percentile(a, 95.0)),
        "bias": float(np.mean(e)) if signed else float(np.mean(e)),
    }


def summarize_predictions(rows: List[Dict]) -> Dict[str, float]:
    if not rows:
        return {
            "n_windows": 0,
            "az_mae_deg": np.nan,
            "az_rmse_deg": np.nan,
            "az_p95_deg": np.nan,
            "el_mae_deg": np.nan,
            "el_rmse_deg": np.nan,
            "el_p95_deg": np.nan,
            "doa_mae_deg": np.nan,
            "doa_rmse_deg": np.nan,
            "doa_p95_deg": np.nan,
        }

    paz = np.asarray([r["pred_az_deg"] for r in rows], dtype=np.float64)
    pel = np.asarray([r["pred_el_deg"] for r in rows], dtype=np.float64)
    taz = np.asarray([r["true_az_deg"] for r in rows], dtype=np.float64)
    tel = np.asarray([r["true_el_deg"] for r in rows], dtype=np.float64)

    az_e = wrap_deg180(paz - taz)
    el_e = pel - tel
    doa_e = angular_error_deg(paz, pel, taz, tel)

    azm = metric_pack(az_e, signed=True)
    elm = metric_pack(el_e, signed=True)
    doam = metric_pack(doa_e, signed=False)

    return {
        "n_windows": int(len(rows)),
        "az_mae_deg": azm["mae"],
        "az_rmse_deg": azm["rmse"],
        "az_p95_deg": azm["p95"],
        "el_mae_deg": elm["mae"],
        "el_rmse_deg": elm["rmse"],
        "el_p95_deg": elm["p95"],
        "doa_mae_deg": doam["mae"],
        "doa_rmse_deg": doam["rmse"],
        "doa_p95_deg": doam["p95"],
    }


# ============================================================
# 2. CNN architecture and checkpoint loading
# ============================================================


class TDOACNN(nn.Module):
    """Same architecture as the M1-M6 ablation training script."""

    def __init__(
        self,
        n_alpha: int,
        n_lags: int,
        base_channels: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        c = int(base_channels)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(c, c * 2, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(c * 2, c * 2, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, int(n_lags)))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear((c * 2) * int(n_lags), 256),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(256, int(n_lags)),
        )

    def forward(self, x):
        z = self.encoder(x)
        z = self.pool(z)
        return self.head(z)


@dataclass
class ModelBundle:
    name: str
    model: nn.Module
    mu: torch.Tensor
    sd: torch.Tensor
    alpha_idx: torch.Tensor
    lag_grid: np.ndarray
    ckpt_info: Dict


def _safe_npz_get(npz_obj, key: str, default=None):
    return npz_obj[key] if key in npz_obj.files else default


def load_model_bundle(
    name: str,
    model_dir: Path,
    meta_alpha_list: np.ndarray,
    meta_lag_grid: np.ndarray,
    device: torch.device,
) -> ModelBundle:
    model_path = model_dir / "tdoa_cnn.pt"
    norm_path = model_dir / "tdoa_cnn_norm.npz"
    if not model_path.exists() or not norm_path.exists():
        raise FileNotFoundError(f"Missing {model_path} or {norm_path}")

    ckpt = torch.load(str(model_path), map_location=device)
    if not isinstance(ckpt, dict) or "model_state" not in ckpt:
        raise ValueError(f"{model_path} is not a compatible ablation checkpoint")

    n_alpha = int(ckpt["n_alpha"])
    n_lags = int(ckpt["n_lags"])
    model = TDOACNN(
        n_alpha=n_alpha,
        n_lags=n_lags,
        base_channels=int(ckpt.get("base_channels", 32)),
        dropout=float(ckpt.get("dropout", 0.2)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    with np.load(norm_path, allow_pickle=False) as d:
        mu = d["mu"].astype(np.float32)
        sd = d["sd"].astype(np.float32)
        lag_grid = (
            d["lag_grid"].astype(np.float32)
            if "lag_grid" in d.files
            else np.asarray(ckpt.get("lag_grid", meta_lag_grid), dtype=np.float32)
        )

        if "alpha_indices_in_dataset" in d.files:
            alpha_idx = d["alpha_indices_in_dataset"].astype(np.int64)
        elif "alpha_indices_in_dataset" in ckpt:
            alpha_idx = np.asarray(ckpt["alpha_indices_in_dataset"], dtype=np.int64)
        else:
            # Fallback for older checkpoints.
            if n_alpha == len(meta_alpha_list):
                alpha_idx = np.arange(len(meta_alpha_list), dtype=np.int64)
            elif n_alpha == 1:
                alpha_idx = np.array(
                    [int(np.argmin(np.abs(meta_alpha_list - 1.0)))], dtype=np.int64
                )
            else:
                raise ValueError(
                    f"{name}: cannot infer alpha indices: n_alpha={n_alpha}, "
                    f"dataset alpha count={len(meta_alpha_list)}"
                )

    if mu.shape != (n_alpha, n_lags) or sd.shape != (n_alpha, n_lags):
        raise ValueError(
            f"{name}: norm shape mismatch: mu={mu.shape}, sd={sd.shape}, "
            f"expected={(n_alpha, n_lags)}"
        )
    if len(alpha_idx) != n_alpha:
        raise ValueError(
            f"{name}: len(alpha_idx)={len(alpha_idx)} != n_alpha={n_alpha}"
        )
    if np.any(alpha_idx < 0) or np.any(alpha_idx >= len(meta_alpha_list)):
        raise ValueError(f"{name}: invalid alpha_idx={alpha_idx.tolist()}")
    if lag_grid.shape != (n_lags,):
        raise ValueError(f"{name}: lag_grid shape {lag_grid.shape}, expected {(n_lags,)}")
    if not np.allclose(lag_grid, meta_lag_grid, atol=1e-6):
        raise ValueError(f"{name}: model lag_grid is inconsistent with dataset lag_grid")

    sd[sd < 1e-6] = 1.0

    return ModelBundle(
        name=name,
        model=model,
        mu=torch.as_tensor(mu, dtype=torch.float32, device=device),
        sd=torch.as_tensor(sd, dtype=torch.float32, device=device),
        alpha_idx=torch.as_tensor(alpha_idx, dtype=torch.long, device=device),
        lag_grid=lag_grid,
        ckpt_info={
            "model_path": str(model_path),
            "norm_path": str(norm_path),
            "n_alpha": n_alpha,
            "n_lags": n_lags,
            "alpha_indices_in_dataset": alpha_idx.tolist(),
            "alpha_values": meta_alpha_list[alpha_idx].astype(float).tolist(),
            "best_epoch": ckpt.get("training_best_epoch", None),
            "ablation_name": ckpt.get("ablation", {}).get("name"),
            "ablation": ckpt.get("ablation", {}),
        },
    )


@torch.no_grad()
def infer_probabilities_from_features(
    bundle: ModelBundle,
    features_all: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """
    features_all: [B, P, A_dataset, L]
    return:       [B, P, L]
    """
    feat = torch.index_select(features_all, 2, bundle.alpha_idx)
    b, p, a, l = feat.shape
    flat = feat.reshape(b * p, a, l)

    out = []
    bs = max(int(batch_size), 1)
    for st in range(0, flat.shape[0], bs):
        ed = min(flat.shape[0], st + bs)
        xb = (flat[st:ed] - bundle.mu[None, :, :]) / bundle.sd[None, :, :]
        logits = bundle.model(xb[:, None, :, :])
        out.append(torch.softmax(logits, dim=1))

    return torch.cat(out, dim=0).reshape(b, p, l)


# ============================================================
# 3. Dataset test-window reconstruction
# ============================================================


def build_file_maps(meta: Dict) -> Tuple[Dict[int, Dict], Dict[str, Dict]]:
    by_idx: Dict[int, Dict] = {}
    by_name: Dict[str, Dict] = {}
    for f in meta.get("files", []):
        fi = int(f["file_index"])
        name = str(f["name"])
        by_idx[fi] = f
        by_name[name] = f
    return by_idx, by_name


def selected_test_file_indices(
    meta: Dict, selected_names: Optional[set[str]]
) -> set[int]:
    out = set()
    seen_names = set()
    for f in meta.get("files", []):
        if str(f.get("split", "")).lower() != "test":
            continue
        name = str(f["name"])
        if selected_names is None or name in selected_names:
            out.add(int(f["file_index"]))
            seen_names.add(name)

    if selected_names is not None:
        missing = selected_names - seen_names
        if missing:
            raise ValueError(f"The following --test_names were not found in test split: {sorted(missing)}")
    if not out:
        raise ValueError("No test files were selected")
    return out


def load_test_window_groups(
    data_dir: Path,
    meta: Dict,
    selected_names: Optional[set[str]],
) -> List[Dict]:
    file_by_idx, _ = build_file_maps(meta)
    selected_idx = selected_test_file_indices(meta, selected_names)

    buckets: Dict[Tuple[int, int], Dict[str, List]] = {}
    total_pair_rows = 0

    shards = sorted(data_dir.glob("test_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No test_*.npz found in {data_dir}")

    for path in shards:
        with np.load(path, allow_pickle=False) as d:
            fi_all = d["file_index"].astype(np.int64)
            mask = np.isin(fi_all, np.asarray(sorted(selected_idx), dtype=np.int64))
            n_sel = int(np.sum(mask))
            print(f"[LOAD] {path.name}: selected {n_sel}/{len(fi_all)}")
            if n_sel == 0:
                continue

            fi = fi_all[mask]
            ws = d["win_start_sample"].astype(np.int64)[mask]
            wc = d["win_center_sec"].astype(np.float64)[mask]
            azel = d["az_el_deg"].astype(np.float64)[mask]
            xyz = d["source_xyz_m"].astype(np.float64)[mask]

            total_pair_rows += n_sel
            for k in range(n_sel):
                key = (int(fi[k]), int(ws[k]))
                b = buckets.setdefault(
                    key,
                    {
                        "win_center_sec": [],
                        "az_el_deg": [],
                        "source_xyz_m": [],
                    },
                )
                b["win_center_sec"].append(float(wc[k]))
                b["az_el_deg"].append(azel[k])
                b["source_xyz_m"].append(xyz[k])

    if not buckets:
        raise RuntimeError("Selected test files contain no test windows")

    groups = []
    for (fi, ws), b in buckets.items():
        truth = np.median(np.asarray(b["az_el_deg"], dtype=np.float64), axis=0)
        xyz = np.median(np.asarray(b["source_xyz_m"], dtype=np.float64), axis=0)
        center_sec = float(np.median(np.asarray(b["win_center_sec"], dtype=np.float64)))
        groups.append(
            {
                "file_index": int(fi),
                "file_name": str(file_by_idx[fi]["name"]),
                "win_start_sample": int(ws),
                "win_center_sec": center_sec,
                "true_az": float(truth[0]),
                "true_el": float(truth[1]),
                "true_xyz": xyz,
            }
        )

    groups.sort(key=lambda g: (g["file_index"], g["win_start_sample"]))
    print(f"[LOAD] selected pair-wise rows used only for grouping/truth: {total_pair_rows}")
    print(f"[LOAD] reconstructed unique test windows: {len(groups)}")
    return groups


# ============================================================
# 4. WAV path resolution and dataset-matched preprocessing
# ============================================================


def _normalized_path_text(text: str) -> str:
    return str(text).replace("\\", os.sep).replace("/", os.sep)


def resolve_wav_path(
    file_info: Dict,
    data_dir: Path,
    wav_root: Optional[Path],
) -> Path:
    raw_text = str(file_info.get("wav", "")).strip()
    if not raw_text:
        raise FileNotFoundError(f"No wav path in dataset_meta for {file_info.get('name')}")

    norm_text = _normalized_path_text(raw_text)
    norm_path = Path(norm_text)
    basename = norm_path.name

    candidates: List[Path] = []

    # The path as stored, plus Linux-normalized version.
    candidates.append(Path(raw_text))
    candidates.append(norm_path)

    # Relative to current working directory and data_dir.
    candidates.append(Path.cwd() / norm_path)
    candidates.append(data_dir / norm_path)
    candidates.append(data_dir.parent / norm_path)

    if wav_root is not None:
        candidates.append(wav_root / basename)
        candidates.append(wav_root / norm_path)

    dedup = []
    seen = set()
    for p in candidates:
        ps = str(p)
        if ps not in seen:
            seen.add(ps)
            dedup.append(p)

    for p in dedup:
        if p.exists() and p.is_file():
            return p.resolve()

    # Last-resort basename search inside wav_root only.
    if wav_root is not None and wav_root.exists():
        hits = list(wav_root.rglob(basename))
        if len(hits) == 1:
            return hits[0].resolve()
        if len(hits) > 1:
            raise FileNotFoundError(
                f"Multiple WAV files named {basename} found under {wav_root}; "
                "please provide a more specific --wav_root"
            )

    raise FileNotFoundError(
        "Cannot find test WAV.\n"
        f"dataset_meta wav={raw_text}\n"
        f"tried={[str(p) for p in dedup]}\n"
        "Use --wav_root if WAV files are stored elsewhere."
    )


def resample_audio(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if int(fs_in) == int(fs_out):
        return x.astype(np.float32)
    g = math.gcd(int(fs_in), int(fs_out))
    y = signal.resample_poly(
        x,
        up=int(fs_out // g),
        down=int(fs_in // g),
        axis=0,
    )
    return y.astype(np.float32)


def bandpass_filter(
    x: np.ndarray,
    fs: int,
    low_hz: Optional[float],
    high_hz: Optional[float],
    order: int = 4,
) -> np.ndarray:
    nyq = 0.5 * float(fs)
    low = None if low_hz is None else float(low_hz)
    high = None if high_hz is None else float(high_hz)
    if low is not None and low <= 0:
        low = None
    if high is not None:
        high = min(high, nyq * 0.95)

    if low is not None and high is not None:
        sos = signal.butter(
            int(order), [low / nyq, high / nyq], btype="bandpass", output="sos"
        )
    elif low is not None:
        sos = signal.butter(int(order), low / nyq, btype="highpass", output="sos")
    elif high is not None:
        sos = signal.butter(int(order), high / nyq, btype="lowpass", output="sos")
    else:
        return x.astype(np.float32)

    try:
        return signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)
    except ValueError:
        return signal.sosfilt(sos, x, axis=0).astype(np.float32)


def preprocess_test_wav(
    file_info: Dict,
    meta: Dict,
    data_dir: Path,
    wav_root: Optional[Path],
) -> Tuple[np.ndarray, Path]:
    """Reproduce build_real_rtk_absolute_cnn_tdoa_dataset.py preprocessing."""
    wav_path = resolve_wav_path(file_info, data_dir, wav_root)

    fs_proc = int(meta["fs_proc"])
    band_low = float(meta["band_low_hz"])
    band_high = float(meta["band_high_hz"])

    crop_start_sec = float(file_info.get("crop_start_sec", 0.0) or 0.0)
    crop_end_sec = float(file_info.get("crop_end_sec", 0.0) or 0.0)

    with sf.SoundFile(str(wav_path), "r") as f:
        fs_in = int(f.samplerate)
        n_total = int(len(f))
        n_ch = int(f.channels)
        if n_ch != 32:
            raise ValueError(f"{wav_path}: channels={n_ch}, expected 32")

        s0 = int(round(crop_start_sec * fs_in)) if crop_start_sec > 0 else 0
        s1 = (
            min(n_total, int(round(crop_end_sec * fs_in)))
            if crop_end_sec > 0
            else n_total
        )
        if s1 <= s0:
            raise ValueError(
                f"{wav_path}: invalid crop range {crop_start_sec}..{crop_end_sec} sec"
            )
        f.seek(s0)
        x = f.read(s1 - s0, dtype="float32", always_2d=True)

    x = x.astype(np.float32)
    x = x - np.mean(x, axis=0, keepdims=True)
    x = resample_audio(x, fs_in, fs_proc)
    x = bandpass_filter(x, fs_proc, band_low, band_high, order=4)
    x = x - np.mean(x, axis=0, keepdims=True)

    return x.astype(np.float32), wav_path


# ============================================================
# 5. Full 32-channel pair set
# ============================================================


def build_all_pairs(num_mics: int = 32) -> np.ndarray:
    return np.asarray(
        [(i, j) for i in range(num_mics) for j in range(i + 1, num_mics)],
        dtype=np.int64,
    )


def load_dataset_pairs(data_dir: Path) -> np.ndarray:
    p = np.load(data_dir / "pairs.npy")
    p = np.asarray(p)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError(f"pairs.npy shape is invalid: {p.shape}")
    return p[:, :2].astype(np.int64)


def pair_baseline_stats(pair_ij: np.ndarray, mic_xyz: np.ndarray) -> Dict[str, float]:
    dv = mic_xyz[pair_ij[:, 1]] - mic_xyz[pair_ij[:, 0]]
    d = np.linalg.norm(dv, axis=1)
    return {
        "num_pairs": int(len(pair_ij)),
        "baseline_min_m": float(np.min(d)),
        "baseline_median_m": float(np.median(d)),
        "baseline_max_m": float(np.max(d)),
    }


# ============================================================
# 6. GPU/CPU Multi-PHAT feature extraction
# ============================================================


@torch.no_grad()
def extract_multi_alpha_features_torch(
    x_windows: np.ndarray,
    pair_ij: np.ndarray,
    alpha_list: np.ndarray,
    max_lag: int,
    device: torch.device,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Vectorized equivalent of builder gcc_multi_alpha_feature().

    x_windows: [B, N, 32], already dataset-preprocessed.
    return:    [B, P, A, 2*max_lag+1] float32 on device.

    Note: builder uses NumPy float64 FFT internally. For practical full-496-pair
    offline evaluation, this implementation uses torch float32 FFT, matching the
    normal realtime numerical precision while preserving the same formula,
    lag crop, per-row mean/std normalization, and [-8, 8] clip.
    """
    if x_windows.ndim != 3 or x_windows.shape[2] != 32:
        raise ValueError(f"x_windows must be [B,N,32], got {x_windows.shape}")

    x = torch.as_tensor(x_windows, dtype=torch.float32, device=device)
    x = x.permute(0, 2, 1).contiguous()  # [B,32,N]
    x = x - torch.mean(x, dim=-1, keepdim=True)

    n = int(x.shape[-1])
    nfft = next_pow2(2 * n)
    X = torch.fft.rfft(x, n=nfft, dim=-1)

    pi = torch.as_tensor(pair_ij[:, 0], dtype=torch.long, device=device)
    pj = torch.as_tensor(pair_ij[:, 1], dtype=torch.long, device=device)

    Xi = torch.index_select(X, 1, pi)
    Xj = torch.index_select(X, 1, pj)
    R = Xi * torch.conj(Xj)  # [B,P,F]
    mag = torch.abs(R)

    b = int(x.shape[0])
    p = int(pair_ij.shape[0])
    a = int(len(alpha_list))
    l = 2 * int(max_lag) + 1
    feat = torch.empty((b, p, a, l), dtype=torch.float32, device=device)

    for ai, alpha in enumerate(alpha_list.tolist()):
        alpha = float(alpha)
        if abs(alpha) < 1e-15:
            Rw = R
        else:
            denom = torch.clamp(torch.pow(mag, alpha), min=float(eps))
            Rw = R / denom

        cc_full = torch.fft.irfft(Rw, n=nfft, dim=-1)
        cc = torch.cat(
            [cc_full[..., -int(max_lag):], cc_full[..., : int(max_lag) + 1]],
            dim=-1,
        ).to(torch.float32)

        cc = cc - torch.mean(cc, dim=-1, keepdim=True)
        # np.std(..., ddof=0) equivalent after demeaning.
        sd = torch.sqrt(torch.mean(cc * cc, dim=-1, keepdim=True))
        cc = torch.where(sd > 1e-8, cc / torch.clamp(sd, min=1e-8), cc)
        cc = torch.clamp(cc, -8.0, 8.0)
        feat[:, :, ai, :] = cc

    return feat


# ============================================================
# 7. SRP candidate grid and interpolation lookup
# ============================================================


def make_direction_grid(
    az_min: float,
    az_max: float,
    az_step: float,
    el_min: float,
    el_max: float,
    el_step: float,
):
    az = np.arange(
        float(az_min), float(az_max) + 0.5 * float(az_step), float(az_step), dtype=np.float32
    )
    el = np.arange(
        float(el_min), float(el_max) + 0.5 * float(el_step), float(el_step), dtype=np.float32
    )
    AZ, EL = np.meshgrid(az, el, indexing="xy")
    cand_az = AZ.ravel().astype(np.float32)
    cand_el = EL.ravel().astype(np.float32)
    dirs = direction_unit(cand_az, cand_el).astype(np.float32)
    return cand_az, cand_el, dirs


def precompute_pair_candidate_lags(
    pair_ij: np.ndarray,
    mic_xyz: np.ndarray,
    dirs: np.ndarray,
    fs_proc: float,
    sound_speed: float,
) -> np.ndarray:
    # Builder near/far sign consistency:
    # geometric_lag = (d_i - d_j)/c*fs ≈ (r_j-r_i)·u/c*fs
    dv = mic_xyz[pair_ij[:, 1]] - mic_xyz[pair_ij[:, 0]]
    return ((dv @ dirs.T) * (float(fs_proc) / float(sound_speed))).astype(np.float32)


def build_interp_tables(
    lag_by_pair: np.ndarray,
    lag_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = np.asarray(lag_grid, dtype=np.float32)
    if grid.ndim != 1 or len(grid) < 2:
        raise ValueError("lag_grid must be a 1-D array with at least 2 points")
    step = float(np.median(np.diff(grid)))
    if step <= 0 or not np.allclose(np.diff(grid), step, atol=1e-6):
        raise ValueError("lag_grid must be uniformly increasing")

    lag = np.asarray(lag_by_pair, dtype=np.float32)
    valid = (lag >= grid[0] - 1e-6) & (lag <= grid[-1] + 1e-6)

    pos = (lag - float(grid[0])) / step
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0.astype(np.float32)

    # Make the exact upper endpoint interpolatable via the last segment.
    upper = i0 >= len(grid) - 1
    i0[upper] = len(grid) - 2
    frac[upper] = 1.0

    i0 = np.clip(i0, 0, len(grid) - 2)
    frac = np.clip(frac, 0.0, 1.0).astype(np.float32)
    return i0, frac, valid.astype(np.bool_)


@dataclass
class SRPLookup:
    i0: torch.Tensor
    frac: torch.Tensor
    valid: torch.Tensor
    cand_az: np.ndarray
    cand_el: np.ndarray


@torch.no_grad()
def score_one_window_full_grid(
    probs: torch.Tensor,
    lookup: SRPLookup,
    score_chunk: int,
) -> Tuple[float, float, float, int]:
    """
    probs: [P,L] on the same device as lookup.
    Equal-weight probability-domain SRP with linear lag interpolation.
    """
    if probs.ndim != 2:
        raise ValueError(f"probs must be [P,L], got {tuple(probs.shape)}")

    n_cand = int(lookup.i0.shape[1])
    chunk = n_cand if int(score_chunk) <= 0 else int(score_chunk)

    best_score = -float("inf")
    best_idx = -1

    for st in range(0, n_cand, chunk):
        ed = min(n_cand, st + chunk)
        i0 = lookup.i0[:, st:ed]
        frac = lookup.frac[:, st:ed]
        valid = lookup.valid[:, st:ed]

        v0 = torch.gather(probs, 1, i0)
        v1 = torch.gather(probs, 1, i0 + 1)
        vals = ((1.0 - frac) * v0 + frac * v1) * valid

        denom = torch.sum(valid, dim=0).clamp(min=1.0)
        scores = torch.sum(vals, dim=0) / denom

        val, idx_local = torch.max(scores, dim=0)
        val_f = float(val.item())
        if val_f > best_score:
            best_score = val_f
            best_idx = st + int(idx_local.item())

    if best_idx < 0:
        raise RuntimeError("SRP search produced no candidate")

    return (
        float(lookup.cand_az[best_idx]),
        float(lookup.cand_el[best_idx]),
        float(best_score),
        int(best_idx),
    )


# ============================================================
# 8. Main
# ============================================================


def main():
    ap = argparse.ArgumentParser(
        description="Full-32-channel M1-M6 real-RTK CNN-SRP ablation test"
    )
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--models_dir", type=str, default="")
    ap.add_argument(
        "--model_map", type=str, default="",
        help="Optional LABEL=MODEL_DIR,...; loads each checkpoint under its label (e.g. D1,D2,D4).",
    )
    ap.add_argument("--out_dir", type=str, default="real_rtk_ablation_doa_test_M1_M6_full32")
    ap.add_argument(
        "--test_names",
        type=str,
        default="6_8_test_1,6_8_test_2",
        help="Comma-separated test-record names; use 'all' for all test records",
    )
    ap.add_argument("--models", type=str, default="M1,M2,M3,M4,M5,M6")
    ap.add_argument(
        "--wav_root",
        type=str,
        default="",
        help="Optional root directory containing original 32-channel test WAV files",
    )
    ap.add_argument(
        "--pair_set",
        choices=["all", "dataset"],
        default="all",
        help="all = all C(32,2)=496 pairs; dataset = pairs.npy candidate pair set",
    )

    ap.add_argument("--az_min", type=float, default=-180.0)
    ap.add_argument("--az_max", type=float, default=180.0)
    ap.add_argument("--az_step", type=float, default=1.0)
    ap.add_argument("--el_min", type=float, default=0.0)
    ap.add_argument("--el_max", type=float, default=60.0)
    ap.add_argument("--el_step", type=float, default=1.0)

    ap.add_argument(
        "--feature_window_batch",
        type=int,
        default=4,
        help="How many 0.8-s windows are processed together during GPU Multi-PHAT extraction",
    )
    ap.add_argument(
        "--cnn_batch_size",
        type=int,
        default=4096,
        help="Pair-feature batch size for CNN inference",
    )
    ap.add_argument(
        "--score_chunk",
        type=int,
        default=4096,
        help="Number of DOA grid candidates per SRP scoring chunk; <=0 scores the full grid at once",
    )
    ap.add_argument(
        "--max_windows",
        type=int,
        default=0,
        help="Diagnostic only: stop after this many windows total; 0 means all",
    )
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if not args.model_map and not args.models_dir:
        ap.error("provide --models_dir or --model_map")
    models_dir = Path(args.models_dir) if args.models_dir else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_root = Path(args.wav_root) if args.wav_root else None

    meta = load_json(data_dir / "dataset_meta.json")
    file_by_idx, _ = build_file_maps(meta)

    fs_proc = int(meta["fs_proc"])
    seg_len = int(meta["seg_len_samples"])
    max_lag = int(meta["max_lag"])
    sound_speed = float(meta["sound_speed"])
    alpha_list = np.asarray(meta["alpha_list"], dtype=np.float32)
    lag_grid = np.asarray(meta["lag_grid"], dtype=np.float32)
    mic_xyz = np.asarray(meta["mic_xyz_m"], dtype=np.float32)
    if mic_xyz.shape != (32, 3):
        raise ValueError(f"mic_xyz_m shape={mic_xyz.shape}, expected (32,3)")
    if lag_grid.shape != (2 * max_lag + 1,):
        raise ValueError(
            f"lag_grid shape={lag_grid.shape}, expected {(2 * max_lag + 1,)}"
        )

    selected_names = parse_names(args.test_names)
    groups = load_test_window_groups(data_dir, meta, selected_names)
    if args.max_windows > 0:
        groups = groups[: int(args.max_windows)]

    if args.pair_set == "all":
        pair_ij = build_all_pairs(32)
    else:
        pair_ij = load_dataset_pairs(data_dir)

    pstats = pair_baseline_stats(pair_ij, mic_xyz)

    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )

    mapped_models = parse_model_map(args.model_map) if args.model_map else None
    model_names = list(mapped_models) if mapped_models else parse_models(args.models)
    bundles: Dict[str, ModelBundle] = {}
    for name in model_names:
        bundle = load_model_bundle(
            name,
            mapped_models[name] if mapped_models else models_dir / name,
            alpha_list,
            lag_grid,
            device,
        )
        if mapped_models and not all(
            bundle.ckpt_info["ablation"].get(key, False)
            for key in ("use_multi_phat", "use_soft_label", "use_expected_regression")
        ):
            raise ValueError(f"{name} is not a full M6-component checkpoint")
        bundles[name] = bundle

    cand_az, cand_el, dirs = make_direction_grid(
        args.az_min,
        args.az_max,
        args.az_step,
        args.el_min,
        args.el_max,
        args.el_step,
    )
    lag_by_pair = precompute_pair_candidate_lags(
        pair_ij, mic_xyz, dirs, fs_proc, sound_speed
    )
    max_abs_theory = float(np.max(np.abs(lag_by_pair)))
    i0_np, frac_np, valid_np = build_interp_tables(lag_by_pair, lag_grid)
    valid_fraction = float(np.mean(valid_np))
    del lag_by_pair

    lookup = SRPLookup(
        i0=torch.as_tensor(i0_np, dtype=torch.long, device=device),
        frac=torch.as_tensor(frac_np, dtype=torch.float32, device=device),
        valid=torch.as_tensor(valid_np.astype(np.float32), dtype=torch.float32, device=device),
        cand_az=cand_az,
        cand_el=cand_el,
    )
    del i0_np, frac_np, valid_np

    print("=" * 100)
    print("Offline FULL-32-channel M1-M6 real-RTK CNN-SRP ablation")
    print(f"data_dir          : {data_dir}")
    print(f"models_dir        : {models_dir}")
    print(f"out_dir           : {out_dir}")
    print(f"selected files    : {sorted(selected_names) if selected_names else 'ALL TEST FILES'}")
    print(f"test windows      : {len(groups)}")
    print(f"fs_proc           : {fs_proc} Hz")
    print(f"segment length    : {seg_len} samples = {seg_len / fs_proc:.3f} s")
    print(f"dataset band      : {meta['band_low_hz']} - {meta['band_high_hz']} Hz")
    print(f"alpha_list        : {alpha_list.astype(float).tolist()}")
    print(f"max_lag           : {max_lag} samples")
    print(f"pair_set          : {args.pair_set}")
    print(f"num pairs         : {len(pair_ij)}")
    print(
        "pair baselines    : "
        f"min={pstats['baseline_min_m']:.4f} m | "
        f"median={pstats['baseline_median_m']:.4f} m | "
        f"max={pstats['baseline_max_m']:.4f} m"
    )
    print(
        f"theory lag range  : ±{max_abs_theory:.3f} samples | "
        f"lag support=[{lag_grid[0]:.1f}, {lag_grid[-1]:.1f}] | "
        f"valid lookup={valid_fraction * 100:.4f}%"
    )
    print(
        f"grid              : az {args.az_min}:{args.az_step}:{args.az_max} | "
        f"el {args.el_min}:{args.el_step}:{args.el_max} | candidates={len(cand_az)}"
    )
    print(f"device            : {device}")
    if device.type == "cuda":
        print(f"gpu               : {torch.cuda.get_device_name(0)}")
    print(f"models            : {model_names}")
    for name in model_names:
        info = bundles[name].ckpt_info
        print(
            f"  {name}: alpha_idx={info['alpha_indices_in_dataset']} | "
            f"alpha={info['alpha_values']} | best_epoch={info['best_epoch']}"
        )
    print("=" * 100)

    if args.pair_set == "all" and len(pair_ij) != 496:
        raise RuntimeError(f"Expected 496 full pairs, got {len(pair_ij)}")

    if max_abs_theory > float(lag_grid[-1]) + 1e-3:
        print(
            "[WARN] Some full-array theoretical delays exceed CNN lag support. "
            "Those pair/candidate contributions are ignored by the valid mask."
        )

    # Group windows by file to avoid repeatedly loading WAV files.
    groups_by_file: Dict[int, List[Dict]] = defaultdict(list)
    for g in groups:
        groups_by_file[int(g["file_index"])].append(g)

    pred_rows: List[Dict] = []
    rows_by_model: Dict[str, List[Dict]] = {m: [] for m in model_names}

    global_done = 0
    total_windows = len(groups)
    t_all = time.perf_counter()

    for fi in sorted(groups_by_file):
        file_info = file_by_idx[fi]
        file_groups = groups_by_file[fi]
        print("\n" + "-" * 100)
        print(f"[WAV] preprocessing {file_info['name']} ({len(file_groups)} windows)")
        x_full, wav_path = preprocess_test_wav(file_info, meta, data_dir, wav_root)
        print(f"      wav             : {wav_path}")
        print(f"      processed shape : {x_full.shape} [samples, channels]")

        fw_batch = max(int(args.feature_window_batch), 1)

        for gb in range(0, len(file_groups), fw_batch):
            batch_groups = file_groups[gb : gb + fw_batch]
            windows = []
            valid_batch_groups = []

            for g in batch_groups:
                ws = int(g["win_start_sample"])
                we = ws + seg_len
                if ws < 0 or we > x_full.shape[0]:
                    raise RuntimeError(
                        f"Window out of range: file={g['file_name']} start={ws} end={we} "
                        f"processed_len={x_full.shape[0]}. "
                        "This means WAV preprocessing no longer matches dataset construction."
                    )
                windows.append(x_full[ws:we, :])
                valid_batch_groups.append(g)

            x_batch = np.stack(windows, axis=0).astype(np.float32)

            t_feat = time.perf_counter()
            features = extract_multi_alpha_features_torch(
                x_batch,
                pair_ij,
                alpha_list,
                max_lag,
                device,
            )
            feat_ms = (time.perf_counter() - t_feat) * 1000.0

            # Run all selected CNNs on exactly the same full-pair features.
            probs_by_model: Dict[str, torch.Tensor] = {}
            t_cnn = time.perf_counter()
            for name in model_names:
                probs_by_model[name] = infer_probabilities_from_features(
                    bundles[name],
                    features,
                    batch_size=args.cnn_batch_size,
                )
            cnn_ms = (time.perf_counter() - t_cnn) * 1000.0

            # Features are no longer needed once all model probabilities are ready.
            del features

            for bi, g in enumerate(valid_batch_groups):
                for name in model_names:
                    t_score = time.perf_counter()
                    pred_az, pred_el, best_score, best_idx = score_one_window_full_grid(
                        probs_by_model[name][bi],
                        lookup,
                        score_chunk=args.score_chunk,
                    )
                    score_ms = (time.perf_counter() - t_score) * 1000.0

                    az_err = float(wrap_deg180(pred_az - g["true_az"]))
                    el_err = float(pred_el - g["true_el"])
                    doa_err = float(
                        angular_error_deg(
                            pred_az,
                            pred_el,
                            g["true_az"],
                            g["true_el"],
                        )
                    )

                    row = {
                        "model": name,
                        "file_index": int(g["file_index"]),
                        "file_name": str(g["file_name"]),
                        "win_start_sample": int(g["win_start_sample"]),
                        "win_center_sec": float(g["win_center_sec"]),
                        "true_az_deg": float(g["true_az"]),
                        "true_el_deg": float(g["true_el"]),
                        "pred_az_deg": float(pred_az),
                        "pred_el_deg": float(pred_el),
                        "az_error_deg": az_err,
                        "el_error_deg": el_err,
                        "doa_error_deg": doa_err,
                        "best_score": float(best_score),
                        "best_candidate_index": int(best_idx),
                        "num_channels": 32,
                        "num_pairs": int(len(pair_ij)),
                        "pair_set": str(args.pair_set),
                        "feature_batch_total_ms": float(feat_ms),
                        "cnn_batch_total_ms": float(cnn_ms),
                        "srp_score_ms": float(score_ms),
                    }
                    pred_rows.append(row)
                    rows_by_model[name].append(row)

                global_done += 1
                if global_done % 10 == 0 or global_done == total_windows:
                    elapsed = time.perf_counter() - t_all
                    print(
                        f"      windows {global_done}/{total_windows} | "
                        f"elapsed={elapsed / 60.0:.1f} min",
                        flush=True,
                    )

            del probs_by_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del x_full

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------
    summary_rows = []
    by_file_rows = []

    print("\n" + "=" * 100)
    print("FINAL M1-M6 FULL-32-CHANNEL RESULTS")

    for name in model_names:
        s = summarize_predictions(rows_by_model[name])
        row = {
            "model": name,
            "n_windows": s["n_windows"],
            "num_channels": 32,
            "num_pairs": int(len(pair_ij)),
            "pair_set": str(args.pair_set),
            "az_mae_deg": s["az_mae_deg"],
            "az_rmse_deg": s["az_rmse_deg"],
            "az_p95_deg": s["az_p95_deg"],
            "el_mae_deg": s["el_mae_deg"],
            "el_rmse_deg": s["el_rmse_deg"],
            "el_p95_deg": s["el_p95_deg"],
            "doa_mae_deg": s["doa_mae_deg"],
            "doa_rmse_deg": s["doa_rmse_deg"],
            "doa_p95_deg": s["doa_p95_deg"],
        }
        summary_rows.append(row)

        print(
            f"[RESULT] {name} | "
            f"Az MAE/RMSE/P95={s['az_mae_deg']:.3f}/{s['az_rmse_deg']:.3f}/{s['az_p95_deg']:.3f} deg | "
            f"El={s['el_mae_deg']:.3f}/{s['el_rmse_deg']:.3f}/{s['el_p95_deg']:.3f} deg | "
            f"DOA={s['doa_mae_deg']:.3f}/{s['doa_rmse_deg']:.3f}/{s['doa_p95_deg']:.3f} deg"
        )

        file_names = sorted({r["file_name"] for r in rows_by_model[name]})
        for fn in file_names:
            rr = [r for r in rows_by_model[name] if r["file_name"] == fn]
            sfm = summarize_predictions(rr)
            by_file_rows.append(
                {
                    "model": name,
                    "file_name": fn,
                    "n_windows": sfm["n_windows"],
                    "num_channels": 32,
                    "num_pairs": int(len(pair_ij)),
                    "pair_set": str(args.pair_set),
                    "az_mae_deg": sfm["az_mae_deg"],
                    "az_rmse_deg": sfm["az_rmse_deg"],
                    "az_p95_deg": sfm["az_p95_deg"],
                    "el_mae_deg": sfm["el_mae_deg"],
                    "el_rmse_deg": sfm["el_rmse_deg"],
                    "el_p95_deg": sfm["el_p95_deg"],
                    "doa_mae_deg": sfm["doa_mae_deg"],
                    "doa_rmse_deg": sfm["doa_rmse_deg"],
                    "doa_p95_deg": sfm["doa_p95_deg"],
                }
            )

    pred_path = out_dir / "ablation_doa_predictions.csv"
    summary_path = out_dir / "ablation_doa_summary.csv"
    by_file_path = out_dir / "ablation_doa_by_file.csv"
    report_path = out_dir / "ablation_doa_report.json"

    write_csv(pred_path, pred_rows)
    write_csv(summary_path, summary_rows)
    write_csv(by_file_path, by_file_rows)

    total_sec = time.perf_counter() - t_all
    report = {
        "status": "complete",
        "data_dir": str(data_dir),
        "models_dir": str(models_dir),
        "out_dir": str(out_dir),
        "selected_test_names": sorted(selected_names) if selected_names else "all",
        "models": model_names,
        "num_test_windows": int(total_windows),
        "num_channels": 32,
        "pair_set": str(args.pair_set),
        "pair_stats": pstats,
        "fs_proc": fs_proc,
        "seg_len_samples": seg_len,
        "seg_dur_sec": float(seg_len / fs_proc),
        "band_low_hz": float(meta["band_low_hz"]),
        "band_high_hz": float(meta["band_high_hz"]),
        "alpha_list": alpha_list.astype(float).tolist(),
        "max_lag": max_lag,
        "lag_grid": lag_grid.astype(float).tolist(),
        "max_abs_theoretical_lag_samples": max_abs_theory,
        "lookup_valid_fraction": valid_fraction,
        "grid": {
            "az_min": float(args.az_min),
            "az_max": float(args.az_max),
            "az_step": float(args.az_step),
            "el_min": float(args.el_min),
            "el_max": float(args.el_max),
            "el_step": float(args.el_step),
            "num_candidates": int(len(cand_az)),
        },
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "model_info": {k: v.ckpt_info for k, v in bundles.items()},
        "summary": summary_rows,
        "by_file": by_file_rows,
        "runtime_seconds": float(total_sec),
        "notes": [
            "Test NPZ is used only to recover the fixed test windows and RTK DOA truth.",
            "CNN features are recomputed from original 32-channel WAV for the selected pair set.",
            "No RMS pair weighting is used.",
            "No temporal tracking/smoothing/fallback/CNN-PHAT curve fusion is used.",
            "Audio preprocessing uses dataset_meta band/fs settings to stay consistent with trained checkpoints.",
        ],
    }
    save_json(report_path, report)

    print("=" * 100)
    print("Finished.")
    print(f"summary     : {summary_path}")
    print(f"by file     : {by_file_path}")
    print(f"predictions : {pred_path}")
    print(f"report      : {report_path}")
    print(f"runtime     : {total_sec / 60.0:.2f} min")
    print("=" * 100)


if __name__ == "__main__":
    main()


# python test_real_rtk_m1_m6.py \
#   --data_dir real_rtk_absolute_dataset_6_8_2 \
#   --models_dir real_rtk_ablation_M1_M6 \
#   --out_dir real_rtk_ablation_doa_test_M1_M6_full32 \
#   --test_names 6_8_test_1,6_8_test_2 \
#   --wav_root real_uav_records \
#   --pair_set all \
#   --az_step 1.0 \
#   --el_min 0 \
#   --el_max 60 \
#   --el_step 1.0 \
#   --feature_window_batch 4 \
#   --cnn_batch_size 4096 \
#   --score_chunk 4096
