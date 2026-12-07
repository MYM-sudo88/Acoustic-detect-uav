# evaluate_real_rtk_tdoa_cnn.py
# =========================================================
# Evaluate a trained CNN-TDOA model on val_*.npz or test_*.npz shards.
#
# Reports CNN argmax and probability-expectation predictions, plus two
# non-learned baselines:
#   - GCC-PHAT: alpha closest to 1.0
#   - mean-alpha GCC: average curve across all alpha values
# =========================================================

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from train_real_rtk_tdoa_cnn_final import TDOACNN


def metrics_from_prediction(pred_lag: np.ndarray, true_lag: np.ndarray, fs_proc: float, sound_speed: float) -> Dict:
    signed_error = np.asarray(pred_lag, dtype=np.float64) - np.asarray(true_lag, dtype=np.float64)
    abs_error = np.abs(signed_error)
    rmse_samples = float(np.sqrt(np.mean(signed_error * signed_error)))
    mae_samples = float(np.mean(abs_error))
    sample_to_us = 1e6 / float(fs_proc)
    sample_to_path_m = float(sound_speed) / float(fs_proc)
    return {
        "num_samples": int(len(signed_error)),
        "rmse_samples": rmse_samples,
        "rmse_us": float(rmse_samples * sample_to_us),
        "rmse_path_difference_m": float(rmse_samples * sample_to_path_m),
        "mae_samples": mae_samples,
        "mae_us": float(mae_samples * sample_to_us),
        "mae_path_difference_m": float(mae_samples * sample_to_path_m),
        "bias_samples": float(np.mean(signed_error)),
        "median_abs_error_samples": float(np.median(abs_error)),
        "p90_abs_error_samples": float(np.percentile(abs_error, 90)),
        "p95_abs_error_samples": float(np.percentile(abs_error, 95)),
        "max_abs_error_samples": float(np.max(abs_error)),
        "acc_abs_error_le_0_5": float(np.mean(abs_error <= 0.5)),
        "acc_abs_error_le_1": float(np.mean(abs_error <= 1.0)),
        "acc_abs_error_le_2": float(np.mean(abs_error <= 2.0)),
    }


def print_metrics(name: str, metrics: Dict):
    print(
        f"{name:20s} | RMSE={metrics['rmse_samples']:.3f} samples "
        f"({metrics['rmse_us']:.1f} us) | "
        f"MAE={metrics['mae_samples']:.3f} | "
        f"bias={metrics['bias_samples']:+.3f} | "
        f"<=1={metrics['acc_abs_error_le_1']:.3f} | "
        f"<=2={metrics['acc_abs_error_le_2']:.3f}",
        flush=True,
    )


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_predictions_csv(path: Path, rows: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_pair_metrics_csv(
    path: Path,
    pair_indices: np.ndarray,
    cnn_pred: np.ndarray,
    true_lag: np.ndarray,
    fs_proc: float,
    sound_speed: float,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for pair_index in sorted(np.unique(pair_indices).tolist()):
        mask = pair_indices == pair_index
        metrics = metrics_from_prediction(cnn_pred[mask], true_lag[mask], fs_proc, sound_speed)
        rows.append({"pair_index": int(pair_index), **metrics})
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def wrap_deg180_array(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def angle_metrics(pred_deg: np.ndarray, true_deg: np.ndarray, circular: bool) -> Dict:
    error = np.asarray(pred_deg, dtype=np.float64) - np.asarray(true_deg, dtype=np.float64)
    if circular:
        error = wrap_deg180_array(error)
    abs_error = np.abs(error)
    return {
        "num_windows": int(len(error)),
        "rmse_deg": float(np.sqrt(np.mean(error * error))),
        "mae_deg": float(np.mean(abs_error)),
        "bias_deg": float(np.mean(error)),
        "median_abs_error_deg": float(np.median(abs_error)),
        "p90_abs_error_deg": float(np.percentile(abs_error, 90)),
        "acc_abs_error_le_2_deg": float(np.mean(abs_error <= 2.0)),
        "acc_abs_error_le_5_deg": float(np.mean(abs_error <= 5.0)),
        "acc_abs_error_le_10_deg": float(np.mean(abs_error <= 10.0)),
    }


def scalar_error_metrics(pred: np.ndarray, true: np.ndarray, unit: str) -> Dict:
    error = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    abs_error = np.abs(error)
    return {
        "num_windows": int(len(error)),
        f"rmse_{unit}": float(np.sqrt(np.mean(error * error))),
        f"mae_{unit}": float(np.mean(abs_error)),
        f"bias_{unit}": float(np.mean(error)),
        f"median_abs_error_{unit}": float(np.median(abs_error)),
        f"p90_abs_error_{unit}": float(np.percentile(abs_error, 90)),
        f"p95_abs_error_{unit}": float(np.percentile(abs_error, 95)),
        f"max_abs_error_{unit}": float(np.max(abs_error)),
    }


def normalize_nonnegative_curves(curves: np.ndarray) -> np.ndarray:
    curves = np.asarray(curves, dtype=np.float32)
    curves = curves - np.min(curves, axis=1, keepdims=True)
    curves = np.maximum(curves, 0.0)
    totals = np.sum(curves, axis=1, keepdims=True)
    fallback = np.full_like(curves, 1.0 / max(curves.shape[1], 1))
    return np.where(totals > 1e-12, curves / np.maximum(totals, 1e-12), fallback).astype(np.float32)


def fuse_cnn_phat_probabilities(
    cnn_curves: np.ndarray,
    phat_curves: np.ndarray,
    base_weight: float,
    adaptive: bool,
    min_weight: float,
    max_weight: float,
    confidence_low: float,
    confidence_high: float,
) -> np.ndarray:
    cnn_prob = normalize_nonnegative_curves(cnn_curves)
    phat_prob = normalize_nonnegative_curves(phat_curves)
    if adaptive:
        confidence = np.max(cnn_prob, axis=1)
        quality = np.clip(
            (confidence - float(confidence_low)) / max(float(confidence_high - confidence_low), 1e-12),
            0.0,
            1.0,
        )
        weights = float(min_weight) + quality * float(max_weight - min_weight)
    else:
        weights = np.full(len(cnn_prob), float(base_weight), dtype=np.float32)
    weights = np.clip(weights, 0.0, 1.0)[:, None]
    return ((1.0 - weights) * phat_prob + weights * cnn_prob).astype(np.float32)


def direction_report(rows: List[Dict]) -> Dict:
    rtk_az = np.asarray([row["rtk_az_deg"] for row in rows], dtype=float)
    rtk_el = np.asarray([row["rtk_el_deg"] for row in rows], dtype=float)
    pred_az = np.asarray([row["cnn_srp_az_deg"] for row in rows], dtype=float)
    pred_el = np.asarray([row["cnn_srp_el_deg"] for row in rows], dtype=float)
    rtk_z = np.asarray([row["rtk_z_m"] for row in rows], dtype=float)
    pred_z = np.asarray([row["cnn_srp_projected_z_m"] for row in rows], dtype=float)
    return {
        "num_windows": len(rows),
        "azimuth": angle_metrics(pred_az, rtk_az, circular=True),
        "elevation": angle_metrics(pred_el, rtk_el, circular=False),
        "vertical_projection": scalar_error_metrics(pred_z, rtk_z, unit="m"),
        "note": (
            "XY and XYZ plots use the RTK horizontal range and the CNN-SRP predicted direction. "
            "Projected z is RTK horizontal range * tan(predicted elevation). "
            "These plots visualize direction tracking; they are not independent range estimates."
        ),
    }


def build_pair_grid_lookup(
    pairs: np.ndarray,
    mic_xyz: np.ndarray,
    lag_grid: np.ndarray,
    fs_proc: float,
    sound_speed: float,
    az_step_deg: float,
    el_min_deg: float,
    el_max_deg: float,
    el_step_deg: float,
):
    az_grid = np.arange(-180.0, 180.0 + 0.5 * az_step_deg, az_step_deg, dtype=np.float64)
    el_grid = np.arange(el_min_deg, el_max_deg + 0.5 * el_step_deg, el_step_deg, dtype=np.float64)
    az_mesh, el_mesh = np.meshgrid(az_grid, el_grid)
    az_flat = az_mesh.ravel()
    el_flat = el_mesh.ravel()
    az_rad = np.deg2rad(az_flat)
    el_rad = np.deg2rad(el_flat)
    unit_vectors = np.stack(
        [
            np.cos(el_rad) * np.cos(az_rad),
            np.cos(el_rad) * np.sin(az_rad),
            np.sin(el_rad),
        ],
        axis=1,
    )

    pair_channels = np.asarray(pairs[:, :2], dtype=np.int64)
    delta_mic = mic_xyz[pair_channels[:, 1]] - mic_xyz[pair_channels[:, 0]]
    lag_samples = (delta_mic @ unit_vectors.T) / float(sound_speed) * float(fs_proc)
    lag_pos = lag_samples - float(lag_grid[0])
    valid = (lag_pos >= 0.0) & (lag_pos <= float(len(lag_grid) - 1))
    lower = np.floor(np.clip(lag_pos, 0.0, float(len(lag_grid) - 1))).astype(np.int64)
    upper = np.minimum(lower + 1, len(lag_grid) - 1)
    frac = np.clip(lag_pos - lower, 0.0, 1.0).astype(np.float32)
    return az_flat, el_flat, lower, upper, frac, valid


def localize_windows_from_pair_probabilities(
    pairs: np.ndarray,
    mic_xyz: np.ndarray,
    lag_grid: np.ndarray,
    fs_proc: float,
    sound_speed: float,
    pair_indices: np.ndarray,
    file_indices: np.ndarray,
    win_start_samples: np.ndarray,
    win_center_secs: np.ndarray,
    source_xyz: np.ndarray,
    az_el_true: np.ndarray,
    probabilities: np.ndarray,
    az_step_deg: float,
    el_min_deg: float,
    el_max_deg: float,
    el_step_deg: float,
) -> List[Dict]:
    az_flat, el_flat, lower, upper, frac, valid = build_pair_grid_lookup(
        pairs,
        mic_xyz,
        lag_grid,
        fs_proc,
        sound_speed,
        az_step_deg,
        el_min_deg,
        el_max_deg,
        el_step_deg,
    )
    keys = np.stack([file_indices, win_start_samples], axis=1)
    _, first_indices, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_indices)
    rows = []
    for group_id in order:
        idx = np.flatnonzero(inverse == group_id)
        group_pairs = pair_indices[idx]
        curves = probabilities[idx]
        lo = lower[group_pairs]
        hi = upper[group_pairs]
        w = frac[group_pairs]
        values = (1.0 - w) * np.take_along_axis(curves, lo, axis=1)
        values += w * np.take_along_axis(curves, hi, axis=1)
        values *= valid[group_pairs]
        score = np.sum(values, axis=0) / np.maximum(np.sum(valid[group_pairs], axis=0), 1)
        best_index = int(np.argmax(score))
        if len(score) >= 2:
            top2 = np.partition(score, -2)[-2:]
            second_score = float(np.min(top2))
        else:
            second_score = 0.0
        first = int(idx[0])
        x, y, z = source_xyz[first].astype(float)
        true_range_xy = float(np.hypot(x, y))
        pred_az = float(az_flat[best_index])
        pred_el = float(el_flat[best_index])
        pred_z = float(true_range_xy * np.tan(np.deg2rad(pred_el)))
        rows.append({
            "file_index": int(file_indices[first]),
            "win_start_sample": int(win_start_samples[first]),
            "win_center_sec": float(win_center_secs[first]),
            "num_pairs": int(len(idx)),
            "rtk_x_m": x,
            "rtk_y_m": y,
            "rtk_z_m": z,
            "rtk_range_xy_m": true_range_xy,
            "rtk_az_deg": float(az_el_true[first, 0]),
            "rtk_el_deg": float(az_el_true[first, 1]),
            "cnn_srp_az_deg": pred_az,
            "cnn_srp_el_deg": pred_el,
            "cnn_srp_projected_x_m": float(true_range_xy * np.cos(np.deg2rad(pred_az))),
            "cnn_srp_projected_y_m": float(true_range_xy * np.sin(np.deg2rad(pred_az))),
            "cnn_srp_projected_z_m": pred_z,
            "cnn_srp_projected_z_error_m": float(pred_z - z),
            "cnn_srp_best_score": float(score[best_index]),
            "cnn_srp_peak_margin": float(score[best_index] - second_score),
        })
    return rows


def save_trajectory_plots(out_dir: Path, split: str, rows: List[Dict]) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    file_indices = sorted({int(row["file_index"]) for row in rows})
    for file_index in file_indices:
        file_rows = [row for row in rows if int(row["file_index"]) == file_index]
        file_rows.sort(key=lambda row: float(row["win_center_sec"]))
        t = np.asarray([row["win_center_sec"] for row in file_rows], dtype=float)
        rtk_az = np.asarray([row["rtk_az_deg"] for row in file_rows], dtype=float)
        pred_az = np.asarray([row["cnn_srp_az_deg"] for row in file_rows], dtype=float)
        rtk_el = np.asarray([row["rtk_el_deg"] for row in file_rows], dtype=float)
        pred_el = np.asarray([row["cnn_srp_el_deg"] for row in file_rows], dtype=float)
        rtk_x = np.asarray([row["rtk_x_m"] for row in file_rows], dtype=float)
        rtk_y = np.asarray([row["rtk_y_m"] for row in file_rows], dtype=float)
        pred_x = np.asarray([row["cnn_srp_projected_x_m"] for row in file_rows], dtype=float)
        pred_y = np.asarray([row["cnn_srp_projected_y_m"] for row in file_rows], dtype=float)
        rtk_z = np.asarray([row["rtk_z_m"] for row in file_rows], dtype=float)
        pred_z = np.asarray([row["cnn_srp_projected_z_m"] for row in file_rows], dtype=float)

        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        axes[0].plot(t, np.rad2deg(np.unwrap(np.deg2rad(rtk_az))), label="RTK az", linewidth=2)
        axes[0].plot(t, np.rad2deg(np.unwrap(np.deg2rad(pred_az))), label="CNN-SRP az", linewidth=1.5)
        axes[0].set_ylabel("Azimuth (deg)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        axes[1].plot(t, rtk_el, label="RTK el", linewidth=2)
        axes[1].plot(t, pred_el, label="CNN-SRP el", linewidth=1.5)
        axes[1].set_xlabel("Window center time (s)")
        axes[1].set_ylabel("Elevation (deg)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.suptitle(f"{split} file {file_index}: CNN-SRP direction vs RTK")
        fig.tight_layout()
        path = out_dir / f"{split}_file_{file_index:03d}_az_el.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(str(path))

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(rtk_x, rtk_y, label="RTK XY", linewidth=2)
        ax.plot(pred_x, pred_y, label="CNN-SRP direction projected with RTK range", linewidth=1.5)
        ax.scatter([0.0], [0.0], marker="x", s=80, label="Array center")
        ax.set_xlabel("Array x: forward (m)")
        ax.set_ylabel("Array y: left (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title(f"{split} file {file_index}: XY direction projection vs RTK")
        fig.tight_layout()
        path = out_dir / f"{split}_file_{file_index:03d}_xy_projected.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(str(path))

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(rtk_x, rtk_y, rtk_z, label="RTK XYZ", linewidth=2)
        ax.plot(
            pred_x,
            pred_y,
            pred_z,
            label="CNN-SRP direction projected with RTK horizontal range",
            linewidth=1.5,
        )
        ax.scatter([0.0], [0.0], [0.0], marker="x", s=80, label="Array center")
        ax.set_xlabel("Array x: forward (m)")
        ax.set_ylabel("Array y: left (m)")
        ax.set_zlabel("Array z: up (m)")
        ax.legend()
        ax.set_title(f"{split} file {file_index}: XYZ direction projection vs RTK")
        fig.tight_layout()
        path = out_dir / f"{split}_file_{file_index:03d}_xyz_projected.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(str(path))
    return paths


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Evaluate CNN-TDOA on RTK-labelled shards")
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--split", type=str, default="test", choices=["val", "test"])
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--no_predictions_csv", action="store_true")
    ap.add_argument("--no_trajectory_plots", action="store_true")
    ap.add_argument("--az_step_deg", type=float, default=1.0)
    ap.add_argument("--el_min_deg", type=float, default=0.0)
    ap.add_argument("--el_max_deg", type=float, default=60.0)
    ap.add_argument("--el_step_deg", type=float, default=1.0)
    ap.add_argument("--cnn_phat_fusion_weight", type=float, default=0.90)
    ap.add_argument("--adaptive_cnn_phat_fusion", action="store_true")
    ap.add_argument("--no_adaptive_cnn_phat_fusion", action="store_true")
    ap.add_argument("--cnn_phat_fusion_min_weight", type=float, default=0.80)
    ap.add_argument("--cnn_phat_fusion_max_weight", type=float, default=0.95)
    ap.add_argument("--cnn_phat_confidence_low", type=float, default=0.10)
    ap.add_argument("--cnn_phat_confidence_high", type=float, default=0.35)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir) if args.out_dir else model_dir / f"eval_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_json(data_dir / "dataset_meta.json")
    fs_proc = float(meta["fs_proc"])
    sound_speed = float(meta["sound_speed"])
    lag_grid = np.asarray(meta["lag_grid"], dtype=np.float32)
    alpha_list = np.asarray(meta["alpha_list"], dtype=np.float32)
    shards = sorted(data_dir.glob(f"{args.split}_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No {args.split}_*.npz shards found in {data_dir}")

    norm = np.load(model_dir / "tdoa_cnn_norm.npz", allow_pickle=False)
    mu = norm["mu"].astype(np.float32)
    sd = norm["sd"].astype(np.float32)
    ckpt = torch.load(model_dir / "tdoa_cnn.pt", map_location="cpu")
    n_alpha = int(ckpt["n_alpha"])
    n_lags = int(ckpt["n_lags"])
    if mu.shape != (n_alpha, n_lags):
        raise ValueError(f"norm shape={mu.shape}, model expects {(n_alpha, n_lags)}")
    if lag_grid.shape != (n_lags,):
        raise ValueError(f"lag_grid shape={lag_grid.shape}, model expects {(n_lags,)}")
    if alpha_list.shape != (n_alpha,):
        raise ValueError(f"alpha_list shape={alpha_list.shape}, model expects {(n_alpha,)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TDOACNN(
        n_alpha=n_alpha,
        n_lags=n_lags,
        base_channels=int(ckpt.get("base_channels", 32)),
        dropout=float(ckpt.get("dropout", 0.2)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print("=" * 80)
    print("Evaluate real RTK CNN-TDOA")
    print(f"data_dir       : {data_dir}")
    print(f"model_dir      : {model_dir}")
    print(f"split          : {args.split}")
    print(f"shards         : {len(shards)}")
    print(f"device         : {device}")
    print("=" * 80)

    phat_index = int(np.argmin(np.abs(alpha_list - 1.0)))
    true_lag_all = []
    cnn_argmax_all = []
    cnn_expected_all = []
    phat_all = []
    mean_alpha_all = []
    confidence_all = []
    reliability_all = []
    pair_index_all = []
    file_index_all = []
    win_start_sample_all = []
    win_center_sec_all = []
    source_xyz_all = []
    az_el_true_all = []
    probability_all = []
    phat_curve_all = []
    rows = []
    total_soft_ce = 0.0
    total_samples = 0

    for shard_path in shards:
        with np.load(shard_path, allow_pickle=False) as d:
            x = d["X_gcc"].astype(np.float32)
            y_soft = d["y_soft"].astype(np.float32)
            y_lag_float = d["y_lag_float"].astype(np.float32)
            reliability = d["y_reliability"].astype(np.float32)
            pair_index = d["pair_index"].astype(np.int32)
            file_index = d["file_index"].astype(np.int32)
            win_start_sample = d["win_start_sample"].astype(np.int64)
            win_center_sec = d["win_center_sec"].astype(np.float32)
            source_xyz = d["source_xyz_m"].astype(np.float32)
            az_el_true = d["az_el_deg"].astype(np.float32)

        for start in range(0, len(x), args.batch_size):
            end = min(start + args.batch_size, len(x))
            xb = ((x[start:end] - mu) / sd).astype(np.float32)
            xb_t = torch.from_numpy(xb[:, None, :, :]).to(device, non_blocking=True)
            logits = model(xb_t)
            prob = torch.softmax(logits, dim=1)
            prob_np = prob.cpu().numpy()
            cnn_argmax = lag_grid[np.argmax(prob_np, axis=1)]
            cnn_expected = np.sum(prob_np * lag_grid[None, :], axis=1)
            phat = lag_grid[np.argmax(x[start:end, phat_index, :], axis=1)]
            mean_alpha = lag_grid[np.argmax(np.mean(x[start:end], axis=1), axis=1)]
            confidence = np.max(prob_np, axis=1)
            total_soft_ce += float(
                np.sum(-np.sum(y_soft[start:end] * np.log(np.maximum(prob_np, 1e-12)), axis=1))
            )
            total_samples += int(end - start)

            true_lag_all.append(y_lag_float[start:end])
            cnn_argmax_all.append(cnn_argmax)
            cnn_expected_all.append(cnn_expected)
            phat_all.append(phat)
            mean_alpha_all.append(mean_alpha)
            confidence_all.append(confidence)
            reliability_all.append(reliability[start:end])
            pair_index_all.append(pair_index[start:end])
            file_index_all.append(file_index[start:end])
            win_start_sample_all.append(win_start_sample[start:end])
            win_center_sec_all.append(win_center_sec[start:end])
            source_xyz_all.append(source_xyz[start:end])
            az_el_true_all.append(az_el_true[start:end])
            probability_all.append(prob_np)
            phat_curve_all.append(x[start:end, phat_index, :])

            if not args.no_predictions_csv:
                for offset in range(end - start):
                    idx = start + offset
                    true_lag = float(y_lag_float[idx])
                    rows.append({
                        "shard": shard_path.name,
                        "sample_index_in_shard": int(idx),
                        "file_index": int(file_index[idx]),
                        "pair_index": int(pair_index[idx]),
                        "win_start_sample": int(win_start_sample[idx]),
                        "win_center_sec": float(win_center_sec[idx]),
                        "rtk_lag_float": true_lag,
                        "cnn_argmax_lag": float(cnn_argmax[offset]),
                        "cnn_argmax_error": float(cnn_argmax[offset] - true_lag),
                        "cnn_expected_lag": float(cnn_expected[offset]),
                        "cnn_expected_error": float(cnn_expected[offset] - true_lag),
                        "phat_lag": float(phat[offset]),
                        "mean_alpha_lag": float(mean_alpha[offset]),
                        "cnn_confidence": float(confidence[offset]),
                        "label_reliability": float(reliability[idx]),
                    })
        print(f"[EVAL] {shard_path.name} | samples={len(x)}", flush=True)

    true_lag = np.concatenate(true_lag_all)
    cnn_argmax = np.concatenate(cnn_argmax_all)
    cnn_expected = np.concatenate(cnn_expected_all)
    phat = np.concatenate(phat_all)
    mean_alpha = np.concatenate(mean_alpha_all)
    confidence = np.concatenate(confidence_all)
    reliability = np.concatenate(reliability_all)
    pair_indices = np.concatenate(pair_index_all)
    file_indices = np.concatenate(file_index_all)
    win_start_samples = np.concatenate(win_start_sample_all)
    win_center_secs = np.concatenate(win_center_sec_all)
    source_xyz = np.concatenate(source_xyz_all)
    az_el_true = np.concatenate(az_el_true_all)
    probabilities = np.concatenate(probability_all)
    phat_curves = np.concatenate(phat_curve_all)
    phat_probabilities = normalize_nonnegative_curves(phat_curves)
    hybrid_probabilities = fuse_cnn_phat_probabilities(
        probabilities,
        phat_curves,
        base_weight=args.cnn_phat_fusion_weight,
        adaptive=args.adaptive_cnn_phat_fusion and not args.no_adaptive_cnn_phat_fusion,
        min_weight=args.cnn_phat_fusion_min_weight,
        max_weight=args.cnn_phat_fusion_max_weight,
        confidence_low=args.cnn_phat_confidence_low,
        confidence_high=args.cnn_phat_confidence_high,
    )
    hybrid_argmax = lag_grid[np.argmax(hybrid_probabilities, axis=1)]
    hybrid_expected = np.sum(hybrid_probabilities * lag_grid[None, :], axis=1)

    report = {
        "data_dir": str(data_dir),
        "model_dir": str(model_dir),
        "split": args.split,
        "fs_proc": fs_proc,
        "sound_speed": sound_speed,
        "num_shards": len(shards),
        "num_samples": int(len(true_lag)),
        "soft_ce": float(total_soft_ce / max(total_samples, 1)),
        "cnn_argmax": metrics_from_prediction(cnn_argmax, true_lag, fs_proc, sound_speed),
        "cnn_expected": metrics_from_prediction(cnn_expected, true_lag, fs_proc, sound_speed),
        "gcc_phat_alpha_1": metrics_from_prediction(phat, true_lag, fs_proc, sound_speed),
        "gcc_mean_alpha": metrics_from_prediction(mean_alpha, true_lag, fs_proc, sound_speed),
        "hybrid_cnn_phat_argmax": metrics_from_prediction(hybrid_argmax, true_lag, fs_proc, sound_speed),
        "hybrid_cnn_phat_expected": metrics_from_prediction(hybrid_expected, true_lag, fs_proc, sound_speed),
        "mean_cnn_confidence": float(np.mean(confidence)),
        "mean_label_reliability": float(np.mean(reliability)),
    }

    report_path = out_dir / f"{args.split}_metrics.json"
    predictions_path = out_dir / f"{args.split}_predictions.csv"
    pair_metrics_path = out_dir / f"{args.split}_pair_metrics.csv"
    trajectory_path = out_dir / f"{args.split}_trajectory_windows.csv"
    phat_trajectory_path = out_dir / f"{args.split}_phat_trajectory_windows.csv"
    hybrid_trajectory_path = out_dir / f"{args.split}_hybrid_trajectory_windows.csv"
    trajectory_rows = localize_windows_from_pair_probabilities(
        np.load(data_dir / "pairs.npy"),
        np.asarray(meta["mic_xyz_m"], dtype=np.float64),
        lag_grid,
        fs_proc,
        sound_speed,
        pair_indices,
        file_indices,
        win_start_samples,
        win_center_secs,
        source_xyz,
        az_el_true,
        probabilities,
        args.az_step_deg,
        args.el_min_deg,
        args.el_max_deg,
        args.el_step_deg,
    )
    write_predictions_csv(trajectory_path, trajectory_rows)
    phat_trajectory_rows = localize_windows_from_pair_probabilities(
        np.load(data_dir / "pairs.npy"),
        np.asarray(meta["mic_xyz_m"], dtype=np.float64),
        lag_grid,
        fs_proc,
        sound_speed,
        pair_indices,
        file_indices,
        win_start_samples,
        win_center_secs,
        source_xyz,
        az_el_true,
        phat_probabilities,
        args.az_step_deg,
        args.el_min_deg,
        args.el_max_deg,
        args.el_step_deg,
    )
    write_predictions_csv(phat_trajectory_path, phat_trajectory_rows)
    hybrid_trajectory_rows = localize_windows_from_pair_probabilities(
        np.load(data_dir / "pairs.npy"),
        np.asarray(meta["mic_xyz_m"], dtype=np.float64),
        lag_grid,
        fs_proc,
        sound_speed,
        pair_indices,
        file_indices,
        win_start_samples,
        win_center_secs,
        source_xyz,
        az_el_true,
        hybrid_probabilities,
        args.az_step_deg,
        args.el_min_deg,
        args.el_max_deg,
        args.el_step_deg,
    )
    write_predictions_csv(hybrid_trajectory_path, hybrid_trajectory_rows)
    report["offline_cnn_srp_direction"] = direction_report(trajectory_rows)
    report["offline_phat_srp_direction"] = direction_report(phat_trajectory_rows)
    report["offline_hybrid_cnn_srp_direction"] = direction_report(hybrid_trajectory_rows)
    plot_paths = []
    if not args.no_trajectory_plots:
        plot_paths = save_trajectory_plots(out_dir, args.split, trajectory_rows)
    report["trajectory_outputs"] = {
        "windows_csv": str(trajectory_path),
        "phat_windows_csv": str(phat_trajectory_path),
        "hybrid_windows_csv": str(hybrid_trajectory_path),
        "plots": plot_paths,
    }
    save_json(report_path, report)
    if not args.no_predictions_csv:
        write_predictions_csv(predictions_path, rows)
    write_pair_metrics_csv(pair_metrics_path, pair_indices, cnn_argmax, true_lag, fs_proc, sound_speed)

    print()
    print_metrics("CNN argmax", report["cnn_argmax"])
    print_metrics("CNN expectation", report["cnn_expected"])
    print_metrics("GCC-PHAT alpha=1", report["gcc_phat_alpha_1"])
    print_metrics("GCC mean-alpha", report["gcc_mean_alpha"])
    print_metrics("Hybrid CNN-PHAT argmax", report["hybrid_cnn_phat_argmax"])
    print_metrics("Hybrid CNN-PHAT expect", report["hybrid_cnn_phat_expected"])
    print()
    print(f"soft CE              : {report['soft_ce']:.4f}")
    print(f"mean CNN confidence  : {report['mean_cnn_confidence']:.4f}")
    print(f"mean label reliability: {report['mean_label_reliability']:.4f}")
    print(f"metrics JSON         : {report_path}")
    if not args.no_predictions_csv:
        print(f"predictions CSV      : {predictions_path}")
    print(f"pair metrics CSV     : {pair_metrics_path}")
    print(f"trajectory windows CSV: {trajectory_path}")
    print(f"PHAT trajectory CSV   : {phat_trajectory_path}")
    print(f"hybrid trajectory CSV : {hybrid_trajectory_path}")
    print(
        f"offline SRP az       : RMSE={report['offline_cnn_srp_direction']['azimuth']['rmse_deg']:.3f} deg | "
        f"MAE={report['offline_cnn_srp_direction']['azimuth']['mae_deg']:.3f} deg"
    )
    print(
        f"offline SRP el       : RMSE={report['offline_cnn_srp_direction']['elevation']['rmse_deg']:.3f} deg | "
        f"MAE={report['offline_cnn_srp_direction']['elevation']['mae_deg']:.3f} deg"
    )
    print(
        f"projected z error    : RMSE={report['offline_cnn_srp_direction']['vertical_projection']['rmse_m']:.3f} m | "
        f"MAE={report['offline_cnn_srp_direction']['vertical_projection']['mae_m']:.3f} m"
    )
    print(
        f"offline hybrid SRP el: RMSE={report['offline_hybrid_cnn_srp_direction']['elevation']['rmse_deg']:.3f} deg | "
        f"MAE={report['offline_hybrid_cnn_srp_direction']['elevation']['mae_deg']:.3f} deg"
    )
    print(
        f"offline PHAT SRP el  : RMSE={report['offline_phat_srp_direction']['elevation']['rmse_deg']:.3f} deg | "
        f"MAE={report['offline_phat_srp_direction']['elevation']['mae_deg']:.3f} deg"
    )
    for path in plot_paths:
        print(f"trajectory plot      : {path}")


if __name__ == "__main__":
    main()


# Example:
# python evaluate_real_rtk_tdoa_cnn.py `
#   --data_dir real_rtk_absolute_dataset_5_31 `
#   --model_dir real_rtk_tdoa_model_5_31 `
#   --split test
