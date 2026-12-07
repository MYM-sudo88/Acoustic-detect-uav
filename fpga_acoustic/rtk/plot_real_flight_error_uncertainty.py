"""Real-flight angular errors and time-block bootstrap uncertainty.

绘制fig19

Uses the same RTK cleaning, array frame, raw angle columns, and interpolation
conventions as plot_compare_rtk_srp_cnn_trajectory.py. The confidence intervals
describe within-flight sampling uncertainty conditional on the logged clock
alignment and 1 Hz RTK interpolation; they are not RTK accuracy intervals.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_compare_3_trajectory_fused as base


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUTS = (
    ("Flight 1", ROOT / "save_traj_results" / "6_9_5.csv",
     ROOT / "save_traj_results" / "dual_srp_phat_cnn_srp_raw_6_9_5_20260609_161737.csv"),
    ("Flight 2", ROOT / "save_traj_results" / "6_9_6.csv",
     ROOT / "save_traj_results" / "dual_srp_phat_cnn_srp_raw_6_9_6_20260609_162500.csv"),
)
CENTER_FILE = ROOT / "save_traj_results" / "base_6_9.csv"
METHODS = (
    ("SRP-PHAT", "srp", "#687b9c"),
    ("CNN-SRP-PHAT", "cnn", "#0f9d92"),
)
AXES = ("az", "el")
DEFAULT_OUT = HERE / "real_flight_uncertainty_results"


def prepare_rtk(path: Path, lat0: float, lon0: float, alt0: float) -> pd.DataFrame:
    rtk, _ = base.clean_rtk_basic(base.read_csv_robust(path), label=path.stem)
    east, north = base.enu_from_latlon(
        rtk.lat_deg.to_numpy(float), rtk.lon_deg.to_numpy(float), lat0, lon0)
    x, y = base.enu_to_front_left(
        east, north, base.ARRAY_FRONT_HEADING_DEG_FROM_NORTH)
    rtk = rtk.copy()
    rtk["x_front_m"] = x
    rtk["y_left_m"] = y
    rtk["z_up_m"] = rtk.alt_m.to_numpy(float) - alt0
    rtk["range_m"] = np.sqrt(x * x + y * y + rtk.z_up_m.to_numpy(float) ** 2)
    rtk = rtk.loc[rtk.range_m <= base.MAX_LOCAL_RANGE_M].copy().reset_index(drop=True)
    if len(rtk) >= 2:
        step = np.sqrt(rtk.x_front_m.diff() ** 2 + rtk.y_left_m.diff() ** 2)
        rtk = rtk.loc[~(step > base.MAX_LOCAL_STEP_M).fillna(False)].copy().reset_index(drop=True)
    rtk = rtk.dropna(subset=["datetime", "x_front_m", "y_left_m", "z_up_m"])
    rtk = rtk.drop_duplicates(subset=["datetime"], keep="first").reset_index(drop=True)
    if len(rtk) < 2:
        raise ValueError(f"Too few clean RTK points in {path}")
    return rtk


def align_flight(label: str, rtk_file: Path, acoustic_file: Path,
                 center: tuple[float, float, float]) -> pd.DataFrame:
    rtk = prepare_rtk(rtk_file, *center)
    pred = base.read_csv_robust(acoustic_file).copy()
    pred["datetime"] = base.parse_pred_time(pred)
    # Match the paper trajectory script: no post-hoc time shift, all finite raw
    # outputs, and only prediction times inside the clean RTK time span.
    pred = pred.dropna(subset=["datetime"]).sort_values("datetime")
    pred = pred.loc[(pred.datetime >= rtk.datetime.min()) &
                    (pred.datetime <= rtk.datetime.max())].copy()
    raw_cols = [f"{prefix}_{axis}_raw_deg" for _, prefix, _ in METHODS for axis in AXES]
    for col in raw_cols:
        pred[col] = pd.to_numeric(pred[col], errors="coerce")
    pred = pred.dropna(subset=raw_cols).reset_index(drop=True)
    if pred.empty:
        raise ValueError(f"No paired valid acoustic rows for {label}")

    t0 = rtk.datetime.iloc[0]
    t_rtk = (rtk.datetime - t0).dt.total_seconds().to_numpy(float)
    t_pred = (pred.datetime - t0).dt.total_seconds().to_numpy(float)
    x = np.interp(t_pred, t_rtk, rtk.x_front_m.to_numpy(float))
    y = np.interp(t_pred, t_rtk, rtk.y_left_m.to_numpy(float))
    z = np.interp(t_pred, t_rtk, rtk.z_up_m.to_numpy(float))
    az_rtk = np.rad2deg(np.arctan2(y, x))
    el_rtk = np.rad2deg(np.arctan2(z, np.hypot(x, y)))

    out = pd.DataFrame({
        "flight": label,
        "time_str": pred.datetime.dt.strftime("%Y-%m-%d %H:%M:%S.%f"),
        "elapsed_s": (pred.datetime - pred.datetime.iloc[0]).dt.total_seconds(),
        "az_rtk_deg": az_rtk,
        "el_rtk_deg": el_rtk,
    })
    for _, prefix, _ in METHODS:
        az = pred[f"{prefix}_az_raw_deg"].to_numpy(float)
        el = pred[f"{prefix}_el_raw_deg"].to_numpy(float)
        out[f"{prefix}_az_pred_deg"] = az
        out[f"{prefix}_el_pred_deg"] = el
        out[f"{prefix}_az_abs_error_deg"] = np.abs(base.wrap180(az - az_rtk))
        out[f"{prefix}_el_abs_error_deg"] = np.abs(el - el_rtk)
    if not np.isfinite(out.select_dtypes(include="number").to_numpy()).all():
        raise ValueError(f"Nonfinite aligned values in {label}")
    return out


def block_indices(elapsed_s: np.ndarray, block_s: float) -> np.ndarray:
    return np.floor(elapsed_s / block_s).astype(int)


def bootstrap_mean_ci(values: np.ndarray, blocks: np.ndarray,
                      seed: int, replicates: int) -> tuple[float, float, int]:
    ids = np.unique(blocks)
    if len(ids) < 5:
        raise ValueError(f"Only {len(ids)} time blocks; CI is too sparse")
    sums = np.array([values[blocks == block].sum() for block in ids])
    counts = np.array([(blocks == block).sum() for block in ids])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(replicates, len(ids)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(boot, (2.5, 97.5))
    return float(low), float(high), len(ids)


def summarize(frames: pd.DataFrame, block_s: float,
              replicates: int) -> pd.DataFrame:
    rows = []
    for flight_index, (flight, _, _) in enumerate(INPUTS):
        part = frames.loc[frames.flight == flight]
        blocks = block_indices(part.elapsed_s.to_numpy(float), block_s)
        for axis_index, axis in enumerate(AXES):
            for method_index, (method, prefix, _) in enumerate(METHODS):
                errors = part[f"{prefix}_{axis}_abs_error_deg"].to_numpy(float)
                low, high, n_blocks = bootstrap_mean_ci(
                    errors, blocks,
                    seed=20261201 + 100 * flight_index + 10 * axis_index + method_index,
                    replicates=replicates,
                )
                rows.append({
                    "flight": flight, "method": method, "axis": axis,
                    "n_frames": len(errors), "block_seconds": block_s,
                    "n_blocks": n_blocks, "mae_deg": errors.mean(),
                    "rmse_deg": np.sqrt(np.mean(errors ** 2)),
                    "std_abs_error_deg": np.std(errors, ddof=1),
                    "median_abs_error_deg": np.median(errors),
                    "p95_abs_error_deg": np.percentile(errors, 95),
                    "mae_ci95_low_deg": low, "mae_ci95_high_deg": high,
                })
    return pd.DataFrame(rows)


def summarize_paired_reduction(frames: pd.DataFrame, block_s: float,
                               replicates: int) -> pd.DataFrame:
    """Positive SRP minus CNN error means that CNN reduced the MAE."""
    rows = []
    for flight_index, (flight, _, _) in enumerate(INPUTS):
        part = frames.loc[frames.flight == flight]
        blocks = block_indices(part.elapsed_s.to_numpy(float), block_s)
        for axis_index, axis in enumerate(AXES):
            difference = (part[f"srp_{axis}_abs_error_deg"].to_numpy(float)
                          - part[f"cnn_{axis}_abs_error_deg"].to_numpy(float))
            low, high, n_blocks = bootstrap_mean_ci(
                difference, blocks,
                seed=20261231 + 100 * flight_index + axis_index,
                replicates=replicates,
            )
            rows.append({
                "flight": flight, "axis": axis, "n_frames": len(difference),
                "n_blocks": n_blocks, "block_seconds": block_s,
                "mae_reduction_deg": difference.mean(),
                "ci95_low_deg": low, "ci95_high_deg": high,
            })
    return pd.DataFrame(rows)


def plot_box(frames: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    positions = (0.82, 1.18, 1.82, 2.18)
    for flight_index, (flight, _, _) in enumerate(INPUTS):
        part = frames.loc[frames.flight == flight]
        for method_index, (method, prefix, color) in enumerate(METHODS):
            pos = positions[2 * flight_index + method_index]
            errors = part[f"{prefix}_el_abs_error_deg"].to_numpy(float)
            ax.boxplot(
                errors, positions=[pos], widths=0.26, patch_artist=True,
                medianprops={"color": color, "linewidth": 2.0},
                boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.22, "linewidth": 1.6},
                whiskerprops={"color": color, "linewidth": 1.35},
                capprops={"color": color, "linewidth": 1.35},
                flierprops={"marker": "o", "markerfacecolor": color,
                            "markeredgecolor": color, "alpha": 0.42, "markersize": 3},
            )
    ax.set_xticks((1, 2), ("Flight 1", "Flight 2"))
    ax.set_xlim(0.5, 2.5)
    ax.set_ylabel("Absolute elevation error (deg)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#d7d7d7", alpha=0.75)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([0], [0], color=color, linewidth=4,
                          label=method) for method, _, color in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.99), frameon=False)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.15, top=0.84)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"real_flight_elevation_absolute_error_boxplot.{ext}",
                    dpi=350, facecolor="white")
    plt.close(fig)


def plot_mae_ci(summary: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.65))
    for ax, axis, title in zip(axes, AXES,
                               ("(a) Azimuth", "(b) Elevation")):
        for method_index, (method, _, color) in enumerate(METHODS):
            rows = summary[(summary.axis == axis) &
                           (summary.method == method)].set_index("flight")
            values = np.array([rows.loc[flight, "mae_deg"] for flight, _, _ in INPUTS])
            low = np.array([rows.loc[flight, "mae_ci95_low_deg"] for flight, _, _ in INPUTS])
            high = np.array([rows.loc[flight, "mae_ci95_high_deg"] for flight, _, _ in INPUTS])
            x = np.array((1, 2)) + (-0.095 if method_index == 0 else 0.095)
            ax.errorbar(x, values, yerr=np.vstack((values - low, high - values)),
                        fmt="o", markersize=6.5, capsize=4, elinewidth=1.7,
                        color=color, label=method)
        ax.set_title(title, loc="left")
        ax.set_xticks((1, 2), ("Flight 1", "Flight 2"))
        ax.set_xlim(0.55, 2.45)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("MAE (deg), 95% block-bootstrap CI")
        ax.grid(axis="y", color="#d7d7d7", alpha=0.75)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.995), frameon=False)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.15, top=0.81, wspace=0.28)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"real_flight_az_el_mae_block_ci.{ext}",
                    dpi=350, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--block-seconds", type=float, default=10.0)
    parser.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args()
    if args.block_seconds <= 0 or args.replicates < 100:
        parser.error("Use a positive block length and at least 100 replicates")
    args.out.mkdir(parents=True, exist_ok=True)

    lat0, lon0, alt0, *_ = base.compute_center_from_file(CENTER_FILE)
    frames = pd.concat(
        [align_flight(flight, rtk_file, acoustic_file, (lat0, lon0, alt0))
         for flight, rtk_file, acoustic_file in INPUTS],
        ignore_index=True,
    )
    frames.to_csv(args.out / "aligned_frame_absolute_errors.csv",
                  index=False, encoding="utf-8-sig")
    summary = summarize(frames, args.block_seconds, args.replicates)
    summary.to_csv(args.out / "real_flight_error_summary.csv",
                   index=False, encoding="utf-8-sig")
    sensitivity = pd.concat(
        [summarize(frames, length, args.replicates)
         for length in (5.0, 10.0, 15.0)], ignore_index=True)
    sensitivity.to_csv(args.out / "bootstrap_block_length_sensitivity.csv",
                       index=False, encoding="utf-8-sig")
    paired = summarize_paired_reduction(frames, args.block_seconds, args.replicates)
    paired.to_csv(args.out / "paired_mae_reduction_summary.csv",
                  index=False, encoding="utf-8-sig")
    plot_box(frames, args.out)
    plot_mae_ci(summary, args.out)
    print(summary[["flight", "method", "axis", "n_frames", "n_blocks", "mae_deg",
                   "rmse_deg", "std_abs_error_deg", "median_abs_error_deg",
                   "p95_abs_error_deg", "mae_ci95_low_deg", "mae_ci95_high_deg"]]
          .to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
