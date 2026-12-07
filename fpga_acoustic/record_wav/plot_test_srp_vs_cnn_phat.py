import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def wrap_deg180(x):
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def unwrap_deg_for_plot(x):
    return np.rad2deg(np.unwrap(np.deg2rad(np.asarray(x, dtype=np.float64))))


def angle_error_deg(pred, true):
    return wrap_deg180(np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64))


def load_file_names(dataset_meta):
    with open(dataset_meta, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return {int(item["file_index"]): item.get("name", f"file_{int(item['file_index']):03d}") for item in meta["files"]}


def summarize_errors(df, pred_prefix):
    az_err = np.abs(angle_error_deg(df[f"{pred_prefix}_az_deg"], df["rtk_az_deg"]))
    el_err = np.abs(np.asarray(df[f"{pred_prefix}_el_deg"], dtype=float) - np.asarray(df["rtk_el_deg"], dtype=float))
    return {
        "az_mae": float(np.mean(az_err)),
        "az_rmse": float(np.sqrt(np.mean(az_err * az_err))),
        "el_mae": float(np.mean(el_err)),
        "el_rmse": float(np.sqrt(np.mean(el_err * el_err))),
    }


def plot_time_compare(file_id, file_name, phat, hybrid, out_dir):
    t = np.asarray(phat["win_center_sec"], dtype=float)
    phat_metrics = summarize_errors(phat, "cnn_srp")
    hybrid_metrics = summarize_errors(hybrid, "cnn_srp")

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, dpi=150)
    axes[0].plot(t, unwrap_deg_for_plot(phat["rtk_az_deg"]), color="black", linewidth=2.0, label="RTK az")
    axes[0].plot(t, unwrap_deg_for_plot(phat["cnn_srp_az_deg"]), color="tab:blue", linewidth=1.5, label="SRP-PHAT az")
    axes[0].plot(t, unwrap_deg_for_plot(hybrid["cnn_srp_az_deg"]), color="tab:red", linewidth=1.5, label="CNN-SRP-PHAT az")
    axes[0].set_ylabel("Azimuth (deg)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(t, phat["rtk_el_deg"], color="black", linewidth=2.0, label="RTK el")
    axes[1].plot(t, phat["cnn_srp_el_deg"], color="tab:blue", linewidth=1.5, label="SRP-PHAT el")
    axes[1].plot(t, hybrid["cnn_srp_el_deg"], color="tab:red", linewidth=1.5, label="CNN-SRP-PHAT el")
    axes[1].set_xlabel("Window center time (s)")
    axes[1].set_ylabel("Elevation (deg)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.suptitle(
        f"{file_name} (file_index={file_id})\n"
        f"PHAT az/el MAE={phat_metrics['az_mae']:.2f}/{phat_metrics['el_mae']:.2f} deg | "
        f"CNN-PHAT az/el MAE={hybrid_metrics['az_mae']:.2f}/{hybrid_metrics['el_mae']:.2f} deg"
    )
    fig.tight_layout()
    path = out_dir / f"test_file_{file_id:03d}_{file_name}_az_el_compare.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_xy_compare(file_id, file_name, phat, hybrid, out_dir):
    phat_metrics = summarize_errors(phat, "cnn_srp")
    hybrid_metrics = summarize_errors(hybrid, "cnn_srp")

    fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
    ax.plot(phat["rtk_x_m"], phat["rtk_y_m"], color="black", linewidth=2.0, label="RTK XY")
    ax.plot(
        phat["cnn_srp_projected_x_m"],
        phat["cnn_srp_projected_y_m"],
        color="tab:blue",
        linewidth=1.5,
        label="SRP-PHAT projected XY",
    )
    ax.plot(
        hybrid["cnn_srp_projected_x_m"],
        hybrid["cnn_srp_projected_y_m"],
        color="tab:red",
        linewidth=1.5,
        label="CNN-SRP-PHAT projected XY",
    )
    ax.scatter([0.0], [0.0], marker="+", s=100, color="gray", label="array center")
    ax.set_xlabel("Array x (m)")
    ax.set_ylabel("Array y (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.set_title(
        f"{file_name} (file_index={file_id}) XY projection\n"
        f"PHAT az/el MAE={phat_metrics['az_mae']:.2f}/{phat_metrics['el_mae']:.2f} deg | "
        f"CNN-PHAT az/el MAE={hybrid_metrics['az_mae']:.2f}/{hybrid_metrics['el_mae']:.2f} deg"
    )
    fig.tight_layout()
    path = out_dir / f"test_file_{file_id:03d}_{file_name}_xy_compare.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description="Plot test SRP-PHAT vs CNN-SRP-PHAT trajectories.")
    parser.add_argument("--eval_dir", default="record_wav/real_rtk_absolute_fixed_split_6_8/eval_test")
    parser.add_argument("--dataset_meta", default="record_wav/real_rtk_absolute_dataset_6_8/dataset_meta.json")
    parser.add_argument("--out_dir", default="")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.out_dir) if args.out_dir else eval_dir / "srp_vs_cnn_phat_plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    file_names = load_file_names(Path(args.dataset_meta))
    phat = pd.read_csv(eval_dir / "test_phat_trajectory_windows.csv")
    hybrid = pd.read_csv(eval_dir / "test_hybrid_trajectory_windows.csv")
    phat_groups = {int(k): v.sort_values("win_center_sec") for k, v in phat.groupby("file_index")}
    hybrid_groups = {int(k): v.sort_values("win_center_sec") for k, v in hybrid.groupby("file_index")}

    paths = []
    summary_rows = []
    for file_id in sorted(set(phat_groups) & set(hybrid_groups)):
        name = file_names.get(file_id, f"file_{file_id:03d}")
        ph = phat_groups[file_id].reset_index(drop=True)
        hy = hybrid_groups[file_id].reset_index(drop=True)
        n = min(len(ph), len(hy))
        ph = ph.iloc[:n].copy()
        hy = hy.iloc[:n].copy()
        paths.append(plot_time_compare(file_id, name, ph, hy, out_dir))
        paths.append(plot_xy_compare(file_id, name, ph, hy, out_dir))
        row = {"file_index": file_id, "name": name, "num_windows": n}
        row.update({f"phat_{k}": v for k, v in summarize_errors(ph, "cnn_srp").items()})
        row.update({f"cnn_phat_{k}": v for k, v in summarize_errors(hy, "cnn_srp").items()})
        summary_rows.append(row)

    summary_path = out_dir / "srp_vs_cnn_phat_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"Wrote {summary_path}")
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
