"""Plot paired multipath/reverberation and radial-motion DOA results.

生成 paired_error_changes.csv 

"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ORDERS = {
    "multipath": ["direct_only", "early_drr_10", "early_drr_5", "early_drr_0",
                  "room_rt60_0.5", "room_rt60_0.7"],
    "doppler": ["radial_-10", "radial_-5", "radial_+0", "radial_+5", "radial_+10"],
}
LABELS = {
    "direct_only": "Direct only", "early_drr_10": "DRR 10 dB",
    "early_drr_5": "DRR 5 dB", "early_drr_0": "DRR 0 dB",
    "room_rt60_0.5": "Room RT60 ≈ 0.47 s",
    "room_rt60_0.7": "Room RT60 ≈ 0.69 s",
    "radial_-10": "−10", "radial_-5": "−5", "radial_+0": "0",
    "radial_+5": "+5", "radial_+10": "+10",
}
METHODS = {
    "tdoa_gcc_phat": "TDOA-GCC-PHAT",
    "srp_phat": "SRP-PHAT",
    "cnn_srp_phat": "CNN-SRP-PHAT",
}


def plot_one(summary: pd.DataFrame, experiment: str, destination: Path) -> None:
    subset = summary[summary.experiment == experiment]
    if subset.empty:
        return
    if experiment == "multipath":
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), sharey=True)
        panels = [
            (axes[0], ORDERS[experiment][:4], "Early reflections (DRR)"),
            (axes[1], ["direct_only", *ORDERS[experiment][4:]],
             "Room reverberation (DRR 5 dB)"),
        ]
    else:
        fig, ax = plt.subplots(figsize=(9.4, 5.2))
        panels = [(ax, ORDERS[experiment], "Radial speed (m/s; + approaching)")]
    available = set(subset.condition)
    for ax, requested, xlabel in panels:
        order = [name for name in requested if name in available]
        for method, label in METHODS.items():
            by_condition = subset[subset.method == method].set_index("condition")
            values = [float(by_condition.loc[name, "doa_mae_deg"]) for name in order]
            ax.plot(range(len(order)), values, marker="o", linewidth=2.0, label=label)
        ax.set_xticks(range(len(order)), [LABELS[name] for name in order],
                      rotation=15, ha="right")
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", alpha=0.3)
    panels[0][0].set_ylabel("DOA mean absolute error (°)")
    panels[0][0].legend()
    fig.tight_layout()
    fig.savefig(destination.with_suffix(".png"), dpi=300)
    fig.savefig(destination.with_suffix(".pdf"))
    plt.close(fig)


def paired_deltas(trials: pd.DataFrame) -> pd.DataFrame:
    """Bootstrap paired DOA-error changes relative to the matching baseline crop."""
    rng = np.random.default_rng(20261126)
    output = []
    for experiment, baseline in (("multipath", "direct_only"),
                                 ("doppler", "radial_+0")):
        part = trials[trials.experiment == experiment]
        for method in METHODS:
            method_rows = part[part.method == method]
            reference = method_rows[method_rows.condition == baseline][
                ["repeat", "err_ang_deg"]].rename(columns={"err_ang_deg": "baseline_error"})
            for condition in ORDERS[experiment]:
                if condition == baseline:
                    continue
                candidate = method_rows[method_rows.condition == condition][
                    ["repeat", "err_ang_deg"]].rename(columns={"err_ang_deg": "case_error"})
                paired = candidate.merge(reference, on="repeat", validate="one_to_one")
                changes = (paired.case_error - paired.baseline_error).to_numpy(dtype=float)
                changes = changes[np.isfinite(changes)]
                if not len(changes):
                    continue
                boot = np.mean(rng.choice(changes, size=(2000, len(changes)), replace=True), axis=1)
                output.append({"experiment": experiment, "method": method,
                               "condition": condition, "n_paired": len(changes),
                               "mean_doa_error_change_deg": float(np.mean(changes)),
                               "ci95_low_deg": float(np.percentile(boot, 2.5)),
                               "ci95_high_deg": float(np.percentile(boot, 97.5))})
    return pd.DataFrame(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    summary = pd.read_csv(args.results_dir / "summary.csv")
    trials = pd.read_csv(args.results_dir / "trial_results.csv")
    for experiment in ORDERS:
        plot_one(summary, experiment, args.results_dir / f"{experiment}_doa_mae")
    paired_deltas(trials).to_csv(args.results_dir / "paired_error_changes.csv",
                                  index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
