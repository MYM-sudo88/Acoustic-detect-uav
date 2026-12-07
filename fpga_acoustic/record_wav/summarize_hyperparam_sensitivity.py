"""Audit and compare six M6 hyperparameter variants on the original full-32 test windows."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


RUNS = {
    "H_PHAT025": ("full32_phat025", "PHAT step", 0.25, 5),
    "H_PHAT005": ("full32_phat005", "PHAT step", 0.05, 21),
    "H_SIGMA05": ("full32_standard", "sigma", 0.5, 11),
    "H_SIGMA25": ("full32_standard", "sigma", 2.5, 11),
    "H_LAMBDA01": ("full32_standard", "lambda", 0.1, 11),
    "H_LAMBDA10": ("full32_standard", "lambda", 1.0, 11),
}
KEYS = ["file_name", "win_start_sample"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--root", type=Path, default=here / "hyperparam_sensitivity_m6")
    parser.add_argument("--baseline_dir", type=Path,
                        default=here / "real_rtk_ablation_doa_test_M1_M6_full32")
    args = parser.parse_args()
    root = args.root.resolve()
    baseline_dir = args.baseline_dir.resolve()

    baseline_file = baseline_dir / "ablation_doa_predictions.csv"
    baseline_all = pd.read_csv(baseline_file)
    baseline = baseline_all.loc[baseline_all.model.eq("M6")].set_index(KEYS).sort_index()
    if len(baseline) != 448 or not baseline.index.is_unique:
        raise ValueError("Original M6 must have 448 unique windows")
    baseline_errors = baseline["doa_error_deg"].to_numpy(float)
    rows = []
    audit = {
        "baseline_predictions": str(baseline_file),
        "n_aligned_windows": len(baseline),
        "groups": {},
    }

    for name in ["M6", "M5_LAMBDA0", *RUNS]:
        if name == "M6":
            frame = baseline
            factor, value, n_alpha = "baseline", 0.1, 11
        elif name == "M5_LAMBDA0":
            frame = baseline_all.loc[baseline_all.model.eq("M5")].set_index(KEYS).sort_index()
            factor, value, n_alpha = "lambda", 0.0, 11
            if len(frame) != 448 or not frame.index.is_unique or not frame.index.equals(baseline.index):
                raise ValueError("Original M5 windows do not match M6")
            for column in ("file_index", "win_center_sec", "true_az_deg", "true_el_deg"):
                if not np.allclose(frame[column], baseline[column], atol=1e-6):
                    raise ValueError(f"Original M5: {column} differs from M6")
            audit["groups"][name] = {
                "predictions": str(baseline_file),
                "same_windows_and_truth_as_M6": True,
                "note": "Original M5 disables regression; its loss is equivalent to lambda=0.",
                "num_windows": len(frame),
                "num_pairs": 496,
            }
        else:
            directory, factor, value, n_alpha = RUNS[name]
            predictions = root / directory / "ablation_doa_predictions.csv"
            all_rows = pd.read_csv(predictions)
            frame = all_rows.loc[all_rows.model.eq(name)].set_index(KEYS).sort_index()
            if len(frame) != 448 or not frame.index.is_unique or not frame.index.equals(baseline.index):
                raise ValueError(f"{name}: test windows do not match M6")
            for column in (
                "file_index", "win_center_sec", "true_az_deg", "true_el_deg",
                "num_channels", "num_pairs", "pair_set",
            ):
                equal = (frame[column].eq(baseline[column]).all() if column == "pair_set"
                         else np.allclose(frame[column], baseline[column], atol=1e-6))
                if not equal:
                    raise ValueError(f"{name}: {column} differs from M6")
            report = json.loads((root / directory / "ablation_doa_report.json").read_text(encoding="utf-8"))
            if (report["num_test_windows"] != 448 or report["pair_set"] != "all" or
                    report["pair_stats"]["num_pairs"] != 496):
                raise ValueError(f"{name}: test configuration differs from M6")
            audit["groups"][name] = {
                "predictions": str(predictions),
                "same_windows_and_truth_as_M6": True,
                "num_windows": len(frame),
                "num_pairs": 496,
            }

        errors = frame["doa_error_deg"].to_numpy(float)
        delta = errors - baseline_errors
        test1 = frame.index.get_level_values("file_name") == "6_8_test_1"
        test2 = frame.index.get_level_values("file_name") == "6_8_test_2"
        if test1.sum() != 224 or test2.sum() != 224:
            raise ValueError(f"{name}: expected 224 windows per test flight")
        rows.append({
            "group": name, "factor": factor, "value": value, "n_alpha": n_alpha,
            "n_windows": len(frame),
            "az_mae_deg": float(np.mean(np.abs(frame["az_error_deg"]))),
            "el_mae_deg": float(np.mean(np.abs(frame["el_error_deg"]))),
            "doa_mae_deg": float(np.mean(errors)),
            "doa_rmse_deg": float(np.sqrt(np.mean(errors ** 2))),
            "doa_p95_deg": float(np.percentile(errors, 95)),
            "delta_doa_mae_vs_M6_deg": float(np.mean(delta)),
            "test1_doa_mae_deg": float(np.mean(errors[test1])),
            "test2_doa_mae_deg": float(np.mean(errors[test2])),
            "test1_delta_vs_M6_deg": float(np.mean(delta[test1])),
            "test2_delta_vs_M6_deg": float(np.mean(delta[test2])),
            "fraction_windows_better_than_M6": (
                float(np.mean(delta < 0)) if name != "M6" else ""
            ),
        })

    summary = root / "full32_sensitivity_comparison.csv"
    with summary.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "full32_sensitivity_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for row in rows:
        print(f"{row['group']:12s} DOA MAE={row['doa_mae_deg']:.3f} deg "
              f"change={row['delta_doa_mae_vs_M6_deg']:+.3f} deg "
              f"(test1 {row['test1_delta_vs_M6_deg']:+.3f}, "
              f"test2 {row['test2_delta_vs_M6_deg']:+.3f})")
    print(f"Verified all 448 windows and reference labels. Saved {summary}")


if __name__ == "__main__":
    main()
