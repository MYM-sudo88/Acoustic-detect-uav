"""Add the icoDOA paired ΔMAE and bootstrap 95% CI to the existing CSV.

The existing three methods are kept unchanged. The new icoDOA trials are read
from results/complex/trial_results.csv and paired by repeat and pair_id with
the corresponding direct-only or zero-speed trial.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OLD_DIR = HERE / "complex_environment_results"
EXISTING = OLD_DIR / "paired_error_changes.csv"
OLD_TRIALS = OLD_DIR / "trial_results.csv"
NEW_TRIALS = HERE / "results_12_2" / "complex" / "trial_results.csv"
BACKUP = OLD_DIR / "paired_error_changes_before_ico.csv"

CONDITIONS = {
    "multipath": ("direct_only", ["early_drr_10", "early_drr_5", "early_drr_0",
                                "room_rt60_0.5", "room_rt60_0.7"]),
    "doppler": ("radial_+0", ["radial_-10", "radial_-5", "radial_+5", "radial_+10"]),
}
METHOD_ORDER = {"tdoa_gcc_phat": 0, "srp_phat": 1,
                "cnn_srp_phat": 2, "ico_doa": 3}


def check_baseline_reuse(old: pd.DataFrame, new: pd.DataFrame) -> None:
    keys = ["experiment", "condition", "method", "pair_id", "repeat"]
    reused = new[new.method != "ico_doa"]
    paired = old[keys + ["err_ang_deg"]].merge(
        reused[keys + ["err_ang_deg"]], on=keys, how="outer",
        validate="one_to_one", indicator=True, suffixes=("_old", "_new"),
    )
    if len(paired) != len(old) or (paired._merge != "both").any():
        raise ValueError("The three original methods are not the same paired trials")
    difference = np.abs(paired.err_ang_deg_old - paired.err_ang_deg_new)
    if not np.isfinite(difference).all() or difference.max() > 1e-9:
        raise ValueError("Original angular errors differ in the new results")


def ico_delta_rows(new: pd.DataFrame) -> list[dict]:
    ico = new[new.method == "ico_doa"].copy()
    if len(ico) != 550 or not ico.valid.astype(bool).all():
        raise ValueError("Expected 550 valid icoDOA trials")
    rng = np.random.default_rng(20261126)
    output = []
    for experiment, (baseline, conditions) in CONDITIONS.items():
        part = ico[ico.experiment == experiment]
        reference = part[part.condition == baseline][
            ["repeat", "pair_id", "err_ang_deg"]
        ].rename(columns={"err_ang_deg": "baseline_error"})
        for condition in conditions:
            candidate = part[part.condition == condition][
                ["repeat", "pair_id", "err_ang_deg"]
            ].rename(columns={"err_ang_deg": "case_error"})
            paired = candidate.merge(reference, on=["repeat", "pair_id"],
                                     validate="one_to_one")
            if len(paired) != 50:
                raise ValueError(f"Expected 50 paired trials: {experiment}/{condition}")
            changes = (paired.case_error - paired.baseline_error).to_numpy(float)
            if not np.isfinite(changes).all():
                raise ValueError(f"Nonfinite paired errors: {experiment}/{condition}")
            boot = rng.choice(changes, size=(2000, len(changes)), replace=True).mean(axis=1)
            output.append({
                "experiment": experiment,
                "method": "ico_doa",
                "condition": condition,
                "n_paired": str(len(changes)),
                "mean_doa_error_change_deg": repr(float(changes.mean())),
                "ci95_low_deg": repr(float(np.percentile(boot, 2.5))),
                "ci95_high_deg": repr(float(np.percentile(boot, 97.5))),
            })
    return output


def main() -> None:
    old = pd.read_csv(OLD_TRIALS)
    new = pd.read_csv(NEW_TRIALS)
    check_baseline_reuse(old, new)
    additions = ico_delta_rows(new)

    with EXISTING.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        original = list(reader)
    if columns is None or len(original) not in (27, 36):
        raise ValueError("Unexpected existing paired-error CSV structure")
    preserved = [row for row in original if row["method"] != "ico_doa"]
    if len(preserved) != 27:
        raise ValueError("Expected 27 original three-method rows")

    condition_order = {
        (experiment, condition): i
        for experiment, (_, conditions) in CONDITIONS.items()
        for i, condition in enumerate(conditions)
    }
    combined = preserved + additions
    combined.sort(key=lambda r: (
        list(CONDITIONS).index(r["experiment"]),
        METHOD_ORDER[r["method"]],
        condition_order[(r["experiment"], r["condition"])],
    ))
    if not BACKUP.exists():
        shutil.copy2(EXISTING, BACKUP)
    with EXISTING.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(combined)

    print("experiment,condition,n_paired,delta_mae_deg,ci95_low_deg,ci95_high_deg")
    for row in additions:
        print(",".join(row[key] for key in (
            "experiment", "condition", "n_paired",
            "mean_doa_error_change_deg", "ci95_low_deg", "ci95_high_deg")))


if __name__ == "__main__":
    main()
