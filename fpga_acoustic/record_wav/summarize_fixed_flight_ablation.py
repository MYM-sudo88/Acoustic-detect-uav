"""Summarize held-out direction errors for the fixed/flight CNN ablation."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def angle_error(pred: float, truth: float) -> float:
    return (pred - truth + 180.0) % 360.0 - 180.0


def unit_vector(az: float, el: float) -> tuple[float, float, float]:
    a, e = math.radians(az), math.radians(el)
    return (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))


def metrics(values: list[float]) -> tuple[float, float, float]:
    absolute = sorted(abs(value) for value in values)
    if not absolute:
        return (float("nan"),) * 3
    n = len(absolute)
    rank = (n - 1) * 0.95
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    p95 = absolute[lo] + (rank - lo) * (absolute[hi] - absolute[lo])
    return sum(absolute) / n, math.sqrt(sum(value * value for value in values) / n), p95


def summarize(rows: list[dict], file_map: dict[int, str], model: str, method: str) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        index = int(row["file_index"])
        name = file_map[index]
        groups[name].append(row)
        groups["all_flights" if not name.startswith("az_") else "all_fixed"].append(row)
        if name in {"6_8_test_1", "6_8_test_2"}:
            groups["heldout_6_8_flights"].append(row)
    out = []
    for name, subset in groups.items():
        az_errors, el_errors, doa_errors = [], [], []
        for row in subset:
            pred_az = float(row["cnn_srp_az_deg"])
            pred_el = float(row["cnn_srp_el_deg"])
            true_az = float(row["rtk_az_deg"])
            true_el = float(row["rtk_el_deg"])
            az_errors.append(angle_error(pred_az, true_az))
            el_errors.append(pred_el - true_el)
            pred_vec = unit_vector(pred_az, pred_el)
            true_vec = unit_vector(true_az, true_el)
            cosine = max(-1.0, min(1.0, sum(a * b for a, b in zip(pred_vec, true_vec))))
            doa_errors.append(math.degrees(math.acos(cosine)))
        az_mae, az_rmse, az_p95 = metrics(az_errors)
        el_mae, el_rmse, el_p95 = metrics(el_errors)
        doa_mae, doa_rmse, doa_p95 = metrics(doa_errors)
        out.append({"model": model, "method": method, "recording": name, "windows": len(subset),
                    "az_mae_deg": az_mae, "az_rmse_deg": az_rmse, "az_p95_deg": az_p95,
                    "el_mae_deg": el_mae, "el_rmse_deg": el_rmse, "el_p95_deg": el_p95,
                    "doa_mae_deg": doa_mae, "doa_rmse_deg": doa_rmse, "doa_p95_deg": doa_p95})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--d1", type=Path, required=True, help="D1 evaluation directory")
    parser.add_argument("--d2", type=Path, required=True, help="D2 evaluation directory")
    parser.add_argument("--d3", type=Path, required=True, help="D3 evaluation directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.meta.open(encoding="utf-8") as handle:
        meta = json.load(handle)
    file_map = {int(entry["file_index"]): entry["name"] for entry in meta["files"]}
    result = []
    for model, folder in (("D1_fixed", args.d1), ("D2_flight", args.d2), ("D3_both", args.d3)):
        for method, filename in (("CNN-SRP", "test_trajectory_windows.csv"),
                                 ("CNN-PHAT-SRP", "test_hybrid_trajectory_windows.csv")):
            with (folder / filename).open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            result.extend(summarize(rows, file_map, model, method))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f"Saved {len(result)} rows to {args.out}")


if __name__ == "__main__":
    main()
