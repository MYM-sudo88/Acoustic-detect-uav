"""Combine the measured-background and white-noise SRP-PHAT band results."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "band_srp_phat_comparison"
CASES = {
    "measured": HERE / "band_srp_phat_results_measured",
    "white": HERE / "band_srp_phat_results_white",
}
BANDS = ["100-500", "100-1950", "500-1500", "500-1950", "500-3000"]
REFERENCE = "500-1950"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    combined_summary = []
    paired = []
    for noise_kind, folder in CASES.items():
        trials = read_csv(folder / "trial_results.csv")
        summary = read_csv(folder / "summary_by_snr.csv")
        combined_summary.extend({"noise_kind": noise_kind, **r} for r in summary)
        snrs = sorted({float(r["input_snr_target_db"]) for r in trials})
        for snr in snrs:
            reference = {
                r["trial_id"]: float(r["doa_error_deg"])
                for r in trials
                if float(r["input_snr_target_db"]) == snr and r["band_hz"] == REFERENCE
            }
            for band in BANDS:
                if band == REFERENCE:
                    continue
                candidate = {
                    r["trial_id"]: float(r["doa_error_deg"])
                    for r in trials
                    if float(r["input_snr_target_db"]) == snr and r["band_hz"] == band
                }
                if set(candidate) != set(reference):
                    raise RuntimeError("Processing bands are not paired on identical trials")
                differences = np.array([candidate[key] - reference[key] for key in reference])
                rng = np.random.default_rng(20261125)
                indexes = rng.integers(0, len(differences), size=(10000, len(differences)))
                lower, upper = np.percentile(np.mean(differences[indexes], axis=1), [2.5, 97.5])
                paired.append({
                    "noise_kind": noise_kind, "input_snr_target_db": snr,
                    "candidate_band_hz": band, "reference_band_hz": REFERENCE,
                    "n_paired_trials": len(differences),
                    "mean_candidate_minus_reference_deg": float(differences.mean()),
                    "bootstrap_95pct_lower_deg": float(lower),
                    "bootstrap_95pct_upper_deg": float(upper),
                    "candidate_better_count": int(np.sum(differences < 0)),
                    "candidate_worse_count": int(np.sum(differences > 0)),
                })
    write_csv(OUT / "combined_summary.csv", combined_summary)
    write_csv(OUT / "paired_differences_vs_500_1950.csv", paired)

    # Log axis keeps the subdegree high-SNR differences visible alongside
    # large low-SNR failures; the numeric tables remain the authoritative data.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
    for ax, noise_kind in zip(axes, CASES):
        for band in BANDS:
            part = [r for r in combined_summary if r["noise_kind"] == noise_kind and r["band_hz"] == band]
            part.sort(key=lambda r: float(r["input_snr_target_db"]))
            ax.plot([float(r["input_snr_target_db"]) for r in part],
                    [float(r["doa_mae_deg"]) for r in part], marker="o", label=f"{band} Hz")
        ax.set(title=f"{noise_kind.capitalize()} background", xlabel="Input SNR, 100–3000 Hz (dB)",
               ylabel="DOA MAE (°)", yscale="log", ylim=(0.08, 120))
        ax.grid(alpha=0.25, which="both")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "band_mae_both_noise_scenarios.png", dpi=200)
    fig.savefig(OUT / "band_mae_both_noise_scenarios.pdf")
    plt.close(fig)
    print(f"Saved comparison to {OUT}")


if __name__ == "__main__":
    main()
