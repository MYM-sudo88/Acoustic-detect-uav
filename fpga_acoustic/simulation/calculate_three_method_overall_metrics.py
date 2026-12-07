"""Calculate and render overall metrics for three DOA localization methods.

The two input paths may point to ``doa_sim_summary.csv``. When they do, this
script automatically uses the sibling ``doa_sim_all_results.csv`` files so
that the overall P95 is calculated exactly from per-localization errors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_CSV = (
    SCRIPT_DIR
    / "doa_sim_results_paired_azimuth_9_3"
    / "doa_sim_summary.csv"
)
DEFAULT_CNN_CSV = (
    SCRIPT_DIR
    / "doa_sim_results_paired_azimuth_9_3 copy"
    / "doa_sim_summary.csv"
)
DEFAULT_OUTPUT_DIR = (
    SCRIPT_DIR
    / "doa_sim_results_paired_azimuth_9_3"
    / "overall_metrics_three_methods"
)

METHOD_ORDER = ["tdoa_gcc_phat", "srp_phat", "cnn_srp_phat"]
METHOD_LABELS = {
    "tdoa_gcc_phat": "TDOA-GCC-PHAT",
    "srp_phat": "SRP-PHAT",
    "cnn_srp_phat": "CNN-SRP-PHAT",
}
TRUE_TEXT = {"1", "true", "yes", "y"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate overall MAE, RMSE and P95 for three DOA methods."
    )
    parser.add_argument(
        "--base-csv",
        type=Path,
        default=DEFAULT_BASE_CSV,
        help="Summary or all-results CSV containing TDOA-GCC-PHAT and SRP-PHAT.",
    )
    parser.add_argument(
        "--cnn-csv",
        type=Path,
        default=DEFAULT_CNN_CSV,
        help="Summary or all-results CSV containing CNN-SRP-PHAT.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the result CSV and table image.",
    )
    parser.add_argument(
        "--error-column",
        default="err_ang_deg",
        help="Per-localization error column (default: err_ang_deg).",
    )
    parser.add_argument(
        "--snr",
        type=float,
        default=None,
        help="Optionally calculate only one SNR condition.",
    )
    parser.add_argument(
        "--elevation",
        type=float,
        default=None,
        help="Optionally calculate only one true-elevation condition.",
    )
    parser.add_argument(
        "--include-invalid",
        action="store_true",
        help="Include invalid rows when they contain finite error values.",
    )
    parser.add_argument("--decimals", type=int, default=3)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def resolve_all_results_csv(input_csv: Path, error_column: str) -> Path:
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    columns = pd.read_csv(input_csv, nrows=0).columns
    if error_column in columns:
        return input_csv

    raw_csv = input_csv.with_name("doa_sim_all_results.csv")
    if not raw_csv.is_file():
        raise FileNotFoundError(
            f"{input_csv} is aggregated and cannot provide an exact overall P95. "
            f"Expected per-localization data at: {raw_csv}"
        )
    return raw_csv


def load_observations(
    input_csv: Path,
    error_column: str,
    include_invalid: bool,
    snr_db: float | None,
    elevation_deg: float | None,
) -> tuple[Path, pd.DataFrame]:
    raw_csv = resolve_all_results_csv(input_csv, error_column)
    frame = pd.read_csv(raw_csv)
    required = {"method", error_column}
    if not include_invalid:
        required.add("valid")
    if snr_db is not None:
        required.add("snr_db")
    if elevation_deg is not None:
        required.add("el_true_deg")
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{raw_csv} is missing columns: {', '.join(missing)}")

    if not include_invalid:
        valid_mask = (
            frame["valid"].astype(str).str.strip().str.lower().isin(TRUE_TEXT)
        )
        frame = frame.loc[valid_mask].copy()

    if snr_db is not None:
        snr_values = pd.to_numeric(frame["snr_db"], errors="coerce")
        frame = frame.loc[np.isclose(snr_values, snr_db)].copy()
    if elevation_deg is not None:
        elevation_values = pd.to_numeric(frame["el_true_deg"], errors="coerce")
        frame = frame.loc[np.isclose(elevation_values, elevation_deg)].copy()

    frame[error_column] = pd.to_numeric(frame[error_column], errors="coerce")
    finite = np.isfinite(frame[error_column].to_numpy(dtype=float))
    frame = frame.loc[finite, ["method", error_column]].copy()
    frame["method"] = frame["method"].astype(str).str.strip().str.lower()
    return raw_csv, frame


def calculate_metrics(frame: pd.DataFrame, error_column: str) -> pd.DataFrame:
    available = set(frame["method"])
    missing = [method for method in METHOD_ORDER if method not in available]
    if missing:
        raise ValueError("Missing methods: " + ", ".join(missing))

    rows: list[dict[str, object]] = []
    for method in METHOD_ORDER:
        errors = np.abs(
            frame.loc[frame["method"] == method, error_column].to_numpy(dtype=float)
        )
        rows.append(
            {
                "Algorithm": METHOD_LABELS[method],
                "N": int(errors.size),
                "MAE_deg": float(np.mean(errors)),
                "RMSE_deg": float(np.sqrt(np.mean(np.square(errors)))),
                "P95_Error_deg": float(np.percentile(errors, 95)),
            }
        )
    return pd.DataFrame(rows)


def save_table_image(result: pd.DataFrame, output: Path, decimals: int, dpi: int) -> None:
    headers = ["Algorithm", "MAE / °", "RMSE / °", "P95 Error / °"]
    table_rows = [
        [
            row.Algorithm,
            f"{row.MAE_deg:.{decimals}f}",
            f"{row.RMSE_deg:.{decimals}f}",
            f"{row.P95_Error_deg:.{decimals}f}",
        ]
        for row in result.itertuples(index=False)
    ]

    fig, ax = plt.subplots(figsize=(10, 2.35))
    ax.axis("off")
    bbox = [0.03, 0.10, 0.94, 0.80]
    table = ax.table(
        cellText=table_rows,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        colWidths=[0.34, 0.20, 0.22, 0.24],
        bbox=bbox,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(15)
    for (row, _column), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("white")
        cell.set_linewidth(0.0)
        if row == 0:
            cell.get_text().set_weight("semibold")

    x0, y0, width, height = bbox
    row_height = height / (len(table_rows) + 1)
    ax.hlines(
        [y0 + height, y0 + height - row_height, y0],
        xmin=x0,
        xmax=x0 + width,
        colors="black",
        linewidths=[1.8, 1.0, 1.8],
        transform=ax.transAxes,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def print_metrics(result: pd.DataFrame, decimals: int) -> None:
    display = result.copy()
    for column in ("MAE_deg", "RMSE_deg", "P95_Error_deg"):
        display[column] = display[column].map(lambda value: f"{value:.{decimals}f}")
    print("\nOverall angular localization performance")
    print(display.to_string(index=False))


def main() -> None:
    args = parse_args()
    sources_and_frames = [
        load_observations(
            path,
            error_column=args.error_column,
            include_invalid=args.include_invalid,
            snr_db=args.snr,
            elevation_deg=args.elevation,
        )
        for path in (args.base_csv, args.cnn_csv)
    ]
    combined = pd.concat([item[1] for item in sources_and_frames], ignore_index=True)
    if combined.empty:
        raise ValueError("No finite observations remain after filtering.")

    result = calculate_metrics(combined, args.error_column)
    output_dir = args.output_dir.resolve()
    output_csv = output_dir / "overall_localization_metrics_three_methods.csv"
    output_png = output_dir / "overall_localization_metrics_three_methods.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False, encoding="utf-8-sig", float_format="%.6f")
    save_table_image(result, output_png, args.decimals, args.dpi)

    print("Per-localization source files:")
    for source, _frame in sources_and_frames:
        print(f"  {source}")
    print_metrics(result, args.decimals)
    print(f"\nSaved CSV:   {output_csv}")
    print(f"Saved table: {output_png}")


if __name__ == "__main__":
    main()
