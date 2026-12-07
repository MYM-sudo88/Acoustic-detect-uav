"""Plot RTK, strict SRP-PHAT, and raw CNN-SRP trajectories only.

This is a small entry point around plot_compare_3_trajectory.py. It reuses the
same RTK cleaning, alignment, metrics, and figures while excluding fused and
fallback tracks from the output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib.font_manager import FontProperties

try:
    import plotly.io as pio
except ImportError:  # pragma: no cover - optional interactive plotting dependency
    pio = None

import plot_compare_3_trajectory_fused as base


SCRIPT_DIR = Path(__file__).resolve().parent
FONT_SIZE_DELTA_PT = 14.0
LEGEND_FONT_SIZE_PT = 15.0
MATPLOTLIB_FONT_KEYS = (
    "font.size",
    "axes.labelsize",
    "axes.titlesize",
    "xtick.labelsize",
    "ytick.labelsize",
    "figure.titlesize",
)


def resolve_from_script_dir(path_text: str) -> str:
    path = Path(path_text.replace(chr(92), "/"))
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    return str(path.resolve())


def apply_plot_font_delta(delta_pt: float = FONT_SIZE_DELTA_PT) -> None:
    rc_params = base.plt.rcParams
    font_updates = {
        key: FontProperties(size=rc_params[key]).get_size_in_points() + delta_pt
        for key in MATPLOTLIB_FONT_KEYS
    }
    rc_params.update(font_updates)
    rc_params["legend.fontsize"] = LEGEND_FONT_SIZE_PT
    rc_params["legend.frameon"] = True

    if base.go is not None and pio is not None:
        template = pio.templates["plotly_white"]
        current_size = template.layout.font.size or 12
        template.layout.font.size = current_size + delta_pt
        template.layout.legend.font.size = LEGEND_FONT_SIZE_PT
        template.layout.legend.bgcolor = "rgba(255,255,255,0)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot RTK versus strict SRP-PHAT and raw CNN-SRP only."
    )
    parser.add_argument(
        "--rtk_file",
        default=r"..\save_traj_results\6_9_6.csv",
        # default=r"..\save_traj_results\6_9_5.csv",
    )
    parser.add_argument(
        "--center_rtk_file",
        default=r"..\save_traj_results\base_6_9.csv",
    )
    parser.add_argument(
        "--pred_file",
        default=r"..\save_traj_results\dual_srp_phat_cnn_srp_raw_6_9_6_20260609_162500.csv",
        # default=r"..\save_traj_results\dual_srp_phat_cnn_srp_raw_6_9_5_20260609_161737.csv",
    )
    parser.add_argument(
        "--out_dir",
        default=r".\compare_dual_srp_cnn_raw_9_3_3",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures after saving them.",
    )
    parser.add_argument(
        "--view_elev",
        type=float,
        default=base.FIG_3D_ELEV_DEG,
        help="Elevation angle for the static 3D PNG/PDF figure.",
    )
    parser.add_argument(
        "--view_azim",
        type=float,
        default=base.FIG_3D_AZIM_DEG,
        help="Azimuth angle for the static 3D PNG/PDF figure.",
    )
    parser.add_argument(
        "--array_center_fontsize",
        "--array-center-fontsize",
        dest="array_center_fontsize",
        type=float,
        default=base.FIG_3D_ARRAY_CENTER_FONT_SIZE_PT,
        help="Font size in points for the green Array center annotation in figure 3.",
    )
    parser.add_argument(
        "--legend_fontsize",
        "--legend-fontsize",
        dest="legend_fontsize",
        type=float,
        default=base.FIG_3D_LEGEND_FONT_SIZE_PT,
        help="Font size in points for the white legend in figure 3.",
    )
    parser.add_argument(
        "--array_center_y",
        "--array-center-y",
        dest="array_center_y",
        type=float,
        default=base.FIG_3D_ARRAY_CENTER_Y,
        help="Vertical figure-coordinate position of the green box in figure 3; larger moves it upward.",
    )
    parser.add_argument(
        "--legend_y",
        "--legend-y",
        dest="legend_y",
        type=float,
        default=base.FIG_3D_LEGEND_Y,
        help="Vertical figure-coordinate position of the top of the figure 3 legend; larger moves it upward.",
    )
    parser.add_argument(
        "--fig3_width",
        "--fig3-width",
        dest="fig3_width",
        type=float,
        default=base.FIG_3D_WIDTH_IN,
        help="Width of the static figure 3 canvas in inches.",
    )
    parser.add_argument(
        "--fig3_height",
        "--fig3-height",
        dest="fig3_height",
        type=float,
        default=base.FIG_3D_HEIGHT_IN,
        help="Height of the static figure 3 canvas in inches.",
    )
    parser.add_argument(
        "--fig3_zoom",
        "--fig3-zoom",
        dest="fig3_zoom",
        type=float,
        default=base.FIG_3D_ZOOM,
        help="Scale of the 3D axes in figure 3; larger makes the trajectory plot occupy more space.",
    )
    parser.add_argument(
        "--no_pdf",
        action="store_true",
        help="Do not save PDF copies of the PNG figures.",
    )
    args = parser.parse_args()

    if args.array_center_fontsize <= 0:
        parser.error("--array_center_fontsize must be greater than 0")
    if args.legend_fontsize <= 0:
        parser.error("--legend_fontsize must be greater than 0")
    if args.fig3_width <= 0 or args.fig3_height <= 0:
        parser.error("--fig3_width and --fig3_height must be greater than 0")
    if args.fig3_zoom <= 0:
        parser.error("--fig3_zoom must be greater than 0")

    base.RTK_FILE = resolve_from_script_dir(args.rtk_file)
    base.CENTER_RTK_FILE = resolve_from_script_dir(args.center_rtk_file)
    base.PRED_FILE = resolve_from_script_dir(args.pred_file)
    base.OUT_DIR = resolve_from_script_dir(args.out_dir)
    base.SHOW_FIG = bool(args.show)
    base.FIG_3D_ELEV_DEG = args.view_elev
    base.FIG_3D_AZIM_DEG = args.view_azim
    base.FIG_3D_ARRAY_CENTER_FONT_SIZE_PT = args.array_center_fontsize
    base.FIG_3D_LEGEND_FONT_SIZE_PT = args.legend_fontsize
    base.FIG_3D_ARRAY_CENTER_Y = args.array_center_y
    base.FIG_3D_LEGEND_Y = args.legend_y
    base.FIG_3D_WIDTH_IN = args.fig3_width
    base.FIG_3D_HEIGHT_IN = args.fig3_height
    base.FIG_3D_ZOOM = args.fig3_zoom
    base.SAVE_PDF_FIGURES = not args.no_pdf
    base.SHOW_EXPLICIT_ARRAY_ORIGIN = True
    apply_plot_font_delta()
    base.METHOD_CONFIGS = {
        "SRP-PHAT": {
            "az_col": "srp_az_raw_deg",
            "el_col": "srp_el_raw_deg",
            "conf_col": "srp_confident",
            "color": "#ff7f0e",
            "linestyle": "-",
        },
        "CNN-SRP-PHAT": {
            "az_col": "cnn_az_raw_deg",
            "el_col": "cnn_el_raw_deg",
            "conf_col": "cnn_confident",
            "color": "#003366",
            "linestyle": "-",
        },
    }
    base.main()


if __name__ == "__main__":
    main()



# python plot_compare_rtk_srp_cnn_trajectory.py `
#   --view_elev 30 `
#   --view_azim 135 `
#   --array_center_fontsize 18 `
#   --legend_fontsize 18 `
#   --fig3_width 12 `
#   --fig3_height 9 `
#   --fig3_zoom 1.15
