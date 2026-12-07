import argparse
import json
from pathlib import Path

from array_channel_map import PHYSICAL_TO_RAW, RAW_TO_PHYSICAL, remap_mic_xyz
from cnn_srp_realtime_real_rtk_5_31 import build_config
from realtime_srp_refactor.app import RealTimeCNNsrpApp


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTER_RING = ",".join(str(PHYSICAL_TO_RAW[4 * spoke + 3]) for spoke in range(8))


def resolve_from_root(path_text: str) -> Path:
    path = Path(path_text.replace(chr(92), "/"))
    return path if path.is_absolute() else ROOT / path


def parse_channel_list(text: str) -> list[int]:
    channels = sorted({int(x.strip()) for x in text.split(",") if x.strip()})
    if not channels:
        raise ValueError("fixed channel list is empty")
    if channels[0] < 0 or channels[-1] >= 32:
        raise ValueError(f"fixed channels must be in [0, 31], got {channels}")
    return channels


def load_channel_delays(path_text: str) -> list[float]:
    with open(resolve_from_root(path_text), "r", encoding="utf-8") as f:
        obj = json.load(f)
    values = obj.get("channel_delay_samples") if isinstance(obj, dict) else obj
    if not isinstance(values, list) or len(values) != 32:
        raise ValueError("channel delay JSON must contain a 32-value list")
    return [float(x) for x in values]


def apply_realtime_optimized_profile(
    cfg,
    *,
    max_loc_channels: int = 8,
    min_good_channels: int = 8,
    cnn_phat_fusion_weight: float = 0.90,
    adaptive_cnn_phat_fusion: bool = False,
    cnn_phat_fusion_min_weight: float = 0.80,
    cnn_phat_fusion_max_weight: float = 0.95,
    cnn_phat_confidence_low: float = 0.10,
    cnn_phat_confidence_high: float = 0.35,
):
    """Apply the lightweight realtime profile plus adaptive CNN-PHAT fusion."""
    cfg.loc_fixed_channels = None
    cfg.use_dynamic_loc_topk = True
    cfg.max_loc_channels = int(max_loc_channels)
    cfg.min_good_channels = min(int(min_good_channels), cfg.max_loc_channels)
    cfg.loc_fixed_min_channels = cfg.min_good_channels
    cfg.nearfield_enable = False
    cfg.track_lost_timeout_sec = 8.0
    cfg.reject_el_search_boundary_enable = True
    cfg.lowconf_follow_gain_el = 0.0
    cfg.el_smooth_history = 9
    cfg.temporal_score_fusion_enable = False
    cfg.tdoa_cnn_phat_fusion_enable = True
    cfg.tdoa_cnn_phat_fusion_weight = float(cnn_phat_fusion_weight)
    cfg.tdoa_cnn_phat_fusion_adaptive = bool(adaptive_cnn_phat_fusion)
    cfg.tdoa_cnn_phat_fusion_min_weight = float(cnn_phat_fusion_min_weight)
    cfg.tdoa_cnn_phat_fusion_max_weight = float(cnn_phat_fusion_max_weight)
    cfg.tdoa_cnn_phat_confidence_low = float(cnn_phat_confidence_low)
    cfg.tdoa_cnn_phat_confidence_high = float(cnn_phat_confidence_high)
    return cfg


def build_optimized_config(args):
    cfg = apply_realtime_optimized_profile(build_config(args))

    # The dataset stores geometry in its original raw-channel order. Keep the
    # trained model and its metadata intact; correct the live array geometry.
    cfg.mic_xyz_m = remap_mic_xyz(cfg.channel_map, cfg.mic_xyz_m)
    cfg.channel_map = list(RAW_TO_PHYSICAL)

    # The default keeps the proven realtime channel selector. A fixed outer-ring
    # profile remains available for controlled A/B tests.
    if args.fixed_channels:
        cfg.loc_fixed_channels = parse_channel_list(args.fixed_channels)
        cfg.use_dynamic_loc_topk = False
        cfg.max_loc_channels = len(cfg.loc_fixed_channels)
    else:
        cfg.loc_fixed_channels = None
        cfg.use_dynamic_loc_topk = True
        cfg.max_loc_channels = int(args.max_loc_channels)
    cfg.min_good_channels = min(int(args.min_good_channels), cfg.max_loc_channels)
    cfg.loc_fixed_min_channels = cfg.min_good_channels

    # Near-field range search is experimental. It is useful offline, but the
    # extra range dimension is too expensive for the current realtime CPU path.
    cfg.nearfield_enable = bool(args.nearfield) and not args.farfield
    cfg.nearfield_range_min_m = float(args.range_min_m)
    cfg.nearfield_range_max_m = float(args.range_max_m)
    cfg.nearfield_range_coarse_step_m = float(args.range_coarse_step_m)
    cfg.nearfield_range_refine_half_m = float(args.range_refine_half_m)
    cfg.nearfield_range_fine_step_m = float(args.range_fine_step_m)
    cfg.nearfield_track_half_range_m = float(args.range_track_half_m)
    cfg.nearfield_track_step_m = float(args.range_track_step_m)
    cfg.track_lost_timeout_sec = float(args.track_lost_timeout_s)

    # Reject the known 2-degree floor instead of feeding it back into tracking.
    cfg.reject_el_search_boundary_enable = True
    cfg.lowconf_follow_gain_el = 0.0
    cfg.el_smooth_history = int(args.el_smooth_history)

    cfg.temporal_score_fusion_enable = bool(args.temporal_score_fusion) and not args.no_temporal_score_fusion
    cfg.temporal_score_current_weight = float(args.temporal_score_current_weight)
    cfg.tdoa_cnn_phat_fusion_enable = not args.no_cnn_phat_fusion
    cfg.tdoa_cnn_phat_fusion_weight = float(args.cnn_phat_fusion_weight)
    cfg.tdoa_cnn_phat_fusion_adaptive = (
        args.adaptive_cnn_phat_fusion and not args.no_adaptive_cnn_phat_fusion
    )
    cfg.tdoa_cnn_phat_fusion_min_weight = float(args.cnn_phat_fusion_min_weight)
    cfg.tdoa_cnn_phat_fusion_max_weight = float(args.cnn_phat_fusion_max_weight)
    cfg.tdoa_cnn_phat_confidence_low = float(args.cnn_phat_confidence_low)
    cfg.tdoa_cnn_phat_confidence_high = float(args.cnn_phat_confidence_high)

    cfg.csv_save_only_when_det_confirmed = not bool(args.save_all_localizations)
    cfg.detection_csv_save_path = (
        str(resolve_from_root(args.det_csv)) if args.det_csv else ""
    )
    cfg.raw_audio_save_path = (
        str(resolve_from_root(args.raw_audio)) if args.raw_audio else ""
    )
    cfg.raw_audio_time_csv_path = (
        str(resolve_from_root(args.audio_time_csv)) if args.audio_time_csv else ""
    )

    if args.channel_delays_json:
        cfg.channel_delay_samples = load_channel_delays(args.channel_delays_json)
    return cfg


def main():
    ap = argparse.ArgumentParser(
        description="Optimized realtime planar-array CNN-TDOA-SRP localization with near-field elevation tracking"
    )
    ap.add_argument("--dataset_dir", default=r"record_wav\real_rtk_absolute_dataset_6_8_2")
    ap.add_argument("--model_dir", default=r"record_wav\real_rtk_tdoa_model_hybrid_v2")
    ap.add_argument("--csv", default=r"save_traj_results\cnn_srp_realtime_real_rtk_optimized_6_1.csv")
    ap.add_argument("--pair_mode", choices=["all", "long_baseline"], default="long_baseline")
    ap.add_argument("--max_pairs", type=int, default=24)
    ap.add_argument("--max_loc_channels", type=int, default=8)
    ap.add_argument("--min_good_channels", type=int, default=8)
    ap.add_argument(
        "--fixed_channels",
        default="",
        help=f"Optional comma-separated fixed channels. Outer-ring A/B profile: {DEFAULT_OUTER_RING}",
    )
    ap.add_argument("--channel_delays_json", default="")
    ap.add_argument("--range_min_m", type=float, default=3.0)
    ap.add_argument("--range_max_m", type=float, default=18.0)
    ap.add_argument("--range_coarse_step_m", type=float, default=3.0)
    ap.add_argument("--range_refine_half_m", type=float, default=2.0)
    ap.add_argument("--range_fine_step_m", type=float, default=0.5)
    ap.add_argument("--range_track_half_m", type=float, default=1.5)
    ap.add_argument("--range_track_step_m", type=float, default=0.5)
    ap.add_argument("--track_lost_timeout_s", type=float, default=8.0)
    ap.add_argument("--el_smooth_history", type=int, default=9)
    ap.add_argument("--temporal_score_current_weight", type=float, default=0.60)
    ap.add_argument("--nearfield", action="store_true")
    ap.add_argument("--farfield", action="store_true")
    ap.add_argument("--temporal_score_fusion", action="store_true")
    ap.add_argument("--no_temporal_score_fusion", action="store_true")
    ap.add_argument("--cnn_phat_fusion_weight", type=float, default=0.90)
    ap.add_argument("--no_cnn_phat_fusion", action="store_true")
    ap.add_argument("--adaptive_cnn_phat_fusion", action="store_true")
    ap.add_argument("--no_adaptive_cnn_phat_fusion", action="store_true")
    ap.add_argument("--cnn_phat_fusion_min_weight", type=float, default=0.80)
    ap.add_argument("--cnn_phat_fusion_max_weight", type=float, default=0.95)
    ap.add_argument("--cnn_phat_confidence_low", type=float, default=0.10)
    ap.add_argument("--cnn_phat_confidence_high", type=float, default=0.35)
    ap.add_argument("--localize_always", action="store_true")
    ap.add_argument("--no_timestamp", action="store_true")
    ap.add_argument(
        "--save_all_localizations",
        action="store_true",
        help="Save localization rows even when the UAV detector state is NO",
    )
    ap.add_argument("--det_csv", default="", help="Optional per-window detector CSV")
    ap.add_argument("--raw_audio", default="", help="Optional 32-channel PCM16 WAV output")
    ap.add_argument(
        "--audio_time_csv",
        default="",
        help="Optional raw-audio block/sample-to-PC-time index CSV",
    )
    args = ap.parse_args()

    cfg = build_optimized_config(args)
    app = RealTimeCNNsrpApp(cfg)
    app.run()
    if app.ftdi_error:
        raise SystemExit(3)


if __name__ == "__main__":
    main()


# Normal realtime run: far-field 8 dynamic channels / 24 pairs, 90% CNN +
# 10% PHAT curve fusion, and elevation guards.
# python cnn_srp_realtime_real_rtk_optimized.py
#
# Optional fixed outer-ring A/B test:
# python cnn_srp_realtime_real_rtk_optimized.py --fixed_channels "2,6,10,14,18,22,26,30" --max_pairs 24
#
# Experimental near-field run. This is intentionally opt-in because it is slow:
# python cnn_srp_realtime_real_rtk_optimized.py --nearfield --fixed_channels "2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31" --max_pairs 64
#
# Debug localization without waiting for the UAV detector:
# python cnn_srp_realtime_real_rtk_optimized.py --localize_always
#
# Apply calibrated delays:
# python cnn_srp_realtime_real_rtk_optimized.py --channel_delays_json record_wav/channel_delays.json
