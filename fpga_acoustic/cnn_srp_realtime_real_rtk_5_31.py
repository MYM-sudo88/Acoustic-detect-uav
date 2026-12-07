import argparse
import json
from pathlib import Path

from realtime_srp_refactor.app import RealTimeCNNsrpApp
from realtime_srp_refactor.config import RealtimeConfig


ROOT = Path(__file__).resolve().parent


def resolve_from_root(path_text: str) -> Path:
    path = Path(path_text.replace(chr(92), "/"))
    return path if path.is_absolute() else ROOT / path


def build_config(args) -> RealtimeConfig:
    dataset_dir = resolve_from_root(args.dataset_dir)
    model_dir = resolve_from_root(args.model_dir)
    with open(dataset_dir / "dataset_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    cfg = RealtimeConfig()

    # Keep realtime feature extraction aligned with the RTK-labelled dataset.
    cfg.tdoa_cnn_model_path = str(model_dir / "tdoa_cnn.pt")
    cfg.tdoa_cnn_norm_path = str(model_dir / "tdoa_cnn_norm.npz")
    cfg.tdoa_max_lag = int(meta["max_lag"])
    cfg.soft_phat_alpha_list = [float(x) for x in meta["alpha_list"]]
    cfg.sound_speed = float(meta["sound_speed"])
    cfg.bf_proc_fs = int(meta["fs_proc"])
    cfg.loc_win_sec = float(meta["seg_dur"])
    cfg.loc_step_sec = float(meta["seg_hop"])
    cfg.bf_low_hz = float(meta["band_low_hz"])
    cfg.bf_high_hz = float(meta["band_high_hz"])
    cfg.channel_map = [int(x) for x in meta["channel_map"]]
    cfg.mic_xyz_m = meta["mic_xyz_m"]
    cfg.loc_resample_before_filter = True
    cfg.enable_channel_normalize = False
    cfg.tdoa_cnn_feature_normalization = "dataset_zscore_clip"
    cfg.tdoa_cnn_feature_clip = 8.0
    cfg.srp_interpolate_lag = True
    cfg.bf_peak_ratio_min = 1.0002
    cfg.bf_peak_margin_min = 0.0002
    cfg.track_reacquire_ratio = 1.0002
    cfg.track_reacquire_margin = 0.0002
    cfg.loc_accept_peak_ratio = 1.0002
    cfg.loc_accept_peak_margin = 0.0002

    # Use the final CNN-MFCC UAV detector. Paths are resolved explicitly so
    # this entry point works no matter which directory it is launched from.
    cfg.model_path = str(ROOT.parent / "models/detector/cnn_mfcc.pt")
    cfg.npz_path = str(ROOT.parent / "models/detector/mfcc_inference_norm.npz")

    cfg.tdoa_cnn_pair_mode = args.pair_mode
    cfg.tdoa_cnn_max_pairs = int(args.max_pairs)
    cfg.max_loc_channels = int(args.max_loc_channels)
    cfg.locate_without_detector = bool(args.localize_always)
    cfg.csv_save_path = str(resolve_from_root(args.csv))
    cfg.csv_append_timestamp_to_name = not args.no_timestamp
    return cfg


def main():
    ap = argparse.ArgumentParser(
        description="Realtime 32-channel azimuth/elevation localization using the RTK-trained CNN-TDOA model"
    )
    ap.add_argument(
        "--dataset_dir",
        type=str,
        default=r"record_wav\real_rtk_absolute_dataset_5_31",
        help="Dataset directory containing dataset_meta.json",
    )
    ap.add_argument(
        "--model_dir",
        type=str,
        default=r"record_wav\real_rtk_tdoa_model_5_31",
        help="Directory containing tdoa_cnn.pt and tdoa_cnn_norm.npz",
    )
    ap.add_argument(
        "--csv",
        type=str,
        default=r"save_traj_results\cnn_srp_realtime_real_rtk_6_1.csv",
        help="Localization CSV output path",
    )
    ap.add_argument("--pair_mode", choices=["all", "long_baseline"], default="long_baseline")
    ap.add_argument("--max_pairs", type=int, default=24, help="CNN-TDOA pairs per localization window; <=0 uses all")
    ap.add_argument("--max_loc_channels", type=int, default=8)
    ap.add_argument(
        "--localize_always",
        action="store_true",
        help="Run localization every loc_step_sec even when the UAV detector has not confirmed a target",
    )
    ap.add_argument("--no_timestamp", action="store_true", help="Append to the exact CSV path instead of adding a timestamp")
    args = ap.parse_args()

    cfg = build_config(args)
    app = RealTimeCNNsrpApp(cfg)
    app.run()


if __name__ == "__main__":
    main()


# Example:
# python cnn_srp_realtime_real_rtk_5_31.py
#
# Debug localization without waiting for the UAV detector:
# python cnn_srp_realtime_real_rtk_5_31.py --localize_always
