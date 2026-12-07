##最终的检测脚本，包含srp-phat与cnn-srp-phat算法

import argparse
import csv
import time
from copy import deepcopy
from datetime import datetime

import numpy as np

from cnn_srp_realtime_real_rtk_5_31 import build_config
from cnn_srp_realtime_real_rtk_optimized import (
    apply_realtime_optimized_profile,
    load_channel_delays,
    parse_channel_list,
)
from realtime_srp_refactor.dual_app import RealTimeDualSRPCNNSRPApp


DEFAULT_FIXED_OUTER_RING = "2,6,10,14,18,22,26,30"


def apply_channel_profile(cfg, fixed_channels_text, dynamic_channels, max_loc_channels):
    if dynamic_channels:
        cfg.loc_fixed_channels = None
        cfg.use_dynamic_loc_topk = True
        cfg.max_loc_channels = int(max_loc_channels)
    else:
        cfg.loc_fixed_channels = parse_channel_list(fixed_channels_text)
        cfg.use_dynamic_loc_topk = False
        cfg.max_loc_channels = len(cfg.loc_fixed_channels)
    cfg.min_good_channels = cfg.max_loc_channels
    cfg.loc_fixed_min_channels = cfg.max_loc_channels
    return cfg


class RawDualSRPCNNSRPApp(RealTimeDualSRPCNNSRPApp):
    """Log only the two independent localization methods: SRP-PHAT and CNN-SRP."""

    def _init_csv_file(self):
        self.csv_header = [
            "pc_time", "time_str", "audio_time_s", "sample_index", "audio_time_end_s", "sample_index_end",
            "det_confirmed", "loc_trigger_gap_s", "det_prob", "det_band_ratio", "det_rms",
            "det_pos_channels", "det_used_channels", "det_reason",
        ]
        fields = [
            "az_raw_deg", "el_raw_deg", "az_corr_deg", "el_corr_deg", "az_disp_deg",
            "az_smooth_deg", "el_smooth_deg", "az_used_deg", "el_used_deg",
            "confident", "reason", "best_score", "peak_ratio", "peak_margin",
            "num_good_ch", "good_channels", "search_mode", "cost_ms", "method",
        ]
        self.csv_header.extend([f"srp_{field}" for field in fields])
        self.csv_header.extend([f"cnn_{field}" for field in fields])
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(self.csv_header)
            print(f"[CSV] create raw dual file: {self.csv_path}", flush=True)
        else:
            print(f"[CSV] append to existing raw dual file: {self.csv_path}", flush=True)

    def _print_startup_banner(self):
        print("=" * 80, flush=True)
        print("RAW DUAL LOCALIZATION: SRP-PHAT AND CNN-SRP ONLY", flush=True)
        print("NO adaptive expanded fallback, NO output fusion, NO selected fallback columns", flush=True)
        print(f"CNN_PHAT_CURVE_FUSION = {self.cfg.tdoa_cnn_phat_fusion_enable}", flush=True)
        print(f"TDOA_MODEL = {self.cfg.tdoa_cnn_model_path}", flush=True)
        print(f"LOC_WIN_SEC = {self.cfg.loc_win_sec} | LOC_STEP_SEC = {self.cfg.loc_step_sec}", flush=True)
        print(f"MAX_LOC_CHANNELS = {self.cfg.max_loc_channels} | CNN_MAX_PAIRS = {self.cfg.tdoa_cnn_max_pairs}", flush=True)
        print(f"LOCATE_WITHOUT_DETECTOR = {self.cfg.locate_without_detector}", flush=True)
        print("=" * 80, flush=True)

    def locate_once_dual(self):
        loc_n = int(round(self.cfg.loc_win_sec * self.cfg.sample_rate))
        frame = self.ring.latest(loc_n)
        if frame.shape[1] < loc_n:
            return None
        return {
            "srp": self._locate_one(self.std_cfg, None, frame, "srp_phat"),
            "cnn": self._locate_one(self.cfg, self.tdoa_runtime, frame, "cnn_tdoa_srp"),
        }

    def save_dual_loc_to_csv(self, locs, det_confirmed, loc_trigger_gap_s):
        sample_index_end = int(self.parser.total_frames)
        audio_time_end_s = float(sample_index_end) / float(self.cfg.sample_rate)
        loc_n = int(round(self.cfg.loc_win_sec * self.cfg.sample_rate))
        sample_index_center = max(0, int(round(sample_index_end - 0.5 * loc_n)))
        audio_time_center_s = float(sample_index_center) / float(self.cfg.sample_rate)
        if self.stream_start_pc_time is not None and self.stream_start_total_frames is not None:
            pc_event_time = float(
                self.stream_start_pc_time
                + (sample_index_center - self.stream_start_total_frames) / float(self.cfg.sample_rate)
            )
        else:
            pc_event_time = time.time()

        det = self.last_det_result
        row = [
            pc_event_time,
            datetime.fromtimestamp(pc_event_time).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            audio_time_center_s,
            sample_index_center,
            audio_time_end_s,
            sample_index_end,
            int(bool(det_confirmed)),
            float(loc_trigger_gap_s),
            float(det.get("prob", 0.0)),
            float(det.get("band_ratio", 0.0)),
            float(det.get("rms", 0.0)),
            int(det.get("pos_channels", 0)),
            int(det.get("used_channels", 0)),
            str(det.get("reason", "")),
        ]
        row.extend(self._loc_csv_fields(locs["srp"]))
        row.extend(self._loc_csv_fields(locs["cnn"]))
        with self.csv_lock:
            with open(self.csv_path, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(row)

    def print_loc_dual(self, locs):
        srp = locs["srp"]
        cnn = locs["cnn"]
        sb = srp["bf"]
        cb = cnn["bf"]
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] RAW_DUAL_LOC | "
            f"SRP az={srp['az_used']:.2f}, el={srp['el_used']:.2f}, "
            f"conf={sb.get('confident', False)}, reason={sb.get('reason', '')}, "
            f"cost={srp['cost_ms']:.1f}ms | "
            f"CNN az={cnn['az_used']:.2f}, el={cnn['el_used']:.2f}, "
            f"conf={cb.get('confident', False)}, reason={cb.get('reason', '')}, "
            f"cost={cnn['cost_ms']:.1f}ms",
            flush=True,
        )


def build_runtime_cfg(args):
    std_cfg = apply_channel_profile(
        build_config(args),
        args.fixed_channels,
        args.dynamic_channels,
        args.max_loc_channels,
    )
    if args.channel_delays_json:
        std_cfg.channel_delay_samples = load_channel_delays(args.channel_delays_json)
    std_cfg.temporal_score_fusion_enable = bool(args.temporal_score_fusion)
    std_cfg.temporal_score_current_weight = float(args.temporal_score_current_weight)

    cfg = apply_realtime_optimized_profile(
        deepcopy(std_cfg),
        max_loc_channels=args.max_loc_channels,
        cnn_phat_fusion_weight=args.cnn_phat_fusion_weight,
        adaptive_cnn_phat_fusion=False,
        cnn_phat_fusion_min_weight=args.cnn_phat_fusion_min_weight,
        cnn_phat_fusion_max_weight=args.cnn_phat_fusion_max_weight,
        cnn_phat_confidence_low=args.cnn_phat_confidence_low,
        cnn_phat_confidence_high=args.cnn_phat_confidence_high,
    )
    apply_channel_profile(cfg, args.fixed_channels, args.dynamic_channels, args.max_loc_channels)
    cfg.tdoa_cnn_max_pairs = int(args.max_pairs)
    cfg.tdoa_cnn_phat_fusion_enable = bool(args.cnn_phat_fusion)
    cfg.temporal_score_fusion_enable = bool(args.temporal_score_fusion)
    cfg.temporal_score_current_weight = float(args.temporal_score_current_weight)
    cfg.dual_cnn_output_el_filter_enable = bool(args.cnn_output_el_filter)
    cfg.dual_cnn_output_el_filter_tau_sec = float(args.cnn_output_el_filter_tau_sec)
    cfg.dual_cnn_output_el_filter_max_rate_deg_per_sec = float(args.cnn_output_el_filter_max_rate_deg_per_sec)
    cfg.dual_cnn_output_el_filter_reset_gap_sec = float(args.cnn_output_el_filter_reset_gap_sec)
    cfg.dual_cnn_fallback_enable = False
    cfg.dual_output_fusion_enable = False
    cfg.dual_output_el_filter_enable = False
    cfg.csv_save_only_when_det_confirmed = not args.save_without_detection
    return cfg, std_cfg


def main():
    ap = argparse.ArgumentParser(
        description="Realtime raw comparison: SRP-PHAT and CNN-SRP only, without fused/selected outputs"
    )
    ap.add_argument("--dataset_dir", default=r"record_wav\real_rtk_absolute_dataset_6_8_2")
    ap.add_argument("--model_dir", default=r"record_wav\real_rtk_absolute_fixed_split_6_8_2")
    ap.add_argument("--csv", default=r"save_traj_results\dual_srp_phat_cnn_srp_raw_6_9_6.csv")
    ap.add_argument("--pair_mode", choices=["all", "long_baseline"], default="long_baseline")
    ap.add_argument("--max_pairs", type=int, default=28, help="CNN-TDOA pairs per window; <=0 uses all")
    ap.add_argument("--max_loc_channels", type=int, default=8)
    ap.add_argument("--channel_delays_json", default="")
    ap.add_argument("--fixed_channels", default=DEFAULT_FIXED_OUTER_RING)
    ap.add_argument("--dynamic_channels", action="store_true")
    ap.add_argument("--cnn_phat_fusion", action="store_true", help="Opt in to blending CNN TDOA curves with PHAT curves")
    ap.add_argument("--cnn_phat_fusion_weight", type=float, default=0.40)
    ap.add_argument("--cnn_phat_fusion_min_weight", type=float, default=0.80)
    ap.add_argument("--cnn_phat_fusion_max_weight", type=float, default=0.95)
    ap.add_argument("--cnn_phat_confidence_low", type=float, default=0.10)
    ap.add_argument("--cnn_phat_confidence_high", type=float, default=0.35)
    ap.add_argument("--temporal_score_fusion", action="store_true")
    ap.add_argument("--temporal_score_current_weight", type=float, default=0.65)
    ap.add_argument("--cnn_output_el_filter", action="store_true")
    ap.add_argument("--cnn_output_el_filter_tau_sec", type=float, default=1.2)
    ap.add_argument("--cnn_output_el_filter_max_rate_deg_per_sec", type=float, default=4.0)
    ap.add_argument("--cnn_output_el_filter_reset_gap_sec", type=float, default=8.0)
    ap.add_argument("--localize_always", action="store_true")
    ap.add_argument("--save_without_detection", action="store_true")
    ap.add_argument("--no_timestamp", action="store_true")
    args = ap.parse_args()

    cfg, std_cfg = build_runtime_cfg(args)
    app = RawDualSRPCNNSRPApp(cfg, std_cfg=std_cfg)
    app.run()


if __name__ == "__main__":
    main()


# Normal raw dual run:
# python two_srp_phat_real_rtk_6_9_raw.py
#
# Match the previous CNN-SRP-PHAT curve-fusion setting, but still without
# fused/selected output columns:
# python two_srp_phat_real_rtk_6_9_raw.py --cnn_phat_fusion
