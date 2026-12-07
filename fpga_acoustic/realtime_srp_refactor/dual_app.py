from __future__ import annotations

import csv
import threading
import time
import traceback
from collections import deque
from copy import deepcopy
from datetime import datetime

import numpy as np

from .app import RealTimeCNNsrpApp
from .config import RealtimeConfig
from .localizer import srp_localize_azel_realtime
from .utils import ang_diff_deg, circ_mean_deg, clamp_el_deg, display_angle_from_prev, weighted_mean_clamped, wrap_deg180


class MethodTrackState:
    def __init__(self, cfg: RealtimeConfig):
        self.cfg = cfg
        self.last_good_az = None
        self.last_good_el = None
        self.last_disp_az = None
        self.last_track_time = 0.0
        self.consecutive_loc_rejects = 0
        self.az_history = deque(maxlen=cfg.az_smooth_history)
        self.el_history = deque(maxlen=cfg.el_smooth_history)
        self.conf_history = deque(maxlen=max(cfg.az_smooth_history, cfg.el_smooth_history))
        self.score_cache = {}
        self.score_generation = 0
        self.output_last_el = None
        self.output_last_time = None

    def reset(self):
        self.last_good_az = None
        self.last_good_el = None
        self.last_disp_az = None
        self.last_track_time = 0.0
        self.consecutive_loc_rejects = 0
        self.az_history.clear()
        self.el_history.clear()
        self.conf_history.clear()
        self.score_cache.clear()
        self.score_generation = 0
        self.output_last_el = None
        self.output_last_time = None


def make_empty_loc(method_name: str, reason: str):
    return {
        "az_raw": np.nan,
        "el_raw": np.nan,
        "az": np.nan,
        "el": np.nan,
        "az_disp": np.nan,
        "az_smooth": np.nan,
        "el_smooth": np.nan,
        "az_used": np.nan,
        "el_used": np.nan,
        "bf": {
            "confident": False,
            "reason": reason,
            "best_score": 0.0,
            "peak_ratio": 0.0,
            "peak_margin": 0.0,
            "num_good_ch": 0,
            "good_channels": [],
            "search_mode": "",
            "method": method_name,
        },
        "cost_ms": 0.0,
    }


class RealTimeDualSRPCNNSRPApp(RealTimeCNNsrpApp):
    """Run strict SRP-PHAT and the RTK-trained CNN-TDOA-SRP on each localization frame."""

    def __init__(self, cfg: RealtimeConfig | None = None, std_cfg: RealtimeConfig | None = None):
        cfg = cfg or RealtimeConfig()
        self.std_cfg = deepcopy(std_cfg if std_cfg is not None else cfg)
        self.std_cfg.use_cnn_tdoa_srp = False
        self.std_cfg.use_multi_alpha_srp = False
        self.std_cfg.use_soft_phat = True
        self.std_cfg.soft_phat_alpha = 1.0
        self.method_states = {
            "srp_phat": MethodTrackState(self.std_cfg),
            "cnn_tdoa_srp": MethodTrackState(cfg),
        }
        self.fused_output_last_el = None
        self.fused_output_last_time = None
        super().__init__(cfg)
        if not self.tdoa_cnn_loaded:
            raise RuntimeError(
                "The RTK-trained CNN-TDOA model is required for dual comparison, "
                f"but it could not be loaded: {self.cfg.tdoa_cnn_model_path}"
            )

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
        self.csv_header.extend([f"fused_{field}" for field in fields])
        self.csv_header.extend(["fused_source", "fused_decision_reason"])
        self.csv_header.extend([f"selected_{field}" for field in fields])
        self.csv_header.extend(["selected_source", "selected_decision_reason"])
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(self.csv_header)
            print(f"[CSV] create file: {self.csv_path}", flush=True)
        else:
            print(f"[CSV] append to existing file: {self.csv_path}", flush=True)

    def _print_startup_banner(self):
        print("=" * 80, flush=True)
        print("DEBUG VERSION: DUAL_STRICT_SRP_PHAT_AND_REAL_RTK_CNN_TDOA_SRP", flush=True)
        print("STD METHOD = strict SRP-PHAT | alpha=1.0", flush=True)
        print(f"CNN METHOD = RTK-trained CNN-TDOA-SRP | loaded={self.tdoa_cnn_loaded}", flush=True)
        print(
            "CNN PROFILE = realtime-light"
            f" | boundary_guard={self.cfg.reject_el_search_boundary_enable}"
            f" | track_timeout={self.cfg.track_lost_timeout_sec:.1f}s"
            f" | phat_fusion={self.cfg.tdoa_cnn_phat_fusion_enable}"
            f" | adaptive_fusion={self.cfg.tdoa_cnn_phat_fusion_adaptive}"
            f" | fallback={self.cfg.dual_cnn_fallback_enable}",
            flush=True,
        )
        print(f"TDOA_MODEL = {self.cfg.tdoa_cnn_model_path}", flush=True)
        print(f"TDOA_FEATURE_NORMALIZATION = {self.cfg.tdoa_cnn_feature_normalization}", flush=True)
        print(f"LOC_RESAMPLE_BEFORE_FILTER = {self.cfg.loc_resample_before_filter}", flush=True)
        print(f"SRP_INTERPOLATE_LAG = {self.cfg.srp_interpolate_lag}", flush=True)
        print(f"LOC_WIN_SEC = {self.cfg.loc_win_sec} | LOC_STEP_SEC = {self.cfg.loc_step_sec}", flush=True)
        print(f"MAX_LOC_CHANNELS = {self.cfg.max_loc_channels} | CNN_MAX_PAIRS = {self.cfg.tdoa_cnn_max_pairs}", flush=True)
        print(
            "TEMPORAL_SCORE_FUSION = "
            f"srp={self.std_cfg.temporal_score_fusion_enable}"
            f" | cnn={self.cfg.temporal_score_fusion_enable}"
            f" | cnn_current_weight={self.cfg.temporal_score_current_weight:.2f}",
            flush=True,
        )
        print(
            "CNN_OUTPUT_EL_FILTER = "
            f"enabled={self.cfg.dual_cnn_output_el_filter_enable}"
            f" | tau={self.cfg.dual_cnn_output_el_filter_tau_sec:.2f}s"
            f" | max_rate={self.cfg.dual_cnn_output_el_filter_max_rate_deg_per_sec:.2f}deg/s"
            f" | reset_gap={self.cfg.dual_cnn_output_el_filter_reset_gap_sec:.2f}s",
            flush=True,
        )
        print(
            "CNN_FALLBACK = "
            f"require_confident={self.cfg.dual_cnn_fallback_require_confident}"
            f" | max_az_diff={self.cfg.dual_cnn_fallback_max_az_diff_deg:.1f}deg"
            f" | max_el_diff={self.cfg.dual_cnn_fallback_max_el_diff_deg:.1f}deg",
            flush=True,
        )
        print(
            "OUTPUT_FUSION = "
            f"enabled={self.cfg.dual_output_fusion_enable}"
            f" | require_confident={self.cfg.dual_output_fusion_require_confident}"
            f" | cnn_az_weight={self.cfg.dual_output_fusion_cnn_az_weight:.2f}"
            f" | cnn_el_weight={self.cfg.dual_output_fusion_cnn_el_weight:.2f}"
            f" | max_az_diff={self.cfg.dual_output_fusion_max_az_diff_deg:.1f}deg"
            f" | max_el_diff={self.cfg.dual_output_fusion_max_el_diff_deg:.1f}deg",
            flush=True,
        )
        print(
            "OUTPUT_EL_FILTER = "
            f"enabled={self.cfg.dual_output_el_filter_enable}"
            f" | tau={self.cfg.dual_output_el_filter_tau_sec:.2f}s"
            f" | max_rate={self.cfg.dual_output_el_filter_max_rate_deg_per_sec:.2f}deg/s"
            f" | reset_gap={self.cfg.dual_output_el_filter_reset_gap_sec:.2f}s",
            flush=True,
        )
        print(f"LOCATE_WITHOUT_DETECTOR = {self.cfg.locate_without_detector}", flush=True)
        print("=" * 80, flush=True)

    def update_startup_profile(self):
        was_ready = self.startup_profile_done
        super().update_startup_profile()
        if not was_ready and self.startup_profile_done:
            for state in self.method_states.values():
                state.reset()
            self.fused_output_last_el = None
            self.fused_output_last_time = None

    def _is_loc_result_acceptable(self, cfg, state, bf, az_new, el_new):
        peak_ratio = float(bf.get("peak_ratio", 0.0))
        peak_margin = float(bf.get("peak_margin", 0.0))
        best_score = float(bf.get("best_score", 0.0))
        conf_ok = (
            best_score >= cfg.loc_accept_score
            and peak_ratio >= cfg.loc_accept_peak_ratio
            and peak_margin >= cfg.loc_accept_peak_margin
        )
        if not conf_ok:
            return False, "low_conf"
        if cfg.reject_el_search_boundary_enable and bf.get("el_boundary_hit", False):
            return False, "el_search_boundary"
        if state.last_good_az is None or state.last_good_el is None:
            return True, "ok_first"
        az_jump = abs(ang_diff_deg(az_new, state.last_good_az))
        el_jump = abs(float(el_new) - float(state.last_good_el))
        high_conf = peak_ratio >= 1.04 and peak_margin >= 0.020
        az_limit = cfg.az_jump_reject_highconf_deg if high_conf else cfg.az_jump_reject_deg
        el_limit = cfg.el_jump_reject_highconf_deg if high_conf else cfg.el_jump_reject_deg
        if az_jump > az_limit:
            return False, f"az_jump={az_jump:.1f}"
        if el_jump > el_limit:
            return False, f"el_jump={el_jump:.1f}"
        return True, "ok"

    def _finalize_one_loc(self, cfg, state, method_name, result, bf, cost_ms):
        if result is None:
            return make_empty_loc(method_name, bf.get("reason", "no_result"))

        az_raw, el_raw = result
        az_raw = wrap_deg180(az_raw)
        el_raw = clamp_el_deg(el_raw)
        az_corr = self.correct_azimuth(az_raw)
        el_corr = self.correct_elevation(el_raw)
        accept, accept_reason = self._is_loc_result_acceptable(cfg, state, bf, az_corr, el_corr)
        az_used = az_corr
        el_used = el_corr

        if accept:
            state.last_good_az = az_corr
            state.last_good_el = el_corr
            state.last_track_time = time.time()
            state.consecutive_loc_rejects = 0
            state.az_history.append(az_corr)
            state.el_history.append(el_corr)
            state.conf_history.append(max(float(bf.get("best_score", 1e-6)), 1e-6))
            bf["reason"] = "ok_accept"
            bf["confident"] = True
        else:
            state.consecutive_loc_rejects += 1
            bf["reason"] = f"reject_{accept_reason}"
            bf["confident"] = False
            if state.last_good_az is not None and state.last_good_el is not None:
                az_used = wrap_deg180(
                    state.last_good_az + cfg.lowconf_follow_gain_az * ang_diff_deg(az_corr, state.last_good_az)
                )
                el_used = float(np.clip(
                    state.last_good_el + cfg.lowconf_follow_gain_el * (el_corr - state.last_good_el),
                    0.0,
                    90.0,
                ))

        if state.az_history:
            n_az = min(len(state.az_history), len(state.conf_history))
            az_smooth = circ_mean_deg(list(state.az_history)[-n_az:], weights=list(state.conf_history)[-n_az:])
        else:
            az_smooth = az_used
        if state.el_history:
            n_el = min(len(state.el_history), len(state.conf_history))
            el_smooth = weighted_mean_clamped(
                list(state.el_history)[-n_el:],
                weights=list(state.conf_history)[-n_el:],
                lo=0.0,
                hi=90.0,
            )
        else:
            el_smooth = el_used

        az_disp = display_angle_from_prev(az_used, state.last_disp_az, unwrap_enable=cfg.display_unwrap_enable)
        state.last_disp_az = az_disp
        loc = {
            "az_raw": float(az_raw),
            "el_raw": float(el_raw),
            "az": float(az_corr),
            "el": float(el_corr),
            "az_disp": float(az_disp),
            "az_smooth": float(az_smooth),
            "el_smooth": float(el_smooth),
            "az_used": float(az_used),
            "el_used": float(el_used),
            "bf": bf,
            "cost_ms": float(cost_ms),
        }
        if method_name == "cnn_tdoa_srp":
            loc = self._stabilize_cnn_output_el(loc, state)
        return loc

    def _stabilize_cnn_output_el(self, loc, state):
        if not self.cfg.dual_cnn_output_el_filter_enable:
            return loc

        candidate_el = float(loc.get("el_used", np.nan))
        if not np.isfinite(candidate_el):
            return loc

        now = time.time()
        last_el = state.output_last_el
        last_time = state.output_last_time
        gap_sec = np.inf if last_time is None else now - last_time
        reset_gap_sec = max(float(self.cfg.dual_cnn_output_el_filter_reset_gap_sec), 0.0)
        if last_el is None or not np.isfinite(last_el) or gap_sec <= 0.0 or gap_sec > reset_gap_sec:
            filtered_el = candidate_el
        else:
            max_rate = max(float(self.cfg.dual_cnn_output_el_filter_max_rate_deg_per_sec), 0.0)
            max_delta = max_rate * gap_sec
            limited_el = float(last_el + np.clip(candidate_el - last_el, -max_delta, max_delta))
            tau_sec = max(float(self.cfg.dual_cnn_output_el_filter_tau_sec), self.cfg.gcc_eps)
            alpha = float(1.0 - np.exp(-gap_sec / tau_sec))
            filtered_el = float(last_el + alpha * (limited_el - last_el))

        loc = deepcopy(loc)
        loc["el_smooth"] = filtered_el
        loc["el_used"] = filtered_el
        state.output_last_el = filtered_el
        state.output_last_time = now
        return loc

    def _locate_one(self, cfg, runtime, frame, method_name):
        state = self.method_states[method_name]
        now = time.time()
        use_track = (
            cfg.track_enable
            and state.last_good_az is not None
            and state.last_good_el is not None
            and now - state.last_track_time <= cfg.track_lost_timeout_sec
        )
        force_global = state.consecutive_loc_rejects >= cfg.hemisphere_lock_force_global_after_rejects
        t0 = time.perf_counter()
        try:
            result, bf = srp_localize_azel_realtime(
                cfg,
                runtime,
                frame,
                cfg.sample_rate,
                self.mic_pos_xyz,
                fixed_good_mask=self.fixed_good_mask,
                track_center_az=state.last_good_az,
                track_center_el=state.last_good_el,
                track_mode=use_track,
                prev_good_az=state.last_good_az,
                prev_good_el=state.last_good_el,
                force_global_reacquire=force_global,
                temporal_score_cache=state.score_cache,
                temporal_score_generation=state.score_generation,
            )
            state.score_generation += 1
            return self._finalize_one_loc(cfg, state, method_name, result, bf, (time.perf_counter() - t0) * 1000.0)
        except Exception as exc:
            traceback.print_exc()
            return make_empty_loc(method_name, f"error:{type(exc).__name__}:{exc}")

    def locate_once_dual(self):
        loc_n = int(round(self.cfg.loc_win_sec * self.cfg.sample_rate))
        frame = self.ring.latest(loc_n)
        if frame.shape[1] < loc_n:
            return None
        locs = {
            "srp": self._locate_one(self.std_cfg, None, frame, "srp_phat"),
            "cnn": self._locate_one(self.cfg, self.tdoa_runtime, frame, "cnn_tdoa_srp"),
        }
        locs["fused"], locs["fused_source"], locs["fused_reason"] = self._fuse_output_loc(
            locs["srp"], locs["cnn"]
        )
        locs["fused"] = self._stabilize_fused_output_loc(locs["fused"])
        locs["selected"], locs["selected_source"], locs["selected_reason"] = self._select_output_loc(
            locs["srp"], locs["cnn"]
        )
        return locs

    def _stabilize_fused_output_loc(self, fused):
        if not self.cfg.dual_output_el_filter_enable:
            return fused

        candidate_el = float(fused.get("el_used", np.nan))
        if not np.isfinite(candidate_el):
            return fused

        now = time.time()
        last_el = self.fused_output_last_el
        last_time = self.fused_output_last_time
        gap_sec = np.inf if last_time is None else now - last_time
        reset_gap_sec = max(float(self.cfg.dual_output_el_filter_reset_gap_sec), 0.0)
        if last_el is None or not np.isfinite(last_el) or gap_sec <= 0.0 or gap_sec > reset_gap_sec:
            filtered_el = candidate_el
        else:
            max_rate = max(float(self.cfg.dual_output_el_filter_max_rate_deg_per_sec), 0.0)
            max_delta = max_rate * gap_sec
            limited_el = float(last_el + np.clip(candidate_el - last_el, -max_delta, max_delta))
            tau_sec = max(float(self.cfg.dual_output_el_filter_tau_sec), self.cfg.gcc_eps)
            alpha = float(1.0 - np.exp(-gap_sec / tau_sec))
            filtered_el = float(last_el + alpha * (limited_el - last_el))

        fused = deepcopy(fused)
        fused["el_smooth"] = filtered_el
        fused["el_used"] = filtered_el
        self.fused_output_last_el = filtered_el
        self.fused_output_last_time = now
        return fused

    def _fuse_output_loc(self, srp, cnn):
        if not self.cfg.dual_output_fusion_enable:
            return deepcopy(cnn), "cnn", "output_fusion_disabled"

        srp_ok = bool(srp["bf"].get("confident", False))
        cnn_ok = bool(cnn["bf"].get("confident", False))
        srp_finite = np.isfinite(float(srp.get("az_used", np.nan))) and np.isfinite(float(srp.get("el_used", np.nan)))
        cnn_finite = np.isfinite(float(cnn.get("az_used", np.nan))) and np.isfinite(float(cnn.get("el_used", np.nan)))

        if not cnn_finite:
            return deepcopy(srp), "srp_fallback", "cnn_nonfinite"
        if not srp_finite:
            return deepcopy(cnn), "cnn", "srp_nonfinite"
        if self.cfg.dual_output_fusion_require_confident and not cnn_ok:
            return deepcopy(srp), "srp_fallback", f"cnn_{cnn['bf'].get('reason', 'not_confident')}"
        if cnn_ok and not srp_ok:
            return deepcopy(cnn), "cnn", "srp_not_confident"

        az_diff = abs(ang_diff_deg(cnn["az_used"], srp["az_used"]))
        el_diff = abs(float(cnn["el_used"]) - float(srp["el_used"]))
        if az_diff > float(self.cfg.dual_output_fusion_max_az_diff_deg):
            return deepcopy(srp), "srp_fallback", f"az_disagree={az_diff:.1f}"
        if el_diff > float(self.cfg.dual_output_fusion_max_el_diff_deg):
            return deepcopy(srp), "srp_fallback", f"el_disagree={el_diff:.1f}"

        az_weight = float(np.clip(self.cfg.dual_output_fusion_cnn_az_weight, 0.0, 1.0))
        el_weight = float(np.clip(self.cfg.dual_output_fusion_cnn_el_weight, 0.0, 1.0))
        fused = deepcopy(cnn)
        for field in ("az_raw", "az", "az_disp", "az_smooth", "az_used"):
            fused[field] = float(srp[field] + az_weight * ang_diff_deg(cnn[field], srp[field]))
        for field in ("el_raw", "el", "el_smooth", "el_used"):
            fused[field] = float(srp[field] + el_weight * (cnn[field] - srp[field]))
        fused["bf"]["method"] = "cnn_srp_output_fusion"
        fused["bf"]["reason"] = "ok_fused"
        fused["bf"]["confident"] = bool(srp_ok and cnn_ok)
        fused["cost_ms"] = float(srp.get("cost_ms", 0.0)) + float(cnn.get("cost_ms", 0.0))
        return fused, "cnn_srp_fusion", f"weights=az:{az_weight:.2f},el:{el_weight:.2f}"

    def _select_output_loc(self, srp, cnn):
        if not self.cfg.dual_cnn_fallback_enable:
            return deepcopy(cnn), "cnn", "fallback_disabled"

        srp_ok = bool(srp["bf"].get("confident", False))
        cnn_ok = bool(cnn["bf"].get("confident", False))
        srp_finite = np.isfinite(float(srp.get("az_used", np.nan))) and np.isfinite(float(srp.get("el_used", np.nan)))
        cnn_finite = np.isfinite(float(cnn.get("az_used", np.nan))) and np.isfinite(float(cnn.get("el_used", np.nan)))

        if not cnn_finite:
            return deepcopy(srp), "srp_fallback", "cnn_nonfinite"
        if not srp_finite:
            return deepcopy(cnn), "cnn", "srp_nonfinite"
        if self.cfg.dual_cnn_fallback_require_confident and not cnn_ok:
            return deepcopy(srp), "srp_fallback", f"cnn_{cnn['bf'].get('reason', 'not_confident')}"
        if cnn_ok and not srp_ok:
            return deepcopy(cnn), "cnn", "srp_not_confident"

        az_diff = abs(ang_diff_deg(cnn["az_used"], srp["az_used"]))
        el_diff = abs(float(cnn["el_used"]) - float(srp["el_used"]))
        if az_diff > float(self.cfg.dual_cnn_fallback_max_az_diff_deg):
            return deepcopy(srp), "srp_fallback", f"az_disagree={az_diff:.1f}"
        if el_diff > float(self.cfg.dual_cnn_fallback_max_el_diff_deg):
            return deepcopy(srp), "srp_fallback", f"el_disagree={el_diff:.1f}"
        return deepcopy(cnn), "cnn", "cnn_agrees_with_srp"

    @staticmethod
    def _loc_csv_fields(loc):
        bf = loc["bf"]
        return [
            float(loc.get("az_raw", np.nan)), float(loc.get("el_raw", np.nan)),
            float(loc.get("az", np.nan)), float(loc.get("el", np.nan)),
            float(loc.get("az_disp", np.nan)), float(loc.get("az_smooth", np.nan)),
            float(loc.get("el_smooth", np.nan)), float(loc.get("az_used", np.nan)),
            float(loc.get("el_used", np.nan)), int(bool(bf.get("confident", False))),
            str(bf.get("reason", "")), float(bf.get("best_score", 0.0)),
            float(bf.get("peak_ratio", 0.0)), float(bf.get("peak_margin", 0.0)),
            int(bf.get("num_good_ch", 0)), " ".join(map(str, bf.get("good_channels", []))),
            str(bf.get("search_mode", "")), float(loc.get("cost_ms", 0.0)),
            str(bf.get("method", "")),
        ]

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
        row.extend(self._loc_csv_fields(locs["fused"]))
        row.extend([str(locs["fused_source"]), str(locs["fused_reason"])])
        row.extend(self._loc_csv_fields(locs["selected"]))
        row.extend([str(locs["selected_source"]), str(locs["selected_reason"])])
        with self.csv_lock:
            with open(self.csv_path, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(row)

    def print_loc_dual(self, locs):
        srp = locs["srp"]
        cnn = locs["cnn"]
        fused = locs["fused"]
        selected = locs["selected"]
        sb = srp["bf"]
        cb = cnn["bf"]
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] DUAL_LOC | "
            f"SRP az={srp['az_used']:.2f}, el={srp['el_used']:.2f}, conf={sb.get('confident', False)}, "
            f"reason={sb.get('reason', '')}, cost={srp['cost_ms']:.1f}ms | "
            f"CNN az={cnn['az_used']:.2f}, el={cnn['el_used']:.2f}, conf={cb.get('confident', False)}, "
            f"reason={cb.get('reason', '')}, cost={cnn['cost_ms']:.1f}ms | "
            f"FUSED={locs['fused_source']} az={fused['az_used']:.2f}, el={fused['el_used']:.2f}, "
            f"reason={locs['fused_reason']} | "
            f"SELECTED={locs['selected_source']} az={selected['az_used']:.2f}, el={selected['el_used']:.2f}, "
            f"reason={locs['selected_reason']}",
            flush=True,
        )

    def process_once(self):
        now = time.time()
        if now - self.last_loop_heartbeat_time > 1.0:
            print("[PROC] processing loop alive", flush=True)
            self.last_loop_heartbeat_time = now

        self.update_startup_profile()
        if not self.startup_profile_done:
            return

        det_interval = self.cfg.det_step_sec_when_confirmed if self.detection_confirmed() else self.cfg.det_step_sec
        if now - self.last_det_time >= det_interval:
            det = self.classify_window()
            self.det_history.append(det)
            self.last_det_result = det
            self.last_det_time = now
            self.print_det(det)

        det_confirmed = self.detection_confirmed()
        loc_trigger_gap_s = now - self.last_loc_time
        loc_allowed = self.cfg.locate_without_detector or det_confirmed
        if self.cfg.debug_locate_without_strict_det:
            loc_allowed = (
                self.cfg.locate_without_detector
                or det_confirmed
                or ((now - self.last_positive_time) <= self.cfg.loc_keep_after_det_sec)
            )

        if loc_allowed and loc_trigger_gap_s >= self.cfg.loc_step_sec:
            locs = self.locate_once_dual()
            self.last_loc_time = now
            if locs is not None:
                self.print_loc_dual(locs)
                if (not self.cfg.csv_save_only_when_det_confirmed) or det_confirmed:
                    srp_conf = bool(locs["srp"]["bf"].get("confident", False))
                    cnn_conf = bool(locs["cnn"]["bf"].get("confident", False))
                    if (not self.cfg.csv_save_only_confident_loc) or srp_conf or cnn_conf:
                        self.save_dual_loc_to_csv(locs, det_confirmed, loc_trigger_gap_s)

    def run(self):
        reader = threading.Thread(target=self.ftdi_reader_loop, daemon=True)
        processor = threading.Thread(target=self.processing_loop, daemon=True)
        reader.start()
        processor.start()
        print("Dual strict SRP-PHAT + RTK-trained CNN-TDOA-SRP comparison is running.", flush=True)
        print(f"CSV log: {self.csv_path}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping...", flush=True)
            self.running = False
            reader.join(timeout=1.0)
            processor.join(timeout=1.0)
            print("Stopped.", flush=True)
