from __future__ import annotations

import csv
import queue
import sys
import threading
import time
import traceback
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import RealtimeConfig
from .detector import UAVClassifier, build_startup_fixed_mask, classify_window_with_fusion
from .geometry import build_mic_positions_xyz, describe_channel_map
from .io_ftdi import Framed32Parser, RingBuffer2D, open_ftdi
from .localizer import TDOACNNRuntime, srp_localize_azel_realtime
from .utils import (
    ang_diff_deg,
    circ_mean_deg,
    clamp_el_deg,
    display_angle_from_prev,
    weighted_mean_clamped,
    wrap_deg180,
)


class RawAudioRecorder:
    """Asynchronously save the exact parsed FTDI samples as 32-channel PCM16."""

    def __init__(self, wav_path, time_csv_path, sample_rate, channels, queue_blocks=128):
        self.wav_path = Path(wav_path)
        self.time_csv_path = Path(time_csv_path)
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.queue = queue.Queue(maxsize=max(8, int(queue_blocks)))
        self.written_frames = 0
        self.latest_sample_end = 0
        self.gap_frames = 0
        self.dropped_blocks = 0
        self.error = None
        self._thread = threading.Thread(
            target=self._writer_loop, name="raw-audio-writer", daemon=True
        )
        self._thread.start()

    def submit(
        self, x, sample_start, sample_end, pc_time_start, pc_time_end, bad_jumps,
        receive_wall_ns=None, receive_monotonic_ns=None, ftdi_queued_bytes=None,
    ):
        # Parser output is channel x sample float32 containing exact int16 values.
        block = np.asarray(x.T, dtype="<i2").copy()
        item = (
            block,
            int(sample_start),
            int(sample_end),
            float(pc_time_start),
            float(pc_time_end),
            int(bad_jumps),
            int(receive_wall_ns) if receive_wall_ns is not None else None,
            int(receive_monotonic_ns) if receive_monotonic_ns is not None else None,
            int(ftdi_queued_bytes) if ftdi_queued_bytes is not None else None,
        )
        self.latest_sample_end = max(self.latest_sample_end, int(sample_end))
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            # Do not stall the FTDI reader. The next accepted block will expose
            # the sample-index gap and the writer will preserve it with zeros.
            self.dropped_blocks += 1
            print(
                "[WARN] raw-audio writer queue full; one block will be zero-filled",
                flush=True,
            )

    def _writer_loop(self):
        self.wav_path.parent.mkdir(parents=True, exist_ok=True)
        self.time_csv_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with wave.open(str(self.wav_path), "wb") as wav_f, self.time_csv_path.open(
                "w", newline="", encoding="utf-8-sig"
            ) as csv_f:
                wav_f.setnchannels(self.channels)
                wav_f.setsampwidth(2)
                wav_f.setframerate(self.sample_rate)
                writer = csv.writer(csv_f)
                writer.writerow(
                    [
                        "chunk_id", "kind", "pc_time_start", "pc_time_end",
                        "time_str_start", "sample_start", "sample_end",
                        "num_samples", "sample_rate", "counter_jumps_total",
                        "block_receive_wall_ns", "block_receive_monotonic_ns",
                        "inferred_audio_end_to_receive_ms", "ftdi_queued_bytes",
                    ]
                )
                chunk_id = 0
                while True:
                    item = self.queue.get()
                    if item is None:
                        if self.latest_sample_end > self.written_frames:
                            gap = self.latest_sample_end - self.written_frames
                            wav_f.writeframesraw(
                                np.zeros((gap, self.channels), dtype="<i2").tobytes()
                            )
                            writer.writerow(
                                [
                                    chunk_id, "zero_fill_tail", "", "", "",
                                    self.written_frames, self.latest_sample_end, gap,
                                    self.sample_rate, "", "", "", "", "",
                                ]
                            )
                            self.gap_frames += gap
                            self.written_frames = self.latest_sample_end
                        break
                    (
                        block, sample_start, sample_end, pc_start, pc_end, bad_jumps,
                        receive_wall_ns, receive_monotonic_ns, ftdi_queued_bytes,
                    ) = item
                    if sample_start > self.written_frames:
                        gap = sample_start - self.written_frames
                        wav_f.writeframesraw(
                            np.zeros((gap, self.channels), dtype="<i2").tobytes()
                        )
                        writer.writerow(
                            [
                                chunk_id, "zero_fill_gap", "", "", "",
                                self.written_frames, sample_start, gap,
                                self.sample_rate, bad_jumps, "", "", "", "",
                            ]
                        )
                        chunk_id += 1
                        self.gap_frames += gap
                        self.written_frames = sample_start
                    if sample_start < self.written_frames:
                        skip = self.written_frames - sample_start
                        block = block[skip:, :]
                        sample_start += skip
                    if block.shape[0] == 0:
                        continue
                    wav_f.writeframesraw(block.tobytes(order="C"))
                    actual_end = sample_start + int(block.shape[0])
                    writer.writerow(
                        [
                            chunk_id,
                            "audio",
                            f"{pc_start:.9f}",
                            f"{pc_end:.9f}",
                            datetime.fromtimestamp(pc_start).strftime(
                                "%Y-%m-%d %H:%M:%S.%f"
                            )[:-3],
                            sample_start,
                            actual_end,
                            int(block.shape[0]),
                            self.sample_rate,
                            bad_jumps,
                            receive_wall_ns if receive_wall_ns is not None else "",
                            receive_monotonic_ns if receive_monotonic_ns is not None else "",
                            (
                                f"{(receive_wall_ns / 1e6 - pc_end * 1e3):.3f}"
                                if receive_wall_ns is not None else ""
                            ),
                            ftdi_queued_bytes if ftdi_queued_bytes is not None else "",
                        ]
                    )
                    csv_f.flush()
                    chunk_id += 1
                    self.written_frames = actual_end
        except Exception as exc:
            self.error = repr(exc)
            print(f"[ERROR] raw-audio writer failed: {exc!r}", flush=True)

    def close(self):
        try:
            self.queue.put(None, timeout=5.0)
        except queue.Full:
            self.error = self.error or "raw-audio queue did not drain during shutdown"
            return
        self._thread.join(timeout=15.0)
        if self._thread.is_alive():
            self.error = self.error or "raw-audio writer did not stop"
        print(
            f"[AUDIO] saved {self.written_frames} frames, "
            f"zero_fill={self.gap_frames}, dropped_blocks={self.dropped_blocks} "
            f"-> {self.wav_path}",
            flush=True,
        )


class RealTimeCNNsrpApp:
    def __init__(self, cfg: RealtimeConfig | None = None):
        self.cfg = cfg or RealtimeConfig()
        self.parser = Framed32Parser(self.cfg.num_channels)
        self.ring = RingBuffer2D(self.cfg.num_channels, int(self.cfg.buffer_seconds * self.cfg.sample_rate))
        self.running = True
        self.ftdi_error = None
        self.stream_start_pc_time = None
        self.stream_start_total_frames = None
        self.last_stat_time = 0.0
        self.last_det_time = 0.0
        self.last_loc_time = 0.0
        self.last_det_print_time = 0.0
        self.last_positive_time = 0.0
        self.last_track_time = 0.0
        self.last_profile_time = 0.0
        self.last_loop_heartbeat_time = 0.0
        self.consecutive_loc_rejects = 0
        self.det_history = deque(maxlen=self.cfg.det_history_len)
        self.az_history = deque(maxlen=self.cfg.az_smooth_history)
        self.el_history = deque(maxlen=self.cfg.el_smooth_history)
        self.conf_history = deque(maxlen=max(self.cfg.az_smooth_history, self.cfg.el_smooth_history))
        self.mic_pos_xyz = build_mic_positions_xyz(self.cfg)
        self.fixed_good_mask = None
        self.startup_profile_done = False
        self.startup_rms_profiles = []
        self.last_good_az = None
        self.last_good_el = None
        self.last_good_range_m = None
        self.last_disp_az = None
        self.loc_score_cache = {}
        self.loc_score_generation = 0

        self.classifier = self._load_classifier()
        self.tdoa_runtime = TDOACNNRuntime()
        self.tdoa_cnn_loaded = self.tdoa_runtime.load(self.cfg)
        self.last_det_result = {
            "ok": False, "reason": "init", "prob": 0.0, "band_ratio": 0.0,
            "peakiness_db": 0.0, "rms": 0.0, "fusion_score": 0.0,
            "pos_channels": 0, "used_channels": 0, "det_mode": "init",
        }

        self.csv_header = [
            "pc_time", "time_str", "audio_time_s", "sample_index", "audio_time_end_s", "sample_index_end",
            "az_raw_deg", "el_raw_deg", "az_corr_deg", "el_corr_deg", "az_disp_deg",
            "az_smooth_deg", "el_smooth_deg", "az_used_deg", "el_used_deg",
            "confident", "reason", "best_score", "peak_ratio", "peak_margin",
            "num_good_ch", "good_channels", "search_mode", "estimated_range_m",
            "det_confirmed", "loc_trigger_gap_s", "cost_ms", "result_pc_time",
        ]
        self.csv_path = self._build_csv_path()
        self.csv_lock = threading.Lock()
        self._init_csv_file()
        self.detection_csv_path = (
            Path(self.cfg.detection_csv_save_path)
            if self.cfg.detection_csv_save_path
            else None
        )
        self.detection_csv_header = [
            "pc_time", "time_str", "audio_time_s", "sample_index",
            "audio_time_end_s", "sample_index_end", "state", "det_confirmed",
            "prob", "band_ratio", "peakiness_db", "rms", "fusion_score",
            "pos_channels", "used_channels", "vote_positive", "vote_window",
            "det_mode", "reason", "result_pc_time",
        ]
        if self.detection_csv_path is not None:
            self.detection_csv_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.detection_csv_path.exists():
                with self.detection_csv_path.open(
                    "w", newline="", encoding="utf-8-sig"
                ) as f:
                    csv.writer(f).writerow(self.detection_csv_header)
            print(f"[CSV] detector file: {self.detection_csv_path}", flush=True)
        self.raw_audio_recorder = None
        if self.cfg.raw_audio_save_path:
            raw_path = Path(self.cfg.raw_audio_save_path)
            time_path = (
                Path(self.cfg.raw_audio_time_csv_path)
                if self.cfg.raw_audio_time_csv_path
                else raw_path.with_name(f"{raw_path.stem}_time.csv")
            )
            self.raw_audio_recorder = RawAudioRecorder(
                raw_path,
                time_path,
                self.cfg.sample_rate,
                self.cfg.num_channels,
                self.cfg.raw_audio_queue_blocks,
            )
            print(
                f"[AUDIO] recording raw {self.cfg.num_channels}ch "
                f"PCM16/{self.cfg.sample_rate}Hz -> {raw_path}",
                flush=True,
            )
        self._print_startup_banner()

    def _load_classifier(self):
        model_path = Path(self.cfg.model_path)
        npz_path = Path(self.cfg.npz_path)
        if model_path.exists() and npz_path.exists():
            return UAVClassifier(self.cfg)
        print(
            f"[WARN] classifier disabled: model exists={model_path.exists()}, npz exists={npz_path.exists()}",
            flush=True,
        )
        return None

    def _build_csv_path(self):
        base = Path(self.cfg.csv_save_path)
        if not self.cfg.csv_append_timestamp_to_name:
            return base
        return base.with_name(f"{base.stem}_{time.strftime('%Y%m%d_%H%M%S')}{base.suffix}")

    def _init_csv_file(self):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(self.csv_header)
            print(f"[CSV] create file: {self.csv_path}", flush=True)
        else:
            print(f"[CSV] append to existing file: {self.csv_path}", flush=True)

    def _print_startup_banner(self):
        print("=" * 80, flush=True)
        print("DEBUG VERSION: UAV_CNN_TDOA_SRP_REALTIME_REFACTORED", flush=True)
        print(f"BF_PROC_FS = {self.cfg.bf_proc_fs}", flush=True)
        print(f"LOC_WIN_SEC = {self.cfg.loc_win_sec}", flush=True)
        print(f"USE_CNN_TDOA_SRP = {self.cfg.use_cnn_tdoa_srp} | loaded = {self.tdoa_cnn_loaded}", flush=True)
        print(f"TDOA_FEATURE_NORMALIZATION = {self.cfg.tdoa_cnn_feature_normalization}", flush=True)
        print(f"LOC_RESAMPLE_BEFORE_FILTER = {self.cfg.loc_resample_before_filter}", flush=True)
        print(f"SRP_INTERPOLATE_LAG = {self.cfg.srp_interpolate_lag}", flush=True)
        print(f"LOCATE_WITHOUT_DETECTOR = {self.cfg.locate_without_detector}", flush=True)
        print(f"TDOA_MODEL = {self.cfg.tdoa_cnn_model_path}", flush=True)
        print(f"USE_DYNAMIC_LOC_TOPK = {self.cfg.use_dynamic_loc_topk} | MAX_LOC_CHANNELS = {self.cfg.max_loc_channels}", flush=True)
        print(f"LOC_FIXED_CHANNELS = {self.cfg.loc_fixed_channels}", flush=True)
        print(
            f"NEARFIELD = {self.cfg.nearfield_enable} | "
            f"RANGE = {self.cfg.nearfield_range_min_m:.1f}..{self.cfg.nearfield_range_max_m:.1f} m | "
            f"TEMPORAL_SCORE_FUSION = {self.cfg.temporal_score_fusion_enable}",
            flush=True,
        )
        print("[ARRAY] raw->logical channel map:", flush=True)
        for row in describe_channel_map(self.cfg, self.mic_pos_xyz):
            print(
                f"  raw {row['raw_ch']:02d} -> logical {row['logical_ch']:02d} "
                f"(spoke={row['spoke']}, radius_idx={row['radius_idx']}) "
                f"pos=({row['x']:.4f},{row['y']:.4f},{row['z']:.4f})",
                flush=True,
            )
        print("=" * 80, flush=True)

    def correct_azimuth(self, az_raw):
        az = float(az_raw)
        if self.cfg.az_flip_sign:
            az = -az
        return wrap_deg180(az + self.cfg.az_offset_deg)

    def correct_elevation(self, el_raw):
        el = float(el_raw)
        if self.cfg.el_flip_sign:
            el = -el
        return clamp_el_deg(el + self.cfg.el_offset_deg)

    def is_loc_result_acceptable(self, bf, az_new, el_new):
        peak_ratio = float(bf.get("peak_ratio", 0.0))
        peak_margin = float(bf.get("peak_margin", 0.0))
        best_score = float(bf.get("best_score", 0.0))
        conf_ok = (
            best_score >= self.cfg.loc_accept_score
            and peak_ratio >= self.cfg.loc_accept_peak_ratio
            and peak_margin >= self.cfg.loc_accept_peak_margin
        )
        if not conf_ok:
            return False, "low_conf"
        if self.cfg.reject_el_search_boundary_enable and bf.get("el_boundary_hit", False):
            return False, "el_search_boundary"
        if self.last_good_az is None or self.last_good_el is None:
            return True, "ok_first"
        az_jump = abs(ang_diff_deg(az_new, self.last_good_az))
        el_jump = abs(float(el_new) - float(self.last_good_el))
        high_conf = peak_ratio >= 1.04 and peak_margin >= 0.020
        az_lim = self.cfg.az_jump_reject_highconf_deg if high_conf else self.cfg.az_jump_reject_deg
        el_lim = self.cfg.el_jump_reject_highconf_deg if high_conf else self.cfg.el_jump_reject_deg
        if az_jump > az_lim:
            return False, f"az_jump={az_jump:.1f}"
        if el_jump > el_lim:
            return False, f"el_jump={el_jump:.1f}"
        return True, "ok"

    def save_loc_to_csv(self, loc, det_confirmed, loc_trigger_gap_s):
        bf = loc["bf"]
        sample_index_end = int(loc["sample_index_end"])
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

        row = [
            pc_event_time,
            datetime.fromtimestamp(pc_event_time).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            audio_time_center_s,
            sample_index_center,
            audio_time_end_s,
            sample_index_end,
            float(loc["az_raw"]),
            float(loc["el_raw"]),
            float(loc["az"]),
            float(loc["el"]),
            float(loc["az_disp"]),
            float(loc["az_smooth"]),
            float(loc["el_smooth"]),
            float(loc["az_used"]),
            float(loc["el_used"]),
            int(bool(bf.get("confident", False))),
            str(bf.get("reason", "")),
            float(bf.get("best_score", 0.0)),
            float(bf.get("peak_ratio", 0.0)),
            float(bf.get("peak_margin", 0.0)),
            int(bf.get("num_good_ch", 0)),
            " ".join(map(str, bf.get("good_channels", []))),
            str(bf.get("search_mode", "")),
            "" if bf.get("range_refined_m") is None else float(bf["range_refined_m"]),
            int(bool(det_confirmed)),
            float(loc_trigger_gap_s),
            float(loc.get("cost_ms", 0.0)),
            time.time(),
        ]
        with self.csv_lock:
            with open(self.csv_path, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(row)

    def save_detection_to_csv(self, det, det_confirmed):
        if self.detection_csv_path is None:
            return
        sample_index_end = int(det["sample_index_end"])
        det_n = int(round(self.cfg.det_win_sec * self.cfg.sample_rate))
        sample_index = max(0, sample_index_end - det_n // 2)
        audio_time_s = sample_index / float(self.cfg.sample_rate)
        audio_time_end_s = sample_index_end / float(self.cfg.sample_rate)
        if self.stream_start_pc_time is not None and self.stream_start_total_frames is not None:
            pc_time = self.stream_start_pc_time + (
                sample_index - self.stream_start_total_frames
            ) / float(self.cfg.sample_rate)
        else:
            pc_time = time.time()
        vote = sum(1 for value in self.det_history if value.get("ok", False))
        row = [
            pc_time,
            datetime.fromtimestamp(pc_time).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            audio_time_s,
            sample_index,
            audio_time_end_s,
            sample_index_end,
            "UAV" if det_confirmed else "NO",
            int(bool(det_confirmed)),
            float(det.get("prob", 0.0)),
            float(det.get("band_ratio", 0.0)),
            float(det.get("peakiness_db", 0.0)),
            float(det.get("rms", 0.0)),
            float(det.get("fusion_score", 0.0)),
            int(det.get("pos_channels", 0)),
            int(det.get("used_channels", 0)),
            vote,
            int(self.cfg.det_history_len),
            str(det.get("det_mode", "")),
            str(det.get("reason", "")),
            time.time(),
        ]
        with self.csv_lock:
            with self.detection_csv_path.open(
                "a", newline="", encoding="utf-8-sig"
            ) as f:
                csv.writer(f).writerow(row)

    def ftdi_reader_loop(self):
        dev = None
        try:
            dev = open_ftdi(self.cfg)
            print("Start streaming 32ch framed data.", flush=True)
            while self.running:
                rx = dev.getQueueStatus()
                if rx > 0:
                    raw = dev.read(min(rx, self.cfg.chunk))
                    receive_wall_ns = time.time_ns()
                    receive_monotonic_ns = time.perf_counter_ns()
                    if raw:
                        self.parser.feed(raw)
                        x = self.parser.parse_available().astype(np.float32, copy=False)
                        if x.shape[1] > 0:
                            sample_end = int(self.parser.total_frames)
                            sample_start = sample_end - int(x.shape[1])
                            block_recv_pc_time = receive_wall_ns / 1e9
                            if self.stream_start_pc_time is None:
                                # Backdate the first sample by one block duration;
                                # otherwise all audio events inherit USB buffering latency.
                                self.stream_start_pc_time = (
                                    block_recv_pc_time
                                    - x.shape[1] / float(self.cfg.sample_rate)
                                )
                                self.stream_start_total_frames = sample_start
                            if self.raw_audio_recorder is not None:
                                pc_start = self.stream_start_pc_time + (
                                    sample_start - self.stream_start_total_frames
                                ) / float(self.cfg.sample_rate)
                                pc_end = self.stream_start_pc_time + (
                                    sample_end - self.stream_start_total_frames
                                ) / float(self.cfg.sample_rate)
                                self.raw_audio_recorder.submit(
                                    x,
                                    sample_start,
                                    sample_end,
                                    pc_start,
                                    pc_end,
                                    self.parser.bad_jumps,
                                    receive_wall_ns,
                                    receive_monotonic_ns,
                                    rx,
                                )
                            self.ring.push(x)
                        now = time.time()
                        if self.cfg.print_stream_stat and now - self.last_stat_time > 1.0:
                            print(
                                f"[STREAM] frames={self.parser.total_frames} | "
                                f"counter_jumps={self.parser.bad_jumps} | ring_avail={self.ring.available()}",
                                flush=True,
                            )
                            self.last_stat_time = now
                else:
                    time.sleep(0.001)
        except Exception as exc:
            self.ftdi_error = repr(exc)
            print(f"[ERROR] FTDI reader stopped: {exc!r}", flush=True)
            traceback.print_exc()
            self.running = False
        finally:
            if dev is not None:
                dev.close()
                print("FT232H closed.", flush=True)

    def update_startup_profile(self):
        now = time.time()
        if self.startup_profile_done or (now - self.last_profile_time) < self.cfg.startup_profile_step_sec:
            return
        n = int(round(self.cfg.startup_profile_step_sec * self.cfg.sample_rate))
        frame = self.ring.latest(n)
        if frame.shape[1] < n:
            return
        x = frame.astype(np.float32, copy=True)
        x = x - np.mean(x, axis=1, keepdims=True)
        rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
        self.startup_rms_profiles.append(rms)
        self.last_profile_time = now

        if self.cfg.print_startup_profile:
            print(f"[STARTUP] profile {len(self.startup_rms_profiles)}/{self.cfg.startup_min_profile_count}", flush=True)

        if len(self.startup_rms_profiles) >= self.cfg.startup_min_profile_count:
            fixed_mask, _, global_med, low_th, high_th = build_startup_fixed_mask(self.cfg, self.startup_rms_profiles)
            self.fixed_good_mask = fixed_mask
            self.startup_profile_done = True
            print("[STARTUP] fixed location mask ready", flush=True)
            print(f"[STARTUP] good channels ({int(np.sum(fixed_mask))}/{self.cfg.num_channels}) = {np.where(fixed_mask)[0].tolist()}", flush=True)
            print(f"[STARTUP] global_med={global_med:.4f} | low_th={low_th:.4f} | high_th={high_th:.4f}", flush=True)
            if self.cfg.startup_reset_track_after_profile:
                self.last_good_az = None
                self.last_good_el = None
                self.last_good_range_m = None
                self.last_disp_az = None
                self.az_history.clear()
                self.el_history.clear()
                self.conf_history.clear()
                self.loc_score_cache.clear()

    def classify_window(self):
        n = int(round(self.cfg.det_win_sec * self.cfg.sample_rate))
        frame, relative_end = self.ring.latest_with_sample_end(n)
        sample_end = int(self.stream_start_total_frames or 0) + relative_end
        if frame.shape[1] < n:
            return {
                "sample_index_end": sample_end,
                "ok": False, "reason": "too_short", "prob": 0.0, "band_ratio": 0.0,
                "peakiness_db": 0.0, "rms": 0.0, "fusion_score": 0.0,
                "pos_channels": 0, "used_channels": 0, "det_mode": "channel_fusion",
            }
        result = classify_window_with_fusion(self.cfg, frame, self.cfg.sample_rate, self.classifier, fixed_good_mask=self.fixed_good_mask)
        result["sample_index_end"] = sample_end
        return result

    def detection_confirmed(self):
        now = time.time()
        pos = sum(1 for x in self.det_history if x["ok"])
        cur_ok = bool(self.last_det_result.get("ok", False))
        cur_rms = float(self.last_det_result.get("rms", 0.0))
        cur_prob = float(self.last_det_result.get("prob", 0.0))
        cur_band = float(self.last_det_result.get("band_ratio", 0.0))
        strong_now = (
            cur_ok
            and cur_rms >= self.cfg.min_rms_for_det
            and cur_prob >= self.cfg.uav_classify_threshold
            and cur_band >= self.cfg.band_ratio_threshold
        )
        if pos >= self.cfg.det_positive_need and strong_now:
            self.last_positive_time = now
            return True
        if now - self.last_positive_time <= self.cfg.det_hangover_sec and strong_now:
            return True
        return False

    def locate_once(self):
        loc_n = int(round(self.cfg.loc_win_sec * self.cfg.sample_rate))
        frame, relative_end = self.ring.latest_with_sample_end(loc_n)
        sample_end = int(self.stream_start_total_frames or 0) + relative_end
        if frame.shape[1] < loc_n:
            return None

        now = time.time()
        use_track = (
            self.cfg.track_enable
            and self.last_good_az is not None
            and self.last_good_el is not None
            and now - self.last_track_time <= self.cfg.track_lost_timeout_sec
        )
        force_global_reacquire = self.consecutive_loc_rejects >= self.cfg.hemisphere_lock_force_global_after_rejects

        t0 = time.perf_counter()
        result, bf = srp_localize_azel_realtime(
            self.cfg,
            self.tdoa_runtime,
            frame,
            self.cfg.sample_rate,
            self.mic_pos_xyz,
            fixed_good_mask=self.fixed_good_mask,
            track_center_az=self.last_good_az,
            track_center_el=self.last_good_el,
            track_center_range_m=self.last_good_range_m,
            track_mode=use_track,
            prev_good_az=self.last_good_az,
            prev_good_el=self.last_good_el,
            prev_good_range_m=self.last_good_range_m,
            force_global_reacquire=force_global_reacquire,
            temporal_score_cache=self.loc_score_cache,
            temporal_score_generation=self.loc_score_generation,
        )
        self.loc_score_generation += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if result is None:
            return None

        az_raw, el_raw = result
        az_corr = self.correct_azimuth(az_raw)
        el_corr = self.correct_elevation(el_raw)
        accept, accept_reason = self.is_loc_result_acceptable(bf, az_corr, el_corr)
        az_used = az_corr
        el_used = el_corr

        if accept:
            self.last_good_az = az_corr
            self.last_good_el = el_corr
            self.last_good_range_m = bf.get("range_refined_m")
            # The localization call can be expensive. Measure track freshness
            # from the completed result, not from the start of the search.
            self.last_track_time = time.time()
            self.consecutive_loc_rejects = 0
            self.az_history.append(az_corr)
            self.el_history.append(el_corr)
            self.conf_history.append(max(bf.get("best_score", 1e-6), 1e-6))
            bf["reason"] = "ok_accept"
            bf["confident"] = True
        else:
            self.consecutive_loc_rejects += 1
            bf["confident"] = False
            bf["reason"] = f"reject_{accept_reason}"
            if self.last_good_az is not None and self.last_good_el is not None:
                az_jump = ang_diff_deg(az_corr, self.last_good_az)
                el_jump = el_corr - self.last_good_el
                az_used = wrap_deg180(self.last_good_az + self.cfg.lowconf_follow_gain_az * az_jump)
                el_used = np.clip(self.last_good_el + self.cfg.lowconf_follow_gain_el * el_jump, 0.0, 90.0)

        if len(self.az_history) == 0:
            az_smooth = az_used
        else:
            n_az = min(len(self.az_history), len(self.conf_history))
            az_smooth = circ_mean_deg(list(self.az_history)[-n_az:], weights=list(self.conf_history)[-n_az:])

        if len(self.el_history) == 0:
            el_smooth = el_used
        else:
            n_el = min(len(self.el_history), len(self.conf_history))
            el_smooth = weighted_mean_clamped(list(self.el_history)[-n_el:], weights=list(self.conf_history)[-n_el:], lo=0.0, hi=90.0)

        az_disp = display_angle_from_prev(az_used, self.last_disp_az, unwrap_enable=self.cfg.display_unwrap_enable)
        self.last_disp_az = az_disp
        return {
            "az_raw": float(az_raw),
            "el_raw": float(el_raw),
            "az": float(az_corr),
            "el": float(el_corr),
            "az_used": float(az_used),
            "el_used": float(el_used),
            "az_smooth": float(az_smooth),
            "el_smooth": float(el_smooth),
            "range_m": bf.get("range_refined_m"),
            "az_disp": float(az_disp),
            "bf": bf,
            "cost_ms": float(dt_ms),
            "sample_index_end": sample_end,
        }

    def print_det(self, det):
        now = time.time()
        if now - self.last_det_print_time < self.cfg.det_print_interval_sec:
            return
        vote = sum(1 for x in self.det_history if x["ok"])
        state = "UAV" if self.detection_confirmed() else "NO"
        print(
            f"[{time.strftime('%H:%M:%S')}] DET | prob={det['prob']:.3f} | band_ratio={det['band_ratio']:.3f} | "
            f"peakiness={det['peakiness_db']:.1f} dB | rms={det['rms']:.6f} | "
            f"pos_ch={det.get('pos_channels', 0)}/{det.get('used_channels', 0)} | "
            f"fscore={det.get('fusion_score', 0.0):.3f} | vote={vote}/{self.cfg.det_history_len} | "
            f"state={state} | mode={det.get('det_mode', '?')} | reason={det['reason']}",
            flush=True,
        )
        self.last_det_print_time = now

    def print_loc(self, loc):
        bf = loc["bf"]
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] LOC2D | "
            f"az={wrap_deg180(loc['az']):.2f} deg | az_used={wrap_deg180(loc['az_used']):.2f} deg | "
            f"az_smooth={wrap_deg180(loc['az_smooth']):.2f} deg | el={loc['el']:.2f} deg | "
            f"el_used={loc['el_used']:.2f} deg | el_smooth={loc['el_smooth']:.2f} deg | "
            f"score={bf.get('best_score', 0.0):.4f} | ratio={bf.get('peak_ratio', 0.0):.3f} | "
            f"margin={bf.get('peak_margin', 0.0):.3f} | confident={bf.get('confident', False)} | "
            f"range={bf.get('range_refined_m')} m | "
            f"reason={bf.get('reason', '')} | mode={bf.get('search_mode', '')} | "
            f"ch={bf.get('good_channels', [])} | method={bf.get('method', '')} | "
            f"rejects={self.consecutive_loc_rejects} | cost={loc.get('cost_ms', 0.0):.1f} ms",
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
            self.save_detection_to_csv(det, self.detection_confirmed())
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
            loc = self.locate_once()
            self.last_loc_time = now
            if loc is not None:
                self.print_loc(loc)
                if (not self.cfg.csv_save_only_when_det_confirmed) or det_confirmed:
                    if (not self.cfg.csv_save_only_confident_loc) or loc["bf"].get("confident", False):
                        self.save_loc_to_csv(loc, det_confirmed, loc_trigger_gap_s)

    def processing_loop(self):
        print("[PROC] processing thread started", flush=True)
        while self.running:
            try:
                self.process_once()
            except Exception as exc:
                print("[WARN] process error:", repr(exc), flush=True)
                traceback.print_exc()
                time.sleep(0.2)
            time.sleep(self.cfg.process_interval_sec)

    def run(self):
        t_reader = threading.Thread(target=self.ftdi_reader_loop, daemon=True)
        t_proc = threading.Thread(target=self.processing_loop, daemon=True)
        t_stdin = threading.Thread(target=self.stdin_stop_loop, daemon=True)
        t_reader.start()
        t_proc.start()
        t_stdin.start()
        print("Refactored real-time 32-mic UAV detector + 2D CNN-TDOA/SRP tracker running.", flush=True)
        print(f"CSV log: {self.csv_path}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        try:
            while self.running:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping...", flush=True)
        finally:
            self.running = False
            t_reader.join(timeout=3.0)
            t_proc.join(timeout=3.0)
            if self.raw_audio_recorder is not None:
                self.raw_audio_recorder.close()
            print("Stopped.", flush=True)

    def stdin_stop_loop(self):
        """Allow the parent collector to request a graceful WAV/CSV close."""

        try:
            for line in sys.stdin:
                if line.strip().upper() in {"STOP", "QUIT", "Q"}:
                    print("[CONTROL] graceful stop requested by parent", flush=True)
                    self.running = False
                    return
        except (OSError, ValueError):
            return
