"""Estimate fixed channel-delay offsets from existing fixed-point UAV recordings.

The output JSON uses 48 kHz input-sample units because the realtime localizer
stores channel_delay_samples before beamforming resampling.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import optimize, signal


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
DEFAULT_CHANNELS = "2,6,10,14,18,22,26,30"
sys.path.insert(0, str(ROOT))


def parse_channels(text: str) -> list[int]:
    channels = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    if len(channels) < 2 or len(set(channels)) != len(channels):
        raise ValueError("channels must contain at least two unique indices")
    if min(channels) < 0 or max(channels) >= 32:
        raise ValueError("channel index must be in [0, 31]")
    return channels


def next_pow2(n: int) -> int:
    value = 1
    while value < n:
        value <<= 1
    return value


def build_nominal_mic_positions() -> np.ndarray:
    radii = [0.142914, 0.285819, 0.371985, 0.459226]
    channel_map = [
        1, 0, 3, 2,
        5, 4, 7, 6,
        9, 8, 11, 10,
        13, 12, 15, 14,
        17, 16, 19, 18,
        21, 20, 23, 22,
        25, 24, 27, 26,
        29, 28, 31, 30,
    ]
    logical_positions = []
    for spoke in range(8):
        angle = 2.0 * math.pi * spoke / 8.0
        for radius in radii:
            logical_positions.append([radius * math.cos(angle), radius * math.sin(angle), 0.0])
    logical_positions = np.asarray(logical_positions, dtype=np.float64)
    return logical_positions[np.asarray(channel_map, dtype=np.int64)]


def load_mic_positions(dataset_meta: Path | None) -> np.ndarray:
    if dataset_meta is None:
        return build_nominal_mic_positions()
    meta = json.loads(dataset_meta.read_text(encoding="utf-8"))
    mic_xyz = np.asarray(meta["mic_xyz_m"], dtype=np.float64)
    if mic_xyz.shape != (32, 3):
        raise ValueError(f"mic_xyz_m shape={mic_xyz.shape}, expected (32, 3)")
    return mic_xyz


def robust_scale(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return 0.0
    med = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - med)))


def parabolic_peak_offset(y_minus: float, y_center: float, y_plus: float) -> float:
    denom = y_minus - 2.0 * y_center + y_plus
    if abs(denom) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (y_minus - y_plus) / denom, -1.0, 1.0))


def expected_lag_samples(source_xyz: np.ndarray, mic_xyz: np.ndarray, i: int, j: int, fs: float, c: float) -> float:
    di = float(np.linalg.norm(source_xyz - mic_xyz[i]))
    dj = float(np.linalg.norm(source_xyz - mic_xyz[j]))
    return (di - dj) / float(c) * float(fs)


def estimate_lag_from_cross_spectrum(
    cross_spectrum: np.ndarray,
    expected_lag: float,
    n_fft: int,
    max_lag: int,
    search_radius: float,
    alpha: float,
    eps: float = 1e-12,
) -> tuple[float, float] | None:
    magnitude = np.abs(cross_spectrum)
    weighted = cross_spectrum / np.maximum(magnitude ** float(alpha), eps)
    cc_full = np.fft.irfft(weighted, n=n_fft)
    cc = np.concatenate([cc_full[-max_lag:], cc_full[:max_lag + 1]])
    lag_grid = np.arange(-max_lag, max_lag + 1, dtype=np.float64)
    mask = np.abs(lag_grid - expected_lag) <= float(search_radius)
    indices = np.flatnonzero(mask)
    if len(indices) < 3:
        return None
    local = cc[indices]
    local_index = int(np.argmax(local))
    peak_index = int(indices[local_index])
    offset = 0.0
    if 0 < peak_index < len(cc) - 1:
        offset = parabolic_peak_offset(cc[peak_index - 1], cc[peak_index], cc[peak_index + 1])
    measured_lag = float(lag_grid[peak_index] + offset)
    baseline = float(np.median(local))
    spread = max(robust_scale(local), 1e-8)
    peak_z = float((cc[peak_index] - baseline) / spread)
    return measured_lag, peak_z


def choose_validation_item(name: str, fraction: float) -> bool:
    bucket = int(hashlib.sha1(name.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return bucket < float(fraction)


def load_static_manifest(manifest_path: Path, include_name_regex: str = "") -> list[dict]:
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    static_items = [item for item in items if not str(item.get("name", "")).startswith("random")]
    if include_name_regex:
        pattern = re.compile(include_name_regex)
        static_items = [item for item in static_items if pattern.search(str(item.get("name", "")))]
    if not static_items:
        raise ValueError("manifest does not contain fixed-point recordings")
    return static_items


def replace_sources_with_rtk_medians(
    items: list[dict],
    array_center_rtk_csv: Path,
    array_center_alt_offset_m: float,
    min_quality: int,
    max_hdop: float,
) -> tuple[list[dict], dict, list[dict]]:
    import build_real_rtk_absolute_cnn_tdoa_dataset as dataset_builder

    center = dataset_builder.median_geodetic_from_rtk_csv(
        array_center_rtk_csv,
        "nmea",
        min_quality=min_quality,
        max_hdop=max_hdop,
        alt_offset_m=array_center_alt_offset_m,
    )
    updated_items = []
    position_rows = []
    for item in items:
        item = dict(item)
        wav_path = ROOT / item["wav"]
        wav_info = sf.info(str(wav_path))
        audio_t0, _ = dataset_builder.infer_audio_t0_from_audio_time_csv(ROOT / item["audio_time_csv"])
        rtk_obj = dataset_builder.load_rtk_as_array_object(
            ROOT / item["rtk_csv"],
            item.get("rtk_format", "auto"),
            item["array_x_axis_enu_deg"],
            center,
            min_quality=min_quality,
            max_hdop=max_hdop,
        )
        start_sec = audio_t0.value / 1e9
        end_sec = start_sec + float(wav_info.duration)
        mask = (rtk_obj["t_sec"] >= start_sec) & (rtk_obj["t_sec"] <= end_sec)
        if not np.any(mask):
            raise RuntimeError(f"{item['name']}: no RTK rows overlap the WAV recording interval")
        source_xyz = np.median(rtk_obj["xyz"][mask], axis=0)
        nominal_xyz = np.asarray(item["source_xyz_m"], dtype=np.float64)
        item["source_xyz_m"] = source_xyz.astype(float).tolist()
        updated_items.append(item)
        position_rows.append({
            "item_name": item["name"],
            "num_rtk_rows_in_wav_interval": int(np.sum(mask)),
            "rtk_source_x_m": float(source_xyz[0]),
            "rtk_source_y_m": float(source_xyz[1]),
            "rtk_source_z_m": float(source_xyz[2]),
            "nominal_source_x_m": float(nominal_xyz[0]),
            "nominal_source_y_m": float(nominal_xyz[1]),
            "nominal_source_z_m": float(nominal_xyz[2]),
            "rtk_minus_nominal_x_m": float(source_xyz[0] - nominal_xyz[0]),
            "rtk_minus_nominal_y_m": float(source_xyz[1] - nominal_xyz[1]),
            "rtk_minus_nominal_z_m": float(source_xyz[2] - nominal_xyz[2]),
        })
    return updated_items, center, position_rows


def preprocess_audio(wav_path: Path, fs_proc: int, low_hz: float, high_hz: float) -> np.ndarray:
    x, fs_in = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if x.shape[1] != 32:
        raise ValueError(f"{wav_path}: expected 32 channels, got {x.shape[1]}")
    x = x - np.mean(x, axis=0, keepdims=True)
    if int(fs_in) != int(fs_proc):
        gcd = math.gcd(int(fs_in), int(fs_proc))
        x = signal.resample_poly(x, up=fs_proc // gcd, down=int(fs_in) // gcd, axis=0)
    nyquist = 0.5 * fs_proc
    high_hz = min(float(high_hz), 0.95 * nyquist)
    sos = signal.butter(4, [float(low_hz) / nyquist, high_hz / nyquist], btype="bandpass", output="sos")
    x = signal.sosfiltfilt(sos, x, axis=0)
    return (x - np.mean(x, axis=0, keepdims=True)).astype(np.float32)


def measure_items(args, items: list[dict], channels: list[int], mic_xyz: np.ndarray) -> list[dict]:
    pairs = [(i, j) for index, i in enumerate(channels) for j in channels[index + 1:]]
    rows = []
    seg_len = int(round(args.window_sec * args.fs_proc))
    hop_len = int(round(args.hop_sec * args.fs_proc))
    n_fft = next_pow2(2 * seg_len)
    window = np.hanning(seg_len).astype(np.float32)

    for item_index, item in enumerate(items, start=1):
        name = str(item["name"])
        source_xyz = np.asarray(item["source_xyz_m"], dtype=np.float64)
        wav_path = ROOT / item["wav"]
        print(f"[{item_index:02d}/{len(items):02d}] {name}", flush=True)
        x = preprocess_audio(wav_path, args.fs_proc, args.band_low_hz, args.band_high_hz)
        starts = list(range(0, x.shape[0] - seg_len + 1, hop_len))
        starts = starts[int(args.skip_windows):]
        if args.max_windows_per_file > 0:
            starts = starts[: int(args.max_windows_per_file)]

        by_pair: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)
        for start in starts:
            frame = x[start:start + seg_len, :]
            selected = frame[:, channels] * window[:, None]
            spectra = np.fft.rfft(selected, n=n_fft, axis=0)
            spectra_by_channel = {ch: spectra[:, index] for index, ch in enumerate(channels)}
            for i, j in pairs:
                theory = expected_lag_samples(source_xyz, mic_xyz, i, j, args.fs_proc, args.sound_speed)
                cross_spectrum = spectra_by_channel[i] * np.conj(spectra_by_channel[j])
                estimate = estimate_lag_from_cross_spectrum(
                    cross_spectrum,
                    theory,
                    n_fft,
                    args.max_lag,
                    args.search_radius_samples,
                    args.phat_alpha,
                )
                if estimate is None:
                    continue
                measured, peak_z = estimate
                residual = measured - theory
                if peak_z < args.min_peak_z or abs(residual) > args.max_abs_residual_samples:
                    continue
                by_pair[(i, j)].append((residual, measured, peak_z))

        for (i, j), values in sorted(by_pair.items()):
            if len(values) < args.min_windows_per_pair:
                continue
            residuals = np.asarray([value[0] for value in values], dtype=np.float64)
            measured = np.asarray([value[1] for value in values], dtype=np.float64)
            peak_z = np.asarray([value[2] for value in values], dtype=np.float64)
            rows.append({
                "item_name": name,
                "set": "validation" if choose_validation_item(name, args.validation_fraction) else "calibration",
                "channel_i": i,
                "channel_j": j,
                "n_windows": len(values),
                "source_x_m": float(source_xyz[0]),
                "source_y_m": float(source_xyz[1]),
                "source_z_m": float(source_xyz[2]),
                "theory_lag_16k": expected_lag_samples(source_xyz, mic_xyz, i, j, args.fs_proc, args.sound_speed),
                "measured_lag_16k_median": float(np.median(measured)),
                "residual_16k_median": float(np.median(residuals)),
                "residual_16k_robust_std": robust_scale(residuals),
                "peak_z_median": float(np.median(peak_z)),
            })
    return rows


def solve_channel_delays(rows: list[dict], channels: list[int]) -> np.ndarray:
    if not rows:
        raise ValueError("no pair measurements available for delay fitting")
    reference = channels[0]
    variables = [channel for channel in channels if channel != reference]
    variable_index = {channel: index for index, channel in enumerate(variables)}
    matrix = np.zeros((len(rows), len(variables)), dtype=np.float64)
    target = np.zeros(len(rows), dtype=np.float64)
    weights = np.ones(len(rows), dtype=np.float64)
    for row_index, row in enumerate(rows):
        i, j = int(row["channel_i"]), int(row["channel_j"])
        if i != reference:
            matrix[row_index, variable_index[i]] += 1.0
        if j != reference:
            matrix[row_index, variable_index[j]] -= 1.0
        target[row_index] = float(row["residual_16k_median"])
        spread = max(float(row["residual_16k_robust_std"]), 0.10)
        weights[row_index] = math.sqrt(float(row["n_windows"])) / spread
    weights = np.clip(weights / np.median(weights), 0.25, 4.0)

    def residual_fn(values: np.ndarray) -> np.ndarray:
        return weights * (matrix @ values - target)

    result = optimize.least_squares(residual_fn, np.zeros(len(variables)), loss="soft_l1", f_scale=0.5)
    delays = np.zeros(32, dtype=np.float64)
    for channel, value in zip(variables, result.x):
        delays[channel] = float(value)
    delays[channels] -= float(np.mean(delays[channels]))
    return delays


def residual_metrics(rows: list[dict], delays_16k: np.ndarray) -> dict:
    raw = np.asarray([float(row["residual_16k_median"]) for row in rows], dtype=np.float64)
    corrected = np.asarray([
        float(row["residual_16k_median"]) - (delays_16k[int(row["channel_i"])] - delays_16k[int(row["channel_j"])])
        for row in rows
    ], dtype=np.float64)

    def summarize(values: np.ndarray) -> dict:
        return {
            "n_pair_points": int(len(values)),
            "bias_samples_16k": float(np.mean(values)),
            "mae_samples_16k": float(np.mean(np.abs(values))),
            "rmse_samples_16k": float(np.sqrt(np.mean(values * values))),
            "p90_abs_samples_16k": float(np.quantile(np.abs(values), 0.90)),
            "robust_std_samples_16k": robust_scale(values),
        }

    return {"raw": summarize(raw), "corrected": summarize(corrected)}


def source_azimuth_bucket(row: dict) -> int:
    azimuth = math.degrees(math.atan2(float(row["source_y_m"]), float(row["source_x_m"])))
    return int(round(azimuth))


def directional_stability_report(rows: list[dict], channels: list[int]) -> dict:
    directions = sorted({source_azimuth_bucket(row) for row in rows})
    delays_by_direction_48k = {}
    leave_one_direction_out = {}
    for direction in directions:
        direction_rows = [row for row in rows if source_azimuth_bucket(row) == direction]
        other_rows = [row for row in rows if source_azimuth_bucket(row) != direction]
        if len(direction_rows) < len(channels) - 1 or len(other_rows) < len(channels) - 1:
            continue
        direction_delays_48k = solve_channel_delays(direction_rows, channels) * 3.0
        delays_by_direction_48k[str(direction)] = {
            str(channel): float(direction_delays_48k[channel])
            for channel in channels
        }
        leave_one_direction_out[str(direction)] = residual_metrics(
            direction_rows,
            solve_channel_delays(other_rows, channels),
        )

    delay_matrix = np.asarray([
        [delays_by_direction_48k[str(direction)][str(channel)] for channel in channels]
        for direction in directions
        if str(direction) in delays_by_direction_48k
    ], dtype=np.float64)
    channel_std_48k = {
        str(channel): float(delay_matrix[:, index].std())
        for index, channel in enumerate(channels)
    }
    improved_directions = sum(
        metrics["corrected"]["mae_samples_16k"] < metrics["raw"]["mae_samples_16k"]
        for metrics in leave_one_direction_out.values()
    )
    stable_enough_for_deployment = (
        improved_directions == len(leave_one_direction_out)
        and max(channel_std_48k.values(), default=float("inf")) <= 1.0
    )
    return {
        "delays_by_direction_samples_48k": delays_by_direction_48k,
        "channel_delay_std_across_directions_samples_48k": channel_std_48k,
        "leave_one_direction_out": leave_one_direction_out,
        "num_leave_one_direction_out_improved": int(improved_directions),
        "num_directions": len(leave_one_direction_out),
        "stable_enough_for_deployment": bool(stable_enough_for_deployment),
        "interpretation": (
            "Deploy only if offsets remain similar across directions and held-out directions consistently improve. "
            "Large directional variation indicates multipath, distributed-source effects, or geometry mismatch."
        ),
    }


def recording_stability_report(rows: list[dict], channels: list[int]) -> dict:
    item_names = sorted({str(row["item_name"]) for row in rows})
    delays_by_recording_48k = {}
    leave_one_recording_out = {}
    for item_name in item_names:
        item_rows = [row for row in rows if row["item_name"] == item_name]
        other_rows = [row for row in rows if row["item_name"] != item_name]
        if len(item_rows) < len(channels) - 1 or len(other_rows) < len(channels) - 1:
            continue
        item_delays_48k = solve_channel_delays(item_rows, channels) * 3.0
        delays_by_recording_48k[item_name] = {
            str(channel): float(item_delays_48k[channel])
            for channel in channels
        }
        leave_one_recording_out[item_name] = residual_metrics(
            item_rows,
            solve_channel_delays(other_rows, channels),
        )

    delay_matrix = np.asarray([
        [delays_by_recording_48k[item_name][str(channel)] for channel in channels]
        for item_name in item_names
        if item_name in delays_by_recording_48k
    ], dtype=np.float64)
    channel_std_48k = {
        str(channel): float(delay_matrix[:, index].std())
        for index, channel in enumerate(channels)
    }
    improved_recordings = sum(
        metrics["corrected"]["mae_samples_16k"] < metrics["raw"]["mae_samples_16k"]
        for metrics in leave_one_recording_out.values()
    )
    return {
        "delays_by_recording_samples_48k": delays_by_recording_48k,
        "channel_delay_std_across_recordings_samples_48k": channel_std_48k,
        "leave_one_recording_out": leave_one_recording_out,
        "num_leave_one_recording_out_improved": int(improved_recordings),
        "num_recordings": len(leave_one_recording_out),
        "interpretation": (
            "Lower delay variation across recordings and consistent leave-one-recording-out improvement "
            "indicate a more reusable site-specific calibration."
        ),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate outer-ring fixed channel delays from existing UAV recordings.")
    parser.add_argument("--manifest", default=str(ROOT / "fixed_point_rtk_manifest_cleaned_random3.json"))
    parser.add_argument("--dataset_meta", default=str(ROOT / "real_rtk_absolute_dataset_random3_v3" / "dataset_meta.json"))
    parser.add_argument("--out_dir", default=str(ROOT / "channel_delay_calibration_outer8"))
    parser.add_argument("--include_name_regex", default="")
    parser.add_argument("--array_center_rtk_csv", default="")
    parser.add_argument("--array_center_alt_offset_m", type=float, default=0.40)
    parser.add_argument("--min_quality", type=int, default=4)
    parser.add_argument("--max_hdop", type=float, default=3.0)
    parser.add_argument("--channels", default=DEFAULT_CHANNELS)
    parser.add_argument("--fs_proc", type=int, default=16000)
    parser.add_argument("--sound_speed", type=float, default=343.0)
    parser.add_argument("--window_sec", type=float, default=0.8)
    parser.add_argument("--hop_sec", type=float, default=0.8)
    parser.add_argument("--skip_windows", type=int, default=2)
    parser.add_argument("--max_windows_per_file", type=int, default=24)
    parser.add_argument("--min_windows_per_pair", type=int, default=8)
    parser.add_argument("--band_low_hz", type=float, default=80.0)
    parser.add_argument("--band_high_hz", type=float, default=6000.0)
    parser.add_argument("--max_lag", type=int, default=48)
    parser.add_argument("--search_radius_samples", type=float, default=4.0)
    parser.add_argument("--max_abs_residual_samples", type=float, default=4.0)
    parser.add_argument("--phat_alpha", type=float, default=0.8)
    parser.add_argument("--min_peak_z", type=float, default=2.0)
    parser.add_argument("--validation_fraction", type=float, default=0.25)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    dataset_meta = Path(args.dataset_meta).resolve() if args.dataset_meta else None
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    channels = parse_channels(args.channels)
    items = load_static_manifest(manifest_path, args.include_name_regex)
    mic_xyz = load_mic_positions(dataset_meta)
    center = None
    position_rows = []
    if args.array_center_rtk_csv:
        items, center, position_rows = replace_sources_with_rtk_medians(
            items,
            Path(args.array_center_rtk_csv).resolve(),
            args.array_center_alt_offset_m,
            args.min_quality,
            args.max_hdop,
        )

    measurements = measure_items(args, items, channels, mic_xyz)
    calibration_rows = [row for row in measurements if row["set"] == "calibration"]
    validation_rows = [row for row in measurements if row["set"] == "validation"]
    if not validation_rows:
        raise RuntimeError("validation split is empty; increase --validation_fraction")

    validation_delays_16k = solve_channel_delays(calibration_rows, channels)
    final_delays_16k = solve_channel_delays(measurements, channels)
    final_delays_48k = final_delays_16k * (48000.0 / float(args.fs_proc))
    output_delays = final_delays_48k.tolist()
    directional_stability = directional_stability_report(measurements, channels)
    recording_stability = recording_stability_report(measurements, channels)
    recording_stds = recording_stability["channel_delay_std_across_recordings_samples_48k"]
    site_specific_ab_candidate = (
        recording_stability["num_leave_one_recording_out_improved"] == recording_stability["num_recordings"]
        and max(recording_stds.values(), default=float("inf")) <= 1.25
    )

    calibration_json = {
        "channel_delay_samples": output_delays,
        "units": "input samples at 48000 Hz",
        "calibrated_channels": channels,
        "uncalibrated_channels": [channel for channel in range(32) if channel not in channels],
        "reference_constraint": "mean calibrated-channel delay = 0",
        "fit_source": str(manifest_path),
        "fit_method": "GCC-PHAT local-peak residuals plus robust least squares",
        "include_name_regex": args.include_name_regex,
        "array_center_rtk_csv": str(Path(args.array_center_rtk_csv).resolve()) if args.array_center_rtk_csv else "",
        "array_center_alt_offset_m": float(args.array_center_alt_offset_m),
        "experimental_candidate_only": not directional_stability["stable_enough_for_deployment"],
        "deployment_recommendation": (
            "candidate is stable enough for a controlled A/B test"
            if directional_stability["stable_enough_for_deployment"]
            else (
                "site-specific controlled A/B test only; do not treat as an all-direction hardware calibration"
                if site_specific_ab_candidate
                else "do not deploy automatically; stability check failed"
            )
        ),
        "site_specific_controlled_ab_candidate": bool(site_specific_ab_candidate),
    }
    (out_dir / "channel_delays_outer8_48k.json").write_text(
        json.dumps(calibration_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    channel_rows = []
    for channel in range(32):
        channel_rows.append({
            "channel": channel,
            "calibrated": int(channel in channels),
            "delay_samples_16k": float(final_delays_16k[channel]),
            "delay_samples_48k": float(final_delays_48k[channel]),
            "ideal_delay_samples_48k": 0.0,
            "abs_difference_from_ideal_samples_48k": abs(float(final_delays_48k[channel])),
        })
    write_csv(out_dir / "channel_delays_outer8.csv", channel_rows)
    write_csv(out_dir / "pair_measurements.csv", measurements)
    write_csv(out_dir / "rtk_source_positions.csv", position_rows)

    report = {
        "status": "complete",
        "num_static_recordings": len(items),
        "channels": channels,
        "num_pair_measurements": len(measurements),
        "num_calibration_pair_measurements": len(calibration_rows),
        "num_validation_pair_measurements": len(validation_rows),
        "validation_items": sorted({row["item_name"] for row in validation_rows}),
        "calibration_items": sorted({row["item_name"] for row in calibration_rows}),
        "held_out_validation_using_calibration_items_only": residual_metrics(validation_rows, validation_delays_16k),
        "all_points_using_final_all_point_fit": residual_metrics(measurements, final_delays_16k),
        "directional_stability": directional_stability,
        "recording_stability": recording_stability,
        "site_specific_controlled_ab_candidate": bool(site_specific_ab_candidate),
        "array_center": center,
        "rtk_source_positions": position_rows,
        "final_channel_delays_16k": final_delays_16k.tolist(),
        "final_channel_delays_48k": final_delays_48k.tolist(),
    }
    (out_dir / "calibration_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 80)
    print(f"output_dir        : {out_dir}")
    print(f"static recordings : {len(items)}")
    print(f"pair measurements : {len(measurements)}")
    print(f"validation items  : {len(report['validation_items'])}")
    print("held-out residual metrics:")
    print(json.dumps(report["held_out_validation_using_calibration_items_only"], ensure_ascii=False, indent=2))
    print("final calibrated delays at 48 kHz:")
    for channel in channels:
        print(f"  ch{channel:02d}: {final_delays_48k[channel]:+.4f} samples")
    print(f"stable for deployment: {directional_stability['stable_enough_for_deployment']}")
    print(f"leave-one-direction improvements: {directional_stability['num_leave_one_direction_out_improved']}/{directional_stability['num_directions']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
