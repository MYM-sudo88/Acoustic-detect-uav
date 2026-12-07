from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SESSION = ROOT.parent / "data" / "sync_session" / "12_2_1"
BASIC = SESSION.parent / "basic"
OUT = ROOT.parent / "reproduced" / "sync_analysis_12_2_1"


def describe(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0}
    return {
        "n": len(values), "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else None,
        "min": float(values.min()), "median": float(np.median(values)),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)), "max": float(values.max()),
    }


def load_rtk(path):
    data = pd.read_csv(path, dtype={"utc_time": str})
    utc = data.utc_time.str.split(".").str[0].str.zfill(6)
    dates = pd.to_datetime(data.pc_time).dt.strftime("%Y-%m-%d")
    midnight = pd.to_datetime(dates, utc=True).astype("int64")
    seconds = utc.str[:2].astype(int) * 3600 + utc.str[2:4].astype(int) * 60 + utc.str[4:6].astype(int)
    fraction = data.utc_time.str.extract(r"\.(\d+)", expand=False).fillna("0").map(lambda item: float("0." + item))
    data["gnss_ns"] = midnight + np.rint((seconds + fraction) * 1e9).astype("int64")
    for source, target, sign in [("lat_nmea", "lat_deg", "lat_dir"), ("lon_nmea", "lon_deg", "lon_dir")]:
        degrees = np.floor(data[source] / 100)
        data[target] = (degrees + (data[source] - 100 * degrees) / 60) * np.where(data[sign].isin(["S", "W"]), -1, 1)
    return data


def position(data):
    return data[["lat_deg", "lon_deg", "alt_m"]].median().to_numpy(float)


def ecef(coordinates):
    coordinates = np.asarray(coordinates, float)
    lat, lon = np.deg2rad(coordinates[..., 0]), np.deg2rad(coordinates[..., 1])
    height = coordinates[..., 2]
    semi_major, eccentricity2 = 6378137.0, 6.69437999014e-3
    radius = semi_major / np.sqrt(1 - eccentricity2 * np.sin(lat)**2)
    return np.stack(((radius + height) * np.cos(lat) * np.cos(lon),
                     (radius + height) * np.cos(lat) * np.sin(lon),
                     (radius * (1 - eccentricity2) + height) * np.sin(lat)), axis=-1)


def enu(coordinates, origin):
    lat, lon = np.deg2rad(origin[:2])
    rotation = np.array([[-np.sin(lon), np.cos(lon), 0],
                         [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)],
                         [np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]])
    return (ecef(coordinates) - ecef(origin)) @ rotation.T


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def angle(first, second):
    first, second = unit(first), unit(second)
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(first, second), axis=-1), np.sum(first*second, axis=-1)))


def interpolate(query, times, vectors, max_gap=1.05):
    index = np.clip(np.searchsorted(times, query, side="right")-1, 0, len(times)-2)
    valid = (query >= times[0]) & (query <= times[-1]) & ((times[index+1]-times[index]) <= max_gap)
    result = np.column_stack([np.interp(query, times, vectors[:, column]) for column in range(3)])
    return result, valid


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    network = pd.read_csv(ROOT / "network_12_2_1.csv")
    good = network.loc[network.status == "ok"].copy()
    good["pc_mid_ns"] = good.t1_pc_wall_ns + (good.t4_pc_wall_ns-good.t1_pc_wall_ns)//2
    good["pi_mid_ns"] = good.t2_pi_wall_ns + (good.t3_pi_wall_ns-good.t2_pi_wall_ns)//2
    epoch = int(good.pc_mid_ns.iloc[0])
    theta = float(good.offset_pi_minus_pc_ms.median())
    low_rtt = good.nsmallest(int(np.ceil(len(good)*0.2)), "rtt_monotonic_ms")
    common_lower = float(good.offset_lower_ms.max())
    common_upper = float(good.offset_upper_ms.min())
    rtk = load_rtk(SESSION / "12_2_1.csv")
    camera = load_rtk(BASIC / "camera_12_2.csv")
    microphone = load_rtk(BASIC / "microphone_12_2.csv")
    audio = pd.read_csv(SESSION / "audio_32ch_time.csv")
    acoustic = pd.read_csv(SESSION / "acoustic_cnn_srp_phat.csv")
    frames = pd.read_csv(SESSION / "frames.csv")
    gimbal = pd.read_csv(SESSION / "gimbal.csv")
    manifest = json.loads((SESSION / "session.json").read_text(encoding="utf-8"))

    pi_times = (good.pi_mid_ns.to_numpy(np.int64)-epoch)/1e9
    rtk_times_pi = (rtk.rx_pc_time_ns.to_numpy(np.int64)-epoch)/1e9
    offset_at_rx = np.interp(rtk_times_pi, pi_times, good.offset_pi_minus_pc_ms)
    rtk["pi_receive_minus_gnss_ms"] = (rtk.rx_pc_time_ns-rtk.gnss_ns)/1e6
    rtk["estimated_pi_minus_pc_ms"] = offset_at_rx
    rtk["receive_on_pc_wall_s"] = rtk.rx_pc_time_ns/1e9-offset_at_rx/1e3
    rtk["pc_aligned_receive_minus_gnss_ms"] = rtk.pi_receive_minus_gnss_ms-offset_at_rx
    rtk.to_csv(OUT / "rtk_epoch_and_receive_audit.csv", index=False, encoding="utf-8-sig")

    origin = position(microphone)
    camera_origin = position(camera)
    trajectory = enu(rtk[["lat_deg", "lon_deg", "alt_m"]].to_numpy(), origin)
    camera_offset = enu(camera_origin, origin)
    stationary = []
    for name, data in [("microphone", microphone), ("camera", camera)]:
        coordinates = enu(data[["lat_deg", "lon_deg", "alt_m"]].to_numpy(), position(data))
        distances = np.linalg.norm(coordinates, axis=1)
        stationary.append({"location": name, **dict(zip(["latitude_deg", "longitude_deg", "altitude_m"], position(data))),
                           "n": len(data), "first_distance_from_median_m": float(distances[0]),
                           "median_distance_from_median_m": float(np.median(distances)),
                           "p95_distance_from_median_m": float(np.percentile(distances, 95)),
                           "max_distance_from_median_m": float(distances.max()),
                           "after_first_p95_distance_m": float(np.percentile(distances[1:], 95))})
    pd.DataFrame(stationary).to_csv(OUT / "stationary_position_audit.csv", index=False, encoding="utf-8-sig")

    receive_axis = (rtk.rx_pc_time_ns.to_numpy(np.int64)-epoch)/1e9-offset_at_rx/1e3
    queries = acoustic.pc_time.to_numpy(float)-epoch/1e9
    base_positions, base_valid = interpolate(queries, receive_axis, trajectory)
    shifts_ms = [-1000, -500, -300, -200, -100, -65, -50, -30, -20, -10, 0, 10, 20, 30, 50, 65, 100, 200, 300, 500, 1000]
    common_valid = base_valid.copy()
    for shift in shifts_ms:
        _, valid = interpolate(queries+shift/1000, receive_axis, trajectory)
        common_valid &= valid
    meta = json.loads((ROOT / "record_wav/real_rtk_absolute_dataset_6_8_2/dataset_meta.json").read_text(encoding="utf-8"))
    mic_xyz = np.asarray(meta["mic_xyz_m"], float)
    baselines = mic_xyz[np.triu_indices(len(mic_xyz), 1)[0]]-mic_xyz[np.triu_indices(len(mic_xyz), 1)[1]]
    maximum_baseline = float(np.linalg.norm(baselines, axis=1).max())
    sensitivity, sensitivity_frames = [], []
    for shift in shifts_ms:
        shifted, _ = interpolate(queries+shift/1000, receive_axis, trajectory)
        displacement = np.linalg.norm(shifted-base_positions, axis=1)
        doa = angle(base_positions, shifted)
        delta_unit = np.linalg.norm(unit(shifted)-unit(base_positions), axis=1)
        bound = maximum_baseline/343*16000*delta_unit
        for group, mask in [("all_localization_rows", common_valid), ("confident_only", common_valid & (acoustic.confident.to_numpy() == 1))]:
            sensitivity.append({"group": group, "shift_ms": shift, "n": int(mask.sum()),
                                "position_shift_mean_m": float(displacement[mask].mean()),
                                "doa_label_shift_mean_deg": float(doa[mask].mean()),
                                "doa_label_shift_p95_deg": float(np.percentile(doa[mask], 95)),
                                "doa_label_shift_max_deg": float(doa[mask].max()),
                                "worst_pair_tdoa_change_bound_mean_samples_at_16k": float(bound[mask].mean()),
                                "worst_pair_tdoa_change_bound_p95_samples_at_16k": float(np.percentile(bound[mask], 95))})
        for index in np.flatnonzero(common_valid):
            sensitivity_frames.append({"localization_row": int(index), "shift_ms": shift,
                                       "confident": int(acoustic.confident.iloc[index]),
                                       "doa_label_shift_deg": float(doa[index]),
                                       "position_shift_m": float(displacement[index])})
    pd.DataFrame(sensitivity).to_csv(OUT / "timing_label_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sensitivity_frames).to_csv(OUT / "timing_label_sensitivity_per_frame.csv", index=False, encoding="utf-8-sig")

    gnss_axis = (rtk.gnss_ns.to_numpy(np.int64)-epoch)/1e9
    session_start = float(audio.pc_time_start.iloc[0])-epoch/1e9
    session_end = float(audio.pc_time_end.iloc[-1])-epoch/1e9
    held_out = []
    for parity in (0, 1):
        for index in range(1, len(rtk)-1):
            if index % 2 == parity or not session_start <= gnss_axis[index] <= session_end:
                continue
            if not np.allclose(np.diff(gnss_axis[index-1:index+2]), 1, atol=0.01):
                continue
            reconstructed = (trajectory[index-1]+trajectory[index+1])/2
            local_speed = max(np.linalg.norm(trajectory[index]-trajectory[index-1]), np.linalg.norm(trajectory[index+1]-trajectory[index]))
            held_out.append({"retained_parity": parity, "withheld_row": index,
                             "motion_group": "moving_over_0.1_m_s" if local_speed > 0.1 else "low_motion_at_most_0.1_m_s",
                             "position_error_m": float(np.linalg.norm(reconstructed-trajectory[index])),
                             "doa_difference_deg": float(angle(reconstructed, trajectory[index]))})
    held_out = pd.DataFrame(held_out)
    held_out.to_csv(OUT / "half_hz_withheld_validation.csv", index=False, encoding="utf-8-sig")

    speed = np.linalg.norm(np.diff(trajectory, axis=0), axis=1)/np.diff(gnss_axis)
    acceleration = []
    for index in range(1, len(trajectory)-1):
        if np.allclose(np.diff(gnss_axis[index-1:index+2]), 1, atol=0.01) and session_start <= gnss_axis[index] <= session_end:
            acceleration.append(float(np.linalg.norm(trajectory[index+1]-2*trajectory[index]+trajectory[index-1])))
    audio_anchor = float(audio.pc_time_start.iloc[0])
    direct_windows = (acoustic.sample_index_end-acoustic.sample_index).to_numpy()/48000*2
    processing_latency = (acoustic.result_pc_time-acoustic.pc_time)*1000
    window_end_latency = processing_latency-(direct_windows/2)*1000
    actual_intervals = np.diff(acoustic.pc_time)
    delivered = frames.loc[frames.timestamp_source == "preview_delivery"].copy()
    inferred_frame_origin = delivered.wall_time_ns.to_numpy(np.int64)/1e9-delivered.video_pts_s
    frame_residual = (inferred_frame_origin-inferred_frame_origin.median())*1000
    frame_steps = np.diff(delivered.monotonic_ns.to_numpy(np.int64))/1e6
    gimbal_range = {column: [float(gimbal[column].min()), float(gimbal[column].max())] for column in ("yaw_deg", "pitch_deg")}
    counter_increments = audio.counter_jumps_total.diff().fillna(audio.counter_jumps_total.iloc[0])
    counter_event_times = audio.loc[counter_increments > 0, "pc_time_end"].to_numpy(float)
    window_clean = []
    for row in acoustic.itertuples():
        half = (row.sample_index_end-row.sample_index)/48000
        window_clean.append(not np.any((counter_event_times >= row.pc_time-half) & (counter_event_times <= row.pc_time+half)))
    summary = {
        "network": {"rows": len(network), "status": network.status.value_counts().to_dict(),
                    "offset_pi_minus_pc_ms": describe(good.offset_pi_minus_pc_ms),
                    "rtt_ms": describe(good.rtt_monotonic_ms),
                    "half_rtt_ms": describe(good.rtt_monotonic_ms/2),
                    "lowest_20pct_rtt_offset_ms": describe(low_rtt.offset_pi_minus_pc_ms),
                    "constant_offset_interval_ms_conditional": [common_lower, common_upper],
                    "audio_fully_covered": bool(audio.block_receive_wall_ns.min() >= good.pc_mid_ns.min() and audio.block_receive_wall_ns.max() <= good.pc_mid_ns.max())},
        "rtk": {"n": len(rtk), "quality_counts": rtk.quality.value_counts().to_dict(),
                "gnss_intervals_s": describe(np.diff(gnss_axis)),
                "pi_receive_minus_gnss_ms_not_pure_latency": describe(rtk.pi_receive_minus_gnss_ms),
                "pc_aligned_receive_minus_gnss_ms_not_pure_latency": describe(rtk.pc_aligned_receive_minus_gnss_ms),
                "range_from_median_array_position_m": describe(np.linalg.norm(trajectory, axis=1)),
                "speed_m_per_s": describe(speed), "discrete_acceleration_during_av_m_per_s2": describe(acceleration)},
        "audio": {"duration_s": manifest["raw_audio"]["duration_s"], "counter_jumps": int(audio.counter_jumps_total.max()),
                  "jump_affected_chunks": int((counter_increments > 0).sum()),
                  "counter_jump_free_localization_windows": int(sum(window_clean)),
                  "inferred_end_to_receive_ms_not_absolute_latency": describe(audio.inferred_audio_end_to_receive_ms),
                  "end_to_receive_ms_confident_window_end": describe(np.interp(acoustic.pc_time[acoustic.confident == 1]+0.4, audio.pc_time_end, audio.inferred_audio_end_to_receive_ms)),
                  "audio_duration_vs_monotonic_receive_span_ms": float((audio.block_receive_monotonic_ns.iloc[-1]-audio.block_receive_monotonic_ns.iloc[0])/1e6-(audio.sample_end.iloc[-1]-audio.sample_end.iloc[0])/48000*1000),
                  "center_timestamp_vs_sample_axis_max_abs_ms": float(np.max(np.abs(acoustic.pc_time-audio_anchor-acoustic.sample_index/48000))*1000)},
        "localization": {"rows": len(acoustic), "confident": int(acoustic.confident.sum()),
                         "window_duration_s": describe(direct_windows), "result_minus_window_center_ms": describe(processing_latency),
                         "result_minus_window_end_ms": describe(window_end_latency),
                         "actual_result_event_intervals_s": describe(actual_intervals)},
        "video": {"frames": len(frames), "timestamp_sources": frames.timestamp_source.value_counts().to_dict(),
                  "preview_delivery_minus_pts_relative_to_median_ms": describe(frame_residual),
                  "preview_interarrival_ms": describe(frame_steps),
                  "gimbal_command_angle_ranges_deg": gimbal_range,
                  "no_visual_boxes_or_target_centers_in_session": True},
        "geometry": {"stationary_positions": stationary,
                     "camera_minus_array_ENU_m": dict(zip(["east", "north", "up"], map(float, camera_offset))),
                     "camera_array_baseline_m": float(np.linalg.norm(camera_offset)),
                     "configured_translation_norm_m": float(np.linalg.norm(list(manifest["calibration"]["array_to_camera_translation_m"].values()))),
                     "array_maximum_baseline_m": maximum_baseline,
                     "height_values_are_GGA_MSL_not_ellipsoidal": True},
        "interpolation_check": {"kind": "0.5 Hz reconstruction of withheld 1 Hz points; not actual 1 Hz interpolation error",
                                "position_error_m": describe(held_out.position_error_m),
                                "doa_difference_deg": describe(held_out.doa_difference_deg),
                                "by_motion_group": {name: {"position_error_m": describe(group.position_error_m), "doa_difference_deg": describe(group.doa_difference_deg)} for name, group in held_out.groupby("motion_group")}},
        "sensitivity": {"time_basis": "Pi receive timestamps mapped to PC clock by interpolated network offset; scenario label perturbation only",
                        "common_rows": int(common_valid.sum()), "tdoa_bound_fs": 16000, "sound_speed_m_s": 343,
                        "tdoa_is_orientation_independent_upper_bound_not_actual_pair_error": True},
        "limits": ["Pi clock offset from GNSS and NMEA output latency are not separately identifiable here.",
                   "Audio timeline is anchored to first host receive, not measured ADC acquisition time.",
                   "107 counter discontinuities count events, not lost sample counts; missing sample timeline cannot be reconstructed from this log.",
                   "Video timestamps are preview delivery or shutdown estimates, not exposure times.",
                   "RTK antenna lever arms to acoustic source, array center and camera optical center are unspecified.",
                   "GNSS date uses the same UTC date as the local CSV date; this recording is far from midnight.",
                   "GGA heights are used as local height differences; exact ellipsoidal conversion would require each geoid separation."]
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    stat_rows = []
    for section, contents in summary.items():
        if isinstance(contents, dict):
            for name, values in contents.items():
                if isinstance(values, dict) and "n" in values:
                    stat_rows.append({"section": section, "metric": name, **values})
    pd.DataFrame(stat_rows).to_csv(OUT / "statistics.csv", index=False, encoding="utf-8-sig")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), constrained_layout=True)
    elapsed = (good.pc_mid_ns.to_numpy(np.int64)-epoch)/1e9
    axes[0].fill_between(elapsed, good.offset_lower_ms, good.offset_upper_ms, color="#dce8f4", label="Per-probe delay-asymmetry interval")
    axes[0].plot(elapsed, good.offset_pi_minus_pc_ms, lw=0.9, color="#286299", label="Pi minus PC estimate")
    axes[0].axhline(theta, color="#d66b36", ls="--", label=f"Median {theta:.2f} ms")
    axes[0].set(ylabel="Clock offset (ms)", title="(a) PC-Pi software clock alignment")
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].plot(elapsed, good.rtt_monotonic_ms/2, color="#286299", lw=0.8)
    axes[1].axhline(np.percentile(good.rtt_monotonic_ms/2, 95), color="#d66b36", ls="--")
    axes[1].set(ylabel="Half RTT (ms)", title="(b) Per-probe half round-trip delay (not a confidence interval)")
    audio_elapsed = audio.pc_time_end.to_numpy(float)-epoch/1e9
    axes[2].plot(audio_elapsed, audio.inferred_audio_end_to_receive_ms, lw=0.7, color="#178f87")
    axes[2].scatter(counter_event_times-epoch/1e9, np.interp(counter_event_times, audio.pc_time_end, audio.inferred_audio_end_to_receive_ms), s=8, color="#b54936", label="Counter discontinuity")
    axes[2].set(xlabel="Time since first network probe (s)", ylabel="Receive - inferred end (ms)", title="(c) Host audio receive residual relative to inferred sample timeline")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.savefig(OUT / "timing_audit.png", dpi=200)
    fig.savefig(OUT / "timing_audit.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    all_sensitivity = pd.DataFrame(sensitivity).query("group == 'all_localization_rows'")
    axes[0].plot(all_sensitivity.shift_ms, all_sensitivity.doa_label_shift_mean_deg, "o-", label="Mean label change")
    axes[0].plot(all_sensitivity.shift_ms, all_sensitivity.doa_label_shift_p95_deg, "s--", label="P95 label change")
    axes[0].set(xlabel="Artificial reference-time shift (ms)", ylabel="DOA label change (deg)", title="(a) Timing sensitivity on common samples")
    axes[0].legend(fontsize=8)
    errors = np.sort(held_out.position_error_m)
    axes[1].plot(errors, np.arange(1, len(errors)+1)/len(errors), color="#178f87")
    axes[1].set(xlabel="Withheld-point position difference (m)", ylabel="Empirical cumulative probability", title="(b) 0.5 Hz to 1 Hz reconstruction check")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.savefig(OUT / "sensitivity_and_interpolation.png", dpi=200)
    fig.savefig(OUT / "sensitivity_and_interpolation.pdf")
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("OUTPUT:", OUT)


if __name__ == "__main__":
    main()
