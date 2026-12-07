# build_real_rtk_compensated_cnn_tdoa_dataset.py
# =========================================================
# 固定点位 + RTK漂移补偿 的真实32通道 CNN-TDOA 数据集制作脚本
#
# 支持：
# 1. 直接读取原始RTK经纬度CSV：
#       pc_time, lat_nmea, lat_dir, lon_nmea, lon_dir, quality, sats, hdop, alt_m ...
#
# 2. 自动将 NMEA 经纬度转换为局部 ENU，再根据阵列朝向转换到阵列坐标系
#
# 3. 支持每段录音单独设置阵列朝向：
#       array_x_axis_enu_deg
#
# 4. 固定点位 + RTK漂移补偿：
#       source_xyz(t) = nominal_source_xyz + rtk_delta_xyz(t)
#
# 其中：
#   nominal_source_xyz 来自 manifest 中的 az/distance/height 或 source_xyz_m
#   rtk_delta_xyz(t) = rtk_xyz(t) - rtk_anchor
#
# 输出：
#   dataset_meta.json
#   pairs.npy
#   pair_geom.npy
#   train_000.npz / val_000.npz / test_000.npz
# =========================================================

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

try:
    from scipy import signal
except Exception as e:
    raise RuntimeError("需要安装 scipy：pip install scipy") from e


# =========================================================
# 默认参数
# =========================================================

NUM_CHANNELS = 32
DEFAULT_RADII_M = [0.142914, 0.285819, 0.371985, 0.459226]
DEFAULT_SOUND_SPEED = 343.0


# =========================================================
# 基础工具
# =========================================================

def parse_float_list(s):
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]


def parse_int_list(s):
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]


def next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def az_dist_height_to_xyz(az_deg, distance_m, height_m_rel):
    """
    阵列坐标系：
        x：阵列正前方
        y：阵列左侧
        z：竖直向上

    方位角：
        az = 0    -> 正前方
        az = +90  -> 左侧
        az = -90  -> 右侧
    """
    a = math.radians(float(az_deg))
    x = float(distance_m) * math.cos(a)
    y = float(distance_m) * math.sin(a)
    z = float(height_m_rel)
    return np.array([x, y, z], dtype=np.float32)


def xyz_to_az_el_deg(source_xyz):
    x, y, z = map(float, source_xyz)
    az = math.degrees(math.atan2(y, x))
    horizontal = math.sqrt(x * x + y * y)
    el = math.degrees(math.atan2(z, horizontal))
    return az, el


def datetime_to_seconds(dt_series):
    """
    pandas datetime -> Unix seconds。
    """
    dt = pd.to_datetime(dt_series, errors="coerce")
    ns = dt.astype("int64").to_numpy()
    return ns.astype(np.float64) / 1e9


def find_first_existing_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


# =========================================================
# NMEA / ENU / 阵列坐标转换
# =========================================================

def nmea_to_decimal(v, direction):
    """
    NMEA格式：
        纬度：ddmm.mmmm
        经度：dddmm.mmmm

    示例：
        3539.123456, N -> 35 + 39.123456/60
        13945.123456, E -> 139 + 45.123456/60
    """
    if pd.isna(v):
        return np.nan

    v = float(v)
    deg = int(v // 100)
    minutes = v - deg * 100.0
    dec = deg + minutes / 60.0

    direction = str(direction).strip().upper()
    if direction in ["S", "W"]:
        dec = -dec

    return dec


def nmea_latlon_to_local_enu(df):
    """
    将 lat_nmea/lon_nmea/alt_m 转为局部 ENU 坐标。

    注意：
    - 这里用当前 RTK 文件的中位经纬度作为局部 ENU 原点。
    - 对 rtk_mode=delta 来说，这是合适的，因为我们只使用短时间漂移量。
    - east/north/up 的绝对值本身不重要，后面还会减去 rtk_anchor。
    """
    required = ["lat_nmea", "lat_dir", "lon_nmea", "lon_dir", "alt_m"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"NMEA RTK文件缺少列: {c}")

    lat = np.array(
        [nmea_to_decimal(v, d) for v, d in zip(df["lat_nmea"], df["lat_dir"])],
        dtype=np.float64,
    )
    lon = np.array(
        [nmea_to_decimal(v, d) for v, d in zip(df["lon_nmea"], df["lon_dir"])],
        dtype=np.float64,
    )
    alt = df["alt_m"].astype(float).to_numpy(dtype=np.float64)

    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alt)
    if np.sum(ok) < 2:
        raise ValueError("NMEA RTK有效经纬度点少于2个")

    lat0 = float(np.median(lat[ok]))
    lon0 = float(np.median(lon[ok]))
    alt0 = float(np.median(alt[ok]))

    R = 6378137.0
    east_m = (lon - lon0) * math.pi / 180.0 * R * math.cos(math.radians(lat0))
    north_m = (lat - lat0) * math.pi / 180.0 * R
    up_m = alt - alt0

    enu = np.stack([east_m, north_m, up_m], axis=1)

    info = {
        "enu_origin_lat_deg": lat0,
        "enu_origin_lon_deg": lon0,
        "enu_origin_alt_m": alt0,
        "east_range_m": [float(np.nanmin(east_m)), float(np.nanmax(east_m))],
        "north_range_m": [float(np.nanmin(north_m)), float(np.nanmax(north_m))],
        "up_range_m": [float(np.nanmin(up_m)), float(np.nanmax(up_m))],
    }

    return enu, info


def enu_to_array_xyz(enu, array_x_axis_enu_deg):
    """
    ENU -> 阵列坐标系

    ENU:
        E：东
        N：北
        U：上

    阵列坐标系：
        x：阵列正前方
        y：阵列左侧
        z：向上

    array_x_axis_enu_deg:
        阵列正前方相对于 East 方向的角度，逆时针为正。

    常用：
        阵列正前方朝东：0
        阵列正前方朝北：90
        阵列正前方朝西：180 或 -180
        阵列正前方朝南：-90
    """
    if array_x_axis_enu_deg is None:
        raise ValueError(
            "RTK为 enu/nmea 格式时，必须提供 array_x_axis_enu_deg。"
            "可以在manifest每条记录里写，也可以命令行指定。"
        )

    theta = math.radians(float(array_x_axis_enu_deg))

    # 阵列 x 轴在 EN 平面的单位向量
    fx = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)

    # 阵列 y 轴是阵列左侧，相当于 x 轴逆时针旋转90度
    fy = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)

    d2 = enu[:, :2]
    x_arr = d2 @ fx
    y_arr = d2 @ fy
    z_arr = enu[:, 2]

    return np.stack([x_arr, y_arr, z_arr], axis=1)


# =========================================================
# 阵列几何
# =========================================================

def build_nominal_mic_positions(radii_m, n_spokes=8, spoke_angle_offset_deg=0.0):
    """
    默认通道顺序：
        ch = spoke_id * 4 + radial_id

    第0根辐条角度 = spoke_angle_offset_deg。
    若第0根辐条指向阵列正前方，则 spoke_angle_offset_deg = 0。
    """
    mic_xyz = []

    for s in range(n_spokes):
        az_deg = spoke_angle_offset_deg + s * 360.0 / n_spokes
        a = math.radians(az_deg)

        for r in radii_m:
            mic_xyz.append([
                float(r) * math.cos(a),
                float(r) * math.sin(a),
                0.0,
            ])

    mic_xyz = np.asarray(mic_xyz, dtype=np.float32)

    if mic_xyz.shape != (NUM_CHANNELS, 3):
        raise ValueError(f"mic_xyz shape错误: {mic_xyz.shape}")

    return mic_xyz


def load_mic_geometry_json(path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, dict):
        mic_xyz = np.asarray(obj["mic_xyz_m"], dtype=np.float32)
    else:
        mic_xyz = np.asarray(obj, dtype=np.float32)

    if mic_xyz.shape != (NUM_CHANNELS, 3):
        raise ValueError(f"mic_geometry_json shape错误: {mic_xyz.shape}")

    return mic_xyz


def apply_channel_map(mic_xyz, channel_map):
    """
    channel_map含义：
        wav通道k 对应 mic_xyz_nominal[channel_map[k]]

    不填则默认：
        wav通道k 对应 mic_xyz_nominal[k]
    """
    if channel_map is None:
        return mic_xyz

    channel_map = np.asarray(channel_map, dtype=int)
    if len(channel_map) != NUM_CHANNELS:
        raise ValueError("channel_map 必须包含32个整数")

    return mic_xyz[channel_map]


def make_pairs(mic_xyz, pair_mode, ref_channel, min_baseline_m, max_pairs):
    pairs = []

    if pair_mode == "all":
        for i in range(NUM_CHANNELS):
            for j in range(i + 1, NUM_CHANNELS):
                b = float(np.linalg.norm(mic_xyz[i] - mic_xyz[j]))
                if b >= min_baseline_m:
                    pairs.append((i, j, b))

    elif pair_mode == "long":
        for i in range(NUM_CHANNELS):
            for j in range(i + 1, NUM_CHANNELS):
                b = float(np.linalg.norm(mic_xyz[i] - mic_xyz[j]))
                if b >= min_baseline_m:
                    pairs.append((i, j, b))
        pairs.sort(key=lambda x: x[2], reverse=True)

    elif pair_mode == "ref":
        for j in range(NUM_CHANNELS):
            if j == ref_channel:
                continue
            b = float(np.linalg.norm(mic_xyz[ref_channel] - mic_xyz[j]))
            if b >= min_baseline_m:
                pairs.append((ref_channel, j, b))

    else:
        raise ValueError("pair_mode 只能是 all / long / ref")

    if max_pairs and max_pairs > 0:
        pairs = pairs[:max_pairs]

    return pairs


def build_pair_geom(mic_xyz, pairs, fs_proc, c):
    """
    pair几何特征，后续可以用于 CNN 输入 pair geometry。
    """
    feats = []

    for i, j, _ in pairs:
        vi = mic_xyz[i]
        vj = mic_xyz[j]

        dv = vj - vi
        center = 0.5 * (vi + vj)
        baseline = float(np.linalg.norm(dv))
        angle = math.atan2(float(dv[1]), float(dv[0]))
        max_tdoa_samples = baseline / c * fs_proc

        feats.append([
            float(dv[0]),
            float(dv[1]),
            float(dv[2]),
            float(center[0]),
            float(center[1]),
            float(center[2]),
            float(baseline),
            float(math.sin(angle)),
            float(math.cos(angle)),
            float(max_tdoa_samples),
        ])

    return np.asarray(feats, dtype=np.float32)


def geometric_lag_samples(source_xyz, mic_xyz, i, j, fs, c):
    """
    lag_ij = arrival_i - arrival_j
           = (dist_i - dist_j) / c * fs
    """
    di = np.linalg.norm(source_xyz - mic_xyz[i])
    dj = np.linalg.norm(source_xyz - mic_xyz[j])
    return float((di - dj) / c * fs)


# =========================================================
# audio_time.csv读取
# =========================================================

def infer_audio_t0_from_audio_time_csv(audio_time_csv):
    """
    根据录音脚本保存的 audio_time.csv 推算 wav 第0个采样点的PC时间。

    audio_time.csv 至少需要：
        pc_time_start
        sample_start
        fs
    """
    df = pd.read_csv(audio_time_csv)

    required = ["pc_time_start", "sample_start", "fs"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"{audio_time_csv} 缺少列: {c}")

    df["pc_time_start_dt"] = pd.to_datetime(df["pc_time_start"], errors="coerce")
    df = df.dropna(subset=["pc_time_start_dt"])

    if len(df) == 0:
        raise ValueError(f"{audio_time_csv} 中没有有效 pc_time_start")

    row = df.iloc[0]

    t_start = row["pc_time_start_dt"]
    sample_start = int(row["sample_start"])
    fs = float(row["fs"])

    audio_t0 = t_start - pd.to_timedelta(sample_start / fs, unit="s")
    return audio_t0, fs


# =========================================================
# RTK读取与插值
# =========================================================

def detect_rtk_coord_format(df):
    """
    根据RTK CSV列名自动判断格式。
    """
    if "lat_nmea" in df.columns and "lon_nmea" in df.columns:
        return "nmea"

    e_col = find_first_existing_col(df, ["east_m", "e_m", "enu_e", "E", "east"])
    n_col = find_first_existing_col(df, ["north_m", "n_m", "enu_n", "N", "north"])
    u_col = find_first_existing_col(df, ["up_m", "u_m", "enu_u", "U", "up", "z_m", "height_m"])
    if e_col is not None and n_col is not None and u_col is not None:
        return "enu"

    x_col = find_first_existing_col(df, ["x_m", "x", "array_x_m", "array_x"])
    y_col = find_first_existing_col(df, ["y_m", "y", "array_y_m", "array_y"])
    z_col = find_first_existing_col(df, ["z_m", "z", "array_z_m", "array_z", "height_m"])
    if x_col is not None and y_col is not None and z_col is not None:
        return "array"

    raise ValueError(
        "无法自动判断RTK格式。需要以下任意一种：\n"
        "1. NMEA: lat_nmea/lon_nmea/alt_m\n"
        "2. ENU: east_m/north_m/up_m\n"
        "3. Array: x_m/y_m/z_m"
    )


def load_rtk_csv(rtk_csv, rtk_coord, array_x_axis_enu_deg, min_quality=None, max_hdop=None):
    """
    支持四类 rtk_coord：

    auto:
        根据列名自动判断

    nmea:
        原始NMEA经纬度：
            pc_time, lat_nmea, lat_dir, lon_nmea, lon_dir, alt_m

    enu:
        局部ENU：
            east_m, north_m, up_m

    array:
        已经是阵列坐标系：
            x_m, y_m, z_m
    """
    df = pd.read_csv(rtk_csv)

    time_col = find_first_existing_col(
        df,
        ["pc_time", "time_str", "datetime", "timestamp", "local_time", "time"],
    )
    if time_col is None:
        raise ValueError(f"{rtk_csv} 找不到时间列。需要 pc_time/time_str/datetime/timestamp 等")

    df["_time_dt"] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=["_time_dt"]).copy()

    if len(df) < 2:
        raise ValueError(f"{rtk_csv} 有效RTK点少于2个，无法插值")

    # 质量过滤
    if min_quality is not None:
        q_col = find_first_existing_col(df, ["quality", "fix_quality", "rtk_quality"])
        if q_col is not None:
            df = df[df[q_col].astype(float) >= float(min_quality)]

    if max_hdop is not None:
        hdop_col = find_first_existing_col(df, ["hdop", "HDOP"])
        if hdop_col is not None:
            df = df[df[hdop_col].astype(float) <= float(max_hdop)]

    if len(df) < 2:
        raise ValueError(f"{rtk_csv} 质量过滤后有效RTK点少于2个")

    if rtk_coord == "auto":
        rtk_coord_used = detect_rtk_coord_format(df)
    else:
        rtk_coord_used = rtk_coord

    coord_info = {}

    if rtk_coord_used == "array":
        x_col = find_first_existing_col(df, ["x_m", "x", "array_x_m", "array_x"])
        y_col = find_first_existing_col(df, ["y_m", "y", "array_y_m", "array_y"])
        z_col = find_first_existing_col(df, ["z_m", "z", "array_z_m", "array_z", "height_m"])

        if x_col is None or y_col is None or z_col is None:
            raise ValueError(f"{rtk_csv} 使用array格式时，需要 x_m/y_m/z_m 或 x/y/z 列")

        xyz = df[[x_col, y_col, z_col]].astype(float).to_numpy()

    elif rtk_coord_used == "enu":
        e_col = find_first_existing_col(df, ["east_m", "e_m", "enu_e", "E", "east"])
        n_col = find_first_existing_col(df, ["north_m", "n_m", "enu_n", "N", "north"])
        u_col = find_first_existing_col(df, ["up_m", "u_m", "enu_u", "U", "up", "z_m", "height_m"])

        if e_col is None or n_col is None or u_col is None:
            raise ValueError(f"{rtk_csv} 使用enu格式时，需要 east_m/north_m/up_m 或 e_m/n_m/u_m 列")

        enu = df[[e_col, n_col, u_col]].astype(float).to_numpy()
        xyz = enu_to_array_xyz(enu, array_x_axis_enu_deg)

    elif rtk_coord_used == "nmea":
        enu, coord_info = nmea_latlon_to_local_enu(df)
        xyz = enu_to_array_xyz(enu, array_x_axis_enu_deg)

    else:
        raise ValueError("--rtk_coord 只能是 auto / array / enu / nmea")

    t_sec = datetime_to_seconds(df["_time_dt"])
    order = np.argsort(t_sec)

    t_sec = t_sec[order]
    xyz = xyz[order]

    # 去掉重复时间
    keep = np.ones(len(t_sec), dtype=bool)
    keep[1:] = np.diff(t_sec) > 1e-6

    t_sec = t_sec[keep]
    xyz = xyz[keep]

    if len(t_sec) < 2:
        raise ValueError(f"{rtk_csv} 去重后有效RTK点少于2个")

    return {
        "t_sec": t_sec.astype(np.float64),
        "xyz": xyz.astype(np.float64),
        "time_min": float(t_sec[0]),
        "time_max": float(t_sec[-1]),
        "rtk_coord_used": rtk_coord_used,
        "array_x_axis_enu_deg": None if array_x_axis_enu_deg is None else float(array_x_axis_enu_deg),
        "coord_info": coord_info,
    }


def interp_rtk_xyz(rtk_obj, query_time_pd):
    tq = query_time_pd.value / 1e9

    if tq < rtk_obj["time_min"] or tq > rtk_obj["time_max"]:
        return None

    t = rtk_obj["t_sec"]
    xyz = rtk_obj["xyz"]

    x = np.interp(tq, t, xyz[:, 0])
    y = np.interp(tq, t, xyz[:, 1])
    z = np.interp(tq, t, xyz[:, 2])

    return np.array([x, y, z], dtype=np.float32)


def compute_rtk_anchor(rtk_obj, t0_pd, t1_pd):
    t0 = t0_pd.value / 1e9
    t1 = t1_pd.value / 1e9

    t = rtk_obj["t_sec"]
    xyz = rtk_obj["xyz"]

    mask = (t >= t0) & (t <= t1)
    if np.sum(mask) < 2:
        return np.median(xyz, axis=0).astype(np.float32)

    return np.median(xyz[mask], axis=0).astype(np.float32)


# =========================================================
# 音频处理
# =========================================================

def resample_audio(x, fs_in, fs_out):
    if int(fs_in) == int(fs_out):
        return x.astype(np.float32)

    g = math.gcd(int(fs_in), int(fs_out))
    up = int(fs_out // g)
    down = int(fs_in // g)

    y = signal.resample_poly(x, up=up, down=down, axis=0)
    return y.astype(np.float32)


def bandpass_filter(x, fs, low_hz, high_hz, order=4):
    nyq = 0.5 * fs

    if low_hz is not None and low_hz <= 0:
        low_hz = None

    if high_hz is not None:
        high_hz = min(float(high_hz), nyq * 0.95)

    if low_hz is not None and high_hz is not None:
        sos = signal.butter(
            order,
            [float(low_hz) / nyq, float(high_hz) / nyq],
            btype="bandpass",
            output="sos",
        )
    elif low_hz is not None:
        sos = signal.butter(order, float(low_hz) / nyq, btype="highpass", output="sos")
    elif high_hz is not None:
        sos = signal.butter(order, float(high_hz) / nyq, btype="lowpass", output="sos")
    else:
        return x

    try:
        return signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)
    except ValueError:
        return signal.sosfilt(sos, x, axis=0).astype(np.float32)


def read_audio_segment(wav_path, start_sec, end_sec):
    x, fs = sf.read(str(wav_path), dtype="float32", always_2d=True)

    if x.shape[1] != NUM_CHANNELS:
        raise ValueError(f"{wav_path} 通道数为 {x.shape[1]}，不是32通道")

    n = x.shape[0]

    s0 = int(round(float(start_sec) * fs)) if start_sec and start_sec > 0 else 0

    if end_sec and end_sec > 0:
        s1 = min(n, int(round(float(end_sec) * fs)))
    else:
        s1 = n

    if s1 <= s0:
        raise ValueError(f"{wav_path} 裁剪后为空，请检查 start_sec/end_sec")

    return x[s0:s1, :], fs, s0, s1


def preprocess_audio(wav_path, start_sec, end_sec, fs_proc, band_low_hz, band_high_hz):
    x, fs_in, s0_in, s1_in = read_audio_segment(wav_path, start_sec, end_sec)

    x = x - np.mean(x, axis=0, keepdims=True)
    x = resample_audio(x, fs_in, fs_proc)
    x = bandpass_filter(x, fs_proc, band_low_hz, band_high_hz)
    x = x - np.mean(x, axis=0, keepdims=True)

    return x.astype(np.float32), fs_in, s0_in, s1_in


# =========================================================
# GCC multi-alpha
# =========================================================

def gcc_multi_alpha_feature(xi, xj, alpha_list, max_lag, eps=1e-12):
    """
    输出 shape = [n_alpha, 2*max_lag+1]

    alpha = 1.0 -> PHAT
    alpha = 0.0 -> 普通互相关
    """
    xi = np.asarray(xi, dtype=np.float64)
    xj = np.asarray(xj, dtype=np.float64)

    xi = xi - np.mean(xi)
    xj = xj - np.mean(xj)

    nfft = next_pow2(len(xi) + len(xj))

    Xi = np.fft.rfft(xi, nfft)
    Xj = np.fft.rfft(xj, nfft)

    R = Xi * np.conj(Xj)
    mag = np.abs(R)

    feats = []

    for alpha in alpha_list:
        if float(alpha) == 0.0:
            Rw = R
        else:
            Rw = R / np.maximum(mag ** float(alpha), eps)

        cc_full = np.fft.irfft(Rw, nfft)
        cc = np.concatenate([cc_full[-max_lag:], cc_full[:max_lag + 1]])
        cc = np.real(cc).astype(np.float32)

        cc = cc - np.mean(cc)
        std = float(np.std(cc))
        if std > 1e-8:
            cc = cc / std

        cc = np.clip(cc, -8.0, 8.0)
        feats.append(cc)

    return np.stack(feats, axis=0).astype(np.float32)


def gaussian_soft_label(lag_float, lag_grid, sigma):
    y = np.exp(-0.5 * ((lag_grid - lag_float) / sigma) ** 2)
    s = float(np.sum(y))

    if s <= 1e-12:
        idx = int(np.argmin(np.abs(lag_grid - lag_float)))
        y[:] = 0.0
        y[idx] = 1.0
    else:
        y = y / s

    return y.astype(np.float32)


def estimate_reliability_from_feature(feat, lag_float, lag_grid, alpha_list, rel_sigma_samples=2.0):
    """
    pair reliability 伪标签。
    第一版可以先保存，不一定马上参与训练。
    """
    alpha_arr = np.asarray(alpha_list, dtype=float)
    phat_idx = int(np.argmin(np.abs(alpha_arr - 1.0)))

    row = feat[phat_idx]
    peak_idx = int(np.argmax(row))
    peak_lag = float(lag_grid[peak_idx])

    lag_err = abs(peak_lag - lag_float)
    rel_lag = math.exp(-0.5 * (lag_err / rel_sigma_samples) ** 2)

    sorted_vals = np.sort(row)
    peak = float(sorted_vals[-1])
    second = float(sorted_vals[-2]) if len(sorted_vals) >= 2 else 0.0
    margin = peak - second

    rel_peak = 1.0 / (1.0 + math.exp(-margin))
    rel = rel_lag * rel_peak
    return float(max(0.0, min(1.0, rel)))


# =========================================================
# manifest
# =========================================================

def load_manifest(path):
    """
    manifest 示例：

    [
      {
        "name": "az_m90_d4_h2_array_north",
        "split": "train",

        "wav": "real_uav_records/xxx.wav",
        "audio_time_csv": "real_uav_records/xxx_audio_time.csv",
        "rtk_csv": "rtk_records/12_6.csv",

        "rtk_format": "nmea",

        "az_deg": -90,
        "distance_m": 4.0,
        "height_m_rel": 2.5,

        "array_x_axis_enu_deg": 90,

        "start_sec": 5.0,
        "end_sec": 55.0
      }
    ]
    """
    path = Path(path)

    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)

    if not isinstance(items, list):
        raise ValueError("manifest 必须是 list")

    out = []
    base_dir = path.parent

    for idx, it in enumerate(items):
        wav = Path(it["wav"])
        if not wav.is_absolute():
            wav = base_dir / wav

        audio_time_csv = Path(it["audio_time_csv"])
        if not audio_time_csv.is_absolute():
            audio_time_csv = base_dir / audio_time_csv

        rtk_csv = Path(it["rtk_csv"])
        if not rtk_csv.is_absolute():
            rtk_csv = base_dir / rtk_csv

        if "source_xyz_m" in it and it["source_xyz_m"] is not None:
            nominal_source_xyz = np.asarray(it["source_xyz_m"], dtype=np.float32)
        else:
            nominal_source_xyz = az_dist_height_to_xyz(
                az_deg=float(it["az_deg"]),
                distance_m=float(it["distance_m"]),
                height_m_rel=float(it.get("height_m_rel", 0.0)),
            )

        if nominal_source_xyz.shape != (3,):
            raise ValueError(f"第{idx}项 source_xyz_m 格式错误")

        array_x_axis_enu_deg = it.get("array_x_axis_enu_deg", None)
        if array_x_axis_enu_deg is not None:
            array_x_axis_enu_deg = float(array_x_axis_enu_deg)

        out.append({
            "file_index": idx,
            "name": it.get("name", f"file_{idx:03d}"),
            "split": it.get("split", "train").strip().lower(),
            "wav": wav,
            "audio_time_csv": audio_time_csv,
            "rtk_csv": rtk_csv,
            "rtk_format": str(it.get("rtk_format", "auto")).strip().lower(),
            "array_x_axis_enu_deg": array_x_axis_enu_deg,
            "nominal_source_xyz": nominal_source_xyz,
            "start_sec": float(it.get("start_sec", 0.0)),
            "end_sec": float(it.get("end_sec", 0.0)),
            "raw": it,
        })

    return out


def assign_splits_if_missing(items, seed=1234, train_ratio=0.7, val_ratio=0.15):
    has_split = any(it["split"] in ("train", "val", "test") for it in items)

    if has_split:
        for it in items:
            if it["split"] not in ("train", "val", "test"):
                it["split"] = "train"
        return items

    rng = random.Random(seed)
    idxs = list(range(len(items)))
    rng.shuffle(idxs)

    n = len(items)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0

    train_set = set(idxs[:n_train])
    val_set = set(idxs[n_train:n_train + n_val])
    test_set = set(idxs[n_train + n_val:])

    for k, it in enumerate(items):
        if k in train_set:
            it["split"] = "train"
        elif k in val_set:
            it["split"] = "val"
        else:
            it["split"] = "test"

    return items


# =========================================================
# shard writer
# =========================================================

class ShardWriter:
    def __init__(self, out_dir, shard_size):
        self.out_dir = Path(out_dir)
        self.shard_size = int(shard_size)

        self.buffers = {
            "train": self._new_buffer(),
            "val": self._new_buffer(),
            "test": self._new_buffer(),
        }

        self.shard_counts = {"train": 0, "val": 0, "test": 0}
        self.sample_counts = {"train": 0, "val": 0, "test": 0}

    def _new_buffer(self):
        return {
            "X_gcc": [],
            "y_class": [],
            "y_soft": [],
            "y_lag_float": [],
            "y_reliability": [],
            "pair_index": [],
            "file_index": [],
            "win_start_sample": [],
            "win_center_sec": [],
            "win_center_pc_time": [],
            "source_xyz_m": [],
            "nominal_source_xyz_m": [],
            "rtk_xyz_m": [],
            "rtk_delta_xyz_m": [],
            "az_el_deg": [],
        }

    def add(self, split, sample):
        if split not in self.buffers:
            raise ValueError(f"未知split: {split}，必须是 train/val/test")

        buf = self.buffers[split]
        for k, v in sample.items():
            buf[k].append(v)

        self.sample_counts[split] += 1

        if len(buf["y_class"]) >= self.shard_size:
            self.flush(split)

    def flush(self, split):
        buf = self.buffers[split]
        n = len(buf["y_class"])

        if n == 0:
            return

        shard_id = self.shard_counts[split]
        path = self.out_dir / f"{split}_{shard_id:03d}.npz"

        np.savez_compressed(
            path,
            X_gcc=np.asarray(buf["X_gcc"], dtype=np.float16),
            y_class=np.asarray(buf["y_class"], dtype=np.int64),
            y_soft=np.asarray(buf["y_soft"], dtype=np.float16),
            y_lag_float=np.asarray(buf["y_lag_float"], dtype=np.float32),
            y_reliability=np.asarray(buf["y_reliability"], dtype=np.float32),
            pair_index=np.asarray(buf["pair_index"], dtype=np.int32),
            file_index=np.asarray(buf["file_index"], dtype=np.int32),
            win_start_sample=np.asarray(buf["win_start_sample"], dtype=np.int64),
            win_center_sec=np.asarray(buf["win_center_sec"], dtype=np.float32),
            win_center_pc_time=np.asarray(buf["win_center_pc_time"], dtype=object),
            source_xyz_m=np.asarray(buf["source_xyz_m"], dtype=np.float32),
            nominal_source_xyz_m=np.asarray(buf["nominal_source_xyz_m"], dtype=np.float32),
            rtk_xyz_m=np.asarray(buf["rtk_xyz_m"], dtype=np.float32),
            rtk_delta_xyz_m=np.asarray(buf["rtk_delta_xyz_m"], dtype=np.float32),
            az_el_deg=np.asarray(buf["az_el_deg"], dtype=np.float32),
        )

        print(f"[SAVE] {path} | N={n}", flush=True)

        self.shard_counts[split] += 1
        self.buffers[split] = self._new_buffer()

    def close(self):
        for sp in ["train", "val", "test"]:
            self.flush(sp)


# =========================================================
# 主函数
# =========================================================

def main():
    ap = argparse.ArgumentParser(description="固定点位 + RTK漂移补偿 制作 CNN-TDOA 数据集")

    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="real_rtk_comp_cnn_tdoa_dataset")

    # RTK
    ap.add_argument(
        "--rtk_coord",
        type=str,
        default="auto",
        choices=["auto", "array", "enu", "nmea"],
        help="RTK坐标格式。auto表示优先根据manifest/列名自动判断",
    )
    ap.add_argument(
        "--array_x_axis_enu_deg",
        type=float,
        default=None,
        help="全局阵列朝向。若manifest每条记录有array_x_axis_enu_deg，可不填。朝东=0，朝北=90，朝西=180，朝南=-90。",
    )
    ap.add_argument("--rtk_mode", type=str, default="delta", choices=["delta", "absolute"])
    ap.add_argument("--min_quality", type=float, default=None)
    ap.add_argument("--max_hdop", type=float, default=None)
    ap.add_argument(
        "--max_rtk_delta_m",
        type=float,
        default=1.5,
        help="RTK相对中位点水平漂移超过该值的窗口剔除，默认1.5m",
    )

    # 音频/GCC
    ap.add_argument("--fs_proc", type=int, default=16000)
    ap.add_argument("--seg_dur", type=float, default=0.8)
    ap.add_argument("--seg_hop", type=float, default=0.4)
    ap.add_argument("--max_lag", type=int, default=48)
    ap.add_argument(
        "--alpha_list",
        type=str,
        default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
    )
    ap.add_argument("--band_low_hz", type=float, default=80.0)
    ap.add_argument("--band_high_hz", type=float, default=6000.0)

    # 阵列
    ap.add_argument("--mic_geometry_json", type=str, default="")
    ap.add_argument("--radii_m", type=str, default=",".join(str(x) for x in DEFAULT_RADII_M))
    ap.add_argument("--spoke_angle_offset_deg", type=float, default=0.0)
    ap.add_argument("--channel_map", type=str, default="")

    # pair
    ap.add_argument("--pair_mode", type=str, default="long", choices=["all", "long", "ref"])
    ap.add_argument("--ref_channel", type=int, default=0)
    ap.add_argument("--min_baseline_m", type=float, default=0.08)
    ap.add_argument("--max_pairs", type=int, default=160)
    ap.add_argument("--pairs_per_window", type=int, default=64)

    # 标签
    ap.add_argument("--soft_sigma_samples", type=float, default=1.5)
    ap.add_argument("--rel_sigma_samples", type=float, default=2.0)
    ap.add_argument("--sound_speed", type=float, default=DEFAULT_SOUND_SPEED)

    # 质量控制
    ap.add_argument("--min_rms", type=float, default=1e-5)
    ap.add_argument("--skip_first_windows", type=int, default=0)
    ap.add_argument("--max_windows_per_file", type=int, default=0)

    # 输出
    ap.add_argument("--shard_size", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=1234)

    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    alpha_list = parse_float_list(args.alpha_list)
    lag_grid = np.arange(-args.max_lag, args.max_lag + 1, dtype=np.float32)

    # -----------------------------------------------------
    # 阵列几何
    # -----------------------------------------------------
    if args.mic_geometry_json:
        mic_xyz_nominal = load_mic_geometry_json(args.mic_geometry_json)
        geometry_source = args.mic_geometry_json
    else:
        mic_xyz_nominal = build_nominal_mic_positions(
            radii_m=parse_float_list(args.radii_m),
            n_spokes=8,
            spoke_angle_offset_deg=args.spoke_angle_offset_deg,
        )
        geometry_source = "nominal_geometry"

    channel_map = parse_int_list(args.channel_map) if args.channel_map.strip() else None
    mic_xyz = apply_channel_map(mic_xyz_nominal, channel_map)

    pairs = make_pairs(
        mic_xyz=mic_xyz,
        pair_mode=args.pair_mode,
        ref_channel=args.ref_channel,
        min_baseline_m=args.min_baseline_m,
        max_pairs=args.max_pairs,
    )

    pair_geom = build_pair_geom(mic_xyz=mic_xyz, pairs=pairs, fs_proc=args.fs_proc, c=args.sound_speed)
    pairs_arr = np.asarray([[i, j, b] for i, j, b in pairs], dtype=np.float32)

    np.save(out_dir / "pairs.npy", pairs_arr)
    np.save(out_dir / "pair_geom.npy", pair_geom)

    # -----------------------------------------------------
    # manifest
    # -----------------------------------------------------
    items = load_manifest(args.manifest)
    items = assign_splits_if_missing(items, seed=args.seed)

    seg_len = int(round(args.seg_dur * args.fs_proc))
    hop_len = int(round(args.seg_hop * args.fs_proc))

    writer = ShardWriter(out_dir, args.shard_size)

    print("=" * 80)
    print("Build RTK compensated CNN-TDOA dataset")
    print(f"manifest        : {args.manifest}")
    print(f"out_dir         : {out_dir}")
    print(f"rtk_coord       : {args.rtk_coord}")
    print(f"rtk_mode        : {args.rtk_mode}")
    print(f"fs_proc         : {args.fs_proc}")
    print(f"seg_dur/hop     : {args.seg_dur} / {args.seg_hop}")
    print(f"max_lag         : {args.max_lag}")
    print(f"num_pairs       : {len(pairs)}")
    print(f"pairs_per_window: {args.pairs_per_window}")
    print(f"geometry_source : {geometry_source}")
    print("=" * 80)

    file_summaries = []

    for item in items:
        wav_path = item["wav"]
        split = item["split"]
        nominal_source_xyz = item["nominal_source_xyz"].astype(np.float32)

        # 每条录音自己的阵列朝向
        item_array_x_axis_enu_deg = item.get("array_x_axis_enu_deg", None)
        if item_array_x_axis_enu_deg is None:
            item_array_x_axis_enu_deg = args.array_x_axis_enu_deg

        # 每条录音自己的RTK格式
        if args.rtk_coord == "auto":
            item_rtk_coord = item.get("rtk_format", "auto")
        else:
            item_rtk_coord = args.rtk_coord

        if item_rtk_coord in ["enu", "nmea", "auto"] and item_array_x_axis_enu_deg is None:
            raise ValueError(
                f"{item['name']} 需要 array_x_axis_enu_deg。"
                "请在manifest里写入阵列朝向，或命令行指定 --array_x_axis_enu_deg。"
            )

        print("\n" + "-" * 80)
        print(f"[FILE] {item['name']}")
        print(f"       wav             : {wav_path}")
        print(f"       audio_time_csv  : {item['audio_time_csv']}")
        print(f"       rtk_csv         : {item['rtk_csv']}")
        print(f"       split           : {split}")
        print(f"       rtk_format      : {item_rtk_coord}")
        print(f"       array_x_axis    : {item_array_x_axis_enu_deg}")
        print(f"       nominal_source  : {nominal_source_xyz.tolist()}")
        print("-" * 80)

        audio_t0, audio_fs_from_csv = infer_audio_t0_from_audio_time_csv(item["audio_time_csv"])

        x, fs_in, s0_in, s1_in = preprocess_audio(
            wav_path=wav_path,
            start_sec=item["start_sec"],
            end_sec=item["end_sec"],
            fs_proc=args.fs_proc,
            band_low_hz=args.band_low_hz,
            band_high_hz=args.band_high_hz,
        )

        rtk_obj = load_rtk_csv(
            rtk_csv=item["rtk_csv"],
            rtk_coord=item_rtk_coord,
            array_x_axis_enu_deg=item_array_x_axis_enu_deg,
            min_quality=args.min_quality,
            max_hdop=args.max_hdop,
        )

        n = x.shape[0]
        if n < seg_len:
            print(f"[WARN] 文件太短，跳过：{wav_path}")
            continue

        crop_start_sec = s0_in / float(fs_in)
        crop_end_sec = s1_in / float(fs_in)

        crop_t0 = audio_t0 + pd.to_timedelta(crop_start_sec, unit="s")
        crop_t1 = audio_t0 + pd.to_timedelta(crop_end_sec, unit="s")

        rtk_anchor = compute_rtk_anchor(rtk_obj, crop_t0, crop_t1)

        starts = list(range(0, n - seg_len + 1, hop_len))

        if args.skip_first_windows > 0:
            starts = starts[args.skip_first_windows:]

        if args.max_windows_per_file and args.max_windows_per_file > 0:
            starts = starts[:args.max_windows_per_file]

        n_added = 0
        n_skip_rms = 0
        n_skip_rtk_time = 0
        n_skip_rtk_delta = 0
        n_skip_lag_range = 0

        rtk_delta_norms = []

        for widx, s0 in enumerate(starts):
            s1 = s0 + seg_len
            xw = x[s0:s1, :]

            rms_all = float(np.sqrt(np.mean(xw * xw)))
            if rms_all < args.min_rms:
                n_skip_rms += 1
                continue

            center_sec_in_crop = (s0 + 0.5 * seg_len) / float(args.fs_proc)
            center_sec_in_wav = crop_start_sec + center_sec_in_crop
            center_pc_time = audio_t0 + pd.to_timedelta(center_sec_in_wav, unit="s")

            rtk_xyz = interp_rtk_xyz(rtk_obj, center_pc_time)
            if rtk_xyz is None:
                n_skip_rtk_time += 1
                continue

            rtk_delta = rtk_xyz - rtk_anchor
            rtk_delta_norm_xy = float(np.linalg.norm(rtk_delta[:2]))
            rtk_delta_norms.append(rtk_delta_norm_xy)

            if rtk_delta_norm_xy > args.max_rtk_delta_m:
                n_skip_rtk_delta += 1
                continue

            if args.rtk_mode == "delta":
                source_xyz = nominal_source_xyz + rtk_delta.astype(np.float32)
            else:
                source_xyz = rtk_xyz.astype(np.float32)

            az, el = xyz_to_az_el_deg(source_xyz)
            az_el = np.array([az, el], dtype=np.float32)

            valid_pair_indices = []
            for pidx, (i, j, _) in enumerate(pairs):
                lag_float = geometric_lag_samples(
                    source_xyz=source_xyz,
                    mic_xyz=mic_xyz,
                    i=i,
                    j=j,
                    fs=args.fs_proc,
                    c=args.sound_speed,
                )

                if -args.max_lag <= lag_float <= args.max_lag:
                    valid_pair_indices.append(pidx)

            if not valid_pair_indices:
                n_skip_lag_range += 1
                continue

            if args.pairs_per_window and args.pairs_per_window > 0:
                if args.pairs_per_window < len(valid_pair_indices):
                    chosen_pairs = rng.sample(valid_pair_indices, args.pairs_per_window)
                else:
                    chosen_pairs = list(valid_pair_indices)
            else:
                chosen_pairs = list(valid_pair_indices)

            for pidx in chosen_pairs:
                i, j, _ = pairs[pidx]

                lag_float = geometric_lag_samples(
                    source_xyz=source_xyz,
                    mic_xyz=mic_xyz,
                    i=i,
                    j=j,
                    fs=args.fs_proc,
                    c=args.sound_speed,
                )

                if lag_float < -args.max_lag or lag_float > args.max_lag:
                    continue

                xi = xw[:, i]
                xj = xw[:, j]

                rms_pair = float(np.sqrt(0.5 * (np.mean(xi * xi) + np.mean(xj * xj))))
                if rms_pair < args.min_rms:
                    continue

                feat = gcc_multi_alpha_feature(
                    xi=xi,
                    xj=xj,
                    alpha_list=alpha_list,
                    max_lag=args.max_lag,
                )

                y_soft = gaussian_soft_label(
                    lag_float=lag_float,
                    lag_grid=lag_grid,
                    sigma=args.soft_sigma_samples,
                )

                y_class = int(np.argmin(np.abs(lag_grid - lag_float)))

                reliability = estimate_reliability_from_feature(
                    feat=feat,
                    lag_float=lag_float,
                    lag_grid=lag_grid,
                    alpha_list=alpha_list,
                    rel_sigma_samples=args.rel_sigma_samples,
                )

                sample = {
                    "X_gcc": feat.astype(np.float16),
                    "y_class": y_class,
                    "y_soft": y_soft.astype(np.float16),
                    "y_lag_float": float(lag_float),
                    "y_reliability": float(reliability),
                    "pair_index": int(pidx),
                    "file_index": int(item["file_index"]),
                    "win_start_sample": int(s0),
                    "win_center_sec": float(center_sec_in_wav),
                    "win_center_pc_time": str(center_pc_time),
                    "source_xyz_m": source_xyz.astype(np.float32),
                    "nominal_source_xyz_m": nominal_source_xyz.astype(np.float32),
                    "rtk_xyz_m": rtk_xyz.astype(np.float32),
                    "rtk_delta_xyz_m": rtk_delta.astype(np.float32),
                    "az_el_deg": az_el.astype(np.float32),
                }

                writer.add(split, sample)
                n_added += 1

            if (widx + 1) % 20 == 0:
                print(
                    f"       windows {widx + 1}/{len(starts)} | "
                    f"added={n_added} | "
                    f"skip_rtk_time={n_skip_rtk_time}",
                    flush=True,
                )

        if len(rtk_delta_norms) > 0:
            rtk_delta_norms_arr = np.asarray(rtk_delta_norms, dtype=float)
            rtk_delta_xy_summary = {
                "median_m": float(np.median(rtk_delta_norms_arr)),
                "p90_m": float(np.percentile(rtk_delta_norms_arr, 90)),
                "max_m": float(np.max(rtk_delta_norms_arr)),
            }
        else:
            rtk_delta_xy_summary = {"median_m": None, "p90_m": None, "max_m": None}

        file_summaries.append({
            "file_index": int(item["file_index"]),
            "name": item["name"],
            "split": split,
            "wav": str(wav_path),
            "audio_time_csv": str(item["audio_time_csv"]),
            "rtk_csv": str(item["rtk_csv"]),
            "rtk_coord_used": rtk_obj.get("rtk_coord_used", item_rtk_coord),
            "array_x_axis_enu_deg": None if item_array_x_axis_enu_deg is None else float(item_array_x_axis_enu_deg),
            "coord_info": rtk_obj.get("coord_info", {}),
            "fs_in": int(fs_in),
            "fs_proc": int(args.fs_proc),
            "audio_t0": str(audio_t0),
            "crop_start_sec": float(crop_start_sec),
            "crop_end_sec": float(crop_end_sec),
            "nominal_source_xyz_m": nominal_source_xyz.tolist(),
            "rtk_anchor_xyz_m": rtk_anchor.astype(float).tolist(),
            "rtk_delta_xy_summary": rtk_delta_xy_summary,
            "num_windows": int(len(starts)),
            "num_added_pair_samples": int(n_added),
            "skip_rms": int(n_skip_rms),
            "skip_rtk_time": int(n_skip_rtk_time),
            "skip_rtk_delta": int(n_skip_rtk_delta),
            "skip_lag_range": int(n_skip_lag_range),
        })

        print(
            f"[DONE] {item['name']} | added={n_added} | "
            f"skip_rtk_time={n_skip_rtk_time} | "
            f"skip_rtk_delta={n_skip_rtk_delta} | "
            f"rtk_delta_xy={rtk_delta_xy_summary}",
            flush=True,
        )

    writer.close()

    meta = {
        "task": "fixed_point_with_rtk_compensated_cnn_tdoa_dataset",
        "manifest": str(args.manifest),
        "out_dir": str(out_dir),
        "num_channels": NUM_CHANNELS,
        "rtk_coord_global": args.rtk_coord,
        "rtk_mode": args.rtk_mode,
        "array_x_axis_enu_deg_global": None if args.array_x_axis_enu_deg is None else float(args.array_x_axis_enu_deg),
        "max_rtk_delta_m": float(args.max_rtk_delta_m),
        "fs_proc": int(args.fs_proc),
        "seg_dur": float(args.seg_dur),
        "seg_hop": float(args.seg_hop),
        "seg_len_samples": int(seg_len),
        "hop_len_samples": int(hop_len),
        "max_lag": int(args.max_lag),
        "lag_grid": lag_grid.astype(float).tolist(),
        "alpha_list": [float(a) for a in alpha_list],
        "band_low_hz": float(args.band_low_hz),
        "band_high_hz": float(args.band_high_hz),
        "soft_sigma_samples": float(args.soft_sigma_samples),
        "rel_sigma_samples": float(args.rel_sigma_samples),
        "sound_speed": float(args.sound_speed),
        "geometry_source": geometry_source,
        "mic_xyz_m": mic_xyz.astype(float).tolist(),
        "channel_map": channel_map if channel_map is not None else list(range(NUM_CHANNELS)),
        "pair_mode": args.pair_mode,
        "num_pairs": int(len(pairs)),
        "pairs_per_window": int(args.pairs_per_window),
        "min_baseline_m": float(args.min_baseline_m),
        "max_pairs": int(args.max_pairs),
        "pair_geom_fields": [
            "dx",
            "dy",
            "dz",
            "center_x",
            "center_y",
            "center_z",
            "baseline",
            "sin_pair_angle",
            "cos_pair_angle",
            "max_tdoa_samples",
        ],
        "shard_counts": writer.shard_counts,
        "sample_counts": writer.sample_counts,
        "files": file_summaries,
        "npz_keys": [
            "X_gcc",
            "y_class",
            "y_soft",
            "y_lag_float",
            "y_reliability",
            "pair_index",
            "file_index",
            "win_start_sample",
            "win_center_sec",
            "win_center_pc_time",
            "source_xyz_m",
            "nominal_source_xyz_m",
            "rtk_xyz_m",
            "rtk_delta_xyz_m",
            "az_el_deg",
        ],
        "usage_note": (
            "rtk_mode=delta时，source_xyz=nominal_source_xyz + rtk_xyz - rtk_anchor。"
            "当rtk_format=nmea时，脚本会自动将lat_nmea/lon_nmea/alt_m转换为局部ENU，"
            "再按array_x_axis_enu_deg转换到阵列坐标系。"
        ),
    }

    with open(out_dir / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("RTK补偿数据集制作完成")
    print(f"out_dir       : {out_dir}")
    print(f"pairs.npy     : {out_dir / 'pairs.npy'}")
    print(f"pair_geom.npy : {out_dir / 'pair_geom.npy'}")
    print(f"meta          : {out_dir / 'dataset_meta.json'}")
    print(f"sample_counts : {writer.sample_counts}")
    print(f"shard_counts  : {writer.shard_counts}")
    print("=" * 80)


if __name__ == "__main__":
    main()
