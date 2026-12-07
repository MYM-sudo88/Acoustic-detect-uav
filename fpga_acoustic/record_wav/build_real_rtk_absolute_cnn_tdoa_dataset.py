# build_real_rtk_absolute_cnn_tdoa_dataset.py
# =========================================================
# 完整依赖 RTK 的真实 32 通道 CNN-TDOA 数据集制作脚本
#
# 与“固定点位 + RTK漂移补偿”版本不同：
#   本脚本不再使用 nominal_source_xyz + rtk_delta 作为标签，
#   而是直接用：
#       source_xyz_array(t) = R_enu_to_array * [uav_rtk_enu(t) - array_center_enu]
#                             + source_offset_array
#
# 你需要提供：
#   1) UAV RTK 文件：每段录音对应的 rtk_csv
#   2) 阵列中心 RTK 位置：推荐通过命令行全局指定，无需写入 manifest
#   3) 阵列朝向：array_x_axis_enu_deg
#   4) 可选：RTK天线到声源中心的偏移 source_offset_array_m
#
# 支持 RTK 格式：
#   nmea:  pc_time, lat_nmea, lat_dir, lon_nmea, lon_dir, alt_m
#   enu:   pc_time, east_m, north_m, up_m
#   array: pc_time, x_m, y_m, z_m  # 已经是阵列坐标系，可直接使用
#
# 本版改动：
#   - 不要求 manifest 中写 array_center_rtk_csv，可由 --array_center_rtk_csv 统一传入
#   - 支持 --array_center_alt_offset_m 修正阵列中心RTK高度
#   - 使用 read_csv_robust() 读取 CSV，减少编码/乱码导致的读取失败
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
from typing import Dict, Optional, Tuple
from io import StringIO

import numpy as np
import pandas as pd
import soundfile as sf

try:
    from scipy import signal
except Exception as e:
    raise RuntimeError("需要安装 scipy：pip install scipy") from e


NUM_CHANNELS = 32
DEFAULT_RADII_M = [0.142914, 0.285819, 0.371985, 0.459226]
DEFAULT_SOUND_SPEED = 343.0


# =========================================================
# 基础工具
# =========================================================

def parse_float_list(s, default=None):
    if s is None:
        return default
    if isinstance(s, (list, tuple, np.ndarray)):
        return [float(x) for x in s]
    txt = str(s).strip()
    if txt == "":
        return default
    return [float(x.strip()) for x in txt.split(",") if x.strip()]


def parse_int_list(s):
    txt = str(s).strip()
    if txt == "":
        return None
    return [int(x.strip()) for x in txt.split(",") if x.strip()]


def next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def az_dist_height_to_xyz(az_deg, distance_m, height_m_rel):
    """
    阵列坐标系：x 正前方，y 左侧，z 向上。
    这里只用于诊断 expected/nominal，不作为 absolute RTK 标签来源。
    """
    a = math.radians(float(az_deg))
    return np.array([
        float(distance_m) * math.cos(a),
        float(distance_m) * math.sin(a),
        float(height_m_rel),
    ], dtype=np.float32)


def xyz_to_az_el_deg(source_xyz):
    x, y, z = map(float, source_xyz)
    az = math.degrees(math.atan2(y, x))
    horizontal = math.sqrt(x * x + y * y)
    el = math.degrees(math.atan2(z, horizontal))
    return az, el


def datetime_to_seconds(dt_series):
    dt = pd.to_datetime(dt_series, errors="coerce")
    ns = dt.astype("int64").to_numpy()
    return ns.astype(np.float64) / 1e9


def find_first_existing_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def as_float_or_none(v):
    if v is None:
        return None
    if isinstance(v, str) and v.strip() == "":
        return None
    return float(v)


def read_csv_robust(path, **kwargs):
    """
    稳健读取 CSV，兼容 utf-8-sig / gbk / gb18030 / utf-16，
    并在少量乱码行存在时尽量跳过坏行。
    """
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb18030", "utf-16", "utf-16le", "utf-16be"]
    last_err = None

    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError as e:
            last_err = e
        except pd.errors.ParserError as e:
            try:
                return pd.read_csv(path, encoding=enc, engine="python", on_bad_lines="skip", **kwargs)
            except Exception as e2:
                last_err = e2
        except Exception as e:
            last_err = e

    try:
        with open(path, "rb") as f:
            raw = f.read()
        text = raw.decode("utf-8", errors="replace")
        return pd.read_csv(StringIO(text), engine="python", on_bad_lines="skip", **kwargs)
    except Exception as e:
        raise RuntimeError(
            f"无法读取CSV文件: {path}\n"
            f"已尝试编码: {encodings}\n"
            f"最后错误: {repr(last_err)}\n"
            f"兜底错误: {repr(e)}"
        )


# =========================================================
# NMEA / WGS84 / ENU / 阵列坐标转换
# =========================================================

def nmea_to_decimal(v, direction):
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


def nmea_field_to_decimal(obj: Dict, prefix: str):
    """
    prefix='array_center_lat' 时，支持：
      array_center_lat_deg
      或 array_center_lat_nmea + array_center_lat_dir
    """
    deg_key = f"{prefix}_deg"
    nmea_key = f"{prefix}_nmea"
    dir_key = f"{prefix}_dir"
    if deg_key in obj and obj[deg_key] not in [None, ""]:
        return float(obj[deg_key])
    if nmea_key in obj and dir_key in obj and obj[nmea_key] not in [None, ""]:
        return nmea_to_decimal(obj[nmea_key], obj[dir_key])
    return None


def geodetic_to_ecef(lat_deg, lon_deg, h_m):
    """WGS84 geodetic -> ECEF."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    lat = math.radians(float(lat_deg))
    lon = math.radians(float(lon_deg))
    h = float(h_m)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)
    N = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    x = (N + h) * cos_lat * cos_lon
    y = (N + h) * cos_lat * sin_lon
    z = (N * (1.0 - e2) + h) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def geodetic_arrays_to_enu(lat_deg, lon_deg, h_m, lat0_deg, lon0_deg, h0_m):
    """经纬高数组 -> 以 array center 为原点的 ENU。"""
    ref = geodetic_to_ecef(lat0_deg, lon0_deg, h0_m)
    lat0 = math.radians(float(lat0_deg))
    lon0 = math.radians(float(lon0_deg))
    sin_lat0 = math.sin(lat0)
    cos_lat0 = math.cos(lat0)
    sin_lon0 = math.sin(lon0)
    cos_lon0 = math.cos(lon0)

    # ECEF -> ENU 旋转矩阵
    R = np.array([
        [-sin_lon0,              cos_lon0,             0.0],
        [-sin_lat0*cos_lon0,    -sin_lat0*sin_lon0,    cos_lat0],
        [ cos_lat0*cos_lon0,     cos_lat0*sin_lon0,    sin_lat0],
    ], dtype=np.float64)

    out = []
    for la, lo, h in zip(lat_deg, lon_deg, h_m):
        p = geodetic_to_ecef(la, lo, h)
        out.append(R @ (p - ref))
    return np.asarray(out, dtype=np.float64)


def enu_to_array_xyz(enu, array_x_axis_enu_deg):
    """
    ENU -> 阵列坐标系。
    array_x_axis_enu_deg：阵列 x 正前方相对 East 的角度，逆时针为正。
      朝东=0，朝北=90，朝西=180，朝南=-90。
    """
    if array_x_axis_enu_deg is None:
        raise ValueError("ENU/NMEA 转阵列坐标必须提供 array_x_axis_enu_deg")
    theta = math.radians(float(array_x_axis_enu_deg))
    fx = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    fy = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
    d2 = enu[:, :2]
    x_arr = d2 @ fx
    y_arr = d2 @ fy
    z_arr = enu[:, 2]
    return np.stack([x_arr, y_arr, z_arr], axis=1)


# =========================================================
# RTK 读取与阵列中心解析
# =========================================================

def detect_rtk_coord_format(df):
    if "lat_nmea" in df.columns and "lon_nmea" in df.columns:
        return "nmea"
    e_col = find_first_existing_col(df, ["east_m", "e_m", "enu_e", "E", "east"])
    n_col = find_first_existing_col(df, ["north_m", "n_m", "enu_n", "N", "north"])
    u_col = find_first_existing_col(df, ["up_m", "u_m", "enu_u", "U", "up", "height_m"])
    if e_col is not None and n_col is not None and u_col is not None:
        return "enu"
    x_col = find_first_existing_col(df, ["x_m", "x", "array_x_m", "array_x"])
    y_col = find_first_existing_col(df, ["y_m", "y", "array_y_m", "array_y"])
    z_col = find_first_existing_col(df, ["z_m", "z", "array_z_m", "array_z", "height_m"])
    if x_col is not None and y_col is not None and z_col is not None:
        return "array"
    raise ValueError("无法自动判断RTK格式：需要 NMEA、ENU 或 array 坐标列")


def read_rtk_dataframe(rtk_csv, rtk_coord="auto", min_quality=None, max_hdop=None):
    df = read_csv_robust(rtk_csv)
    time_col = find_first_existing_col(
        df,
        [
            "pc_time", "PC_time", "pc time", "pc_time_start",
            "time_str", "datetime", "timestamp", "local_time", "time",
            "date_time", "DateTime", "gps_time", "GPS_time",
            "utc_time", "UTC_time", "utc", "UTC",
        ],
    )
    if time_col is None:
        raise ValueError(
            f"{rtk_csv} 找不到时间列。当前列名为: {list(df.columns)}\n"
            "需要 pc_time/time_str/datetime/timestamp/local_time/time 等时间列。"
        )
    df["_time_dt"] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=["_time_dt"]).copy()

    if min_quality is not None:
        q_col = find_first_existing_col(df, ["quality", "fix_quality", "rtk_quality"])
        if q_col is not None:
            df = df[df[q_col].astype(float) >= float(min_quality)]

    if max_hdop is not None:
        hdop_col = find_first_existing_col(df, ["hdop", "HDOP"])
        if hdop_col is not None:
            df = df[df[hdop_col].astype(float) <= float(max_hdop)]

    if len(df) < 2:
        raise ValueError(f"{rtk_csv} 有效RTK点少于2个")

    fmt = detect_rtk_coord_format(df) if rtk_coord == "auto" else rtk_coord
    return df, fmt


def extract_geodetic_from_nmea_df(df):
    required = ["lat_nmea", "lat_dir", "lon_nmea", "lon_dir", "alt_m"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"NMEA RTK 文件缺少列: {c}")
    lat = np.array([nmea_to_decimal(v, d) for v, d in zip(df["lat_nmea"], df["lat_dir"])], dtype=np.float64)
    lon = np.array([nmea_to_decimal(v, d) for v, d in zip(df["lon_nmea"], df["lon_dir"])], dtype=np.float64)
    alt = df["alt_m"].astype(float).to_numpy(dtype=np.float64)
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alt)
    if np.sum(ok) < 2:
        raise ValueError("NMEA RTK 有效经纬度点少于2个")
    return lat, lon, alt, ok


def median_geodetic_from_rtk_csv(path, rtk_coord="auto", min_quality=None, max_hdop=None, alt_offset_m=0.0):
    df, fmt = read_rtk_dataframe(path, rtk_coord=rtk_coord, min_quality=min_quality, max_hdop=max_hdop)
    if fmt != "nmea":
        raise ValueError("array_center_rtk_csv 用于 NMEA 绝对模式时，建议提供 NMEA 文件；如使用 ENU，请用 array_center_enu_m")
    lat, lon, alt, ok = extract_geodetic_from_nmea_df(df)
    return {
        "type": "geodetic",
        "lat_deg": float(np.median(lat[ok])),
        "lon_deg": float(np.median(lon[ok])),
        "alt_m": float(np.median(alt[ok]) + float(alt_offset_m or 0.0)),
        "alt_offset_m": float(alt_offset_m or 0.0),
        "source": str(path),
    }


def resolve_array_center(item: Dict, args) -> Optional[Dict]:
    """
    返回：
      {'type':'geodetic','lat_deg':...,'lon_deg':...,'alt_m':...}
      {'type':'enu','enu_m':[E,N,U]}
      {'type':'array','xyz_m':[x,y,z]}
      或 None（当 UAV RTK 已是 array 坐标时可不需要）
    优先级：manifest 单条 > 命令行全局。
    """
    # 1) 每条 manifest 直接给 geodetic
    lat = nmea_field_to_decimal(item, "array_center_lat")
    lon = nmea_field_to_decimal(item, "array_center_lon")
    alt = as_float_or_none(item.get("array_center_alt_m", None))
    if lat is not None and lon is not None and alt is not None:
        return {"type": "geodetic", "lat_deg": lat, "lon_deg": lon, "alt_m": alt, "source": "manifest"}

    # 2) 每条 manifest 给 array center RTK 文件
    ac_csv = item.get("array_center_rtk_csv", None)
    if ac_csv not in [None, ""]:
        ac_path = Path(ac_csv)
        if not ac_path.is_absolute():
            # 相对 manifest 的路径由外层已补充 base_dir 字段
            ac_path = Path(item.get("_base_dir", ".")) / ac_path
        ac_fmt = str(item.get("array_center_rtk_format", "auto")).lower()
        return median_geodetic_from_rtk_csv(ac_path, ac_fmt, args.min_quality, args.max_hdop, args.array_center_alt_offset_m)

    # 3) 每条 manifest 给 ENU 或 array center
    enu = parse_float_list(item.get("array_center_enu_m", None), default=None)
    if enu is not None:
        if len(enu) != 3:
            raise ValueError("array_center_enu_m 必须是3个数，例如 [E,N,U] 或 'E,N,U'")
        return {"type": "enu", "enu_m": np.array(enu, dtype=np.float64), "source": "manifest"}

    arr = parse_float_list(item.get("array_center_array_m", None), default=None)
    if arr is not None:
        if len(arr) != 3:
            raise ValueError("array_center_array_m 必须是3个数")
        return {"type": "array", "xyz_m": np.array(arr, dtype=np.float64), "source": "manifest"}

    # 4) 全局命令行 geodetic
    lat = args.array_center_lat_deg
    lon = args.array_center_lon_deg
    alt = args.array_center_alt_m
    if lat is not None and lon is not None and alt is not None:
        return {"type": "geodetic", "lat_deg": float(lat), "lon_deg": float(lon), "alt_m": float(alt), "source": "cli"}

    if args.array_center_lat_nmea and args.array_center_lon_nmea and args.array_center_alt_m is not None:
        return {
            "type": "geodetic",
            "lat_deg": nmea_to_decimal(args.array_center_lat_nmea, args.array_center_lat_dir),
            "lon_deg": nmea_to_decimal(args.array_center_lon_nmea, args.array_center_lon_dir),
            "alt_m": float(args.array_center_alt_m),
            "source": "cli_nmea",
        }

    if args.array_center_rtk_csv:
        return median_geodetic_from_rtk_csv(args.array_center_rtk_csv, args.array_center_rtk_format, args.min_quality, args.max_hdop, args.array_center_alt_offset_m)

    if args.array_center_enu_m:
        vals = parse_float_list(args.array_center_enu_m)
        if len(vals) != 3:
            raise ValueError("--array_center_enu_m 必须是 E,N,U 三个数")
        return {"type": "enu", "enu_m": np.array(vals, dtype=np.float64), "source": "cli"}

    if args.array_center_array_m:
        vals = parse_float_list(args.array_center_array_m)
        if len(vals) != 3:
            raise ValueError("--array_center_array_m 必须是 x,y,z 三个数")
        return {"type": "array", "xyz_m": np.array(vals, dtype=np.float64), "source": "cli"}

    return None


def rtk_dataframe_to_array_xyz(df, fmt, array_x_axis_enu_deg, array_center: Optional[Dict]):
    """将 RTK 数据转换为阵列坐标系下的位置。"""
    coord_info = {"rtk_coord_used": fmt}

    if fmt == "nmea":
        if array_center is None or array_center.get("type") != "geodetic":
            raise ValueError("NMEA 绝对RTK模式必须提供阵列中心经纬高：array_center_lat/lon/alt 或 array_center_rtk_csv")
        lat, lon, alt, ok = extract_geodetic_from_nmea_df(df)
        enu = geodetic_arrays_to_enu(
            lat, lon, alt,
            array_center["lat_deg"], array_center["lon_deg"], array_center["alt_m"],
        )
        xyz = enu_to_array_xyz(enu, array_x_axis_enu_deg)
        coord_info.update({
            "array_center": {
                "type": "geodetic",
                "lat_deg": float(array_center["lat_deg"]),
                "lon_deg": float(array_center["lon_deg"]),
                "alt_m": float(array_center["alt_m"]),
                "source": array_center.get("source", "unknown"),
            },
            "enu_range_m": {
                "east": [float(np.nanmin(enu[:, 0])), float(np.nanmax(enu[:, 0]))],
                "north": [float(np.nanmin(enu[:, 1])), float(np.nanmax(enu[:, 1]))],
                "up": [float(np.nanmin(enu[:, 2])), float(np.nanmax(enu[:, 2]))],
            },
        })

    elif fmt == "enu":
        e_col = find_first_existing_col(df, ["east_m", "e_m", "enu_e", "E", "east"])
        n_col = find_first_existing_col(df, ["north_m", "n_m", "enu_n", "N", "north"])
        u_col = find_first_existing_col(df, ["up_m", "u_m", "enu_u", "U", "up", "height_m"])
        if e_col is None or n_col is None or u_col is None:
            raise ValueError("ENU格式需要 east_m/north_m/up_m 或等价列")
        enu_abs = df[[e_col, n_col, u_col]].astype(float).to_numpy()
        if array_center is not None and array_center.get("type") == "enu":
            enu = enu_abs - array_center["enu_m"][None, :]
        elif array_center is None:
            raise ValueError("ENU 绝对RTK模式必须提供 --array_center_enu_m 或 manifest array_center_enu_m")
        else:
            raise ValueError("ENU RTK 需要 ENU 类型的阵列中心 array_center_enu_m")
        xyz = enu_to_array_xyz(enu, array_x_axis_enu_deg)
        coord_info.update({"array_center": {"type": "enu", "enu_m": array_center["enu_m"].tolist()}})

    elif fmt == "array":
        x_col = find_first_existing_col(df, ["x_m", "x", "array_x_m", "array_x"])
        y_col = find_first_existing_col(df, ["y_m", "y", "array_y_m", "array_y"])
        z_col = find_first_existing_col(df, ["z_m", "z", "array_z_m", "array_z", "height_m"])
        if x_col is None or y_col is None or z_col is None:
            raise ValueError("array格式需要 x_m/y_m/z_m 或等价列")
        xyz_abs = df[[x_col, y_col, z_col]].astype(float).to_numpy()
        if array_center is not None and array_center.get("type") == "array":
            xyz = xyz_abs - array_center["xyz_m"][None, :]
        else:
            xyz = xyz_abs  # 默认认为已经是相对阵列中心的坐标
        coord_info.update({"array_center": None if array_center is None else {"type": "array"}})

    else:
        raise ValueError("fmt 必须是 nmea / enu / array")

    return xyz.astype(np.float64), coord_info


def load_rtk_as_array_object(rtk_csv, rtk_coord, array_x_axis_enu_deg, array_center, min_quality=None, max_hdop=None):
    df, fmt = read_rtk_dataframe(rtk_csv, rtk_coord=rtk_coord, min_quality=min_quality, max_hdop=max_hdop)
    xyz, coord_info = rtk_dataframe_to_array_xyz(df, fmt, array_x_axis_enu_deg, array_center)
    t_sec = datetime_to_seconds(df["_time_dt"])
    order = np.argsort(t_sec)
    t_sec = t_sec[order]
    xyz = xyz[order]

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
        "rtk_coord_used": fmt,
        "array_x_axis_enu_deg": None if array_x_axis_enu_deg is None else float(array_x_axis_enu_deg),
        "coord_info": coord_info,
    }


def interp_rtk_xyz(rtk_obj, query_time_pd):
    tq = query_time_pd.value / 1e9
    if tq < rtk_obj["time_min"] or tq > rtk_obj["time_max"]:
        return None
    t = rtk_obj["t_sec"]
    xyz = rtk_obj["xyz"]
    return np.array([
        np.interp(tq, t, xyz[:, 0]),
        np.interp(tq, t, xyz[:, 1]),
        np.interp(tq, t, xyz[:, 2]),
    ], dtype=np.float32)


# =========================================================
# 阵列几何
# =========================================================

def build_nominal_mic_positions(radii_m, n_spokes=8, spoke_angle_offset_deg=0.0):
    mic_xyz = []
    for s in range(n_spokes):
        az_deg = spoke_angle_offset_deg + s * 360.0 / n_spokes
        a = math.radians(az_deg)
        for r in radii_m:
            mic_xyz.append([float(r) * math.cos(a), float(r) * math.sin(a), 0.0])
    mic_xyz = np.asarray(mic_xyz, dtype=np.float32)
    if mic_xyz.shape != (NUM_CHANNELS, 3):
        raise ValueError(f"mic_xyz shape错误: {mic_xyz.shape}")
    return mic_xyz


def load_mic_geometry_json(path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    mic_xyz = np.asarray(obj["mic_xyz_m"] if isinstance(obj, dict) else obj, dtype=np.float32)
    if mic_xyz.shape != (NUM_CHANNELS, 3):
        raise ValueError(f"mic_geometry_json shape错误: {mic_xyz.shape}")
    return mic_xyz


def apply_channel_map(mic_xyz, channel_map):
    if channel_map is None:
        return mic_xyz
    channel_map = np.asarray(channel_map, dtype=int)
    if len(channel_map) != NUM_CHANNELS:
        raise ValueError("channel_map 必须包含32个整数")
    return mic_xyz[channel_map]


def make_pairs(mic_xyz, pair_mode, ref_channel, min_baseline_m, max_pairs):
    pairs = []
    if pair_mode in ["all", "long"]:
        for i in range(NUM_CHANNELS):
            for j in range(i + 1, NUM_CHANNELS):
                b = float(np.linalg.norm(mic_xyz[i] - mic_xyz[j]))
                if b >= min_baseline_m:
                    pairs.append((i, j, b))
        if pair_mode == "long":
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
            float(dv[0]), float(dv[1]), float(dv[2]),
            float(center[0]), float(center[1]), float(center[2]),
            float(baseline), float(math.sin(angle)), float(math.cos(angle)),
            float(max_tdoa_samples),
        ])
    return np.asarray(feats, dtype=np.float32)


def geometric_lag_samples(source_xyz, mic_xyz, i, j, fs, c):
    di = np.linalg.norm(source_xyz - mic_xyz[i])
    dj = np.linalg.norm(source_xyz - mic_xyz[j])
    return float((di - dj) / c * fs)


# =========================================================
# audio_time 与音频处理
# =========================================================

def infer_audio_t0_from_audio_time_csv(audio_time_csv, meta_json=None, base_dir=None):
    df = read_csv_robust(audio_time_csv)
    required = ["pc_time_start", "sample_start", "fs"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"{audio_time_csv} 缺少列: {c}")
    fs_hint = pd.to_numeric(df["fs"], errors="coerce").dropna()

    # New audio_time files contain full timestamps. Some older files contain
    # only minute:second strings such as "32:27.7"; those need meta_json below.
    pc_time_text = df["pc_time_start"].astype(str).str.strip()
    df["pc_time_start_dt"] = pd.to_datetime(
        pc_time_text,
        format="%Y-%m-%d %H:%M:%S.%f",
        errors="coerce",
    )
    missing = df["pc_time_start_dt"].isna()
    if missing.any():
        df.loc[missing, "pc_time_start_dt"] = pd.to_datetime(
            pc_time_text[missing],
            format="%Y-%m-%d %H:%M:%S",
            errors="coerce",
        )
    df = df.dropna(subset=["pc_time_start_dt"])
    if len(df) == 0:
        if meta_json not in [None, ""]:
            meta_path = Path(meta_json)
            if not meta_path.is_absolute():
                candidates = []
                if base_dir is not None:
                    candidates.append(Path(base_dir) / meta_path)
                candidates.append(Path(audio_time_csv).parent / meta_path)
                candidates.append(meta_path)
                meta_path = next((p for p in candidates if p.exists()), candidates[0])
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            audio_t0 = pd.to_datetime(
                meta.get("time_base", {}).get("audio_t0_pc_time_est", ""),
                errors="coerce",
            )
            if not pd.isna(audio_t0):
                if len(fs_hint) > 0:
                    fs = float(fs_hint.iloc[0])
                else:
                    fs = float(meta.get("audio", {}).get("sample_rate", 0.0))
                if fs > 0:
                    return audio_t0, fs
        raise ValueError(f"{audio_time_csv} 中没有有效 pc_time_start")
    row = df.iloc[0]
    t_start = row["pc_time_start_dt"]
    sample_start = int(row["sample_start"])
    fs = float(row["fs"])
    audio_t0 = t_start - pd.to_timedelta(sample_start / fs, unit="s")
    return audio_t0, fs


def resample_audio(x, fs_in, fs_out):
    if int(fs_in) == int(fs_out):
        return x.astype(np.float32)
    g = math.gcd(int(fs_in), int(fs_out))
    y = signal.resample_poly(x, up=int(fs_out // g), down=int(fs_in // g), axis=0)
    return y.astype(np.float32)


def bandpass_filter(x, fs, low_hz, high_hz, order=4):
    nyq = 0.5 * fs
    if low_hz is not None and low_hz <= 0:
        low_hz = None
    if high_hz is not None:
        high_hz = min(float(high_hz), nyq * 0.95)
    if low_hz is not None and high_hz is not None:
        sos = signal.butter(order, [float(low_hz) / nyq, float(high_hz) / nyq], btype="bandpass", output="sos")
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
    s1 = min(n, int(round(float(end_sec) * fs))) if end_sec and end_sec > 0 else n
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
    xi = np.asarray(xi, dtype=np.float64) - np.mean(xi)
    xj = np.asarray(xj, dtype=np.float64) - np.mean(xj)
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
    alpha_arr = np.asarray(alpha_list, dtype=float)
    phat_idx = int(np.argmin(np.abs(alpha_arr - 1.0)))
    row = feat[phat_idx]
    peak_idx = int(np.argmax(row))
    peak_lag = float(lag_grid[peak_idx])
    rel_lag = math.exp(-0.5 * (abs(peak_lag - lag_float) / rel_sigma_samples) ** 2)
    sorted_vals = np.sort(row)
    peak = float(sorted_vals[-1])
    second = float(sorted_vals[-2]) if len(sorted_vals) >= 2 else 0.0
    margin = peak - second
    rel_peak = 1.0 / (1.0 + math.exp(-margin))
    return float(max(0.0, min(1.0, rel_lag * rel_peak)))


# =========================================================
# manifest 与输出
# =========================================================

def load_manifest(path):
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    if not isinstance(items, list):
        raise ValueError("manifest 必须是 list")
    base_dir = path.parent
    out = []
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
        expected_xyz = None
        if "source_xyz_m" in it and it["source_xyz_m"] is not None:
            expected_xyz = np.asarray(it["source_xyz_m"], dtype=np.float32)
        elif all(k in it for k in ["az_deg", "distance_m", "height_m_rel"]):
            expected_xyz = az_dist_height_to_xyz(it["az_deg"], it["distance_m"], it.get("height_m_rel", 0.0))
        out.append({
            **it,
            "_base_dir": str(base_dir),
            "file_index": idx,
            "name": it.get("name", f"file_{idx:03d}"),
            "split": it.get("split", "train").strip().lower(),
            "wav": wav,
            "audio_time_csv": audio_time_csv,
            "rtk_csv": rtk_csv,
            "rtk_format": str(it.get("rtk_format", "auto")).strip().lower(),
            "array_x_axis_enu_deg": None if it.get("array_x_axis_enu_deg", None) is None else float(it["array_x_axis_enu_deg"]),
            "expected_source_xyz": expected_xyz,
            "source_offset_array_m": parse_float_list(it.get("source_offset_array_m", None), default=None),
            "start_sec": float(it.get("start_sec", 0.0)),
            "end_sec": float(it.get("end_sec", 0.0)),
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
    for k, it in enumerate(items):
        it["split"] = "train" if k in train_set else ("val" if k in val_set else "test")
    return items


class ShardWriter:
    def __init__(self, out_dir, shard_size):
        self.out_dir = Path(out_dir)
        self.shard_size = int(shard_size)
        self.buffers = {sp: self._new_buffer() for sp in ["train", "val", "test"]}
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
            "rtk_xyz_array_m": [],
            "expected_source_xyz_m": [],
            "source_minus_expected_xyz_m": [],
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
        path = self.out_dir / f"{split}_{self.shard_counts[split]:03d}.npz"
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
            rtk_xyz_array_m=np.asarray(buf["rtk_xyz_array_m"], dtype=np.float32),
            expected_source_xyz_m=np.asarray(buf["expected_source_xyz_m"], dtype=np.float32),
            source_minus_expected_xyz_m=np.asarray(buf["source_minus_expected_xyz_m"], dtype=np.float32),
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
    ap = argparse.ArgumentParser(description="完整依赖 RTK 的 CNN-TDOA 数据集制作脚本")
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="real_rtk_absolute_cnn_tdoa_dataset")

    # RTK 与阵列中心
    ap.add_argument("--rtk_coord", type=str, default="auto", choices=["auto", "array", "enu", "nmea"])
    ap.add_argument("--array_x_axis_enu_deg", type=float, default=None)
    ap.add_argument("--array_center_lat_deg", type=float, default=None)
    ap.add_argument("--array_center_lon_deg", type=float, default=None)
    ap.add_argument("--array_center_lat_nmea", type=str, default="")
    ap.add_argument("--array_center_lat_dir", type=str, default="N")
    ap.add_argument("--array_center_lon_nmea", type=str, default="")
    ap.add_argument("--array_center_lon_dir", type=str, default="E")
    ap.add_argument("--array_center_alt_m", type=float, default=None)
    ap.add_argument("--array_center_rtk_csv", type=str, default="", help="可选：阵列中心RTK文件，脚本取中位位置作为阵列中心")
    ap.add_argument("--array_center_rtk_format", type=str, default="auto", choices=["auto", "nmea", "enu", "array"])
    ap.add_argument("--array_center_alt_offset_m", type=float, default=0.0, help="阵列中心RTK高度修正量。若阵列中心RTK高度比实际低0.5m，填0.5")
    ap.add_argument("--array_center_enu_m", type=str, default="", help="ENU格式RTK使用：阵列中心E,N,U，例如 '12.3,4.5,0.8'")
    ap.add_argument("--array_center_array_m", type=str, default="", help="array格式RTK使用：阵列中心x,y,z；若RTK已相对阵列中心可不填")
    ap.add_argument("--source_offset_array_m", type=str, default="0,0,0", help="RTK天线到声源中心的阵列坐标偏移，例如 '0,0,-0.15'")
    ap.add_argument("--min_quality", type=float, default=None)
    ap.add_argument("--max_hdop", type=float, default=None)
    ap.add_argument("--max_source_range_m", type=float, default=100.0, help="转换后声源水平距离超过该值则跳过该窗口")

    # 音频/GCC
    ap.add_argument("--fs_proc", type=int, default=16000)
    ap.add_argument("--seg_dur", type=float, default=0.8)
    ap.add_argument("--seg_hop", type=float, default=0.4)
    ap.add_argument("--max_lag", type=int, default=48)
    ap.add_argument("--alpha_list", type=str, default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    ap.add_argument("--band_low_hz", type=float, default=80.0)
    ap.add_argument("--band_high_hz", type=float, default=6000.0)

    # 阵列几何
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
    global_source_offset = np.asarray(parse_float_list(args.source_offset_array_m), dtype=np.float32)
    if global_source_offset.shape != (3,):
        raise ValueError("--source_offset_array_m 必须是3个数")

    # 阵列几何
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
    channel_map = parse_int_list(args.channel_map)
    mic_xyz = apply_channel_map(mic_xyz_nominal, channel_map)
    pairs = make_pairs(mic_xyz, args.pair_mode, args.ref_channel, args.min_baseline_m, args.max_pairs)
    pair_geom = build_pair_geom(mic_xyz, pairs, args.fs_proc, args.sound_speed)
    pairs_arr = np.asarray([[i, j, b] for i, j, b in pairs], dtype=np.float32)
    np.save(out_dir / "pairs.npy", pairs_arr)
    np.save(out_dir / "pair_geom.npy", pair_geom)

    items = assign_splits_if_missing(load_manifest(args.manifest), seed=args.seed)
    seg_len = int(round(args.seg_dur * args.fs_proc))
    hop_len = int(round(args.seg_hop * args.fs_proc))
    writer = ShardWriter(out_dir, args.shard_size)

    print("=" * 80)
    print("Build absolute RTK CNN-TDOA dataset")
    print(f"manifest        : {args.manifest}")
    print(f"out_dir         : {out_dir}")
    print(f"rtk_coord       : {args.rtk_coord}")
    print(f"fs_proc         : {args.fs_proc}")
    print(f"seg_dur/hop     : {args.seg_dur} / {args.seg_hop}")
    print(f"max_lag         : {args.max_lag}")
    print(f"num_pairs       : {len(pairs)}")
    print(f"pairs_per_window: {args.pairs_per_window}")
    print("=" * 80)

    file_summaries = []

    for item in items:
        wav_path = item["wav"]
        split = item["split"]
        item_array_x_axis = item.get("array_x_axis_enu_deg", None)
        if item_array_x_axis is None:
            item_array_x_axis = args.array_x_axis_enu_deg
        item_rtk_coord = item.get("rtk_format", "auto") if args.rtk_coord == "auto" else args.rtk_coord
        item_source_offset = np.asarray(item["source_offset_array_m"], dtype=np.float32) if item.get("source_offset_array_m") is not None else global_source_offset
        expected_xyz = item.get("expected_source_xyz", None)
        expected_xyz = expected_xyz.astype(np.float32) if expected_xyz is not None else np.array([np.nan, np.nan, np.nan], dtype=np.float32)

        array_center = resolve_array_center(item, args)
        if item_rtk_coord in ["nmea", "enu", "auto"] and item_array_x_axis is None:
            raise ValueError(f"{item['name']} 需要 array_x_axis_enu_deg")

        print("\n" + "-" * 80)
        print(f"[FILE] {item['name']}")
        print(f"       wav             : {wav_path}")
        print(f"       rtk_csv         : {item['rtk_csv']}")
        print(f"       split           : {split}")
        print(f"       rtk_format      : {item_rtk_coord}")
        print(f"       array_x_axis    : {item_array_x_axis}")
        print(f"       array_center    : {array_center}")
        print(f"       source_offset   : {item_source_offset.tolist()}")
        print("-" * 80)

        audio_t0, _ = infer_audio_t0_from_audio_time_csv(
            item["audio_time_csv"],
            meta_json=item.get("meta_json", ""),
            base_dir=item.get("_base_dir", None),
        )
        x, fs_in, s0_in, s1_in = preprocess_audio(
            wav_path, item["start_sec"], item["end_sec"], args.fs_proc, args.band_low_hz, args.band_high_hz
        )
        rtk_obj = load_rtk_as_array_object(
            item["rtk_csv"], item_rtk_coord, item_array_x_axis, array_center,
            min_quality=args.min_quality, max_hdop=args.max_hdop,
        )

        n = x.shape[0]
        if n < seg_len:
            print(f"[WARN] 文件太短，跳过：{wav_path}")
            continue

        crop_start_sec = s0_in / float(fs_in)
        starts = list(range(0, n - seg_len + 1, hop_len))
        if args.skip_first_windows > 0:
            starts = starts[args.skip_first_windows:]
        if args.max_windows_per_file and args.max_windows_per_file > 0:
            starts = starts[:args.max_windows_per_file]

        n_added = 0
        n_skip_rms = 0
        n_skip_rtk_time = 0
        n_skip_range = 0
        n_skip_lag_range = 0
        source_ranges = []
        source_minus_expected = []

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

            source_xyz = rtk_xyz.astype(np.float32) + item_source_offset
            horiz_range = float(np.linalg.norm(source_xyz[:2]))
            source_ranges.append(horiz_range)
            if horiz_range > args.max_source_range_m:
                n_skip_range += 1
                continue

            diff_expected = source_xyz - expected_xyz if np.all(np.isfinite(expected_xyz)) else np.array([np.nan, np.nan, np.nan], dtype=np.float32)
            if np.all(np.isfinite(diff_expected)):
                source_minus_expected.append(diff_expected)

            az, el = xyz_to_az_el_deg(source_xyz)
            az_el = np.array([az, el], dtype=np.float32)

            valid_pair_indices = []
            for pidx, (i, j, _) in enumerate(pairs):
                lag_float = geometric_lag_samples(source_xyz, mic_xyz, i, j, args.fs_proc, args.sound_speed)
                if -args.max_lag <= lag_float <= args.max_lag:
                    valid_pair_indices.append(pidx)
            if not valid_pair_indices:
                n_skip_lag_range += 1
                continue

            if args.pairs_per_window and args.pairs_per_window > 0 and args.pairs_per_window < len(valid_pair_indices):
                chosen_pairs = rng.sample(valid_pair_indices, args.pairs_per_window)
            else:
                chosen_pairs = list(valid_pair_indices)

            for pidx in chosen_pairs:
                i, j, _ = pairs[pidx]
                lag_float = geometric_lag_samples(source_xyz, mic_xyz, i, j, args.fs_proc, args.sound_speed)
                if lag_float < -args.max_lag or lag_float > args.max_lag:
                    continue

                xi = xw[:, i]
                xj = xw[:, j]
                rms_pair = float(np.sqrt(0.5 * (np.mean(xi * xi) + np.mean(xj * xj))))
                if rms_pair < args.min_rms:
                    continue

                feat = gcc_multi_alpha_feature(xi, xj, alpha_list, args.max_lag)
                y_soft = gaussian_soft_label(lag_float, lag_grid, args.soft_sigma_samples)
                y_class = int(np.argmin(np.abs(lag_grid - lag_float)))
                reliability = estimate_reliability_from_feature(feat, lag_float, lag_grid, alpha_list, args.rel_sigma_samples)

                writer.add(split, {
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
                    "rtk_xyz_array_m": rtk_xyz.astype(np.float32),
                    "expected_source_xyz_m": expected_xyz.astype(np.float32),
                    "source_minus_expected_xyz_m": diff_expected.astype(np.float32),
                    "az_el_deg": az_el.astype(np.float32),
                })
                n_added += 1

            if (widx + 1) % 20 == 0:
                print(f"       windows {widx + 1}/{len(starts)} | added={n_added} | skip_rtk_time={n_skip_rtk_time}", flush=True)

        if source_ranges:
            source_ranges_arr = np.asarray(source_ranges, dtype=float)
            source_range_summary = {
                "median_m": float(np.median(source_ranges_arr)),
                "p90_m": float(np.percentile(source_ranges_arr, 90)),
                "max_m": float(np.max(source_ranges_arr)),
            }
        else:
            source_range_summary = {"median_m": None, "p90_m": None, "max_m": None}

        if source_minus_expected:
            d = np.asarray(source_minus_expected, dtype=float)
            err3 = np.linalg.norm(d, axis=1)
            errxy = np.linalg.norm(d[:, :2], axis=1)
            expected_error_summary = {
                "dx_median_m": float(np.median(d[:, 0])),
                "dy_median_m": float(np.median(d[:, 1])),
                "dz_median_m": float(np.median(d[:, 2])),
                "xy_median_m": float(np.median(errxy)),
                "xy_p90_m": float(np.percentile(errxy, 90)),
                "err3_median_m": float(np.median(err3)),
                "err3_p90_m": float(np.percentile(err3, 90)),
            }
        else:
            expected_error_summary = None

        file_summaries.append({
            "file_index": int(item["file_index"]),
            "name": item["name"],
            "split": split,
            "wav": str(wav_path),
            "audio_time_csv": str(item["audio_time_csv"]),
            "rtk_csv": str(item["rtk_csv"]),
            "rtk_coord_used": rtk_obj.get("rtk_coord_used"),
            "array_x_axis_enu_deg": None if item_array_x_axis is None else float(item_array_x_axis),
            "coord_info": rtk_obj.get("coord_info", {}),
            "source_offset_array_m": item_source_offset.astype(float).tolist(),
            "expected_source_xyz_m": expected_xyz.astype(float).tolist(),
            "expected_error_summary": expected_error_summary,
            "source_range_summary": source_range_summary,
            "fs_in": int(fs_in),
            "fs_proc": int(args.fs_proc),
            "audio_t0": str(audio_t0),
            "crop_start_sec": float(crop_start_sec),
            "crop_end_sec": float(s1_in / float(fs_in)),
            "num_windows": int(len(starts)),
            "num_added_pair_samples": int(n_added),
            "skip_rms": int(n_skip_rms),
            "skip_rtk_time": int(n_skip_rtk_time),
            "skip_source_range": int(n_skip_range),
            "skip_lag_range": int(n_skip_lag_range),
        })

        print(f"[DONE] {item['name']} | added={n_added} | skip_rtk_time={n_skip_rtk_time} | source_range={source_range_summary}")

    writer.close()

    meta = {
        "task": "absolute_rtk_cnn_tdoa_dataset",
        "manifest": str(args.manifest),
        "out_dir": str(out_dir),
        "num_channels": NUM_CHANNELS,
        "rtk_coord_global": args.rtk_coord,
        "label_mode": "absolute_rtk_relative_to_array_center",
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
        "pair_geom_fields": ["dx", "dy", "dz", "center_x", "center_y", "center_z", "baseline", "sin_pair_angle", "cos_pair_angle", "max_tdoa_samples"],
        "shard_counts": writer.shard_counts,
        "sample_counts": writer.sample_counts,
        "files": file_summaries,
        "npz_keys": [
            "X_gcc", "y_class", "y_soft", "y_lag_float", "y_reliability",
            "pair_index", "file_index", "win_start_sample", "win_center_sec", "win_center_pc_time",
            "source_xyz_m", "rtk_xyz_array_m", "expected_source_xyz_m", "source_minus_expected_xyz_m", "az_el_deg",
        ],
        "usage_note": "source_xyz_m 直接来自 UAV RTK 相对阵列中心的位置，可叠加 source_offset_array_m。",
    }
    with open(out_dir / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("绝对 RTK 数据集制作完成")
    print(f"out_dir       : {out_dir}")
    print(f"pairs.npy     : {out_dir / 'pairs.npy'}")
    print(f"pair_geom.npy : {out_dir / 'pair_geom.npy'}")
    print(f"meta          : {out_dir / 'dataset_meta.json'}")
    print(f"sample_counts : {writer.sample_counts}")
    print(f"shard_counts  : {writer.shard_counts}")
    print("=" * 80)


if __name__ == "__main__":
    main()


# python build_real_rtk_absolute_cnn_tdoa_dataset.py `
#   --manifest fixed_point_rtk_manifest_cleaned_6_8_resplit.json `
#   --out_dir real_rtk_absolute_dataset_6_8_2 `
#   --rtk_coord auto `
#   --array_center_rtk_csv rtk_csv\base.csv `
#   --array_center_rtk_format nmea `
#   --array_center_alt_offset_m 0.5 `
#   --fs_proc 16000 `
#   --seg_dur 0.8 `
#   --seg_hop 0.4 `
#   --max_lag 48 `
#   --pair_mode long `
#   --max_pairs 160 `
#   --pairs_per_window 64 `
#   --soft_sigma_samples 1.5 `
#   --band_low_hz 80 `
#   --band_high_hz 6000 `
#   --min_quality 4 `
#   --max_hdop 1.0 `
#   --channel_map "1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14,17,16,19,18,21,20,23,22,25,24,27,26,29,28,31,30"


#   --max_windows_per_file 20
