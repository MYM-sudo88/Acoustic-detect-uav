# check_rtk_vs_theoretical_position_v3_timefilter.py
# =========================================================
# 检查 UAV RTK 轨迹与理论固定点位的差距；支持按 audio_time.csv 自动截取音频时间段
#
# 典型用途：
#   已知希望无人机在相对阵列 az=90°, distance=4m, height=2m 的位置悬停，
#   用 RTK 计算实际轨迹在阵列坐标系中的 x/y/z、az/el、距离，
#   再统计和理论点位之间的误差。
#
# 支持RTK格式：
#   nmea:  pc_time, lat_nmea, lat_dir, lon_nmea, lon_dir, alt_m
#   enu:   pc_time, east_m, north_m, up_m
#   array: pc_time, x_m, y_m, z_m
# =========================================================

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


# =========================================================
# 基础函数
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


def find_first_existing_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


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


def az_dist_height_to_xyz(az_deg, distance_m, height_m_rel):
    a = math.radians(float(az_deg))
    return np.array([
        float(distance_m) * math.cos(a),
        float(distance_m) * math.sin(a),
        float(height_m_rel),
    ], dtype=np.float64)


def xyz_to_az_el_deg(xyz):
    x, y, z = map(float, xyz)
    az = math.degrees(math.atan2(y, x))
    horizontal = math.sqrt(x * x + y * y)
    el = math.degrees(math.atan2(z, horizontal))
    return az, el


def wrap_angle_deg(a):
    return (a + 180.0) % 360.0 - 180.0


# =========================================================
# WGS84 转换
# =========================================================

def geodetic_to_ecef(lat_deg, lon_deg, h_m):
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
    ref = geodetic_to_ecef(lat0_deg, lon0_deg, h0_m)
    lat0 = math.radians(float(lat0_deg))
    lon0 = math.radians(float(lon0_deg))
    sin_lat0 = math.sin(lat0)
    cos_lat0 = math.cos(lat0)
    sin_lon0 = math.sin(lon0)
    cos_lon0 = math.cos(lon0)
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
    theta = math.radians(float(array_x_axis_enu_deg))
    fx = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    fy = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
    d2 = enu[:, :2]
    return np.stack([d2 @ fx, d2 @ fy, enu[:, 2]], axis=1)


def infer_audio_time_range(audio_time_csv, audio_start_sec=0.0, audio_end_sec=0.0):
    """
    根据录音脚本生成的 audio_time.csv 推算需要检查的 PC 时间范围。

    audio_time.csv 至少需要这些列：
        pc_time_start, sample_start, fs
    推荐还有：
        sample_end

    参数：
        audio_start_sec: 从音频第几秒开始检查。
        audio_end_sec  : 检查到音频第几秒；<=0 表示检查到音频结束。

    返回：
        t0, t1: pandas Timestamp，表示筛选 RTK 的绝对 PC 时间范围。
    """
    df = pd.read_csv(audio_time_csv)

    required = ["pc_time_start", "sample_start", "fs"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"{audio_time_csv} 缺少列: {c}")

    df["pc_time_start_dt"] = pd.to_datetime(df["pc_time_start"], errors="coerce")
    df = df.dropna(subset=["pc_time_start_dt"]).copy()

    if len(df) == 0:
        raise ValueError(f"{audio_time_csv} 中没有有效 pc_time_start")

    first = df.iloc[0]
    fs = float(first["fs"])
    sample_start0 = int(first["sample_start"])

    # 反推 wav 第0个采样点的 PC 时间。
    audio_t0 = first["pc_time_start_dt"] - pd.to_timedelta(sample_start0 / fs, unit="s")

    # 估计音频总时长。优先用 sample_end；没有就用最后一行 sample_start + num_samples。
    if "sample_end" in df.columns:
        audio_end_sample = int(pd.to_numeric(df["sample_end"], errors="coerce").max())
    elif "num_samples" in df.columns:
        last = df.iloc[-1]
        audio_end_sample = int(last["sample_start"]) + int(last["num_samples"])
    else:
        # 兜底：只用最后一行 sample_start，不推荐但避免直接崩溃。
        audio_end_sample = int(pd.to_numeric(df["sample_start"], errors="coerce").max())

    audio_duration_sec = audio_end_sample / fs

    start_sec = max(0.0, float(audio_start_sec or 0.0))

    if audio_end_sec is None or float(audio_end_sec) <= 0:
        end_sec = audio_duration_sec
    else:
        end_sec = min(float(audio_end_sec), audio_duration_sec)

    if end_sec <= start_sec:
        raise ValueError(
            f"audio_time_csv 时间范围无效：start={start_sec}, end={end_sec}, "
            f"audio_duration={audio_duration_sec}"
        )

    t0 = audio_t0 + pd.to_timedelta(start_sec, unit="s")
    t1 = audio_t0 + pd.to_timedelta(end_sec, unit="s")

    return t0, t1


# =========================================================
# RTK读取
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
    raise ValueError("无法自动判断RTK格式")


def read_rtk_dataframe(rtk_csv, rtk_coord="auto", min_quality=None, max_hdop=None):
    df = pd.read_csv(rtk_csv)
    time_col = find_first_existing_col(df, ["pc_time", "time_str", "datetime", "timestamp", "local_time", "time"])
    if time_col is None:
        raise ValueError(f"{rtk_csv} 找不到时间列")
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
            raise ValueError(f"NMEA RTK文件缺少列: {c}")
    lat = np.array([nmea_to_decimal(v, d) for v, d in zip(df["lat_nmea"], df["lat_dir"])], dtype=np.float64)
    lon = np.array([nmea_to_decimal(v, d) for v, d in zip(df["lon_nmea"], df["lon_dir"])], dtype=np.float64)
    alt = df["alt_m"].astype(float).to_numpy(dtype=np.float64)
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alt)
    return lat, lon, alt, ok


def median_geodetic_from_rtk_csv(path, rtk_coord="auto", min_quality=None, max_hdop=None):
    df, fmt = read_rtk_dataframe(path, rtk_coord=rtk_coord, min_quality=min_quality, max_hdop=max_hdop)
    if fmt != "nmea":
        raise ValueError("array_center_rtk_csv 当前建议使用 NMEA 文件")
    lat, lon, alt, ok = extract_geodetic_from_nmea_df(df)
    if np.sum(ok) < 2:
        raise ValueError("阵列中心RTK有效点少于2个")
    return float(np.median(lat[ok])), float(np.median(lon[ok])), float(np.median(alt[ok]))


def resolve_array_center(args):
    if args.array_center_lat_deg is not None and args.array_center_lon_deg is not None and args.array_center_alt_m is not None:
        return {"type": "geodetic", "lat": float(args.array_center_lat_deg), "lon": float(args.array_center_lon_deg), "alt": float(args.array_center_alt_m)}
    if args.array_center_lat_nmea and args.array_center_lon_nmea and args.array_center_alt_m is not None:
        return {
            "type": "geodetic",
            "lat": nmea_to_decimal(args.array_center_lat_nmea, args.array_center_lat_dir),
            "lon": nmea_to_decimal(args.array_center_lon_nmea, args.array_center_lon_dir),
            "alt": float(args.array_center_alt_m),
        }
    if args.array_center_rtk_csv:
        lat, lon, alt = median_geodetic_from_rtk_csv(args.array_center_rtk_csv, args.array_center_rtk_format, args.min_quality, args.max_hdop)
        return {"type": "geodetic", "lat": lat, "lon": lon, "alt": alt}
    if args.array_center_enu_m:
        vals = parse_float_list(args.array_center_enu_m)
        if len(vals) != 3:
            raise ValueError("--array_center_enu_m 必须是 E,N,U 三个数")
        return {"type": "enu", "enu": np.asarray(vals, dtype=np.float64)}
    if args.array_center_array_m:
        vals = parse_float_list(args.array_center_array_m)
        if len(vals) != 3:
            raise ValueError("--array_center_array_m 必须是 x,y,z 三个数")
        return {"type": "array", "xyz": np.asarray(vals, dtype=np.float64)}
    return None



def apply_array_center_alt_offset(center, offset_m):
    """
    修正阵列中心高度。

    如果阵列中心 RTK 高度比实际低 0.5 m，则 offset_m=+0.5。
    这样会把阵列中心高度抬高，计算得到的 UAV 相对高度会相应降低 0.5 m。
    """
    if center is None:
        return None

    offset_m = float(offset_m or 0.0)
    if abs(offset_m) < 1e-12:
        return center

    center = dict(center)

    if center.get("type") == "geodetic":
        center["alt"] = float(center["alt"]) + offset_m
        center["alt_offset_m"] = offset_m
    elif center.get("type") == "enu":
        enu = np.asarray(center["enu"], dtype=np.float64).copy()
        enu[2] += offset_m
        center["enu"] = enu
        center["alt_offset_m"] = offset_m
    elif center.get("type") == "array":
        xyz = np.asarray(center["xyz"], dtype=np.float64).copy()
        xyz[2] += offset_m
        center["xyz"] = xyz
        center["alt_offset_m"] = offset_m

    return center

def rtk_to_array_xyz(df, fmt, array_x_axis_enu_deg, center):
    if fmt == "nmea":
        if center is None or center["type"] != "geodetic":
            raise ValueError("NMEA RTK必须提供阵列中心经纬高或阵列中心RTK文件")
        lat, lon, alt, ok = extract_geodetic_from_nmea_df(df)
        xyz_enu = geodetic_arrays_to_enu(lat, lon, alt, center["lat"], center["lon"], center["alt"])
        return enu_to_array_xyz(xyz_enu, array_x_axis_enu_deg)

    if fmt == "enu":
        if center is None or center["type"] != "enu":
            raise ValueError("ENU RTK必须提供 --array_center_enu_m")
        e_col = find_first_existing_col(df, ["east_m", "e_m", "enu_e", "E", "east"])
        n_col = find_first_existing_col(df, ["north_m", "n_m", "enu_n", "N", "north"])
        u_col = find_first_existing_col(df, ["up_m", "u_m", "enu_u", "U", "up", "height_m"])
        enu_abs = df[[e_col, n_col, u_col]].astype(float).to_numpy()
        return enu_to_array_xyz(enu_abs - center["enu"][None, :], array_x_axis_enu_deg)

    if fmt == "array":
        x_col = find_first_existing_col(df, ["x_m", "x", "array_x_m", "array_x"])
        y_col = find_first_existing_col(df, ["y_m", "y", "array_y_m", "array_y"])
        z_col = find_first_existing_col(df, ["z_m", "z", "array_z_m", "array_z", "height_m"])
        xyz = df[[x_col, y_col, z_col]].astype(float).to_numpy()
        if center is not None and center["type"] == "array":
            xyz = xyz - center["xyz"][None, :]
        return xyz

    raise ValueError("fmt必须是 nmea/enu/array")


# =========================================================
# 主程序
# =========================================================

def main():
    ap = argparse.ArgumentParser(description="检查RTK轨迹与理论固定点位的差距")
    ap.add_argument("--rtk_csv", required=True)
    ap.add_argument("--out_dir", default="rtk_position_check")
    ap.add_argument("--rtk_coord", default="auto", choices=["auto", "nmea", "enu", "array"])
    ap.add_argument("--array_x_axis_enu_deg", type=float, default=None)

    # 阵列中心位置
    ap.add_argument("--array_center_lat_deg", type=float, default=None)
    ap.add_argument("--array_center_lon_deg", type=float, default=None)
    ap.add_argument("--array_center_lat_nmea", default="")
    ap.add_argument("--array_center_lat_dir", default="N")
    ap.add_argument("--array_center_lon_nmea", default="")
    ap.add_argument("--array_center_lon_dir", default="E")
    ap.add_argument("--array_center_alt_m", type=float, default=None)
    ap.add_argument(
        "--array_center_alt_offset_m",
        type=float,
        default=0.0,
        help="阵列中心RTK高度修正量。若阵列中心RTK高度比实际低0.5m，则填 +0.5",
    )
    ap.add_argument("--array_center_rtk_csv", default="")
    ap.add_argument("--array_center_rtk_format", default="auto", choices=["auto", "nmea", "enu", "array"])
    ap.add_argument("--array_center_enu_m", default="")
    ap.add_argument("--array_center_array_m", default="")

    # 理论点位
    ap.add_argument("--az_deg", type=float, required=True)
    ap.add_argument("--distance_m", type=float, required=True)
    ap.add_argument("--height_m_rel", type=float, required=True)
    ap.add_argument("--source_offset_array_m", default="0,0,0", help="RTK天线到声源中心偏移，例如 0,0,-0.15")

    # 筛选
    ap.add_argument("--min_quality", type=float, default=None)
    ap.add_argument("--max_hdop", type=float, default=None)
    ap.add_argument("--time_start", default="", help="可选，绝对时间，例如 2026-05-17 16:11:38")
    ap.add_argument("--time_end", default="")
    ap.add_argument("--audio_time_csv", default="", help="可选：录音脚本生成的 audio_time.csv。若提供，则按音频时间范围筛选RTK")
    ap.add_argument("--audio_start_sec", type=float, default=0.0, help="配合 --audio_time_csv 使用：从音频第几秒开始检查")
    ap.add_argument("--audio_end_sec", type=float, default=0.0, help="配合 --audio_time_csv 使用：检查到音频第几秒；0表示到结尾")

    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    center = apply_array_center_alt_offset(resolve_array_center(args), args.array_center_alt_offset_m)
    df, fmt = read_rtk_dataframe(args.rtk_csv, args.rtk_coord, args.min_quality, args.max_hdop)

    if fmt in ["nmea", "enu"] and args.array_x_axis_enu_deg is None:
        raise ValueError("NMEA/ENU RTK需要 --array_x_axis_enu_deg")

    # 时间筛选：优先使用 audio_time_csv 自动推算音频对应的 PC 时间范围；
    # 如果未提供 audio_time_csv，则使用手动指定的 time_start/time_end。
    time_filter_info = {}
    if args.audio_time_csv:
        t0, t1 = infer_audio_time_range(
            args.audio_time_csv,
            audio_start_sec=args.audio_start_sec,
            audio_end_sec=args.audio_end_sec,
        )
        df = df[(df["_time_dt"] >= t0) & (df["_time_dt"] <= t1)]
        time_filter_info = {
            "mode": "audio_time_csv",
            "audio_time_csv": str(args.audio_time_csv),
            "audio_start_sec": float(args.audio_start_sec),
            "audio_end_sec": float(args.audio_end_sec),
            "time_start": str(t0),
            "time_end": str(t1),
        }
    else:
        if args.time_start:
            t0 = pd.to_datetime(args.time_start)
            df = df[df["_time_dt"] >= t0]
        if args.time_end:
            t1 = pd.to_datetime(args.time_end)
            df = df[df["_time_dt"] <= t1]
        time_filter_info = {
            "mode": "manual_time" if (args.time_start or args.time_end) else "none_whole_rtk",
            "time_start": args.time_start,
            "time_end": args.time_end,
        }

    if len(df) < 2:
        raise ValueError("时间筛选后RTK点少于2个。请检查RTK的pc_time是否覆盖音频时间段，或调整 audio_start_sec/audio_end_sec")

    xyz_rtk = rtk_to_array_xyz(df, fmt, args.array_x_axis_enu_deg, center)
    offset = np.asarray(parse_float_list(args.source_offset_array_m), dtype=np.float64)
    if offset.shape != (3,):
        raise ValueError("source_offset_array_m 必须是3个数")
    xyz_source = xyz_rtk + offset[None, :]

    xyz_theory = az_dist_height_to_xyz(args.az_deg, args.distance_m, args.height_m_rel)
    diff = xyz_source - xyz_theory[None, :]
    err_xy = np.linalg.norm(diff[:, :2], axis=1)
    err_3d = np.linalg.norm(diff, axis=1)
    dist_xy = np.linalg.norm(xyz_source[:, :2], axis=1)
    dist_3d = np.linalg.norm(xyz_source, axis=1)

    az_el = np.array([xyz_to_az_el_deg(p) for p in xyz_source], dtype=np.float64)
    theory_az, theory_el = xyz_to_az_el_deg(xyz_theory)
    az_err = np.array([wrap_angle_deg(a - theory_az) for a in az_el[:, 0]])
    el_err = az_el[:, 1] - theory_el

    result = pd.DataFrame({
        "pc_time": df["_time_dt"].astype(str).to_numpy(),
        "x_rtk_m": xyz_source[:, 0],
        "y_rtk_m": xyz_source[:, 1],
        "z_rtk_m": xyz_source[:, 2],
        "x_theory_m": xyz_theory[0],
        "y_theory_m": xyz_theory[1],
        "z_theory_m": xyz_theory[2],
        "dx_m": diff[:, 0],
        "dy_m": diff[:, 1],
        "dz_m": diff[:, 2],
        "err_xy_m": err_xy,
        "err_3d_m": err_3d,
        "dist_xy_m": dist_xy,
        "dist_3d_m": dist_3d,
        "az_rtk_deg": az_el[:, 0],
        "el_rtk_deg": az_el[:, 1],
        "az_theory_deg": theory_az,
        "el_theory_deg": theory_el,
        "az_err_deg": az_err,
        "el_err_deg": el_err,
    })

    csv_path = out_dir / "rtk_vs_theory_detail.csv"
    result.to_csv(csv_path, index=False, encoding="utf-8-sig")

    summary = {
        "rtk_csv": str(args.rtk_csv),
        "rtk_coord_used": fmt,
        "array_x_axis_enu_deg": args.array_x_axis_enu_deg,
        "array_center": None if center is None else {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in center.items()},
        "theory": {
            "az_deg": float(args.az_deg),
            "distance_m": float(args.distance_m),
            "height_m_rel": float(args.height_m_rel),
            "xyz_m": xyz_theory.astype(float).tolist(),
            "el_deg": float(theory_el),
        },
        "n_points": int(len(result)),
        "mean_xyz_m": result[["x_rtk_m", "y_rtk_m", "z_rtk_m"]].mean().to_dict(),
        "median_xyz_m": result[["x_rtk_m", "y_rtk_m", "z_rtk_m"]].median().to_dict(),
        "median_error": {
            "dx_m": float(np.median(diff[:, 0])),
            "dy_m": float(np.median(diff[:, 1])),
            "dz_m": float(np.median(diff[:, 2])),
            "err_xy_m": float(np.median(err_xy)),
            "err_3d_m": float(np.median(err_3d)),
            "az_err_deg": float(np.median(az_err)),
            "el_err_deg": float(np.median(el_err)),
        },
        "p90_error": {
            "err_xy_m": float(np.percentile(err_xy, 90)),
            "err_3d_m": float(np.percentile(err_3d, 90)),
            "abs_az_err_deg": float(np.percentile(np.abs(az_err), 90)),
            "abs_el_err_deg": float(np.percentile(np.abs(el_err), 90)),
        },
        "max_error": {
            "err_xy_m": float(np.max(err_xy)),
            "err_3d_m": float(np.max(err_3d)),
            "abs_az_err_deg": float(np.max(np.abs(az_err))),
            "abs_el_err_deg": float(np.max(np.abs(el_err))),
        },
    }

    summary_path = out_dir / "rtk_vs_theory_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if plt is not None:
        # XY轨迹图
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111)
        ax.plot(result["x_rtk_m"], result["y_rtk_m"], marker="o", markersize=2, linewidth=1, label="RTK trajectory")
        ax.scatter([xyz_theory[0]], [xyz_theory[1]], marker="x", s=120, label="Theoretical point")
        ax.set_xlabel("x_array / m")
        ax.set_ylabel("y_array / m")
        ax.set_title("RTK trajectory vs theoretical XY position")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "rtk_vs_theory_xy.png", dpi=200)
        plt.close(fig)

        fig = plt.figure(figsize=(8, 4))
        ax = fig.add_subplot(111)
        ax.plot(result["err_xy_m"], label="XY error")
        ax.plot(result["err_3d_m"], label="3D error")
        ax.set_xlabel("RTK sample index")
        ax.set_ylabel("error / m")
        ax.set_title("Position error over RTK samples")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "rtk_vs_theory_error.png", dpi=200)
        plt.close(fig)

    print("=" * 80)
    print("RTK轨迹与理论点位检查完成")
    print(f"detail csv : {csv_path}")
    print(f"summary    : {summary_path}")
    if plt is not None:
        print(f"fig        : {out_dir / 'rtk_vs_theory_xy.png'}")
        print(f"fig        : {out_dir / 'rtk_vs_theory_error.png'}")
    print("-" * 80)
    print(f"理论位置 xyz = {xyz_theory.tolist()}, az={theory_az:.2f} deg, el={theory_el:.2f} deg")
    print(f"RTK中位误差: XY={summary['median_error']['err_xy_m']:.3f} m, 3D={summary['median_error']['err_3d_m']:.3f} m")
    print(f"RTK p90误差 : XY={summary['p90_error']['err_xy_m']:.3f} m, 3D={summary['p90_error']['err_3d_m']:.3f} m")
    print(f"角度中位误差: az={summary['median_error']['az_err_deg']:.2f} deg, el={summary['median_error']['el_err_deg']:.2f} deg")
    print("=" * 80)


if __name__ == "__main__":
    main()




# python check_rtk_vs_theoretical_position.py `
#   --rtk_csv rtk_csv\135_4_2.csv `
#   --out_dir rtk_check_az_135_d4_h2 `
#   --rtk_coord auto `
#   --array_center_rtk_csv rtk_csv\base.csv `
#   --array_center_rtk_format nmea `
#   --array_x_axis_enu_deg 90 `
#   --array_center_alt_offset_m 0.5 `
#   --az_deg 135 `
#   --distance_m 4 `
#   --height_m_rel 2 `
#   --audio_time_csv real_uav_records\20260517_161138_az_135_d4_h2_array_north_audio_time.csv `
#   --audio_start_sec 2 `
#   --audio_end_sec 0 `
#   --min_quality 4 `
#   --max_hdop 1.0


# python check_rtk_vs_theoretical_position.py `
#   --rtk_csv rtk_csv\rtk_raw_all_20260531_170152_0_12_2_3.csv `
#   --out_dir rtk_check_az_0_d12_h2 `
#   --rtk_coord auto `
#   --array_center_rtk_csv rtk_csv\base.csv `
#   --array_center_rtk_format nmea `
#   --array_x_axis_enu_deg -135 `
#   --array_center_alt_offset_m 0.5 `
#   --az_deg 0 `
#   --distance_m 12 `
#   --height_m_rel 2 `
#   --audio_time_csv real_uav_records\20260531_165921_az_0_d12_h2_array_north_west_315_audio_time.csv `
#   --audio_start_sec 2 `
#   --audio_end_sec 0 `
#   --min_quality 4 `
#   --max_hdop 1.0