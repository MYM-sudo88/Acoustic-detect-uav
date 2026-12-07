# -*- coding: utf-8 -*-
"""
RTK + 双声学算法预测轨迹对比脚本
使用“阵列中心 RTK 文件”作为原点

功能：
1. 读取无人机 RTK 数据；
2. 读取阵列中心 RTK 数据，并以阵列中心作为坐标原点；
3. 读取双算法实时定位 CSV；
4. 使用 raw 初始角度：
   - srp_az_raw_deg / srp_el_raw_deg
   - cnn_az_raw_deg / cnn_el_raw_deg
5. 用 RTK range + 声学预测 az/el 重建预测轨迹；
6. 同时绘制：
   - RTK 实际轨迹
   - SRP-PHAT 预测轨迹
   - CNN-SRP-PHAT 预测轨迹
7. 输出对齐后的 CSV、XY 图、3D 图、az/el 时间对比图、误差图。

说明：
- 单阵列声学定位只能得到 az/el 方向，不能直接得到距离；
- 因此这里使用 RTK 的 range 与预测 az/el 组合，用于可视化方向估计效果；
- 这不代表单阵列本身具备测距能力。
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - optional interactive plotting dependency
    go = None


# =========================================================
# 1. 用户配置区
# =========================================================

# 无人机运动过程中的 RTK 数据
RTK_FILE = r"../save_traj_results/6_9_1.csv"

# 阵列中心点静止采集的 RTK 数据
CENTER_RTK_FILE = r"../save_traj_results/base_6_9.csv"

# 双算法声学预测结果
# 这里应使用 dual_srp_cnn_srp_realtime_*.csv
PRED_FILE = r"../save_traj_results/dual_srp_phat_real_rtk_cnn_6_9_1_adaptive_20260609_145407.csv"

OUT_DIR = r"./compare_dual_srp_cnn_raw_6_9_1"

# 阵列中心取值方式："median" 更抗异常点；"mean" 使用平均值
CENTER_STAT = "median"

# 如果 RTK 天线高度不等于阵列声学中心高度，在这里修正，单位 m。
# 例如 RTK 天线比阵列中心高 0.30 m：
# 若想让阵列中心高度 = RTK 高度 + 0.30，则填 0.30；
# 若想让阵列中心高度 = RTK 高度 - 0.30，则填 -0.30。
ARRAY_ALT_OFFSET_M = 0.40

# 阵列正前方相对地理北的航向角，单位 deg
# 0：阵列正前方指向北
# 90：阵列正前方指向东
# 180：阵列正前方指向南
# -90/270：阵列正前方指向西
ARRAY_FRONT_HEADING_DEG_FROM_NORTH = 225.0

# =========================================================
# 预测角度列配置：统一使用 raw 初始角度
# =========================================================

METHOD_CONFIGS = {
    "SRP-PHAT": {
        "az_col": "srp_az_raw_deg",
        "el_col": "srp_el_raw_deg",
        "conf_col": "srp_confident",
        "color": "#ff7f0e",
        "linestyle": "-",
    },
    "CNN-SRP-PHAT": {
        "az_col": "cnn_az_raw_deg",
        "el_col": "cnn_el_raw_deg",
        "conf_col": "cnn_confident",
        "color": "#003366",
        "linestyle": "-",
    },
    "FUSED-CNN-SRP": {
        "az_col": "fused_az_used_deg",
        "el_col": "fused_el_used_deg",
        "conf_col": "fused_confident",
        "color": "#9467bd",
        "linestyle": "-.",
        "optional": True,
    },
    "SELECTED-CNN-FALLBACK": {
        "az_col": "selected_az_used_deg",
        "el_col": "selected_el_used_deg",
        "conf_col": "selected_confident",
        "color": "#2ca02c",
        "linestyle": "--",
    },
}

# 是否只使用 confident=1 的预测点
# False：保留所有 raw 输出点
# True ：每种算法分别只保留自己的 confident=1 点
USE_ONLY_CONFIDENT = False

# 预测时间整体偏移，单位 s
# 若预测晚于 RTK 2 s，设为 -2；
# 若预测早于 RTK 2 s，设为 +2。
PRED_TIME_OFFSET_SEC = 0.0

# RTK 清洗参数
USE_ONLY_FIXED = True
FIXED_QUALITY_VALUE = 4
ENABLE_REGION_FILTER = True
LAT_MIN, LAT_MAX = 28.0, 31.0
LON_MIN, LON_MAX = 105.0, 108.0
MAX_HDOP = 3.0
MAX_LOCAL_RANGE_M = 200.0
MAX_LOCAL_STEP_M = 30.0

# 绘图设置
SHOW_FIG = True
FIG_DPI = 260
SAVE_PDF_FIGURES = True

# Static Matplotlib 3D view for 03_3d_trajectory_compare_dual_raw.png.
FIG_3D_ELEV_DEG = 25.0
FIG_3D_AZIM_DEG = -60.0
FIG_3D_ARRAY_CENTER_FONT_SIZE_PT = 12.0
FIG_3D_LEGEND_FONT_SIZE_PT = 9.0
# Positions use figure coordinates: y=1.0 is the top of the complete canvas.
# Both boxes sit in the reserved top band, outside the 3D axes.
FIG_3D_ARRAY_CENTER_Y = 0.97
FIG_3D_LEGEND_Y = 0.88
FIG_3D_LAYOUT_TOP = 0.74
FIG_3D_WIDTH_IN = 12.0
FIG_3D_HEIGHT_IN = 9.0
FIG_3D_ZOOM = 1.15
FIG_3D_SAVE_PAD_IN = 0.18

RTK_COLOR = "black"
ARRAY_COLOR = "#2ca02c"
RTK_START_COLOR = "#1b9e77"
RTK_END_COLOR = "#d62728"

# Explicit origin guides are enabled by the publication entry point
# plot_compare_rtk_srp_cnn_trajectory.py. Keeping this switch here avoids
# changing the appearance of other legacy entry points that reuse this file.
SHOW_EXPLICIT_ARRAY_ORIGIN = False
ORIGIN_CONTEXT_FRACTION = 0.10
ORIGIN_MARKER_SIZE_2D = 180
ORIGIN_MARKER_SIZE_3D = 150
ORIGIN_GUIDE_COLOR = "#555555"
ORIGIN_X_AXIS_COLOR = "#d62728"
ORIGIN_Y_AXIS_COLOR = "#1f77b4"
ORIGIN_Z_AXIS_COLOR = "#9467bd"

RTK_LINEWIDTH_2D = 2.8
RTK_LINEWIDTH_3D = 3.0
PRED_LINEWIDTH_2D = 1.8
PRED_LINEWIDTH_3D = 1.8

PRED_MARKER_SIZE = 3.0
PRED_ALPHA = 0.9
RTK_ENDPOINT_MARKER_SIZE_2D = 90
RTK_ENDPOINT_MARKER_SIZE_3D = 70

# 是否在预测轨迹上画点
PLOT_PRED_POINTS = True

# 是否保存对齐后的单独算法 CSV
SAVE_METHOD_CSV = True

# Also save an interactive 3D HTML figure that can be rotated and zoomed in a browser.
SAVE_INTERACTIVE_3D_HTML = True

# Extra spacing between 3D axis labels and axes in the static 03 figure.
AXIS_3D_LABELPAD = 14


# =========================================================
# 2. 工具函数
# =========================================================

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_figure(path, dpi=FIG_DPI, **savefig_kwargs):
    path = Path(path)
    plt.savefig(path, dpi=dpi, **savefig_kwargs)

    if SAVE_PDF_FIGURES:
        pdf_path = path.with_suffix(".pdf")
        plt.savefig(pdf_path, dpi=dpi, format="pdf", **savefig_kwargs)


def read_csv_robust(path):
    path = Path(path)
    last_err = None

    for enc in ["utf-8-sig", "utf-8", "gbk", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as e:
            last_err = e
        except Exception as e:
            last_err = e
            try:
                return pd.read_csv(path, encoding=enc, encoding_errors="replace")
            except Exception:
                pass

    raise RuntimeError(f"CSV 读取失败：{path}，最后错误：{last_err}")


def nmea_to_decimal(value, direction):
    """
    NMEA 经纬度转十进制度。

    纬度 N/S: ddmm.mmmmm
    经度 E/W: dddmm.mmmmm
    """
    if pd.isna(value) or pd.isna(direction):
        return np.nan

    s = str(value).strip()
    d = str(direction).strip().upper()

    if s == "" or d == "":
        return np.nan

    deg_len = 2 if d in ["N", "S"] else 3

    try:
        if len(s) <= deg_len:
            return np.nan

        deg = int(s[:deg_len])
        minute = float(s[deg_len:])
        dec = deg + minute / 60.0

        if d in ["S", "W"]:
            dec = -dec

        return float(dec)

    except Exception:
        return np.nan


def add_decimal_llh(df):
    required = ["lat_nmea", "lat_dir", "lon_nmea", "lon_dir"]

    for c in required:
        if c not in df.columns:
            raise ValueError(f"RTK 表缺少列：{c}")

    df = df.copy()

    df["lat_deg"] = [
        nmea_to_decimal(v, d)
        for v, d in zip(df["lat_nmea"], df["lat_dir"])
    ]

    df["lon_deg"] = [
        nmea_to_decimal(v, d)
        for v, d in zip(df["lon_nmea"], df["lon_dir"])
    ]

    for c in ["quality", "sats", "hdop", "alt_m", "age", "station"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "pc_time" in df.columns:
        df["datetime"] = pd.to_datetime(df["pc_time"], errors="coerce")

    return df


def clean_rtk_basic(df, label="RTK"):
    """
    RTK 基础清洗：
    1. 经纬度有效；
    2. alt 有效；
    3. quality=4；
    4. 经纬度区域过滤；
    5. HDOP 过滤。
    """
    df = add_decimal_llh(df)
    df["bad_reason"] = ""

    rejected = []

    def reject(mask, reason):
        nonlocal df, rejected

        mask = mask.fillna(False) if hasattr(mask, "fillna") else mask
        mask = np.asarray(mask, dtype=bool)

        if mask.sum() > 0:
            tmp = df.loc[mask].copy()
            tmp["bad_reason"] = reason
            rejected.append(tmp)
            df = df.loc[~mask].copy()

    reject(df["lat_deg"].isna() | df["lon_deg"].isna(), "invalid_latlon")

    if "alt_m" in df.columns:
        reject(df["alt_m"].isna(), "invalid_alt")

    if USE_ONLY_FIXED and "quality" in df.columns:
        reject(df["quality"] != FIXED_QUALITY_VALUE, "not_rtk_fixed")

    if ENABLE_REGION_FILTER:
        reject(
            (df["lat_deg"] < LAT_MIN) |
            (df["lat_deg"] > LAT_MAX) |
            (df["lon_deg"] < LON_MIN) |
            (df["lon_deg"] > LON_MAX),
            "out_of_region",
        )

    if "hdop" in df.columns:
        reject(df["hdop"] > MAX_HDOP, "hdop_too_large")

    if "datetime" in df.columns:
        df = df.sort_values("datetime").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    if len(rejected) > 0:
        rejected_df = pd.concat(rejected, ignore_index=True)
    else:
        rejected_df = pd.DataFrame()

    print(f"[{label}] 清洗后保留 {len(df)} 点，删除 {len(rejected_df)} 点")

    return df, rejected_df


def compute_center_from_file(center_file):
    center_raw = read_csv_robust(center_file)
    center, center_bad = clean_rtk_basic(center_raw, label="CENTER")

    if len(center) == 0:
        raise RuntimeError("阵列中心 RTK 文件清洗后没有有效点")

    if CENTER_STAT.lower() == "mean":
        lat0 = float(center["lat_deg"].mean())
        lon0 = float(center["lon_deg"].mean())
        alt0 = float(center["alt_m"].mean())
    else:
        lat0 = float(center["lat_deg"].median())
        lon0 = float(center["lon_deg"].median())
        alt0 = float(center["alt_m"].median())

    alt0 = alt0 + float(ARRAY_ALT_OFFSET_M)

    if len(center) > 1:
        lat_std_m = center["lat_deg"].std(ddof=1) * 111320.0
        lon_std_m = (
            center["lon_deg"].std(ddof=1)
            * 111320.0
            * math.cos(math.radians(lat0))
        )
        alt_std_m = center["alt_m"].std(ddof=1)
    else:
        lat_std_m = 0.0
        lon_std_m = 0.0
        alt_std_m = 0.0

    print("\n" + "=" * 80)
    print("阵列中心 RTK 原点")
    print("=" * 80)
    print(f"CENTER_STAT = {CENTER_STAT}")
    print(f"ARRAY_LAT_DEG = {lat0:.12f}")
    print(f"ARRAY_LON_DEG = {lon0:.12f}")
    print(f"ARRAY_ALT_M   = {alt0:.4f} m")
    print(f"ARRAY_ALT_OFFSET_M = {ARRAY_ALT_OFFSET_M:+.3f} m")
    print(
        f"中心点采样稳定性："
        f"lat std≈{lat_std_m:.3f} m, "
        f"lon std≈{lon_std_m:.3f} m, "
        f"alt std≈{alt_std_m:.3f} m"
    )
    print("=" * 80)

    return lat0, lon0, alt0, center, center_bad


def enu_from_latlon(lat_deg, lon_deg, lat0_deg, lon0_deg):
    """
    经纬度转近似 ENU 坐标。
    """
    R = 6378137.0

    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    lat0 = np.deg2rad(lat0_deg)
    lon0 = np.deg2rad(lon0_deg)

    east = (lon - lon0) * np.cos(lat0) * R
    north = (lat - lat0) * R

    return east, north


def enu_to_front_left(east, north, heading_deg_from_north):
    """
    ENU 坐标转换为阵列坐标系。

    x_front：阵列正前方
    y_left ：阵列左侧
    """
    h = np.deg2rad(heading_deg_from_north)

    x_front = east * np.sin(h) + north * np.cos(h)
    y_left = -east * np.cos(h) + north * np.sin(h)

    return x_front, y_left


def spherical_to_front_left_up(r, az_deg, el_deg):
    """
    使用 range + az/el 转换为阵列坐标系下 xyz。

    az:
        阵列坐标系方位角，0 deg 为 x_front 正方向；
        逆时针为正，即 y_left 正方向为 +90 deg。

    el:
        仰角，水平面为 0 deg，向上为正。
    """
    az = np.deg2rad(np.asarray(az_deg, dtype=float))
    el = np.deg2rad(np.asarray(el_deg, dtype=float))
    r = np.asarray(r, dtype=float)

    x = r * np.cos(el) * np.cos(az)
    y = r * np.cos(el) * np.sin(az)
    z = r * np.sin(el)

    return x, y, z


def wrap180(x):
    return ((np.asarray(x, dtype=float) + 180.0) % 360.0) - 180.0


def parse_pred_time(pred):
    """
    预测表时间解析。

    优先使用 time_str；
    若没有 time_str，则使用 pc_time，按 Unix 秒解析。
    """
    if "time_str" in pred.columns:
        t = pd.to_datetime(pred["time_str"], errors="coerce")
        if t.notna().sum() > 0:
            return t

    if "pc_time" in pred.columns:
        return pd.to_datetime(pred["pc_time"], unit="s", errors="coerce")

    raise ValueError("预测表缺少 time_str 或 pc_time 列")


def set_axes_equal_3d(ax, x, y, z, zoom=1.0):
    """
    让 3D 坐标轴比例一致。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

    if valid.sum() == 0:
        return

    x = x[valid]
    y = y[valid]
    z = z[valid]

    xm = 0.5 * (x.max() + x.min())
    ym = 0.5 * (y.max() + y.min())
    zm = 0.5 * (z.max() + z.min())

    r = 0.5 * max(
        x.max() - x.min(),
        y.max() - y.min(),
        z.max() - z.min(),
        1e-6,
    )

    ax.set_xlim(xm - r, xm + r)
    ax.set_ylim(ym - r, ym + r)
    ax.set_zlim(zm - r, zm + r)

    try:
        ax.set_box_aspect((1, 1, 1), zoom=float(zoom))
    except Exception:
        pass


def equal_axis_ranges_3d(x, y, z):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

    if valid.sum() == 0:
        return None

    x = x[valid]
    y = y[valid]
    z = z[valid]

    xm = 0.5 * (x.max() + x.min())
    ym = 0.5 * (y.max() + y.min())
    zm = 0.5 * (z.max() + z.min())

    r = 0.5 * max(
        x.max() - x.min(),
        y.max() - y.min(),
        z.max() - z.min(),
        1e-6,
    )

    return {
        "x": [xm - r, xm + r],
        "y": [ym - r, ym + r],
        "z": [zm - r, zm + r],
    }


def mpl_linestyle_to_plotly_dash(linestyle):
    return {
        "-": "solid",
        "--": "dash",
        "-.": "dashdot",
        ":": "dot",
    }.get(linestyle, "solid")


def add_rtk_start_end_2d(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) == 0 or len(y) == 0:
        return

    plt.scatter(
        [x[0]],
        [y[0]],
        marker="^",
        s=RTK_ENDPOINT_MARKER_SIZE_2D,
        color=RTK_START_COLOR,
        edgecolors="black",
        linewidths=0.6,
        zorder=5,
        label="RTK start",
    )
    plt.scatter(
        [x[-1]],
        [y[-1]],
        marker="s",
        s=RTK_ENDPOINT_MARKER_SIZE_2D,
        color=RTK_END_COLOR,
        edgecolors="black",
        linewidths=0.6,
        zorder=5,
        label="RTK end",
    )


def add_rtk_start_end_3d(ax, x, y, z):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    if len(x) == 0 or len(y) == 0 or len(z) == 0:
        return

    ax.scatter(
        [x[0]],
        [y[0]],
        [z[0]],
        marker="^",
        s=RTK_ENDPOINT_MARKER_SIZE_3D,
        color=RTK_START_COLOR,
        edgecolors="black",
        linewidths=0.6,
        depthshade=False,
        label="RTK start",
    )
    ax.scatter(
        [x[-1]],
        [y[-1]],
        [z[-1]],
        marker="s",
        s=RTK_ENDPOINT_MARKER_SIZE_3D,
        color=RTK_END_COLOR,
        edgecolors="black",
        linewidths=0.6,
        depthshade=False,
        label="RTK end",
    )


def add_array_origin_2d(ax, x_name="x", y_name="y"):
    """Mark the array center unambiguously as the 2D coordinate origin."""
    if SHOW_EXPLICIT_ARRAY_ORIGIN:
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        span = max(xmax - xmin, ymax - ymin, 1.0)
        margin = ORIGIN_CONTEXT_FRACTION * span

        # Keep the origin visibly inside the plotting area even when all UAV
        # measurements lie in a single quadrant relative to the array.
        ax.set_xlim(min(xmin, -margin), max(xmax, margin))
        ax.set_ylim(min(ymin, -margin), max(ymax, margin))
        ax.set_aspect("equal", adjustable="box")
        ax.axhline(
            0.0,
            color=ORIGIN_GUIDE_COLOR,
            linestyle=":",
            linewidth=1.4,
            alpha=0.75,
            zorder=1,
        )
        ax.axvline(
            0.0,
            color=ORIGIN_GUIDE_COLOR,
            linestyle=":",
            linewidth=1.4,
            alpha=0.75,
            zorder=1,
        )

        axis_length = 0.75 * margin
        ax.annotate(
            "",
            xy=(axis_length, 0.0),
            xytext=(0.0, 0.0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": ORIGIN_X_AXIS_COLOR,
                "linewidth": 1.8,
            },
            zorder=7,
        )
        ax.annotate(
            "",
            xy=(0.0, axis_length),
            xytext=(0.0, 0.0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": ORIGIN_Y_AXIS_COLOR,
                "linewidth": 1.8,
            },
            zorder=7,
        )
        ax.text(
            axis_length,
            0.0,
            f" +{x_name}",
            color=ORIGIN_X_AXIS_COLOR,
            ha="left",
            va="bottom",
            fontsize=11,
            zorder=8,
        )
        ax.text(
            0.0,
            axis_length,
            f"+{y_name} ",
            color=ORIGIN_Y_AXIS_COLOR,
            ha="right",
            va="bottom",
            fontsize=11,
            zorder=8,
        )

    ax.scatter(
        [0.0],
        [0.0],
        marker="X",
        s=(ORIGIN_MARKER_SIZE_2D if SHOW_EXPLICIT_ARRAY_ORIGIN else 90),
        color=ARRAY_COLOR,
        edgecolors="black",
        linewidths=0.8,
        zorder=9,
        label=(
            "Array center: O=(0, 0)"
            if SHOW_EXPLICIT_ARRAY_ORIGIN
            else "Array center"
        ),
    )

    if SHOW_EXPLICIT_ARRAY_ORIGIN:
        ax.annotate(
            "Array center = origin\nO = (0, 0)",
            xy=(0.0, 0.0),
            xycoords="data",
            xytext=(28, -52),
            textcoords="offset points",
            ha="left",
            va="top",
            color="#1b5e20",
            fontweight="bold",
            fontsize=11,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": ARRAY_COLOR,
                "alpha": 0.94,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": ARRAY_COLOR,
                "linewidth": 1.6,
            },
            zorder=10,
        )


def add_origin_context_3d(x, y, z):
    """Add invisible extents so O=(0,0,0) is not stuck on a 3D box edge."""
    if not SHOW_EXPLICIT_ARRAY_ORIGIN:
        return x, y, z

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    span = max(np.ptp(x), np.ptp(y), np.ptp(z), 1.0)
    margin = ORIGIN_CONTEXT_FRACTION * span
    return (
        np.concatenate([x, [-margin, margin, 0.0, 0.0, 0.0, 0.0]]),
        np.concatenate([y, [0.0, 0.0, -margin, margin, 0.0, 0.0]]),
        np.concatenate([z, [0.0, 0.0, 0.0, 0.0, -margin, margin]]),
    )


def add_array_origin_3d(ax):
    """Draw the array marker and a coordinate triad rooted at (0,0,0)."""
    ax.scatter(
        [0.0],
        [0.0],
        [0.0],
        marker="X",
        s=(ORIGIN_MARKER_SIZE_3D if SHOW_EXPLICIT_ARRAY_ORIGIN else 90),
        color=ARRAY_COLOR,
        edgecolors="black",
        linewidths=0.8,
        label=(
            "Array center: O=(0, 0, 0)"
            if SHOW_EXPLICIT_ARRAY_ORIGIN
            else "Array center"
        ),
        depthshade=False,
        zorder=10,
    )

    if not SHOW_EXPLICIT_ARRAY_ORIGIN:
        return

    xmin, xmax = ax.get_xlim3d()
    ymin, ymax = ax.get_ylim3d()
    zmin, zmax = ax.get_zlim3d()
    span = max(xmax - xmin, ymax - ymin, zmax - zmin, 1.0)
    axis_length = ORIGIN_CONTEXT_FRACTION * span * 0.80

    # Dotted full zero axes show that the three directions intersect exactly
    # at the array marker. The solid arrows identify the positive directions.
    ax.plot(
        [xmin, xmax], [0.0, 0.0], [0.0, 0.0],
        color=ORIGIN_X_AXIS_COLOR, linestyle=":", linewidth=1.2, alpha=0.60,
    )
    ax.plot(
        [0.0, 0.0], [ymin, ymax], [0.0, 0.0],
        color=ORIGIN_Y_AXIS_COLOR, linestyle=":", linewidth=1.2, alpha=0.60,
    )
    ax.plot(
        [0.0, 0.0], [0.0, 0.0], [zmin, zmax],
        color=ORIGIN_Z_AXIS_COLOR, linestyle=":", linewidth=1.2, alpha=0.60,
    )
    for dx, dy, dz, color in (
        (axis_length, 0.0, 0.0, ORIGIN_X_AXIS_COLOR),
        (0.0, axis_length, 0.0, ORIGIN_Y_AXIS_COLOR),
        (0.0, 0.0, axis_length, ORIGIN_Z_AXIS_COLOR),
    ):
        ax.quiver(
            0.0, 0.0, 0.0,
            dx, dy, dz,
            color=color,
            linewidth=2.0,
            arrow_length_ratio=0.18,
        )
    # ax.text(axis_length, 0.0, 0.0, "+x_front", color=ORIGIN_X_AXIS_COLOR)
    # ax.text(0.0, axis_length, 0.0, "+y_left", color=ORIGIN_Y_AXIS_COLOR)
    # ax.text(0.0, 0.0, axis_length, "+z_up", color=ORIGIN_Z_AXIS_COLOR)
    ax.figure.text(
        0.50,
        FIG_3D_ARRAY_CENTER_Y,
        "Array center = coordinate origin  O=(0, 0, 0)",
        transform=ax.figure.transFigure,
        ha="center",
        va="top",
        color="#1b5e20",
        fontweight="bold",
        fontsize=FIG_3D_ARRAY_CENTER_FONT_SIZE_PT,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": ARRAY_COLOR,
            "alpha": 0.94,
        },
    )


def save_interactive_3d_html(out_path, rtk, pred_trajs, x_all, y_all, z_all):
    if go is None:
        print("[WARN] Plotly is not installed; skip interactive 3D HTML output.")
        return

    traces = [
        go.Scatter3d(
            x=rtk["x_front_m"],
            y=rtk["y_left_m"],
            z=rtk["z_up_m"],
            mode="lines",
            name="RTK trajectory",
            line={
                "color": RTK_COLOR,
                "width": RTK_LINEWIDTH_3D,
            },
            hovertemplate=(
                "RTK<br>"
                "x=%{x:.3f} m<br>"
                "y=%{y:.3f} m<br>"
                "z=%{z:.3f} m"
                "<extra></extra>"
            ),
        )
    ]

    rtk_x = rtk["x_front_m"].to_numpy(dtype=float)
    rtk_y = rtk["y_left_m"].to_numpy(dtype=float)
    rtk_z = rtk["z_up_m"].to_numpy(dtype=float)

    if len(rtk_x) > 0:
        traces.extend(
            [
                go.Scatter3d(
                    x=[rtk_x[0]],
                    y=[rtk_y[0]],
                    z=[rtk_z[0]],
                    mode="markers",
                    name="RTK start",
                    marker={
                        "symbol": "diamond",
                        "size": 7,
                        "color": RTK_START_COLOR,
                        "line": {"width": 1, "color": "black"},
                    },
                    hovertemplate=(
                        "RTK start<br>"
                        "x=%{x:.3f} m<br>"
                        "y=%{y:.3f} m<br>"
                        "z=%{z:.3f} m"
                        "<extra></extra>"
                    ),
                ),
                go.Scatter3d(
                    x=[rtk_x[-1]],
                    y=[rtk_y[-1]],
                    z=[rtk_z[-1]],
                    mode="markers",
                    name="RTK end",
                    marker={
                        "symbol": "square",
                        "size": 7,
                        "color": RTK_END_COLOR,
                        "line": {"width": 1, "color": "black"},
                    },
                    hovertemplate=(
                        "RTK end<br>"
                        "x=%{x:.3f} m<br>"
                        "y=%{y:.3f} m<br>"
                        "z=%{z:.3f} m"
                        "<extra></extra>"
                    ),
                ),
            ]
        )

    for method_name, d in pred_trajs.items():
        mode = "lines+markers" if PLOT_PRED_POINTS else "lines"
        datetimes = pd.to_datetime(d["datetime"], errors="coerce").strftime(
            "%Y-%m-%d %H:%M:%S.%f"
        )

        traces.append(
            go.Scatter3d(
                x=d["x_pred"],
                y=d["y_pred"],
                z=d["z_pred"],
                mode=mode,
                name=f"{method_name} trajectory",
                line={
                    "color": d["color"],
                    "width": PRED_LINEWIDTH_3D,
                    "dash": mpl_linestyle_to_plotly_dash(d["linestyle"]),
                },
                marker={
                    "size": max(PRED_MARKER_SIZE, 2),
                    "color": d["color"],
                    "opacity": PRED_ALPHA,
                },
                opacity=PRED_ALPHA,
                customdata=np.column_stack(
                    [
                        datetimes,
                        d["t"],
                        d["az_pred"],
                        d["el_pred"],
                        d["pos_err_3d"],
                    ]
                ),
                hovertemplate=(
                    method_name + "<br>"
                    "time=%{customdata[0]}<br>"
                    "t=%{customdata[1]:.3f} s<br>"
                    "x=%{x:.3f} m<br>"
                    "y=%{y:.3f} m<br>"
                    "z=%{z:.3f} m<br>"
                    "az=%{customdata[2]:.3f} deg<br>"
                    "el=%{customdata[3]:.3f} deg<br>"
                    "3D err=%{customdata[4]:.3f} m"
                    "<extra></extra>"
                ),
            )
        )

    traces.append(
        go.Scatter3d(
            x=[0],
            y=[0],
            z=[0],
            mode="markers",
            name="Array center: O=(0, 0, 0)",
            marker={
                "symbol": "x",
                "size": 7,
                "color": ARRAY_COLOR,
                "line": {"width": 2, "color": ARRAY_COLOR},
            },
            hovertemplate=(
                "Array center = coordinate origin<br>"
                "x=0 m<br>y=0 m<br>z=0 m<extra></extra>"
            ),
        )
    )

    ranges = equal_axis_ranges_3d(x_all, y_all, z_all)
    scene = {
        "xaxis": {"title": "x_front (m)", "showspikes": False},
        "yaxis": {"title": "y_left (m)", "showspikes": False},
        "zaxis": {"title": "z_up (m)", "showspikes": False},
        "aspectmode": "cube",
        "camera": {
            "eye": {"x": 1.35, "y": -1.65, "z": 1.15},
        },
        "dragmode": "turntable",
    }

    if ranges is not None:
        scene["xaxis"]["range"] = ranges["x"]
        scene["yaxis"]["range"] = ranges["y"]
        scene["zaxis"]["range"] = ranges["z"]

    fig = go.Figure(data=traces)
    fig.update_layout(
        # title="RTK vs Predicted Trajectories - 3D, raw az/el",
        scene=scene,
        margin={"l": 0, "r": 0, "t": 48, "b": 0},
        legend={
            "x": 0.02,
            "y": 0.98,
            "bgcolor": "rgba(255,255,255,0.85)",
        },
        template="plotly_white",
    )

    fig.write_html(
        out_path,
        include_plotlyjs=True,
        full_html=True,
        config={
            "displaylogo": False,
            "scrollZoom": True,
            "responsive": True,
        },
    )
    print(f"Saved interactive 3D trajectory HTML: {out_path}")


def rmse(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        return np.nan

    return float(np.sqrt(np.mean(x ** 2)))


def mae_abs(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        return np.nan

    return float(np.mean(np.abs(x)))


def check_prediction_columns(pred):
    """
    检查双算法 raw 角度列是否存在。
    """
    print("\n" + "=" * 80)
    print("预测 CSV 列名检查")
    print("=" * 80)

    print("预测 CSV 当前列名：")
    for c in pred.columns:
        print("  ", c)

    print("-" * 80)

    for method_name, cfg in METHOD_CONFIGS.items():
        missing_cols = [
            col for col in [cfg["az_col"], cfg["el_col"]]
            if col not in pred.columns
        ]
        if missing_cols and cfg.get("optional", False):
            print(f"[SKIP] {method_name} optional columns are absent: {missing_cols}")
            continue
        for col in [cfg["az_col"], cfg["el_col"]]:
            if col not in pred.columns:
                raise ValueError(
                    f"{method_name} 缺少列：{col}\n"
                    f"请检查预测 CSV 是否来自双算法实时脚本，"
                    f"并确认使用 raw 初始角度列。"
                )

        conf_col = cfg.get("conf_col", None)
        if conf_col is not None and conf_col not in pred.columns:
            print(f"[WARN] {method_name} 未找到置信列：{conf_col}，USE_ONLY_CONFIDENT 将无法对该算法生效。")

        print(
            f"{method_name:12s}: "
            f"az_col={cfg['az_col']} | "
            f"el_col={cfg['el_col']} | "
            f"conf_col={cfg.get('conf_col', None)}"
        )

    print("=" * 80)


# =========================================================
# 3. 主程序
# =========================================================

def main():
    ensure_dir(OUT_DIR)
    out_dir = Path(OUT_DIR)

    # =====================================================
    # 3.1 读取阵列中心 RTK，计算原点
    # =====================================================
    lat0, lon0, alt0, center_clean, center_bad = compute_center_from_file(CENTER_RTK_FILE)

    center_clean.to_csv(
        out_dir / "center_rtk_clean_used.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if len(center_bad) > 0:
        center_bad.to_csv(
            out_dir / "center_rtk_rejected.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # =====================================================
    # 3.2 读取并清洗无人机 RTK
    # =====================================================
    rtk_raw = read_csv_robust(RTK_FILE)
    rtk, rtk_bad = clean_rtk_basic(rtk_raw, label="UAV_RTK")

    if len(rtk) < 2:
        raise RuntimeError("无人机 RTK 有效点太少")

    east, north = enu_from_latlon(
        rtk["lat_deg"].to_numpy(dtype=float),
        rtk["lon_deg"].to_numpy(dtype=float),
        lat0,
        lon0,
    )

    z_up = rtk["alt_m"].to_numpy(dtype=float) - alt0

    x_front, y_left = enu_to_front_left(
        east,
        north,
        ARRAY_FRONT_HEADING_DEG_FROM_NORTH,
    )

    rtk["east_m"] = east
    rtk["north_m"] = north
    rtk["x_front_m"] = x_front
    rtk["y_left_m"] = y_left
    rtk["z_up_m"] = z_up

    rtk["range_m"] = np.sqrt(
        rtk["x_front_m"] ** 2
        + rtk["y_left_m"] ** 2
        + rtk["z_up_m"] ** 2
    )

    rtk["az_rtk_deg"] = np.rad2deg(
        np.arctan2(rtk["y_left_m"], rtk["x_front_m"])
    )

    rtk["el_rtk_deg"] = np.rad2deg(
        np.arctan2(
            rtk["z_up_m"],
            np.sqrt(rtk["x_front_m"] ** 2 + rtk["y_left_m"] ** 2),
        )
    )

    # 过滤距离过远的点
    bad_far = rtk["range_m"] > MAX_LOCAL_RANGE_M

    if bad_far.any():
        tmp = rtk.loc[bad_far].copy()
        tmp["bad_reason"] = "too_far_from_array_center"

        if len(rtk_bad) > 0:
            rtk_bad = pd.concat([rtk_bad, tmp], ignore_index=True)
        else:
            rtk_bad = tmp

        rtk = rtk.loc[~bad_far].copy().reset_index(drop=True)

    # 相邻跳变过滤
    if len(rtk) >= 2:
        step = np.sqrt(
            rtk["x_front_m"].diff() ** 2
            + rtk["y_left_m"].diff() ** 2
        )

        bad_step = (step > MAX_LOCAL_STEP_M).fillna(False)

        if bad_step.any():
            tmp = rtk.loc[bad_step].copy()
            tmp["bad_reason"] = "local_step_jump"

            if len(rtk_bad) > 0:
                rtk_bad = pd.concat([rtk_bad, tmp], ignore_index=True)
            else:
                rtk_bad = tmp

            rtk = rtk.loc[~bad_step].copy().reset_index(drop=True)

    rtk.to_csv(
        out_dir / "uav_rtk_clean_array_frame.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if len(rtk_bad) > 0:
        rtk_bad.to_csv(
            out_dir / "uav_rtk_rejected_points.csv",
            index=False,
            encoding="utf-8-sig",
        )
    else:
        pd.DataFrame().to_csv(
            out_dir / "uav_rtk_rejected_points.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print("\n" + "=" * 80)
    print("无人机 RTK 相对阵列中心范围")
    print("=" * 80)
    print(f"East  : {rtk['east_m'].min():.3f} ~ {rtk['east_m'].max():.3f} m")
    print(f"North : {rtk['north_m'].min():.3f} ~ {rtk['north_m'].max():.3f} m")
    print(f"x: {rtk['x_front_m'].min():.3f} ~ {rtk['x_front_m'].max():.3f} m")
    print(f"y: {rtk['y_left_m'].min():.3f} ~ {rtk['y_left_m'].max():.3f} m")
    print(f"z: {rtk['z_up_m'].min():.3f} ~ {rtk['z_up_m'].max():.3f} m")
    print(f"range : {rtk['range_m'].min():.3f} ~ {rtk['range_m'].max():.3f} m")
    print(f"RTK az: {rtk['az_rtk_deg'].min():.3f} ~ {rtk['az_rtk_deg'].max():.3f} deg")
    print(f"RTK el: {rtk['el_rtk_deg'].min():.3f} ~ {rtk['el_rtk_deg'].max():.3f} deg")
    print("=" * 80)

    # =====================================================
    # 3.3 读取双算法预测表
    # =====================================================
    pred = read_csv_robust(PRED_FILE)

    check_prediction_columns(pred)

    pred["datetime"] = parse_pred_time(pred)
    pred["datetime"] = pred["datetime"] + pd.to_timedelta(
        PRED_TIME_OFFSET_SEC,
        unit="s",
    )

    pred_use_base = pred.dropna(subset=["datetime"]).copy()
    pred_use_base = pred_use_base.sort_values("datetime").reset_index(drop=True)

    if len(pred_use_base) == 0:
        raise RuntimeError("预测有效点为空")

    # =====================================================
    # 3.4 RTK 时间轴
    # =====================================================
    if "datetime" not in rtk.columns or rtk["datetime"].isna().all():
        raise RuntimeError("RTK 数据中没有有效 datetime，请检查 pc_time 列。")

    t0 = rtk["datetime"].iloc[0]

    t_rtk = (
        rtk["datetime"] - t0
    ).dt.total_seconds().to_numpy(dtype=float)

    if len(t_rtk) < 2:
        raise RuntimeError("RTK 时间点太少，无法插值。")

    # =====================================================
    # 3.5 分别处理两种算法
    # =====================================================
    pred_trajs = {}
    cmp_all_list = []

    for method_name, cfg in METHOD_CONFIGS.items():
        az_col = cfg["az_col"]
        el_col = cfg["el_col"]
        conf_col = cfg.get("conf_col", None)
        if cfg.get("optional", False) and (az_col not in pred_use_base.columns or el_col not in pred_use_base.columns):
            continue

        tmp = pred_use_base.copy()

        # 按算法分别筛选 confident
        if USE_ONLY_CONFIDENT and conf_col is not None and conf_col in tmp.columns:
            tmp = tmp[tmp[conf_col] == 1].copy()

        tmp = tmp.dropna(subset=["datetime", az_col, el_col]).copy()
        tmp = tmp.sort_values("datetime").reset_index(drop=True)

        if len(tmp) == 0:
            print(f"[WARN] {method_name} 没有有效预测点，跳过。")
            continue

        t_pred = (
            tmp["datetime"] - t0
        ).dt.total_seconds().to_numpy(dtype=float)

        valid_time = (t_pred >= t_rtk.min()) & (t_pred <= t_rtk.max())

        tmp = tmp.loc[valid_time].copy().reset_index(drop=True)
        t_pred = t_pred[valid_time]

        if len(tmp) == 0:
            print(f"[WARN] {method_name} 与 RTK 时间没有重叠，跳过。")
            continue

        az_pred = pd.to_numeric(
            tmp[az_col],
            errors="coerce",
        ).to_numpy(dtype=float)

        el_pred = pd.to_numeric(
            tmp[el_col],
            errors="coerce",
        ).to_numpy(dtype=float)

        valid_angle = np.isfinite(az_pred) & np.isfinite(el_pred)

        tmp = tmp.loc[valid_angle].copy().reset_index(drop=True)
        t_pred = t_pred[valid_angle]
        az_pred = az_pred[valid_angle]
        el_pred = el_pred[valid_angle]

        if len(tmp) == 0:
            print(f"[WARN] {method_name} raw 角度有效点为空，跳过。")
            continue

        # RTK 插值到该算法预测时刻
        x_rtk_i = np.interp(
            t_pred,
            t_rtk,
            rtk["x_front_m"].to_numpy(dtype=float),
        )

        y_rtk_i = np.interp(
            t_pred,
            t_rtk,
            rtk["y_left_m"].to_numpy(dtype=float),
        )

        z_rtk_i = np.interp(
            t_pred,
            t_rtk,
            rtk["z_up_m"].to_numpy(dtype=float),
        )

        range_rtk_i = np.sqrt(
            x_rtk_i ** 2
            + y_rtk_i ** 2
            + z_rtk_i ** 2
        )

        az_rtk_i = np.rad2deg(
            np.arctan2(y_rtk_i, x_rtk_i)
        )

        el_rtk_i = np.rad2deg(
            np.arctan2(
                z_rtk_i,
                np.sqrt(x_rtk_i ** 2 + y_rtk_i ** 2),
            )
        )

        # 用 RTK range + raw 预测 az/el 重建预测轨迹
        x_pred, y_pred, z_pred = spherical_to_front_left_up(
            range_rtk_i,
            az_pred,
            el_pred,
        )

        az_err = wrap180(az_pred - az_rtk_i)
        el_err = el_pred - el_rtk_i

        err_x = x_pred - x_rtk_i
        err_y = y_pred - y_rtk_i
        err_z = z_pred - z_rtk_i

        pos_err_xy = np.sqrt(err_x ** 2 + err_y ** 2)
        pos_err_3d = np.sqrt(err_x ** 2 + err_y ** 2 + err_z ** 2)

        method_color = cfg.get("color", None)

        pred_trajs[method_name] = {
            "t": t_pred,
            "datetime": tmp["datetime"].to_numpy(),
            "az_pred": az_pred,
            "el_pred": el_pred,
            "az_rtk": az_rtk_i,
            "el_rtk": el_rtk_i,
            "x_rtk": x_rtk_i,
            "y_rtk": y_rtk_i,
            "z_rtk": z_rtk_i,
            "range_rtk": range_rtk_i,
            "x_pred": x_pred,
            "y_pred": y_pred,
            "z_pred": z_pred,
            "az_err": az_err,
            "el_err": el_err,
            "err_x": err_x,
            "err_y": err_y,
            "err_z": err_z,
            "pos_err_xy": pos_err_xy,
            "pos_err_3d": pos_err_3d,
            "color": method_color,
            "linestyle": cfg.get("linestyle", "-"),
        }

        cmp_method = pd.DataFrame({
            "method": method_name,
            "datetime_pred": tmp["datetime"],
            "time_s_from_rtk_start": t_pred,

            "az_pred_raw_deg": az_pred,
            "el_pred_raw_deg": el_pred,

            "az_rtk_deg": az_rtk_i,
            "el_rtk_deg": el_rtk_i,

            "az_err_deg": az_err,
            "el_err_deg": el_err,

            "x_rtk_m": x_rtk_i,
            "y_rtk_m": y_rtk_i,
            "z_rtk_m": z_rtk_i,
            "range_rtk_m": range_rtk_i,

            "x_pred_m": x_pred,
            "y_pred_m": y_pred,
            "z_pred_m": z_pred,

            "err_x_m": err_x,
            "err_y_m": err_y,
            "err_z_m": err_z,

            "pos_err_xy_m": pos_err_xy,
            "pos_err_3d_m": pos_err_3d,
        })

        # 保留原始置信和原因列，便于后续分析
        for extra_col in [
            conf_col,
            cfg.get("az_col", None),
            cfg.get("el_col", None),
            method_name.lower().replace("-", "_") + "_reason",
        ]:
            if extra_col is not None and extra_col in tmp.columns:
                cmp_method[extra_col] = tmp[extra_col].to_numpy()

        cmp_all_list.append(cmp_method)

        if SAVE_METHOD_CSV:
            safe_name = method_name.replace("-", "_").replace(" ", "_")
            cmp_method.to_csv(
                out_dir / f"trajectory_compare_{safe_name}_raw.csv",
                index=False,
                encoding="utf-8-sig",
            )

    if len(pred_trajs) == 0:
        raise RuntimeError("没有任何算法生成有效预测轨迹。")

    cmp_all = pd.concat(cmp_all_list, ignore_index=True)
    cmp_all.to_csv(
        out_dir / "trajectory_compare_dual_algorithms_raw.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # =====================================================
    # 3.6 统计输出
    # =====================================================
    print("\n" + "=" * 80)
    print("对齐统计：统一使用 raw 初始角度")
    print("=" * 80)

    summary_rows = []

    for method_name, d in pred_trajs.items():
        row = {
            "method": method_name,
            "n_points": int(len(d["t"])),

            "az_mae_deg": mae_abs(d["az_err"]),
            "el_mae_deg": mae_abs(d["el_err"]),
            "az_rmse_deg": rmse(d["az_err"]),
            "el_rmse_deg": rmse(d["el_err"]),

            "x_rmse_m": rmse(d["err_x"]),
            "y_rmse_m": rmse(d["err_y"]),
            "z_rmse_m": rmse(d["err_z"]),
            "xy_mae_m": float(np.nanmean(d["pos_err_xy"])),
            "xy_rmse_m": rmse(d["pos_err_xy"]),
            "err3d_mae_m": float(np.nanmean(d["pos_err_3d"])),
            "err3d_rmse_m": rmse(d["pos_err_3d"]),
        }

        summary_rows.append(row)

        print(
            f"{method_name:12s} | "
            f"n={row['n_points']:4d} | "
            f"Az MAE={row['az_mae_deg']:.3f} deg | "
            f"Az RMSE={row['az_rmse_deg']:.3f} deg | "
            f"El MAE={row['el_mae_deg']:.3f} deg | "
            f"El RMSE={row['el_rmse_deg']:.3f} deg | "
            f"XY MAE={row['xy_mae_m']:.3f} m | "
            f"XY RMSE={row['xy_rmse_m']:.3f} m | "
            f"3D MAE={row['err3d_mae_m']:.3f} m | "
            f"3D RMSE={row['err3d_rmse_m']:.3f} m"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        out_dir / "trajectory_compare_summary_raw.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"输出目录：{out_dir}")
    print("=" * 80)

    # =====================================================
    # 4. 绘图 1：RTK East/North
    # =====================================================
    plt.figure(figsize=(8, 7))

    plt.plot(
        rtk["east_m"],
        rtk["north_m"],
        marker="o",
        markersize=3,
        linewidth=1.8,
        label="UAV RTK",
    )

    add_rtk_start_end_2d(rtk["east_m"], rtk["north_m"])

    ax = plt.gca()
    plt.axis("equal")
    add_array_origin_2d(ax, x_name="East", y_name="North")

    plt.xlabel("East (m)")
    plt.ylabel("North (m)")
    # plt.title("UAV RTK trajectory, origin = array center")
    plt.grid(True)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, fontsize=10)
    plt.tight_layout()

    save_figure(out_dir / "01_rtk_east_north_array_center.png")

    if SHOW_FIG:
        plt.show()
    else:
        plt.close()

    # =====================================================
    # 5. 绘图 2：阵列坐标 XY 对比
    # =====================================================
    plt.figure(figsize=(8, 7))

    plt.plot(
        rtk["x_front_m"],
        rtk["y_left_m"],
        color=RTK_COLOR,
        linewidth=RTK_LINEWIDTH_2D,
        label="RTK cleaned trajectory",
    )

    add_rtk_start_end_2d(rtk["x_front_m"], rtk["y_left_m"])

    for method_name, d in pred_trajs.items():
        color = d["color"]

        plt.plot(
            d["x_pred"],
            d["y_pred"],
            color=color,
            linestyle=d["linestyle"],
            linewidth=PRED_LINEWIDTH_2D,
            alpha=PRED_ALPHA,
            label=f"{method_name} trajectory",
        )

        if PLOT_PRED_POINTS:
            plt.scatter(
                d["x_pred"],
                d["y_pred"],
                color=color,
                s=PRED_MARKER_SIZE,
                alpha=PRED_ALPHA,
            )

    ax = plt.gca()
    plt.axis("equal")
    add_array_origin_2d(ax, x_name="x_front", y_name="y_left")

    plt.xlabel("x_front (m)")
    plt.ylabel("y_left (m)")
    # plt.title("RTK vs Predicted Trajectories - XY, raw az/el")
    plt.grid(True)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, fontsize=10)
    plt.tight_layout()

    save_figure(out_dir / "02_xy_trajectory_compare_dual_raw.png")

    if SHOW_FIG:
        plt.show()
    else:
        plt.close()

    # =====================================================
    # 6. 绘图 3：3D 对比
    # =====================================================
    fig = plt.figure(figsize=(FIG_3D_WIDTH_IN, FIG_3D_HEIGHT_IN))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(
        rtk["x_front_m"],
        rtk["y_left_m"],
        rtk["z_up_m"],
        color=RTK_COLOR,
        linewidth=RTK_LINEWIDTH_3D,
        label="RTK cleaned trajectory",
    )

    add_rtk_start_end_3d(
        ax,
        rtk["x_front_m"],
        rtk["y_left_m"],
        rtk["z_up_m"],
    )

    for method_name, d in pred_trajs.items():
        color = d["color"]

        ax.plot(
            d["x_pred"],
            d["y_pred"],
            d["z_pred"],
            color=color,
            linestyle=d["linestyle"],
            linewidth=PRED_LINEWIDTH_3D,
            alpha=PRED_ALPHA,
            label=f"{method_name} trajectory",
        )

        if PLOT_PRED_POINTS:
            ax.scatter(
                d["x_pred"],
                d["y_pred"],
                d["z_pred"],
                color=color,
                s=PRED_MARKER_SIZE,
                alpha=PRED_ALPHA,
                depthshade=False,
            )

    ax.set_xlabel(
        "x_front (m)",
        labelpad=AXIS_3D_LABELPAD,
    )
    ax.set_ylabel(
        "y_left (m)",
        labelpad=AXIS_3D_LABELPAD,
    )
    ax.set_zlabel(
        "z_up (m)",
        labelpad=AXIS_3D_LABELPAD,
    )
    # ax.set_title("RTK vs Predicted Trajectories - 3D, raw az/el")
    ax.view_init(elev=FIG_3D_ELEV_DEG, azim=FIG_3D_AZIM_DEG)

    x_all_list = [rtk["x_front_m"].to_numpy(dtype=float), np.array([0.0])]
    y_all_list = [rtk["y_left_m"].to_numpy(dtype=float), np.array([0.0])]
    z_all_list = [rtk["z_up_m"].to_numpy(dtype=float), np.array([0.0])]

    for d in pred_trajs.values():
        x_all_list.append(d["x_pred"])
        y_all_list.append(d["y_pred"])
        z_all_list.append(d["z_pred"])

    x_all = np.concatenate(x_all_list)
    y_all = np.concatenate(y_all_list)
    z_all = np.concatenate(z_all_list)

    x_all, y_all, z_all = add_origin_context_3d(x_all, y_all, z_all)

    set_axes_equal_3d(ax, x_all, y_all, z_all, zoom=FIG_3D_ZOOM)
    add_array_origin_3d(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, FIG_3D_LEGEND_Y),
        bbox_transform=fig.transFigure,
        ncol=2,
        fontsize=FIG_3D_LEGEND_FONT_SIZE_PT,
        framealpha=0.88,
    )

    plt.tight_layout(rect=(0.0, 0.0, 1.0, FIG_3D_LAYOUT_TOP))

    save_figure(
        out_dir / "03_3d_trajectory_compare_dual_raw.png",
        bbox_inches="tight",
        pad_inches=FIG_3D_SAVE_PAD_IN,
    )

    if SAVE_INTERACTIVE_3D_HTML:
        save_interactive_3d_html(
            out_dir / "03_3d_trajectory_compare_dual_raw_interactive.html",
            rtk,
            pred_trajs,
            x_all,
            y_all,
            z_all,
        )

    if SHOW_FIG:
        plt.show()
    else:
        plt.close()

    # =====================================================
    # 7. 绘图 4：az/el 随时间对比
    # =====================================================
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    first_method = next(iter(pred_trajs.keys()))
    d0 = pred_trajs[first_method]

    axes[0].plot(
        d0["t"],
        d0["az_rtk"],
        color=RTK_COLOR,
        linewidth=2.2,
        label="RTK azimuth",
    )

    axes[1].plot(
        d0["t"],
        d0["el_rtk"],
        color=RTK_COLOR,
        linewidth=2.2,
        label="RTK elevation",
    )

    for method_name, d in pred_trajs.items():
        color = d["color"]

        axes[0].plot(
            d["t"],
            d["az_pred"],
            color=color,
            linewidth=1.5,
            alpha=PRED_ALPHA,
            label=f"{method_name} azimuth",
        )

        axes[1].plot(
            d["t"],
            d["el_pred"],
            color=color,
            linewidth=1.5,
            alpha=PRED_ALPHA,
            label=f"{method_name} elevation",
        )

    axes[0].set_ylabel("Azimuth (deg)")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_xlabel("Time from RTK start (s)")
    axes[1].set_ylabel("Elevation (deg)")
    axes[1].grid(True)
    axes[1].legend()

    # fig.suptitle("Azimuth / Elevation comparison, raw az/el")
    plt.tight_layout()

    save_figure(out_dir / "04_az_el_vs_time_dual_raw.png")

    if SHOW_FIG:
        plt.show()
    else:
        plt.close()

    # =====================================================
    # 8. 绘图 5：x/y/z 方向误差
    # =====================================================
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    err_items = [
        ("err_x", "x error (m)"),
        ("err_y", "y error (m)"),
        ("err_z", "z error (m)"),
    ]

    for ax_i, (err_key, ylabel) in zip(axes, err_items):
        for method_name, d in pred_trajs.items():
            ax_i.plot(
                d["t"],
                np.abs(d[err_key]),
                color=d["color"],
                linewidth=1.5,
                alpha=PRED_ALPHA,
                label=method_name,
            )

        ax_i.set_ylabel(ylabel)
        ax_i.grid(True, linestyle="--", alpha=0.4)

    axes[-1].set_xlabel("Time from RTK start (s)")
    axes[0].legend()

    # fig.suptitle("x/y/z localization absolute errors, raw az/el")
    fig.align_ylabels(axes)
    plt.tight_layout()

    save_figure(out_dir / "05_xyz_abs_errors_dual_raw.png")

    if SHOW_FIG:
        plt.show()
    else:
        plt.close()

    # =====================================================
    # 9. 绘图 6：3D 误差随时间
    # =====================================================
    plt.figure(figsize=(10, 4.8))

    for method_name, d in pred_trajs.items():
        plt.plot(
            d["t"],
            d["pos_err_3d"],
            color=d["color"],
            linewidth=1.6,
            alpha=PRED_ALPHA,
            label=method_name,
        )

    plt.xlabel("Time from RTK start (s)")
    plt.ylabel("3D localization error (m)")
    # plt.title("3D localization error comparison, raw az/el")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    save_figure(out_dir / "06_3d_error_vs_time_dual_raw.png")

    if SHOW_FIG:
        plt.show()
    else:
        plt.close()

    print("\n图片和对齐 CSV 已保存到：", out_dir)


if __name__ == "__main__":
    main()
