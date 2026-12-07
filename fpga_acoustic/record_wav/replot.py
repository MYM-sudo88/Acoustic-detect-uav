# replot_rtk_vs_theory_with_array_v2.py
# =========================================================
# 读取 check_rtk_vs_theoretical_position.py 生成的 rtk_vs_theory_detail.csv，
# 重新绘制 RTK 轨迹、理论点位、RTK中位点和阵列中心。
#
# 支持列名：
#   RTK轨迹：x_rtk_m/y_rtk_m/z_rtk_m 或 x_array_m/y_array_m/z_array_m 等
#   理论点：x_theory_m/y_theory_m/z_theory_m
#
# 阵列坐标系：
#   x_array：阵列正前方
#   y_array：阵列左侧
#   z_array：竖直向上
# =========================================================

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def az_dist_height_to_xyz(az_deg, distance_m, height_m_rel):
    a = math.radians(float(az_deg))
    return np.array([
        float(distance_m) * math.cos(a),
        float(distance_m) * math.sin(a),
        float(height_m_rel),
    ], dtype=float)


def xyz_to_az_el(xyz):
    x, y, z = map(float, xyz)
    rxy = math.sqrt(x * x + y * y)
    az = math.degrees(math.atan2(y, x))
    el = math.degrees(math.atan2(z, max(rxy, 1e-12)))
    return az, el, rxy


def load_detail_csv(path):
    df = pd.read_csv(path)

    # 兼容不同版本检查脚本生成的列名
    x_col = find_col(df, [
        "x_rtk_m", "x_array_m", "x_m", "x", "source_x_m", "rtk_x_m"
    ])
    y_col = find_col(df, [
        "y_rtk_m", "y_array_m", "y_m", "y", "source_y_m", "rtk_y_m"
    ])
    z_col = find_col(df, [
        "z_rtk_m", "z_array_m", "z_m", "z", "source_z_m", "rtk_z_m"
    ])

    if x_col is None or y_col is None:
        raise ValueError(
            f"{path} 中找不到RTK轨迹列。\n"
            f"支持列名包括 x_rtk_m/y_rtk_m/z_rtk_m 或 x_array_m/y_array_m/z_array_m。\n"
            f"当前列名为: {list(df.columns)}"
        )

    if z_col is None:
        df["_z_tmp"] = 0.0
        z_col = "_z_tmp"

    return df, x_col, y_col, z_col


def infer_theory_from_csv_or_args(df, args):
    # 优先使用命令行显式给定的理论点
    if args.theory_x is not None and args.theory_y is not None:
        z = 0.0 if args.theory_z is None else float(args.theory_z)
        return np.array([float(args.theory_x), float(args.theory_y), z], dtype=float)

    # 其次使用 az/distance/height
    if args.az_deg is not None and args.distance_m is not None and args.height_m_rel is not None:
        return az_dist_height_to_xyz(args.az_deg, args.distance_m, args.height_m_rel)

    # 最后尝试从 detail csv 读取理论点列
    tx_col = find_col(df, ["x_theory_m", "theory_x_m", "x_nominal_m"])
    ty_col = find_col(df, ["y_theory_m", "theory_y_m", "y_nominal_m"])
    tz_col = find_col(df, ["z_theory_m", "theory_z_m", "z_nominal_m"])

    if tx_col is not None and ty_col is not None:
        if tz_col is None:
            z = 0.0
        else:
            z = float(pd.to_numeric(df[tz_col], errors="coerce").median())
        return np.array([
            float(pd.to_numeric(df[tx_col], errors="coerce").median()),
            float(pd.to_numeric(df[ty_col], errors="coerce").median()),
            z,
        ], dtype=float)

    raise ValueError(
        "无法确定理论点位。请提供 --az_deg --distance_m --height_m_rel，"
        "或者提供 --theory_x --theory_y --theory_z。"
    )


def main():
    ap = argparse.ArgumentParser(
        description="重绘 RTK 轨迹与理论点位图，并显示阵列中心"
    )
    ap.add_argument("--detail_csv", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")

    # 理论点位：两种输入方式任选一种；如果不填，会尝试从csv中读取 x_theory_m/y_theory_m/z_theory_m
    ap.add_argument("--theory_x", type=float, default=None)
    ap.add_argument("--theory_y", type=float, default=None)
    ap.add_argument("--theory_z", type=float, default=None)
    ap.add_argument("--az_deg", type=float, default=None)
    ap.add_argument("--distance_m", type=float, default=None)
    ap.add_argument("--height_m_rel", type=float, default=None)

    ap.add_argument("--title", type=str, default="RTK trajectory vs theoretical XY position with array center")
    args = ap.parse_args()

    detail_csv = Path(args.detail_csv)
    if not detail_csv.exists():
        raise FileNotFoundError(detail_csv)

    out_dir = Path(args.out_dir) if args.out_dir else detail_csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    df, x_col, y_col, z_col = load_detail_csv(detail_csv)
    theory = infer_theory_from_csv_or_args(df, args)

    x = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)
    z = pd.to_numeric(df[z_col], errors="coerce").to_numpy(dtype=float)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[valid], y[valid], z[valid]

    if len(x) == 0:
        raise ValueError("RTK轨迹有效点数量为0，请检查detail_csv内容。")

    median_xyz = np.array([
        float(np.median(x)),
        float(np.median(y)),
        float(np.median(z)),
    ], dtype=float)

    theory_az, theory_el, theory_r = xyz_to_az_el(theory)
    median_az, median_el, median_r = xyz_to_az_el(median_xyz)

    err_xyz = median_xyz - theory
    err_xy = float(np.linalg.norm(err_xyz[:2]))
    err_3d = float(np.linalg.norm(err_xyz))
    err_az = wrap_deg(median_az - theory_az)
    err_el = median_el - theory_el

    # ===================== 绘图 =====================
    fig = plt.figure(figsize=(8.8, 8.2))
    ax = fig.add_subplot(111)

    ax.plot(x, y, marker="o", markersize=3, linewidth=1.0, label="RTK trajectory")
    ax.scatter([theory[0]], [theory[1]], marker="x", s=160, linewidths=2.2, label="Theoretical point")
    ax.scatter([0.0], [0.0], marker="*", s=240, label="Array center (0,0)")
    ax.scatter([median_xyz[0]], [median_xyz[1]], marker="D", s=80, label="RTK median point")

    # 连接线
    ax.plot([0.0, theory[0]], [0.0, theory[1]], linestyle="--", linewidth=1.4, label="Array → Theory")
    ax.plot([0.0, median_xyz[0]], [0.0, median_xyz[1]], linestyle=":", linewidth=1.8, label="Array → RTK median")
    ax.plot([theory[0], median_xyz[0]], [theory[1], median_xyz[1]], linestyle="-.", linewidth=1.3, label="Theory → RTK median")

    # 标注
    ax.annotate(
        "Array\n(0.00, 0.00)",
        xy=(0.0, 0.0),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=9,
    )
    ax.annotate(
        f"Theory\n({theory[0]:.2f}, {theory[1]:.2f})\naz={theory_az:.1f}°, r={theory_r:.2f}m",
        xy=(theory[0], theory[1]),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=9,
    )
    ax.annotate(
        f"RTK median\n({median_xyz[0]:.2f}, {median_xyz[1]:.2f})\naz={median_az:.1f}°, r={median_r:.2f}m",
        xy=(median_xyz[0], median_xyz[1]),
        xytext=(8, -32),
        textcoords="offset points",
        fontsize=9,
    )

    info = (
        f"Median error: XY={err_xy:.3f} m, 3D={err_3d:.3f} m\n"
        f"Median angle error: az={err_az:.2f}°, el={err_el:.2f}°\n"
        f"Theory z={theory[2]:.2f} m, RTK median z={median_xyz[2]:.2f} m\n"
        f"RTK columns: {x_col}, {y_col}, {z_col}"
    )
    ax.text(
        0.02,
        0.98,
        info,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round", alpha=0.12),
    )

    ax.set_xlabel("x_array / m")
    ax.set_ylabel("y_array / m")
    ax.set_title(args.title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.set_aspect("equal", adjustable="box")

    # 自动扩大坐标范围，把阵列中心、理论点、RTK轨迹都包含进去
    xs = np.concatenate([x, [0.0, theory[0], median_xyz[0]]])
    ys = np.concatenate([y, [0.0, theory[1], median_xyz[1]]])
    xmin, xmax = float(np.min(xs)), float(np.max(xs))
    ymin, ymax = float(np.min(ys)), float(np.max(ys))
    span = max(xmax - xmin, ymax - ymin, 1.0)
    pad = 0.18 * span
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)

    fig.tight_layout()
    out_png = out_dir / "rtk_vs_theory_xy_with_array.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    diag = {
        "detail_csv": str(detail_csv),
        "rtk_columns": {"x": x_col, "y": y_col, "z": z_col},
        "array_center_xy_m": [0.0, 0.0],
        "theoretical_xyz_m": theory.tolist(),
        "rtk_median_xyz_m": median_xyz.tolist(),
        "theoretical": {
            "distance_xy_m": theory_r,
            "az_deg": theory_az,
            "el_deg": theory_el,
        },
        "rtk_median": {
            "distance_xy_m": median_r,
            "az_deg": median_az,
            "el_deg": median_el,
        },
        "median_error": {
            "dx_m": float(err_xyz[0]),
            "dy_m": float(err_xyz[1]),
            "dz_m": float(err_xyz[2]),
            "err_xy_m": err_xy,
            "err_3d_m": err_3d,
            "az_err_deg": float(err_az),
            "el_err_deg": float(err_el),
        },
        "n_points": int(len(x)),
    }

    out_json = out_dir / "rtk_vs_theory_plot_diagnostic.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("重绘完成：已加入阵列中心")
    print(f"input detail csv : {detail_csv}")
    print(f"output figure    : {out_png}")
    print(f"output diag json : {out_json}")
    print("-" * 80)
    print(f"RTK列名      : {x_col}, {y_col}, {z_col}")
    print(f"阵列中心     : (0.000, 0.000)")
    print(f"理论点       : ({theory[0]:.3f}, {theory[1]:.3f}, {theory[2]:.3f})")
    print(f"RTK中位点    : ({median_xyz[0]:.3f}, {median_xyz[1]:.3f}, {median_xyz[2]:.3f})")
    print(f"中位误差     : XY={err_xy:.3f} m, 3D={err_3d:.3f} m")
    print(f"角度中位误差 : az={err_az:.2f} deg, el={err_el:.2f} deg")
    print("=" * 80)


if __name__ == "__main__":
    main()



# python replot.py `
#   --detail_csv rtk_check_az_0_d12_h2\rtk_vs_theory_detail.csv `
#   --out_dir rtk_check_az_0_d12_h2 `
#   --az_deg 0 `
#   --distance_m 12 `
#   --height_m_rel 2