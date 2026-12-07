import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover
    raise RuntimeError("matplotlib is required to make plots") from exc


def nmea_to_decimal(value, direction):
    if pd.isna(value):
        return np.nan
    value = float(value)
    deg = int(value // 100)
    minutes = value - deg * 100.0
    out = deg + minutes / 60.0
    if str(direction).strip().upper() in {"S", "W"}:
        out = -out
    return out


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
    radius = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    return np.array(
        [
            (radius + h) * cos_lat * cos_lon,
            (radius + h) * cos_lat * sin_lon,
            (radius * (1.0 - e2) + h) * sin_lat,
        ],
        dtype=np.float64,
    )


def geodetic_to_enu(lat_deg, lon_deg, h_m, lat0_deg, lon0_deg, h0_m):
    ref = geodetic_to_ecef(lat0_deg, lon0_deg, h0_m)
    lat0 = math.radians(float(lat0_deg))
    lon0 = math.radians(float(lon0_deg))
    sin_lat0 = math.sin(lat0)
    cos_lat0 = math.cos(lat0)
    sin_lon0 = math.sin(lon0)
    cos_lon0 = math.cos(lon0)
    rot = np.array(
        [
            [-sin_lon0, cos_lon0, 0.0],
            [-sin_lat0 * cos_lon0, -sin_lat0 * sin_lon0, cos_lat0],
            [cos_lat0 * cos_lon0, cos_lat0 * sin_lon0, sin_lat0],
        ],
        dtype=np.float64,
    )
    points = [
        rot @ (geodetic_to_ecef(lat, lon, h) - ref)
        for lat, lon, h in zip(lat_deg, lon_deg, h_m)
    ]
    return np.asarray(points, dtype=np.float64)


def read_nmea_rtk(path, min_quality=4.0, max_hdop=None):
    df = pd.read_csv(path)
    required = ["lat_nmea", "lat_dir", "lon_nmea", "lon_dir", "alt_m"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")

    if "quality" in df.columns and min_quality is not None:
        df = df[pd.to_numeric(df["quality"], errors="coerce") >= float(min_quality)]
    if "hdop" in df.columns and max_hdop is not None:
        df = df[pd.to_numeric(df["hdop"], errors="coerce") <= float(max_hdop)]

    lat = np.array(
        [nmea_to_decimal(v, d) for v, d in zip(df["lat_nmea"], df["lat_dir"])],
        dtype=np.float64,
    )
    lon = np.array(
        [nmea_to_decimal(v, d) for v, d in zip(df["lon_nmea"], df["lon_dir"])],
        dtype=np.float64,
    )
    alt = pd.to_numeric(df["alt_m"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alt)
    if valid.sum() < 2:
        raise ValueError(f"{path} has fewer than two valid RTK points")

    time_col = next((c for c in ["pc_time", "time_str", "datetime", "timestamp", "time"] if c in df.columns), None)
    times = None
    if time_col:
        times = pd.to_datetime(df.loc[valid, time_col], errors="coerce")
    return lat[valid], lon[valid], alt[valid], times


def median_geodetic(path, min_quality=4.0, max_hdop=None):
    lat, lon, alt, _ = read_nmea_rtk(path, min_quality=min_quality, max_hdop=max_hdop)
    return float(np.median(lat)), float(np.median(lon)), float(np.median(alt))


def wrap_angle_deg(angle):
    return (float(angle) + 180.0) % 360.0 - 180.0


def vector_angle_deg(east, north):
    return math.degrees(math.atan2(float(north), float(east)))


def array_xy_to_enu(x, y, array_x_axis_enu_deg):
    theta = math.radians(float(array_x_axis_enu_deg))
    fx = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    fy = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
    return float(x) * fx + float(y) * fy


def find_meta(records_dir, base_tag, rtk_stem):
    candidates = sorted(records_dir.glob(f"*_{base_tag}_{rtk_stem}_meta.json"))
    if not candidates:
        candidates = sorted(records_dir.glob(f"*{rtk_stem}_meta.json"))
    if not candidates:
        return None
    return candidates[-1]


def read_meta(path):
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    pose = meta.get("array_pose", {})
    nominal = meta.get("nominal_source", {})
    return {
        "array_x_axis_enu_deg": float(pose.get("array_x_axis_enu_deg")),
        "source_xyz_m": nominal.get("source_xyz_m"),
        "az_deg": nominal.get("az_deg"),
        "distance_m": nominal.get("distance_m"),
        "height_m_rel": nominal.get("height_m_rel"),
        "split": meta.get("experiment", {}).get("split", ""),
        "name": str(meta.get("experiment", {}).get("name", "")).strip(),
    }


def collect_cases(args):
    rtk_dir = Path(args.rtk_dir)
    records_dir = Path(args.records_dir)
    base_csv = Path(args.base_csv)
    base_tag = base_csv.stem.replace("base_", "")

    center_lat, center_lon, center_alt = median_geodetic(
        base_csv, min_quality=args.min_quality, max_hdop=args.max_hdop
    )

    cases = []
    for path in sorted(rtk_dir.glob("*.csv")):
        stem = path.stem
        if not stem.startswith(("train_", "test_", "val_")):
            continue

        meta_path = find_meta(records_dir, base_tag, stem)
        if meta_path is None:
            cases.append({"stem": stem, "rtk_csv": str(path), "error": "missing matching meta json"})
            continue

        try:
            meta = read_meta(meta_path)
            lat, lon, alt, times = read_nmea_rtk(path, min_quality=args.min_quality, max_hdop=args.max_hdop)
            enu = geodetic_to_enu(lat, lon, alt, center_lat, center_lon, center_alt)
            median_enu = np.median(enu, axis=0)
            median_horizontal_m = float(np.linalg.norm(median_enu[:2]))
            median_bearing_deg = vector_angle_deg(median_enu[0], median_enu[1])

            source_xyz = meta["source_xyz_m"] or [0.0, 0.0, 0.0]
            nominal_enu_xy = array_xy_to_enu(
                source_xyz[0], source_xyz[1], meta["array_x_axis_enu_deg"]
            )
            nominal_bearing_deg = vector_angle_deg(nominal_enu_xy[0], nominal_enu_xy[1])
            nominal_horizontal_m = float(np.linalg.norm(nominal_enu_xy))
            bearing_error_deg = wrap_angle_deg(median_bearing_deg - nominal_bearing_deg)
            distance_error_m = median_horizontal_m - nominal_horizontal_m

            cases.append(
                {
                    "stem": stem,
                    "split": meta["split"],
                    "record_name": meta["name"],
                    "rtk_csv": str(path),
                    "meta_json": str(meta_path),
                    "array_x_axis_enu_deg": meta["array_x_axis_enu_deg"],
                    "nominal_source_x_m": float(source_xyz[0]),
                    "nominal_source_y_m": float(source_xyz[1]),
                    "nominal_source_z_m": float(source_xyz[2]) if len(source_xyz) > 2 else np.nan,
                    "nominal_bearing_enu_deg": nominal_bearing_deg,
                    "nominal_horizontal_m": nominal_horizontal_m,
                    "median_east_m": float(median_enu[0]),
                    "median_north_m": float(median_enu[1]),
                    "median_up_m": float(median_enu[2]),
                    "median_bearing_enu_deg": median_bearing_deg,
                    "median_horizontal_m": median_horizontal_m,
                    "bearing_error_deg": bearing_error_deg,
                    "abs_bearing_error_deg": abs(bearing_error_deg),
                    "distance_error_m": distance_error_m,
                    "point_count": int(len(enu)),
                    "time_start": str(times.min()) if times is not None and len(times) else "",
                    "time_end": str(times.max()) if times is not None and len(times) else "",
                    "enu": enu,
                    "nominal_enu_xy": nominal_enu_xy,
                }
            )
        except Exception as exc:
            cases.append({"stem": stem, "rtk_csv": str(path), "meta_json": str(meta_path), "error": str(exc)})
    return cases, (center_lat, center_lon, center_alt)


def plot_case(case, out_dir):
    enu = case["enu"]
    nominal = case["nominal_enu_xy"]
    stem = case["stem"]
    angle = case["array_x_axis_enu_deg"]

    fig, ax = plt.subplots(figsize=(7.5, 7.0), dpi=150)
    ax.plot(enu[:, 0], enu[:, 1], "-", linewidth=1.2, alpha=0.85, label="RTK track")
    ax.scatter(enu[:, 0], enu[:, 1], s=8, alpha=0.45)
    ax.scatter([0.0], [0.0], marker="+", s=120, c="black", label="base_6_8 median")
    ax.scatter([nominal[0]], [nominal[1]], marker="*", s=180, c="tab:red", label="meta nominal source")

    axis_len = max(2.0, np.nanpercentile(np.linalg.norm(enu[:, :2], axis=1), 80) * 0.35)
    theta = math.radians(angle)
    x_vec = np.array([math.cos(theta), math.sin(theta)]) * axis_len
    y_vec = np.array([-math.sin(theta), math.cos(theta)]) * axis_len
    ax.arrow(0, 0, x_vec[0], x_vec[1], color="tab:red", width=0.025 * axis_len, length_includes_head=True)
    ax.arrow(0, 0, y_vec[0], y_vec[1], color="tab:green", width=0.025 * axis_len, length_includes_head=True)
    ax.text(x_vec[0], x_vec[1], "array +X", color="tab:red", ha="center", va="bottom")
    ax.text(y_vec[0], y_vec[1], "array +Y", color="tab:green", ha="center", va="bottom")

    median_e = case["median_east_m"]
    median_n = case["median_north_m"]
    ax.scatter([median_e], [median_n], marker="x", s=100, c="tab:blue", label="RTK median")
    ax.plot([0, median_e], [0, median_n], "--", color="tab:blue", linewidth=1.0, alpha=0.6)
    ax.plot([0, nominal[0]], [0, nominal[1]], "--", color="tab:red", linewidth=1.0, alpha=0.6)

    title = (
        f"{stem}: array_x_axis_enu={angle:.1f} deg, "
        f"bearing err={case['bearing_error_deg']:.1f} deg, "
        f"dist err={case['distance_error_m']:.2f} m"
    )
    ax.set_title(title)
    ax.set_xlabel("East relative to base_6_8 (m)")
    ax.set_ylabel("North relative to base_6_8 (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    out_path = out_dir / f"{stem}_array_axis_match.png"
    fig.savefig(out_path)
    plt.close(fig)
    case["plot_png"] = str(out_path)


def plot_overview(cases, out_dir):
    valid = [case for case in cases if "enu" in case]
    if not valid:
        return None

    cols = 3
    rows = int(math.ceil(len(valid) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.8 * rows), dpi=150)
    axes = np.asarray(axes).reshape(-1)

    for ax, case in zip(axes, valid):
        enu = case["enu"]
        nominal = case["nominal_enu_xy"]
        angle = case["array_x_axis_enu_deg"]
        ax.plot(enu[:, 0], enu[:, 1], "-", linewidth=1.0)
        ax.scatter([0.0], [0.0], marker="+", s=70, c="black")
        ax.scatter([nominal[0]], [nominal[1]], marker="*", s=110, c="tab:red")
        ax.scatter([case["median_east_m"]], [case["median_north_m"]], marker="x", s=70, c="tab:blue")

        axis_len = max(2.0, np.nanpercentile(np.linalg.norm(enu[:, :2], axis=1), 80) * 0.3)
        theta = math.radians(angle)
        ax.arrow(0, 0, math.cos(theta) * axis_len, math.sin(theta) * axis_len, color="tab:red", width=0.02 * axis_len)
        ax.set_title(
            f"{case['stem']}  axis={angle:.0f}  err={case['bearing_error_deg']:.1f} deg",
            fontsize=10,
        )
        ax.set_xlabel("E (m)")
        ax.set_ylabel("N (m)")
        ax.axis("equal")
        ax.grid(True, alpha=0.25)

    for ax in axes[len(valid):]:
        ax.axis("off")

    fig.tight_layout()
    out_path = out_dir / "overview_array_axis_match.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def write_summary(cases, out_dir, center):
    serializable = []
    for case in cases:
        item = {k: v for k, v in case.items() if k not in {"enu", "nominal_enu_xy"}}
        serializable.append(item)

    summary_csv = out_dir / "array_axis_match_summary.csv"
    rows = [item for item in serializable if "error" not in item]
    pd.DataFrame(rows).sort_values("stem").to_csv(summary_csv, index=False, encoding="utf-8-sig")

    summary_json = out_dir / "array_axis_match_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "array_center_from_base_csv": {
                    "lat_deg": center[0],
                    "lon_deg": center[1],
                    "alt_m": center[2],
                },
                "cases": serializable,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return summary_csv, summary_json


def main():
    parser = argparse.ArgumentParser(
        description="Plot train/test/val RTK CSVs against matching real_uav_records array_x_axis_enu_deg metadata."
    )
    parser.add_argument("--rtk_dir", default="record_wav/rtk_csv")
    parser.add_argument("--records_dir", default="record_wav/real_uav_records")
    parser.add_argument("--base_csv", default="record_wav/rtk_csv/base_6_8.csv")
    parser.add_argument("--out_dir", default="record_wav/rtk_csv_array_axis_match_6_8")
    parser.add_argument("--min_quality", type=float, default=4.0)
    parser.add_argument("--max_hdop", type=float, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases, center = collect_cases(args)
    for case in cases:
        if "enu" in case:
            plot_case(case, out_dir)
    overview = plot_overview(cases, out_dir)
    summary_csv, summary_json = write_summary(cases, out_dir, center)

    print(f"Wrote {summary_csv}")
    print(f"Wrote {summary_json}")
    if overview:
        print(f"Wrote {overview}")

    errors = [case for case in cases if "error" in case]
    if errors:
        print("Errors:")
        for case in errors:
            print(f"  {case.get('stem')}: {case.get('error')}")


if __name__ == "__main__":
    main()
