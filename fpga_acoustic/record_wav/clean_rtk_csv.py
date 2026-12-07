# clean_rtk_csv_bad_rows.py
# =========================================================
# 清理 RTK CSV 中的乱码行/坏行，避免制作数据集时报错：
#   ValueError: could not convert string to float: '22�8153'
#
# 支持：
# 1) 清理单个 CSV
# 2) 批量清理一个文件夹中的 CSV
# 3) 根据 manifest.json 批量清理其中 rtk_csv 指向的文件，并生成新的 manifest
#
# 默认会删除：
# - 含有替换字符 � 或 NUL 的行
# - 关键数值列无法转为数字的行，例如 lat_nmea/lon_nmea/alt_m
# - 时间列无法解析的行
# - 可选：quality < min_quality 或 hdop > max_hdop 的行
#
# 输出：
# - cleaned CSV
# - bad rows CSV
# - cleaning report JSON
# =========================================================

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


TIME_COL_CANDIDATES = [
    "pc_time", "PC_time", "pc time", "pc_time_start",
    "time_str", "datetime", "timestamp", "local_time", "time",
    "date_time", "DateTime",
    "gps_time", "GPS_time",
    "utc_datetime", "UTC_datetime",
    # utc_time 只有在包含完整日期时才适合绝对时间对齐；若只是 HHMMSS，不建议作为制作数据集时间列
    "utc_time", "UTC_time", "utc", "UTC",
]

NMEA_COLS = ["lat_nmea", "lat_dir", "lon_nmea", "lon_dir", "alt_m"]


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def read_csv_robust(path: Path) -> Tuple[pd.DataFrame, str]:
    """尝试多种编码读取 CSV，所有列先按字符串读取。"""
    encodings = [
        "utf-8-sig",
        "utf-8",
        "gbk",
        "gb18030",
        "utf-16",
        "utf-16le",
        "utf-16be",
    ]

    last_err = None
    for enc in encodings:
        try:
            df = pd.read_csv(
                path,
                encoding=enc,
                dtype=str,
                keep_default_na=False,
                engine="python",
                on_bad_lines="skip",
            )
            return df, enc
        except Exception as e:
            last_err = e

    # 最后兜底：强制替换不能解码的字符
    try:
        raw = Path(path).read_bytes()
        text = raw.decode("utf-8", errors="replace")
        from io import StringIO
        df = pd.read_csv(
            StringIO(text),
            dtype=str,
            keep_default_na=False,
            engine="python",
            on_bad_lines="skip",
        )
        return df, "utf-8-replace"
    except Exception as e:
        raise RuntimeError(
            f"无法读取CSV: {path}\n"
            f"最后一次编码错误: {repr(last_err)}\n"
            f"兜底读取错误: {repr(e)}"
        )


def has_corrupt_char_series(s: pd.Series) -> pd.Series:
    ss = s.astype(str)
    return ss.str.contains("\ufffd", regex=False, na=False) | ss.str.contains("\x00", regex=False, na=False)


def add_reason(reasons: List[List[str]], mask: np.ndarray, reason: str):
    idxs = np.where(mask)[0]
    for i in idxs:
        reasons[i].append(reason)


def numeric_bad_mask(df: pd.DataFrame, col: str, required: bool = True) -> np.ndarray:
    vals = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")
    raw = df[col].astype(str).str.strip()
    if required:
        return vals.isna().to_numpy()
    else:
        # 非必需列：空值允许；非空但不能转数字才算坏
        return ((raw != "") & vals.isna()).to_numpy()


def detect_format(df: pd.DataFrame) -> str:
    if "lat_nmea" in df.columns and "lon_nmea" in df.columns:
        return "nmea"

    e_col = find_col(df, ["east_m", "e_m", "enu_e", "E", "east"])
    n_col = find_col(df, ["north_m", "n_m", "enu_n", "N", "north"])
    u_col = find_col(df, ["up_m", "u_m", "enu_u", "U", "up", "height_m"])
    if e_col and n_col and u_col:
        return "enu"

    x_col = find_col(df, ["x_m", "x", "array_x_m", "array_x"])
    y_col = find_col(df, ["y_m", "y", "array_y_m", "array_y"])
    z_col = find_col(df, ["z_m", "z", "array_z_m", "array_z", "height_m"])
    if x_col and y_col and z_col:
        return "array"

    return "unknown"


def clean_one_csv(
    in_csv: Path,
    out_csv: Path,
    min_quality: Optional[float] = None,
    max_hdop: Optional[float] = None,
    drop_any_corrupt_char: bool = True,
    drop_duplicate_time: bool = True,
) -> Dict:
    df, encoding_used = read_csv_robust(in_csv)

    # 清理列名空格和 BOM
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    n_before = len(df)
    reasons: List[List[str]] = [[] for _ in range(n_before)]

    # 删除整行全空
    if n_before > 0:
        all_empty = df.apply(lambda row: all(str(v).strip() == "" for v in row), axis=1).to_numpy()
        add_reason(reasons, all_empty, "all_columns_empty")

    # 删除含明显乱码替换字符的行
    if drop_any_corrupt_char and n_before > 0:
        corrupt = np.zeros(n_before, dtype=bool)
        for c in df.columns:
            corrupt |= has_corrupt_char_series(df[c]).to_numpy()
        add_reason(reasons, corrupt, "contains_corrupt_char")

    # 时间列检查
    time_col = find_col(df, TIME_COL_CANDIDATES)
    time_bad = None
    if time_col is not None and n_before > 0:
        time_dt = pd.to_datetime(df[time_col], errors="coerce")
        time_bad = time_dt.isna().to_numpy()
        add_reason(reasons, time_bad, f"bad_time:{time_col}")
    else:
        # 不直接报错，让脚本仍然能清理明显乱码；但在报告里提示
        pass

    fmt = detect_format(df)

    # 根据格式检查关键数值列
    if fmt == "nmea":
        for c in NMEA_COLS:
            if c not in df.columns:
                # 整个文件缺列，这不是单行问题，直接报错更清楚
                raise ValueError(f"{in_csv} 是NMEA格式但缺少列: {c}，当前列名: {list(df.columns)}")

        add_reason(reasons, numeric_bad_mask(df, "lat_nmea", required=True), "bad_numeric:lat_nmea")
        add_reason(reasons, numeric_bad_mask(df, "lon_nmea", required=True), "bad_numeric:lon_nmea")
        add_reason(reasons, numeric_bad_mask(df, "alt_m", required=True), "bad_numeric:alt_m")

        lat_dir_bad = ~df["lat_dir"].astype(str).str.strip().str.upper().isin(["N", "S"]).to_numpy()
        lon_dir_bad = ~df["lon_dir"].astype(str).str.strip().str.upper().isin(["E", "W"]).to_numpy()
        add_reason(reasons, lat_dir_bad, "bad_lat_dir")
        add_reason(reasons, lon_dir_bad, "bad_lon_dir")

        # 范围粗筛，避免明显错行
        lat_val = pd.to_numeric(df["lat_nmea"], errors="coerce")
        lon_val = pd.to_numeric(df["lon_nmea"], errors="coerce")
        alt_val = pd.to_numeric(df["alt_m"], errors="coerce")
        add_reason(reasons, ((lat_val < 0) | (lat_val > 9000)).fillna(True).to_numpy(), "out_of_range:lat_nmea")
        add_reason(reasons, ((lon_val < 0) | (lon_val > 18000)).fillna(True).to_numpy(), "out_of_range:lon_nmea")
        add_reason(reasons, ((alt_val < -1000) | (alt_val > 10000)).fillna(True).to_numpy(), "out_of_range:alt_m")

    elif fmt == "enu":
        for cands, name in [
            (["east_m", "e_m", "enu_e", "E", "east"], "east"),
            (["north_m", "n_m", "enu_n", "N", "north"], "north"),
            (["up_m", "u_m", "enu_u", "U", "up", "height_m"], "up"),
        ]:
            c = find_col(df, cands)
            if c is None:
                raise ValueError(f"{in_csv} 是ENU格式但找不到 {name} 列，当前列名: {list(df.columns)}")
            add_reason(reasons, numeric_bad_mask(df, c, required=True), f"bad_numeric:{c}")

    elif fmt == "array":
        for cands, name in [
            (["x_m", "x", "array_x_m", "array_x"], "x"),
            (["y_m", "y", "array_y_m", "array_y"], "y"),
            (["z_m", "z", "array_z_m", "array_z", "height_m"], "z"),
        ]:
            c = find_col(df, cands)
            if c is None:
                raise ValueError(f"{in_csv} 是array格式但找不到 {name} 列，当前列名: {list(df.columns)}")
            add_reason(reasons, numeric_bad_mask(df, c, required=True), f"bad_numeric:{c}")

    # RTK质量筛选：可选
    q_col = find_col(df, ["quality", "fix_quality", "rtk_quality"])
    if q_col is not None:
        add_reason(reasons, numeric_bad_mask(df, q_col, required=False), f"bad_numeric:{q_col}")
        if min_quality is not None:
            q = pd.to_numeric(df[q_col], errors="coerce")
            add_reason(reasons, ((df[q_col].astype(str).str.strip() != "") & (q < float(min_quality))).fillna(False).to_numpy(), f"quality_lt_{min_quality}")

    hdop_col = find_col(df, ["hdop", "HDOP"])
    if hdop_col is not None:
        add_reason(reasons, numeric_bad_mask(df, hdop_col, required=False), f"bad_numeric:{hdop_col}")
        if max_hdop is not None:
            hdop = pd.to_numeric(df[hdop_col], errors="coerce")
            add_reason(reasons, ((df[hdop_col].astype(str).str.strip() != "") & (hdop > float(max_hdop))).fillna(False).to_numpy(), f"hdop_gt_{max_hdop}")

    bad_mask = np.array([len(r) > 0 for r in reasons], dtype=bool)

    bad_df = df.loc[bad_mask].copy()
    if len(bad_df) > 0:
        bad_df.insert(0, "_bad_reason", [";".join(reasons[i]) for i in np.where(bad_mask)[0]])
        bad_df.insert(0, "_original_row_index", np.where(bad_mask)[0] + 2)  # +2: CSV表头占一行，方便定位原文件行号

    clean_df = df.loc[~bad_mask].copy()

    # 去重时间：只对好行处理
    duplicate_time_removed = 0
    if drop_duplicate_time and time_col is not None and len(clean_df) > 0:
        before_dup = len(clean_df)
        clean_df = clean_df.drop_duplicates(subset=[time_col], keep="first")
        duplicate_time_removed = before_dup - len(clean_df)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    bad_rows_csv = out_csv.with_name(out_csv.stem + "_bad_rows.csv")
    if len(bad_df) > 0:
        bad_df.to_csv(bad_rows_csv, index=False, encoding="utf-8-sig")
    else:
        # 生成一个空表，方便确认
        pd.DataFrame(columns=["_original_row_index", "_bad_reason"]).to_csv(bad_rows_csv, index=False, encoding="utf-8-sig")

    reason_counts: Dict[str, int] = {}
    for rlist in reasons:
        for r in rlist:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    report = {
        "input_csv": str(in_csv),
        "output_csv": str(out_csv),
        "bad_rows_csv": str(bad_rows_csv),
        "encoding_used": encoding_used,
        "detected_format": fmt,
        "time_col": time_col,
        "n_before": int(n_before),
        "n_bad_rows_removed": int(np.sum(bad_mask)),
        "n_duplicate_time_removed": int(duplicate_time_removed),
        "n_after": int(len(clean_df)),
        "reason_counts": reason_counts,
        "columns": list(df.columns),
    }

    report_json = out_csv.with_name(out_csv.stem + "_clean_report.json")
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    report["report_json"] = str(report_json)

    return report


def relative_or_absolute(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except Exception:
        return str(path)


def clean_manifest(args):
    manifest_path = Path(args.manifest)
    base_dir = manifest_path.parent
    with open(manifest_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    if not isinstance(items, list):
        raise ValueError("manifest 必须是 JSON list")

    out_dir = Path(args.out_dir) if args.out_dir else base_dir / "rtk_csv_cleaned"
    out_dir.mkdir(parents=True, exist_ok=True)

    cache: Dict[str, str] = {}
    reports = []

    for item in items:
        rtk_csv = item.get("rtk_csv", "")
        if not rtk_csv:
            continue
        in_path = Path(rtk_csv)
        if not in_path.is_absolute():
            in_path = base_dir / in_path
        key = str(in_path.resolve())

        if key in cache:
            item["rtk_csv"] = cache[key]
            continue

        out_path = out_dir / in_path.name
        report = clean_one_csv(
            in_path,
            out_path,
            min_quality=args.min_quality,
            max_hdop=args.max_hdop,
            drop_any_corrupt_char=not args.keep_corrupt_char_rows,
            drop_duplicate_time=not args.keep_duplicate_time,
        )
        reports.append(report)

        new_ref = relative_or_absolute(out_path, base_dir)
        cache[key] = new_ref
        item["rtk_csv"] = new_ref

    manifest_out = Path(args.manifest_out) if args.manifest_out else manifest_path.with_name(manifest_path.stem + "_cleaned.json")
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    summary = {
        "input_manifest": str(manifest_path),
        "output_manifest": str(manifest_out),
        "out_dir": str(out_dir),
        "num_unique_rtk_files_cleaned": len(reports),
        "reports": reports,
    }
    summary_json = out_dir / "manifest_clean_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("manifest 中 RTK CSV 批量清理完成")
    print(f"输入 manifest : {manifest_path}")
    print(f"输出 manifest : {manifest_out}")
    print(f"清理后CSV目录 : {out_dir}")
    print(f"summary json  : {summary_json}")
    print(f"清理RTK文件数 : {len(reports)}")
    print("=" * 80)


def clean_single_or_dir(args):
    if args.in_csv:
        in_csv = Path(args.in_csv)
        if args.out_csv:
            out_csv = Path(args.out_csv)
        else:
            out_csv = in_csv.with_name(in_csv.stem + "_cleaned" + in_csv.suffix)
        report = clean_one_csv(
            in_csv,
            out_csv,
            min_quality=args.min_quality,
            max_hdop=args.max_hdop,
            drop_any_corrupt_char=not args.keep_corrupt_char_rows,
            drop_duplicate_time=not args.keep_duplicate_time,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if args.in_dir:
        in_dir = Path(args.in_dir)
        out_dir = Path(args.out_dir) if args.out_dir else in_dir.with_name(in_dir.name + "_cleaned")
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(in_dir.glob(args.pattern))
        if not files:
            raise RuntimeError(f"没有找到CSV文件: {in_dir / args.pattern}")

        reports = []
        for fp in files:
            out_csv = out_dir / fp.name
            report = clean_one_csv(
                fp,
                out_csv,
                min_quality=args.min_quality,
                max_hdop=args.max_hdop,
                drop_any_corrupt_char=not args.keep_corrupt_char_rows,
                drop_duplicate_time=not args.keep_duplicate_time,
            )
            reports.append(report)
            print(f"[OK] {fp} -> {out_csv} | removed={report['n_bad_rows_removed']}")

        summary = {"in_dir": str(in_dir), "out_dir": str(out_dir), "reports": reports}
        summary_json = out_dir / "clean_summary.json"
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("=" * 80)
        print(f"批量清理完成，summary: {summary_json}")
        print("=" * 80)
        return

    raise ValueError("必须指定 --in_csv、--in_dir 或 --manifest 之一")


def main():
    ap = argparse.ArgumentParser(description="删除 RTK CSV 中的乱码行/坏行")

    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--in_csv", type=str, default="", help="单个RTK CSV")
    src.add_argument("--in_dir", type=str, default="", help="批量清理文件夹中的CSV")
    src.add_argument("--manifest", type=str, default="", help="读取manifest，清理其中所有rtk_csv，并生成新manifest")

    ap.add_argument("--out_csv", type=str, default="", help="单文件输出CSV；不填则默认 *_cleaned.csv")
    ap.add_argument("--out_dir", type=str, default="", help="批量/manifest模式输出目录")
    ap.add_argument("--pattern", type=str, default="*.csv", help="in_dir模式下的文件匹配模式")
    ap.add_argument("--manifest_out", type=str, default="", help="manifest模式输出的新manifest路径")

    ap.add_argument("--min_quality", type=float, default=None, help="可选：删除quality小于该值的行")
    ap.add_argument("--max_hdop", type=float, default=None, help="可选：删除hdop大于该值的行")
    ap.add_argument("--keep_corrupt_char_rows", action="store_true", help="默认删除含 � 或 NUL 的行；加此参数则不按该规则删除")
    ap.add_argument("--keep_duplicate_time", action="store_true", help="默认删除重复时间行；加此参数则保留")

    args = ap.parse_args()

    if args.manifest:
        clean_manifest(args)
    else:
        clean_single_or_dir(args)


if __name__ == "__main__":
    main()


# python clean_rtk_csv.py `
#   --manifest fixed_point_rtk_manifest.json `
#   --out_dir rtk_csv_cleaned `
#   --manifest_out fixed_point_rtk_manifest_cleaned.json `
#   --min_quality 4 `
#   --max_hdop 1.0