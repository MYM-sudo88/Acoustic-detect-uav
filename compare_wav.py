import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import matplotlib.pyplot as plt


# =========================================================
# 配置
# =========================================================
TARGET_SR = 48000
WIN_DUR = 1.2
HOP_DUR = 0.2


# =========================================================
# 基础函数
# =========================================================
def compute_rms(y, eps=1e-12):
    y = np.asarray(y, dtype=np.float32)
    return float(np.sqrt(np.mean(y * y) + eps))


def load_audio_keep_channels(path: str, target_sr: int):
    data, sr = sf.read(path, always_2d=True)
    data = data.astype(np.float32).T  # [C, T]
    if sr != target_sr:
        data = librosa.resample(
            data, orig_sr=sr, target_sr=target_sr,
            axis=1, res_type="polyphase"
        )
        sr = target_sr
    return data.astype(np.float32), sr


def segment_audio(y: np.ndarray, sr: int, win_dur: float, hop_dur: float):
    seg_len = int(round(win_dur * sr))
    hop = int(round(hop_dur * sr))
    out = []
    L = len(y)
    for st in range(0, max(1, L - seg_len + 1), hop):
        seg = y[st:st + seg_len]
        if len(seg) < seg_len:
            break
        out.append((st, seg.astype(np.float32)))
    return out


def summarize_array(name, arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return {
            "name": name,
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "name": name,
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(np.max(arr)),
    }


# =========================================================
# 统计主逻辑
# =========================================================
def analyze_wav(path: str, tag: str, target_sr: int, win_dur: float, hop_dur: float):
    x_ct, sr = load_audio_keep_channels(path, target_sr)
    C, T = x_ct.shape

    rows = []

    for ch in range(C):
        y = x_ct[ch]
        segs = segment_audio(y, sr, win_dur, hop_dur)

        for seg_idx, (st, seg) in enumerate(segs):
            seg0 = seg - np.mean(seg)

            row = {
                "tag": tag,
                "file": str(path),
                "channel": int(ch),
                "seg_idx": int(seg_idx),
                "start_s": float(st / sr),
                "end_s": float((st + len(seg)) / sr),
                "min": float(np.min(seg)),
                "max": float(np.max(seg)),
                "mean": float(np.mean(seg)),
                "std": float(np.std(seg)),
                "rms": compute_rms(seg),
                "rms_zero_mean": compute_rms(seg0),
                "abs_mean": float(np.mean(np.abs(seg))),
                "abs_max": float(np.max(np.abs(seg))),
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    return df


def build_summary(df: pd.DataFrame, tag: str):
    out = {}

    for col in ["rms", "rms_zero_mean", "abs_mean", "abs_max", "std"]:
        out[col] = summarize_array(f"{tag}_{col}", df[col].values)

    # 每通道中位数
    ch_med = (
        df.groupby("channel", as_index=False)[["rms", "rms_zero_mean", "abs_mean", "abs_max", "std"]]
        .median()
        .rename(columns={
            "rms": "rms_median",
            "rms_zero_mean": "rms_zero_mean_median",
            "abs_mean": "abs_mean_median",
            "abs_max": "abs_max_median",
            "std": "std_median",
        })
    )

    out["per_channel_median_table"] = ch_med.to_dict(orient="records")
    return out, ch_med


def plot_compare(df_train, df_real, out_dir: Path):
    # 按时间对所有通道求均值
    train_t = df_train.groupby("start_s", as_index=False)["rms_zero_mean"].mean()
    real_t = df_real.groupby("start_s", as_index=False)["rms_zero_mean"].mean()

    plt.figure(figsize=(14, 6))
    plt.plot(train_t["start_s"].values, train_t["rms_zero_mean"].values, label="train_wav_mean_rms0")
    plt.plot(real_t["start_s"].values, real_t["rms_zero_mean"].values, label="realtime_wav_mean_rms0")
    plt.xlabel("time (s)")
    plt.ylabel("mean rms_zero_mean over channels")
    plt.title("Train wav vs Realtime wav RMS comparison")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "rms_time_compare.png", dpi=150)
    plt.close()

    # 每通道中位数柱状图
    train_ch = df_train.groupby("channel", as_index=False)["rms_zero_mean"].median()
    real_ch = df_real.groupby("channel", as_index=False)["rms_zero_mean"].median()

    x = np.arange(len(train_ch))
    width = 0.4

    plt.figure(figsize=(14, 6))
    plt.bar(x - width/2, train_ch["rms_zero_mean"].values, width=width, label="train_wav")
    plt.bar(x + width/2, real_ch["rms_zero_mean"].values, width=width, label="realtime_wav")
    plt.xlabel("channel")
    plt.ylabel("median rms_zero_mean")
    plt.title("Per-channel median RMS comparison")
    plt.grid(True, axis="y")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "rms_channel_compare.png", dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_wav", type=str, required=True, help="训练风格32通道wav")
    ap.add_argument("--realtime_wav", type=str, required=True, help="实时导出的32通道wav")
    ap.add_argument("--out_dir", type=str, default="./wav_scale_compare_out")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[RUN] train_wav    = {args.train_wav}")
    print(f"[RUN] realtime_wav = {args.realtime_wav}")
    print(f"[CFG] target_sr={TARGET_SR}, win_dur={WIN_DUR}, hop_dur={HOP_DUR}")

    df_train = analyze_wav(args.train_wav, "train_wav", TARGET_SR, WIN_DUR, HOP_DUR)
    df_real = analyze_wav(args.realtime_wav, "realtime_wav", TARGET_SR, WIN_DUR, HOP_DUR)

    df_train.to_csv(out_dir / "train_wav_stats.csv", index=False, encoding="utf-8-sig")
    df_real.to_csv(out_dir / "realtime_wav_stats.csv", index=False, encoding="utf-8-sig")

    train_summary, train_ch = build_summary(df_train, "train_wav")
    real_summary, real_ch = build_summary(df_real, "realtime_wav")

    # 推荐固定缩放系数：按 rms_zero_mean 的中位数比值
    train_ref = train_summary["rms_zero_mean"]["p50"]
    real_ref = real_summary["rms_zero_mean"]["p50"]

    if (train_ref is None) or (real_ref is None) or (real_ref <= 0):
        recommended_scale = None
    else:
        recommended_scale = float(train_ref / real_ref)

    # 也给一个更稳健的“通道中位数再取中位数”
    train_ch_ref = float(np.median(train_ch["rms_zero_mean_median"].values)) if len(train_ch) else None
    real_ch_ref = float(np.median(real_ch["rms_zero_mean_median"].values)) if len(real_ch) else None
    if (train_ch_ref is None) or (real_ch_ref is None) or (real_ch_ref <= 0):
        recommended_scale_ch = None
    else:
        recommended_scale_ch = float(train_ch_ref / real_ch_ref)

    summary = {
        "config": {
            "target_sr": TARGET_SR,
            "win_dur": WIN_DUR,
            "hop_dur": HOP_DUR,
        },
        "train_wav": {
            "path": str(args.train_wav),
            **train_summary,
        },
        "realtime_wav": {
            "path": str(args.realtime_wav),
            **real_summary,
        },
        "recommended_scale_from_global_p50_rms_zero_mean": recommended_scale,
        "recommended_scale_from_channel_median_rms_zero_mean": recommended_scale_ch,
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 简表
    df_brief = pd.DataFrame([
        {
            "tag": "train_wav",
            "rms_zero_mean_p50": train_summary["rms_zero_mean"]["p50"],
            "rms_zero_mean_p95": train_summary["rms_zero_mean"]["p95"],
            "abs_max_p50": train_summary["abs_max"]["p50"],
        },
        {
            "tag": "realtime_wav",
            "rms_zero_mean_p50": real_summary["rms_zero_mean"]["p50"],
            "rms_zero_mean_p95": real_summary["rms_zero_mean"]["p95"],
            "abs_max_p50": real_summary["abs_max"]["p50"],
        },
        {
            "tag": "recommended_scale",
            "rms_zero_mean_p50": recommended_scale,
            "rms_zero_mean_p95": recommended_scale_ch,
            "abs_max_p50": np.nan,
        }
    ])
    df_brief.to_csv(out_dir / "brief_summary.csv", index=False, encoding="utf-8-sig")

    plot_compare(df_train, df_real, out_dir)

    print("\n===== BRIEF SUMMARY =====")
    print(df_brief.to_string(index=False))

    print("\n===== RECOMMENDED FIXED SCALE =====")
    print(json.dumps({
        "recommended_scale_from_global_p50_rms_zero_mean": recommended_scale,
        "recommended_scale_from_channel_median_rms_zero_mean": recommended_scale_ch,
    }, ensure_ascii=False, indent=2))

    print(f"\n[OK] results saved to: {out_dir}")
    print(f"  - {out_dir / 'train_wav_stats.csv'}")
    print(f"  - {out_dir / 'realtime_wav_stats.csv'}")
    print(f"  - {out_dir / 'brief_summary.csv'}")
    print(f"  - {out_dir / 'summary.json'}")
    print(f"  - {out_dir / 'rms_time_compare.png'}")
    print(f"  - {out_dir / 'rms_channel_compare.png'}")


if __name__ == "__main__":
    main()


# python ./compare_wav.py `
#   --train_wav "datasets\yes_drone\uav_middle_1.wav" `
#   --realtime_wav "datasets\yes_drone\test_4.wav" `
#   --out_dir ".\wav_scale_compare_out"