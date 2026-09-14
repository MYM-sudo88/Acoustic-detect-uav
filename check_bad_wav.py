
# check_bad_channels_32wav.py
# 用途：
# 1) 批量读取 32 通道 wav
# 2) 统计每个通道的 RMS / Peak / 标准差
# 3) 与全阵列中位数比较，自动标记“可疑坏通道”
# 4) 输出 csv 汇总，方便你检查 18、19 这种异常通道
#
# 典型用法：
# python check_bad_channels_32wav.py --input_dir "G:\acoustic_python\fpga_acoustic\datasets\yes_drone" --out_dir "./bad_channel_report"

import csv
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa


NUM_CHANNELS = 32
TARGET_SR = 48000

RMS_RATIO_LOW = 0.10
PEAK_RATIO_LOW = 0.10
STD_RATIO_LOW = 0.10
MIN_BAD_RULES = 2


def list_audio_files(folder: Path):
    exts = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in exts])


def load_audio_keep_channels(path: Path, target_sr: int):
    data, sr = sf.read(str(path), always_2d=True)   # [T, C]
    data = data.astype(np.float32)

    if sr != target_sr:
        data = librosa.resample(
            data.T, orig_sr=sr, target_sr=target_sr, res_type="polyphase"
        ).T
        sr = target_sr

    return data, sr


def compute_channel_stats(x_tc: np.ndarray):
    rms = np.sqrt(np.mean(np.square(x_tc), axis=0) + 1e-12)
    peak = np.max(np.abs(x_tc), axis=0)
    std = np.std(x_tc, axis=0)
    mean_abs = np.mean(np.abs(x_tc), axis=0)
    return {
        "rms": rms,
        "peak": peak,
        "std": std,
        "mean_abs": mean_abs,
    }


def judge_bad_channels(stats: dict):
    rms = stats["rms"]
    peak = stats["peak"]
    std = stats["std"]

    rms_med = float(np.median(rms))
    peak_med = float(np.median(peak))
    std_med = float(np.median(std))

    rms_ratio = rms / max(rms_med, 1e-12)
    peak_ratio = peak / max(peak_med, 1e-12)
    std_ratio = std / max(std_med, 1e-12)

    bad_flags = []
    bad_scores = []

    for ch in range(len(rms)):
        rules = 0
        if rms_ratio[ch] < RMS_RATIO_LOW:
            rules += 1
        if peak_ratio[ch] < PEAK_RATIO_LOW:
            rules += 1
        if std_ratio[ch] < STD_RATIO_LOW:
            rules += 1

        is_bad = rules >= MIN_BAD_RULES
        bad_flags.append(bool(is_bad))
        bad_scores.append(int(rules))

    return {
        "rms_med": rms_med,
        "peak_med": peak_med,
        "std_med": std_med,
        "rms_ratio": rms_ratio,
        "peak_ratio": peak_ratio,
        "std_ratio": std_ratio,
        "bad_flags": np.array(bad_flags, dtype=bool),
        "bad_scores": np.array(bad_scores, dtype=np.int32),
    }


def save_file_report(csv_path: Path, wav_name: str, stats: dict, judge: dict):
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "file", "channel",
            "rms", "peak", "std", "mean_abs",
            "rms_median", "peak_median", "std_median",
            "rms_ratio_to_median", "peak_ratio_to_median", "std_ratio_to_median",
            "bad_rule_count", "is_suspect_bad"
        ])

        for ch in range(len(stats["rms"])):
            writer.writerow([
                wav_name,
                ch,
                float(stats["rms"][ch]),
                float(stats["peak"][ch]),
                float(stats["std"][ch]),
                float(stats["mean_abs"][ch]),
                float(judge["rms_med"]),
                float(judge["peak_med"]),
                float(judge["std_med"]),
                float(judge["rms_ratio"][ch]),
                float(judge["peak_ratio"][ch]),
                float(judge["std_ratio"][ch]),
                int(judge["bad_scores"][ch]),
                int(judge["bad_flags"][ch]),
            ])


def main():
    parser = argparse.ArgumentParser(description="检查 32 通道 wav 是否存在坏通道")
    parser.add_argument("--input_dir", type=str, required=True, help="32通道 wav 所在目录")
    parser.add_argument("--out_dir", type=str, default="./bad_channel_report", help="输出目录")
    parser.add_argument("--target_sr", type=int, default=TARGET_SR, help="重采样目标采样率")
    parser.add_argument("--num_channels", type=int, default=NUM_CHANNELS, help="期望通道数")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wavs = list_audio_files(input_dir)
    if not wavs:
        raise FileNotFoundError(f"目录下没有找到音频文件: {input_dir}")

    overall_bad_count = np.zeros(args.num_channels, dtype=np.int32)
    overall_file_count = 0

    overall_csv = out_dir / "overall_summary.csv"
    suspect_txt = out_dir / "suspect_channels_summary.txt"

    all_rows = []

    for wav_path in wavs:
        print(f"[LOAD] {wav_path}")
        x, sr = load_audio_keep_channels(wav_path, args.target_sr)

        if x.shape[1] != args.num_channels:
            print(f"[SKIP] {wav_path.name} | 通道数={x.shape[1]}，不是 {args.num_channels}")
            continue

        stats = compute_channel_stats(x)
        judge = judge_bad_channels(stats)

        per_file_csv = out_dir / f"{wav_path.stem}_channel_report.csv"
        save_file_report(per_file_csv, wav_path.name, stats, judge)

        bad_channels = np.where(judge["bad_flags"])[0].tolist()
        print(f"[OK] {wav_path.name} | suspect_bad_channels = {bad_channels}")

        overall_file_count += 1
        overall_bad_count += judge["bad_flags"].astype(np.int32)

        for ch in range(args.num_channels):
            all_rows.append([
                wav_path.name,
                ch,
                float(stats["rms"][ch]),
                float(stats["peak"][ch]),
                float(stats["std"][ch]),
                float(stats["mean_abs"][ch]),
                float(judge["rms_ratio"][ch]),
                float(judge["peak_ratio"][ch]),
                float(judge["std_ratio"][ch]),
                int(judge["bad_scores"][ch]),
                int(judge["bad_flags"][ch]),
            ])

    with open(overall_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "file", "channel", "rms", "peak", "std", "mean_abs",
            "rms_ratio_to_median", "peak_ratio_to_median", "std_ratio_to_median",
            "bad_rule_count", "is_suspect_bad"
        ])
        writer.writerows(all_rows)

    with open(suspect_txt, "w", encoding="utf-8") as f:
        f.write(f"processed_files = {overall_file_count}\n")
        f.write("channel,bad_count,bad_ratio\n")
        for ch in range(args.num_channels):
            ratio = overall_bad_count[ch] / max(overall_file_count, 1)
            f.write(f"{ch},{int(overall_bad_count[ch])},{ratio:.4f}\n")

    print("\n===== 完成 =====")
    print(f"处理文件数: {overall_file_count}")
    print(f"总汇总: {overall_csv}")
    print(f"可疑坏通道统计: {suspect_txt}")
    print("建议优先关注 bad_ratio 很高的通道。")


if __name__ == "__main__":
    main()

# python check_bad_wav.py --input_dir "./datasets/yes_drone" --out_dir "./bad_channel_report_4"