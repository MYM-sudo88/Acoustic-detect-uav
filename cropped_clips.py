import os
import pandas as pd
import soundfile as sf


def crop_wav(src_path: str, dst_path: str, start_sec: float, end_sec: float):
    data, sr = sf.read(src_path, always_2d=True)
    start_idx = max(0, int(round(start_sec * sr)))
    end_idx = min(len(data), int(round(end_sec * sr)))

    if end_idx <= start_idx:
        raise ValueError(f"无效时间范围: {src_path} | {start_sec} - {end_sec}")

    clip = data[start_idx:end_idx]
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    sf.write(dst_path, clip, sr)


def main():
    plan_csv = r"clip_plan.csv"
    out_root = r"./datasets/cropped_clips"

    df = pd.read_csv(plan_csv)

    required_cols = ["src", "label", "clip_name", "start_sec", "end_sec"]
    for c in required_cols:
        if c not in df.columns:
            raise RuntimeError(f"CSV 缺少列: {c}")

    total = 0
    ok = 0
    fail = 0

    for _, row in df.iterrows():
        total += 1
        src = str(row["src"]).strip()
        label = str(row["label"]).strip().lower()
        clip_name = str(row["clip_name"]).strip()
        start_sec = float(row["start_sec"])
        end_sec = float(row["end_sec"])

        if label not in ["strong", "weak", "none"]:
            print(f"[SKIP] label 非法: {label} | {src}")
            fail += 1
            continue

        if not os.path.isfile(src):
            print(f"[SKIP] 源文件不存在: {src}")
            fail += 1
            continue

        dst_dir = os.path.join(out_root, label)
        dst_path = os.path.join(dst_dir, clip_name + ".wav")

        try:
            crop_wav(src, dst_path, start_sec, end_sec)
            print(f"[OK] {src} -> {dst_path} | {start_sec:.2f}-{end_sec:.2f}s")
            ok += 1
        except Exception as e:
            print(f"[FAIL] {src} | {start_sec}-{end_sec} | {e}")
            fail += 1

    print("=" * 60)
    print(f"total={total}, ok={ok}, fail={fail}")
    print(f"输出目录: {out_root}")


if __name__ == "__main__":
    main()