import os
import numpy as np
import soundfile as sf


def export_listen_versions(
    wav_path: str,
    out_dir: str,
    export_mono_mix: bool = True,
    export_channels = (0, 1, 2, 3),
    normalize: bool = True,
):
    data, sr = sf.read(wav_path, always_2d=True)  # shape: [T, C]
    data = data.astype(np.float32)

    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(wav_path))[0]

    print(f"[INFO] file = {wav_path}")
    print(f"[INFO] sr = {sr}")
    print(f"[INFO] shape = {data.shape}")  # [samples, channels]

    def norm_audio(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        peak = np.max(np.abs(x)) if x.size > 0 else 0.0
        if normalize and peak > 1e-9:
            x = 0.95 * x / peak
        return x

    # 1) 导出 mono mix
    if export_mono_mix:
        mono = np.mean(data, axis=1)
        mono = norm_audio(mono)
        mono_path = os.path.join(out_dir, f"{base}_mono_mix.wav")
        sf.write(mono_path, mono, sr)
        print(f"[OK] mono mix -> {mono_path}")

    # 2) 导出指定通道
    n_ch = data.shape[1]
    for ch in export_channels:
        if ch < 0 or ch >= n_ch:
            print(f"[SKIP] invalid channel: {ch}")
            continue
        y = data[:, ch]
        y = norm_audio(y)
        ch_path = os.path.join(out_dir, f"{base}_ch{ch:02d}.wav")
        sf.write(ch_path, y, sr)
        print(f"[OK] channel {ch} -> {ch_path}")


if __name__ == "__main__":
    wav_path = r"./hard_drone/uav_2.wav"
    out_dir = r"./listen_exports"

    export_listen_versions(
        wav_path=wav_path,
        out_dir=out_dir,
        export_mono_mix=True,
        export_channels=(5, 26),
        normalize=True,
    )