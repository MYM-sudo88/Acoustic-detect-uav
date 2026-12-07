"""Reproduce the band-energy and estimated SNR analysis for Figure 3.

分析各个频带范围的强度

The default noise reference is the low-energy, pre-onset part of the same
recording. It is a proxy for ambient noise until the UAV-absent status of
those seconds is confirmed from the recording log.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid
from scipy.io import wavfile
from scipy.signal import welch


ROOT = Path(__file__).resolve().parent
BANDS = [(100, 500), (100, 1950), (500, 1500), (500, 1950), (500, 3000), (100, 3000)]
NOISE_SEGMENTS = [(0.5, 1.5), (1.5, 2.5), (3.5, 4.5)]
NPERSEG = 8192
NOVERLAP = 4096


def as_full_scale(samples: np.ndarray) -> np.ndarray:
    """Convert PCM to full-scale float without normalizing each segment."""
    if samples.dtype == np.uint8:
        return (samples.astype(np.float64) - 128.0) / 128.0
    if np.issubdtype(samples.dtype, np.signedinteger):
        return samples.astype(np.float64) / float(abs(np.iinfo(samples.dtype).min))
    if np.issubdtype(samples.dtype, np.floating):
        return samples.astype(np.float64)
    raise TypeError(f"Unsupported WAV dtype: {samples.dtype}")


def segment(data: np.ndarray, fs: int, channel: int, start: float, end: float) -> np.ndarray:
    a, b = round(start * fs), round(end * fs)
    if not (0 <= a < b <= data.shape[0]):
        raise ValueError(f"Segment {start}-{end} s is outside the WAV")
    return as_full_scale(data[a:b, channel])


def psd(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    return welch(
        x, fs=fs, window="hann", nperseg=NPERSEG, noverlap=NOVERLAP,
        detrend="constant", scaling="density", return_onesided=True,
    )


def band_power(freq: np.ndarray, spectrum: np.ndarray, low: float, high: float) -> float:
    """Integrate linear PSD, interpolating the requested band edges."""
    if not (freq[0] <= low < high <= freq[-1]):
        raise ValueError(f"Band {low}-{high} Hz is outside the PSD range")
    inside = (freq > low) & (freq < high)
    f = np.r_[low, freq[inside], high]
    p = np.r_[np.interp(low, freq, spectrum), spectrum[inside], np.interp(high, freq, spectrum)]
    return float(trapezoid(p, f))


def rows_for_psds(freq: np.ndarray, on_psd: np.ndarray, off_psd: np.ndarray) -> list[dict]:
    # Spectral subtraction is approximate: it assumes comparable ambient noise.
    excess_psd = np.maximum(on_psd - off_psd, 0.0)
    reference = band_power(freq, excess_psd, 100, 3000)
    full_reference = band_power(freq, excess_psd, 0, float(freq[-1]))
    rows = []
    for low, high in BANDS:
        on = band_power(freq, on_psd, low, high)
        off = band_power(freq, off_psd, low, high)
        excess = band_power(freq, excess_psd, low, high)
        rows.append({
            "band_hz": f"{low}-{high}",
            "on_power_fs2": on,
            "off_power_fs2": off,
            "estimated_uav_power_fs2": excess,
            "estimated_uav_share_of_100_3000_pct": 100.0 * excess / reference,
            "excess_share_of_0_nyquist_pct": 100.0 * excess / full_reference,
            "estimated_snr_db": 10.0 * np.log10(excess / off) if excess > 0 and off > 0 else float("nan"),
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, default=ROOT.parent / "datasets_hhxx" / "hhxx_4_analysis_windows.wav")
    parser.add_argument("--channel", type=int, default=1, help="Zero-based WAV channel; Figure 3 used 1")
    parser.add_argument("--on-start", type=float, default=20.0)
    parser.add_argument("--on-end", type=float, default=25.0)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "band_analysis_hhxx_4")
    args = parser.parse_args()

    fs, data = wavfile.read(args.wav, mmap=True)
    if data.ndim != 2 or not (0 <= args.channel < data.shape[1]):
        raise ValueError("Expected a multichannel WAV with the selected channel")
    if fs / 2 < 3000:
        raise ValueError("Sampling rate is too low for the 3000 Hz band")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    on = segment(data, fs, args.channel, args.on_start, args.on_end)
    freq, on_psd = psd(on, fs)
    off_psds = [psd(segment(data, fs, args.channel, start, end), fs)[1]
                for start, end in NOISE_SEGMENTS]
    off_psd = np.mean(off_psds, axis=0)
    summary = rows_for_psds(freq, on_psd, off_psd)
    write_csv(args.out_dir / "band_metrics.csv", summary)

    # Consecutive 1 s chunks show temporal variation, not independent trials.
    chunks = []
    for start in np.arange(args.on_start, args.on_end - 0.999, 1.0):
        _, chunk_psd = psd(segment(data, fs, args.channel, float(start), float(start + 1)), fs)
        for row in rows_for_psds(freq, chunk_psd, off_psd):
            chunks.append({"start_s": float(start), "end_s": float(start + 1), **row})
    write_csv(args.out_dir / "one_second_metrics.csv", chunks)

    # Channel spread describes array-channel variation within this recording.
    # The 32 channels are correlated observations, not 32 independent flights.
    channel_rows = []
    for channel in range(data.shape[1]):
        _, channel_on_psd = psd(segment(data, fs, channel, args.on_start, args.on_end), fs)
        channel_off_psd = np.mean([
            psd(segment(data, fs, channel, start, end), fs)[1]
            for start, end in NOISE_SEGMENTS
        ], axis=0)
        for row in rows_for_psds(freq, channel_on_psd, channel_off_psd):
            channel_rows.append({"channel_zero_based": channel, **row})
    write_csv(args.out_dir / "channel_metrics.csv", channel_rows)

    channel_summary = []
    for low, high in BANDS:
        band = f"{low}-{high}"
        matching = [row for row in channel_rows if row["band_hz"] == band]
        entry = {"band_hz": band, "channel_count": len(matching)}
        for name in ("estimated_uav_share_of_100_3000_pct", "estimated_snr_db"):
            values = np.array([row[name] for row in matching], dtype=float)
            entry[f"{name}_median"] = float(np.median(values))
            entry[f"{name}_q1"] = float(np.percentile(values, 25))
            entry[f"{name}_q3"] = float(np.percentile(values, 75))
        channel_summary.append(entry)
    write_csv(args.out_dir / "channel_summary.csv", channel_summary)

    metadata = {
        "wav": str(args.wav.resolve()), "sample_rate_hz": fs,
        "channels": int(data.shape[1]), "channel_zero_based": args.channel,
        "uav_window_s": [args.on_start, args.on_end],
        "background_proxy_windows_s": NOISE_SEGMENTS,
        "background_status": "low-energy pre-onset proxy; UAV absence must be confirmed",
        "welch_window": "hann", "welch_nperseg": NPERSEG,
        "welch_noverlap": NOVERLAP, "psd_unit": "FS^2/Hz",
        "energy_share_denominator_hz": [100, 3000],
        "secondary_excess_share_denominator_hz": [0, fs / 2],
        "full_spectrum_caveat": "includes unexplained 5.5 kHz component; not all spectral excess can be attributed to the UAV",
        "channel_summary_caveat": "channels from one recording are correlated; channel IQR is not a between-flight confidence interval",
        "estimated_uav_psd": "max(P_on-P_off, 0) per frequency bin",
        "estimated_snr": "10*log10(integral(estimated_uav_psd)/integral(P_off))",
    }
    (args.out_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    floor = 1e-14
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(freq, 10 * np.log10(np.maximum(on_psd, floor)), label="UAV present, 20–25 s", lw=1.0)
    ax.plot(freq, 10 * np.log10(np.maximum(off_psd, floor)), label="Pre-onset proxy", lw=1.0)
    ax.axvspan(100, 500, color="#edc46a", alpha=0.18)
    ax.axvspan(500, 1950, color="#72a8cf", alpha=0.15)
    ax.set(xlim=(0, 3000), xlabel="Frequency (Hz)", ylabel="PSD (dB FS²/Hz)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "on_vs_background_psd.png", dpi=200)
    plt.close(fig)

    for row in summary:
        print(f"{row['band_hz']:>9} Hz  100-3000 share={row['estimated_uav_share_of_100_3000_pct']:6.2f}%"
              f"  0-Nyquist excess share={row['excess_share_of_0_nyquist_pct']:6.2f}%"
              f"  estimated SNR={row['estimated_snr_db']:6.2f} dB")
    print(f"Saved results to {args.out_dir}")


if __name__ == "__main__":
    main()
