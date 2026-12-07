"""Paired, fixed-array SRP-PHAT simulation across five processing bands.

The source is channel 1 of hhxx_4.wav (a high-SNR UAV recording). Array
signals are synthesized with the far-field model from
offline_doa_sim_compare_snr.py. The same wideband mixture is processed in
all five bands. Noise is drawn from the low-energy pre-onset portion of the
same 32-channel WAV and scaled to a target *100-3000 Hz input SNR*.

This is a simulation of processing-band sensitivity, not a field measurement
or proof that the original geometry/band choice is globally optimal.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import irfft, rfft
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_SOURCE = Path(__file__).resolve().parent / "offline_doa_sim_compare_snr.py"
# BANDS = [(100, 500), (100, 1950), (500, 1500), (500, 1950), (500, 3000)]
BANDS = [(1950, 3000)]
BACKGROUND_WINDOWS = [(0.5, 1.5), (1.5, 2.5), (3.5, 4.5)]
INPUT_SNR_BAND = (100, 3000)
FS_PROCESS = 16000
WINDOW_SECONDS = 0.8
SEED = 20261125
SAMPLE_RATE = 48000
SOUND_SPEED = 343.0
NUM_CHANNELS = 32
SPOKE_RADII_M = [0.142914, 0.285819, 0.371985, 0.459226]
CHANNEL_MAP = [i + 1 if i % 2 == 0 else i - 1 for i in range(NUM_CHANNELS)]
STEERING_DELAY_SIGN = -1.0
GCC_EPS = 1e-12


def next_pow2(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


def wrap_deg180(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


def azel_to_unit_vec(az_deg: float, el_deg: float) -> np.ndarray:
    az, el = np.deg2rad([az_deg, el_deg])
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def angular_error_deg(az_hat: float, el_hat: float, az_true: float, el_true: float) -> float:
    dot = np.clip(np.dot(azel_to_unit_vec(az_hat, el_hat),
                         azel_to_unit_vec(az_true, el_true)), -1, 1)
    return float(np.rad2deg(np.arccos(dot)))


def build_mic_positions_xyz() -> np.ndarray:
    positions = []
    for spoke in range(8):
        angle = 2 * np.pi * spoke / 8
        for radius in SPOKE_RADII_M:
            positions.append([radius * np.cos(angle), radius * np.sin(angle), 0.0])
    return np.asarray(positions, dtype=float)[CHANNEL_MAP]


def apply_fractional_delay_fft(x: np.ndarray, delay_samples: float) -> np.ndarray:
    n = len(x)
    n_fft = next_pow2(n + int(np.ceil(abs(delay_samples))) + 64)
    X = np.fft.rfft(x, n=n_fft)
    phase = np.exp(-2j * np.pi * np.arange(len(X)) * delay_samples / n_fft)
    return np.fft.irfft(X * phase, n=n_fft)[:n].astype(np.float32)


def simulate_array_signal_far_field_clean(mono: np.ndarray, mic_positions: np.ndarray,
                                          az_deg: float, el_deg: float, fs: int) -> np.ndarray:
    u = azel_to_unit_vec(az_deg, el_deg)
    delays = STEERING_DELAY_SIGN * (mic_positions @ u) / SOUND_SPEED
    delays = (delays - np.min(delays)) * fs
    x = np.stack([apply_fractional_delay_fft(mono, float(delay)) for delay in delays])
    return x - x.mean(axis=1, keepdims=True)


def parabolic_refine_1d(grid: np.ndarray, values: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(grid) - 1:
        return float(grid[idx])
    y1, y2, y3 = map(float, values[idx - 1:idx + 2])
    denom = y1 - 2 * y2 + y3
    if abs(denom) < 1e-12:
        return float(grid[idx])
    delta = 0.5 * (y1 - y3) / denom
    return float(grid[idx] + delta * (grid[1] - grid[0]))


def refine_2d_peak(scores: np.ndarray, az_grid: np.ndarray, el_grid: np.ndarray,
                   ie: int, ia: int) -> tuple[float, float]:
    az = parabolic_refine_1d(az_grid, scores[ie], ia)
    el = parabolic_refine_1d(el_grid, scores[:, ia], ie)
    return wrap_deg180(az), float(np.clip(el, 0, 90))


def full_scale(x: np.ndarray) -> np.ndarray:
    if x.dtype == np.uint8:
        return (x.astype(np.float32) - 128.0) / 128.0
    if np.issubdtype(x.dtype, np.signedinteger):
        return x.astype(np.float32) / float(abs(np.iinfo(x.dtype).min))
    if np.issubdtype(x.dtype, np.floating):
        return x.astype(np.float32)
    raise TypeError(f"Unsupported PCM dtype: {x.dtype}")


def crop(data: np.ndarray, fs: int, start: float, length: float, channel: int | None = None) -> np.ndarray:
    first = round(start * fs)
    last = first + round(length * fs)
    if first < 0 or last > data.shape[0]:
        raise ValueError(f"Crop {start}-{start + length} s is outside the WAV")
    x = data[first:last] if channel is None else data[first:last, channel]
    return full_scale(x)


def design_band(fs: int, lo: float, hi: float) -> np.ndarray:
    return butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")


def filtered_power(x: np.ndarray, sos: np.ndarray) -> float:
    y = sosfiltfilt(sos, x, axis=-1)
    return float(np.mean(y.astype(np.float64) ** 2))


def make_noise(data: np.ndarray, fs: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    window = BACKGROUND_WINDOWS[int(rng.integers(len(BACKGROUND_WINDOWS)))]
    start = float(rng.uniform(window[0], window[1] - WINDOW_SECONDS))
    # WAV shape is samples x channels; simulation shape is channels x samples.
    noise = crop(data, fs, start, WINDOW_SECONDS).T.copy()
    noise -= noise.mean(axis=1, keepdims=True)
    return noise, start


def make_white_noise(rng: np.random.Generator, n_samples: int) -> tuple[np.ndarray, float]:
    noise = rng.normal(size=(NUM_CHANNELS, n_samples)).astype(np.float32)
    noise -= noise.mean(axis=1, keepdims=True)
    return noise, float("nan")


def build_pair_gcc(x: np.ndarray, pair_i: np.ndarray, pair_j: np.ndarray,
                   max_lag: int) -> np.ndarray:
    """The same alpha=1 GCC-PHAT as the existing script, keeping useful lags."""
    n_fft = next_pow2(2 * x.shape[1])
    X = rfft(x, n=n_fft, axis=1, workers=2)
    lags = np.arange(-max_lag, max_lag + 1)
    out = np.empty((len(pair_i), len(lags)), dtype=np.float32)
    for first in range(0, len(pair_i), 64):
        last = min(first + 64, len(pair_i))
        cross = X[pair_i[first:last]] * np.conj(X[pair_j[first:last]])
        cross /= np.abs(cross) + GCC_EPS
        gcc = irfft(cross, n=n_fft, axis=1, workers=2)
        out[first:last] = gcc[:, lags % n_fft]
    return out


def lag_table(mic_positions: np.ndarray, pair_i: np.ndarray, pair_j: np.ndarray,
              az_grid: np.ndarray, el_grid: np.ndarray, max_lag: int) -> np.ndarray:
    az, el = np.meshgrid(np.deg2rad(az_grid), np.deg2rad(el_grid))
    directions = np.stack([np.cos(el) * np.cos(az),
                           np.cos(el) * np.sin(az), np.sin(el)], axis=-1).reshape(-1, 3)
    baselines = mic_positions[pair_i] - mic_positions[pair_j]
    lag = (STEERING_DELAY_SIGN * FS_PROCESS / SOUND_SPEED) * (directions @ baselines.T)
    idx = np.rint(lag).astype(np.int16) + max_lag
    if np.any((idx < 0) | (idx >= 2 * max_lag + 1)):
        raise RuntimeError("GCC lag window too narrow for array steering")
    return idx


def score_grid(gcc: np.ndarray, lag_indices: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    pair_indices = np.arange(gcc.shape[0])
    values = gcc[pair_indices[None, :], lag_indices]
    return np.mean(values, axis=1).reshape(shape)


def localize(x: np.ndarray, mic_positions: np.ndarray, pair_i: np.ndarray,
             pair_j: np.ndarray, max_lag: int, coarse_az: np.ndarray,
             coarse_el: np.ndarray, coarse_lags: np.ndarray) -> tuple[float, float, float]:
    gcc = build_pair_gcc(x, pair_i, pair_j, max_lag)
    coarse = score_grid(gcc, coarse_lags, (len(coarse_el), len(coarse_az)))
    ie, ia = np.unravel_index(np.argmax(coarse), coarse.shape)
    az0, el0 = float(coarse_az[ia]), float(coarse_el[ie])
    fine_az = np.array([wrap_deg180(v) for v in np.arange(az0 - 8, az0 + 8.1, 1)])
    fine_el = np.unique(np.clip(np.arange(el0 - 8, el0 + 8.01, 0.5), 0, 60))
    fine_lags = lag_table(mic_positions, pair_i, pair_j, fine_az, fine_el, max_lag)
    fine = score_grid(gcc, fine_lags, (len(fine_el), len(fine_az)))
    ie, ia = np.unravel_index(np.argmax(fine), fine.shape)
    az_hat, el_hat = refine_2d_peak(fine, fine_az, fine_el, ie, ia)
    return az_hat, el_hat, float(fine[ie, ia])


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summaries(rows: list[dict], snrs: list[float]) -> list[dict]:
    output = []
    for snr in snrs:
        for lo, hi in BANDS:
            selected = [r for r in rows if r["input_snr_target_db"] == snr and r["band_hz"] == f"{lo}-{hi}"]
            err = np.array([r["doa_error_deg"] for r in selected], dtype=float)
            output.append({
                "input_snr_target_db": snr, "band_hz": f"{lo}-{hi}", "n": len(err),
                "doa_mae_deg": float(np.mean(err)),
                "doa_rmse_deg": float(np.sqrt(np.mean(err ** 2))),
                "doa_p95_deg": float(np.percentile(err, 95)),
                "azimuth_mae_deg": float(np.mean([r["az_abs_error_deg"] for r in selected])),
                "elevation_mae_deg": float(np.mean([r["el_abs_error_deg"] for r in selected])),
                "failure_over_10deg_pct": float(np.mean(err > 10) * 100),
                "median_inband_snr_db": float(np.median([r["inband_snr_db"] for r in selected])),
            })
    return output


def plot_summary(rows: list[dict], snrs: list[float], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for lo, hi in BANDS:
        label = f"{lo}–{hi} Hz"
        part = [r for r in rows if r["band_hz"] == f"{lo}-{hi}"]
        part.sort(key=lambda r: r["input_snr_target_db"])
        for ax, field, title in zip(axes, ("doa_mae_deg", "doa_rmse_deg"), ("DOA MAE", "DOA RMSE")):
            ax.plot(snrs, [r[field] for r in part], marker="o", label=label, lw=1.5)
            ax.set(title=title, xlabel="Input SNR, 100–3000 Hz (dB)", ylabel="Angular error (°)")
            ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wav", type=Path, default=ROOT / "datasets_hhxx" / "hhxx_4.wav")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "band_srp_phat_results")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--azimuths", type=float, nargs="+", default=[-125, -65, -5, 55, 115])
    p.add_argument("--elevations", type=float, nargs="+", default=[12, 30, 48])
    p.add_argument("--snrs", type=float, nargs="+", default=[-20, -15, -10, -5, 0, 5])
    p.add_argument("--source-start", type=float, default=20.0)
    p.add_argument("--source-end", type=float, default=50.0)
    p.add_argument("--noise-kind", choices=["measured", "white"], default="measured")
    args = p.parse_args()
    if args.reps <= 0 or args.source_end - args.source_start < WINDOW_SECONDS:
        p.error("Require positive reps and a source window longer than 0.8 s")
    fs, data = wavfile.read(args.wav, mmap=True)
    if fs != SAMPLE_RATE or data.ndim != 2 or data.shape[1] != NUM_CHANNELS:
        raise ValueError("Expected 32-channel, 48 kHz WAV matching the existing simulation geometry")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mic_positions = build_mic_positions_xyz()
    pair_i, pair_j = np.triu_indices(NUM_CHANNELS, 1)
    max_lag = int(np.ceil(np.max(np.linalg.norm(mic_positions[pair_i] - mic_positions[pair_j], axis=1))
                               / SOUND_SPEED * FS_PROCESS)) + 2
    coarse_az = np.arange(-180, 181, 10, dtype=float)
    coarse_el = np.arange(0, 61, 6, dtype=float)
    coarse_lags = lag_table(mic_positions, pair_i, pair_j, coarse_az, coarse_el, max_lag)
    filters = {f"{lo}-{hi}": design_band(fs, lo, hi) for lo, hi in BANDS}
    snr_filter = design_band(fs, *INPUT_SNR_BAND)
    rows = []
    t0 = time.perf_counter()
    total = args.reps * len(args.azimuths) * len(args.elevations) * len(args.snrs)
    done = 0
    for rep in range(args.reps):
        for az_idx, az_true in enumerate(args.azimuths):
            for el_idx, el_true in enumerate(args.elevations):
                rng = np.random.default_rng(SEED + rep * 10000 + az_idx * 100 + el_idx)
                source_start = float(rng.uniform(args.source_start, args.source_end - WINDOW_SECONDS))
                mono = crop(data, fs, source_start, WINDOW_SECONDS, channel=1)
                mono -= mono.mean()
                if args.noise_kind == "measured":
                    base_noise, noise_start = make_noise(data, fs, rng)
                else:
                    base_noise, noise_start = make_white_noise(rng, len(mono))
                clean = simulate_array_signal_far_field_clean(mono, mic_positions, az_true, el_true, fs)
                signal_reference_power = filtered_power(clean, snr_filter)
                noise_reference_power = filtered_power(base_noise, snr_filter)
                if signal_reference_power <= 0 or noise_reference_power <= 0:
                    raise RuntimeError("Zero signal or noise power in the input SNR band")
                processed_bands = {}
                for band, sos in filters.items():
                    clean_band = sosfiltfilt(sos, clean, axis=1)
                    noise_band = sosfiltfilt(sos, base_noise, axis=1)
                    processed_bands[band] = (
                        resample_poly(clean_band, 1, 3, axis=1).astype(np.float32),
                        resample_poly(noise_band, 1, 3, axis=1).astype(np.float32),
                        float(np.mean(clean_band ** 2)),
                        float(np.mean(noise_band ** 2)),
                    )
                for snr_target in args.snrs:
                    noise_scale = math.sqrt(signal_reference_power / (
                        noise_reference_power * 10 ** (snr_target / 10)
                    ))
                    trial_id = f"r{rep}_a{az_idx}_e{el_idx}_s{snr_target:g}"
                    for band, (clean_proc, noise_proc, clean_power, noise_power) in processed_bands.items():
                        inband_snr = 10 * math.log10(clean_power / (noise_power * noise_scale ** 2))
                        # Filtering is linear; this equals filtering the shared mixture.
                        x = clean_proc + noise_scale * noise_proc
                        az_hat, el_hat, peak = localize(
                            x, mic_positions, pair_i, pair_j, max_lag,
                            coarse_az, coarse_el, coarse_lags,
                        )
                        rows.append({
                            "trial_id": trial_id, "rep": rep, "source_start_s": source_start,
                            "background_start_s": noise_start,
                            "input_snr_target_db": snr_target,
                            "input_snr_measured_db": snr_target,
                            "band_hz": band, "inband_snr_db": inband_snr,
                            "az_true_deg": az_true, "el_true_deg": el_true,
                            "az_pred_deg": az_hat, "el_pred_deg": el_hat,
                            "az_abs_error_deg": abs(wrap_deg180(az_hat - az_true)),
                            "el_abs_error_deg": abs(el_hat - el_true),
                            "doa_error_deg": angular_error_deg(az_hat, el_hat, az_true, el_true),
                            "srp_peak": peak,
                        })
                    done += 1
                    if done % 15 == 0 or done == total:
                        print(f"{done}/{total} paired mixtures, elapsed {time.perf_counter() - t0:.1f} s", flush=True)
    write_csv(args.out_dir / "trial_results.csv", rows)
    summary = summaries(rows, args.snrs)
    write_csv(args.out_dir / "summary_by_snr.csv", summary)
    plot_summary(summary, args.snrs, args.out_dir / "band_accuracy_vs_snr.png")
    metadata = {
        "source_wav": str(args.wav.resolve()), "source_channel_zero_based": 1,
        "source_time_range_s": [args.source_start, args.source_end],
        "source_caveat": "recorded UAV channel includes residual background",
        "noise_windows_s": BACKGROUND_WINDOWS if args.noise_kind == "measured" else None,
        "noise_caveat": (
            "low-energy pre-onset proxy; UAV absence must be confirmed"
            if args.noise_kind == "measured" else "independent Gaussian white noise per channel"
        ),
        "input_snr_reference_hz": INPUT_SNR_BAND, "processing_bands_hz": BANDS,
        "array_geometry_source": str(GEOMETRY_SOURCE.resolve()),
        "array_channels": NUM_CHANNELS, "microphone_pairs": len(pair_i),
        "simulation": "far-field fractional-delay plane waves",
        "noise_kind": args.noise_kind,
        "method": "SRP-PHAT alpha=1; pairwise GCC; global coarse plus local fine grid",
        "filter": "order-4 Butterworth SOS, forward-backward zero phase",
        "sample_rate_input_hz": fs, "sample_rate_processing_hz": FS_PROCESS,
        "window_seconds": WINDOW_SECONDS, "random_seed": SEED,
        "azimuths_deg": args.azimuths, "elevations_deg": args.elevations,
        "snrs_db": args.snrs, "reps_per_direction": args.reps,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Results saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
