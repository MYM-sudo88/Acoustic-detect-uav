"""Fixed-angle validation on strong_3, using the paper simulation front end.

This is a diagnostic set, not training data or a replacement for strong_5 tests.
The same source crop and white-noise realization are reused at every angle in
each repeat. The three methods see the same 32-channel simulated frame.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import icoCNN
import numpy as np
import pandas as pd
import torch

import ico_doa_baseline as ico
import offline_doa_sim_compare_snr as sim


HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE / "datasets_hhxx/extract_wav/strong_3_hhxx_3_ch15.wav"
DEFAULT_ICO_CHECKPOINT = HERE / "results/best.pt"
DEFAULT_OUTPUT = HERE / "results/fixed_angle_validation_strong3"


def angles_to_vector(az_deg: float, el_deg: float) -> np.ndarray:
    az, el = np.deg2rad([az_deg, el_deg])
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def map_peak(features: np.ndarray) -> tuple[float, float]:
    grid = icoCNN.icosahedral_grid_coordinates(ico.R).reshape(-1, 3)
    grid = grid / np.linalg.norm(grid, axis=1, keepdims=True)
    scores = features[0].mean(axis=0).reshape(-1).copy()
    scores[grid[:, 2] < -1e-7] = -np.inf
    direction = grid[int(np.argmax(scores))]
    return (float(np.rad2deg(np.arctan2(direction[1], direction[0]))),
            float(np.rad2deg(np.arcsin(direction[2]))))


@torch.no_grad()
def cnn_pair_lag_errors(features: np.ndarray, pairs: list[tuple[int, int]],
                        az_deg: float, el_deg: float, mic: np.ndarray,
                        runtime: dict) -> np.ndarray:
    device = runtime["device"]
    means = runtime["mu_t"][None]
    scales = runtime["sd_t"][None]
    expected = []
    for start in range(0, len(features), 64):
        batch = torch.from_numpy(features[start:start + 64]).to(device)
        logits = runtime["model"](((batch - means) / scales).unsqueeze(1))
        probabilities = logits.softmax(dim=1)
        lag_grid = torch.arange(-sim.TDOA_MAX_LAG, sim.TDOA_MAX_LAG + 1,
                                dtype=probabilities.dtype, device=device)
        expected.append((probabilities * lag_grid[None]).sum(dim=1).cpu().numpy())
    predicted = np.concatenate(expected)
    delays = sim.steering_delays_samples_xyz(mic, az_deg, el_deg, sim.BF_PROC_FS)
    truth = np.asarray([delays[i] - delays[j] for i, j in pairs])
    return np.abs(predicted - truth)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--ico-checkpoint", type=Path, default=DEFAULT_ICO_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--azimuths", default="-70,0,50,70,120")
    parser.add_argument("--elevation", type=float, default=30.0)
    parser.add_argument("--snr", type=float, default=5.0)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    azimuths = [float(x) for x in args.azimuths.split(",")]
    if not azimuths or len(azimuths) != len(set(azimuths)):
        parser.error("--azimuths must contain distinct angles")
    if not args.source.is_file() or not args.ico_checkpoint.is_file():
        parser.error("Source WAV and icoDOA checkpoint must exist")
    if args.source.name != DEFAULT_SOURCE.name:
        parser.error("This validation diagnostic must use strong_3, not training/test audio")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sim.TDOA_CNN_MODEL_PATH = str(HERE / "TDOA_Models_5_11_hhxx/tdoa_cnn.pt")
    sim.TDOA_CNN_NORM_PATH = str(HERE / "TDOA_Models_5_11_hhxx/tdoa_cnn_norm.npz")
    cnn = sim.load_tdoa_cnn_runtime(force_device=device)
    if cnn is None:
        raise FileNotFoundError("May-11 CNN weight or normalization is missing")
    cnn["mu_t"] = torch.as_tensor(cnn["mu"], dtype=torch.float32, device=device)
    cnn["sd_t"] = torch.as_tensor(cnn["sd"], dtype=torch.float32, device=device)
    ico_runtime = ico.load_runtime(args.ico_checkpoint, device=device)
    audio, _ = sim.load_audio_mono(args.source, sim.SAMPLE_RATE)
    mic = sim.build_mic_positions_xyz()
    length = int(round(sim.SEG_DUR_SEC * sim.SAMPLE_RATE))
    rows = []
    for repeat in range(args.repeats):
        rng = np.random.default_rng(args.seed + repeat)
        mono, crop_start = sim.random_crop_or_pad(audio, length, rng)
        base_noise = sim.generate_base_white_noise((sim.NUM_CHANNELS, length), rng)
        for az_true in azimuths:
            clean, _ = sim.simulate_array_signal_far_field_clean(
                mono, mic, az_true, args.elevation, sim.SAMPLE_RATE)
            frame = sim.add_paired_white_noise_snr(clean, args.snr, base_noise)
            processed, fs, mic_used, ch_delay, channels = sim.preprocess_for_localization(
                frame, sim.SAMPLE_RATE, sim.BF_PROC_FS)
            if not np.array_equal(channels, np.arange(32)):
                raise ValueError("This diagnostic requires all original 32 channels")

            srp_az, srp_el, _ = sim.localize_srp_phat_fast(
                processed, fs, mic_used, ch_delay)
            cnn_features, pairs = sim.build_cnn_features_cpu_fast(processed)
            cnn_az, cnn_el, _ = sim.gpu_localize_cnn_from_features(
                cnn_features, fs, mic_used, ch_delay, cnn)
            lag_errors = cnn_pair_lag_errors(cnn_features, pairs, az_true,
                                             args.elevation, mic_used, cnn)
            ico_features = ico.extract_features(
                ico.preprocess_training_audio(frame.T, sim.SAMPLE_RATE), mic_xyz_m=mic_used)
            ico_az, ico_el = ico.localize(ico_features, mic_used, ico_runtime)
            peak_az, peak_el = map_peak(ico_features)
            row = {"repeat": repeat, "crop_start_sample": crop_start,
                   "source": args.source.name, "snr_db": args.snr,
                   "az_true_deg": az_true, "el_true_deg": args.elevation,
                   "cnn_pair_lag_mae_samples": float(np.mean(lag_errors)),
                   "cnn_pair_lag_p95_samples": float(np.percentile(lag_errors, 95))}
            for name, az_pred, el_pred in (
                    ("srp", srp_az, srp_el), ("cnn", cnn_az, cnn_el),
                    ("ico", ico_az, ico_el), ("ico_map", peak_az, peak_el)):
                row[f"{name}_az_deg"] = az_pred
                row[f"{name}_el_deg"] = el_pred
                row[f"{name}_doa_error_deg"] = sim.angular_error_deg(
                    az_pred, el_pred, az_true, args.elevation)
            rows.append(row)
            print(f"rep={repeat + 1}/{args.repeats} az={az_true:+.0f} "
                  f"SRP={row['srp_doa_error_deg']:.2f} "
                  f"CNN={row['cnn_doa_error_deg']:.2f} "
                  f"ico={row['ico_doa_error_deg']:.2f} "
                  f"map={row['ico_map_doa_error_deg']:.2f}", flush=True)

    samples = pd.DataFrame(rows)
    summary = samples.groupby("az_true_deg", sort=True).agg(
        n=("repeat", "size"),
        srp_mae_deg=("srp_doa_error_deg", "mean"),
        cnn_mae_deg=("cnn_doa_error_deg", "mean"),
        ico_mae_deg=("ico_doa_error_deg", "mean"),
        ico_map_mae_deg=("ico_map_doa_error_deg", "mean"),
        cnn_pair_lag_mae_samples=("cnn_pair_lag_mae_samples", "mean"),
        ico_mean_el_deg=("ico_el_deg", "mean"),
    ).reset_index()
    args.output.mkdir(parents=True, exist_ok=True)
    samples.to_csv(args.output / "samples.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    metadata = {"source": str(args.source), "ico_checkpoint": str(args.ico_checkpoint),
                "cnn_checkpoint": sim.TDOA_CNN_MODEL_PATH,
                "azimuths_deg": azimuths, "elevation_deg": args.elevation,
                "snr_db": args.snr, "repeats": args.repeats, "seed": args.seed,
                "fs_synthesis": sim.SAMPLE_RATE, "fs_processing": sim.BF_PROC_FS,
                "scene_seconds": sim.SEG_DUR_SEC, "band_hz": [sim.BF_LOW_HZ, sim.BF_HIGH_HZ],
                "note": "Validation-source diagnostic only; no model is trained or selected here."}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(summary.round(3).to_string(index=False))
    print(f"Saved {len(samples)} validation scenes to {args.output}")


if __name__ == "__main__":
    main()
