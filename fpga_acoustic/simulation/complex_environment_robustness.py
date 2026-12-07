"""Paired 32-channel multipath/reverberation and radial-motion DOA simulations.

反射多径与混响及多普勒运动

The three localization implementations and 500--1949 Hz preprocessing are
imported from offline_doa_sim_compare_snr.py.  All conditions in a repeat use
the same 0.8-s source crop and independent-per-channel noise realization.

Examples (from fpga_acoustic):
  python simulation/complex_environment_robustness.py --repeats 5
  python simulation/complex_environment_robustness.py --repeats 200 --mode both
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path

# The reference script defaults to another workstation's GPU 2. Select the
# local GPU before importing it, while leaving its standalone default intact.
os.environ.setdefault("ACOUSTIC_SIM_GPU_ID", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.fft import irfft, next_fast_len, rfft

import offline_doa_sim_compare_snr as ref


FS = 48000
SEG_S = 0.8
PRE_S = 0.6
RANGE_M = 10.0
ARRAY_HEIGHT_M = 0.5
AZ_DEG = 0.0
EL_DEG = 30.0
GROUND_LOCAL_Z = -ARRAY_HEIGHT_M
WALL_LOCAL_Y = 5.0
ROOM_SIZE_M = (20.0, 12.0, 8.0)
ROOM_ARRAY_CENTER_M = np.array([4.0, 6.0, ARRAY_HEIGHT_M])
ROOM_RT60_S = (0.5, 0.7)
EARLY_DRR_DB = (10.0, 5.0, 0.0)
RADIAL_SPEED_MPS = (0.0, 5.0, 10.0, -5.0, -10.0)
RIR_TAPS = 33


def add_fractional_impulse(h: np.ndarray, delay_samples: float, amplitude: float) -> None:
    center = int(round(delay_samples))
    offsets = np.arange(-(RIR_TAPS // 2), RIR_TAPS // 2 + 1)
    taps = np.sinc(center + offsets - delay_samples) * np.kaiser(RIR_TAPS, 8.0)
    taps /= np.sum(taps)
    indices = center + offsets
    valid = (indices >= 0) & (indices < len(h))
    h[indices[valid]] += amplitude * taps[valid]


def build_rir(mics: np.ndarray, direct_source: np.ndarray,
              image_sources: list[tuple[np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Return direct and reflected RIRs with a shared time origin."""
    direct_distance = np.linalg.norm(mics - direct_source, axis=1)
    time_origin_m = float(np.min(direct_distance))
    all_paths = [(direct_source, 1.0, False)] + [(p, a, True) for p, a in image_sources]
    max_delay = max(float(np.max(np.linalg.norm(mics - p, axis=1) - time_origin_m))
                    for p, _, _ in all_paths) / ref.SOUND_SPEED
    n_taps = int(math.ceil(max_delay * FS)) + RIR_TAPS + 2
    direct = np.zeros((len(mics), n_taps), dtype=np.float32)
    reflected = np.zeros_like(direct)
    for position, coefficient, is_reflection in all_paths:
        distances = np.linalg.norm(mics - position, axis=1)
        for mic in range(len(mics)):
            delay = (distances[mic] - time_origin_m) * FS / ref.SOUND_SPEED
            amplitude = coefficient * RANGE_M / distances[mic]
            add_fractional_impulse(
                reflected[mic] if is_reflection else direct[mic], delay, amplitude
            )
    return direct, reflected


def convolve_array(source: np.ndarray, rir: np.ndarray) -> np.ndarray:
    n_fft = next_fast_len(len(source) + rir.shape[1] - 1)
    spectrum = rfft(source, n_fft)
    response = rfft(rir, n_fft, axis=1)
    full = irfft(response * spectrum[None, :], n_fft, axis=1)
    start = round(PRE_S * FS)
    length = round(SEG_S * FS)
    return full[:, start:start + length].astype(np.float32)


def scale_to_drr(direct: np.ndarray, reflected: np.ndarray,
                 drr_db: float) -> np.ndarray:
    direct_power = float(np.mean(direct.astype(np.float64) ** 2))
    reflected_power = float(np.mean(reflected.astype(np.float64) ** 2))
    if reflected_power <= 0:
        raise ValueError("Reflected signal has zero power")
    scale = math.sqrt(direct_power / reflected_power / 10.0 ** (drr_db / 10.0))
    return reflected * scale


def early_image_sources(source_local: np.ndarray) -> list[tuple[np.ndarray, float]]:
    ground = source_local.copy()
    ground[2] = 2.0 * GROUND_LOCAL_Z - ground[2]
    wall = source_local.copy()
    wall[1] = 2.0 * WALL_LOCAL_Y - wall[1]
    return [(ground, 0.75), (wall, 0.55)]


def room_images(source_global: np.ndarray, rt60_s: float,
                max_order: int = 12) -> list[tuple[np.ndarray, float]]:
    """Rectangular image sources; reflection coefficient from Sabine target."""
    lx, ly, lz = ROOM_SIZE_M
    volume = lx * ly * lz
    area = 2.0 * (lx * ly + lx * lz + ly * lz)
    absorption = 0.161 * volume / (area * rt60_s)
    if not 0.0 < absorption < 1.0:
        raise ValueError(f"RT60={rt60_s} s is infeasible for this room under Sabine")
    beta = math.sqrt(1.0 - absorption)
    axes = []
    for src, length in zip(source_global, ROOM_SIZE_M):
        options = []
        for n in range(-max_order // 2 - 1, max_order // 2 + 2):
            options.append((2 * n * length + src, abs(2 * n)))
            options.append((2 * n * length - src, abs(2 * n - 1)))
        axes.append(options)
    images = []
    for x, y, z in itertools.product(*axes):
        order = x[1] + y[1] + z[1]
        if 1 <= order <= max_order:
            images.append((np.array([x[0], y[0], z[0]], dtype=np.float64), beta ** order))
    return images


def estimate_rt60_s(rir: np.ndarray) -> float:
    """Schroeder energy decay slope from -5 to -35 dB, extrapolated to -60 dB."""
    energy = np.mean(rir.astype(np.float64) ** 2, axis=0)
    decay = np.cumsum(energy[::-1])[::-1]
    decay_db = 10.0 * np.log10(np.maximum(decay, 1e-30) / decay[0])
    region = (decay_db <= -5.0) & (decay_db >= -35.0)
    if int(np.sum(region)) < 10:
        return float("nan")
    times = np.arange(len(decay_db), dtype=np.float64) / FS
    slope = np.polyfit(times[region], decay_db[region], 1)[0]
    return float(-60.0 / slope) if slope < 0 else float("nan")


def moving_source_array(source: np.ndarray, mics: np.ndarray,
                        unit_direction: np.ndarray, radial_speed: float) -> np.ndarray:
    """Solve each microphone's retarded emission time for radial source motion."""
    n = round(SEG_S * FS)
    receive_t = np.arange(n, dtype=np.float64) / FS
    emitted_t = receive_t[None, :] - RANGE_M / ref.SOUND_SPEED
    mic = mics[:, None, :]
    direction = unit_direction[None, None, :]
    for _ in range(5):
        radius = RANGE_M - radial_speed * (emitted_t - SEG_S / 2.0)
        position = radius[:, :, None] * direction
        distance = np.linalg.norm(position - mic, axis=2)
        emitted_t = receive_t[None, :] - distance / ref.SOUND_SPEED
    positions = (emitted_t + PRE_S) * FS
    sample_grid = np.arange(len(source), dtype=np.float64)
    return np.asarray([np.interp(p, sample_grid, source, left=0.0, right=0.0)
                       for p in positions], dtype=np.float32)


def add_fixed_noise(clean: np.ndarray, base_noise: np.ndarray,
                    direct_power: float, snr_db: float) -> np.ndarray:
    noise_power = direct_power / 10.0 ** (snr_db / 10.0)
    return (clean + math.sqrt(noise_power) * base_noise).astype(np.float32)


def prepare_models(model_path: Path, norm_path: Path, ico_model_path: Path,
                   ico_only: bool = False) -> object:
    ref.TDOA_CNN_MODEL_PATH = str(model_path)
    ref.TDOA_CNN_NORM_PATH = str(norm_path)
    ref.PHYSICAL_GPU_ID = 0
    ref.GPU_DEVICE = "cuda:0" if ref.torch.cuda.is_available() else "cpu"
    ref.SIM_MAX_LOC_CHANNELS = 32
    ref.SIM_LOC_CHANNELS = None
    ref.RUN_TDOA_GCC_PHAT = not ico_only
    ref.RUN_SRP_PHAT = not ico_only
    ref.RUN_CNN_SRP_PHAT = not ico_only
    ref.RUN_ICO_DOA = True
    ref.ICO_DOA_CHECKPOINT = str(ico_model_path)
    return ref._prepare_gpu_runtime()


def evaluate_condition(frame: np.ndarray, audio_path: Path, crop_start: int,
                       repeat: int, snr_db: float, case: dict, runtime: object) -> list[dict]:
    payload = ref._cpu_prepare_one_condition(
        frame, audio_path, 0, crop_start, repeat, snr_db, AZ_DEG, EL_DEG
    )
    rows = ref._finish_payload_on_gpu(payload, runtime)
    for row in rows:
        row.update(case)
    return rows


def run(args: argparse.Namespace) -> None:
    if args.range_m != RANGE_M or args.array_height_m != ARRAY_HEIGHT_M:
        raise ValueError("This experiment is fixed at 10 m range and 0.5 m array height")
    audio_path = Path(args.audio).resolve()
    model_path = Path(args.model).resolve()
    norm_path = Path(args.norm).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    samples, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
    if samples.ndim != 1 or sample_rate != FS:
        raise ValueError("Expected a mono 48 kHz source recording")
    samples = samples - float(np.mean(samples))
    samples *= 0.8 / max(float(np.max(np.abs(samples))), 1e-12)
    crop_length = round((PRE_S + SEG_S + 0.1) * FS)
    if len(samples) < crop_length:
        raise ValueError("Source audio is shorter than one simulation crop")

    ico_model_path = Path(args.ico_model).resolve()
    runtime = prepare_models(model_path, norm_path, ico_model_path,
                             ico_only=args.ico_only or args.reuse_baseline)
    local_mics = ref.build_mic_positions_xyz()
    direction = ref.azel_to_unit_vec(AZ_DEG, EL_DEG)
    source_local = RANGE_M * direction
    direct_early_rir, early_rir = build_rir(
        local_mics, source_local, early_image_sources(source_local)
    )
    room_mics = local_mics + ROOM_ARRAY_CENTER_M
    room_source = ROOM_ARRAY_CENTER_M + source_local
    room_rirs = {}
    room_rt60_estimates = {}
    if args.mode in ("both", "multipath"):
        for rt60 in ROOM_RT60_S:
            room_rirs[rt60] = build_rir(
                room_mics, room_source, room_images(room_source, rt60)
            )
            room_rt60_estimates[str(rt60)] = estimate_rt60_s(
                room_rirs[rt60][0] + room_rirs[rt60][1]
            )
            print(f"room target RT60={rt60:.2f} s; RIR estimate="
                  f"{room_rt60_estimates[str(rt60)]:.3f} s", flush=True)
    all_rows = []
    for rep in range(args.repeats):
        rng = np.random.default_rng(args.seed + rep)
        crop_start = int(rng.integers(0, len(samples) - crop_length + 1))
        source_crop = samples[crop_start:crop_start + crop_length]
        noise = ref.generate_base_white_noise((32, round(SEG_S * FS)), rng)
        direct = convolve_array(source_crop, direct_early_rir)
        direct_power = float(np.mean(direct.astype(np.float64) ** 2))
        if args.mode in ("both", "multipath"):
            early = convolve_array(source_crop, early_rir)
            cases = [("direct_only", direct, None, None)]
            cases.extend((f"early_drr_{drr:g}", direct + scale_to_drr(direct, early, drr),
                          drr, None) for drr in EARLY_DRR_DB)
            for rt60, (room_direct_rir, room_reflected_rir) in room_rirs.items():
                room_direct = convolve_array(source_crop, room_direct_rir)
                room_reflected = convolve_array(source_crop, room_reflected_rir)
                cases.append((f"room_rt60_{rt60:g}",
                              room_direct + scale_to_drr(room_direct, room_reflected, 5.0),
                              5.0, rt60))
            for label, clean, drr, rt60 in cases:
                frame = add_fixed_noise(clean, noise, direct_power, args.snr_db)
                all_rows.extend(evaluate_condition(frame, audio_path, crop_start, rep,
                    args.snr_db, {"experiment": "multipath", "condition": label,
                                  "drr_db": drr, "rt60_target_s": rt60, "radial_speed_mps": 0.0}, runtime))
        if args.mode in ("both", "doppler"):
            for speed in RADIAL_SPEED_MPS:
                clean = moving_source_array(source_crop, local_mics, direction, speed)
                frame = add_fixed_noise(clean, noise, direct_power, args.snr_db)
                all_rows.extend(evaluate_condition(frame, audio_path, crop_start, rep,
                    args.snr_db, {"experiment": "doppler", "condition": f"radial_{speed:+g}",
                                  "drr_db": None, "rt60_target_s": None,
                                  "radial_speed_mps": speed}, runtime))
        print(f"repeat {rep + 1}/{args.repeats} complete", flush=True)

    results = pd.DataFrame(all_rows)
    if args.reuse_baseline:
        baseline = pd.read_csv(args.baseline_csv)
        expected_conditions = (6 if args.mode in ("both", "multipath") else 0) + \
                              (5 if args.mode in ("both", "doppler") else 0)
        expected = args.repeats * expected_conditions
        expected_methods = {"tdoa_gcc_phat", "srp_phat", "cnn_srp_phat"}
        if (len(results) != expected or len(baseline) != 3 * expected or
                set(results["method"]) != {"ico_doa"} or
                set(baseline["method"]) != expected_methods or
                not (baseline.groupby("method").size() == expected).all()):
            raise ValueError("Baseline CSV does not match the requested trial count or methods")
        keys = ["experiment", "condition", "repeat", "snr_db",
                "az_true_deg", "el_true_deg"]
        baseline_trials = baseline[keys + ["crop_start_sample", "audio_name"]].drop_duplicates(keys)
        if len(baseline_trials) != expected:
            raise ValueError("Baseline CSV contains duplicate or missing condition trials")
        paired = results[keys + ["crop_start_sample", "audio_name"]].merge(
            baseline_trials, on=keys, how="left", suffixes=("_new", "_baseline"),
            validate="one_to_one")
        if (paired["crop_start_sample_baseline"].isna().any() or
                not (paired["crop_start_sample_new"] == paired["crop_start_sample_baseline"]).all() or
                not (paired["audio_name_new"] == paired["audio_name_baseline"]).all()):
            raise ValueError("Baseline CSV uses different audio crops or source recording")
        results = pd.concat((baseline, results), ignore_index=True)
    results.to_csv(out_dir / "trial_results.csv", index=False, encoding="utf-8-sig")
    rows = []
    for (experiment, condition, method), data in results.groupby(
            ["experiment", "condition", "method"], sort=False):
        err_az = data["err_az_deg"].to_numpy(dtype=float)
        err_el = data["err_el_deg"].to_numpy(dtype=float)
        err_doa = data["err_ang_deg"].to_numpy(dtype=float)
        rows.append({"experiment": experiment, "condition": condition, "method": method,
                     "n": len(data), "valid_rate": float(data["valid"].mean()),
                     "az_mae_deg": ref.mae(err_az), "el_mae_deg": ref.mae(err_el),
                     "doa_mae_deg": ref.mae(err_doa), "doa_rmse_deg": ref.rmse(err_doa),
                     "doa_p95_deg": ref.p95(err_doa),
                     "doa_over_10deg_fraction": float(np.mean(err_doa > 10.0))})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    metadata = {"array_height_m": ARRAY_HEIGHT_M, "source_range_m": RANGE_M,
                "az_deg": AZ_DEG, "el_deg": EL_DEG, "snr_db": args.snr_db,
                "repeats": args.repeats, "seed": args.seed,
                "source_audio": str(audio_path), "model": str(model_path),
                "ico_doa_model": str(ico_model_path),
                "ico_only": bool(args.ico_only or args.reuse_baseline),
                "reuse_baseline": bool(args.reuse_baseline),
                "baseline_csv": str(Path(args.baseline_csv).resolve()) if args.reuse_baseline else None,
                "normalization": str(norm_path), "band_hz": [ref.BF_LOW_HZ, ref.BF_HIGH_HZ],
                "fs_synthesis": FS, "fs_processing": ref.BF_PROC_FS,
                "segment_seconds": SEG_S, "early_reflections": ["ground", "wall_y_5m"],
                "room_size_m": ROOM_SIZE_M, "room_rt60_target_s": ROOM_RT60_S,
                "room_rt60_rir_estimate_s": room_rt60_estimates,
                "room_drr_db": 5.0, "doppler_speed_sign": "positive approaches array",
                "notes": ["Synthetic propagation conditions; not a measured real environment.",
                          "Room RT60 values are Sabine targets; RIR decay estimates are also reported.",
                          "Radial motion uses microphone-specific retarded times and constant amplitude."]}
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Saved {out_dir / 'summary.csv'}")


def main() -> None:
    parent = Path(__file__).resolve().parent
    models = parent / "TDOA_Models_5_11_hhxx"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path,
                        default=parent / "datasets_hhxx/extract_3/strong_5_hhxx_5_ch15.wav")
    parser.add_argument("--model", type=Path, default=models / "tdoa_cnn.pt")
    parser.add_argument("--norm", type=Path, default=models / "tdoa_cnn_norm.npz")
    parser.add_argument("--ico_model", type=Path,
                        default=parent / "results/best.pt")
    parser.add_argument("--ico-only", action="store_true",
                        help="Evaluate icoDOA without running the other three methods")
    parser.add_argument("--reuse-baseline", action="store_true",
                        help="Evaluate icoDOA and merge paired trials from the existing baseline CSV")
    parser.add_argument("--baseline-csv", type=Path,
                        default=parent / "baseline/complex/trial_results.csv")
    parser.add_argument("--out_dir", type=Path,
                        default=parent / "results/complex")
    parser.add_argument("--mode", choices=("both", "multipath", "doppler"), default="both")
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--snr_db", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--range_m", type=float, default=10.0)
    parser.add_argument("--array_height_m", type=float, default=0.5)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.ico_only and args.reuse_baseline:
        parser.error("Choose either --ico-only or --reuse-baseline")
    run(args)


if __name__ == "__main__":
    main()
