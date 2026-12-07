"""Build balanced icoDOA map data with the paper's 48 kHz signal generator.

The source WAV split matches May-11, while synthetic scenes are newly sampled.
Training and evaluation use the same array, fractional delays, white-noise SNR,
48-to-16 kHz front end and 0.8-second window.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import offline_doa_sim_compare_snr as sim
from ico_doa_baseline import PROFILE_32CH, extract_features, preprocess_training_audio


def load_manifest(path: Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    recipe = manifest["angle_balanced_v4"]
    if (manifest["array"]["num_channels"] != 32 or
            recipe["synthesis_hz"] != sim.SAMPLE_RATE or
            recipe["scene_seconds"] != sim.SEG_DUR_SEC or
            recipe["feature_hz"] != 16000):
        raise ValueError("v4 manifest and evaluation synthesis do not agree")
    names = [Path(s).name for files in manifest["split_files"].values() for s in files]
    if len(names) != len(set(names)):
        raise ValueError("A source WAV appears in more than one split")
    if not (-180 <= min(recipe["train_azimuths_deg"]) and
            max(recipe["train_azimuths_deg"]) < 180 and
            0 <= min(recipe["train_elevations_deg"]) and
            max(recipe["train_elevations_deg"]) <= 90):
        raise ValueError("Direction grid is outside the upper hemisphere")
    return manifest


def microphone_positions(manifest: dict) -> np.ndarray:
    return sim.build_mic_positions_xyz()


def direction_vector(az: float, el: float) -> np.ndarray:
    a, e = math.radians(az), math.radians(el)
    return np.asarray([math.cos(e) * math.cos(a),
                       math.cos(e) * math.sin(a), math.sin(e)], dtype=np.float32)


def synthesize_scene(source: np.ndarray, mic: np.ndarray, az: float, el: float,
                     snr_db: float, rng: np.random.Generator,
                     manifest: dict) -> np.ndarray:
    """Return [32, 38400] audio using exactly the paper evaluation functions."""
    if len(source) != round(sim.SEG_DUR_SEC * sim.SAMPLE_RATE):
        raise ValueError("Expected one 0.8-second source crop at 48 kHz")
    clean, _ = sim.simulate_array_signal_far_field_clean(
        source, mic, az, el, sim.SAMPLE_RATE)
    noise = sim.generate_base_white_noise(clean.shape, rng)
    return sim.add_paired_white_noise_snr(clean, snr_db, noise)


def _jobs(manifest: dict, split: str, rng: np.random.Generator):
    recipe = manifest["angle_balanced_v4"]
    if split == "train":
        jobs = [(az, el) for _ in range(recipe["train_repeats_per_direction"])
                for el in recipe["train_elevations_deg"]
                for az in recipe["train_azimuths_deg"]]
        rng.shuffle(jobs)
    elif split == "val":
        n = recipe["random_validation_scenes"]
        jobs = list(zip(rng.uniform(-180, 180, n), rng.uniform(0, 70, n)))
    elif split == "fixed":
        jobs = [(az, el) for _ in range(recipe["fixed_repeats_per_direction"])
                for el in recipe["fixed_elevations_deg"]
                for az in recipe["fixed_azimuths_deg"]]
    else:
        raise ValueError(split)
    return jobs


def build_cache(manifest: dict, source_dir: Path, cache_dir: Path,
                max_scenes_per_split: int | None = None,
                profile: str = PROFILE_32CH,
                verify_only: bool = False) -> list[dict]:
    """Write train, random validation and fixed-angle validation NPZ shards."""
    recipe = manifest["angle_balanced_v4"]
    mic = microphone_positions(manifest)
    if not verify_only:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if list(cache_dir.glob("*.npz")):
            raise FileExistsError(f"Cache is not empty: {cache_dir}. Use --cache-only or a new directory")
    records: list[dict] = []
    segment_len = round(recipe["scene_seconds"] * recipe["synthesis_hz"])
    for split in ("train", "val", "fixed"):
        names = manifest["split_files"]["train" if split == "train" else "val"]
        for source_index, source_name in enumerate(names):
            wav = source_dir / Path(source_name).name
            if not wav.is_file():
                raise FileNotFoundError(f"Missing {split} source WAV: {wav}")
            source, sr = sim.load_audio_mono(wav, sim.SAMPLE_RATE)
            if sr != recipe["synthesis_hz"]:
                raise ValueError("Source sample rate differs from evaluation")
            rng = np.random.default_rng(recipe["seed"] +
                                        {"train": 0, "val": 1000, "fixed": 2000}[split] +
                                        source_index)
            features, directions = [], []
            jobs = _jobs(manifest, split, rng)
            if max_scenes_per_split is not None:
                jobs = jobs[:max_scenes_per_split]
            for az, el in jobs:
                mono, start = sim.random_crop_or_pad(source, segment_len, rng)
                snr_db = float(rng.uniform(*recipe["train_snr_db_range"])) if split == "train" else float(
                    rng.uniform(*recipe["validation_snr_db_range"]))
                records.append({"split": split, "source": wav.name,
                                "crop_start_sample": start, "az_deg": float(az),
                                "el_deg": float(el), "snr_db": snr_db})
                if verify_only:
                    continue
                frame = synthesize_scene(mono, mic, float(az), float(el),
                                         snr_db, rng, manifest)
                processed = preprocess_training_audio(frame.T, sim.SAMPLE_RATE)
                features.append(extract_features(processed, mic_xyz_m=mic,
                                                 profile=profile).astype(np.float16))
                directions.append(direction_vector(float(az), float(el)))
            if features:
                np.savez_compressed(cache_dir / f"{split}_{source_index:03d}.npz",
                                    features=np.stack(features),
                                    direction=np.stack(directions),
                                    feature_profile=np.asarray(profile))
            print(f"[synthetic cache] {split} {wav.name}: {len(jobs)} scenes", flush=True)
    return records
