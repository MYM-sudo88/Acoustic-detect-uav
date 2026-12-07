"""Check v4 geometry, exact scene synthesis and upper-hemisphere output."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.signal as signal
import torch

import icoCNN
import offline_doa_sim_compare_snr as sim
from ico_doa_baseline import R, UpperHemisphereIcoTempCNN, extract_features, preprocess_training_audio
from ico_doa_synthetic_5_11 import load_manifest, microphone_positions, synthesize_scene


def unit_vector(az_deg: float, el_deg: float) -> np.ndarray:
    az, el = np.deg2rad([az_deg, el_deg])
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def main() -> None:
    here = Path(__file__).resolve().parent
    manifest = load_manifest(here / "ico_doa_synthetic_5_11_manifest.json")
    mic = microphone_positions(manifest)
    rng = np.random.default_rng(2)
    source = rng.normal(size=round(sim.SEG_DUR_SEC * sim.SAMPLE_RATE)).astype(np.float32)
    sos = signal.butter(4, [500, 1949], fs=sim.SAMPLE_RATE, btype="bandpass", output="sos")
    source = signal.sosfiltfilt(sos, source).astype(np.float32)
    grid = icoCNN.icosahedral_grid_coordinates(R)
    grid = grid / np.linalg.norm(grid, axis=-1, keepdims=True)
    print("Known-angle 48 kHz map peaks (20 dB SNR):")
    for el in (0, 15, 30, 45, 60):
        scene = synthesize_scene(source, mic, 40, el, 20, np.random.default_rng(2), manifest)
        clean, _ = sim.simulate_array_signal_far_field_clean(
            source, mic, 40, el, sim.SAMPLE_RATE)
        noise = sim.generate_base_white_noise(clean.shape, np.random.default_rng(2))
        expected = sim.add_paired_white_noise_snr(clean, 20, noise)
        if not np.array_equal(scene, expected):
            raise AssertionError("Training and evaluation waveform generators differ")
        processed = preprocess_training_audio(scene.T, sim.SAMPLE_RATE)
        score = extract_features(processed, mic_xyz_m=mic)[0].mean(axis=0)
        score = np.where(grid[..., 2] >= -1e-8, score, -np.inf)
        predicted = grid[np.unravel_index(np.argmax(score), score.shape)]
        az_peak = np.rad2deg(np.arctan2(predicted[1], predicted[0]))
        el_peak = np.rad2deg(np.arcsin(predicted[2]))
        error = np.rad2deg(np.arccos(np.clip(predicted @ unit_vector(40, el), -1, 1)))
        print(f"  true az=40 el={el:2d} -> peak az={az_peak:5.1f} "
              f"el={el_peak:5.1f}; angular error={error:4.1f} deg")
        if el in (0, 30, 45, 60) and error > 10:
            raise AssertionError(f"Steering map failed at elevation {el} deg")
    model = UpperHemisphereIcoTempCNN()
    with torch.no_grad():
        output = model(torch.rand(1, 1, 11, 5, 4, 8))
    if output.shape != (1, 11, 3) or float(output[..., 2].min()) < -1e-7:
        raise AssertionError("Model returned an invalid or lower-hemisphere output")
    print("PASS: training/evaluation waveform equality, map geometry and upper output")


if __name__ == "__main__":
    main()
