"""32-channel icoDOA adaptation using the authors' IcoTempCNN and icoCNN layers.

The published input is an SRP-PHAT icosahedral map sequence. This adapter uses
all 32 microphones and all 496 unique pairs. The directions and output head
are unit normalized, and the output is restricted to the physical upper
hemisphere; this changes the reference implementation's coarse-grid behavior.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy import signal

import icoCNN
from acousticTrackingModels import IcoTempCNN

FS = 16000
WIN = 2048
HOP = 1024
R = 2
C = 32
PROFILE_32CH = "ico_r2_32ch_496pairs_unit_upper_48k_balanced_v4"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "results" / "best.pt"
CHANNELS = np.arange(32, dtype=np.int64)
PAIRS = np.asarray([(i, j) for i in range(32) for j in range(i + 1, 32)], dtype=np.int64)


class UpperHemisphereIcoTempCNN(IcoTempCNN):
    """IcoTempCNN with a unit-vector, upper-hemisphere directional head.

    The array is planar, so its delays cannot distinguish mirrored elevations.
    The comparison task defines elevation on [0, 90] degrees. Enforcing that
    domain in the model avoids a negative prediction being clipped afterward.
    """

    def __init__(self, r=R, channels=C):
        super().__init__(r, channels)
        grid = icoCNN.icosahedral_grid_coordinates(1).astype(np.float32)
        grid /= np.linalg.norm(grid, axis=-1, keepdims=True)
        self.register_buffer("upper_directions", torch.from_numpy(grid.reshape(-1, 3)),
                             persistent=False)
        self.register_buffer("upper_mask", torch.from_numpy(grid[..., 2].reshape(-1) >= -1e-7),
                             persistent=False)

    def forward(self, x):
        logits = self.clean_vertices(self.apply_cnn(x)).flatten(-3)
        logits = logits.masked_fill(~self.upper_mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        return weights @ self.upper_directions


def profile_spec(profile=PROFILE_32CH):
    if profile != PROFILE_32CH:
        raise ValueError(f"Incompatible icoDOA profile {profile!r}; retrain with the v4 adapter")
    return CHANNELS, PAIRS


def preprocess_training_audio(x_samples_channels, fs_in):
    """Common 16 kHz icoDOA front end for both training and evaluation."""
    x = np.asarray(x_samples_channels, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 32:
        raise ValueError("Expected [samples, 32 channels]")
    x = x - x.mean(axis=0, keepdims=True)
    if fs_in != FS:
        import math
        factor = math.gcd(int(fs_in), FS)
        x = signal.resample_poly(x, FS // factor, int(fs_in) // factor, axis=0).astype(np.float32)
    sos = signal.butter(4, [500, 1949], btype="bandpass", fs=FS, output="sos")
    x = signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)
    x /= np.sqrt(np.mean(x * x, axis=0, keepdims=True) + 1e-6)
    return x.T


@lru_cache(maxsize=2)
def _map_lag_index(mic_bytes: bytes, r: int):
    mic = np.frombuffer(mic_bytes, dtype=np.float64).reshape(32, 3)
    grid = icoCNN.icosahedral_grid_coordinates(r)
    direction = grid.reshape(-1, 3)
    direction = direction / np.linalg.norm(direction, axis=1, keepdims=True)
    # Same sign as SRP_grid_map: tau_ij=(r_j-r_i) dot u / c.
    lag = np.rint((mic[PAIRS[:, 1]] - mic[PAIRS[:, 0]]) @ direction.T * FS / 343.0)
    return np.mod(lag.astype(np.int32), WIN), grid.shape[:-1]


def extract_features(x_proc, *, channels_already_selected=False,
                     profile=PROFILE_32CH, mic_xyz_m=None):
    """Return [1, frames, 5, 2**r, 2**(r+1)] icosahedral SRP maps."""
    profile_spec(profile)
    x = np.asarray(x_proc, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 32:
        raise ValueError("icoDOA requires the original 32-channel ordering")
    if mic_xyz_m is None:
        from ico_doa_synthetic_5_11 import load_manifest, microphone_positions
        manifest = load_manifest(Path(__file__).resolve().parent / "ico_doa_synthetic_5_11_manifest.json")
        mic_xyz_m = microphone_positions(manifest)
    mic = np.ascontiguousarray(mic_xyz_m, dtype=np.float64)
    if mic.shape != (32, 3):
        raise ValueError("Expected 32-by-3 microphone positions")
    if x.shape[1] < WIN:
        raise ValueError("Audio segment shorter than SRP window")
    lag_idx, grid_shape = _map_lag_index(mic.tobytes(), R)
    windows = np.lib.stride_tricks.sliding_window_view(x, WIN, axis=1)[:, ::HOP]
    spec = np.fft.rfft(windows * np.hanning(WIN)[None, None, :], axis=-1)
    spec /= np.maximum(np.abs(spec), 1e-12)
    n_frames = spec.shape[1]
    maps = np.full((n_frames, lag_idx.shape[1]), 32.0, dtype=np.float32)
    for start in range(0, len(PAIRS), 32):
        pair = PAIRS[start:start + 32]
        cross = spec[pair[:, 0]] * np.conj(spec[pair[:, 1]])
        gcc = np.fft.irfft(cross, n=WIN, axis=-1).astype(np.float32)
        # Original SRP sums both pair orders plus all 32 self-pairs.
        sampled = gcc[np.arange(len(pair))[:, None, None],
                      np.arange(n_frames)[None, :, None],
                      lag_idx[start:start + len(pair), None, :]]
        maps += 2 * sampled.sum(axis=0)
    maps /= 32 * 32
    maps /= np.maximum(maps.max(axis=1, keepdims=True), 1e-12)
    return maps.reshape((1, n_frames) + grid_shape).astype(np.float32)


@lru_cache(maxsize=8)
def checkpoint_profile(checkpoint):
    saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    return saved["feature_profile"]


def load_runtime(checkpoint=DEFAULT_CHECKPOINT, device=None):
    saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    profile_spec(saved["feature_profile"])
    if saved["win"] != WIN or saved["hop"] != HOP or saved["r"] != R:
        raise ValueError("Checkpoint feature settings differ from this adapter")
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = UpperHemisphereIcoTempCNN(R, C).to(target)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return {"model": model, "device": target, "feature_profile": saved["feature_profile"]}


@torch.no_grad()
def localize(features, mic_xyz_m, runtime):
    x = torch.as_tensor(np.asarray(features, dtype=np.float32)[None], device=runtime["device"])
    pred = runtime["model"](x)[0, -3:].mean(dim=0).cpu().numpy().astype(np.float64)
    norm = np.linalg.norm(pred)
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("icoDOA returned an invalid vector")
    pred /= norm
    az = np.degrees(np.arctan2(pred[1], pred[0]))
    el = np.degrees(np.arcsin(np.clip(pred[2], -1.0, 1.0)))
    return float(az), float(el)
