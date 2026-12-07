from __future__ import annotations

import numpy as np
import scipy.signal as sps


def safe_div(a, b, eps=1e-12) -> float:
    return float(a / (b + eps))


def preemphasis(y, coeff=0.97):
    y = np.asarray(y, dtype=np.float32)
    if len(y) < 2:
        return y
    out = np.empty_like(y)
    out[0] = y[0]
    out[1:] = y[1:] - coeff * y[:-1]
    return out


def bandpass_filter(y, sr, lo, hi, order=4):
    y = np.asarray(y, dtype=np.float32)
    lo = max(0.0, float(lo))
    hi = min(sr / 2.0, float(hi))
    if lo <= 0.0 and hi >= sr / 2.0:
        return y.astype(np.float32)
    nyq = 0.5 * sr
    low = max(lo / nyq, 1e-6)
    high = min(hi / nyq, 0.999999)
    if high <= low:
        return y.astype(np.float32)
    sos = sps.butter(order, [low, high], btype="band", output="sos")
    return sps.sosfiltfilt(sos, y).astype(np.float32)


def decimate_for_bf(x, fs_in, fs_out):
    if fs_out >= fs_in:
        return x.astype(np.float32), float(fs_in)
    ratio = fs_in / fs_out
    q = int(round(ratio))
    if abs(ratio - q) > 1e-9 or q <= 1:
        y = sps.resample_poly(x, up=fs_out, down=fs_in, axis=1)
        return y.astype(np.float32), float(fs_out)
    y = sps.resample_poly(x, up=1, down=q, axis=1)
    return y.astype(np.float32), float(fs_in / q)


def band_energy_ratio(y, sr, band_lo=150.0, band_hi=2000.0, full_lo=80.0, full_hi=4000.0):
    y = np.asarray(y, dtype=np.float32)
    n = len(y)
    if n < 128:
        return 0.0
    win = np.hanning(n)
    p = np.abs(np.fft.rfft(y * win)) ** 2
    f = np.fft.rfftfreq(n, d=1.0 / sr)
    mask_band = (f >= band_lo) & (f <= band_hi)
    mask_full = (f >= full_lo) & (f <= full_hi)
    return safe_div(float(np.sum(p[mask_band])), float(np.sum(p[mask_full])))


def spectral_peakiness_db(y, sr):
    y = np.asarray(y, dtype=np.float32)
    if len(y) < 128:
        return 0.0
    mag = np.abs(np.fft.rfft(y * np.hanning(len(y)))) + 1e-12
    mag_db = 20.0 * np.log10(mag)
    return float(np.max(mag_db) - np.median(mag_db))


def window_to_librosa(win: str):
    w = win.lower().strip()
    if w in ("rect", "rectangular", "boxcar"):
        return np.ones
    if w in ("hamming", "hann", "blackman"):
        return w
    raise ValueError("window must be one of: hamming/hann/blackman/rect")


def wrap_deg180(x):
    return ((float(x) + 180.0) % 360.0) - 180.0


def clamp_el_deg(x):
    return float(np.clip(float(x), 0.0, 90.0))


def ang_diff_deg(a, b):
    return wrap_deg180(float(a) - float(b))


def circ_mean_deg(vals, weights=None):
    if len(vals) == 0:
        return 0.0
    vals = np.asarray(vals, dtype=np.float64)
    if weights is None:
        weights = np.ones(len(vals), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        n = min(len(vals), len(weights))
        if n <= 0:
            return 0.0
        vals = vals[-n:]
        weights = weights[-n:]
    vals_rad = np.deg2rad(vals)
    c = np.sum(weights * np.cos(vals_rad))
    s = np.sum(weights * np.sin(vals_rad))
    if abs(c) < 1e-12 and abs(s) < 1e-12:
        return wrap_deg180(float(vals[-1]))
    return wrap_deg180(np.rad2deg(np.arctan2(s, c)))


def weighted_mean_clamped(vals, weights=None, lo=0.0, hi=90.0):
    if len(vals) == 0:
        return 0.0
    vals = np.asarray(vals, dtype=np.float64)
    if weights is None:
        weights = np.ones(len(vals), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        n = min(len(vals), len(weights))
        if n <= 0:
            return float(np.clip(vals[-1], lo, hi))
        vals = vals[-n:]
        weights = weights[-n:]
    wsum = np.sum(weights)
    if wsum < 1e-12:
        return float(np.clip(vals[-1], lo, hi))
    return float(np.clip(np.sum(vals * weights) / wsum, lo, hi))


def display_angle_from_prev(cur_deg, prev_disp_deg=None, unwrap_enable=False):
    cur = wrap_deg180(cur_deg)
    if prev_disp_deg is None or not unwrap_enable:
        return cur
    candidates = [cur - 360.0, cur, cur + 360.0]
    return float(min(candidates, key=lambda x: abs(x - prev_disp_deg)))
