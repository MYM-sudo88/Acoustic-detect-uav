from __future__ import annotations

import json

import numpy as np
import librosa
import torch
import torch.nn as nn

from .utils import band_energy_ratio, preemphasis, spectral_peakiness_db, window_to_librosa


class CNN1DClassifier(nn.Module):
    def __init__(self, in_dim, channels=128, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_dim, channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(channels), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(channels), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels * 2), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        feat_dim = channels * 2
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, x, lengths):
        x = x.transpose(1, 2)
        feat = self.features(x)
        _, _, t = feat.shape
        mask = (torch.arange(t, device=feat.device)[None, :] < lengths[:, None]).float().unsqueeze(1)
        feat = feat * mask
        pooled = feat.sum(dim=2) / mask.sum(dim=2).clamp(min=1.0)
        return self.classifier(pooled).squeeze(-1)


def framing_lengths_for_cls(cfg, sr):
    win_length = max(int(round(cfg.cls_win_dur * sr)), 16)
    hop_length = max(int(round(cfg.cls_hop_ratio * win_length)), 1)
    return win_length, hop_length


def training_bandpass_filter(y, sr, lo, hi):
    """Match split_datasets.py bandpass_filter for classifier input."""
    lo = max(0.0, float(lo))
    hi = min(sr / 2.0, float(hi))
    if lo <= 0.0 and hi >= sr / 2.0:
        return np.asarray(y, dtype=np.float32)

    try:
        from scipy.signal import butter, filtfilt

        nyq = sr / 2.0
        low = max(lo / nyq, 1e-6)
        high = min(hi / nyq, 0.999999)
        if high <= low:
            return np.asarray(y, dtype=np.float32)
        b, a = butter(N=4, Wn=[low, high], btype="band")
        return filtfilt(b, a, y).astype(np.float32)
    except Exception:
        spectrum = np.fft.rfft(y)
        frequencies = np.fft.rfftfreq(len(y), d=1.0 / sr)
        spectrum[(frequencies < lo) | (frequencies > hi)] = 0
        return np.fft.irfft(spectrum, n=len(y)).astype(np.float32)


def power_to_db_per_sample(power_batch, top_db=80.0, amin=1e-10):
    """Match split_datasets.py's sample-independent MFCC dB conversion."""
    power_batch = np.asarray(power_batch)
    if power_batch.ndim != 3:
        raise ValueError(
            "power_to_db_per_sample expects [batch, frequency, time], "
            f"got {power_batch.shape}"
        )
    if amin <= 0:
        raise ValueError("amin must be greater than zero")
    if top_db < 0:
        raise ValueError("top_db must be non-negative")

    log_spec = 10.0 * np.log10(np.maximum(float(amin), power_batch))
    sample_peak = np.max(log_spec, axis=(-2, -1), keepdims=True)
    log_spec = np.maximum(log_spec, sample_peak - float(top_db))
    return np.asarray(log_spec, dtype=np.float32)


def mfcc_frames(cfg, y, sr):
    """Extract MFCC exactly as split_datasets.py's batched ALL pipeline."""
    win_length, hop_length = framing_lengths_for_cls(cfg, sr)
    n_fft = max(cfg.cls_n_fft, 1 << int(np.ceil(np.log2(win_length))))
    window = window_to_librosa(cfg.cls_window)
    spectrum = librosa.stft(
        y=np.asarray(y, dtype=np.float32),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=cfg.cls_center,
    )
    power = np.abs(spectrum) ** 2
    mel = librosa.feature.melspectrogram(
        S=power,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=cfg.cls_center,
        htk=True,
        power=2.0,
    )
    mel_db = power_to_db_per_sample(
        mel[None, ...],
        top_db=cfg.cls_mfcc_top_db,
        amin=cfg.cls_mfcc_amin,
    )[0]
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=cfg.cls_n_mfcc)
    return np.asarray(mfcc.T, dtype=np.float32)


class UAVClassifier:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d = np.load(cfg.npz_path, allow_pickle=True)
        self.mu_frame = d["mu_frame"].astype(np.float32)
        self.sd_frame = d["sd_frame"].astype(np.float32)
        self.sd_frame[self.sd_frame < 1e-9] = 1.0
        if "meta" in d.files:
            try:
                meta = json.loads(str(d["meta"].item()))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid NPZ metadata: {cfg.npz_path}") from exc
            feature_name = str(meta.get("feat", "")).upper()
            if feature_name != "MFCC":
                raise ValueError(
                    f"Realtime detector requires an MFCC NPZ, got "
                    f"feat={feature_name!r}: {cfg.npz_path}"
                )
        in_dim = int(self.mu_frame.shape[0])
        if in_dim != int(cfg.cls_n_mfcc):
            raise ValueError(
                f"MFCC dimension mismatch: NPZ={in_dim}, "
                f"config={cfg.cls_n_mfcc}"
            )
        self.model = CNN1DClassifier(
            in_dim=in_dim,
            channels=cfg.cnn_channels,
            dropout=cfg.cnn_dropout,
        ).to(self.device)
        state = torch.load(cfg.model_path, map_location=self.device)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def extract_feature(self, mono, sr):
        y = mono.astype(np.float32)
        if self.cfg.cls_use_bandpass:
            y = training_bandpass_filter(
                y,
                sr,
                self.cfg.cls_bp_lo,
                self.cfg.cls_bp_hi,
            )
        if self.cfg.cls_use_preemph:
            y = preemphasis(y, self.cfg.cls_preemph)
        f = mfcc_frames(self.cfg, y, sr)
        f = f[np.isfinite(f).all(axis=1)]
        if f.shape[0] < 3:
            return None
        if f.shape[1] != self.mu_frame.shape[0]:
            raise ValueError(f"feature dimension mismatch: F.shape={f.shape}, mu_frame.shape={self.mu_frame.shape}")
        return ((f - self.mu_frame) / self.sd_frame).astype(np.float32)

    @torch.no_grad()
    def predict_prob(self, mono, sr):
        fz = self.extract_feature(mono, sr)
        if fz is None:
            return 0.0, {"reason": "bad_feature"}
        x = torch.tensor(fz[None, :, :], dtype=torch.float32, device=self.device)
        lengths = torch.tensor([fz.shape[0]], dtype=torch.long, device=self.device)
        prob = torch.sigmoid(self.model(x, lengths)).item()
        return float(prob), {"n_frames": int(fz.shape[0])}


def build_startup_fixed_mask(cfg, rms_profiles):
    rms_profiles = np.asarray(rms_profiles, dtype=np.float64)
    rms_med = np.median(rms_profiles, axis=0)
    manual_mask = np.ones(cfg.num_channels, dtype=bool)
    for ch in cfg.manual_disabled_channels:
        if 0 <= ch < cfg.num_channels:
            manual_mask[ch] = False
    global_med = float(np.median(rms_med[manual_mask])) if np.any(manual_mask) else float(np.median(rms_med))
    global_med = global_med if global_med >= 1e-12 else 1.0
    low_th = cfg.startup_rms_low_ratio * global_med
    high_th = cfg.startup_rms_high_ratio * global_med
    fixed_mask = (rms_med >= low_th) & (rms_med <= high_th) & manual_mask
    if int(np.sum(fixed_mask)) < cfg.min_good_channels:
        order = np.argsort(rms_med)[::-1]
        fixed_mask[:] = False
        count = 0
        for idx in order:
            if not manual_mask[idx]:
                continue
            fixed_mask[idx] = True
            count += 1
            if count >= cfg.min_good_channels:
                break
    return fixed_mask, rms_med, global_med, low_th, high_th


def build_detection_channel_mask(cfg, fixed_good_mask=None):
    manual_mask = np.ones(cfg.num_channels, dtype=bool)
    for ch in cfg.manual_disabled_channels:
        if 0 <= ch < cfg.num_channels:
            manual_mask[ch] = False
    if fixed_good_mask is not None and cfg.startup_require_fixed_mask:
        mask = fixed_good_mask.copy() & manual_mask
    else:
        mask = manual_mask
    if int(np.sum(mask)) <= 0:
        mask = manual_mask
    return mask


def select_detection_channels(cfg, frame_32ch, ch_mask):
    use_channels = np.where(ch_mask)[0].tolist()
    if len(use_channels) <= cfg.max_det_channels or cfg.det_select_mode == "all":
        return use_channels
    x = frame_32ch.astype(np.float32, copy=False)
    x = x - np.mean(x, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
    cand = np.array(use_channels, dtype=int)
    return cand[np.argsort(rms[cand])[::-1][:cfg.max_det_channels]].tolist()


def preprocess_single_detection_channel(cfg, sig):
    # soundfile converts PCM16 training WAVs to approximately [-1, 1]. Apply
    # the equivalent scaling here and leave all other preprocessing to the
    # same bandpass/pre-emphasis pipeline used during dataset generation.
    y = np.asarray(sig, dtype=np.float32).copy() * cfg.cls_fixed_scale
    if cfg.det_use_rms_norm:
        rms = float(np.sqrt(np.mean(y * y) + 1e-12))
        if rms > 1e-8:
            gain = cfg.det_rms_target / rms
            gain = float(np.clip(gain, cfg.det_rms_gain_min, cfg.det_rms_gain_max))
            y = y * gain
    return y.astype(np.float32)


def detect_one_channel_with_cnn(cfg, classifier, sig, fs):
    y = preprocess_single_detection_channel(cfg, sig)
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    if rms < cfg.min_rms_for_det:
        return {"y_hat": -1, "prob": 0.0, "band_ratio": 0.0, "peakiness_db": 0.0, "rms": rms, "reason": "too_quiet"}
    band_ratio = band_energy_ratio(y, fs)
    peakiness_db = spectral_peakiness_db(y, fs)
    prob, _ = classifier.predict_prob(y, fs)
    ok = prob >= cfg.uav_classify_threshold and band_ratio >= cfg.band_ratio_threshold
    return {
        "y_hat": 1 if ok else -1,
        "prob": float(prob),
        "band_ratio": float(band_ratio),
        "peakiness_db": float(peakiness_db),
        "rms": float(rms),
        "reason": "ok" if ok else "gate_reject",
    }


def classify_window_with_fusion(cfg, frame_32ch, fs, classifier, fixed_good_mask=None):
    if classifier is None:
        return {
            "ok": False, "reason": "classifier_off", "prob": 0.0, "band_ratio": 0.0,
            "peakiness_db": 0.0, "rms": 0.0, "fusion_score": 0.0,
            "pos_channels": 0, "used_channels": 0, "det_mode": "fusion_off",
        }

    ch_mask = build_detection_channel_mask(cfg, fixed_good_mask=fixed_good_mask)
    use_channels = select_detection_channels(cfg, frame_32ch, ch_mask)
    if len(use_channels) <= 0:
        return {
            "ok": False, "reason": "no_det_channel", "prob": 0.0, "band_ratio": 0.0,
            "peakiness_db": 0.0, "rms": 0.0, "fusion_score": 0.0,
            "pos_channels": 0, "used_channels": 0, "det_mode": "channel_fusion",
        }

    rows = []
    for ch in use_channels:
        det = detect_one_channel_with_cnn(cfg, classifier, frame_32ch[ch], fs)
        rows.append(
            {
                "ch": int(ch),
                "prob": float(det["prob"]),
                "band": float(det["band_ratio"]),
                "peak": float(det["peakiness_db"]),
                "rms": float(det["rms"]),
                "y_hat": int(det["y_hat"]),
            }
        )

    pos_channels = sum(1 for r in rows if r["y_hat"] == 1)
    mean_peak = float(np.mean([r["peak"] for r in rows]))
    mean_rms = float(np.mean([r["rms"] for r in rows]))
    top_rows = sorted(rows, key=lambda x: x["prob"], reverse=True)[:min(cfg.det_unweighted_topk, len(rows))]
    topk_mean_prob = float(np.mean([r["prob"] for r in top_rows])) if top_rows else 0.0
    topk_mean_band = float(np.mean([r["band"] for r in top_rows])) if top_rows else 0.0

    ok = (
        pos_channels >= cfg.det_min_pos_channels
        and topk_mean_prob >= cfg.det_min_topk_mean_prob
        and topk_mean_band >= cfg.det_min_topk_mean_band
        and mean_rms >= cfg.min_rms_for_det
    )

    if cfg.debug_det_channel_details:
        dbg = " | ".join(
            f'ch{r["ch"]}:p={r["prob"]:.2f},b={r["band"]:.2f},pk={r["peak"]:.1f},r={r["rms"]:.4f},y={r["y_hat"]}'
            for r in sorted(rows, key=lambda x: x["prob"], reverse=True)
        )
        print(f"[DET-CH] use_channels={use_channels} | {dbg}", flush=True)

    return {
        "ok": bool(ok),
        "reason": "ok" if ok else "gate_reject",
        "prob": topk_mean_prob,
        "band_ratio": topk_mean_band,
        "peakiness_db": mean_peak,
        "rms": mean_rms,
        "fusion_score": float(pos_channels),
        "pos_channels": int(pos_channels),
        "used_channels": int(len(use_channels)),
        "det_mode": "channel_fusion_unweighted",
    }
