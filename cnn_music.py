import time
import threading
from collections import deque
from pathlib import Path
import csv
import traceback
from datetime import datetime

import numpy as np
import scipy.signal as sps
import librosa
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import ftd2xx
from ftd2xx import defines


# =========================================================
# 用户配置
# =========================================================
SERIAL_NUMBER = b"FTADJN4O"

NUM_CHANNELS = 32
NUM_SPOKES = 8
MICS_PER_SPOKE = 4
SAMPLE_RATE = 48000
SOUND_SPEED = 343.0
CLS_FIXED_SCALE = 1.0 / 32768.0

CHUNK = 65536
LATENCY_MS = 2
BUFFER_SECONDS = 8.0

# ===== 阵列几何 =====
SPOKE_RADII_M = [0.142914, 0.285819, 0.371985, 0.459226]

# 按单个辐条实测结果：
# 由内到外物理顺序不是 [0,1,2,3]，而是 [1,0,3,2]
CHANNEL_MAP = [
    1, 0, 3, 2,
    5, 4, 7, 6,
    9, 8, 11, 10,
    13, 12, 15, 14,
    17, 16, 19, 18,
    21, 20, 23, 22,
    25, 24, 27, 26,
    29, 28, 31, 30
]

MAX_LOC_CHANNELS = 16

CNN_CHANNELS = 128
CNN_DROPOUT = 0.3

MAX_DET_CHANNELS = 8
DET_SELECT_MODE = "rms_topk"   # 可选: "all", "rms_topk"
DET_STEP_SEC_WHEN_CONFIRMED = 0.8

# ===== 定位通道权重 =====
LOC_USE_PAIR_WEIGHT = True
LOC_PAIR_WEIGHT_MODE = "rms_geom"   # 可选: "uniform", "rms_mean", "rms_geom"
LOC_PAIR_WEIGHT_EPS = 1e-6

# ===== 阵列标定层 =====
ARRAY_ROTATION_OFFSET_DEG = 0.0
ARRAY_CLOCKWISE = False
STEERING_DELAY_SIGN = -1.0

AZ_FLIP_SIGN = False
AZ_OFFSET_DEG = 0.0
EL_FLIP_SIGN = False
EL_OFFSET_DEG = 0.0

CHANNEL_DELAY_SAMPLES = [0.0] * NUM_CHANNELS

# ===== 手动禁用通道 =====
MANUAL_DISABLED_CHANNELS = []

# ===== 启动稳定化 =====
STARTUP_WARMUP_SEC = 3.0
STARTUP_PROFILE_STEP_SEC = 0.25
STARTUP_MIN_PROFILE_COUNT = 6
STARTUP_RMS_HIGH_RATIO = 8.0
STARTUP_RMS_LOW_RATIO = 0.20
STARTUP_REQUIRE_FIXED_MASK = True
STARTUP_RESET_TRACK_AFTER_PROFILE = True

# ===== 运行节奏 =====
PROCESS_INTERVAL_SEC = 0.01
DET_PRINT_INTERVAL_SEC = 0.5
LOC_PRINT_INTERVAL_SEC = 0.25

# ===== 滚动无人机检测 =====
DET_WIN_SEC = 0.8
DET_STEP_SEC = 0.3
DET_HISTORY_LEN = 8
DET_POSITIVE_NEED = 4
DET_HANGOVER_SEC = 0.5

UAV_CLASSIFY_THRESHOLD = 0.45
BAND_RATIO_THRESHOLD = 0.20
MIN_RMS_FOR_DET = 5e-4

# ===== 检测融合阈值 =====
DET_MIN_POS_CHANNELS = 6
DET_MIN_MEAN_PROB = 0.35
DET_MIN_MEAN_BAND_RATIO = 0.18
DET_FUSION_SCORE_TH = 12.0

# ===== 实时定位参数 =====
LOC_WIN_SEC = 0.6
LOC_STEP_SEC = 0.2

# ===== 定位频带 =====
BF_LOW_HZ = 700.0
BF_HIGH_HZ = 2500.0
BF_FILTER_ORDER = 4

# ===== 降采样加速 =====
BF_PROC_FS = 8000
BF_SCORE_WIN_MS = 60.0

ENABLE_CHANNEL_NORMALIZE = True
CHANNEL_NORM_EPS = 1e-6

# ===== MUSIC 参数（新增，尽量不动原有参数）=====
MUSIC_NUM_SOURCES = 1
MUSIC_NFFT = 512
MUSIC_HOP = 128
MUSIC_DIAG_EPS = 1e-6
MUSIC_MAX_FREQ_BINS = 48

# ===== 全圆粗扫 =====
AZ_SCAN_COARSE_START = -180.0
AZ_SCAN_COARSE_END = 180.0
AZ_SCAN_COARSE_STEP = 20.0

EL_SCAN_COARSE_START = 0.0
EL_SCAN_COARSE_END = 90.0
EL_SCAN_COARSE_STEP = 20.0

# ===== 局部细扫 =====
AZ_REFINE_HALF_RANGE = 6.0
EL_REFINE_HALF_RANGE = 4.0
AZ_SCAN_FINE_STEP = 2.0
EL_SCAN_FINE_STEP = 2.0

# ===== 跟踪搜索 =====
TRACK_ENABLE = True
TRACK_HALF_RANGE_AZ = 8.0
TRACK_HALF_RANGE_EL = 4.0
TRACK_STEP_AZ = 1.0
TRACK_STEP_EL = 1.0
TRACK_LOST_TIMEOUT_SEC = 1.5

# ===== 半空间锁定 =====
HEMISPHERE_LOCK_ENABLE = True
HEMISPHERE_LOCK_HALF_RANGE_AZ = 60.0
HEMISPHERE_LOCK_STEP_AZ = 6.0
HEMISPHERE_LOCK_FORCE_GLOBAL_AFTER_REJECTS = 2

# ===== 候选连续性联合评分 =====
CANDIDATE_AZ_PENALTY = 0.0015
CANDIDATE_EL_PENALTY = 0.0040

# ===== 置信度门限（保持原值）=====
BF_SCORE_MIN = 0.07
BF_PEAK_RATIO_MIN = 1.015
BF_PEAK_MARGIN_MIN = 0.015

TRACK_REACQUIRE_RATIO = 1.020
TRACK_REACQUIRE_MARGIN = 0.015

GLOBAL_COARSE_TOPK = 1
GLOBAL_COARSE_MIN_SEP_AZ_DEG = 28.0
GLOBAL_COARSE_MIN_SEP_EL_DEG = 12.0

AZ_SMOOTH_HISTORY = 7
EL_SMOOTH_HISTORY = 7

# ===== 结果接收门控 =====
LOC_ACCEPT_PEAK_RATIO = 1.010
LOC_ACCEPT_PEAK_MARGIN = 0.010
LOC_ACCEPT_SCORE = 0.12

AZ_JUMP_REJECT_DEG = 45.0
AZ_JUMP_REJECT_HIGHCONF_DEG = 70.0
EL_JUMP_REJECT_DEG = 20.0
EL_JUMP_REJECT_HIGHCONF_DEG = 30.0

TRACK_HOLD_LAST_GOOD = True

# ===== 打印/保存策略 =====
DET_PRINT_REJECT_LOC = True
CSV_SAVE_ONLY_CONFIDENT_LOC = False

# ===== 显示层 unwrap =====
DISPLAY_UNWRAP_ENABLE = True

PRINT_STREAM_STAT = True
PRINT_STARTUP_PROFILE = True

MODEL_PATH = r"..\CNN_Models_4_16\mfcc_dmfcc_gfcc_dgfcc_filelevel.pt"
NPZ_PATH = r"..\outputs_4_14_3\mfcc+dmfcc+gfcc+dgfcc_2.npz"

FUSION_WEIGHT_NPZ = r"fusion_stats_out_cnn_gfcc\channel_fusion_weights.npz"
DET_USE_CHANNEL_FUSION = True
DET_REQUIRE_FUSION_FILE = True

CLS_USE_BANDPASS = True
CLS_BP_LO = 80.0
CLS_BP_HI = 2500.0
CLS_USE_PREEMPH = True
CLS_PREEMPH = 0.97

CLS_WIN_DUR = 0.032
CLS_HOP_RATIO = 0.5
CLS_WINDOW = "hamming"
CLS_N_FFT = 4096
CLS_CENTER = False

CLS_BAD_CH_RMS_RATIO = 6.0
CLS_TOPK = 8

LOC_BAD_CH_RMS_RATIO = 4.0
MIN_GOOD_CHANNELS = 8

SYNC = b"\x55\xAA\x5A\xA5"
HEADER_BYTES = 6
PAYLOAD_BYTES = 64
FRAME_BYTES = HEADER_BYTES + PAYLOAD_BYTES

CSV_SAVE_PATH = "./save_traj_results/cnn_music_optimized_4_18_1.csv"
CSV_SAVE_ONLY_WHEN_DET_CONFIRMED = True

CSV_APPEND_TIMESTAMP_TO_NAME = False


# =========================================================
# FTDI 打开
# =========================================================
def open_ftdi():
    devs = ftd2xx.listDevices(flags=defines.OPEN_BY_SERIAL_NUMBER)
    print("FTDI devices:", devs, flush=True)

    serial_num = SERIAL_NUMBER
    if serial_num is None:
        for d in devs or []:
            if d:
                serial_num = d
                break

    if serial_num is None:
        raise RuntimeError("没有有效 FTDI 序列号")

    print("Opening FTDI by serial:", serial_num, flush=True)
    dev = ftd2xx.openEx(serial_num, defines.OPEN_BY_SERIAL_NUMBER)

    dev.setBitMode(0x00, 0x00)
    time.sleep(0.05)

    dev.setBitMode(0xFF, 0x40)
    time.sleep(0.05)

    try:
        dev.purge()
    except Exception:
        pass

    dev.setTimeouts(200, 200)
    dev.setLatencyTimer(LATENCY_MS)
    dev.setUSBParameters(65536, 65536)
    return dev


# =========================================================
# 基础工具
# =========================================================
def safe_div(a, b, eps=1e-12):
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

    b, a = sps.butter(order, [low, high], btype="band")
    return sps.filtfilt(b, a, y).astype(np.float32)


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
    Y = np.fft.rfft(y * win)
    P = np.abs(Y) ** 2
    f = np.fft.rfftfreq(n, d=1.0 / sr)

    mask_band = (f >= band_lo) & (f <= band_hi)
    mask_full = (f >= full_lo) & (f <= full_hi)

    e_band = float(np.sum(P[mask_band]))
    e_full = float(np.sum(P[mask_full]))
    return safe_div(e_band, e_full)


def spectral_peakiness_db(y, sr):
    y = np.asarray(y, dtype=np.float32)
    n = len(y)
    if n < 128:
        return 0.0
    Y = np.fft.rfft(y * np.hanning(n))
    mag = np.abs(Y) + 1e-12
    mag_db = 20.0 * np.log10(mag)
    peak = float(np.max(mag_db))
    med = float(np.median(mag_db))
    return peak - med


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

    v = float(np.sum(vals * weights) / wsum)
    return float(np.clip(v, lo, hi))


def correct_azimuth(az_raw):
    az = float(az_raw)
    if AZ_FLIP_SIGN:
        az = -az
    az = az + AZ_OFFSET_DEG
    return wrap_deg180(az)


def correct_elevation(el_raw):
    el = float(el_raw)
    if EL_FLIP_SIGN:
        el = -el
    el = el + EL_OFFSET_DEG
    return clamp_el_deg(el)


def unwrap_angle_near_prev(cur_deg, prev_deg):
    cands = [cur_deg - 360.0, cur_deg, cur_deg + 360.0]
    return min(cands, key=lambda x: abs(x - prev_deg))


def display_angle_from_prev(cur_deg, prev_disp_deg=None):
    cur = wrap_deg180(cur_deg)
    if (prev_disp_deg is None) or (not DISPLAY_UNWRAP_ENABLE):
        return cur
    unwrapped = unwrap_angle_near_prev(cur, prev_disp_deg)
    return float(unwrapped)


def is_loc_result_acceptable(bf, az_new, el_new, az_prev=None, el_prev=None):
    peak_ratio = float(bf.get("peak_ratio", 0.0))
    peak_margin = float(bf.get("peak_margin", 0.0))
    best_score = float(bf.get("best_score", 0.0))

    conf_ok = (
        best_score >= LOC_ACCEPT_SCORE and
        peak_ratio >= LOC_ACCEPT_PEAK_RATIO and
        peak_margin >= LOC_ACCEPT_PEAK_MARGIN
    )
    if not conf_ok:
        return False, "low_conf"

    if az_prev is None or el_prev is None:
        return True, "ok_first"

    az_jump = abs(ang_diff_deg(az_new, az_prev))
    el_jump = abs(float(el_new) - float(el_prev))

    high_conf = (peak_ratio >= 1.04 and peak_margin >= 0.020)

    az_lim = AZ_JUMP_REJECT_HIGHCONF_DEG if high_conf else AZ_JUMP_REJECT_DEG
    el_lim = EL_JUMP_REJECT_HIGHCONF_DEG if high_conf else EL_JUMP_REJECT_DEG

    if az_jump > az_lim:
        return False, f"az_jump={az_jump:.1f}"
    if el_jump > el_lim:
        return False, f"el_jump={el_jump:.1f}"

    return True, "ok"


def candidate_total_score(c, prev_az=None, prev_el=None):
    s = float(c["best_score"])

    if prev_az is not None:
        az_jump = abs(ang_diff_deg(c["az_refined"], prev_az))
        s -= CANDIDATE_AZ_PENALTY * az_jump

    if prev_el is not None:
        el_jump = abs(float(c["el_refined"]) - float(prev_el))
        s -= CANDIDATE_EL_PENALTY * el_jump

    return s


# =========================================================
# 环形缓冲
# =========================================================
class RingBuffer2D:
    def __init__(self, channels, max_samples):
        self.channels = channels
        self.max_samples = int(max_samples)
        self.buf = np.zeros((channels, self.max_samples), dtype=np.float32)
        self.write_pos = 0
        self.valid = 0
        self.lock = threading.Lock()

    def push(self, x):
        if x.ndim != 2 or x.shape[0] != self.channels:
            raise ValueError("RingBuffer2D.push shape error")

        n = x.shape[1]
        with self.lock:
            if n >= self.max_samples:
                x = x[:, -self.max_samples:]
                n = x.shape[1]

            end = self.write_pos + n
            if end <= self.max_samples:
                self.buf[:, self.write_pos:end] = x
            else:
                first = self.max_samples - self.write_pos
                self.buf[:, self.write_pos:] = x[:, :first]
                self.buf[:, :end - self.max_samples] = x[:, first:]

            self.write_pos = (self.write_pos + n) % self.max_samples
            self.valid = min(self.max_samples, self.valid + n)

    def latest(self, n):
        n = int(n)
        with self.lock:
            n = min(n, self.valid)
            if n <= 0:
                return np.zeros((self.channels, 0), dtype=np.float32)

            start = (self.write_pos - n) % self.max_samples
            if start < self.write_pos:
                return self.buf[:, start:self.write_pos].copy()
            else:
                return np.concatenate([self.buf[:, start:], self.buf[:, :self.write_pos]], axis=1).copy()

    def available(self):
        with self.lock:
            return int(self.valid)


# =========================================================
# FPGA 帧解析
# =========================================================
class Framed32Parser:
    def __init__(self):
        self.buf = bytearray()
        self.total_frames = 0
        self.bad_jumps = 0
        self.last_counter = None

    def feed(self, raw: bytes):
        if raw:
            self.buf.extend(raw)

    def parse_available(self):
        frames = []
        search_pos = 0

        while True:
            i = self.buf.find(SYNC, search_pos)
            if i < 0:
                keep = min(len(self.buf), len(SYNC) - 1)
                self.buf = bytearray(self.buf[-keep:]) if keep > 0 else bytearray()
                break

            if i + FRAME_BYTES > len(self.buf):
                self.buf = bytearray(self.buf[i:])
                break

            frame = self.buf[i:i + FRAME_BYTES]
            cnt = frame[4] | (frame[5] << 8)
            payload = frame[6:6 + PAYLOAD_BYTES]

            if len(payload) == PAYLOAD_BYTES:
                arr = np.frombuffer(payload, dtype="<i2").astype(np.float32)
                if len(arr) == NUM_CHANNELS:
                    frames.append(arr)

                if self.last_counter is not None:
                    d = (cnt - self.last_counter) & 0xFFFF
                    if d != 1:
                        self.bad_jumps += 1
                self.last_counter = cnt
                self.total_frames += 1
                search_pos = i + FRAME_BYTES
            else:
                self.buf = bytearray(self.buf[i:])
                break

        if not frames:
            return np.zeros((NUM_CHANNELS, 0), dtype=np.float32)

        x = np.stack(frames, axis=0).T
        return x


# =========================================================
# 阵列几何
# =========================================================
def build_mic_positions_xyz():
    pos = []
    rot = np.deg2rad(ARRAY_ROTATION_OFFSET_DEG)

    for spoke_idx in range(NUM_SPOKES):
        if ARRAY_CLOCKWISE:
            ang = rot - 2.0 * np.pi * spoke_idx / NUM_SPOKES
        else:
            ang = rot + 2.0 * np.pi * spoke_idx / NUM_SPOKES

        c = np.cos(ang)
        s = np.sin(ang)
        for r in SPOKE_RADII_M:
            pos.append([r * c, r * s, 0.0])

    pos = np.asarray(pos, dtype=np.float64)
    pos_mapped = np.zeros_like(pos)
    for raw_ch, logical_ch in enumerate(CHANNEL_MAP):
        pos_mapped[raw_ch] = pos[logical_ch]
    return pos_mapped


# =========================================================
# 分类网络
# =========================================================
class CNN1DClassifier(nn.Module):
    def __init__(self, in_dim, channels=128, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_dim, channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Conv1d(channels, channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        feat_dim = channels * 2
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 1)
        )

    def forward(self, x, lengths):
        # x: [B, T, D]
        x = x.transpose(1, 2)  # [B, D, T]
        feat = self.features(x)

        B, C, T = feat.shape
        mask = (torch.arange(T, device=feat.device)[None, :] < lengths[:, None]).float()
        mask = mask.unsqueeze(1)

        feat = feat * mask
        denom = mask.sum(dim=2).clamp(min=1.0)
        pooled = feat.sum(dim=2) / denom

        logits = self.classifier(pooled).squeeze(-1)
        return logits

def framing_lengths_for_cls(sr):
    win_length = int(round(CLS_WIN_DUR * sr))
    win_length = max(win_length, 16)
    hop_length = int(round(CLS_HOP_RATIO * win_length))
    hop_length = max(hop_length, 1)
    return win_length, hop_length


def mfcc_frames(y, sr, n_mfcc=13):
    win_length, hop_length = framing_lengths_for_cls(sr)
    n_fft = max(CLS_N_FFT, 1 << int(np.ceil(np.log2(win_length))))
    window = window_to_librosa(CLS_WINDOW)
    M = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc,
        n_fft=n_fft, hop_length=hop_length, win_length=win_length,
        window=window, center=CLS_CENTER, htk=True
    )
    return M.T.astype(np.float32)


def delta_first_order(X, width=9):
    T = X.shape[0]
    if T < 3:
        return np.zeros_like(X, dtype=np.float32)
    w = int(width)
    if w % 2 == 0:
        w += 1
    w = max(3, min(w, T if T % 2 == 1 else T - 1))
    dX = librosa.feature.delta(X.T, order=1, width=w, mode="nearest").T
    return dX.astype(np.float32)


def hz_to_erb(f_hz):
    return 21.4 * np.log10(4.37e-3 * f_hz + 1.0)


def erb_to_hz(erb):
    return (10 ** (erb / 21.4) - 1.0) / 4.37e-3


def erb_filterbank(sr, n_fft, n_filters=40, fmin=50.0, fmax=4000.0):
    n_freq_bins = n_fft // 2 + 1
    freqs = np.linspace(0, sr / 2, n_freq_bins)

    fmin = max(0.0, fmin)
    fmax = min(sr / 2, fmax)
    erb_min = hz_to_erb(np.array([fmin]))[0]
    erb_max = hz_to_erb(np.array([fmax]))[0]
    erb_pts = np.linspace(erb_min, erb_max, n_filters + 2)
    hz_pts = erb_to_hz(erb_pts)

    fb = np.zeros((n_filters, n_freq_bins), dtype=np.float32)
    for m in range(n_filters):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        left_slope = (freqs - f_left) / (f_center - f_left + 1e-12)
        right_slope = (f_right - freqs) / (f_right - f_center + 1e-12)
        w = np.maximum(0.0, np.minimum(left_slope, right_slope))
        fb[m, :] = w.astype(np.float32)

    fb /= (fb.sum(axis=1, keepdims=True) + 1e-12)
    return fb


def gfcc_erb_frames(y, sr, n_gfcc=13, n_erb_filters=40, fmin=50.0, fmax=4000.0):
    from scipy.fft import dct

    win_length, hop_length = framing_lengths_for_cls(sr)
    n_fft = max(CLS_N_FFT, 1 << int(np.ceil(np.log2(win_length))))
    window = window_to_librosa(CLS_WINDOW)

    S = np.abs(librosa.stft(
        y=y, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
        window=window, center=CLS_CENTER
    )) ** 2

    fb = erb_filterbank(sr, n_fft, n_erb_filters, fmin, fmax)
    E = fb @ S
    E = np.maximum(E, 1e-10)
    logE = np.log(E).T

    from scipy.fft import dct
    C = dct(logE, type=2, axis=1, norm="ortho")[:, :n_gfcc].astype(np.float32)
    return C


class UAVClassifier:
    def __init__(self, model_path, npz_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        d = np.load(npz_path, allow_pickle=True)
        self.mu_frame = d["mu_frame"].astype(np.float32)
        self.sd_frame = d["sd_frame"].astype(np.float32)
        self.sd_frame[self.sd_frame < 1e-9] = 1.0
        in_dim = int(self.mu_frame.shape[0])

        self.model = CNN1DClassifier(
            in_dim=in_dim,
            channels=CNN_CHANNELS,
            dropout=CNN_DROPOUT
        ).to(self.device)

        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def extract_feature(self, mono, sr):
        y = mono.astype(np.float32)

        if CLS_USE_BANDPASS:
            y = bandpass_filter(y, sr, CLS_BP_LO, CLS_BP_HI, order=BF_FILTER_ORDER)
        if CLS_USE_PREEMPH:
            y = preemphasis(y, CLS_PREEMPH)

        X = mfcc_frames(y, sr, n_mfcc=13)
        dX = delta_first_order(X, width=9)
        G = gfcc_erb_frames(y, sr, n_gfcc=13, n_erb_filters=40, fmin=50.0, fmax=4000.0)
        dG = delta_first_order(G, width=9)
        T = min(X.shape[0], dX.shape[0], G.shape[0], dG.shape[0])
        F = np.concatenate([X[:T], dX[:T], G[:T], dG[:T]], axis=1).astype(np.float32)

        ok = np.isfinite(F).all(axis=1)
        F = F[ok]
        if F.shape[0] < 3:
            return None

        Fz = ((F - self.mu_frame) / self.sd_frame).astype(np.float32)
        return Fz

    @torch.no_grad()
    def predict_prob(self, mono, sr):
        Fz = self.extract_feature(mono, sr)
        if Fz is None:
            return 0.0, {"reason": "bad_feature"}

        x = torch.tensor(Fz[None, :, :], dtype=torch.float32, device=self.device)
        lengths = torch.tensor([Fz.shape[0]], dtype=torch.long, device=self.device)
        logit = self.model(x, lengths)
        prob = torch.sigmoid(logit).item()
        return float(prob), {"n_frames": int(Fz.shape[0])}


# =========================================================
# 预处理
# =========================================================
def build_classification_mono(frame_32ch, fs):
    x = frame_32ch.astype(np.float32, copy=True)
    x = x - np.mean(x, axis=1, keepdims=True)

    rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
    med = np.median(rms) + 1e-12

    good = rms <= (CLS_BAD_CH_RMS_RATIO * med)
    if np.sum(good) < 2:
        good = np.ones_like(good, dtype=bool)

    xg = x[good]
    rg = rms[good]

    order = np.argsort(rg)[::-1]
    k = min(CLS_TOPK, len(order))
    sel = order[:k]
    xg = xg[sel]

    xg = xg / (np.sqrt(np.mean(xg * xg, axis=1, keepdims=True) + 1e-12))
    mono = np.mean(xg, axis=0).astype(np.float32)
    mono = mono * CLS_FIXED_SCALE
    return mono


def load_fusion_weights(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    return {
        "P_detect": np.asarray(d["P_detect"], dtype=np.float64),
        "F_false_alarm": np.asarray(d["F_false_alarm"], dtype=np.float64),
        "w_if_y_eq_1": np.asarray(d["w_if_y_eq_1"], dtype=np.float64),
        "w_if_y_eq_minus_1": np.asarray(d["w_if_y_eq_minus_1"], dtype=np.float64),
    }


def build_detection_channel_mask(fixed_good_mask=None):
    manual_mask = np.ones(NUM_CHANNELS, dtype=bool)
    for ch in MANUAL_DISABLED_CHANNELS:
        if 0 <= ch < NUM_CHANNELS:
            manual_mask[ch] = False

    if fixed_good_mask is not None and STARTUP_REQUIRE_FIXED_MASK:
        mask = fixed_good_mask.copy() & manual_mask
    else:
        mask = manual_mask

    if int(np.sum(mask)) <= 0:
        mask = manual_mask
    return mask


def select_detection_channels(frame_32ch, fs, ch_mask, max_det_channels):
    use_channels = np.where(ch_mask)[0].tolist()
    if len(use_channels) <= max_det_channels:
        return use_channels

    if DET_SELECT_MODE == "all":
        return use_channels

    x = frame_32ch.astype(np.float32, copy=False)
    x = x - np.mean(x, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)

    cand = np.array(use_channels, dtype=int)
    cand_rms = rms[cand]
    order = np.argsort(cand_rms)[::-1]
    sel = cand[order[:max_det_channels]]

    return sel.tolist()


def preprocess_single_detection_channel(sig, fs):
    y = np.asarray(sig, dtype=np.float32).copy()
    y = y - np.mean(y)
    y = y * CLS_FIXED_SCALE
    return y.astype(np.float32)


def detect_one_channel_with_cnn(classifier, sig, fs):
    y = preprocess_single_detection_channel(sig, fs)

    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    if rms < MIN_RMS_FOR_DET:
        return {
            "y_hat": -1,
            "prob": 0.0,
            "band_ratio": 0.0,
            "peakiness_db": 0.0,
            "rms": rms,
            "reason": "too_quiet",
        }

    band_ratio = band_energy_ratio(y, fs)
    peakiness_db = spectral_peakiness_db(y, fs)
    prob, _ = classifier.predict_prob(y, fs)

    ok = bool(
        (prob >= UAV_CLASSIFY_THRESHOLD) and
        (band_ratio >= BAND_RATIO_THRESHOLD)
    )

    return {
        "y_hat": 1 if ok else -1,
        "prob": float(prob),
        "band_ratio": float(band_ratio),
        "peakiness_db": float(peakiness_db),
        "rms": float(rms),
        "reason": "ok" if ok else "gate_reject",
    }


def classify_window_with_fusion(frame_32ch, fs, classifier, fixed_good_mask=None, fusion_weights=None):
    if classifier is None:
        return {
            "ok": False, "reason": "classifier_off", "prob": 0.0,
            "band_ratio": 0.0, "peakiness_db": 0.0, "rms": 0.0,
            "fusion_score": 0.0, "pos_channels": 0, "used_channels": 0,
            "det_mode": "fusion_off",
        }

    if fusion_weights is None:
        mono = build_classification_mono(frame_32ch, fs)
        rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        if rms < MIN_RMS_FOR_DET:
            return {
                "ok": False, "reason": "too_quiet", "prob": 0.0,
                "band_ratio": 0.0, "peakiness_db": 0.0, "rms": rms,
                "fusion_score": 0.0, "pos_channels": 0, "used_channels": 0,
                "det_mode": "mono_fallback",
            }

        band_ratio = band_energy_ratio(mono, fs)
        peakiness_db = spectral_peakiness_db(mono, fs)
        prob, _ = classifier.predict_prob(mono, fs)
        ok = bool(
            (prob >= UAV_CLASSIFY_THRESHOLD and band_ratio >= BAND_RATIO_THRESHOLD)
            or (prob >= 0.50)
        )
        return {
            "ok": ok, "reason": "ok" if ok else "gate_reject", "prob": float(prob),
            "band_ratio": float(band_ratio), "peakiness_db": float(peakiness_db), "rms": rms,
            "fusion_score": 0.0, "pos_channels": 0, "used_channels": 0,
            "det_mode": "mono_fallback",
        }

    ch_mask = build_detection_channel_mask(fixed_good_mask=fixed_good_mask)
    use_channels = select_detection_channels(frame_32ch, fs, ch_mask, MAX_DET_CHANNELS)
    if len(use_channels) <= 0:
        return {
            "ok": False, "reason": "no_det_channel", "prob": 0.0,
            "band_ratio": 0.0, "peakiness_db": 0.0, "rms": 0.0,
            "fusion_score": 0.0, "pos_channels": 0, "used_channels": 0,
            "det_mode": "channel_fusion",
        }

    w_pos = fusion_weights["w_if_y_eq_1"]
    w_neg = fusion_weights["w_if_y_eq_minus_1"]

    probs, bands, peaks, rms_list = [], [], [], []
    pos_channels = 0
    fusion_score = 0.0

    for ch in use_channels:
        det = detect_one_channel_with_cnn(classifier, frame_32ch[ch], fs)    
        probs.append(det["prob"])
        bands.append(det["band_ratio"])
        peaks.append(det["peakiness_db"])
        rms_list.append(det["rms"])

        if det["y_hat"] == 1:
            fusion_score += float(w_pos[ch])
            pos_channels += 1
        else:
            fusion_score += float(w_neg[ch])

    mean_prob = float(np.mean(probs)) if len(probs) > 0 else 0.0
    mean_band = float(np.mean(bands)) if len(bands) > 0 else 0.0
    mean_peak = float(np.mean(peaks)) if len(peaks) > 0 else 0.0
    mean_rms = float(np.mean(rms_list)) if len(rms_list) > 0 else 0.0

    ok = bool(
        (fusion_score >= DET_FUSION_SCORE_TH) and
        (pos_channels >= DET_MIN_POS_CHANNELS) and
        (mean_prob >= DET_MIN_MEAN_PROB) and
        (mean_band >= DET_MIN_MEAN_BAND_RATIO) and
        (mean_rms >= MIN_RMS_FOR_DET)
    )
    reason = "ok" if ok else "gate_reject"

    return {
        "ok": ok,
        "reason": reason,
        "prob": mean_prob,
        "band_ratio": mean_band,
        "peakiness_db": mean_peak,
        "rms": mean_rms,
        "fusion_score": float(fusion_score),
        "pos_channels": int(pos_channels),
        "used_channels": int(len(use_channels)),
        "det_mode": "channel_fusion",
    }


def compute_loc_bandpassed(frame_32ch, fs):
    x = frame_32ch.astype(np.float32, copy=True)
    x = x - np.mean(x, axis=1, keepdims=True)

    y = []
    for ch in range(x.shape[0]):
        sig = bandpass_filter(x[ch], fs, BF_LOW_HZ, BF_HIGH_HZ, order=BF_FILTER_ORDER)
        y.append(sig.astype(np.float32))
    return np.asarray(y, dtype=np.float32)


def build_startup_fixed_mask(rms_profiles):
    rms_profiles = np.asarray(rms_profiles, dtype=np.float64)
    rms_med = np.median(rms_profiles, axis=0)

    manual_mask = np.ones(NUM_CHANNELS, dtype=bool)
    for ch in MANUAL_DISABLED_CHANNELS:
        if 0 <= ch < NUM_CHANNELS:
            manual_mask[ch] = False

    global_med = float(np.median(rms_med[manual_mask])) if np.any(manual_mask) else float(np.median(rms_med))
    if global_med < 1e-12:
        global_med = 1.0

    low_th = STARTUP_RMS_LOW_RATIO * global_med
    high_th = STARTUP_RMS_HIGH_RATIO * global_med

    fixed_mask = (rms_med >= low_th) & (rms_med <= high_th) & manual_mask

    if int(np.sum(fixed_mask)) < MIN_GOOD_CHANNELS:
        order = np.argsort(rms_med)[::-1]
        fixed_mask[:] = False
        count = 0
        for idx in order:
            if not manual_mask[idx]:
                continue
            fixed_mask[idx] = True
            count += 1
            if count >= MIN_GOOD_CHANNELS:
                break

    return fixed_mask, rms_med, global_med, low_th, high_th


def preprocess_event_frame(frame_32ch, fs, fixed_good_mask=None):
    x_full = compute_loc_bandpassed(frame_32ch, fs)
    rms_full = np.sqrt(np.mean(x_full * x_full, axis=1) + 1e-12)

    manual_mask = np.ones(NUM_CHANNELS, dtype=bool)
    for ch in MANUAL_DISABLED_CHANNELS:
        if 0 <= ch < NUM_CHANNELS:
            manual_mask[ch] = False

    if fixed_good_mask is not None and STARTUP_REQUIRE_FIXED_MASK:
        good_mask = fixed_good_mask.copy() & manual_mask
    else:
        med = np.median(rms_full[manual_mask]) + 1e-12 if np.any(manual_mask) else np.median(rms_full) + 1e-12
        good_mask = (rms_full <= (LOC_BAD_CH_RMS_RATIO * med)) & (rms_full > 1e-5) & manual_mask

    if np.sum(good_mask) < MIN_GOOD_CHANNELS:
        idx = np.argsort(rms_full)[::-1]
        backup = np.zeros_like(good_mask, dtype=bool)
        count = 0
        for i in idx:
            if not manual_mask[i]:
                continue
            backup[i] = True
            count += 1
            if count >= MIN_GOOD_CHANNELS:
                break
        good_mask = backup

    good_idx = np.where(good_mask)[0]
    if len(good_idx) > MAX_LOC_CHANNELS:
        good_rms = rms_full[good_idx]
        order = np.argsort(good_rms)[::-1]
        sel_idx = good_idx[order[:MAX_LOC_CHANNELS]]

        limited_mask = np.zeros_like(good_mask, dtype=bool)
        limited_mask[sel_idx] = True
        good_mask = limited_mask

    x = x_full[good_mask]

    if ENABLE_CHANNEL_NORMALIZE and x.shape[0] > 0:
        scale = np.sqrt(np.mean(x * x, axis=1, keepdims=True) + CHANNEL_NORM_EPS)
        x = x / scale

    x, proc_fs = decimate_for_bf(x, fs, BF_PROC_FS)
    return x.astype(np.float32), good_mask, float(proc_fs), rms_full


# =========================================================
# 2D 定位（MUSIC）
# =========================================================
def steering_delays_samples_xyz(mic_pos_xyz, az_deg, el_deg, fs, sound_speed=SOUND_SPEED):
    az = np.deg2rad(wrap_deg180(az_deg))
    el = np.deg2rad(clamp_el_deg(el_deg))
    u = np.array([
        np.cos(el) * np.cos(az),
        np.cos(el) * np.sin(az),
        np.sin(el)
    ], dtype=np.float64)

    tau = STEERING_DELAY_SIGN * (mic_pos_xyz @ u) / float(sound_speed)
    tau = tau - np.min(tau)
    return tau * float(fs)


def steering_vector_farfield_xyz(
    mic_pos_xyz, az_deg, el_deg, freq_hz,
    channel_delay_samples=None,
    fs_ref=SAMPLE_RATE,
    sound_speed=SOUND_SPEED,
    ch_weights=None
):
    az = np.deg2rad(wrap_deg180(az_deg))
    el = np.deg2rad(clamp_el_deg(el_deg))
    u = np.array([
        np.cos(el) * np.cos(az),
        np.cos(el) * np.sin(az),
        np.sin(el)
    ], dtype=np.float64)

    tau_geom = STEERING_DELAY_SIGN * (mic_pos_xyz @ u) / float(sound_speed)

    if channel_delay_samples is None:
        tau_extra = np.zeros(len(mic_pos_xyz), dtype=np.float64)
    else:
        tau_extra = np.asarray(channel_delay_samples, dtype=np.float64) / float(fs_ref)

    tau = tau_geom + tau_extra
    tau = tau - np.min(tau)

    a = np.exp(-1j * 2.0 * np.pi * float(freq_hz) * tau).astype(np.complex128)

    if ch_weights is not None:
        w = np.sqrt(np.maximum(np.asarray(ch_weights, dtype=np.float64), 0.0))
        a = a * w

    return a


def stft_snapshots_multi(x, fs, n_fft=MUSIC_NFFT, hop=MUSIC_HOP):
    x = np.asarray(x, dtype=np.float32)
    c, n = x.shape

    if n < n_fft:
        pad = n_fft - n
        x = np.pad(x, ((0, 0), (0, pad)), mode="constant")
        n = x.shape[1]

    win = np.hanning(n_fft).astype(np.float32)

    starts = list(range(0, max(1, n - n_fft + 1), hop))
    if len(starts) == 0:
        starts = [0]

    frames = []
    for st in starts:
        ed = st + n_fft
        if ed > n:
            seg = np.zeros((c, n_fft), dtype=np.float32)
            valid = x[:, st:n]
            seg[:, :valid.shape[1]] = valid
        else:
            seg = x[:, st:ed]
        seg = seg * win[None, :]
        X = np.fft.rfft(seg, n=n_fft, axis=1)
        frames.append(X)

    X = np.stack(frames, axis=-1)           # [ch, freq, T]
    X = np.transpose(X, (1, 0, 2))          # [freq, ch, T]
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    return freqs, X


def build_music_cache(x, fs, num_sources=1, ch_weights=None):
    freqs, Xf = stft_snapshots_multi(x, fs, n_fft=MUSIC_NFFT, hop=MUSIC_HOP)

    mask = (freqs >= BF_LOW_HZ) & (freqs <= BF_HIGH_HZ)
    freq_idx = np.where(mask)[0]

    if len(freq_idx) <= 0:
        return {
            "ok": False,
            "reason": "no_freq_bin",
            "freqs_used": np.array([], dtype=np.float64),
            "En_list": [],
            "ch_weights": np.ones(x.shape[0], dtype=np.float64) if ch_weights is None else np.asarray(ch_weights, dtype=np.float64),
        }

    if len(freq_idx) > MUSIC_MAX_FREQ_BINS:
        sel = np.linspace(0, len(freq_idx) - 1, MUSIC_MAX_FREQ_BINS)
        sel = np.round(sel).astype(int)
        freq_idx = freq_idx[sel]

    c = x.shape[0]
    ksrc = int(np.clip(num_sources, 1, max(1, c - 1)))

    En_list = []
    freqs_used = []

    for k in freq_idx:
        Xk = Xf[k]  # [ch, T]
        tnum = Xk.shape[1]
        if tnum < 2:
            continue

        R = (Xk @ Xk.conj().T) / float(tnum)
        tr = float(np.real(np.trace(R)))
        load = MUSIC_DIAG_EPS * (tr / max(c, 1) + 1e-12)
        R = R + load * np.eye(c, dtype=np.complex128)

        try:
            eigvals, eigvecs = np.linalg.eigh(R)
        except np.linalg.LinAlgError:
            continue

        noise_dim = max(1, c - ksrc)
        En = eigvecs[:, :noise_dim]  # eigh 升序，前面是噪声子空间
        En_list.append(En.astype(np.complex128))
        freqs_used.append(float(freqs[k]))

    if len(En_list) == 0:
        return {
            "ok": False,
            "reason": "bad_covariance",
            "freqs_used": np.array([], dtype=np.float64),
            "En_list": [],
            "ch_weights": np.ones(x.shape[0], dtype=np.float64) if ch_weights is None else np.asarray(ch_weights, dtype=np.float64),
        }

    return {
        "ok": True,
        "reason": "ok",
        "freqs_used": np.asarray(freqs_used, dtype=np.float64),
        "En_list": En_list,
        "ch_weights": np.ones(x.shape[0], dtype=np.float64) if ch_weights is None else np.asarray(ch_weights, dtype=np.float64),
    }


def music_score_for_azel_from_cache(
    music_cache, mic_pos_xyz, channel_delay_samples, az_deg, el_deg
):
    freqs_used = music_cache["freqs_used"]
    En_list = music_cache["En_list"]
    ch_weights = music_cache["ch_weights"]

    if len(En_list) == 0:
        return -1e9

    score_sum = 0.0
    count = 0

    for f_hz, En in zip(freqs_used, En_list):
        a = steering_vector_farfield_xyz(
            mic_pos_xyz, az_deg, el_deg, f_hz,
            channel_delay_samples=channel_delay_samples,
            fs_ref=SAMPLE_RATE,
            sound_speed=SOUND_SPEED,
            ch_weights=ch_weights
        )

        proj = En.conj().T @ a
        denom = float(np.real(np.vdot(proj, proj)))
        norma = float(np.real(np.vdot(a, a))) + 1e-12
        noise_ratio = denom / norma
        noise_ratio = float(np.clip(noise_ratio, 0.0, 1.0))

        # 归一化 MUSIC 匹配分数：越接近 1 越好
        score_k = 1.0 - noise_ratio
        score_sum += score_k
        count += 1

    if count <= 0:
        return -1e9
    return float(score_sum / count)


def parabolic_refine_1d(grid, values, idx):
    idx = int(idx)
    if idx <= 0 or idx >= len(grid) - 1:
        return float(grid[idx])

    y1 = float(values[idx - 1])
    y2 = float(values[idx])
    y3 = float(values[idx + 1])

    denom = (y1 - 2.0 * y2 + y3)
    if abs(denom) < 1e-12:
        return float(grid[idx])

    delta = 0.5 * (y1 - y3) / denom
    step = float(grid[1] - grid[0])
    return float(grid[idx] + delta * step)


def eval_azel_grid(x, fs, mic_pos_xyz, channel_delay_samples, az_grid, el_grid, method="music", music_cache=None):
    scores = np.zeros((len(el_grid), len(az_grid)), dtype=np.float64)

    best_score = -1e18
    best_iaz = 0
    best_iel = 0

    if method != "music":
        raise ValueError("当前脚本仅支持 method='music'")

    if music_cache is None:
        music_cache = build_music_cache(x, fs, num_sources=MUSIC_NUM_SOURCES, ch_weights=None)

    if not music_cache["ok"]:
        return scores, -1e18, 0, 0

    for ie, el in enumerate(el_grid):
        for ia, az in enumerate(az_grid):
            score = music_score_for_azel_from_cache(
                music_cache, mic_pos_xyz, channel_delay_samples, az, el
            )
            scores[ie, ia] = score
            if score > best_score:
                best_score = score
                best_iaz = int(ia)
                best_iel = int(ie)

    return scores, best_score, best_iaz, best_iel


def compute_peak_metrics_2d(scores2d, best_iel, best_iaz):
    best_iel = int(best_iel)
    best_iaz = int(best_iaz)

    flat = scores2d.ravel()
    order = np.argsort(flat)[::-1]
    best_idx_flat = best_iel * scores2d.shape[1] + best_iaz
    best_score = float(scores2d[best_iel, best_iaz])

    second_score = 0.0
    for idx in order:
        if int(idx) != int(best_idx_flat):
            second_score = float(flat[idx])
            break

    peak_ratio = safe_div(best_score, second_score)
    peak_margin = safe_div(best_score - second_score, abs(best_score) + 1e-12)
    return best_score, second_score, peak_ratio, peak_margin


def refine_2d_peak(scores2d, az_grid, el_grid, best_iel, best_iaz):
    az_refined = float(az_grid[best_iaz])
    el_refined = float(el_grid[best_iel])

    if 0 < best_iaz < len(az_grid) - 1:
        az_line = scores2d[best_iel, :]
        az_refined = parabolic_refine_1d(az_grid, az_line, best_iaz)

    if 0 < best_iel < len(el_grid) - 1:
        el_line = scores2d[:, best_iaz]
        el_refined = parabolic_refine_1d(el_grid, el_line, best_iel)

    return wrap_deg180(az_refined), clamp_el_deg(el_refined)


def extract_top_indices_2d(scores2d, az_grid, el_grid, topk=6, min_sep_az=18.0, min_sep_el=8.0):
    flat = scores2d.ravel()
    order = np.argsort(flat)[::-1]
    picked = []

    n_el, n_az = scores2d.shape
    for idx in order:
        ie = int(idx // n_az)
        ia = int(idx % n_az)

        az = wrap_deg180(az_grid[ia])
        el = float(el_grid[ie])

        keep = True
        for pe, pa in picked:
            paz = wrap_deg180(az_grid[pa])
            pel = float(el_grid[pe])
            if abs(ang_diff_deg(az, paz)) < min_sep_az and abs(el - pel) < min_sep_el:
                keep = False
                break

        if keep:
            picked.append((ie, ia))
        if len(picked) >= topk:
            break

    return picked


def make_local_grid_1d(center_deg, half_range_deg, step_deg, wrap=False, lo=None, hi=None):
    start = float(center_deg) - float(half_range_deg)
    end = float(center_deg) + float(half_range_deg)
    grid = np.arange(start, end + 0.5 * step_deg, step_deg, dtype=np.float64)

    if wrap:
        grid = np.array([wrap_deg180(x) for x in grid], dtype=np.float64)
    if lo is not None or hi is not None:
        lo = -np.inf if lo is None else lo
        hi = np.inf if hi is None else hi
        grid = np.clip(grid, lo, hi)
        grid = np.unique(np.round(grid, 10))
    return grid


def build_candidate_from_local_2d(x, fs, mic_pos_xyz, ch_delay, good_mask,
                                  center_az, center_el, half_az, half_el, step_az, step_el, search_mode,
                                  method="music", music_cache=None):
    az_grid = make_local_grid_1d(center_az, half_az, step_az, wrap=True)
    el_grid = make_local_grid_1d(center_el, half_el, step_el, wrap=False, lo=0.0, hi=90.0)

    scores2d, _, best_iaz, best_iel = eval_azel_grid(
        x, fs, mic_pos_xyz, ch_delay, az_grid, el_grid, method=method, music_cache=music_cache
    )

    az_refined, el_refined = refine_2d_peak(scores2d, az_grid, el_grid, best_iel, best_iaz)
    best_score, second_score, peak_ratio, peak_margin = compute_peak_metrics_2d(scores2d, best_iel, best_iaz)

    confident = (
        best_score >= BF_SCORE_MIN and
        peak_ratio >= BF_PEAK_RATIO_MIN and
        peak_margin >= BF_PEAK_MARGIN_MIN
    )

    return {
        "az_refined": float(az_refined),
        "el_refined": float(el_refined),
        "best_score": float(best_score),
        "second_score": float(second_score),
        "peak_ratio": float(peak_ratio),
        "peak_margin": float(peak_margin),
        "confident": bool(confident),
        "num_good_ch": int(np.sum(good_mask)),
        "reason": "ok" if confident else "low_confidence",
        "search_mode": str(search_mode),
        "proc_fs": float(fs),
        "method": str(method),
    }


def build_global_or_locked_candidates(x, fs, mic_pos_xyz, ch_delay, good_mask,
                                      prev_az=None, prev_el=None, force_global=False,
                                      method="music", music_cache=None):
    el_grid = np.arange(
        EL_SCAN_COARSE_START,
        EL_SCAN_COARSE_END + 0.5 * EL_SCAN_COARSE_STEP,
        EL_SCAN_COARSE_STEP,
        dtype=np.float64
    )

    if HEMISPHERE_LOCK_ENABLE and (prev_az is not None) and (not force_global):
        az_grid = make_local_grid_1d(
            center_deg=prev_az,
            half_range_deg=HEMISPHERE_LOCK_HALF_RANGE_AZ,
            step_deg=HEMISPHERE_LOCK_STEP_AZ,
            wrap=True
        )
        coarse_mode = "hemi_lock"
    else:
        az_grid = np.arange(
            AZ_SCAN_COARSE_START,
            AZ_SCAN_COARSE_END + 0.5 * AZ_SCAN_COARSE_STEP,
            AZ_SCAN_COARSE_STEP,
            dtype=np.float64
        )
        coarse_mode = "global"

    scores2d, _, _, _ = eval_azel_grid(
        x, fs, mic_pos_xyz, ch_delay, az_grid, el_grid, method=method, music_cache=music_cache
    )

    coarse_idx_list = extract_top_indices_2d(
        scores2d, az_grid, el_grid,
        topk=GLOBAL_COARSE_TOPK,
        min_sep_az=GLOBAL_COARSE_MIN_SEP_AZ_DEG,
        min_sep_el=GLOBAL_COARSE_MIN_SEP_EL_DEG
    )

    candidates = []
    for ie, ia in coarse_idx_list:
        coarse_az = float(az_grid[ia])
        coarse_el = float(el_grid[ie])
        cand = build_candidate_from_local_2d(
            x, fs, mic_pos_xyz, ch_delay, good_mask,
            center_az=coarse_az,
            center_el=coarse_el,
            half_az=AZ_REFINE_HALF_RANGE,
            half_el=EL_REFINE_HALF_RANGE,
            step_az=AZ_SCAN_FINE_STEP,
            step_el=EL_SCAN_FINE_STEP,
            search_mode=coarse_mode,
            method=method,
            music_cache=music_cache
        )
        candidates.append(cand)

    return candidates


def music_localize_azel_realtime(frame_32ch, fs, mic_pos_xyz_full, fixed_good_mask=None,
                                 track_center_az=None, track_center_el=None, track_mode=False,
                                 prev_good_az=None, prev_good_el=None, force_global_reacquire=False):
    x, good_mask, proc_fs, rms_full = preprocess_event_frame(frame_32ch, fs, fixed_good_mask=fixed_good_mask)
    mic_pos_xyz = mic_pos_xyz_full[good_mask]
    ch_delay = np.asarray(CHANNEL_DELAY_SAMPLES, dtype=np.float64)[good_mask]

    if x.shape[0] < MIN_GOOD_CHANNELS or x.shape[1] < int(0.04 * proc_fs):
        return None, {
            "confident": False,
            "reason": "too_short_or_too_few_channels",
            "num_good_ch": int(x.shape[0]),
            "proc_fs": float(proc_fs),
            "method": "music",
        }

    rms_good = np.asarray(rms_full[good_mask], dtype=np.float64)

    if LOC_USE_PAIR_WEIGHT:
        rms_good = rms_good / (np.max(rms_good) + LOC_PAIR_WEIGHT_EPS)
        ch_weights = np.maximum(rms_good, LOC_PAIR_WEIGHT_EPS)
    else:
        ch_weights = np.ones(len(rms_good), dtype=np.float64)

    x_music = x.astype(np.float32, copy=True)
    x_music = x_music * np.sqrt(ch_weights)[:, None].astype(np.float32)

    music_cache = build_music_cache(
        x_music, proc_fs,
        num_sources=MUSIC_NUM_SOURCES,
        ch_weights=ch_weights
    )

    if not music_cache["ok"]:
        return None, {
            "confident": False,
            "reason": music_cache.get("reason", "music_cache_fail"),
            "num_good_ch": int(np.sum(good_mask)),
            "proc_fs": float(proc_fs),
            "method": "music",
        }

    if track_mode and (track_center_az is not None) and (track_center_el is not None):
        track_cand = build_candidate_from_local_2d(
            x_music, proc_fs, mic_pos_xyz, ch_delay, good_mask,
            center_az=track_center_az,
            center_el=track_center_el,
            half_az=TRACK_HALF_RANGE_AZ,
            half_el=TRACK_HALF_RANGE_EL,
            step_az=TRACK_STEP_AZ,
            step_el=TRACK_STEP_EL,
            search_mode="track",
            method="music",
            music_cache=music_cache
        )

        track_ok = (
            track_cand["best_score"] >= BF_SCORE_MIN and
            track_cand["peak_ratio"] >= TRACK_REACQUIRE_RATIO and
            track_cand["peak_margin"] >= TRACK_REACQUIRE_MARGIN
        )
        if track_ok:
            return (track_cand["az_refined"], track_cand["el_refined"]), track_cand

    candidates = build_global_or_locked_candidates(
        x_music, proc_fs, mic_pos_xyz, ch_delay, good_mask,
        prev_az=prev_good_az,
        prev_el=prev_good_el,
        force_global=force_global_reacquire,
        method="music",
        music_cache=music_cache
    )

    if len(candidates) == 0:
        return None, {
            "confident": False,
            "reason": "no_candidate",
            "num_good_ch": int(np.sum(good_mask)),
            "proc_fs": float(proc_fs),
            "method": "music",
        }

    best = max(candidates, key=lambda c: candidate_total_score(c, prev_good_az, prev_good_el))
    return (best["az_refined"], best["el_refined"]), best


# =========================================================
# 主程序
# =========================================================
class RealTimeUAVMUSIC2D:
    def __init__(self):
        self.parser = Framed32Parser()
        self.ring = RingBuffer2D(NUM_CHANNELS, int(BUFFER_SECONDS * SAMPLE_RATE))
        self.running = True
        self.start_time = time.time()

        self.stream_start_pc_time = None
        self.stream_start_total_frames = None

        self.last_stat_time = 0.0
        self.last_det_time = 0.0
        self.last_loc_time = 0.0
        self.last_det_print_time = 0.0
        self.last_loc_print_time = 0.0
        self.last_positive_time = 0.0
        self.last_track_time = 0.0
        self.last_profile_time = 0.0
        self.last_loop_heartbeat_time = 0.0

        self.consecutive_loc_rejects = 0

        self.det_history = deque(maxlen=DET_HISTORY_LEN)
        self.az_history = deque(maxlen=AZ_SMOOTH_HISTORY)
        self.el_history = deque(maxlen=EL_SMOOTH_HISTORY)
        self.conf_history = deque(maxlen=max(AZ_SMOOTH_HISTORY, EL_SMOOTH_HISTORY))

        self.mic_pos_xyz = build_mic_positions_xyz()

        self.classifier = None
        model_ok = Path(MODEL_PATH).exists()
        npz_ok = Path(NPZ_PATH).exists()
        if model_ok and npz_ok:
            self.classifier = UAVClassifier(MODEL_PATH, NPZ_PATH)
        else:
            print(f"[WARN] classifier disabled: model exists={model_ok}, npz exists={npz_ok}", flush=True)

        self.fusion_weights = None
        fusion_ok = Path(FUSION_WEIGHT_NPZ).exists()
        if DET_USE_CHANNEL_FUSION:
            if fusion_ok:
                try:
                    self.fusion_weights = load_fusion_weights(FUSION_WEIGHT_NPZ)
                    print(f"[DET] use channel fusion weights: {FUSION_WEIGHT_NPZ}", flush=True)
                except Exception as e:
                    print(f"[WARN] failed to load fusion weights: {e}", flush=True)
                    if DET_REQUIRE_FUSION_FILE:
                        raise
            else:
                msg = f"[WARN] fusion weights file not found: {FUSION_WEIGHT_NPZ}"
                print(msg, flush=True)
                if DET_REQUIRE_FUSION_FILE:
                    raise FileNotFoundError(msg)

        self.last_det_result = {
            "ok": False,
            "reason": "init",
            "prob": 0.0,
            "band_ratio": 0.0,
            "peakiness_db": 0.0,
            "rms": 0.0,
            "fusion_score": 0.0,
            "pos_channels": 0,
            "used_channels": 0,
            "det_mode": "init",
        }

        self.last_good_az = None
        self.last_good_el = None
        self.last_disp_az = None

        self.startup_profile_done = False
        self.startup_rms_profiles = []
        self.fixed_good_mask = None

        self.csv_header = [
            "pc_time", "time_str", "audio_time_s", "sample_index",
            "audio_time_end_s", "sample_index_end",
            "az_raw_deg", "el_raw_deg",
            "az_corr_deg", "el_corr_deg",
            "az_disp_deg",
            "az_smooth_deg", "el_smooth_deg",
            "az_used_deg", "el_used_deg",
            "confident", "reason", "best_score", "peak_ratio", "peak_margin",
            "num_good_ch", "search_mode",
            "det_confirmed", "loc_trigger_gap_s", "cost_ms"
        ]
        self.csv_path = self._build_csv_path()
        self.csv_lock = threading.Lock()
        self._init_csv_file()

        print("=" * 80, flush=True)
        print("DEBUG VERSION: UAV_MUSIC_2D_WITH_CHANNEL_FUSION_OPT", flush=True)
        print(f"BF_PROC_FS = {BF_PROC_FS}", flush=True)
        print(f"LOC_WIN_SEC = {LOC_WIN_SEC}", flush=True)
        print(f"AZ_SCAN_COARSE_STEP = {AZ_SCAN_COARSE_STEP}", flush=True)
        print(f"EL_SCAN_COARSE_STEP = {EL_SCAN_COARSE_STEP}", flush=True)
        print(f"TRACK_ENABLE = {TRACK_ENABLE}", flush=True)
        print(f"HEMISPHERE_LOCK_ENABLE = {HEMISPHERE_LOCK_ENABLE}", flush=True)
        print(f"BF_SCORE_MIN = {BF_SCORE_MIN}", flush=True)
        print(f"LOC_ACCEPT_SCORE = {LOC_ACCEPT_SCORE}", flush=True)
        print(f"DET_FUSION_SCORE_TH = {DET_FUSION_SCORE_TH}", flush=True)
        print("=" * 80, flush=True)

    def _build_csv_path(self):
        base = Path(CSV_SAVE_PATH)
        if not CSV_APPEND_TIMESTAMP_TO_NAME:
            return base
        tstr = time.strftime("%Y%m%d_%H%M%S")
        return base.with_name(f"{base.stem}_{tstr}{base.suffix}")

    def _init_csv_file(self):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(self.csv_header)
            print(f"[CSV] create file: {self.csv_path}", flush=True)
        else:
            print(f"[CSV] append to existing file: {self.csv_path}", flush=True)

    def save_loc_to_csv(self, loc, det_confirmed, loc_trigger_gap_s):
        bf = loc["bf"]

        sample_index_end = int(self.parser.total_frames)
        audio_time_end_s = float(sample_index_end) / float(SAMPLE_RATE)

        loc_n = int(round(LOC_WIN_SEC * SAMPLE_RATE))
        sample_index_center = max(0, int(round(sample_index_end - 0.5 * loc_n)))
        audio_time_center_s = float(sample_index_center) / float(SAMPLE_RATE)

        if (self.stream_start_pc_time is not None) and (self.stream_start_total_frames is not None):
            pc_event_time = float(
                self.stream_start_pc_time
                + (sample_index_center - self.stream_start_total_frames) / float(SAMPLE_RATE)
            )
        else:
            pc_event_time = time.time()

        time_str = datetime.fromtimestamp(pc_event_time).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        row = [
            pc_event_time, time_str, audio_time_center_s, sample_index_center,
            audio_time_end_s, sample_index_end,
            float(loc["az_raw"]), float(loc["el_raw"]),
            float(loc["az"]), float(loc["el"]),
            float(loc["az_disp"]),
            float(loc["az_smooth"]), float(loc["el_smooth"]),
            float(loc["az_used"]), float(loc["el_used"]),
            int(bool(bf.get("confident", False))),
            str(bf.get("reason", "")),
            float(bf.get("best_score", 0.0)),
            float(bf.get("peak_ratio", 0.0)),
            float(bf.get("peak_margin", 0.0)),
            int(bf.get("num_good_ch", 0)),
            str(bf.get("search_mode", "")),
            int(bool(det_confirmed)),
            float(loc_trigger_gap_s),
            float(loc.get("cost_ms", 0.0)),
        ]
        with self.csv_lock:
            with open(self.csv_path, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(row)

    def ftdi_reader_loop(self):
        dev = open_ftdi()
        print("Start streaming 32ch framed data.", flush=True)
        try:
            while self.running:
                rx = dev.getQueueStatus()
                if rx > 0:
                    raw = dev.read(min(rx, CHUNK))
                    if raw:
                        self.parser.feed(raw)
                        x = self.parser.parse_available().astype(np.float32)
                        if x.shape[1] > 0:
                            self.ring.push(x)
                            if self.stream_start_pc_time is None:
                                self.stream_start_pc_time = time.time()
                                self.stream_start_total_frames = int(self.parser.total_frames - x.shape[1])
                                print(
                                    f"[TIME] stream_start_pc_time={self.stream_start_pc_time:.6f} | "
                                    f"stream_start_total_frames={self.stream_start_total_frames}",
                                    flush=True
                                )

                        now = time.time()
                        if PRINT_STREAM_STAT and (now - self.last_stat_time > 1.0):
                            print(
                                f"[STREAM] frames={self.parser.total_frames} | "
                                f"counter_jumps={self.parser.bad_jumps} | "
                                f"ring_avail={self.ring.available()}",
                                flush=True
                            )
                            self.last_stat_time = now
                else:
                    time.sleep(0.001)
        finally:
            dev.close()
            print("FT232H closed.", flush=True)

    def update_startup_profile(self):
        now = time.time()
        if self.startup_profile_done:
            return

        if (now - self.last_profile_time) < STARTUP_PROFILE_STEP_SEC:
            return

        n = int(round(LOC_WIN_SEC * SAMPLE_RATE))
        frame = self.ring.latest(n)
        if frame.shape[1] < n:
            return

        x = compute_loc_bandpassed(frame, SAMPLE_RATE)
        rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
        self.startup_rms_profiles.append(rms)
        self.last_profile_time = now

        if PRINT_STARTUP_PROFILE:
            print(f"[STARTUP] profile {len(self.startup_rms_profiles)}/{STARTUP_MIN_PROFILE_COUNT}", flush=True)

        if len(self.startup_rms_profiles) < STARTUP_MIN_PROFILE_COUNT:
            return

        fixed_mask, rms_med, global_med, low_th, high_th = build_startup_fixed_mask(self.startup_rms_profiles)
        self.fixed_good_mask = fixed_mask
        self.startup_profile_done = True

        print("[STARTUP] fixed location mask ready", flush=True)
        print(f"[STARTUP] good channels ({int(np.sum(fixed_mask))}/{NUM_CHANNELS}) = {np.where(fixed_mask)[0].tolist()}", flush=True)
        print(f"[STARTUP] global_med={global_med:.4f} | low_th={low_th:.4f} | high_th={high_th:.4f}", flush=True)

        if STARTUP_RESET_TRACK_AFTER_PROFILE:
            self.last_good_az = None
            self.last_good_el = None
            self.last_disp_az = None
            self.az_history.clear()
            self.el_history.clear()
            self.conf_history.clear()

    def classify_window(self):
        det_n = int(DET_WIN_SEC * SAMPLE_RATE)
        frame = self.ring.latest(det_n)
        if frame.shape[1] < det_n:
            return {
                "ok": False, "reason": "not_enough_audio", "prob": 0.0,
                "band_ratio": 0.0, "peakiness_db": 0.0, "rms": 0.0,
                "fusion_score": 0.0, "pos_channels": 0, "used_channels": 0,
                "det_mode": "not_enough_audio",
            }

        return classify_window_with_fusion(
            frame,
            SAMPLE_RATE,
            self.classifier,
            fixed_good_mask=self.fixed_good_mask,
            fusion_weights=self.fusion_weights if DET_USE_CHANNEL_FUSION else None,
        )

    def detection_confirmed(self):
        now = time.time()
        pos = sum(1 for x in self.det_history if x["ok"])

        cur_ok = bool(self.last_det_result.get("ok", False))
        cur_rms = float(self.last_det_result.get("rms", 0.0))
        cur_prob = float(self.last_det_result.get("prob", 0.0))
        cur_band = float(self.last_det_result.get("band_ratio", 0.0))

        strong_now = (
            cur_ok and
            cur_rms >= MIN_RMS_FOR_DET and
            cur_prob >= UAV_CLASSIFY_THRESHOLD and
            cur_band >= BAND_RATIO_THRESHOLD
        )

        if (pos >= DET_POSITIVE_NEED) and strong_now:
            self.last_positive_time = now
            return True

        if ((now - self.last_positive_time) <= DET_HANGOVER_SEC) and strong_now:
            return True

        return False

    def locate_once(self):
        loc_n = int(round(LOC_WIN_SEC * SAMPLE_RATE))
        frame = self.ring.latest(loc_n)
        if frame.shape[1] < loc_n:
            return None

        now = time.time()

        use_track = False
        if TRACK_ENABLE and (self.last_good_az is not None) and (self.last_good_el is not None):
            if (now - self.last_track_time) <= TRACK_LOST_TIMEOUT_SEC:
                use_track = True

        force_global_reacquire = (
            self.consecutive_loc_rejects >= HEMISPHERE_LOCK_FORCE_GLOBAL_AFTER_REJECTS
        )

        t0 = time.perf_counter()
        result, bf = music_localize_azel_realtime(
            frame, SAMPLE_RATE, self.mic_pos_xyz,
            fixed_good_mask=self.fixed_good_mask,
            track_center_az=self.last_good_az,
            track_center_el=self.last_good_el,
            track_mode=use_track,
            prev_good_az=self.last_good_az,
            prev_good_el=self.last_good_el,
            force_global_reacquire=force_global_reacquire
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if result is None:
            return None

        az_raw, el_raw = result
        az_corr = correct_azimuth(az_raw)
        el_corr = correct_elevation(el_raw)

        accept, accept_reason = is_loc_result_acceptable(
            bf, az_corr, el_corr,
            az_prev=self.last_good_az,
            el_prev=self.last_good_el
        )

        az_used = az_corr
        el_used = el_corr

        if accept:
            self.last_good_az = az_corr
            self.last_good_el = el_corr
            self.last_track_time = now
            self.consecutive_loc_rejects = 0

            self.az_history.append(az_corr)
            self.el_history.append(el_corr)
            self.conf_history.append(max(bf.get("best_score", 1e-6), 1e-6))
            bf["reason"] = "ok_accept"
            bf["confident"] = True
        else:
            self.consecutive_loc_rejects += 1
            bf["confident"] = False
            bf["reason"] = f"reject_{accept_reason}"

            if TRACK_HOLD_LAST_GOOD and (self.last_good_az is not None) and (self.last_good_el is not None):
                az_used = self.last_good_az
                el_used = self.last_good_el

        if len(self.az_history) == 0:
            az_smooth = az_used
        else:
            az_vals = list(self.az_history)
            conf_vals = list(self.conf_history)
            n_az = min(len(az_vals), len(conf_vals))
            az_smooth = circ_mean_deg(
                az_vals[-n_az:] if n_az > 0 else az_vals,
                weights=conf_vals[-n_az:] if n_az > 0 else None
            )

        if len(self.el_history) == 0:
            el_smooth = el_used
        else:
            el_vals = list(self.el_history)
            conf_vals = list(self.conf_history)
            n_el = min(len(el_vals), len(conf_vals))
            el_smooth = weighted_mean_clamped(
                el_vals[-n_el:] if n_el > 0 else el_vals,
                weights=conf_vals[-n_el:] if n_el > 0 else None,
                lo=0.0, hi=90.0
            )

        az_disp = display_angle_from_prev(az_smooth, self.last_disp_az)
        self.last_disp_az = az_disp

        out = {
            "az_raw": float(az_raw),
            "el_raw": float(el_raw),
            "az": float(az_corr),
            "el": float(el_corr),
            "az_disp": float(az_disp),
            "az_used": float(az_used),
            "el_used": float(el_used),
            "az_smooth": float(az_smooth),
            "el_smooth": float(el_smooth),
            "bf": bf,
            "cost_ms": float(dt_ms),
        }
        return out

    def print_det(self, det):
        now = time.time()
        if now - self.last_det_print_time < DET_PRINT_INTERVAL_SEC:
            return

        tstr = time.strftime("%H:%M:%S")
        pos = sum(1 for x in self.det_history if x["ok"])
        print(
            f"[{tstr}] DET | prob={det['prob']:.3f} | "
            f"band_ratio={det['band_ratio']:.3f} | "
            f"peakiness={det['peakiness_db']:.1f} dB | "
            f"rms={det['rms']:.4f} | "
            f"pos_ch={det.get('pos_channels', 0)}/{det.get('used_channels', 0)} | "
            f"fscore={det.get('fusion_score', 0.0):.3f} | "
            f"vote={pos}/{DET_HISTORY_LEN} | "
            f"state={'UAV' if self.detection_confirmed() else 'NO'} | "
            f"mode={det.get('det_mode', '?')} | "
            f"reason={det['reason']}",
            flush=True
        )
        self.last_det_print_time = now

    def print_loc(self, loc):
        now = time.time()
        if now - self.last_loc_print_time < LOC_PRINT_INTERVAL_SEC:
            return

        bf = loc["bf"]
        tstr = time.strftime("%H:%M:%S")
        print(
            f"[{tstr}] LOC2D | az={loc['az']:.2f} deg | az_disp={loc['az_disp']:.2f} | "
            f"el={loc['el']:.2f} deg | az_used={loc['az_used']:.2f} | el_used={loc['el_used']:.2f} | "
            f"az_smooth={loc['az_smooth']:.2f} | el_smooth={loc['el_smooth']:.2f} | "
            f"score={bf.get('best_score', 0.0):.4f} | ratio={bf.get('peak_ratio', 0.0):.3f} | "
            f"margin={bf.get('peak_margin', 0.0):.3f} | confident={bf.get('confident', False)} | "
            f"reason={bf.get('reason', '?')} | mode={bf.get('search_mode', '?')} | "
            f"proc_fs={bf.get('proc_fs', 0):.0f} | method={bf.get('method', '?')} | "
            f"rejects={self.consecutive_loc_rejects} | cost={loc['cost_ms']:.1f} ms",
            flush=True
        )
        self.last_loc_print_time = now

    def process_once(self):
        now = time.time()
        if now - self.last_loop_heartbeat_time > 1.0:
            print("[PROC] processing loop alive", flush=True)
            self.last_loop_heartbeat_time = now

        self.update_startup_profile()

        if not self.startup_profile_done:
            return

        det_interval = DET_STEP_SEC_WHEN_CONFIRMED if self.detection_confirmed() else DET_STEP_SEC
        if now - self.last_det_time >= det_interval:
            det = self.classify_window()
            self.det_history.append(det)
            self.last_det_result = det
            self.last_det_time = now
            self.print_det(det)

        det_confirmed = self.detection_confirmed()
        loc_trigger_gap_s = now - self.last_loc_time

        if det_confirmed and (loc_trigger_gap_s >= LOC_STEP_SEC):
            loc = self.locate_once()
            self.last_loc_time = now

            if loc is not None:
                loc_conf = bool(loc["bf"].get("confident", False))

                # 只打印高置信度定位
                if loc_conf:
                    self.print_loc(loc)

                # 只保存高置信度定位
                if loc_conf and ((not CSV_SAVE_ONLY_WHEN_DET_CONFIRMED) or det_confirmed):
                    self.save_loc_to_csv(loc, det_confirmed, loc_trigger_gap_s)

    def processing_loop(self):
        print("[PROC] processing thread started", flush=True)
        while self.running:
            try:
                self.process_once()
            except Exception as e:
                print("[WARN] process error:", repr(e), flush=True)
                traceback.print_exc()
                time.sleep(0.2)
            time.sleep(PROCESS_INTERVAL_SEC)

    def run(self):
        t_reader = threading.Thread(target=self.ftdi_reader_loop, daemon=True)
        t_proc = threading.Thread(target=self.processing_loop, daemon=True)
        t_reader.start()
        t_proc.start()

        print("Real-time 32-mic UAV detector (channel fusion) + 2D real-time MUSIC az/el tracker running.", flush=True)
        print(f"CSV log: {self.csv_path}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)

        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping...", flush=True)
            self.running = False
            t_reader.join(timeout=1.0)
            t_proc.join(timeout=1.0)
            print("Stopped.", flush=True)


if __name__ == "__main__":
    app = RealTimeUAVMUSIC2D()
    app.run()