import time
import threading
from collections import deque
from pathlib import Path
import csv
import traceback
from datetime import datetime
import itertools

import numpy as np
import scipy.signal as sps
import librosa
import torch
import torch.nn as nn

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

TDOA_CNN_PAIR_MODE = "long_baseline"   # "all" 或 "long_baseline"
TDOA_CNN_MAX_PAIRS = 24                # 先试 24，不够再试 32
TDOA_CNN_USE_INFERENCE_MODE = True

# ===== 阵列几何 =====
SPOKE_RADII_M = [0.142914, 0.285819, 0.371985, 0.459226]

# 按单个辐条实测结果：由内到外物理顺序不是 [0,1,2,3]，而是 [1,0,3,2]
CHANNEL_MAP = [
    1, 0, 3, 2,
    5, 4, 7, 6,
    9, 8, 11, 10,
    13, 12, 15, 14,
    17, 16, 19, 18,
    21, 20, 23, 22,
    25, 24, 27, 26,
    29, 28, 31, 30,
]

DEBUG_DET_CHANNEL_DETAILS = False

ENABLE_CHANNEL_NORMALIZE = True
CHANNEL_NORM_EPS = 1e-6


# ===== 检测 RMS 归一化 =====
DET_USE_RMS_NORM = True
DET_RMS_TARGET = 0.0010
DET_RMS_GAIN_MAX = 3.0
DET_RMS_GAIN_MIN = 0.5

# mono_fallback 也走 RMS 归一化
MONO_FALLBACK_USE_RMS_NORM = True

# ===== 定位通道选择 =====
USE_FIXED_LOC_CHANNELS = False
USE_DYNAMIC_LOC_TOPK = True
MAX_LOC_CHANNELS = 8
LOC_FIXED_MIN_CHANNELS = 8

CNN_CHANNELS = 128
CNN_DROPOUT = 0.3

MAX_DET_CHANNELS = 12
DET_SELECT_MODE = "fixed_spread"
DET_STEP_SEC_WHEN_CONFIRMED = 0.4

# ===== 定位 pair 加权 =====
LOC_USE_PAIR_WEIGHT = True
LOC_PAIR_WEIGHT_MODE = "rms_geom"
LOC_PAIR_WEIGHT_EPS = 1e-6

# ===== soft-PHAT / multi-alpha SRP-PHAT =====
USE_SOFT_PHAT = True

# 单 alpha 模式使用该值；multi-alpha 模式开启后，该值仅作为打印和兼容保留
SOFT_PHAT_ALPHA = 0.65

# 多 alpha 融合开关：
# False -> 只使用 SOFT_PHAT_ALPHA
# True  -> 同时计算多个 alpha 下的 GCC 曲线，并融合后进入 SRP 搜索
USE_MULTI_ALPHA_SRP = True

# 建议先用 3 个 alpha，计算量约为单 alpha 的 3 倍。
# 若实时性还能接受，可改为 [0.30, 0.50, 0.65, 0.80, 1.00]
SOFT_PHAT_ALPHA_LIST = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# 多 alpha 融合权重。None 表示等权平均；也可以写成 [0.25, 0.50, 0.25]
SOFT_PHAT_ALPHA_WEIGHTS = None

# 是否对每个 alpha 得到的互相关曲线做幅值归一化后再融合。
# 建议开启，否则不同 alpha 下相关曲线幅值尺度不同，会导致某个 alpha 主导融合结果。
MULTI_ALPHA_NORMALIZE_EACH_CC = True
MULTI_ALPHA_NORMALIZE_FUSED_CC = True
GCC_EPS = 1e-12

USE_CNN_TDOA_SRP = True
TDOA_CNN_MODEL_PATH = r"../TDOA_Models_hhxx/tdoa_cnn.pt"
TDOA_CNN_NORM_PATH = r"../TDOA_Models_hhxx/tdoa_cnn_norm.npz"
TDOA_MAX_LAG = 48
TDOA_CNN_BATCH_SIZE = 128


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
DET_WIN_SEC = 1.2
DET_STEP_SEC = 0.6
DET_HISTORY_LEN = 6
DET_POSITIVE_NEED = 3
DET_HANGOVER_SEC = 2.0

UAV_CLASSIFY_THRESHOLD = 0.55
BAND_RATIO_THRESHOLD = 0.25
MIN_RMS_FOR_DET = 7e-4

# ===== 检测融合阈值 =====
DET_MIN_POS_CHANNELS = 6
DET_MIN_MEAN_PROB = 0.40
DET_MIN_MEAN_BAND_RATIO = 0.24
DET_FUSION_SCORE_TH = 12.0

# 路线B：无权重通道融合
DET_UNWEIGHTED_TOPK = 4
DET_MIN_TOPK_MEAN_PROB = 0.62
DET_MIN_TOPK_MEAN_BAND = 0.28

# ===== 实时定位参数 =====
LOC_WIN_SEC = 0.8
LOC_STEP_SEC = 0.4

# ===== 波束形成频带 =====
BF_LOW_HZ = 700.0
BF_HIGH_HZ = 2500.0
BF_FILTER_ORDER = 4

# ===== 降采样加速 =====
BF_PROC_FS = 16000
BF_SCORE_WIN_MS = 60.0

# ===== 全圆粗扫 =====
AZ_SCAN_COARSE_START = -180.0
AZ_SCAN_COARSE_END = 180.0
AZ_SCAN_COARSE_STEP = 10.0

EL_SCAN_COARSE_START = 5.0
EL_SCAN_COARSE_END = 60.0
EL_SCAN_COARSE_STEP = 5.0

# ===== 局部细扫 =====
AZ_REFINE_HALF_RANGE = 8.0
EL_REFINE_HALF_RANGE = 3.0
AZ_SCAN_FINE_STEP = 1.0
EL_SCAN_FINE_STEP = 0.5

# ===== 跟踪搜索 =====
TRACK_ENABLE = True
TRACK_HALF_RANGE_AZ = 6.0
TRACK_HALF_RANGE_EL = 2.0
TRACK_STEP_AZ = 0.5
TRACK_STEP_EL = 0.5
TRACK_LOST_TIMEOUT_SEC = 1.5

# ===== 半空间锁定 =====
HEMISPHERE_LOCK_ENABLE = True
HEMISPHERE_LOCK_HALF_RANGE_AZ = 20.0
HEMISPHERE_LOCK_STEP_AZ = 2.0
HEMISPHERE_LOCK_FORCE_GLOBAL_AFTER_REJECTS = 5

# ===== 候选连续性联合评分 =====
CANDIDATE_AZ_PENALTY = 0.0050
CANDIDATE_EL_PENALTY = 0.0040

# ===== 置信度 =====
BF_SCORE_MIN = 0.04
BF_PEAK_RATIO_MIN = 1.003
BF_PEAK_MARGIN_MIN = 0.003

TRACK_REACQUIRE_RATIO = 1.003
TRACK_REACQUIRE_MARGIN = 0.003

DEBUG_LOCATE_WITHOUT_STRICT_DET = True
LOC_KEEP_AFTER_DET_SEC = 3.0


GLOBAL_COARSE_TOPK = 2
GLOBAL_COARSE_MIN_SEP_AZ_DEG = 28.0
GLOBAL_COARSE_MIN_SEP_EL_DEG = 10.0

AZ_SMOOTH_HISTORY = 7
EL_SMOOTH_HISTORY = 7

# ===== 结果接收门控 =====
LOC_ACCEPT_PEAK_RATIO = 1.002
LOC_ACCEPT_PEAK_MARGIN = 0.002
LOC_ACCEPT_SCORE = 0.04

AZ_JUMP_REJECT_DEG = 20.0
AZ_JUMP_REJECT_HIGHCONF_DEG = 28.0
EL_JUMP_REJECT_DEG = 10.0
EL_JUMP_REJECT_HIGHCONF_DEG = 10.0

TRACK_HOLD_LAST_GOOD = False
LOWCONF_FOLLOW_GAIN = 0.20

LOWCONF_FOLLOW_GAIN_AZ = 0.15
LOWCONF_FOLLOW_GAIN_EL = 0.25


# ===== 打印/保存策略 =====
DET_PRINT_REJECT_LOC = True
CSV_SAVE_ONLY_CONFIDENT_LOC = False

# ===== 显示层 unwrap =====
DISPLAY_UNWRAP_ENABLE = False

PRINT_STREAM_STAT = True
PRINT_STARTUP_PROFILE = True

MODEL_PATH = r"..\CNN_Models_hhxx\gfcc.pt"
NPZ_PATH = r"..\outputs_hhxx\gfcc.npz"

FUSION_WEIGHT_NPZ = r"fusion_stats_out_cnn_gfcc_4_21\channel_fusion_weights.npz"
# 路线B：保持通道级检测，但不依赖外部融合权重文件
DET_USE_CHANNEL_FUSION = True
DET_REQUIRE_FUSION_FILE = False
DET_USE_UNWEIGHTED_CHANNEL_FUSION = True  #不依赖外部融合权重文件

DET_UNWEIGHTED_TOPK = 4
DET_MIN_TOPK_MEAN_PROB = 0.55
DET_MIN_TOPK_MEAN_BAND = 0.24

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

CSV_SAVE_PATH = "./save_traj_results/cnn_tdoa_srp_realtime_5_12_4.csv"
CSV_SAVE_ONLY_WHEN_DET_CONFIRMED = True
CSV_APPEND_TIMESTAMP_TO_NAME = False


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


def wrap_deg360(x):
    """
    将角度转换到 [0, 360) 范围。
    例如：
        -90  -> 270
        -45  -> 315
        0    -> 0
        90   -> 90
        180  -> 180
        360  -> 0
    """
    y = float(x) % 360.0
    if y < 0:
        y += 360.0
    return y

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


def correct_azimuth(az_raw):
    az = float(az_raw)
    if AZ_FLIP_SIGN:
        az = -az
    return wrap_deg180(az + AZ_OFFSET_DEG)


def correct_elevation(el_raw):
    el = float(el_raw)
    if EL_FLIP_SIGN:
        el = -el
    return clamp_el_deg(el + EL_OFFSET_DEG)


def unwrap_angle_near_prev(cur_deg, prev_deg):
    cands = [cur_deg - 360.0, cur_deg, cur_deg + 360.0]
    return min(cands, key=lambda x: abs(x - prev_deg))


def display_angle_from_prev(cur_deg, prev_disp_deg=None):
    cur = wrap_deg180(cur_deg)
    if (prev_disp_deg is None) or (not DISPLAY_UNWRAP_ENABLE):
        return cur
    return float(unwrap_angle_near_prev(cur, prev_disp_deg))


def is_loc_result_acceptable(bf, az_new, el_new, az_prev=None, el_prev=None):
    peak_ratio = float(bf.get("peak_ratio", 0.0))
    peak_margin = float(bf.get("peak_margin", 0.0))
    best_score = float(bf.get("best_score", 0.0))
    conf_ok = (
        best_score >= LOC_ACCEPT_SCORE
        and peak_ratio >= LOC_ACCEPT_PEAK_RATIO
        and peak_margin >= LOC_ACCEPT_PEAK_MARGIN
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
        if az_jump > 15.0:
            s -= 0.03 * (az_jump - 15.0)
    if prev_el is not None:
        el_jump = abs(float(c["el_refined"]) - float(prev_el))
        s -= CANDIDATE_EL_PENALTY * el_jump
        if el_jump > 10.0:
            s -= 0.02 * (el_jump - 10.0)
    return s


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
            return np.concatenate(
                [self.buf[:, start:], self.buf[:, :self.write_pos]], axis=1
            ).copy()

    def available(self):
        with self.lock:
            return int(self.valid)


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
        return np.stack(frames, axis=0).T


def build_mic_positions_xyz():
    pos = []
    rot = np.deg2rad(ARRAY_ROTATION_OFFSET_DEG)
    for spoke_idx in range(NUM_SPOKES):
        ang = (
            rot - 2.0 * np.pi * spoke_idx / NUM_SPOKES
            if ARRAY_CLOCKWISE
            else rot + 2.0 * np.pi * spoke_idx / NUM_SPOKES
        )
        c = np.cos(ang)
        s = np.sin(ang)
        for r in SPOKE_RADII_M:
            pos.append([r * c, r * s, 0.0])
    pos = np.asarray(pos, dtype=np.float64)
    pos_mapped = np.zeros_like(pos)
    for raw_ch, logical_ch in enumerate(CHANNEL_MAP):
        pos_mapped[raw_ch] = pos[logical_ch]
    return pos_mapped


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
        _, _, T = feat.shape
        mask = (torch.arange(T, device=feat.device)[None, :] < lengths[:, None]).float().unsqueeze(1)
        feat = feat * mask
        denom = mask.sum(dim=2).clamp(min=1.0)
        pooled = feat.sum(dim=2) / denom
        return self.classifier(pooled).squeeze(-1)


def framing_lengths_for_cls(sr):
    win_length = max(int(round(CLS_WIN_DUR * sr)), 16)
    hop_length = max(int(round(CLS_HOP_RATIO * win_length)), 1)
    return win_length, hop_length


def erb_filterbank(sr, n_fft, n_filters=40, fmin=50.0, fmax=4000.0):
    def hz_to_erb(f_hz):
        return 21.4 * np.log10(4.37e-3 * f_hz + 1.0)

    def erb_to_hz(erb):
        return (10 ** (erb / 21.4) - 1.0) / 4.37e-3

    n_freq_bins = n_fft // 2 + 1
    freqs = np.linspace(0, sr / 2, n_freq_bins)
    erb_min = hz_to_erb(max(0.0, fmin))
    erb_max = hz_to_erb(min(sr / 2, fmax))
    erb_pts = np.linspace(erb_min, erb_max, n_filters + 2)
    hz_pts = erb_to_hz(erb_pts)
    fb = np.zeros((n_filters, n_freq_bins), dtype=np.float32)
    for m in range(n_filters):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        left_slope = (freqs - f_left) / (f_center - f_left + 1e-12)
        right_slope = (f_right - freqs) / (f_right - f_center + 1e-12)
        fb[m, :] = np.maximum(0.0, np.minimum(left_slope, right_slope)).astype(np.float32)
    fb /= (fb.sum(axis=1, keepdims=True) + 1e-12)
    return fb


def gfcc_erb_frames(y, sr, n_gfcc=13, n_erb_filters=40, fmin=50.0, fmax=4000.0):
    from scipy.fft import dct
    win_length, hop_length = framing_lengths_for_cls(sr)
    n_fft = max(CLS_N_FFT, 1 << int(np.ceil(np.log2(win_length))))
    window = window_to_librosa(CLS_WINDOW)
    S = np.abs(
        librosa.stft(
            y=y,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=CLS_CENTER,
        )
    ) ** 2
    fb = erb_filterbank(sr, n_fft, n_erb_filters, fmin, fmax)
    E = np.maximum(fb @ S, 1e-10)
    logE = np.log(E).T
    return dct(logE, type=2, axis=1, norm="ortho")[:, :n_gfcc].astype(np.float32)



class TDOACNN(nn.Module):
    def __init__(self, n_alpha, n_lags, base_channels=32, dropout=0.2):
        super().__init__()
        c = int(base_channels)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(c, c * 2, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c * 2), nn.ReLU(inplace=True), nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(c * 2, c * 2, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c * 2), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, int(n_lags)))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear((c * 2) * int(n_lags), 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, int(n_lags)),
        )

    def forward(self, x):
        z = self.encoder(x)
        z = self.pool(z)
        return self.head(z)


TDOA_CNN_RUNTIME = {"model": None, "device": None, "mu": None, "sd": None, "n_alpha": None, "n_lags": None}


def load_tdoa_cnn_runtime():
    global TDOA_CNN_RUNTIME
    if not USE_CNN_TDOA_SRP:
        return False
    model_path = Path(TDOA_CNN_MODEL_PATH)
    norm_path = Path(TDOA_CNN_NORM_PATH)
    if (not model_path.exists()) or (not norm_path.exists()):
        print(f"[WARN] CNN-TDOA disabled: model exists={model_path.exists()}, norm exists={norm_path.exists()}", flush=True)
        return False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(model_path), map_location=device)
    norm = np.load(str(norm_path), allow_pickle=True)
    n_alpha = int(ckpt.get("n_alpha", norm.get("n_alpha", len(SOFT_PHAT_ALPHA_LIST))))
    n_lags = int(ckpt.get("n_lags", norm.get("n_lags", 2 * TDOA_MAX_LAG + 1)))
    base_channels = int(ckpt.get("base_channels", 32))
    dropout = float(ckpt.get("dropout", 0.2))
    if n_lags != 2 * TDOA_MAX_LAG + 1:
        raise RuntimeError(f"TDOA_MAX_LAG mismatch: model n_lags={n_lags}, current TDOA_MAX_LAG={TDOA_MAX_LAG}")
    model = TDOACNN(n_alpha=n_alpha, n_lags=n_lags, base_channels=base_channels, dropout=dropout).to(device)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    mu = norm["mu"].astype(np.float32)
    sd = norm["sd"].astype(np.float32)
    sd[sd < 1e-6] = 1.0
    if mu.shape != (n_alpha, n_lags):
        raise RuntimeError(f"TDOA norm shape mismatch: mu.shape={mu.shape}, expected={(n_alpha, n_lags)}")
    if n_alpha != len(SOFT_PHAT_ALPHA_LIST):
        print(f"[WARN] model n_alpha={n_alpha}, alpha list length={len(SOFT_PHAT_ALPHA_LIST)}", flush=True)
    TDOA_CNN_RUNTIME = {"model": model, "device": device, "mu": mu, "sd": sd, "n_alpha": n_alpha, "n_lags": n_lags}
    print(f"[TDOA-CNN] loaded: {model_path} | device={device} | n_alpha={n_alpha} | n_lags={n_lags}", flush=True)
    return True


class UAVClassifier:
    def __init__(self, model_path, npz_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d = np.load(npz_path, allow_pickle=True)
        self.mu_frame = d["mu_frame"].astype(np.float32)
        self.sd_frame = d["sd_frame"].astype(np.float32)
        self.sd_frame[self.sd_frame < 1e-9] = 1.0
        in_dim = int(self.mu_frame.shape[0])
        self.model = CNN1DClassifier(in_dim=in_dim, channels=CNN_CHANNELS, dropout=CNN_DROPOUT).to(self.device)
        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def extract_feature(self, mono, sr):
        y = mono.astype(np.float32)
        if CLS_USE_BANDPASS:
            y = bandpass_filter(y, sr, CLS_BP_LO, CLS_BP_HI, order=BF_FILTER_ORDER)
        if CLS_USE_PREEMPH:
            y = preemphasis(y, CLS_PREEMPH)
        F = gfcc_erb_frames(y, sr, n_gfcc=13, n_erb_filters=40, fmin=50.0, fmax=4000.0).astype(np.float32)
        ok = np.isfinite(F).all(axis=1)
        F = F[ok]
        if F.shape[0] < 3:
            return None
        if F.shape[1] != self.mu_frame.shape[0]:
            raise ValueError(f"特征维度不匹配: F.shape={F.shape}, mu_frame.shape={self.mu_frame.shape}")
        return ((F - self.mu_frame) / self.sd_frame).astype(np.float32)

    @torch.no_grad()
    def predict_prob(self, mono, sr):
        Fz = self.extract_feature(mono, sr)
        if Fz is None:
            return 0.0, {"reason": "bad_feature"}
        x = torch.tensor(Fz[None, :, :], dtype=torch.float32, device=self.device)
        lengths = torch.tensor([Fz.shape[0]], dtype=torch.long, device=self.device)
        prob = torch.sigmoid(self.model(x, lengths)).item()
        return float(prob), {"n_frames": int(Fz.shape[0])}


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
    sel = np.argsort(rg)[::-1][:min(CLS_TOPK, len(rg))]
    xg = xg[sel]

    # 先做通道内单位化，再求平均
    xg = xg / (np.sqrt(np.mean(xg * xg, axis=1, keepdims=True) + 1e-12))
    mono = np.mean(xg, axis=0).astype(np.float32)
    mono = mono * CLS_FIXED_SCALE

    # ===== 新增：mono 路径专属 RMS 归一化 =====
    if MONO_FALLBACK_USE_RMS_NORM and DET_USE_RMS_NORM:
        mono_rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        if mono_rms > 1e-8:
            gain = DET_RMS_TARGET / mono_rms
            gain = float(np.clip(gain, DET_RMS_GAIN_MIN, DET_RMS_GAIN_MAX))
            mono = mono * gain

    return mono.astype(np.float32)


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
    mask = (fixed_good_mask.copy() & manual_mask) if (fixed_good_mask is not None and STARTUP_REQUIRE_FIXED_MASK) else manual_mask
    if int(np.sum(mask)) <= 0:
        mask = manual_mask
    return mask


def select_detection_channels(frame_32ch, fs, ch_mask, max_det_channels):
    use_channels = np.where(ch_mask)[0].tolist()
    if len(use_channels) <= max_det_channels or DET_SELECT_MODE == "all":
        return use_channels
    x = frame_32ch.astype(np.float32, copy=False)
    x = x - np.mean(x, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
    cand = np.array(use_channels, dtype=int)
    return cand[np.argsort(rms[cand])[::-1][:max_det_channels]].tolist()


def preprocess_single_detection_channel(sig, fs):
    y = np.asarray(sig, dtype=np.float32).copy()
    y = y - np.mean(y)
    y = y * CLS_FIXED_SCALE

    if DET_USE_RMS_NORM:
        rms = float(np.sqrt(np.mean(y * y) + 1e-12))
        if rms > 1e-8:
            gain = DET_RMS_TARGET / rms
            gain = float(np.clip(gain, DET_RMS_GAIN_MIN, DET_RMS_GAIN_MAX))
            y = y * gain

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
    ok = (prob >= UAV_CLASSIFY_THRESHOLD) and (band_ratio >= BAND_RATIO_THRESHOLD)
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
            "ok": False,
            "reason": "classifier_off",
            "prob": 0.0,
            "band_ratio": 0.0,
            "peakiness_db": 0.0,
            "rms": 0.0,
            "fusion_score": 0.0,
            "pos_channels": 0,
            "used_channels": 0,
            "det_mode": "fusion_off",
        }

    # ===== 路线B：始终走通道级检测 =====
    ch_mask = build_detection_channel_mask(fixed_good_mask=fixed_good_mask)
    use_channels = select_detection_channels(frame_32ch, fs, ch_mask, MAX_DET_CHANNELS)

    if len(use_channels) <= 0:
        return {
            "ok": False,
            "reason": "no_det_channel",
            "prob": 0.0,
            "band_ratio": 0.0,
            "peakiness_db": 0.0,
            "rms": 0.0,
            "fusion_score": 0.0,
            "pos_channels": 0,
            "used_channels": 0,
            "det_mode": "channel_fusion",
        }

    probs, bands, peaks, rms_list = [], [], [], []
    pos_channels = 0
    det_debug_rows = []

    for ch in use_channels:
        det = detect_one_channel_with_cnn(classifier, frame_32ch[ch], fs)

        probs.append(det["prob"])
        bands.append(det["band_ratio"])
        peaks.append(det["peakiness_db"])
        rms_list.append(det["rms"])

        det_debug_rows.append({
            "ch": int(ch),
            "prob": float(det["prob"]),
            "band": float(det["band_ratio"]),
            "peak": float(det["peakiness_db"]),
            "rms": float(det["rms"]),
            "y_hat": int(det["y_hat"]),
        })

        if det["y_hat"] == 1:
            pos_channels += 1

    mean_prob = float(np.mean(probs)) if probs else 0.0
    mean_band = float(np.mean(bands)) if bands else 0.0
    mean_peak = float(np.mean(peaks)) if peaks else 0.0
    mean_rms = float(np.mean(rms_list)) if rms_list else 0.0

    # ===== 无权重融合：看最可信的 top-k 通道，而不是全体平均 =====
    topk = min(DET_UNWEIGHTED_TOPK, len(det_debug_rows))
    rows_sorted = sorted(det_debug_rows, key=lambda x: x["prob"], reverse=True)
    top_rows = rows_sorted[:topk]

    topk_mean_prob = float(np.mean([r["prob"] for r in top_rows])) if top_rows else 0.0
    topk_mean_band = float(np.mean([r["band"] for r in top_rows])) if top_rows else 0.0

    # 这里把 fusion_score 用作“无权重计分”，方便打印
    fusion_score = float(pos_channels)

    ok = (
        pos_channels >= DET_MIN_POS_CHANNELS
        and topk_mean_prob >= DET_MIN_TOPK_MEAN_PROB
        and topk_mean_band >= DET_MIN_TOPK_MEAN_BAND
        and mean_rms >= MIN_RMS_FOR_DET
    )

    if DEBUG_DET_CHANNEL_DETAILS:
        dbg = " | ".join(
            [
                f'ch{r["ch"]}:p={r["prob"]:.2f},b={r["band"]:.2f},pk={r["peak"]:.1f},r={r["rms"]:.4f},y={r["y_hat"]}'
                for r in rows_sorted
            ]
        )
        print(f"[DET-CH] use_channels={use_channels} | {dbg}", flush=True)
        print(
            f"[DET-FUSE] pos={pos_channels}/{len(use_channels)} | "
            f"topk_mean_prob={topk_mean_prob:.3f} | topk_mean_band={topk_mean_band:.3f} | "
            f"mean_prob={mean_prob:.3f} | mean_band={mean_band:.3f}",
            flush=True,
        )

    return {
        "ok": bool(ok),
        "reason": "ok" if ok else "gate_reject",
        "prob": topk_mean_prob,              # 打印时更能反映“最可信通道”的状态
        "band_ratio": topk_mean_band,
        "peakiness_db": mean_peak,
        "rms": mean_rms,
        "fusion_score": fusion_score,
        "pos_channels": int(pos_channels),
        "used_channels": int(len(use_channels)),
        "det_mode": "channel_fusion_unweighted",
    }


def compute_loc_bandpassed(frame_32ch, fs):
    x = frame_32ch.astype(np.float32, copy=True)
    x = x - np.mean(x, axis=1, keepdims=True)
    return np.asarray(
        [
            bandpass_filter(x[ch], fs, BF_LOW_HZ, BF_HIGH_HZ, order=BF_FILTER_ORDER).astype(np.float32)
            for ch in range(x.shape[0])
        ],
        dtype=np.float32,
    )


def build_startup_fixed_mask(rms_profiles):
    rms_profiles = np.asarray(rms_profiles, dtype=np.float64)
    rms_med = np.median(rms_profiles, axis=0)
    manual_mask = np.ones(NUM_CHANNELS, dtype=bool)
    for ch in MANUAL_DISABLED_CHANNELS:
        if 0 <= ch < NUM_CHANNELS:
            manual_mask[ch] = False
    global_med = float(np.median(rms_med[manual_mask])) if np.any(manual_mask) else float(np.median(rms_med))
    global_med = global_med if global_med >= 1e-12 else 1.0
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


def preprocess_event_frame(frame_32ch, fs, fixed_good_mask=None):   ##  代码先对 32 通道信号做定位频带滤波
    x_full = compute_loc_bandpassed(frame_32ch, fs)
    rms_full = np.sqrt(np.mean(x_full * x_full, axis=1) + 1e-12)
    manual_mask = np.ones(NUM_CHANNELS, dtype=bool)
    for ch in MANUAL_DISABLED_CHANNELS:
        if 0 <= ch < NUM_CHANNELS:
            manual_mask[ch] = False

    if USE_FIXED_LOC_CHANNELS and (fixed_good_mask is not None):
        good_mask = fixed_good_mask.copy() & manual_mask
        if int(np.sum(good_mask)) < LOC_FIXED_MIN_CHANNELS:
            med = np.median(rms_full[manual_mask]) + 1e-12 if np.any(manual_mask) else np.median(rms_full) + 1e-12
            good_mask = (rms_full <= (LOC_BAD_CH_RMS_RATIO * med)) & (rms_full > 1e-5) & manual_mask
    else:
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

    if USE_DYNAMIC_LOC_TOPK:
        good_idx = np.where(good_mask)[0]
        if len(good_idx) > MAX_LOC_CHANNELS:
            sel_idx = good_idx[np.argsort(rms_full[good_idx])[::-1][:MAX_LOC_CHANNELS]]
            limited_mask = np.zeros_like(good_mask, dtype=bool)
            limited_mask[sel_idx] = True
            good_mask = limited_mask

    x = x_full[good_mask]
    if ENABLE_CHANNEL_NORMALIZE and x.shape[0] > 0:
        x = x / (np.sqrt(np.mean(x * x, axis=1, keepdims=True) + CHANNEL_NORM_EPS))
    x, proc_fs = decimate_for_bf(x, fs, BF_PROC_FS)
    return x.astype(np.float32), good_mask, float(proc_fs), rms_full


def steering_delays_samples_xyz(mic_pos_xyz, az_deg, el_deg, fs, sound_speed=SOUND_SPEED):      ##根据方位角和俯仰角构建三维方向向量
    az = np.deg2rad(wrap_deg180(az_deg))
    el = np.deg2rad(clamp_el_deg(el_deg))
    u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    tau = STEERING_DELAY_SIGN * (mic_pos_xyz @ u) / float(sound_speed)
    tau = tau - np.min(tau)
    return tau * float(fs)


def _next_pow2(n):
    n_fft = 1
    while n_fft < int(n):
        n_fft <<= 1
    return n_fft


def _validate_alpha_list():
    """Return normalized alpha list and fusion weights.

    alpha controls the strength of PHAT weighting:
        alpha = 0   -> no PHAT whitening, keeps cross-spectrum magnitude
        alpha = 1   -> standard PHAT
        0 < alpha < 1 -> soft-PHAT
    """
    if USE_MULTI_ALPHA_SRP:
        alphas = [float(a) for a in SOFT_PHAT_ALPHA_LIST]
        if len(alphas) <= 0:
            alphas = [float(SOFT_PHAT_ALPHA)]
    else:
        alphas = [float(SOFT_PHAT_ALPHA)]

    alphas = [float(np.clip(a, 0.0, 1.0)) for a in alphas]

    if SOFT_PHAT_ALPHA_WEIGHTS is None:
        weights = np.ones(len(alphas), dtype=np.float64)
    else:
        weights = np.asarray(SOFT_PHAT_ALPHA_WEIGHTS, dtype=np.float64)
        if len(weights) != len(alphas):
            raise ValueError(
                f"SOFT_PHAT_ALPHA_WEIGHTS length mismatch: "
                f"len(weights)={len(weights)}, len(alphas)={len(alphas)}"
            )
        weights = np.maximum(weights, 0.0)
        if np.sum(weights) <= 1e-12:
            weights = np.ones(len(alphas), dtype=np.float64)

    weights = weights / (np.sum(weights) + 1e-12)
    return alphas, weights


def gcc_phat_corr(sig_i, sig_j, n_fft=None, eps=GCC_EPS, alpha=SOFT_PHAT_ALPHA):
    """Compute one GCC / soft-PHAT correlation curve for a microphone pair.

    This function keeps the original single-alpha behavior. Multi-alpha fusion is
    implemented in gcc_multi_alpha_corr() so that the downstream SRP code can
    still use a single fused correlation curve per pair.
    """
    sig_i = np.asarray(sig_i, dtype=np.float32)
    sig_j = np.asarray(sig_j, dtype=np.float32)
    n = len(sig_i) + len(sig_j)
    if n_fft is None:
        n_fft = _next_pow2(n)

    Xi = np.fft.rfft(sig_i, n=n_fft)
    Xj = np.fft.rfft(sig_j, n=n_fft)
    G = Xi * np.conj(Xj)

    if USE_SOFT_PHAT:
        # alpha=1 is standard PHAT; alpha<1 is soft-PHAT.
        G = G / ((np.abs(G) ** float(alpha)) + eps)
    else:
        # Original PHAT branch.
        G = G / (np.abs(G) + eps)

    cc = np.fft.irfft(G, n=n_fft)
    cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))
    center = len(cc_shifted) // 2
    return cc_shifted.astype(np.float32), int(center)


def gcc_multi_alpha_corr(sig_i, sig_j, n_fft=None, eps=GCC_EPS):    ## 对多个 alpha 分别计算
    """Compute fused multi-alpha GCC-PHAT correlation curve.

    For each microphone pair, several soft-PHAT alpha values are evaluated:
        G_alpha = G / |G|^alpha
    The resulting correlation curves are optionally normalized and then fused by
    weighted averaging. The output remains a single correlation curve, so the
    existing SRP grid search code can be reused directly.
    """
    sig_i = np.asarray(sig_i, dtype=np.float32)
    sig_j = np.asarray(sig_j, dtype=np.float32)
    n = len(sig_i) + len(sig_j)
    if n_fft is None:
        n_fft = _next_pow2(n)

    alphas, alpha_weights = _validate_alpha_list()

    Xi = np.fft.rfft(sig_i, n=n_fft)
    Xj = np.fft.rfft(sig_j, n=n_fft)
    G0 = Xi * np.conj(Xj)
    G_abs = np.abs(G0)

    cc_fused = None
    center = None

    for alpha, aw in zip(alphas, alpha_weights):
        if USE_SOFT_PHAT:
            G = G0 / ((G_abs ** float(alpha)) + eps)
        else:
            G = G0 / (G_abs + eps)

        cc = np.fft.irfft(G, n=n_fft)
        cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))

        if MULTI_ALPHA_NORMALIZE_EACH_CC:
            cc_shifted = cc_shifted / (np.max(np.abs(cc_shifted)) + eps)

        if cc_fused is None:
            cc_fused = float(aw) * cc_shifted
            center = len(cc_shifted) // 2
        else:
            cc_fused += float(aw) * cc_shifted

    if MULTI_ALPHA_NORMALIZE_FUSED_CC:
        cc_fused = cc_fused / (np.max(np.abs(cc_fused)) + eps)

    return cc_fused.astype(np.float32), int(center)



def gcc_multi_alpha_feature_fixed_lag(sig_i, sig_j, n_fft=None, eps=GCC_EPS, max_lag=TDOA_MAX_LAG):
    sig_i = np.asarray(sig_i, dtype=np.float32)
    sig_j = np.asarray(sig_j, dtype=np.float32)
    n = len(sig_i) + len(sig_j)
    if n_fft is None:
        n_fft = _next_pow2(n)
    alphas, _ = _validate_alpha_list()
    Xi = np.fft.rfft(sig_i, n=n_fft)
    Xj = np.fft.rfft(sig_j, n=n_fft)
    G0 = Xi * np.conj(Xj)
    G_abs = np.abs(G0)
    rows = []
    for alpha in alphas:
        G = G0 / ((G_abs ** float(alpha)) + eps) if USE_SOFT_PHAT else G0 / (G_abs + eps)
        cc = np.fft.irfft(G, n=n_fft)
        cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))
        center = len(cc_shifted) // 2
        lo = center - int(max_lag)
        hi = center + int(max_lag) + 1
        row = np.zeros(2 * int(max_lag) + 1, dtype=np.float32)
        src_lo, src_hi = max(lo, 0), min(hi, len(cc_shifted))
        dst_lo = src_lo - lo
        if src_hi > src_lo:
            row[dst_lo:dst_lo + (src_hi - src_lo)] = cc_shifted[src_lo:src_hi]
        if MULTI_ALPHA_NORMALIZE_EACH_CC:
            row = row / (np.max(np.abs(row)) + eps)
        rows.append(row.astype(np.float32))
    return np.stack(rows, axis=0).astype(np.float32)


def select_tdoa_cnn_pairs(c, mic_pos_xyz=None):
    """
    为 CNN-TDOA 选择部分麦克风对，减少计算量。

    c: 当前参与定位的通道数，不一定是 32，可能是 8 或 16。
    mic_pos_xyz: 当前 good_mask 后的麦克风坐标，shape=[c,3]。
    """
    pairs_all = list(itertools.combinations(range(c), 2))

    if TDOA_CNN_PAIR_MODE == "all":
        return pairs_all

    max_pairs = int(TDOA_CNN_MAX_PAIRS)
    if max_pairs <= 0 or max_pairs >= len(pairs_all):
        return pairs_all

    if TDOA_CNN_PAIR_MODE == "long_baseline" and mic_pos_xyz is not None:
        scored = []
        for i, j in pairs_all:
            d = float(np.linalg.norm(mic_pos_xyz[i] - mic_pos_xyz[j]))
            scored.append((d, i, j))

        scored.sort(reverse=True)
        return [(i, j) for _, i, j in scored[:max_pairs]]

    return pairs_all[:max_pairs]

@torch.no_grad()
@torch.no_grad()
def build_cnn_tdoa_srp_cache(x, pair_weights_ch=None, mic_pos_xyz=None):
    runtime = TDOA_CNN_RUNTIME
    model = runtime.get("model")
    if model is None:
        raise RuntimeError("CNN-TDOA runtime is not loaded")

    c, _ = x.shape

    if pair_weights_ch is None:
        pair_weights_ch = np.ones(c, dtype=np.float64)
    else:
        pair_weights_ch = np.asarray(pair_weights_ch, dtype=np.float64)
        if len(pair_weights_ch) != c:
            raise ValueError("pair_weights_ch length mismatch")

    n_fft = _next_pow2(2 * x.shape[1])

    # 原来是全部 pair；现在改成可控数量的 pair
    pairs_all = select_tdoa_cnn_pairs(c, mic_pos_xyz=mic_pos_xyz)

    features, pair_weights = [], []
    mu, sd = runtime["mu"], runtime["sd"]

    for i, j in pairs_all:
        R = gcc_multi_alpha_feature_fixed_lag(
            x[i],
            x[j],
            n_fft=n_fft,
            max_lag=TDOA_MAX_LAG
        )

        if R.shape != mu.shape:
            raise RuntimeError(
                f"CNN-TDOA feature shape mismatch: R.shape={R.shape}, norm.shape={mu.shape}"
            )

        features.append(((R - mu) / sd).astype(np.float32))

        wi, wj = float(pair_weights_ch[i]), float(pair_weights_ch[j])
        if LOC_PAIR_WEIGHT_MODE == "uniform":
            w = 1.0
        elif LOC_PAIR_WEIGHT_MODE == "rms_mean":
            w = 0.5 * (wi + wj)
        elif LOC_PAIR_WEIGHT_MODE == "rms_geom":
            w = np.sqrt(max(wi, 0.0) * max(wj, 0.0))
        else:
            raise ValueError(f"Unknown LOC_PAIR_WEIGHT_MODE: {LOC_PAIR_WEIGHT_MODE}")

        pair_weights.append(float(w))

    curves = []
    device = runtime["device"]
    bs = int(max(1, TDOA_CNN_BATCH_SIZE))

    if len(features) > 0:
        features_np = np.stack(features, axis=0)[:, None, :, :].astype(np.float32)

        with torch.inference_mode():
            for st in range(0, len(features_np), bs):
                xb = torch.from_numpy(features_np[st:st + bs]).to(device, non_blocking=True)
                logits = model(xb)
                prob = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)
                curves.extend([p for p in prob])

    centers = [int(TDOA_MAX_LAG)] * len(pairs_all)
    pair_weights = np.maximum(np.asarray(pair_weights, dtype=np.float64), LOC_PAIR_WEIGHT_EPS)

    return pairs_all, curves, centers, pair_weights


def build_srp_phat_cache(x, pair_weights_ch=None, mic_pos_xyz=None):
    if USE_CNN_TDOA_SRP and TDOA_CNN_RUNTIME.get("model") is not None:
        return build_cnn_tdoa_srp_cache(
    x,
    pair_weights_ch=pair_weights_ch,
    mic_pos_xyz=mic_pos_xyz
)

    c, _ = x.shape
    pairs, corrs, centers, pair_weights = [], [], [], []
    if pair_weights_ch is None:
        pair_weights_ch = np.ones(c, dtype=np.float64)
    else:
        pair_weights_ch = np.asarray(pair_weights_ch, dtype=np.float64)
        if len(pair_weights_ch) != c:
            raise ValueError("pair_weights_ch length mismatch")

    # All pairs use the same FFT length, which avoids repeatedly computing it.
    n_fft = _next_pow2(2 * x.shape[1])

    for i, j in itertools.combinations(range(c), 2): #枚举所有的麦克风对
        if USE_MULTI_ALPHA_SRP:
            cc, center = gcc_multi_alpha_corr(x[i], x[j], n_fft=n_fft)
        else:
            cc, center = gcc_phat_corr(x[i], x[j], n_fft=n_fft, alpha=SOFT_PHAT_ALPHA)

        pairs.append((i, j))
        corrs.append(cc)
        centers.append(center)

        wi = float(pair_weights_ch[i])
        wj = float(pair_weights_ch[j])
        if LOC_PAIR_WEIGHT_MODE == "uniform":
            w = 1.0
        elif LOC_PAIR_WEIGHT_MODE == "rms_mean":
            w = 0.5 * (wi + wj)
        elif LOC_PAIR_WEIGHT_MODE == "rms_geom":
            w = np.sqrt(max(wi, 0.0) * max(wj, 0.0))
        else:
            raise ValueError(f"Unknown LOC_PAIR_WEIGHT_MODE: {LOC_PAIR_WEIGHT_MODE}")
        pair_weights.append(float(w))

    pair_weights = np.maximum(np.asarray(pair_weights, dtype=np.float64), LOC_PAIR_WEIGHT_EPS)
    return pairs, corrs, centers, pair_weights


def srp_phat_score_for_azel_from_cache(pairs, corrs, centers, pair_weights, fs, mic_pos_xyz, channel_delay_samples, az_deg, el_deg):        ##计算候选方向下每个麦克风的理论延迟
    delays = steering_delays_samples_xyz(mic_pos_xyz, az_deg, el_deg, fs)
    delays = delays + np.asarray(channel_delay_samples) * (fs / SAMPLE_RATE)
    score = 0.0
    weight_sum = 0.0
    for (i, j), cc, center, w in zip(pairs, corrs, centers, pair_weights):
        lag_idx = int(round(center + (delays[i] - delays[j])))       ##  从对应的相关曲线 cc[lag_idx] 取值并加权累加
        if 0 <= lag_idx < len(cc):
            score += float(w) * float(cc[lag_idx])   #  累加所有麦克风对的响应
            weight_sum += float(w)
    if weight_sum <= 0.0:
        return -1e9
    return float(score / weight_sum)


def parabolic_refine_1d(grid, values, idx):
    idx = int(idx)
    if idx <= 0 or idx >= len(grid) - 1:
        return float(grid[idx])
    y1, y2, y3 = float(values[idx - 1]), float(values[idx]), float(values[idx + 1])
    denom = (y1 - 2.0 * y2 + y3)
    if abs(denom) < 1e-12:
        return float(grid[idx])
    delta = 0.5 * (y1 - y3) / denom
    return float(grid[idx] + delta * float(grid[1] - grid[0]))


def eval_azel_grid(x, fs, mic_pos_xyz, channel_delay_samples, az_grid, el_grid, srp_cache=None): ## 遍历所有候选俯仰角和方位角
    scores = np.zeros((len(el_grid), len(az_grid)), dtype=np.float64)
    best_score = -1e18
    best_iaz = 0
    best_iel = 0
    if srp_cache is None:
        pairs, corrs, centers, pair_weights = build_srp_phat_cache(x)
    else:
        pairs, corrs, centers, pair_weights = srp_cache
    for ie, el in enumerate(el_grid):       #   扫描 az/el 网格，找最大响应点
        for ia, az in enumerate(az_grid):
            score = srp_phat_score_for_azel_from_cache(
                pairs, corrs, centers, pair_weights, fs, mic_pos_xyz, channel_delay_samples, az, el
            )
            scores[ie, ia] = score
            if score > best_score:
                best_score = score
                best_iaz = ia
                best_iel = ie
    return scores, best_score, best_iaz, best_iel


def compute_peak_metrics_2d(scores2d, best_iel, best_iaz):
    flat = scores2d.ravel()
    order = np.argsort(flat)[::-1]
    best_idx_flat = int(best_iel) * scores2d.shape[1] + int(best_iaz)
    best_score = float(scores2d[int(best_iel), int(best_iaz)])
    second_score = 0.0
    for idx in order:
        if int(idx) != best_idx_flat:
            second_score = float(flat[idx])
            break
    peak_ratio = safe_div(best_score, second_score)
    peak_margin = safe_div(best_score - second_score, abs(best_score) + 1e-12)
    return best_score, second_score, peak_ratio, peak_margin


def refine_2d_peak(scores2d, az_grid, el_grid, best_iel, best_iaz):
    az_refined = float(az_grid[best_iaz])
    el_refined = float(el_grid[best_iel])
    if 0 < best_iaz < len(az_grid) - 1:
        az_refined = parabolic_refine_1d(az_grid, scores2d[best_iel, :], best_iaz)
    if 0 < best_iel < len(el_grid) - 1:
        el_refined = parabolic_refine_1d(el_grid, scores2d[:, best_iaz], best_iel)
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
    grid = np.arange(
        float(center_deg) - float(half_range_deg),
        float(center_deg) + float(half_range_deg) + 0.5 * step_deg,
        step_deg,
        dtype=np.float64,
    )
    if wrap:
        grid = np.array([wrap_deg180(x) for x in grid], dtype=np.float64)
    if lo is not None or hi is not None:
        lo = -np.inf if lo is None else lo
        hi = np.inf if hi is None else hi
        grid = np.clip(grid, lo, hi)
        grid = np.unique(np.round(grid, 10))
    return grid


def build_candidate_from_local_2d(x, fs, mic_pos_xyz, ch_delay, good_mask, center_az, center_el, half_az, half_el, step_az, step_el, search_mode, srp_cache=None):
    az_grid = make_local_grid_1d(center_az, half_az, step_az, wrap=True)
    el_grid = make_local_grid_1d(center_el, half_el, step_el, wrap=False, lo=0.0, hi=90.0)
    scores2d, _, best_iaz, best_iel = eval_azel_grid(x, fs, mic_pos_xyz, ch_delay, az_grid, el_grid, srp_cache=srp_cache)
    az_refined, el_refined = refine_2d_peak(scores2d, az_grid, el_grid, best_iel, best_iaz)
    best_score, second_score, peak_ratio, peak_margin = compute_peak_metrics_2d(scores2d, best_iel, best_iaz)
    confident = (
        best_score >= BF_SCORE_MIN
        and peak_ratio >= BF_PEAK_RATIO_MIN
        and peak_margin >= BF_PEAK_MARGIN_MIN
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
        "method": "cnn_tdoa_srp" if (USE_CNN_TDOA_SRP and TDOA_CNN_RUNTIME.get("model") is not None) else ("multi_alpha_srp_phat" if USE_MULTI_ALPHA_SRP else "srp_phat"),
    }


def build_global_or_locked_candidates(x, fs, mic_pos_xyz, ch_delay, good_mask, prev_az=None, prev_el=None, force_global=False, srp_cache=None):
    el_grid = np.arange(
        EL_SCAN_COARSE_START,
        EL_SCAN_COARSE_END + 0.5 * EL_SCAN_COARSE_STEP,
        EL_SCAN_COARSE_STEP,
        dtype=np.float64,
    )
    if HEMISPHERE_LOCK_ENABLE and (prev_az is not None) and (not force_global):
        az_grid = make_local_grid_1d(prev_az, HEMISPHERE_LOCK_HALF_RANGE_AZ, HEMISPHERE_LOCK_STEP_AZ, wrap=True)
        coarse_mode = "hemi_lock"
    else:
        az_grid = np.arange(
            AZ_SCAN_COARSE_START,
            AZ_SCAN_COARSE_END + 0.5 * AZ_SCAN_COARSE_STEP,
            AZ_SCAN_COARSE_STEP,
            dtype=np.float64,
        )
        coarse_mode = "global"

    scores2d, _, _, _ = eval_azel_grid(x, fs, mic_pos_xyz, ch_delay, az_grid, el_grid, srp_cache=srp_cache)
    coarse_idx_list = extract_top_indices_2d(
        scores2d,
        az_grid,
        el_grid,
        topk=GLOBAL_COARSE_TOPK,
        min_sep_az=GLOBAL_COARSE_MIN_SEP_AZ_DEG,
        min_sep_el=GLOBAL_COARSE_MIN_SEP_EL_DEG,
    )
    candidates = []
    for ie, ia in coarse_idx_list:
        candidates.append(
            build_candidate_from_local_2d(
                x,
                fs,
                mic_pos_xyz,
                ch_delay,
                good_mask,
                float(az_grid[ia]),
                float(el_grid[ie]),
                AZ_REFINE_HALF_RANGE,
                EL_REFINE_HALF_RANGE,
                AZ_SCAN_FINE_STEP,
                EL_SCAN_FINE_STEP,
                coarse_mode,
                srp_cache=srp_cache,
            )
        )
    return candidates


def srp_phat_localize_azel_realtime(frame_32ch, fs, mic_pos_xyz_full, fixed_good_mask=None, track_center_az=None, track_center_el=None, track_mode=False, prev_good_az=None, prev_good_el=None, force_global_reacquire=False):  ##环形缓存取定位窗口
    x, good_mask, proc_fs, rms_full = preprocess_event_frame(frame_32ch, fs, fixed_good_mask=fixed_good_mask)
    mic_pos_xyz = mic_pos_xyz_full[good_mask]
    ch_delay = np.asarray(CHANNEL_DELAY_SAMPLES, dtype=np.float64)[good_mask]

    if x.shape[0] < MIN_GOOD_CHANNELS or x.shape[1] < int(0.04 * proc_fs):
        return None, {
            "confident": False,
            "reason": "too_short_or_too_few_channels",
            "num_good_ch": int(x.shape[0]),
            "proc_fs": float(proc_fs),
            "method": "cnn_tdoa_srp" if (USE_CNN_TDOA_SRP and TDOA_CNN_RUNTIME.get("model") is not None) else ("multi_alpha_srp_phat" if USE_MULTI_ALPHA_SRP else "srp_phat"),
        }

    rms_good = np.asarray(rms_full[good_mask], dtype=np.float64)
    if LOC_USE_PAIR_WEIGHT:
        rms_good = rms_good / (np.max(rms_good) + LOC_PAIR_WEIGHT_EPS)
        pair_weights_ch = np.maximum(rms_good, LOC_PAIR_WEIGHT_EPS)
    else:
        pair_weights_ch = np.ones(len(rms_good), dtype=np.float64)

    srp_cache = build_srp_phat_cache(
    x,
    pair_weights_ch=pair_weights_ch,
    mic_pos_xyz=mic_pos_xyz
)

    if track_mode and (track_center_az is not None) and (track_center_el is not None):
        track_cand = build_candidate_from_local_2d(
            x,
            proc_fs,
            mic_pos_xyz,
            ch_delay,
            good_mask,
            track_center_az,
            track_center_el,
            TRACK_HALF_RANGE_AZ,
            TRACK_HALF_RANGE_EL,
            TRACK_STEP_AZ,
            TRACK_STEP_EL,
            "track",
            srp_cache=srp_cache,
        )
        track_ok = (
            track_cand["best_score"] >= BF_SCORE_MIN
            and track_cand["peak_ratio"] >= TRACK_REACQUIRE_RATIO
            and track_cand["peak_margin"] >= TRACK_REACQUIRE_MARGIN
        )
        if track_ok:
            return (track_cand["az_refined"], track_cand["el_refined"]), track_cand

    candidates = build_global_or_locked_candidates(
        x,
        proc_fs,
        mic_pos_xyz,
        ch_delay,
        good_mask,
        prev_az=prev_good_az,
        prev_el=prev_good_el,
        force_global=force_global_reacquire,
        srp_cache=srp_cache,
    )
    if len(candidates) == 0:
        return None, {
            "confident": False,
            "reason": "no_candidate",
            "num_good_ch": int(np.sum(good_mask)),
            "proc_fs": float(proc_fs),
            "method": "cnn_tdoa_srp" if (USE_CNN_TDOA_SRP and TDOA_CNN_RUNTIME.get("model") is not None) else ("multi_alpha_srp_phat" if USE_MULTI_ALPHA_SRP else "srp_phat"),
        }

    best = max(candidates, key=lambda c: candidate_total_score(c, prev_good_az, prev_good_el))
    return (best["az_refined"], best["el_refined"]), best


class RealTimeUAVSRPPHAT2D:
    def __init__(self):
        self.parser = Framed32Parser()
        self.ring = RingBuffer2D(NUM_CHANNELS, int(BUFFER_SECONDS * SAMPLE_RATE))
        self.running = True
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
        if Path(MODEL_PATH).exists() and Path(NPZ_PATH).exists():
            self.classifier = UAVClassifier(MODEL_PATH, NPZ_PATH)
        else:
            print(
                f"[WARN] classifier disabled: model exists={Path(MODEL_PATH).exists()}, npz exists={Path(NPZ_PATH).exists()}",
                flush=True,
            )

        self.fusion_weights = None
        if DET_USE_CHANNEL_FUSION and (not DET_USE_UNWEIGHTED_CHANNEL_FUSION):
            if Path(FUSION_WEIGHT_NPZ).exists():
                self.fusion_weights = load_fusion_weights(FUSION_WEIGHT_NPZ)
                print(f"[DET] use channel fusion weights: {FUSION_WEIGHT_NPZ}", flush=True)
            elif DET_REQUIRE_FUSION_FILE:
                raise FileNotFoundError(f"fusion weights file not found: {FUSION_WEIGHT_NPZ}")
        elif DET_USE_CHANNEL_FUSION and DET_USE_UNWEIGHTED_CHANNEL_FUSION:
            print("[DET] use unweighted per-channel fusion (no external fusion weights)", flush=True)

        self.tdoa_cnn_loaded = load_tdoa_cnn_runtime() if USE_CNN_TDOA_SRP else False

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
            "pc_time", "time_str", "audio_time_s", "sample_index", "audio_time_end_s", "sample_index_end",

            # signed angle: [-180, 180)
            "az_raw_deg", "el_raw_deg", "az_corr_deg", "el_corr_deg", "az_disp_deg",
            "az_smooth_deg", "el_smooth_deg", "az_used_deg", "el_used_deg",

            "confident", "reason", "best_score", "peak_ratio", "peak_margin",
            "num_good_ch", "search_mode", "det_confirmed", "loc_trigger_gap_s", "cost_ms"
        ]
        self.csv_path = self._build_csv_path()
        self.csv_lock = threading.Lock()
        self._init_csv_file()

        print("=" * 80, flush=True)
        print("DEBUG VERSION: UAV_CNN_TDOA_SRP_REALTIME", flush=True)
        print(f"BF_PROC_FS = {BF_PROC_FS}", flush=True)
        print(f"LOC_WIN_SEC = {LOC_WIN_SEC}", flush=True)
        print(f"USE_SOFT_PHAT = {USE_SOFT_PHAT} | USE_MULTI_ALPHA_SRP = {USE_MULTI_ALPHA_SRP}", flush=True)
        print(f"SOFT_PHAT_ALPHA = {SOFT_PHAT_ALPHA} | SOFT_PHAT_ALPHA_LIST = {SOFT_PHAT_ALPHA_LIST}", flush=True)
        print(f"MULTI_ALPHA_NORMALIZE_EACH_CC = {MULTI_ALPHA_NORMALIZE_EACH_CC} | MULTI_ALPHA_NORMALIZE_FUSED_CC = {MULTI_ALPHA_NORMALIZE_FUSED_CC}", flush=True)
        print(f"USE_CNN_TDOA_SRP = {USE_CNN_TDOA_SRP} | loaded = {getattr(self, 'tdoa_cnn_loaded', False)}", flush=True)
        print(f"USE_FIXED_LOC_CHANNELS = {USE_FIXED_LOC_CHANNELS} | USE_DYNAMIC_LOC_TOPK = {USE_DYNAMIC_LOC_TOPK} | MAX_LOC_CHANNELS = {MAX_LOC_CHANNELS}", flush=True)
        print(f"LOC_ACCEPT_SCORE = {LOC_ACCEPT_SCORE}", flush=True)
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

            # signed angle: [-180, 180)
            float(loc["az_raw"]), float(loc["el_raw"]),
            float(loc["az"]), float(loc["el"]),
            float(loc["az_disp"]), float(loc["az_smooth"]), float(loc["el_smooth"]),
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
                                    flush=True,
                                )
                        now = time.time()
                        if PRINT_STREAM_STAT and (now - self.last_stat_time > 1.0):
                            print(
                                f"[STREAM] frames={self.parser.total_frames} | "
                                f"counter_jumps={self.parser.bad_jumps} | "
                                f"ring_avail={self.ring.available()}",
                                flush=True,
                            )
                            self.last_stat_time = now
                else:
                    time.sleep(0.001)
        finally:
            dev.close()
            print("FT232H closed.", flush=True)

    def update_startup_profile(self):
        now = time.time()
        if self.startup_profile_done or (now - self.last_profile_time) < STARTUP_PROFILE_STEP_SEC:
            return
        n = int(round(STARTUP_PROFILE_STEP_SEC * SAMPLE_RATE))
        frame = self.ring.latest(n)
        if frame.shape[1] < n:
            return
        x = frame.astype(np.float32, copy=True)
        x = x - np.mean(x, axis=1, keepdims=True)
        rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
        self.startup_rms_profiles.append(rms)
        self.last_profile_time = now

        if PRINT_STARTUP_PROFILE:
            print(f"[STARTUP] profile {len(self.startup_rms_profiles)}/{STARTUP_MIN_PROFILE_COUNT}", flush=True)

        if len(self.startup_rms_profiles) >= STARTUP_MIN_PROFILE_COUNT:
            fixed_mask, rms_med, global_med, low_th, high_th = build_startup_fixed_mask(self.startup_rms_profiles)
            self.fixed_good_mask = fixed_mask
            self.startup_profile_done = True
            print("[STARTUP] fixed location mask ready", flush=True)
            print(
                f"[STARTUP] good channels ({int(np.sum(fixed_mask))}/{NUM_CHANNELS}) = "
                f"{np.where(fixed_mask)[0].tolist()}",
                flush=True,
            )
            print(
                f"[STARTUP] global_med={global_med:.4f} | low_th={low_th:.4f} | high_th={high_th:.4f}",
                flush=True,
            )
            print(
                f"[STARTUP] USE_FIXED_LOC_CHANNELS={USE_FIXED_LOC_CHANNELS} | "
                f"USE_DYNAMIC_LOC_TOPK={USE_DYNAMIC_LOC_TOPK} | MAX_LOC_CHANNELS={MAX_LOC_CHANNELS}",
                flush=True,
            )
            if STARTUP_RESET_TRACK_AFTER_PROFILE:
                self.last_good_az = None
                self.last_good_el = None
                self.last_disp_az = None
                self.az_history.clear()
                self.el_history.clear()
                self.conf_history.clear()

    def classify_window(self):
        n = int(round(DET_WIN_SEC * SAMPLE_RATE))
        frame = self.ring.latest(n)
        if frame.shape[1] < n:
            return {
                "ok": False,
                "reason": "too_short",
                "prob": 0.0,
                "band_ratio": 0.0,
                "peakiness_db": 0.0,
                "rms": 0.0,
                "fusion_score": 0.0,
                "pos_channels": 0,
                "used_channels": 0,
                "det_mode": "channel_fusion",
            }
        return classify_window_with_fusion(
            frame, SAMPLE_RATE, self.classifier,
            fixed_good_mask=self.fixed_good_mask,
            fusion_weights=self.fusion_weights,
        )

    def detection_confirmed(self):
        now = time.time()
        pos = sum(1 for x in self.det_history if x["ok"])
        cur_ok = bool(self.last_det_result.get("ok", False))
        cur_rms = float(self.last_det_result.get("rms", 0.0))
        cur_prob = float(self.last_det_result.get("prob", 0.0))
        cur_band = float(self.last_det_result.get("band_ratio", 0.0))

        strong_now = (
            cur_ok
            and cur_rms >= MIN_RMS_FOR_DET
            and cur_prob >= UAV_CLASSIFY_THRESHOLD
            and cur_band >= BAND_RATIO_THRESHOLD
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
        use_track = (
            TRACK_ENABLE
            and (self.last_good_az is not None)
            and (self.last_good_el is not None)
            and ((now - self.last_track_time) <= TRACK_LOST_TIMEOUT_SEC)
        )
        force_global_reacquire = self.consecutive_loc_rejects >= HEMISPHERE_LOCK_FORCE_GLOBAL_AFTER_REJECTS

        t0 = time.perf_counter()
        result, bf = srp_phat_localize_azel_realtime(
            frame,
            SAMPLE_RATE,
            self.mic_pos_xyz,
            fixed_good_mask=self.fixed_good_mask,
            track_center_az=self.last_good_az,
            track_center_el=self.last_good_el,
            track_mode=use_track,
            prev_good_az=self.last_good_az,
            prev_good_el=self.last_good_el,
            force_global_reacquire=force_global_reacquire,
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
            el_prev=self.last_good_el,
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
            if (self.last_good_az is not None) and (self.last_good_el is not None):
                az_jump = ang_diff_deg(az_corr, self.last_good_az)
                el_jump = el_corr - self.last_good_el
                az_used = wrap_deg180(self.last_good_az + LOWCONF_FOLLOW_GAIN_AZ * az_jump)
                el_used = np.clip(self.last_good_el + LOWCONF_FOLLOW_GAIN_EL * el_jump, 0.0, 90.0)

        if len(self.az_history) == 0:
            az_smooth = az_used
        else:
            n_az = min(len(self.az_history), len(self.conf_history))
            az_smooth = circ_mean_deg(
                list(self.az_history)[-n_az:],
                weights=list(self.conf_history)[-n_az:]
            )

        if len(self.el_history) == 0:
            el_smooth = el_used
        else:
            n_el = min(len(self.el_history), len(self.conf_history))
            el_smooth = weighted_mean_clamped(
                list(self.el_history)[-n_el:],
                weights=list(self.conf_history)[-n_el:],
                lo=0.0,
                hi=90.0,
            )

        az_disp = display_angle_from_prev(az_used, self.last_disp_az)
        self.last_disp_az = az_disp

        return {
            # ===== 内部计算用：[-180, 180) =====
            "az_raw": float(az_raw),
            "el_raw": float(el_raw),
            "az": float(az_corr),
            "el": float(el_corr),
            "az_used": float(az_used),
            "el_used": float(el_used),
            "az_smooth": float(az_smooth),
            "el_smooth": float(el_smooth),
            "az_disp": float(az_disp),

            "bf": bf,
            "cost_ms": float(dt_ms),
        }

    def print_det(self, det):
        now = time.time()
        if now - self.last_det_print_time < DET_PRINT_INTERVAL_SEC:
            return
        vote = sum(1 for x in self.det_history if x["ok"])
        state = "UAV" if self.detection_confirmed() else "NO"
        tstr = time.strftime("%H:%M:%S")
        print(
            f"[{tstr}] DET | prob={det['prob']:.3f} | band_ratio={det['band_ratio']:.3f} | "
            f"peakiness={det['peakiness_db']:.1f} dB | rms={det['rms']:.6f} | "
            f"pos_ch={det.get('pos_channels', 0)}/{det.get('used_channels', 0)} | "
            f"fscore={det.get('fusion_score', 0.0):.3f} | vote={vote}/{DET_HISTORY_LEN} | "
            f"state={state} | mode={det.get('det_mode', '?')} | reason={det['reason']}",
            flush=True,
        )
        self.last_det_print_time = now

    def print_loc(self, loc):
        bf = loc["bf"]
        now = time.time()
        tstr = datetime.now().strftime("%H:%M:%S")

        print(
            f"[{tstr}] LOC2D | "
            f"az={wrap_deg180(loc['az']):.2f} deg | "
            f"az_used={wrap_deg180(loc['az_used']):.2f} deg | "
            f"az_smooth={wrap_deg180(loc['az_smooth']):.2f} deg | "
            f"el={loc['el']:.2f} deg | "
            f"el_used={loc['el_used']:.2f} deg | "
            f"el_smooth={loc['el_smooth']:.2f} deg | "
            f"score={bf.get('best_score', 0.0):.4f} | "
            f"ratio={bf.get('peak_ratio', 0.0):.3f} | "
            f"margin={bf.get('peak_margin', 0.0):.3f} | "
            f"confident={bf.get('confident', False)} | "
            f"reason={bf.get('reason', '')} | "
            f"mode={bf.get('search_mode', '')} | "
            f"proc_fs={bf.get('proc_fs', 0.0):.0f} | "
            f"method={bf.get('method', '')} | "
            f"rejects={self.consecutive_loc_rejects} | "
            f"cost={loc.get('cost_ms', 0.0):.1f} ms",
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

        loc_allowed = det_confirmed

        if DEBUG_LOCATE_WITHOUT_STRICT_DET:
            loc_allowed = det_confirmed or ((now - self.last_positive_time) <= LOC_KEEP_AFTER_DET_SEC)

        if loc_allowed and (loc_trigger_gap_s >= LOC_STEP_SEC):
            loc = self.locate_once()
            self.last_loc_time = now
            if loc is not None:
                self.print_loc(loc)
                if (not CSV_SAVE_ONLY_WHEN_DET_CONFIRMED) or det_confirmed:
                    if (not CSV_SAVE_ONLY_CONFIDENT_LOC) or loc["bf"].get("confident", False):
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
        print("Real-time 32-mic UAV detector (channel fusion) + 2D real-time SRP-PHAT az/el tracker running.", flush=True)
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
    app = RealTimeUAVSRPPHAT2D()
    app.run()