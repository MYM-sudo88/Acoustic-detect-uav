# -*- coding: utf-8 -*-
"""
offline_doa_sim_paired_azimuth_cpu16_gpu0.py

32 麦克风圆形阵列 DOA 仿真实验脚本

比较算法：
1. TDOA-GCC-PHAT
2. SRP-PHAT
3. CNN-SRP-PHAT / CNN-assisted SRP-PHAT

实验流程（配对方位角 Monte Carlo）：
真实单通道无人机音频
    -> 每次 repeat 随机截取同一源片段并生成同一基础噪声
    -> 在全部方位角下仅改变阵列传播时延
    -> 固定 SNR 加入同一噪声 realization
    -> 三种算法分别定位
    -> 计算 RMSE / MAE / P95

注意：
- 本脚本是离线仿真实验，不连接 FTDI，不使用实时检测模块。
- 默认使用远场平面波模型，与当前 SRP / TDOA 网格搜索中的 steering delay 保持一致。
- CNN-SRP-PHAT 需要你已有的 tdoa_cnn.pt 和 tdoa_cnn_norm.npz。
"""

import os

# =========================================================
# 资源绑定：两个脚本可同时运行
# 本脚本固定使用物理 GPU 0。CUDA_VISIBLE_DEVICES 必须在 import torch 之前设置。
# =========================================================
PHYSICAL_GPU_ID = int(os.environ.get("ACOUSTIC_SIM_GPU_ID", "0"))
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(PHYSICAL_GPU_ID)

# 多进程版本：每个 worker 内部只允许 NumPy/SciPy/BLAS 使用 1 个线程，
# 避免“32 个进程 × 每进程若干 BLAS 线程”造成严重过度订阅。
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import csv
import time
import math
import itertools
import warnings
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import scipy.signal as sps
import soundfile as sf
import pandas as pd
import matplotlib.pyplot as plt

try:
    import librosa
except Exception:
    librosa = None

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None


# =========================================================
# 1. 用户配置区
# =========================================================

# ---------- 音频输入 ----------
# 方式一：指定一个文件夹，自动读取其中 wav/mp3/flac/m4a
AUDIO_DIR = r"./extract_3"

# 方式二：手动指定音频文件列表；如果不为空，优先使用这里
AUDIO_FILES = [
    str(Path(__file__).resolve().parent / "datasets_hhxx/extract_3/strong_5_hhxx_5_ch15.wav"),
]

# 为减少 Monte Carlo 计算量，默认最多只使用 1 个源音频文件。
# 如果 AUDIO_FILES 中显式填写了文件，也同样只取前 MAX_AUDIO_FILES 个。
# 设为 None 表示使用找到的全部音频文件。
MAX_AUDIO_FILES = 1

# ---------- 输出路径 ----------
OUT_DIR = os.environ.get("ACOUSTIC_SIM_OUT_DIR", str(Path(__file__).resolve().parent / "results/azimuth"))

# ---------- CNN-TDOA 模型路径 ----------
# 对应你实时脚本中的：
# TDOA_CNN_MODEL_PATH = r"../TDOA_Models_hhxx/tdoa_cnn.pt"
# TDOA_CNN_NORM_PATH  = r"../TDOA_Models_hhxx/tdoa_cnn_norm.npz"
TDOA_CNN_MODEL_PATH = str(Path(__file__).resolve().parent / "TDOA_Models_5_11_hhxx/tdoa_cnn.pt")
TDOA_CNN_NORM_PATH = str(Path(__file__).resolve().parent / "TDOA_Models_5_11_hhxx/tdoa_cnn_norm.npz")

# ---------- 是否运行三种算法 ----------
REUSE_BASELINE_RESULTS = os.environ.get("ACOUSTIC_SIM_REUSE_BASELINE", "1") == "1"
ICO_ONLY = os.environ.get("ACOUSTIC_SIM_ICO_ONLY", "0") == "1"
if REUSE_BASELINE_RESULTS and ICO_ONLY:
    raise ValueError("Set either ACOUSTIC_SIM_REUSE_BASELINE or ACOUSTIC_SIM_ICO_ONLY, not both")
BASELINE_RESULTS_CSV = Path(__file__).resolve().parent / "baseline/azimuth" / "doa_sim_all_results.csv"
RUN_TDOA_GCC_PHAT = not (REUSE_BASELINE_RESULTS or ICO_ONLY)
RUN_SRP_PHAT = not (REUSE_BASELINE_RESULTS or ICO_ONLY)
RUN_CNN_SRP_PHAT = not (REUSE_BASELINE_RESULTS or ICO_ONLY)
RUN_ICO_DOA = True
ICO_DOA_CHECKPOINT = os.environ.get(
    "ICO_DOA_CHECKPOINT",
    str(Path(__file__).resolve().parent / "results" / "best.pt"),
)

# ---------- 仿真实验设置 ----------
SAMPLE_RATE = 48000
SOUND_SPEED = 343.0

# 定位窗口长度
# 如果你的 CNN-TDOA 训练用 seg_dur=0.8，这里建议保持 0.8
SEG_DUR_SEC = 0.8

# 配对 Monte Carlo 重复次数。
# 每个 repeat 随机截取 1 个 0.8 s 源片段并生成 1 份基础噪声，
# 然后让所有方位角共享这一对“源片段 + 噪声 realization”。
N_REPEAT_PER_SETTING = int(os.environ.get("ACOUSTIC_SIM_REPEATS", "200"))

# 声源距离。当前采用远场平面波模型，因此该参数仅写入结果用于实验描述，
# 不参与相对传播时延计算；若要研究距离变化/近场效应，应改用球面波传播模型。
SOURCE_DISTANCE_M = 10.0

# 方位角设置
# 你的角度 convention：阵列正前方为 0°，逆时针为正，右侧为 -90°
AZ_LIST_DEG = (np.asarray([float(v) for v in os.environ["ACOUSTIC_SIM_AZ_VALUES"].split(",")])
               if os.environ.get("ACOUSTIC_SIM_AZ_VALUES") else np.arange(-180.0, 180.0, 10.0))

# 俯仰角设置
# 先做平面内定位时，可以只用 [0.0]
# 想做三维定位评价，可以改成 [0.0, 15.0, 30.0]

# EL_LIST_DEG = [0.0, 15.0, 30.0]
EL_LIST_DEG = [30.0]

# 信噪比设置
# SNR_LIST_DB = [20.0, 10.0, 5.0, 0.0, -5.0]

SNR_LIST_DB = [10.0]

# 随机种子
RANDOM_SEED = 20260510


# ---------- CPU + GPU 混合并行设置 ----------
# 36 核 / 36 逻辑处理器工作站：两个脚本同时运行时互不抢核。
# 本脚本固定占用 CPU 0-15 共 16 个逻辑核心，以及物理 GPU 0。
# 其中 1 个核心留给主进程/GPU 调度，另外 15 个核心运行 CPU worker。
CPU_COUNT = os.cpu_count() or 1
N_WORKERS = int(os.environ.get("ACOUSTIC_SIM_WORKERS", str(min(4, max(1, CPU_COUNT - 1)))))
PARENT_CPU_CORE = 0
WORKER_CPU_CORES = list(range(1, N_WORKERS + 1)) if CPU_COUNT > 1 else [0]
CPU_CORE_IDS = [PARENT_CPU_CORE] + WORKER_CPU_CORES
ENABLE_MULTIPROCESSING = True

# CUDA 只由主进程使用；CPU worker 不初始化 CUDA。
# 因此不会出现 15 个进程同时复制模型/争抢同一块 GPU 的问题。
GPU_DEVICE = "cuda:0" if torch is not None and torch.cuda.is_available() else "cpu"
GPU_CNN_BATCH_SIZE = 256

# CUDA 与 multiprocessing 组合时使用 spawn 最安全。
MP_START_METHOD = "spawn"

# 每完成多少个“小任务”打印一次进度。
PROGRESS_EVERY = 10
VERBOSE_EACH_CONDITION = False

# ---------- 阵列几何 ----------
NUM_CHANNELS = 32
NUM_SPOKES = 8
MICS_PER_SPOKE = 4

SPOKE_RADII_M = [0.142914, 0.285819, 0.371985, 0.459226]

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

ARRAY_ROTATION_OFFSET_DEG = 0.0
ARRAY_CLOCKWISE = False
STEERING_DELAY_SIGN = -1.0

# 通道延迟标定，单位为 48kHz 下的采样点
CHANNEL_DELAY_SAMPLES = [0.0] * NUM_CHANNELS

# ---------- 定位预处理 ----------
BF_LOW_HZ = 500.0
BF_HIGH_HZ = 1949.0
BF_FILTER_ORDER = 4

# SRP / CNN-SRP 定位处理采样率
BF_PROC_FS = 16000

# TDOA 可以用 48000 或 16000
# 为了与 CNN-SRP / SRP 保持一致，默认也用 16000
TDOA_PROC_FS = 16000

ENABLE_CHANNEL_NORMALIZE = True
CHANNEL_NORM_EPS = 1e-6

# 为了加速，可以只使用部分通道。
# None 表示自动选择。
# 如果想强制使用全部 32 通道，把 SIM_MAX_LOC_CHANNELS 改成 32。
SIM_LOC_CHANNELS = None
SIM_MAX_LOC_CHANNELS = 32
SIM_CHANNEL_SELECT_MODE = "fixed_spread"  # fixed_spread / rms_topk

# ---------- SRP-PHAT 搜索网格 ----------
AZ_SCAN_COARSE_START = -180.0
AZ_SCAN_COARSE_END = 180.0
AZ_SCAN_COARSE_STEP = 10.0

EL_SCAN_COARSE_START = 0.0
EL_SCAN_COARSE_END = 60.0
EL_SCAN_COARSE_STEP = 6.0

AZ_REFINE_HALF_RANGE = 8.0
EL_REFINE_HALF_RANGE = 8.0
AZ_SCAN_FINE_STEP = 1.0
EL_SCAN_FINE_STEP = 0.5

# ---------- SRP-PHAT 参数 ----------
GCC_EPS = 1e-12

# 标准 SRP-PHAT 使用 alpha=1
SRP_PHAT_ALPHA = 1.0

# ---------- CNN-SRP-PHAT 参数 ----------
TDOA_MAX_LAG = 48
TDOA_CNN_BATCH_SIZE = 64

# CNN-TDOA 输入使用的 alpha 列表。
# 需要与你训练 tdoa_cnn 时保持一致。
SOFT_PHAT_ALPHA_LIST = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
                        0.6, 0.7, 0.8, 0.9, 1.0]

MULTI_ALPHA_NORMALIZE_EACH_CC = True

# ---------- 传统 TDOA-GCC-PHAT 参数 ----------
TDOA_PAIR_MIN_PEAK_RATIO = 1.02
TDOA_PAIR_MIN_PEAK_MARGIN = 0.03
TDOA_MIN_VALID_PAIRS = 12
TDOA_SCORE_SIGMA_SAMPLES = 2.0
TDOA_MAX_LAG_MARGIN_SAMPLES = 3
TDOA_OBS_LAG_SIGN = 1.0
TDOA_USE_ABS_PEAK = False


# =========================================================
# 2. 基础数学工具
# =========================================================

def wrap_deg180(x):
    return ((float(x) + 180.0) % 360.0) - 180.0


def wrap_deg360(x):
    y = float(x) % 360.0
    if y < 0:
        y += 360.0
    return y


def clamp_el_deg(x):
    return float(np.clip(float(x), 0.0, 90.0))


def ang_diff_deg(a, b):
    return wrap_deg180(float(a) - float(b))


def safe_div(a, b, eps=1e-12):
    return float(a / (b + eps))


def _next_pow2(n):
    n_fft = 1
    while n_fft < int(n):
        n_fft <<= 1
    return n_fft


def azel_to_unit_vec(az_deg, el_deg):
    az = np.deg2rad(wrap_deg180(az_deg))
    el = np.deg2rad(clamp_el_deg(el_deg))

    u = np.array(
        [
            np.cos(el) * np.cos(az),
            np.cos(el) * np.sin(az),
            np.sin(el),
        ],
        dtype=np.float64,
    )

    n = np.linalg.norm(u)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)

    return u / n


def angular_error_deg(az_pred, el_pred, az_true, el_true):
    u_pred = azel_to_unit_vec(az_pred, el_pred)
    u_true = azel_to_unit_vec(az_true, el_true)

    dot = float(np.clip(np.dot(u_pred, u_true), -1.0, 1.0))
    return float(np.rad2deg(np.arccos(dot)))


def rmse(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan
    return float(np.sqrt(np.mean(arr ** 2)))


def mae(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan
    return float(np.mean(np.abs(arr)))


def p95(values):
    """
    误差绝对值的 95 百分位数。

    例如 p95=2.0 deg 表示约 95% 的有效样本绝对误差不超过 2.0 deg。
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan
    return float(np.percentile(np.abs(arr), 95.0))


# =========================================================
# 3. 阵列几何与 steering delay
# =========================================================

def build_mic_positions_xyz():
    """
    生成 32 通道麦克风坐标。
    阵列位于 x-y 平面，z=0。
    """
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

    # 根据实际通道映射重排
    pos_mapped = np.zeros_like(pos)
    for raw_ch, logical_ch in enumerate(CHANNEL_MAP):
        pos_mapped[raw_ch] = pos[logical_ch]

    return pos_mapped


def steering_delays_samples_xyz(mic_pos_xyz, az_deg, el_deg, fs):
    """
    远场平面波 steering delay。
    返回每个通道相对最早到达通道的延迟，单位为采样点。
    """
    u = azel_to_unit_vec(az_deg, el_deg)

    tau = STEERING_DELAY_SIGN * (mic_pos_xyz @ u) / float(SOUND_SPEED)
    tau = tau - np.min(tau)

    return tau * float(fs)


# =========================================================
# 4. 音频读取与仿真信号生成
# =========================================================

def find_audio_files():
    if len(AUDIO_FILES) > 0:
        files = [Path(p) for p in AUDIO_FILES]
    else:
        audio_dir = Path(AUDIO_DIR)
        exts = ["*.wav", "*.mp3", "*.flac", "*.m4a", "*.aac"]
        files = []
        for e in exts:
            files.extend(audio_dir.glob(e))

    files = sorted([p for p in files if p.exists()])

    if len(files) == 0:
        raise FileNotFoundError(
            "没有找到音频文件。请检查 AUDIO_DIR 或 AUDIO_FILES。"
        )

    if MAX_AUDIO_FILES is not None:
        files = files[:max(1, int(MAX_AUDIO_FILES))]

    print(f"[AUDIO] 本次使用源音频文件数 = {len(files)}")
    for p in files:
        print(f"        {p}")

    return files

def load_audio_mono(path, target_sr=SAMPLE_RATE):
    """
    读取单通道音频并重采样到 target_sr。
    """
    path = str(path)

    if Path(path).suffix.lower() in (".wav", ".flac"):
        y, sr = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim == 2:
            y = y.mean(axis=1)
        if int(sr) != int(target_sr):
            factor = math.gcd(int(sr), int(target_sr))
            y = sps.resample_poly(y, int(target_sr) // factor, int(sr) // factor)
    else:
        if librosa is None:
            raise RuntimeError("This audio format requires librosa")
        y, sr = librosa.load(path, sr=target_sr, mono=True)
    y = np.asarray(y, dtype=np.float32)

    if len(y) < 16:
        raise RuntimeError(f"音频太短：{path}")

    # 去直流，归一化到较稳定幅度
    y = y - np.mean(y)
    peak = np.max(np.abs(y)) + 1e-12
    y = 0.8 * y / peak

    return y.astype(np.float32), int(target_sr)


def random_crop_or_pad(y, seg_len, rng):
    y = np.asarray(y, dtype=np.float32)

    if len(y) >= seg_len:
        start = int(rng.integers(0, len(y) - seg_len + 1))
        return y[start:start + seg_len].astype(np.float32), start

    rep = int(np.ceil(seg_len / max(len(y), 1)))
    yy = np.tile(y, rep)[:seg_len]
    return yy.astype(np.float32), 0


def apply_fractional_delay_fft(x, delay_samples):
    """
    用频域相位旋转实现小数采样延迟。
    delay_samples > 0 表示信号延后到达。
    """
    x = np.asarray(x, dtype=np.float32)
    n = len(x)

    pad = int(np.ceil(abs(delay_samples))) + 64
    n_fft = _next_pow2(n + pad)

    X = np.fft.rfft(x, n=n_fft)
    k = np.arange(len(X), dtype=np.float64)

    phase = np.exp(-2j * np.pi * k * float(delay_samples) / float(n_fft))
    y = np.fft.irfft(X * phase, n=n_fft)

    return y[:n].astype(np.float32)


def generate_base_white_noise(shape, rng):
    """
    生成一份“基础白噪声 realization”，用于配对 Monte Carlo。

    返回的 base_noise 在整个配对组内保持完全相同：
    - 方位角实验：同一次 repeat 的所有方位角共用同一份 base_noise；
    - SNR 实验：同一次 repeat 的所有 SNR 共用同一份 base_noise。

    各通道的随机噪声彼此独立，但在不同被比较条件之间保持配对一致。
    """
    noise = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    noise = noise - np.mean(noise, axis=1, keepdims=True)

    # 将整份噪声归一化为单位均方功率，方便后续按目标 SNR 缩放。
    power = float(np.mean(noise ** 2))
    if power < 1e-12:
        return np.ones(shape, dtype=np.float32)

    noise = noise / math.sqrt(power)
    return noise.astype(np.float32)


def add_paired_white_noise_snr(clean_x, snr_db, base_noise):
    """
    使用给定的同一份 base_noise，将 clean_x 调整到目标 SNR。

    这里仅改变噪声缩放系数，不重新生成噪声，因此适用于配对 Monte Carlo。
    SNR 按整个多通道数组的平均功率定义：
        SNR = 10 log10(P_signal / P_noise)
    """
    clean_x = np.asarray(clean_x, dtype=np.float32)
    base_noise = np.asarray(base_noise, dtype=np.float32)

    if clean_x.shape != base_noise.shape:
        raise ValueError(
            f"clean_x 与 base_noise 尺寸不一致：{clean_x.shape} vs {base_noise.shape}"
        )

    sig_power = float(np.mean(clean_x ** 2))
    if sig_power < 1e-12:
        return clean_x.copy()

    base_noise_power = float(np.mean(base_noise ** 2))
    if base_noise_power < 1e-12:
        raise ValueError("base_noise 功率过小，无法按 SNR 缩放。")

    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    target_noise_power = sig_power / snr_linear
    noise_scale = math.sqrt(target_noise_power / base_noise_power)

    noisy = clean_x + float(noise_scale) * base_noise
    return noisy.astype(np.float32)


def simulate_array_signal_far_field_clean(
    mono,
    mic_pos_xyz,
    az_deg,
    el_deg,
    fs,
):
    """
    根据远场平面波模型生成“不加噪声”的 32 通道阵列信号。

    配对实验中先生成 clean 32 通道信号，再使用同一份 base_noise
    构造不同方位角或不同 SNR 条件，避免随机噪声 realization 混入比较因素。
    """
    delays = steering_delays_samples_xyz(mic_pos_xyz, az_deg, el_deg, fs)

    x = np.zeros((NUM_CHANNELS, len(mono)), dtype=np.float32)

    for ch in range(NUM_CHANNELS):
        x[ch] = apply_fractional_delay_fft(mono, delays[ch])

    # 每个通道去直流
    x = x - np.mean(x, axis=1, keepdims=True)

    return x.astype(np.float32), delays.astype(np.float64)


# =========================================================
# 5. 定位预处理

# =========================================================
# 5. 定位预处理
# =========================================================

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
    x = np.asarray(x, dtype=np.float32)

    if int(fs_out) == int(fs_in):
        return x.astype(np.float32), float(fs_in)

    if fs_out > fs_in:
        y = sps.resample_poly(x, up=int(fs_out), down=int(fs_in), axis=1)
        return y.astype(np.float32), float(fs_out)

    ratio = fs_in / fs_out
    q = int(round(ratio))

    if abs(ratio - q) < 1e-9 and q > 1:
        y = sps.resample_poly(x, up=1, down=q, axis=1)
        return y.astype(np.float32), float(fs_in / q)

    y = sps.resample_poly(x, up=int(fs_out), down=int(fs_in), axis=1)
    return y.astype(np.float32), float(fs_out)


def choose_sim_channels(x_full):
    """
    仿真实验中选择用于定位的通道。
    默认固定均匀选择 16 个通道，保证可重复。
    """
    if SIM_LOC_CHANNELS is not None:
        ch = np.asarray(SIM_LOC_CHANNELS, dtype=int)
        ch = ch[(ch >= 0) & (ch < NUM_CHANNELS)]
        if len(ch) == 0:
            raise RuntimeError("SIM_LOC_CHANNELS 为空或非法")
        return ch

    if SIM_MAX_LOC_CHANNELS is None or SIM_MAX_LOC_CHANNELS >= NUM_CHANNELS:
        return np.arange(NUM_CHANNELS, dtype=int)

    k = int(SIM_MAX_LOC_CHANNELS)

    if SIM_CHANNEL_SELECT_MODE == "fixed_spread":
        ch = np.linspace(0, NUM_CHANNELS - 1, k, dtype=int)
        ch = np.unique(ch)
        return ch.astype(int)

    if SIM_CHANNEL_SELECT_MODE == "rms_topk":
        rms = np.sqrt(np.mean(x_full ** 2, axis=1) + 1e-12)
        ch = np.argsort(rms)[::-1][:k]
        return np.sort(ch.astype(int))

    raise ValueError(f"未知 SIM_CHANNEL_SELECT_MODE: {SIM_CHANNEL_SELECT_MODE}")


def preprocess_for_localization(frame_32ch, fs, proc_fs):
    """
    定位预处理：
    1. 去直流
    2. 带通滤波
    3. 通道选择
    4. 通道归一化
    5. 降采样
    """
    x = frame_32ch.astype(np.float32, copy=True)
    x = x - np.mean(x, axis=1, keepdims=True)

    x_bp = np.asarray(
        [
            bandpass_filter(
                x[ch],
                fs,
                BF_LOW_HZ,
                BF_HIGH_HZ,
                order=BF_FILTER_ORDER,
            )
            for ch in range(NUM_CHANNELS)
        ],
        dtype=np.float32,
    )

    ch_idx = choose_sim_channels(x_bp)
    x_sel = x_bp[ch_idx]

    if ENABLE_CHANNEL_NORMALIZE:
        x_sel = x_sel / (
            np.sqrt(np.mean(x_sel ** 2, axis=1, keepdims=True) + CHANNEL_NORM_EPS)
        )

    x_proc, actual_fs = decimate_for_bf(x_sel, fs, proc_fs)

    mic_pos_full = build_mic_positions_xyz()
    mic_pos_sel = mic_pos_full[ch_idx]

    ch_delay = np.asarray(CHANNEL_DELAY_SAMPLES, dtype=np.float64)[ch_idx]
    ch_delay = ch_delay * (float(actual_fs) / float(SAMPLE_RATE))

    return x_proc.astype(np.float32), float(actual_fs), mic_pos_sel, ch_delay, ch_idx


# =========================================================
# 6. SRP-PHAT 算法
# =========================================================

def gcc_phat_corr_alpha(sig_i, sig_j, n_fft=None, alpha=1.0, eps=GCC_EPS):
    sig_i = np.asarray(sig_i, dtype=np.float32)
    sig_j = np.asarray(sig_j, dtype=np.float32)

    n = len(sig_i) + len(sig_j)
    if n_fft is None:
        n_fft = _next_pow2(n)

    Xi = np.fft.rfft(sig_i, n=n_fft)
    Xj = np.fft.rfft(sig_j, n=n_fft)

    G = Xi * np.conj(Xj)
    G_abs = np.abs(G)

    G = G / ((G_abs ** float(alpha)) + eps)

    cc = np.fft.irfft(G, n=n_fft)
    cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))
    center = len(cc_shifted) // 2

    return cc_shifted.astype(np.float32), int(center)


def build_srp_phat_cache(x, alpha=1.0):
    """
    为 SRP-PHAT 构建所有麦克风对的 GCC-PHAT 曲线。
    """
    c, n = x.shape
    n_fft = _next_pow2(2 * n)

    pairs = []
    corrs = []
    centers = []
    weights = []

    for i, j in itertools.combinations(range(c), 2):
        cc, center = gcc_phat_corr_alpha(
            x[i],
            x[j],
            n_fft=n_fft,
            alpha=alpha,
        )

        pairs.append((i, j))
        corrs.append(cc)
        centers.append(center)
        weights.append(1.0)

    return pairs, corrs, centers, np.asarray(weights, dtype=np.float64)


def srp_score_for_azel_from_cache(
    srp_cache,
    fs,
    mic_pos_xyz,
    channel_delay_samples,
    az_deg,
    el_deg,
):
    pairs, corrs, centers, weights = srp_cache

    delays = steering_delays_samples_xyz(mic_pos_xyz, az_deg, el_deg, fs)
    delays = delays + np.asarray(channel_delay_samples, dtype=np.float64)

    score = 0.0
    weight_sum = 0.0

    for (i, j), cc, center, w in zip(pairs, corrs, centers, weights):
        lag_idx = int(round(center + (delays[i] - delays[j])))

        if 0 <= lag_idx < len(cc):
            score += float(w) * float(cc[lag_idx])
            weight_sum += float(w)

    if weight_sum <= 0.0:
        return -1e9

    return float(score / weight_sum)


# =========================================================
# 7. 传统 TDOA-GCC-PHAT 算法
# =========================================================

def parabolic_refine_peak_y(y, idx):
    idx = int(idx)

    if idx <= 0 or idx >= len(y) - 1:
        return 0.0

    y1 = float(y[idx - 1])
    y2 = float(y[idx])
    y3 = float(y[idx + 1])

    denom = y1 - 2.0 * y2 + y3

    if abs(denom) < 1e-12:
        return 0.0

    delta = 0.5 * (y1 - y3) / denom
    return float(np.clip(delta, -1.0, 1.0))


def estimate_tdoa_from_gcc_pair(sig_i, sig_j, fs, mic_i_xyz, mic_j_xyz, n_fft=None):
    cc, center = gcc_phat_corr_alpha(
        sig_i,
        sig_j,
        n_fft=n_fft,
        alpha=1.0,
    )

    dist_ij = float(np.linalg.norm(np.asarray(mic_i_xyz) - np.asarray(mic_j_xyz)))
    max_lag = int(np.ceil(dist_ij / float(SOUND_SPEED) * float(fs)))
    max_lag += int(TDOA_MAX_LAG_MARGIN_SAMPLES)
    max_lag = max(1, min(max_lag, center - 1, len(cc) - center - 2))

    lo = center - max_lag
    hi = center + max_lag + 1

    seg = cc[lo:hi].astype(np.float64)

    if len(seg) < 3:
        return 0.0, 1.0, 0.0, 0.0, False

    if TDOA_USE_ABS_PEAK:
        score_seg = np.abs(seg)
    else:
        score_seg = seg

    best_local = int(np.argmax(score_seg))
    best_value = float(score_seg[best_local])

    order = np.argsort(score_seg)[::-1]
    second_value = 0.0

    for idx in order:
        idx = int(idx)
        if abs(idx - best_local) > 2:
            second_value = float(score_seg[idx])
            break

    peak_ratio = safe_div(best_value, abs(second_value) + 1e-12)
    peak_margin = safe_div(best_value - second_value, abs(best_value) + 1e-12)

    delta = parabolic_refine_peak_y(score_seg, best_local)
    lag_hat = float((lo + best_local + delta) - center)
    lag_hat = float(TDOA_OBS_LAG_SIGN) * lag_hat

    ok = (
        np.isfinite(lag_hat)
        and best_value > 0.0
        and peak_ratio >= TDOA_PAIR_MIN_PEAK_RATIO
        and peak_margin >= TDOA_PAIR_MIN_PEAK_MARGIN
    )

    return lag_hat, peak_ratio, peak_margin, best_value, bool(ok)


def build_tdoa_gcc_phat_cache(x, fs, mic_pos_xyz):
    """
    先估计每个麦克风对的 TDOA，再用于几何匹配。
    """
    c, n = x.shape
    n_fft = _next_pow2(2 * n)

    pairs = []
    lag_hats = []
    pair_weights = []
    pair_peak_ratios = []
    pair_peak_margins = []

    for i, j in itertools.combinations(range(c), 2):
        lag_hat, peak_ratio, peak_margin, peak_value, ok = estimate_tdoa_from_gcc_pair(
            x[i],
            x[j],
            fs=fs,
            mic_i_xyz=mic_pos_xyz[i],
            mic_j_xyz=mic_pos_xyz[j],
            n_fft=n_fft,
        )

        if not ok:
            continue

        quality_w = max(float(peak_margin), 1e-3)

        pairs.append((i, j))
        lag_hats.append(float(lag_hat))
        pair_weights.append(float(quality_w))
        pair_peak_ratios.append(float(peak_ratio))
        pair_peak_margins.append(float(peak_margin))

    info = {
        "num_tdoa_pairs": int(len(pairs)),
        "mean_pair_peak_ratio": float(np.mean(pair_peak_ratios)) if pair_peak_ratios else 0.0,
        "mean_pair_peak_margin": float(np.mean(pair_peak_margins)) if pair_peak_margins else 0.0,
    }

    return (
        pairs,
        np.asarray(lag_hats, dtype=np.float64),
        np.asarray(pair_weights, dtype=np.float64),
        info,
    )


def tdoa_score_for_azel_from_cache(
    tdoa_cache,
    fs,
    mic_pos_xyz,
    channel_delay_samples,
    az_deg,
    el_deg,
):
    pairs, lag_hats, pair_weights, info = tdoa_cache

    if len(pairs) <= 0:
        return -1e9

    delays = steering_delays_samples_xyz(mic_pos_xyz, az_deg, el_deg, fs)
    delays = delays + np.asarray(channel_delay_samples, dtype=np.float64)

    sigma = float(max(TDOA_SCORE_SIGMA_SAMPLES, 1e-6))

    score = 0.0
    weight_sum = 0.0

    for (i, j), lag_obs, w in zip(pairs, lag_hats, pair_weights):
        lag_theory = float(delays[i] - delays[j])
        err = lag_theory - float(lag_obs)

        s = np.exp(-0.5 * (err / sigma) ** 2)

        score += float(w) * float(s)
        weight_sum += float(w)

    if weight_sum <= 0.0:
        return -1e9

    return float(score / weight_sum)


# =========================================================
# 8. CNN-SRP-PHAT 算法
# =========================================================

class TDOACNN(nn.Module):
    def __init__(self, n_alpha, n_lags, base_channels=32, dropout=0.2):
        super().__init__()

        c = int(base_channels)

        self.encoder = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout * 0.5),

            nn.Conv2d(c, c * 2, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout * 0.5),

            nn.Conv2d(c * 2, c * 2, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, int(n_lags)))

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear((c * 2) * int(n_lags), 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, int(n_lags)),
        )

    def forward(self, x):
        z = self.encoder(x)
        z = self.pool(z)
        return self.head(z)


def load_tdoa_cnn_runtime(force_device=None, verbose=True):
    if torch is None:
        print("[WARN] 当前环境没有 torch，CNN-SRP-PHAT 将被跳过。")
        return None

    model_path = Path(TDOA_CNN_MODEL_PATH)
    norm_path = Path(TDOA_CNN_NORM_PATH)

    if (not model_path.exists()) or (not norm_path.exists()):
        print(
            f"[WARN] CNN-TDOA 模型或归一化文件不存在，CNN-SRP-PHAT 将被跳过：\n"
            f"       model exists = {model_path.exists()} | {model_path}\n"
            f"       norm  exists = {norm_path.exists()} | {norm_path}"
        )
        return None

    if force_device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(force_device))

    ckpt = torch.load(str(model_path), map_location=device)
    norm = np.load(str(norm_path), allow_pickle=True)

    n_alpha = int(ckpt.get("n_alpha", norm.get("n_alpha", len(SOFT_PHAT_ALPHA_LIST))))
    n_lags = int(ckpt.get("n_lags", norm.get("n_lags", 2 * TDOA_MAX_LAG + 1)))
    base_channels = int(ckpt.get("base_channels", 32))
    dropout = float(ckpt.get("dropout", 0.2))

    if n_lags != 2 * TDOA_MAX_LAG + 1:
        raise RuntimeError(
            f"TDOA_MAX_LAG 不匹配：model n_lags={n_lags}, "
            f"current 2*TDOA_MAX_LAG+1={2*TDOA_MAX_LAG+1}"
        )

    model = TDOACNN(
        n_alpha=n_alpha,
        n_lags=n_lags,
        base_channels=base_channels,
        dropout=dropout,
    ).to(device)

    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    mu = norm["mu"].astype(np.float32)
    sd = norm["sd"].astype(np.float32)
    sd[sd < 1e-6] = 1.0

    if mu.shape != (n_alpha, n_lags):
        raise RuntimeError(
            f"TDOA norm shape mismatch: mu.shape={mu.shape}, "
            f"expected={(n_alpha, n_lags)}"
        )

    if len(SOFT_PHAT_ALPHA_LIST) == n_alpha:
        alphas = [float(a) for a in SOFT_PHAT_ALPHA_LIST]
    else:
        warnings.warn(
            f"SOFT_PHAT_ALPHA_LIST 长度={len(SOFT_PHAT_ALPHA_LIST)}，"
            f"模型 n_alpha={n_alpha}，这里临时使用 linspace(0,1,n_alpha)。"
        )
        alphas = np.linspace(0.0, 1.0, n_alpha).tolist()

    runtime = {
        "model": model,
        "device": device,
        "mu": mu,
        "sd": sd,
        "n_alpha": n_alpha,
        "n_lags": n_lags,
        "alphas": alphas,
    }

    if verbose:
        print(
            f"[CNN-TDOA] loaded: {model_path} | device={device} | "
            f"n_alpha={n_alpha} | n_lags={n_lags}"
        )

    return runtime


def gcc_multi_alpha_feature_fixed_lag(
    sig_i,
    sig_j,
    alphas,
    n_fft=None,
    eps=GCC_EPS,
    max_lag=TDOA_MAX_LAG,
):
    sig_i = np.asarray(sig_i, dtype=np.float32)
    sig_j = np.asarray(sig_j, dtype=np.float32)

    n = len(sig_i) + len(sig_j)
    if n_fft is None:
        n_fft = _next_pow2(n)

    Xi = np.fft.rfft(sig_i, n=n_fft)
    Xj = np.fft.rfft(sig_j, n=n_fft)

    G0 = Xi * np.conj(Xj)
    G_abs = np.abs(G0)

    rows = []

    for alpha in alphas:
        G = G0 / ((G_abs ** float(alpha)) + eps)

        cc = np.fft.irfft(G, n=n_fft)
        cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))
        center = len(cc_shifted) // 2

        lo = center - int(max_lag)
        hi = center + int(max_lag) + 1

        row = np.zeros(2 * int(max_lag) + 1, dtype=np.float32)

        src_lo = max(lo, 0)
        src_hi = min(hi, len(cc_shifted))

        dst_lo = src_lo - lo

        if src_hi > src_lo:
            row[dst_lo:dst_lo + (src_hi - src_lo)] = cc_shifted[src_lo:src_hi]

        if MULTI_ALPHA_NORMALIZE_EACH_CC:
            row = row / (np.max(np.abs(row)) + eps)

        rows.append(row.astype(np.float32))

    return np.stack(rows, axis=0).astype(np.float32)


@torch.no_grad()
def build_cnn_srp_cache(x, cnn_runtime):
    model = cnn_runtime["model"]
    device = cnn_runtime["device"]
    mu = cnn_runtime["mu"]
    sd = cnn_runtime["sd"]
    alphas = cnn_runtime["alphas"]

    c, n = x.shape
    n_fft = _next_pow2(2 * n)

    pairs_all = list(itertools.combinations(range(c), 2))
    features = []

    for i, j in pairs_all:
        R = gcc_multi_alpha_feature_fixed_lag(
            x[i],
            x[j],
            alphas=alphas,
            n_fft=n_fft,
            max_lag=TDOA_MAX_LAG,
        )

        if R.shape != mu.shape:
            raise RuntimeError(
                f"CNN-TDOA feature shape mismatch: R.shape={R.shape}, "
                f"norm.shape={mu.shape}"
            )

        Rz = ((R - mu) / sd).astype(np.float32)
        features.append(Rz)

    curves = []
    bs = int(max(1, TDOA_CNN_BATCH_SIZE))

    for st in range(0, len(features), bs):
        batch = np.stack(features[st:st + bs], axis=0)[:, None, :, :]
        xb = torch.tensor(batch, dtype=torch.float32, device=device)

        logits = model(xb)
        prob = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)

        curves.extend([p for p in prob])

    centers = [int(TDOA_MAX_LAG)] * len(pairs_all)
    weights = np.ones(len(pairs_all), dtype=np.float64)

    return pairs_all, curves, centers, weights


# =========================================================
# 9. 通用网格搜索定位
# =========================================================

def parabolic_refine_1d(grid, values, idx):
    idx = int(idx)

    if idx <= 0 or idx >= len(grid) - 1:
        return float(grid[idx])

    y1 = float(values[idx - 1])
    y2 = float(values[idx])
    y3 = float(values[idx + 1])

    denom = y1 - 2.0 * y2 + y3

    if abs(denom) < 1e-12:
        return float(grid[idx])

    delta = 0.5 * (y1 - y3) / denom

    return float(grid[idx] + delta * float(grid[1] - grid[0]))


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


def eval_grid_score(score_func, az_grid, el_grid):
    scores = np.zeros((len(el_grid), len(az_grid)), dtype=np.float64)

    best_score = -1e18
    best_iaz = 0
    best_iel = 0

    for ie, el in enumerate(el_grid):
        for ia, az in enumerate(az_grid):
            s = score_func(float(az), float(el))
            scores[ie, ia] = s

            if s > best_score:
                best_score = s
                best_iaz = ia
                best_iel = ie

    return scores, best_score, best_iaz, best_iel


def refine_2d_peak(scores2d, az_grid, el_grid, best_iel, best_iaz):
    az_refined = float(az_grid[best_iaz])
    el_refined = float(el_grid[best_iel])

    if 0 < best_iaz < len(az_grid) - 1:
        az_refined = parabolic_refine_1d(az_grid, scores2d[best_iel, :], best_iaz)

    if 0 < best_iel < len(el_grid) - 1:
        el_refined = parabolic_refine_1d(el_grid, scores2d[:, best_iaz], best_iel)

    return wrap_deg180(az_refined), clamp_el_deg(el_refined)


def localize_by_grid_search(score_func):
    """
    两阶段搜索：
    1. 全局粗扫
    2. 局部细扫
    """
    az_grid_coarse = np.arange(
        AZ_SCAN_COARSE_START,
        AZ_SCAN_COARSE_END + 0.5 * AZ_SCAN_COARSE_STEP,
        AZ_SCAN_COARSE_STEP,
        dtype=np.float64,
    )

    el_grid_coarse = np.arange(
        EL_SCAN_COARSE_START,
        EL_SCAN_COARSE_END + 0.5 * EL_SCAN_COARSE_STEP,
        EL_SCAN_COARSE_STEP,
        dtype=np.float64,
    )

    scores_c, _, best_iaz_c, best_iel_c = eval_grid_score(
        score_func,
        az_grid_coarse,
        el_grid_coarse,
    )

    az0 = float(az_grid_coarse[best_iaz_c])
    el0 = float(el_grid_coarse[best_iel_c])

    az_grid_fine = np.arange(
        az0 - AZ_REFINE_HALF_RANGE,
        az0 + AZ_REFINE_HALF_RANGE + 0.5 * AZ_SCAN_FINE_STEP,
        AZ_SCAN_FINE_STEP,
        dtype=np.float64,
    )
    az_grid_fine = np.array([wrap_deg180(x) for x in az_grid_fine], dtype=np.float64)

    el_grid_fine = np.arange(
        el0 - EL_REFINE_HALF_RANGE,
        el0 + EL_REFINE_HALF_RANGE + 0.5 * EL_SCAN_FINE_STEP,
        EL_SCAN_FINE_STEP,
        dtype=np.float64,
    )
    el_grid_fine = np.clip(el_grid_fine, EL_SCAN_COARSE_START, EL_SCAN_COARSE_END)
    el_grid_fine = np.unique(np.round(el_grid_fine, 10))

    scores_f, _, best_iaz_f, best_iel_f = eval_grid_score(
        score_func,
        az_grid_fine,
        el_grid_fine,
    )

    az_refined, el_refined = refine_2d_peak(
        scores_f,
        az_grid_fine,
        el_grid_fine,
        best_iel_f,
        best_iaz_f,
    )

    best_score, second_score, peak_ratio, peak_margin = compute_peak_metrics_2d(
        scores_f,
        best_iel_f,
        best_iaz_f,
    )

    info = {
        "best_score": float(best_score),
        "second_score": float(second_score),
        "peak_ratio": float(peak_ratio),
        "peak_margin": float(peak_margin),
    }

    return float(az_refined), float(el_refined), info


def localize_srp_phat(x, fs, mic_pos_xyz, ch_delay):
    srp_cache = build_srp_phat_cache(x, alpha=SRP_PHAT_ALPHA)

    def score_func(az, el):
        return srp_score_for_azel_from_cache(
            srp_cache,
            fs,
            mic_pos_xyz,
            ch_delay,
            az,
            el,
        )

    az, el, info = localize_by_grid_search(score_func)
    info["method"] = "srp_phat"
    info["num_pairs"] = len(srp_cache[0])

    return az, el, info


def localize_cnn_srp_phat(x, fs, mic_pos_xyz, ch_delay, cnn_runtime):
    cnn_cache = build_cnn_srp_cache(x, cnn_runtime)

    def score_func(az, el):
        return srp_score_for_azel_from_cache(
            cnn_cache,
            fs,
            mic_pos_xyz,
            ch_delay,
            az,
            el,
        )

    az, el, info = localize_by_grid_search(score_func)
    info["method"] = "cnn_srp_phat"
    info["num_pairs"] = len(cnn_cache[0])

    return az, el, info


def localize_tdoa_gcc_phat(x, fs, mic_pos_xyz, ch_delay):
    tdoa_cache = build_tdoa_gcc_phat_cache(x, fs, mic_pos_xyz)
    tdoa_info = tdoa_cache[3]

    if int(tdoa_info.get("num_tdoa_pairs", 0)) < TDOA_MIN_VALID_PAIRS:
        return np.nan, np.nan, {
            "method": "tdoa_gcc_phat",
            "best_score": np.nan,
            "second_score": np.nan,
            "peak_ratio": np.nan,
            "peak_margin": np.nan,
            "num_pairs": int(tdoa_info.get("num_tdoa_pairs", 0)),
            "reason": "too_few_valid_tdoa_pairs",
        }

    def score_func(az, el):
        return tdoa_score_for_azel_from_cache(
            tdoa_cache,
            fs,
            mic_pos_xyz,
            ch_delay,
            az,
            el,
        )

    az, el, info = localize_by_grid_search(score_func)
    info["method"] = "tdoa_gcc_phat"
    info["num_pairs"] = int(tdoa_info.get("num_tdoa_pairs", 0))
    info["mean_pair_peak_ratio"] = float(tdoa_info.get("mean_pair_peak_ratio", 0.0))
    info["mean_pair_peak_margin"] = float(tdoa_info.get("mean_pair_peak_margin", 0.0))
    info["reason"] = "ok"

    return az, el, info


# =========================================================
# 10. 实验执行与结果统计
# =========================================================

def run_one_method(method_name, x_proc, fs_proc, mic_pos_sel, ch_delay, cnn_runtime=None):
    t0 = time.perf_counter()

    if method_name == "tdoa_gcc_phat":
        az_pred, el_pred, info = localize_tdoa_gcc_phat(
            x_proc,
            fs_proc,
            mic_pos_sel,
            ch_delay,
        )

    elif method_name == "srp_phat":
        az_pred, el_pred, info = localize_srp_phat(
            x_proc,
            fs_proc,
            mic_pos_sel,
            ch_delay,
        )

    elif method_name == "cnn_srp_phat":
        if cnn_runtime is None:
            return np.nan, np.nan, {
                "method": "cnn_srp_phat",
                "reason": "cnn_model_not_loaded",
                "best_score": np.nan,
                "peak_ratio": np.nan,
                "peak_margin": np.nan,
                "num_pairs": 0,
                "cost_ms": 0.0,
            }

        az_pred, el_pred, info = localize_cnn_srp_phat(
            x_proc,
            fs_proc,
            mic_pos_sel,
            ch_delay,
            cnn_runtime,
        )

    else:
        raise ValueError(f"未知方法：{method_name}")

    cost_ms = (time.perf_counter() - t0) * 1000.0
    info["cost_ms"] = float(cost_ms)

    return az_pred, el_pred, info


def build_method_list(cnn_runtime):
    methods = []

    if RUN_TDOA_GCC_PHAT:
        methods.append("tdoa_gcc_phat")

    if RUN_SRP_PHAT:
        methods.append("srp_phat")

    if RUN_CNN_SRP_PHAT:
        if cnn_runtime is None:
            print("[WARN] CNN runtime 未加载，cnn_srp_phat 不会参与实验。")
        else:
            methods.append("cnn_srp_phat")

    return methods


def evaluate_one_condition(
    frame_32ch,
    methods,
    cnn_runtime,
    audio_path,
    audio_idx,
    crop_start,
    rep,
    snr_db,
    az_true,
    el_true,
    task_id,
    total_tasks,
):
    """三种算法对同一个 32 通道仿真样本进行定位，并返回逐算法结果行。"""

    # 为了公平，三种方法使用同一段仿真 32 通道信号。
    x_srp, fs_srp, mic_pos_srp, ch_delay_srp, ch_idx_srp = preprocess_for_localization(
        frame_32ch,
        SAMPLE_RATE,
        BF_PROC_FS,
    )

    x_tdoa, fs_tdoa, mic_pos_tdoa, ch_delay_tdoa, ch_idx_tdoa = preprocess_for_localization(
        frame_32ch,
        SAMPLE_RATE,
        TDOA_PROC_FS,
    )

    if VERBOSE_EACH_CONDITION:
        print(
            f"[{task_id}/{total_tasks}] "
            f"clip={audio_path.name} | az={az_true:.1f} | el={el_true:.1f} | "
            f"SNR={snr_db:.1f} | pair_rep={rep + 1}/{N_REPEAT_PER_SETTING}",
            flush=True,
        )

    out_rows = []

    for method in methods:
        try:
            if method == "tdoa_gcc_phat":
                az_pred, el_pred, info = run_one_method(
                    method,
                    x_tdoa,
                    fs_tdoa,
                    mic_pos_tdoa,
                    ch_delay_tdoa,
                    cnn_runtime=cnn_runtime,
                )
                used_channels = ",".join(map(str, ch_idx_tdoa.tolist()))
                proc_fs_used = fs_tdoa

            else:
                az_pred, el_pred, info = run_one_method(
                    method,
                    x_srp,
                    fs_srp,
                    mic_pos_srp,
                    ch_delay_srp,
                    cnn_runtime=cnn_runtime,
                )
                used_channels = ",".join(map(str, ch_idx_srp.tolist()))
                proc_fs_used = fs_srp

            if np.isfinite(az_pred) and np.isfinite(el_pred):
                err_az = ang_diff_deg(az_pred, az_true)
                err_el = float(el_pred) - float(el_true)
                err_ang = angular_error_deg(
                    az_pred,
                    el_pred,
                    az_true,
                    el_true,
                )
                valid = 1
            else:
                err_az = np.nan
                err_el = np.nan
                err_ang = np.nan
                valid = 0

            row = {
                "audio_file": str(audio_path),
                "audio_name": audio_path.name,
                "audio_idx": int(audio_idx),
                "crop_start_sample": int(crop_start),
                "repeat": int(rep),
                "pair_id": f"audio{audio_idx}_rep{rep}",
                "snr_db": float(snr_db),
                "az_true_deg": float(az_true),
                "el_true_deg": float(el_true),
                "distance_m": float(SOURCE_DISTANCE_M),

                "method": method,
                "az_pred_deg": float(az_pred) if np.isfinite(az_pred) else np.nan,
                "el_pred_deg": float(el_pred) if np.isfinite(el_pred) else np.nan,
                "az_pred_360_deg": float(wrap_deg360(az_pred)) if np.isfinite(az_pred) else np.nan,

                "err_az_deg": float(err_az) if np.isfinite(err_az) else np.nan,
                "err_el_deg": float(err_el) if np.isfinite(err_el) else np.nan,
                "err_ang_deg": float(err_ang) if np.isfinite(err_ang) else np.nan,
                "valid": int(valid),

                "best_score": float(info.get("best_score", np.nan)),
                "peak_ratio": float(info.get("peak_ratio", np.nan)),
                "peak_margin": float(info.get("peak_margin", np.nan)),
                "num_pairs": int(info.get("num_pairs", 0)),
                "cost_ms": float(info.get("cost_ms", np.nan)),
                "reason": str(info.get("reason", "ok")),

                "proc_fs": float(proc_fs_used),
                "used_channels": used_channels,
            }

            out_rows.append(row)

            if VERBOSE_EACH_CONDITION:
                print(
                    f"    {method:15s} | "
                    f"az_pred={row['az_pred_deg']:8.2f} | "
                    f"el_pred={row['el_pred_deg']:6.2f} | "
                    f"err_ang={row['err_ang_deg']:7.2f} | "
                    f"cost={row['cost_ms']:7.1f} ms | "
                    f"reason={row['reason']}",
                    flush=True,
                )

        except Exception as e:
            print(f"    [ERROR] method={method} | {repr(e)}")

            out_rows.append(
                {
                    "audio_file": str(audio_path),
                    "audio_name": audio_path.name,
                    "audio_idx": int(audio_idx),
                    "crop_start_sample": int(crop_start),
                    "repeat": int(rep),
                    "pair_id": f"audio{audio_idx}_rep{rep}",
                    "snr_db": float(snr_db),
                    "az_true_deg": float(az_true),
                    "el_true_deg": float(el_true),
                    "distance_m": float(SOURCE_DISTANCE_M),

                    "method": method,
                    "az_pred_deg": np.nan,
                    "el_pred_deg": np.nan,
                    "az_pred_360_deg": np.nan,

                    "err_az_deg": np.nan,
                    "err_el_deg": np.nan,
                    "err_ang_deg": np.nan,
                    "valid": 0,

                    "best_score": np.nan,
                    "peak_ratio": np.nan,
                    "peak_margin": np.nan,
                    "num_pairs": 0,
                    "cost_ms": np.nan,
                    "reason": f"error: {repr(e)}",

                    "proc_fs": np.nan,
                    "used_channels": "",
                }
            )

    return out_rows




# =========================================================
# 10A. CPU worker + 单 GPU 主进程混合流水线
# =========================================================
# 设计原则：
# 1) CPU worker 只负责：信号合成、滤波/降采样、TDOA-GCC-PHAT、SRP-PHAT、
#    以及 CNN 所需多-alpha互相关特征提取。
# 2) CUDA 只在主进程中初始化一次。主进程把 worker 返回的特征送到指定 GPU，
#    执行 CNN 前向推理，并在 GPU 上向量化完成 CNN-SRP 空间搜索。
# 3) 避免“多个 multiprocessing worker 各加载一份 CUDA 模型”造成的显存浪费、
#    CUDA context 竞争和启动卡顿。

_WORKER_AUDIO = None
_WORKER_AUDIO_PATH = None
_WORKER_AUDIO_IDX = 0
_WORKER_MIC_POS_FULL = None
_WORKER_SEG_LEN = None


def _set_affinity_safe(core_ids):
    """Ubuntu/Linux 下设置 CPU affinity；其他平台自动忽略。"""
    if not hasattr(os, "sched_setaffinity"):
        return
    try:
        os.sched_setaffinity(0, set(int(x) for x in core_ids))
    except Exception as e:
        print(f"[WARN] CPU affinity 设置失败: {e}", flush=True)


def _init_cpu_worker(audio_path, audio_idx):
    """CPU worker 初始化：固定一个 CPU 核，只加载音频，不触碰 CUDA。"""
    global _WORKER_AUDIO, _WORKER_AUDIO_PATH, _WORKER_AUDIO_IDX
    global _WORKER_MIC_POS_FULL, _WORKER_SEG_LEN

    ident = mp.current_process()._identity
    worker_idx = (int(ident[0]) - 1) if ident else 0
    core = WORKER_CPU_CORES[worker_idx % len(WORKER_CPU_CORES)]
    _set_affinity_safe([core])

    # 每个 worker 内部库只用单线程，避免 15 worker × BLAS线程 过度订阅。
    if torch is not None:
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass

    _WORKER_AUDIO_PATH = Path(audio_path)
    _WORKER_AUDIO_IDX = int(audio_idx)
    _WORKER_AUDIO, _ = load_audio_mono(_WORKER_AUDIO_PATH, target_sr=SAMPLE_RATE)
    _WORKER_MIC_POS_FULL = build_mic_positions_xyz()
    _WORKER_SEG_LEN = int(round(SEG_DUR_SEC * SAMPLE_RATE))


def _parallel_context():
    try:
        return mp.get_context(MP_START_METHOD)
    except ValueError:
        return mp.get_context("spawn")


def _common_rep_seed(audio_idx, rep):
    """同一 rep 在所有方位角/SNR 条件下得到相同源片段和基础噪声。"""
    return int(RANDOM_SEED + 1000003 * (int(audio_idx) + 1) + 7919 * (int(rep) + 1))


def _build_channel_ffts(x, n_fft):
    """一次性计算所有通道 FFT，供 496 个麦克风对复用。"""
    return np.fft.rfft(np.asarray(x, dtype=np.float32), n=n_fft, axis=1)


def build_srp_phat_cache_fast(x, alpha=1.0):
    """与原 build_srp_phat_cache 等价，但每个通道的前向 FFT 只计算一次。"""
    x = np.asarray(x, dtype=np.float32)
    c, n = x.shape
    n_fft = _next_pow2(2 * n)
    X = _build_channel_ffts(x, n_fft)

    pairs = list(itertools.combinations(range(c), 2))
    corrs = []
    centers = []
    weights = np.ones(len(pairs), dtype=np.float64)

    for i, j in pairs:
        G = X[i] * np.conj(X[j])
        G_abs = np.abs(G)
        G = G / ((G_abs ** float(alpha)) + GCC_EPS)
        cc = np.fft.irfft(G, n=n_fft)
        cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))
        corrs.append(cc_shifted.astype(np.float32))
        centers.append(len(cc_shifted) // 2)

    return pairs, corrs, centers, weights


def build_tdoa_gcc_phat_cache_fast(x, fs, mic_pos_xyz):
    """传统 TDOA-GCC-PHAT cache；只优化前向FFT复用，不改变峰值判据。"""
    x = np.asarray(x, dtype=np.float32)
    c, n = x.shape
    n_fft = _next_pow2(2 * n)
    X = _build_channel_ffts(x, n_fft)

    pairs = []
    lag_hats = []
    pair_weights = []
    pair_peak_ratios = []
    pair_peak_margins = []

    for i, j in itertools.combinations(range(c), 2):
        G = X[i] * np.conj(X[j])
        G_abs = np.abs(G)
        G = G / (G_abs + GCC_EPS)
        cc = np.fft.irfft(G, n=n_fft)
        cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))
        center = len(cc_shifted) // 2

        dist_ij = float(np.linalg.norm(np.asarray(mic_pos_xyz[i]) - np.asarray(mic_pos_xyz[j])))
        max_lag = int(np.ceil(dist_ij / float(SOUND_SPEED) * float(fs)))
        max_lag += int(TDOA_MAX_LAG_MARGIN_SAMPLES)
        max_lag = max(1, min(max_lag, center - 1, len(cc_shifted) - center - 2))

        lo = center - max_lag
        hi = center + max_lag + 1
        seg = cc_shifted[lo:hi].astype(np.float64)
        if len(seg) < 3:
            continue

        score_seg = np.abs(seg) if TDOA_USE_ABS_PEAK else seg
        best_local = int(np.argmax(score_seg))
        best_value = float(score_seg[best_local])

        order = np.argsort(score_seg)[::-1]
        second_value = 0.0
        for idx in order:
            idx = int(idx)
            if abs(idx - best_local) > 2:
                second_value = float(score_seg[idx])
                break

        peak_ratio = safe_div(best_value, abs(second_value) + 1e-12)
        peak_margin = safe_div(best_value - second_value, abs(best_value) + 1e-12)
        delta = parabolic_refine_peak_y(score_seg, best_local)
        lag_hat = float((lo + best_local + delta) - center)
        lag_hat = float(TDOA_OBS_LAG_SIGN) * lag_hat

        ok = (
            np.isfinite(lag_hat)
            and best_value > 0.0
            and peak_ratio >= TDOA_PAIR_MIN_PEAK_RATIO
            and peak_margin >= TDOA_PAIR_MIN_PEAK_MARGIN
        )
        if not ok:
            continue

        pairs.append((i, j))
        lag_hats.append(lag_hat)
        pair_weights.append(max(float(peak_margin), 1e-3))
        pair_peak_ratios.append(float(peak_ratio))
        pair_peak_margins.append(float(peak_margin))

    info = {
        "num_tdoa_pairs": int(len(pairs)),
        "mean_pair_peak_ratio": float(np.mean(pair_peak_ratios)) if pair_peak_ratios else 0.0,
        "mean_pair_peak_margin": float(np.mean(pair_peak_margins)) if pair_peak_margins else 0.0,
    }
    return (
        pairs,
        np.asarray(lag_hats, dtype=np.float64),
        np.asarray(pair_weights, dtype=np.float64),
        info,
    )


def localize_srp_phat_fast(x, fs, mic_pos_xyz, ch_delay):
    cache = build_srp_phat_cache_fast(x, alpha=SRP_PHAT_ALPHA)

    def score_func(az, el):
        return srp_score_for_azel_from_cache(cache, fs, mic_pos_xyz, ch_delay, az, el)

    az, el, info = localize_by_grid_search(score_func)
    info["method"] = "srp_phat"
    info["num_pairs"] = len(cache[0])
    return az, el, info


def localize_tdoa_gcc_phat_fast(x, fs, mic_pos_xyz, ch_delay):
    cache = build_tdoa_gcc_phat_cache_fast(x, fs, mic_pos_xyz)
    tdoa_info = cache[3]
    if int(tdoa_info.get("num_tdoa_pairs", 0)) < TDOA_MIN_VALID_PAIRS:
        return np.nan, np.nan, {
            "method": "tdoa_gcc_phat",
            "best_score": np.nan,
            "second_score": np.nan,
            "peak_ratio": np.nan,
            "peak_margin": np.nan,
            "num_pairs": int(tdoa_info.get("num_tdoa_pairs", 0)),
            "reason": "too_few_valid_tdoa_pairs",
        }

    def score_func(az, el):
        return tdoa_score_for_azel_from_cache(cache, fs, mic_pos_xyz, ch_delay, az, el)

    az, el, info = localize_by_grid_search(score_func)
    info["method"] = "tdoa_gcc_phat"
    info["num_pairs"] = int(tdoa_info.get("num_tdoa_pairs", 0))
    info["mean_pair_peak_ratio"] = float(tdoa_info.get("mean_pair_peak_ratio", 0.0))
    info["mean_pair_peak_margin"] = float(tdoa_info.get("mean_pair_peak_margin", 0.0))
    info["reason"] = "ok"
    return az, el, info


def build_cnn_features_cpu_fast(x):
    """CPU 侧构造 [num_pairs, K, 2L+1] 多-alpha特征；不做训练集标准化。"""
    x = np.asarray(x, dtype=np.float32)
    c, n = x.shape
    n_fft = _next_pow2(2 * n)
    X = _build_channel_ffts(x, n_fft)
    pairs = list(itertools.combinations(range(c), 2))
    K = len(SOFT_PHAT_ALPHA_LIST)
    n_lags = 2 * int(TDOA_MAX_LAG) + 1
    features = np.empty((len(pairs), K, n_lags), dtype=np.float32)

    for pidx, (i, j) in enumerate(pairs):
        G0 = X[i] * np.conj(X[j])
        G_abs = np.abs(G0)
        for k, alpha in enumerate(SOFT_PHAT_ALPHA_LIST):
            G = G0 / ((G_abs ** float(alpha)) + GCC_EPS)
            cc = np.fft.irfft(G, n=n_fft)
            cc_shifted = np.concatenate((cc[-(n_fft // 2):], cc[:(n_fft // 2)]))
            center = len(cc_shifted) // 2
            lo = center - int(TDOA_MAX_LAG)
            hi = center + int(TDOA_MAX_LAG) + 1
            row = cc_shifted[lo:hi].astype(np.float32, copy=False)
            if MULTI_ALPHA_NORMALIZE_EACH_CC:
                row = row / (np.max(np.abs(row)) + GCC_EPS)
            features[pidx, k] = row

    return features, pairs


def _make_result_row(audio_path, audio_idx, crop_start, rep, snr_db, az_true, el_true,
                     method, az_pred, el_pred, info, proc_fs_used, used_channels,
                     extra_cost_ms=0.0):
    if np.isfinite(az_pred) and np.isfinite(el_pred):
        err_az = ang_diff_deg(az_pred, az_true)
        err_el = float(el_pred) - float(el_true)
        err_ang = angular_error_deg(az_pred, el_pred, az_true, el_true)
        valid = 1
    else:
        err_az = np.nan
        err_el = np.nan
        err_ang = np.nan
        valid = 0

    return {
        "audio_file": str(audio_path),
        "audio_name": Path(audio_path).name,
        "audio_idx": int(audio_idx),
        "crop_start_sample": int(crop_start),
        "repeat": int(rep),
        "pair_id": f"audio{audio_idx}_rep{rep}",
        "snr_db": float(snr_db),
        "az_true_deg": float(az_true),
        "el_true_deg": float(el_true),
        "distance_m": float(SOURCE_DISTANCE_M),
        "method": method,
        "az_pred_deg": float(az_pred) if np.isfinite(az_pred) else np.nan,
        "el_pred_deg": float(el_pred) if np.isfinite(el_pred) else np.nan,
        "az_pred_360_deg": float(wrap_deg360(az_pred)) if np.isfinite(az_pred) else np.nan,
        "err_az_deg": float(err_az) if np.isfinite(err_az) else np.nan,
        "err_el_deg": float(err_el) if np.isfinite(err_el) else np.nan,
        "err_ang_deg": float(err_ang) if np.isfinite(err_ang) else np.nan,
        "valid": int(valid),
        "best_score": float(info.get("best_score", np.nan)),
        "peak_ratio": float(info.get("peak_ratio", np.nan)),
        "peak_margin": float(info.get("peak_margin", np.nan)),
        "num_pairs": int(info.get("num_pairs", 0)),
        "cost_ms": float(info.get("cost_ms", 0.0) + float(extra_cost_ms)),
        "reason": str(info.get("reason", "ok")),
        "proc_fs": float(proc_fs_used),
        "used_channels": str(used_channels),
    }


def _cpu_prepare_one_condition(frame_32ch, audio_path, audio_idx, crop_start, rep,
                               snr_db, az_true, el_true):
    """CPU worker：完成两个传统算法并返回 CNN 原始特征。"""
    # 两种方法处理采样率相同时只预处理一次。
    x_srp, fs_srp, mic_pos_srp, ch_delay_srp, ch_idx_srp = preprocess_for_localization(
        frame_32ch, SAMPLE_RATE, BF_PROC_FS
    )
    if int(TDOA_PROC_FS) == int(BF_PROC_FS):
        x_tdoa = x_srp
        fs_tdoa = fs_srp
        mic_pos_tdoa = mic_pos_srp
        ch_delay_tdoa = ch_delay_srp
        ch_idx_tdoa = ch_idx_srp
    else:
        x_tdoa, fs_tdoa, mic_pos_tdoa, ch_delay_tdoa, ch_idx_tdoa = preprocess_for_localization(
            frame_32ch, SAMPLE_RATE, TDOA_PROC_FS
        )

    rows = []
    if RUN_TDOA_GCC_PHAT:
        t0 = time.perf_counter()
        try:
            azp, elp, info = localize_tdoa_gcc_phat_fast(
                x_tdoa, fs_tdoa, mic_pos_tdoa, ch_delay_tdoa
            )
            info["cost_ms"] = (time.perf_counter() - t0) * 1000.0
        except Exception as e:
            azp, elp = np.nan, np.nan
            info = {"reason": f"error: {repr(e)}", "cost_ms": (time.perf_counter()-t0)*1000.0}
        rows.append(_make_result_row(
            audio_path, audio_idx, crop_start, rep, snr_db, az_true, el_true,
            "tdoa_gcc_phat", azp, elp, info, fs_tdoa,
            ",".join(map(str, ch_idx_tdoa.tolist()))
        ))

    if RUN_SRP_PHAT:
        t0 = time.perf_counter()
        try:
            azp, elp, info = localize_srp_phat_fast(
                x_srp, fs_srp, mic_pos_srp, ch_delay_srp
            )
            info["cost_ms"] = (time.perf_counter() - t0) * 1000.0
        except Exception as e:
            azp, elp = np.nan, np.nan
            info = {"reason": f"error: {repr(e)}", "cost_ms": (time.perf_counter()-t0)*1000.0}
        rows.append(_make_result_row(
            audio_path, audio_idx, crop_start, rep, snr_db, az_true, el_true,
            "srp_phat", azp, elp, info, fs_srp,
            ",".join(map(str, ch_idx_srp.tolist()))
        ))

    feature_t0 = time.perf_counter()
    cnn_features = None
    if RUN_CNN_SRP_PHAT:
        cnn_features, _ = build_cnn_features_cpu_fast(x_srp)
    feature_cost_ms = (time.perf_counter() - feature_t0) * 1000.0

    ico_features = None
    ico_feature_cost_ms = 0.0
    if RUN_ICO_DOA:
        from ico_doa_baseline import (checkpoint_profile, extract_features,
                                      preprocess_training_audio)
        ico_t0 = time.perf_counter()
        ico_x = preprocess_training_audio(frame_32ch.T, SAMPLE_RATE)
        ico_features = extract_features(ico_x, profile=checkpoint_profile(ICO_DOA_CHECKPOINT),
                                        mic_xyz_m=mic_pos_srp)
        ico_feature_cost_ms = (time.perf_counter() - ico_t0) * 1000.0

    payload = {
        "audio_path": str(audio_path),
        "audio_idx": int(audio_idx),
        "crop_start": int(crop_start),
        "rep": int(rep),
        "snr_db": float(snr_db),
        "az_true": float(az_true),
        "el_true": float(el_true),
        "rows": rows,
        "cnn_features": cnn_features,
        "cnn_feature_cost_ms": float(feature_cost_ms),
        "ico_features": ico_features,
        "ico_feature_cost_ms": float(ico_feature_cost_ms),
        "fs_srp": float(fs_srp),
        "mic_pos_srp": np.asarray(mic_pos_srp, dtype=np.float64),
        "ch_delay_srp": np.asarray(ch_delay_srp, dtype=np.float64),
        "used_channels": ",".join(map(str, ch_idx_srp.tolist())),
    }
    return payload


def _prepare_gpu_runtime():
    if RUN_CNN_SRP_PHAT:
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError(
                f"物理 GPU {PHYSICAL_GPU_ID} 不可用。当前 CUDA_VISIBLE_DEVICES="
                f"{os.environ.get('CUDA_VISIBLE_DEVICES')}"
            )
        runtime = load_tdoa_cnn_runtime(force_device=GPU_DEVICE, verbose=True)
        if runtime is None:
            raise RuntimeError("CNN 模型加载失败，请检查 TDOA_CNN_MODEL_PATH / NORM_PATH。")
        device = runtime["device"]
        runtime["mu_t"] = torch.as_tensor(runtime["mu"], dtype=torch.float32, device=device)
        runtime["sd_t"] = torch.as_tensor(runtime["sd"], dtype=torch.float32, device=device)
        print(
            f"[GPU] physical GPU={PHYSICAL_GPU_ID} | visible cuda:0="
            f"{torch.cuda.get_device_name(0)}",
            flush=True,
        )
        if RUN_ICO_DOA:
            from ico_doa_baseline import load_runtime
            runtime["ico_doa"] = load_runtime(ICO_DOA_CHECKPOINT, device=device)
            print(f"[GPU] icoDOA checkpoint: {ICO_DOA_CHECKPOINT}", flush=True)
        return runtime
    if RUN_ICO_DOA:
        from ico_doa_baseline import load_runtime
        return {"ico_doa": load_runtime(ICO_DOA_CHECKPOINT, device=GPU_DEVICE)}
    return None


def _gpu_score_grid_from_probs(probs, fs, mic_pos_xyz, ch_delay_samples, az_grid, el_grid):
    """在 GPU 上一次性计算整个 az/el 网格的 CNN-SRP 得分。"""
    device = probs.device
    az_grid = np.asarray(az_grid, dtype=np.float64)
    el_grid = np.asarray(el_grid, dtype=np.float64)
    AZ, EL = np.meshgrid(az_grid, el_grid, indexing="xy")
    az = torch.as_tensor(np.deg2rad(AZ.ravel()), dtype=torch.float64, device=device)
    el = torch.as_tensor(np.deg2rad(EL.ravel()), dtype=torch.float64, device=device)

    u = torch.stack([
        torch.cos(el) * torch.cos(az),
        torch.cos(el) * torch.sin(az),
        torch.sin(el),
    ], dim=1)
    mic = torch.as_tensor(np.asarray(mic_pos_xyz), dtype=torch.float64, device=device)
    chd = torch.as_tensor(np.asarray(ch_delay_samples), dtype=torch.float64, device=device)

    tau = float(STEERING_DELAY_SIGN) * (u @ mic.T) / float(SOUND_SPEED)
    tau = tau - tau.min(dim=1, keepdim=True).values
    delays = tau * float(fs) + chd.view(1, -1)

    c = mic.shape[0]
    pair_i = []
    pair_j = []
    for i, j in itertools.combinations(range(int(c)), 2):
        pair_i.append(i)
        pair_j.append(j)
    pi = torch.as_tensor(pair_i, dtype=torch.long, device=device)
    pj = torch.as_tensor(pair_j, dtype=torch.long, device=device)

    lag = delays[:, pi] - delays[:, pj]
    center = int(TDOA_MAX_LAG)
    idx = torch.round(lag + center).to(torch.long)
    valid = (idx >= 0) & (idx < probs.shape[1])
    idxc = idx.clamp(0, probs.shape[1] - 1)

    pidx = torch.arange(probs.shape[0], device=device, dtype=torch.long).view(1, -1)
    pidx = pidx.expand(idxc.shape[0], -1)
    vals = probs[pidx, idxc]
    vals = vals * valid.to(vals.dtype)
    denom = valid.sum(dim=1).clamp_min(1).to(vals.dtype)
    scores = vals.sum(dim=1) / denom

    return scores.reshape(len(el_grid), len(az_grid))


@torch.no_grad()
def gpu_localize_cnn_from_features(features, fs, mic_pos_xyz, ch_delay_samples, cnn_runtime):
    """CNN 推理 + CNN-SRP 网格搜索全部由主进程指定 GPU 完成。"""
    t0 = time.perf_counter()
    device = cnn_runtime["device"]
    feat = torch.from_numpy(np.asarray(features, dtype=np.float32)).to(device, non_blocking=False)
    feat = (feat - cnn_runtime["mu_t"].unsqueeze(0)) / cnn_runtime["sd_t"].unsqueeze(0)

    probs = []
    bs = int(max(1, GPU_CNN_BATCH_SIZE))
    for st in range(0, feat.shape[0], bs):
        xb = feat[st:st + bs].unsqueeze(1)
        logits = cnn_runtime["model"](xb)
        probs.append(torch.softmax(logits, dim=1))
    probs = torch.cat(probs, dim=0)

    az_coarse = np.arange(
        AZ_SCAN_COARSE_START,
        AZ_SCAN_COARSE_END + 0.5 * AZ_SCAN_COARSE_STEP,
        AZ_SCAN_COARSE_STEP,
        dtype=np.float64,
    )
    el_coarse = np.arange(
        EL_SCAN_COARSE_START,
        EL_SCAN_COARSE_END + 0.5 * EL_SCAN_COARSE_STEP,
        EL_SCAN_COARSE_STEP,
        dtype=np.float64,
    )
    sc = _gpu_score_grid_from_probs(probs, fs, mic_pos_xyz, ch_delay_samples, az_coarse, el_coarse)
    flat_idx = int(torch.argmax(sc).item())
    best_iel_c, best_iaz_c = np.unravel_index(flat_idx, sc.shape)
    az0 = float(az_coarse[best_iaz_c])
    el0 = float(el_coarse[best_iel_c])

    az_fine = np.arange(
        az0 - AZ_REFINE_HALF_RANGE,
        az0 + AZ_REFINE_HALF_RANGE + 0.5 * AZ_SCAN_FINE_STEP,
        AZ_SCAN_FINE_STEP,
        dtype=np.float64,
    )
    az_fine = np.asarray([wrap_deg180(x) for x in az_fine], dtype=np.float64)
    el_fine = np.arange(
        el0 - EL_REFINE_HALF_RANGE,
        el0 + EL_REFINE_HALF_RANGE + 0.5 * EL_SCAN_FINE_STEP,
        EL_SCAN_FINE_STEP,
        dtype=np.float64,
    )
    el_fine = np.clip(el_fine, EL_SCAN_COARSE_START, EL_SCAN_COARSE_END)
    el_fine = np.unique(np.round(el_fine, 10))

    sf = _gpu_score_grid_from_probs(probs, fs, mic_pos_xyz, ch_delay_samples, az_fine, el_fine)
    sf_cpu = sf.detach().cpu().numpy()
    flat_idx = int(np.argmax(sf_cpu))
    best_iel_f, best_iaz_f = np.unravel_index(flat_idx, sf_cpu.shape)
    az_refined, el_refined = refine_2d_peak(
        sf_cpu, az_fine, el_fine, best_iel_f, best_iaz_f
    )
    best_score, second_score, peak_ratio, peak_margin = compute_peak_metrics_2d(
        sf_cpu, best_iel_f, best_iaz_f
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    cost_ms = (time.perf_counter() - t0) * 1000.0

    info = {
        "method": "cnn_srp_phat",
        "best_score": float(best_score),
        "second_score": float(second_score),
        "peak_ratio": float(peak_ratio),
        "peak_margin": float(peak_margin),
        "num_pairs": int(probs.shape[0]),
        "reason": "ok",
        "cost_ms": float(cost_ms),
    }
    return float(az_refined), float(el_refined), info


def _finish_payload_on_gpu(payload, cnn_runtime):
    rows = list(payload["rows"])
    if RUN_CNN_SRP_PHAT:
        try:
            azp, elp, info = gpu_localize_cnn_from_features(
                payload["cnn_features"],
                payload["fs_srp"],
                payload["mic_pos_srp"],
                payload["ch_delay_srp"],
                cnn_runtime,
            )
        except Exception as e:
            azp, elp = np.nan, np.nan
            info = {"reason": f"error: {repr(e)}", "cost_ms": 0.0, "num_pairs": 0}
        rows.append(_make_result_row(
            payload["audio_path"], payload["audio_idx"], payload["crop_start"],
            payload["rep"], payload["snr_db"], payload["az_true"], payload["el_true"],
            "cnn_srp_phat", azp, elp, info, payload["fs_srp"], payload["used_channels"],
            extra_cost_ms=payload["cnn_feature_cost_ms"],
        ))
    if RUN_ICO_DOA:
        from ico_doa_baseline import localize, profile_spec
        ico_t0 = time.perf_counter()
        try:
            azp, elp = localize(payload["ico_features"], payload["mic_pos_srp"],
                                cnn_runtime["ico_doa"])
            info = {"reason": "ok", "num_pairs": len(profile_spec(cnn_runtime["ico_doa"]["feature_profile"])[1]),
                    "cost_ms": (time.perf_counter() - ico_t0) * 1000.0}
        except Exception as e:
            azp, elp = np.nan, np.nan
            info = {"reason": f"error: {repr(e)}", "num_pairs": 0,
                    "cost_ms": (time.perf_counter() - ico_t0) * 1000.0}
        rows.append(_make_result_row(
            payload["audio_path"], payload["audio_idx"], payload["crop_start"],
            payload["rep"], payload["snr_db"], payload["az_true"], payload["el_true"],
            "ico_doa", azp, elp, info, payload["fs_srp"],
            ",".join(map(str, profile_spec(cnn_runtime["ico_doa"]["feature_profile"])[0].tolist())),
            extra_cost_ms=payload["ico_feature_cost_ms"],
        ))
    return rows


def _worker_az_task(task):
    """小任务粒度：一个 (repeat, azimuth) 条件。配对性由 repeat 固定随机种子保证。"""
    rep, az_true, el_true, snr_db = task
    seed = _common_rep_seed(_WORKER_AUDIO_IDX, rep)
    rng = np.random.default_rng(seed)
    mono, crop_start = random_crop_or_pad(_WORKER_AUDIO, _WORKER_SEG_LEN, rng)
    base_noise = generate_base_white_noise((NUM_CHANNELS, _WORKER_SEG_LEN), rng)

    clean_32ch, _ = simulate_array_signal_far_field_clean(
        mono=mono,
        mic_pos_xyz=_WORKER_MIC_POS_FULL,
        az_deg=az_true,
        el_deg=el_true,
        fs=SAMPLE_RATE,
    )
    frame_32ch = add_paired_white_noise_snr(clean_32ch, snr_db, base_noise)
    return _cpu_prepare_one_condition(
        frame_32ch, _WORKER_AUDIO_PATH, _WORKER_AUDIO_IDX, crop_start, rep,
        snr_db, az_true, el_true
    )


def run_simulation_experiment():
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_files = find_audio_files()
    if len(audio_files) == 0:
        raise RuntimeError("未找到源音频。")

    # 主进程与 worker 总共限制在本脚本的 16 个逻辑核心内。
    _set_affinity_safe(CPU_CORE_IDS)
    cnn_runtime = _prepare_gpu_runtime()

    print("\n========== 15 CPU worker + GPU0 配对方位角 Monte Carlo ==========")
    print(f"系统逻辑处理器 = {CPU_COUNT}")
    print(f"本脚本 CPU 核 = {CPU_CORE_IDS[0]}-{CPU_CORE_IDS[-1]} (共 {len(CPU_CORE_IDS)} 核)")
    print(f"CPU worker = {N_WORKERS}; 主进程/GPU调度核 = {PARENT_CPU_CORE}")
    print(f"物理 GPU = {PHYSICAL_GPU_ID} (脚本内显示为 cuda:0)")
    print(f"方位角数量 = {len(AZ_LIST_DEG)}")
    print(f"每个方位角配对重复次数 = {N_REPEAT_PER_SETTING}")
    print("任务粒度 = 1 个 repeat × 1 个方位角；同一 repeat 通过固定 seed 保证源片段和噪声配对。")
    print("===============================================================\n")

    all_rows = []
    t_start = time.perf_counter()
    total_done = 0

    for audio_idx, audio_path in enumerate(audio_files):
        print(f"[AUDIO] {audio_idx + 1}/{len(audio_files)}: {audio_path}", flush=True)
        tasks = [
            (rep, float(az), float(el), float(snr))
            for rep in range(N_REPEAT_PER_SETTING)
            for el in EL_LIST_DEG
            for snr in SNR_LIST_DB
            for az in AZ_LIST_DEG
        ]
        total_tasks = len(tasks)
        ctx = _parallel_context()
        with ctx.Pool(
            processes=N_WORKERS,
            initializer=_init_cpu_worker,
            initargs=(str(audio_path), audio_idx),
        ) as pool:
            # worker 已启动后，主进程固定到调度核。
            _set_affinity_safe([PARENT_CPU_CORE])
            iterator = pool.imap_unordered(_worker_az_task, tasks, chunksize=1)
            for done, payload in enumerate(iterator, 1):
                all_rows.extend(_finish_payload_on_gpu(payload, cnn_runtime))
                total_done += 1
                if done == 1 or done % PROGRESS_EVERY == 0 or done == total_tasks:
                    elapsed = time.perf_counter() - t_start
                    rate = total_done / max(elapsed, 1e-9)
                    remain = (total_tasks * len(audio_files) - total_done) / max(rate, 1e-9)
                    print(
                        f"[PROGRESS] {done}/{total_tasks} conditions | "
                        f"last rep={payload['rep']} az={payload['az_true']:.1f}° | "
                        f"elapsed={elapsed/60:.1f} min | ETA≈{remain/60:.1f} min",
                        flush=True,
                    )

    df = pd.DataFrame(all_rows)
    if REUSE_BASELINE_RESULTS:
        baseline = pd.read_csv(BASELINE_RESULTS_CSV)
        expected = len(audio_files) * N_REPEAT_PER_SETTING * len(AZ_LIST_DEG) * len(EL_LIST_DEG) * len(SNR_LIST_DB)
        if len(baseline) != 3 * expected or len(df) != expected:
            raise ValueError("Existing baseline CSV does not match this azimuth trial count")
        if set(np.round(baseline["az_true_deg"].unique(), 6)) != set(np.round(AZ_LIST_DEG, 6)):
            raise ValueError("Existing baseline CSV uses different azimuth settings")
        keys = ["audio_name", "audio_idx", "repeat", "pair_id", "snr_db",
                "az_true_deg", "el_true_deg", "distance_m"]
        matched = df[keys + ["crop_start_sample"]].merge(
            baseline[keys + ["crop_start_sample"]].drop_duplicates(keys),
            on=keys, how="left", suffixes=("_new", "_baseline"), validate="one_to_one")
        if matched["crop_start_sample_baseline"].isna().any() or not (
                matched["crop_start_sample_new"] == matched["crop_start_sample_baseline"]).all():
            raise ValueError("Existing baseline CSV uses different audio crops")
        df = pd.concat((baseline, df), ignore_index=True)
    result_csv = out_dir / "doa_sim_all_results.csv"
    if REUSE_BASELINE_RESULTS:
        # Keep the paper's original three-method CSV rows byte-for-byte intact.
        # Re-serializing them through pandas changes a few floating-point last digits.
        new_rows = df.iloc[len(baseline):].to_csv(
            index=False, header=False, lineterminator="\n").encode("utf-8")
        result_csv.write_bytes(BASELINE_RESULTS_CSV.read_bytes() + new_rows)
    else:
        df.to_csv(result_csv, index=False, encoding="utf-8-sig")
    print(f"\n[SAVE] all results: {result_csv}")
    summary_df = make_summary(df)
    summary_csv = out_dir / "doa_sim_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    print(f"[SAVE] summary: {summary_csv}")
    plot_results(df, summary_df, out_dir)
    elapsed = time.perf_counter() - t_start
    print(f"\n全部方位角实验完成，总耗时 {elapsed/60:.2f} min。")
    return df, summary_df

def make_summary(df):
    def _rmse_series(s):
        return rmse(s.values)

    def _mae_series(s):
        return mae(s.values)

    def _p95_series(s):
        return p95(s.values)

    summary = (
        df.groupby(["method", "snr_db", "az_true_deg", "el_true_deg"], dropna=False)
        .agg(
            n=("valid", "count"),
            valid_rate=("valid", "mean"),
            rmse_az_deg=("err_az_deg", _rmse_series),
            mae_az_deg=("err_az_deg", _mae_series),
            p95_az_deg=("err_az_deg", _p95_series),
            rmse_el_deg=("err_el_deg", _rmse_series),
            mae_el_deg=("err_el_deg", _mae_series),
            p95_el_deg=("err_el_deg", _p95_series),
            rmse_ang_deg=("err_ang_deg", _rmse_series),
            mae_ang_deg=("err_ang_deg", _mae_series),
            p95_ang_deg=("err_ang_deg", _p95_series),
            mean_cost_ms=("cost_ms", "mean"),
            mean_num_pairs=("num_pairs", "mean"),
        )
        .reset_index()
    )

    return summary


# =========================================================
# 11. 画图
# =========================================================

def plot_results(df, summary_df, out_dir):
    """方位角实验专用绘图：完整尺度 + 低误差局部放大，同时输出 P95。"""
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures_paired_azimuth"
    fig_dir.mkdir(parents=True, exist_ok=True)

    methods = sorted(df["method"].dropna().unique().tolist())
    snrs = sorted(df["snr_db"].dropna().unique().tolist())
    els = sorted(df["el_true_deg"].dropna().unique().tolist())

    method_label = {
        "cnn_srp_phat": "CNN-SRP-PHAT",
        "ico_doa": "icoDOA",
        "srp_phat": "SRP-PHAT",
        "tdoa_gcc_phat": "TDOA-GCC-PHAT",
    }

    for snr in snrs:
        for el in els:
            sub = summary_df[
                (summary_df["snr_db"] == snr)
                & (summary_df["el_true_deg"] == el)
            ].copy()

            if len(sub) == 0:
                continue

            # -------- 图 A：完整 RMSE --------
            plt.figure(figsize=(10, 5.5))
            for method in methods:
                sm = sub[sub["method"] == method].sort_values("az_true_deg")
                if len(sm) == 0:
                    continue
                plt.plot(
                    sm["az_true_deg"].values,
                    sm["rmse_ang_deg"].values,
                    marker="o",
                    markersize=3.5,
                    linewidth=1.5,
                    label=method_label.get(method, method),
                )

            plt.xlabel("Azimuth (deg)")
            plt.ylabel("RMSE (deg)")
            plt.xticks(np.arange(-180, 181, 30))
            plt.grid(True, linestyle="--", alpha=0.35)
            plt.legend()
            plt.tight_layout()
            plt.savefig(
                fig_dir / f"rmse_vs_az_full_snr_{snr:g}_el_{el:g}.png",
                dpi=300,
            )
            plt.close()

            # -------- 图 B：完整尺度 + 局部放大（同一数据，不删除异常点） --------
            fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

            low_error_values = []
            for method in methods:
                sm = sub[sub["method"] == method].sort_values("az_true_deg")
                if len(sm) == 0:
                    continue

                x = sm["az_true_deg"].values
                y = sm["rmse_ang_deg"].values
                label = method_label.get(method, method)

                axes[0].plot(x, y, marker="o", markersize=3.5, linewidth=1.5, label=label)
                axes[1].plot(x, y, marker="o", markersize=3.5, linewidth=1.5, label=label)

                # 局部放大尺度主要依据 SRP 与 CNN-SRP 的低误差区域自动确定。
                if method != "tdoa_gcc_phat":
                    low_error_values.extend(y[np.isfinite(y)].tolist())

            if len(low_error_values) > 0:
                zoom_top = max(2.0, 1.25 * float(np.nanpercentile(low_error_values, 95)))
            else:
                all_vals = sub["rmse_ang_deg"].values
                all_vals = all_vals[np.isfinite(all_vals)]
                zoom_top = max(2.0, 0.25 * float(np.nanmax(all_vals))) if len(all_vals) else 2.0

            axes[0].set_ylabel("RMSE (deg)")
            axes[0].grid(True, linestyle="--", alpha=0.35)
            axes[0].legend()
            axes[0].set_title("Full error range")

            axes[1].set_xlabel("Azimuth (deg)")
            axes[1].set_ylabel("RMSE (deg)")
            axes[1].set_ylim(0.0, zoom_top)
            axes[1].set_xticks(np.arange(-180, 181, 30))
            axes[1].grid(True, linestyle="--", alpha=0.35)
            axes[1].set_title(f"Low-error region (0–{zoom_top:.2f} deg)")

            fig.tight_layout()
            fig.savefig(
                fig_dir / f"rmse_vs_az_full_and_zoom_snr_{snr:g}_el_{el:g}.png",
                dpi=300,
            )
            plt.close(fig)

            # -------- 图 C：P95 vs azimuth --------
            plt.figure(figsize=(10, 5.5))
            for method in methods:
                sm = sub[sub["method"] == method].sort_values("az_true_deg")
                if len(sm) == 0:
                    continue
                plt.plot(
                    sm["az_true_deg"].values,
                    sm["p95_ang_deg"].values,
                    marker="o",
                    markersize=3.5,
                    linewidth=1.5,
                    label=method_label.get(method, method),
                )

            plt.xlabel("Azimuth (deg)")
            plt.ylabel("P95 angular error (deg)")
            plt.xticks(np.arange(-180, 181, 30))
            plt.grid(True, linestyle="--", alpha=0.35)
            plt.legend()
            plt.tight_layout()
            plt.savefig(
                fig_dir / f"p95_vs_az_snr_{snr:g}_el_{el:g}.png",
                dpi=300,
            )
            plt.close()

    print(f"[SAVE] figures: {fig_dir}")


# =========================================================
# 12. 主入口
# =========================================================

if __name__ == "__main__":
    run_simulation_experiment()
