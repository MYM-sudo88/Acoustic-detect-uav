import time
import threading
import numpy as np
import scipy.signal as sps
import ftd2xx
from ftd2xx import defines


# =========================================================
# 用户配置
# =========================================================
SERIAL_NUMBER = b"FTADJN4O"   # 改成你的 FT232H 序列号

NUM_CHANNELS = 32
NUM_SPOKES = 8
SAMPLE_RATE = 48000
SOUND_SPEED = 343.0

CHUNK = 65536
LATENCY_MS = 2
BUFFER_SECONDS = 6.0

# 阵列几何
SPOKE_RADII_M = [0.142914, 0.285819, 0.371985, 0.459226]

# =========================================================
# 通道映射：
# 每个辐条内部由原先默认 [0,1,2,3]
# 改为你实测更接近的 [1,0,3,2]
# 即每对共享 Out 的两个麦顺序互换
# =========================================================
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

ARRAY_ROTATION_OFFSET_DEG = 0.0
ARRAY_CLOCKWISE = False
STEERING_DELAY_SIGN = -1.0

# 简单检查参数
STARTUP_WAIT_SEC = 3.0       # 启动后等待几秒再开始分析
ANALYZE_WIN_SEC = 0.8        # 每次分析的音频长度
ANALYZE_INTERVAL_SEC = 1.5   # 每隔多久分析一次

BP_LOW_HZ = 600.0
BP_HIGH_HZ = 2500.0
BP_ORDER = 4

# 粗扫描角度
AZ_SCAN_START = -180.0
AZ_SCAN_END = 180.0
AZ_SCAN_STEP = 5.0

# 是否打印全部32路RMS
PRINT_ALL_RMS = True


# =========================================================
# FPGA framed format
# =========================================================
SYNC = b"\x55\xAA\x5A\xA5"
HEADER_BYTES = 6
PAYLOAD_BYTES = 64
FRAME_BYTES = HEADER_BYTES + PAYLOAD_BYTES


# =========================================================
# FTDI 打开
# =========================================================
def open_ftdi():
    devs = ftd2xx.listDevices(flags=defines.OPEN_BY_SERIAL_NUMBER)
    print("FTDI devices:", devs)

    serial_num = SERIAL_NUMBER
    if serial_num is None:
        for d in devs or []:
            if d:
                serial_num = d
                break

    if serial_num is None:
        raise RuntimeError("没有有效 FTDI 序列号")

    print("Opening FTDI by serial:", serial_num)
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
def wrap_deg180(x):
    return ((float(x) + 180.0) % 360.0) - 180.0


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


def fractional_delay_interp(sig, delay_samples):
    n = len(sig)
    idx = np.arange(n, dtype=np.float64) - float(delay_samples)
    return np.interp(
        idx,
        np.arange(n, dtype=np.float64),
        sig,
        left=0.0,
        right=0.0
    ).astype(np.float32)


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
                return np.concatenate(
                    [self.buf[:, start:], self.buf[:, :self.write_pos]], axis=1
                ).copy()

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
def build_mic_positions_xy():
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
            pos.append([r * c, r * s])

    pos = np.asarray(pos, dtype=np.float64)
    pos_mapped = np.zeros_like(pos)

    # raw_ch -> logical physical position
    for raw_ch, logical_ch in enumerate(CHANNEL_MAP):
        pos_mapped[raw_ch] = pos[logical_ch]

    return pos_mapped


# =========================================================
# 最简单的 1D 粗扫波束形成
# =========================================================
def steering_delays_samples_xy(mic_pos_xy, az_deg, fs, sound_speed=SOUND_SPEED):
    az = np.deg2rad(wrap_deg180(az_deg))
    u = np.array([np.cos(az), np.sin(az)], dtype=np.float64)
    tau = STEERING_DELAY_SIGN * (mic_pos_xy @ u) / float(sound_speed)
    tau = tau - np.min(tau)
    return tau * float(fs)


def beamform_score_for_az(x, fs, mic_pos_xy, az_deg):
    c, n = x.shape
    delays = steering_delays_samples_xy(mic_pos_xy, az_deg, fs)

    aligned = np.zeros_like(x, dtype=np.float32)
    for ch in range(c):
        aligned[ch] = fractional_delay_interp(x[ch], delays[ch])

    bf = np.mean(aligned, axis=0)
    score = float(np.mean(bf * bf) + 1e-12)
    return score


def coarse_doa_scan(x, fs, mic_pos_xy):
    az_grid = np.arange(AZ_SCAN_START, AZ_SCAN_END + 0.5 * AZ_SCAN_STEP, AZ_SCAN_STEP)
    scores = np.zeros(len(az_grid), dtype=np.float64)

    for i, az in enumerate(az_grid):
        scores[i] = beamform_score_for_az(x, fs, mic_pos_xy, az)

    best_idx = int(np.argmax(scores))
    best_az = float(az_grid[best_idx])

    order = np.argsort(scores)[::-1]
    second_score = float(scores[order[1]]) if len(order) > 1 else 0.0
    best_score = float(scores[best_idx])
    peak_ratio = best_score / (second_score + 1e-12)

    return best_az, best_score, second_score, peak_ratio


# =========================================================
# 主程序
# =========================================================
class SimpleArrayChecker:
    def __init__(self):
        self.parser = Framed32Parser()
        self.ring = RingBuffer2D(NUM_CHANNELS, int(BUFFER_SECONDS * SAMPLE_RATE))
        self.running = True
        self.start_time = time.time()
        self.last_analyze_time = 0.0
        self.last_stat_time = 0.0
        self.mic_pos_xy = build_mic_positions_xy()

        print("[INFO] CHANNEL_MAP =", CHANNEL_MAP)

    def ftdi_reader_loop(self):
        dev = open_ftdi()
        print("Start streaming 32ch framed data.")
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

                        now = time.time()
                        if now - self.last_stat_time > 1.0:
                            print(
                                f"[STREAM] frames={self.parser.total_frames} | "
                                f"counter_jumps={self.parser.bad_jumps} | "
                                f"ring_avail={self.ring.available()}"
                            )
                            self.last_stat_time = now
                else:
                    time.sleep(0.001)
        finally:
            dev.close()
            print("FT232H closed.")

    def analyze_once(self):
        now = time.time()
        if (now - self.start_time) < STARTUP_WAIT_SEC:
            return
        if (now - self.last_analyze_time) < ANALYZE_INTERVAL_SEC:
            return

        n = int(ANALYZE_WIN_SEC * SAMPLE_RATE)
        frame = self.ring.latest(n)
        if frame.shape[1] < n:
            return

        # 每通道去均值 + 带通
        x = frame.astype(np.float32, copy=True)
        x = x - np.mean(x, axis=1, keepdims=True)

        y = []
        for ch in range(x.shape[0]):
            sig = bandpass_filter(x[ch], SAMPLE_RATE, BP_LOW_HZ, BP_HIGH_HZ, order=BP_ORDER)
            y.append(sig.astype(np.float32))
        x = np.asarray(y, dtype=np.float32)

        # 每路 RMS
        rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
        order = np.argsort(rms)[::-1]
        top8 = order[:8]

        tstr = time.strftime("%H:%M:%S")

        print("=" * 90)
        print(f"[{tstr}] SIMPLE CHECK")
        if PRINT_ALL_RMS:
            print("RMS32 =", np.round(rms, 4))
        print("TOP8 channels (strong->weak):", top8.tolist())
        print("TOP8 RMS:", np.round(rms[top8], 4).tolist())

        # 用全部32路做最简单粗扫
        x_norm = x / (np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-12))
        best_az, best_score, second_score, peak_ratio = coarse_doa_scan(
            x_norm, SAMPLE_RATE, self.mic_pos_xy
        )

        print(
            f"DOA coarse az = {best_az:.1f} deg | "
            f"score = {best_score:.6f} | "
            f"second = {second_score:.6f} | "
            f"ratio = {peak_ratio:.3f}"
        )

        self.last_analyze_time = now

    def processing_loop(self):
        while self.running:
            try:
                self.analyze_once()
            except Exception as e:
                print("[WARN] process error:", e)
            time.sleep(0.02)

    def run(self):
        t_reader = threading.Thread(target=self.ftdi_reader_loop, daemon=True)
        t_proc = threading.Thread(target=self.processing_loop, daemon=True)
        t_reader.start()
        t_proc.start()

        print("Simple array startup checker running.")
        print("Use a fixed sound source position, e.g. phone/speaker at right 90 deg.")
        print("Restart this script several times and compare RMS32 / TOP8 / DOA coarse az.")
        print("Press Ctrl+C to stop.")

        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping...")
            self.running = False
            t_reader.join(timeout=1.0)
            t_proc.join(timeout=1.0)
            print("Stopped.")


if __name__ == "__main__":
    app = SimpleArrayChecker()
    app.run()