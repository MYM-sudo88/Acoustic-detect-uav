import time
import threading
import json
from pathlib import Path

import numpy as np
import scipy.signal as sps
import ftd2xx
from ftd2xx import defines


# =========================================================
# 用户配置
# =========================================================
SERIAL_NUMBER = b"FTADJN4O"

NUM_CHANNELS = 32
SAMPLE_RATE = 48000

CHUNK = 65536
LATENCY_MS = 2
BUFFER_SECONDS = 8.0

# 带通范围：用于吹气/说话触发检测
BP_LOW_HZ = 600.0
BP_HIGH_HZ = 2500.0
BP_ORDER = 4

# 背景基线采样时长
BASELINE_SEC = 1.5

# 每次校准一个物理麦克风时的采样时长
CAPTURE_SEC = 2.0

# 分析窗长度
ANALYZE_WIN_SEC = 0.25

# 在一次 capture 中，每隔多久取一次分析窗
STEP_SEC = 0.06

# 是否打印每次采样的 top 通道
PRINT_TOPK_EACH_STEP = False
PRINT_TOPK = 6

# 输出文件
SAVE_JSON = "mic_channel_calibration.json"


# =========================================================
# 你要按什么物理顺序做校准，就改这里
# 默认：8 个辐条，每个辐条由内到外 4 个麦克风
# =========================================================
PHYSICAL_MIC_ORDER = [
    "spoke0_r1", "spoke0_r2", "spoke0_r3", "spoke0_r4",
    "spoke1_r1", "spoke1_r2", "spoke1_r3", "spoke1_r4",
    "spoke2_r1", "spoke2_r2", "spoke2_r3", "spoke2_r4",
    "spoke3_r1", "spoke3_r2", "spoke3_r3", "spoke3_r4",
    "spoke4_r1", "spoke4_r2", "spoke4_r3", "spoke4_r4",
    "spoke5_r1", "spoke5_r2", "spoke5_r3", "spoke5_r4",
    "spoke6_r1", "spoke6_r2", "spoke6_r3", "spoke6_r4",
    "spoke7_r1", "spoke7_r2", "spoke7_r3", "spoke7_r4",
]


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


def compute_band_rms32(frame_32ch, sr):
    x = frame_32ch.astype(np.float32, copy=True)
    x = x - np.mean(x, axis=1, keepdims=True)

    y = []
    for ch in range(x.shape[0]):
        sig = bandpass_filter(x[ch], sr, BP_LOW_HZ, BP_HIGH_HZ, order=BP_ORDER)
        y.append(sig.astype(np.float32))
    y = np.asarray(y, dtype=np.float32)

    rms = np.sqrt(np.mean(y * y, axis=1) + 1e-12)
    return rms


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
# 主程序
# =========================================================
class MicChannelCalibrator:
    def __init__(self):
        self.parser = Framed32Parser()
        self.ring = RingBuffer2D(NUM_CHANNELS, int(BUFFER_SECONDS * SAMPLE_RATE))
        self.running = True
        self.last_stat_time = 0.0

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

                        now = time.time()
                        if now - self.last_stat_time > 1.0:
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

    def wait_until_enough_audio(self, sec):
        n = int(round(sec * SAMPLE_RATE))
        while self.running:
            if self.ring.available() >= n:
                return
            time.sleep(0.05)

    def measure_baseline(self):
        print("\n请保持安静，开始采集背景基线...", flush=True)
        self.wait_until_enough_audio(BASELINE_SEC)
        n = int(round(BASELINE_SEC * SAMPLE_RATE))
        frame = self.ring.latest(n)
        rms = compute_band_rms32(frame, SAMPLE_RATE)
        print("背景基线 RMS32 =", np.round(rms, 4), flush=True)
        return rms

    def capture_one_physical_mic(self, physical_name, baseline_rms):
        print("\n" + "=" * 90, flush=True)
        print(f"请只对这个物理麦克风吹气/说话： {physical_name}", flush=True)
        input("准备好后按回车开始采集...")

        win_n = int(round(ANALYZE_WIN_SEC * SAMPLE_RATE))
        step_t = float(STEP_SEC)
        deadline = time.time() + CAPTURE_SEC

        best_score = -1.0
        best_ch = None
        best_rms = None
        best_ratio = None

        votes = []

        while time.time() < deadline:
            frame = self.ring.latest(win_n)
            if frame.shape[1] < win_n:
                time.sleep(0.01)
                continue

            rms = compute_band_rms32(frame, SAMPLE_RATE)
            ratio = rms / (baseline_rms + 1e-12)
            ch = int(np.argmax(ratio))
            score = float(ratio[ch])

            votes.append(ch)

            if PRINT_TOPK_EACH_STEP:
                order = np.argsort(ratio)[::-1][:PRINT_TOPK]
                print(
                    f"[STEP] {physical_name} | top={order.tolist()} | "
                    f"ratio={np.round(ratio[order], 3).tolist()}",
                    flush=True
                )

            if score > best_score:
                best_score = score
                best_ch = ch
                best_rms = rms.copy()
                best_ratio = ratio.copy()

            time.sleep(step_t)

        # 多数投票 + 最强峰信息一起看
        if len(votes) == 0:
            return None

        vote_count = {}
        for ch in votes:
            vote_count[ch] = vote_count.get(ch, 0) + 1

        vote_sorted = sorted(vote_count.items(), key=lambda kv: (-kv[1], kv[0]))
        vote_winner = int(vote_sorted[0][0])

        order_ratio = np.argsort(best_ratio)[::-1][:PRINT_TOPK]
        order_rms = np.argsort(best_rms)[::-1][:PRINT_TOPK]

        print(f"[RESULT] physical={physical_name}", flush=True)
        print(f"  最强瞬时通道      = {best_ch}", flush=True)
        print(f"  多数投票通道      = {vote_winner}", flush=True)
        print(f"  最强瞬时 ratio TOP{PRINT_TOPK} = {order_ratio.tolist()}", flush=True)
        print(f"  ratio 值            = {np.round(best_ratio[order_ratio], 3).tolist()}", flush=True)
        print(f"  最强瞬时 RMS   TOP{PRINT_TOPK} = {order_rms.tolist()}", flush=True)
        print(f"  RMS 值              = {np.round(best_rms[order_rms], 3).tolist()}", flush=True)

        return {
            "physical_name": physical_name,
            "best_channel": int(best_ch),
            "vote_winner_channel": int(vote_winner),
            "best_score_ratio": float(best_score),
            "top_ratio_channels": order_ratio.tolist(),
            "top_ratio_values": [float(x) for x in best_ratio[order_ratio]],
            "top_rms_channels": order_rms.tolist(),
            "top_rms_values": [float(x) for x in best_rms[order_rms]],
            "all_vote_counts": {str(k): int(v) for k, v in vote_count.items()},
        }

    def run_calibration(self):
        t_reader = threading.Thread(target=self.ftdi_reader_loop, daemon=True)
        t_reader.start()

        print("Mic channel calibration running.", flush=True)
        print("用途：建立 原始通道号 -> 物理麦克风位置 对照表", flush=True)
        print("建议每次只对一个麦克风近距离吹气/说话，其余不要碰。", flush=True)

        try:
            self.wait_until_enough_audio(2.0)
            baseline_rms = self.measure_baseline()

            results = []
            for idx, name in enumerate(PHYSICAL_MIC_ORDER):
                print(f"\n[{idx+1}/{len(PHYSICAL_MIC_ORDER)}] 即将校准 {name}", flush=True)
                res = self.capture_one_physical_mic(name, baseline_rms)
                if res is None:
                    print(f"[WARN] {name} 未采到有效结果", flush=True)
                    continue
                results.append(res)

            # 汇总表：physical -> raw channel
            print("\n" + "=" * 90, flush=True)
            print("校准汇总：physical -> raw_channel", flush=True)
            mapping = {}
            for r in results:
                raw_ch = int(r["vote_winner_channel"])
                mapping[r["physical_name"]] = raw_ch
                print(f"{r['physical_name']:>10s} -> ch{raw_ch}", flush=True)

            # 反向表：raw channel -> physical
            reverse_mapping = {}
            for k, v in mapping.items():
                reverse_mapping[str(v)] = k

            save_obj = {
                "physical_order": PHYSICAL_MIC_ORDER,
                "baseline_sec": BASELINE_SEC,
                "capture_sec": CAPTURE_SEC,
                "bp_low_hz": BP_LOW_HZ,
                "bp_high_hz": BP_HIGH_HZ,
                "mapping_physical_to_raw": mapping,
                "mapping_raw_to_physical": reverse_mapping,
                "detailed_results": results,
            }

            save_path = Path(SAVE_JSON)
            save_path.write_text(
                json.dumps(save_obj, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            print(f"\n结果已保存到: {save_path.resolve()}", flush=True)

        except KeyboardInterrupt:
            print("\nStopping...", flush=True)
        finally:
            self.running = False
            t_reader.join(timeout=1.0)
            print("Stopped.", flush=True)


if __name__ == "__main__":
    app = MicChannelCalibrator()
    app.run_calibration()