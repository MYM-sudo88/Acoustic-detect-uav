
import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import ftd2xx
from ftd2xx import defines

# =========================================================
# 32通道录音脚本
# 默认录 120 秒（2 分钟）
# 保存为 32 通道 wav
# =========================================================

SERIAL_NUMBER = b"FTADJN4O"

NUM_CHANNELS = 32
SAMPLE_RATE = 48000

CHUNK = 65536
LATENCY_MS = 2

SYNC = b"\x55\xAA\x5A\xA5"
HEADER_BYTES = 6
PAYLOAD_BYTES = 64
FRAME_BYTES = HEADER_BYTES + PAYLOAD_BYTES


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
                arr = np.frombuffer(payload, dtype="<i2")
                if len(arr) == NUM_CHANNELS:
                    frames.append(arr.copy())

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
            return np.zeros((0, NUM_CHANNELS), dtype=np.int16)

        return np.stack(frames, axis=0).astype(np.int16)


def main():
    parser = argparse.ArgumentParser(description="FTDI 32通道录音脚本，默认录2分钟")
    parser.add_argument("--duration_sec", type=float, default=60.0, help="录音时长，默认120秒")
    parser.add_argument("--out", type=str, default="./noise_7-30-5.wav", help="输出wav路径")
    parser.add_argument("--save_npy", action="store_true", help="同时保存 .npy 文件")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dev = open_ftdi()
    parser32 = Framed32Parser()
    chunks = []

    target_frames = int(round(args.duration_sec * SAMPLE_RATE))
    print(f"Start recording {args.duration_sec:.1f} s, target frames = {target_frames}", flush=True)

    t0 = time.time()
    last_print = t0

    try:
        while parser32.total_frames < target_frames:
            rx = dev.getQueueStatus()
            if rx > 0:
                raw = dev.read(min(rx, CHUNK))
                if raw:
                    parser32.feed(raw)
                    x = parser32.parse_available()
                    if x.shape[0] > 0:
                        chunks.append(x)
            else:
                time.sleep(0.001)

            now = time.time()
            if now - last_print > 1.0:
                print(
                    f"[REC] elapsed={now - t0:.1f}s | "
                    f"frames={parser32.total_frames}/{target_frames} | "
                    f"counter_jumps={parser32.bad_jumps}",
                    flush=True
                )
                last_print = now

    finally:
        dev.close()
        print("FT232H closed.", flush=True)

    if not chunks:
        raise RuntimeError("没有录到有效数据")

    data = np.concatenate(chunks, axis=0)
    data = data[:target_frames, :]

    sf.write(str(out_path), data, SAMPLE_RATE, subtype="PCM_16")
    print(f"Saved wav: {out_path}", flush=True)

    if args.save_npy:
        npy_path = out_path.with_suffix(".npy")
        np.save(npy_path, data)
        print(f"Saved npy: {npy_path}", flush=True)

    meta_path = out_path.with_suffix(".txt")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"sample_rate={SAMPLE_RATE}\n")
        f.write(f"num_channels={NUM_CHANNELS}\n")
        f.write(f"num_frames={data.shape[0]}\n")
        f.write(f"duration_sec={data.shape[0] / SAMPLE_RATE:.6f}\n")
        f.write(f"counter_jumps={parser32.bad_jumps}\n")
    print(f"Saved meta: {meta_path}", flush=True)


if __name__ == "__main__":
    main()
