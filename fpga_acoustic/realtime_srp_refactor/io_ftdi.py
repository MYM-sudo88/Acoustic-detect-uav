from __future__ import annotations

import threading
import time

import numpy as np


SYNC = b"\x55\xAA\x5A\xA5"
HEADER_BYTES = 6
PAYLOAD_BYTES = 64
FRAME_BYTES = HEADER_BYTES + PAYLOAD_BYTES


class RingBuffer2D:
    def __init__(self, channels, max_samples):
        self.channels = channels
        self.max_samples = int(max_samples)
        self.buf = np.zeros((channels, self.max_samples), dtype=np.float32)
        self.write_pos = 0
        self.valid = 0
        self.total_pushed = 0
        self.lock = threading.Lock()

    def push(self, x):
        if x.ndim != 2 or x.shape[0] != self.channels:
            raise ValueError("RingBuffer2D.push shape error")
        original_n = x.shape[1]
        n = original_n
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
                self.buf[:, : end - self.max_samples] = x[:, first:]
            self.write_pos = (self.write_pos + n) % self.max_samples
            self.valid = min(self.max_samples, self.valid + n)
            self.total_pushed += original_n

    def latest(self, n):
        return self.latest_with_sample_end(n)[0]

    def latest_with_sample_end(self, n):
        """Return audio and its sample end under the same ring lock."""
        n = int(n)
        with self.lock:
            n = min(n, self.valid)
            sample_end = self.total_pushed
            if n <= 0:
                return np.zeros((self.channels, 0), dtype=np.float32), sample_end
            start = (self.write_pos - n) % self.max_samples
            if start < self.write_pos:
                frame = self.buf[:, start:self.write_pos].copy()
            else:
                frame = np.concatenate([self.buf[:, start:], self.buf[:, :self.write_pos]], axis=1).copy()
            return frame, sample_end

    def available(self):
        with self.lock:
            return int(self.valid)


class Framed32Parser:
    def __init__(self, num_channels=32):
        self.num_channels = int(num_channels)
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
            if len(payload) != PAYLOAD_BYTES:
                self.buf = bytearray(self.buf[i:])
                break
            arr = np.frombuffer(payload, dtype="<i2").astype(np.float32)
            if len(arr) == self.num_channels:
                frames.append(arr)
            if self.last_counter is not None:
                d = (cnt - self.last_counter) & 0xFFFF
                if d != 1:
                    self.bad_jumps += 1
            self.last_counter = cnt
            self.total_frames += 1
            search_pos = i + FRAME_BYTES
        if not frames:
            return np.zeros((self.num_channels, 0), dtype=np.float32)
        return np.stack(frames, axis=0).T


def open_ftdi(cfg):
    import ftd2xx
    from ftd2xx import defines

    devs = ftd2xx.listDevices(flags=defines.OPEN_BY_SERIAL_NUMBER)
    print("FTDI devices:", devs, flush=True)
    serial_num = cfg.serial_number
    if serial_num is None:
        for d in devs or []:
            if d:
                serial_num = d
                break
    if serial_num is None:
        raise RuntimeError("No valid FTDI serial number found")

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
    dev.setLatencyTimer(cfg.latency_ms)
    dev.setUSBParameters(65536, 65536)
    return dev
