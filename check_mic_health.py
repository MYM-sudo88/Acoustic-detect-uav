"""Persistent health check for all 32 raw microphone channels.

This is a hardware/channel diagnostic only. It does not run CNN-SRP-PHAT or
beamforming. For a useful comparison, place a fixed speaker or phone several
meters in front of the array and keep the environment unchanged.

The test compares each channel with the median RMS of the other channels in
the same time window. A channel is marked suspicious only when the condition
persists across many windows, which is more reliable than one RMS printout.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import numpy as np

from realtime_srp_refactor.io_ftdi import Framed32Parser, open_ftdi


# ============================================================
# Normal test configuration
# ============================================================
SERIAL_NUMBER = b"FTADJN4O"
SAMPLE_RATE = 48000
NUM_CHANNELS = 32
DURATION_SEC = 20.0
WINDOW_SEC = 1.0
CHUNK_BYTES = 65536
LOW_RATIO_THRESHOLD = 0.50
HIGH_RATIO_THRESHOLD = 2.00
FLAG_FRACTION_THRESHOLD = 0.50
SAVE_RAW_NPY = False
OUTPUT_DIR = Path(__file__).resolve().parent / "mic_health_tests"

# raw channel -> logical geometry channel used by the current array model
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


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="持续检查32通道麦克风的RMS健康状态")
    parser.add_argument("--duration_sec", type=float, default=DURATION_SEC)
    parser.add_argument("--window_sec", type=float, default=WINDOW_SEC)
    parser.add_argument("--out_dir", default=str(OUTPUT_DIR))
    parser.add_argument("--save_raw_npy", action="store_true", default=SAVE_RAW_NPY)
    return parser


def centered_rms(block: np.ndarray) -> np.ndarray:
    x = block.astype(np.float64, copy=False)
    x = x - np.mean(x, axis=1, keepdims=True)
    return np.sqrt(np.mean(x * x, axis=1) + 1e-12)


def main() -> int:
    args = make_parser().parse_args()
    if args.duration_sec <= 0 or args.window_sec <= 0:
        raise ValueError("duration_sec and window_sec must be positive")

    target_frames = int(round(args.duration_sec * SAMPLE_RATE))
    window_frames = int(round(args.window_sec * SAMPLE_RATE))
    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    session_dir = out_root / time.strftime("health_%Y%m%d_%H%M%S")
    session_dir.mkdir()

    print("[HEALTH] persistent 32-channel microphone check", flush=True)
    print(f"[HEALTH] duration={args.duration_sec:.1f}s window={args.window_sec:.1f}s", flush=True)
    print(f"[HEALTH] low ratio < {LOW_RATIO_THRESHOLD:.2f}; high ratio > {HIGH_RATIO_THRESHOLD:.2f}", flush=True)
    print("[HEALTH] use a fixed sound source for the most meaningful result", flush=True)

    parser32 = Framed32Parser(NUM_CHANNELS)
    device = None
    chunks: List[np.ndarray] = []
    start_time = time.perf_counter()
    last_print = start_time

    try:
        device = open_ftdi(SimpleNamespace(serial_number=SERIAL_NUMBER, latency_ms=2))
        while parser32.total_frames < target_frames:
            queue_size = device.getQueueStatus()
            if queue_size > 0:
                raw = device.read(min(queue_size, CHUNK_BYTES))
                if raw:
                    parser32.feed(raw)
                    block = parser32.parse_available()
                    if block.shape[1] > 0:
                        chunks.append(np.asarray(block, dtype=np.int16))
            else:
                time.sleep(0.001)

            now = time.perf_counter()
            if now - last_print >= 1.0:
                print(
                    f"[HEALTH] frames={parser32.total_frames}/{target_frames} "
                    f"counter_jumps={parser32.bad_jumps}",
                    flush=True,
                )
                last_print = now
    except KeyboardInterrupt:
        print("\n[HEALTH] interrupted by user", flush=True)
    finally:
        if device is not None:
            device.close()
            print("[HEALTH] FTDI closed", flush=True)

    if not chunks:
        raise RuntimeError("No valid frames were recorded")

    data = np.concatenate(chunks, axis=1)[:, :target_frames]
    if args.save_raw_npy:
        np.save(session_dir / "all_channels.npy", data)

    window_rows: List[Dict[str, object]] = []
    window_rms: List[np.ndarray] = []
    for window_id, start in enumerate(range(0, data.shape[1], window_frames)):
        end = min(data.shape[1], start + window_frames)
        if end - start < max(1000, window_frames // 2):
            break
        rms = centered_rms(data[:, start:end])
        # Exclude the channel itself from the reference median.
        reference = np.array(
            [np.median(np.delete(rms, channel)) for channel in range(NUM_CHANNELS)], dtype=np.float64
        )
        ratios = rms / np.maximum(reference, 1e-12)
        window_rms.append(rms)
        for channel in range(NUM_CHANNELS):
            window_rows.append(
                {
                    "window_id": window_id,
                    "start_s": start / SAMPLE_RATE,
                    "end_s": end / SAMPLE_RATE,
                    "raw_channel": channel,
                    "logical_channel": CHANNEL_MAP[channel],
                    "rms": rms[channel],
                    "other_median_rms": reference[channel],
                    "rms_ratio": ratios[channel],
                    "low_flag": int(ratios[channel] < LOW_RATIO_THRESHOLD),
                    "high_flag": int(ratios[channel] > HIGH_RATIO_THRESHOLD),
                }
            )

    window_fields = [
        "window_id", "start_s", "end_s", "raw_channel", "logical_channel", "rms",
        "other_median_rms", "rms_ratio", "low_flag", "high_flag",
    ]
    with (session_dir / "health_windows.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=window_fields)
        writer.writeheader()
        writer.writerows(window_rows)

    rms_matrix = np.stack(window_rms, axis=0)
    summary_rows = []
    for channel in range(NUM_CHANNELS):
        ratios = []
        low_count = 0
        high_count = 0
        for row in window_rows:
            if int(row["raw_channel"]) != channel:
                continue
            ratio = float(row["rms_ratio"])
            ratios.append(ratio)
            low_count += int(row["low_flag"])
            high_count += int(row["high_flag"])
        ratio_array = np.asarray(ratios, dtype=np.float64)
        low_fraction = low_count / max(1, len(ratios))
        high_fraction = high_count / max(1, len(ratios))
        median_ratio = float(np.median(ratio_array)) if ratio_array.size else 0.0
        if low_fraction >= FLAG_FRACTION_THRESHOLD:
            status = "SUSPECT_LOW_GAIN"
        elif high_fraction >= FLAG_FRACTION_THRESHOLD:
            status = "SUSPECT_HIGH_NOISE_OR_GAIN"
        else:
            status = "OK"
        summary_rows.append(
            {
                "raw_channel": channel,
                "logical_channel": CHANNEL_MAP[channel],
                "mean_rms": float(np.mean(rms_matrix[:, channel])),
                "median_rms": float(np.median(rms_matrix[:, channel])),
                "median_ratio": median_ratio,
                "min_ratio": float(np.min(ratio_array)) if ratio_array.size else 0.0,
                "max_ratio": float(np.max(ratio_array)) if ratio_array.size else 0.0,
                "low_fraction": low_fraction,
                "high_fraction": high_fraction,
                "status": status,
            }
        )

    summary_fields = [
        "raw_channel", "logical_channel", "mean_rms", "median_rms", "median_ratio",
        "min_ratio", "max_ratio", "low_fraction", "high_fraction", "status",
    ]
    with (session_dir / "health_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    metadata = {
        "sample_rate": SAMPLE_RATE,
        "num_channels": NUM_CHANNELS,
        "duration_sec": float(data.shape[1] / SAMPLE_RATE),
        "window_sec": args.window_sec,
        "counter_jumps": parser32.bad_jumps,
        "low_ratio_threshold": LOW_RATIO_THRESHOLD,
        "high_ratio_threshold": HIGH_RATIO_THRESHOLD,
        "flag_fraction_threshold": FLAG_FRACTION_THRESHOLD,
        "channel_map_raw_to_logical": CHANNEL_MAP,
        "raw_npy_saved": bool(args.save_raw_npy),
    }
    with (session_dir / "health_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print("\n[HEALTH] summary", flush=True)
    for row in sorted(summary_rows, key=lambda item: float(item["median_ratio"])):
        print(
            f"raw {int(row['raw_channel']):02d} -> logical {int(row['logical_channel']):02d} | "
            f"median_rms={float(row['median_rms']):.4f} | "
            f"ratio={float(row['median_ratio']):.3f} | "
            f"low_fraction={float(row['low_fraction']):.2f} | {row['status']}",
            flush=True,
        )
    print(f"[HEALTH] saved to {session_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
