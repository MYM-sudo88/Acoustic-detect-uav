"""Measure the Raspberry Pi clock relative to the audio PC over a LAN.

Copy this one file to the Raspberry Pi and run ``server`` there. Run ``client``
on the Windows audio PC. No third-party Python packages or clock-setting
privileges are required. The CSV records application-level timestamps; it
does not measure FPGA buffering or GNSS-to-serial output latency.
"""

from __future__ import annotations

import argparse
import csv
import os
import socket
import struct
import sys
import time
from pathlib import Path
from statistics import median


REQUEST = struct.Struct("!4sIQQ")
RESPONSE = struct.Struct("!4sIQQQQQQ")
REQUEST_MAGIC = b"CLK1"
RESPONSE_MAGIC = b"CLK2"
DEFAULT_PORT = 49371

if os.name == "nt":
    import ctypes

    class _FileTime(ctypes.Structure):
        _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    _precise_time = ctypes.WinDLL("kernel32").GetSystemTimePreciseAsFileTime
    _precise_time.argtypes = [ctypes.POINTER(_FileTime)]
    _precise_time.restype = None
    WALL_CLOCK_SOURCE = "GetSystemTimePreciseAsFileTime"

    def wall_time_ns() -> int:
        value = _FileTime()
        _precise_time(ctypes.byref(value))
        filetime_100ns = (value.high << 32) | value.low
        return (filetime_100ns - 116444736000000000) * 100
else:
    WALL_CLOCK_SOURCE = "time.time_ns"

    def wall_time_ns() -> int:
        return time.time_ns()

CSV_FIELDS = [
    "seq", "status", "pc_probe_time", "pc_wall_clock_source", "t1_pc_wall_ns", "t2_pi_wall_ns",
    "t3_pi_wall_ns", "t4_pc_wall_ns", "t1_pc_monotonic_ns",
    "t2_pi_monotonic_ns", "t3_pi_monotonic_ns", "t4_pc_monotonic_ns",
    "offset_pi_minus_pc_ms", "rtt_wall_ms", "rtt_monotonic_ms",
    "offset_lower_ms", "offset_upper_ms", "pc_clock_step_ms",
    "pi_clock_step_ms", "error",
]


def serve(bind: str, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((bind, port))
        print(f"Listening on UDP {bind}:{port}; press Ctrl+C to stop.", flush=True)
        count = 0
        try:
            while True:
                packet, address = sock.recvfrom(256)
                t2_wall = wall_time_ns()
                t2_mono = time.monotonic_ns()
                if len(packet) != REQUEST.size:
                    continue
                magic, seq, t1_wall, t1_mono = REQUEST.unpack(packet)
                if magic != REQUEST_MAGIC:
                    continue

                t3_wall = wall_time_ns()
                t3_mono = time.monotonic_ns()
                reply = RESPONSE.pack(
                    RESPONSE_MAGIC, seq, t1_wall, t1_mono,
                    t2_wall, t2_mono, t3_wall, t3_mono,
                )
                sock.sendto(reply, address)
                count += 1
                if count == 1 or count % 60 == 0:
                    print(f"Replied to {count} probes; latest peer={address[0]}", flush=True)
        except KeyboardInterrupt:
            print(f"Stopped after {count} replies.")


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def probe_once(sock: socket.socket, seq: int, timeout: float,
               max_clock_step_ms: float) -> dict:
    row = {field: "" for field in CSV_FIELDS}
    row["seq"] = seq
    t1_wall = wall_time_ns()
    t1_mono = time.perf_counter_ns()
    row["pc_probe_time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t1_wall / 1e9))
    row["pc_wall_clock_source"] = WALL_CLOCK_SOURCE
    row["t1_pc_wall_ns"] = t1_wall
    row["t1_pc_monotonic_ns"] = t1_mono

    try:
        sock.send(REQUEST.pack(REQUEST_MAGIC, seq, t1_wall, t1_mono))
        deadline = time.perf_counter() + timeout
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise socket.timeout("no matching reply before deadline")
            sock.settimeout(remaining)
            packet = sock.recv(RESPONSE.size)
            t4_wall = wall_time_ns()
            t4_mono = time.perf_counter_ns()
            if len(packet) != RESPONSE.size:
                continue
            magic, received_seq, echoed_t1_wall, echoed_t1_mono, t2_wall, t2_mono, t3_wall, t3_mono = RESPONSE.unpack(packet)
            if (magic, received_seq, echoed_t1_wall, echoed_t1_mono) != (
                RESPONSE_MAGIC, seq, t1_wall, t1_mono
            ):
                continue
            break
    except (OSError, socket.timeout) as exc:
        row["status"] = "timeout" if isinstance(exc, socket.timeout) else "socket_error"
        row["error"] = str(exc)
        return row

    row.update({
        "t2_pi_wall_ns": t2_wall,
        "t3_pi_wall_ns": t3_wall,
        "t4_pc_wall_ns": t4_wall,
        "t2_pi_monotonic_ns": t2_mono,
        "t3_pi_monotonic_ns": t3_mono,
        "t4_pc_monotonic_ns": t4_mono,
    })

    # Each monotonic difference is taken on one host only. Monotonic clock
    # values from different machines are never directly subtracted.
    offset_ns = ((t2_wall - t1_wall) + (t3_wall - t4_wall)) / 2
    rtt_wall_ns = (t4_wall - t1_wall) - (t3_wall - t2_wall)
    rtt_mono_ns = (t4_mono - t1_mono) - (t3_mono - t2_mono)
    pc_step_ns = (t4_wall - t1_wall) - (t4_mono - t1_mono)
    pi_step_ns = (t3_wall - t2_wall) - (t3_mono - t2_mono)
    row.update({
        "offset_pi_minus_pc_ms": offset_ns / 1e6,
        "rtt_wall_ms": rtt_wall_ns / 1e6,
        "rtt_monotonic_ms": rtt_mono_ns / 1e6,
        "offset_lower_ms": (offset_ns - rtt_mono_ns / 2) / 1e6,
        "offset_upper_ms": (offset_ns + rtt_mono_ns / 2) / 1e6,
        "pc_clock_step_ms": pc_step_ns / 1e6,
        "pi_clock_step_ms": pi_step_ns / 1e6,
    })
    if rtt_mono_ns < 0 or t3_mono < t2_mono:
        row["status"] = "invalid_timing"
    elif max(abs(pc_step_ns), abs(pi_step_ns)) > max_clock_step_ms * 1e6:
        row["status"] = "clock_step"
    else:
        row["status"] = "ok"
    return row


def run_client(host: str, port: int, count: int, interval: float,
               timeout: float, output: Path, max_clock_step_ms: float) -> None:
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    offsets: list[float] = []
    rtts: list[float] = []
    errors = 0

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, output.open("x", newline="", encoding="utf-8") as file:
        sock.connect((host, port))
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        file.flush()
        print(f"Probing {host}:{port}; PC wall clock: {WALL_CLOCK_SOURCE}; "
              f"CSV: {output}; press Ctrl+C to stop.", flush=True)
        next_probe = time.perf_counter()
        seq = 0
        try:
            while count == 0 or seq < count:
                wait = next_probe - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                seq += 1
                row = probe_once(sock, seq, timeout, max_clock_step_ms)
                writer.writerow(row)
                file.flush()
                if row["status"] == "ok":
                    offsets.append(float(row["offset_pi_minus_pc_ms"]))
                    rtts.append(float(row["rtt_monotonic_ms"]))
                    print(f"#{seq} Pi-PC={offsets[-1]:+.3f} ms; RTT={rtts[-1]:.3f} ms", flush=True)
                else:
                    errors += 1
                    print(f"#{seq} {row['status']}: {row['error']}", file=sys.stderr, flush=True)
                next_probe = max(next_probe + interval, time.perf_counter())
        except KeyboardInterrupt:
            pass

    print(f"Saved {seq} rows ({len(offsets)} valid, {errors} rejected) to {output}")
    if offsets:
        center = median(offsets)
        spread = [abs(value - center) for value in offsets]
        print(f"Pi-PC offset median={center:+.3f} ms; |offset-median| P95={percentile(spread, 0.95):.3f} ms")
        print(f"RTT min={min(rtts):.3f} ms; RTT P95={percentile(rtts, 0.95):.3f} ms")
        print("Per-probe offset interval is [offset_lower_ms, offset_upper_ms]; "
              "it assumes no clock step and nonnegative network delays.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("server", help="Run on Raspberry Pi")
    server.add_argument("--bind", default="0.0.0.0", help="Interface to listen on")
    server.add_argument("--port", type=int, default=DEFAULT_PORT)
    client = commands.add_parser("client", help="Run on audio PC")
    client.add_argument("--host", required=True, help="Raspberry Pi hotspot IP address")
    client.add_argument("--port", type=int, default=DEFAULT_PORT)
    client.add_argument("--count", type=int, default=0, help="Number of probes; 0 means until Ctrl+C")
    client.add_argument("--interval", type=float, default=1.0, help="Seconds between probes")
    client.add_argument("--timeout", type=float, default=1.0, help="Per-probe response timeout in seconds")
    client.add_argument("--output", type=Path, default=Path(f"network_clock_{time.strftime('%Y%m%d_%H%M%S')}.csv"))
    client.add_argument("--max-clock-step-ms", type=float, default=5.0,
                        help="Reject a probe if either wall clock jumps relative to its monotonic clock")
    args = parser.parse_args()
    if args.command == "server":
        serve(args.bind, args.port)
    else:
        if args.count < 0 or args.interval <= 0 or args.timeout <= 0 or args.max_clock_step_ms <= 0:
            parser.error("count must be >= 0; interval, timeout, and max-clock-step-ms must be positive")
        run_client(args.host, args.port, args.count, args.interval,
                   args.timeout, args.output, args.max_clock_step_ms)


if __name__ == "__main__":
    main()


# 树莓派运行 hostname -I  python3 network_clock_probe.py server --port 55000
# PC 运行  python G:\acoustic_python\fpga_acoustic\rtk\network_clock_probe.py client --host 172.20.146.95 --port 55000 --count 600