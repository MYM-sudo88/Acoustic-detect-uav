#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import getpass
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

try:
    import serial
except ImportError:
    serial = None


DEFAULT_NMEA_PORT = "/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0"
DEFAULT_RTCM_PORT = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_AO9QH2SK-if00-port0"

BAUDRATE = 115200

NTRIP_USER = os.environ.get("RTK_NTRIP_USER", "")
NTRIP_PASS = os.environ.get("RTK_NTRIP_PASS", "")
NTRIP_HOST = "yd.ytcors.cn"
NTRIP_PORT = 8003
NTRIP_MOUNTPOINT = "RTCM33GRCEJ"

APPROX_LAT = 29.4568
APPROX_LON = 106.5251
APPROX_ALT = 200.0

MIN_QUALITY = "4"
MAX_AGE = 5.0
MAX_HDOP = 1.0
MIN_SATS = 12

# This wire format matches rtk/network_clock_probe.py on the Windows PC.
CLOCK_REQUEST = struct.Struct("!4sIQQ")
CLOCK_RESPONSE = struct.Struct("!4sIQQQQQQ")
CLOCK_REQUEST_MAGIC = b"CLK1"
CLOCK_RESPONSE_MAGIC = b"CLK2"
DEFAULT_CLOCK_PORT = 49371


def clock_server_loop(sock: socket.socket, stop: threading.Event) -> None:
    sock.settimeout(0.5)
    count = 0
    while not stop.is_set():
        try:
            packet, peer = sock.recvfrom(256)
        except socket.timeout:
            continue
        except OSError:
            if stop.is_set():
                break
            raise

        # Both timestamps are taken as close as possible to the UDP events.
        # They are Pi receive/send times, not GNSS measurement epochs.
        t2_wall = time.time_ns()
        t2_mono = time.monotonic_ns()
        if len(packet) != CLOCK_REQUEST.size:
            continue
        magic, seq, t1_wall, t1_mono = CLOCK_REQUEST.unpack(packet)
        if magic != CLOCK_REQUEST_MAGIC:
            continue
        t3_wall = time.time_ns()
        t3_mono = time.monotonic_ns()
        response = CLOCK_RESPONSE.pack(
            CLOCK_RESPONSE_MAGIC, seq, t1_wall, t1_mono,
            t2_wall, t2_mono, t3_wall, t3_mono,
        )
        try:
            sock.sendto(response, peer)
        except OSError:
            if stop.is_set():
                break
            raise
        count += 1
        if count == 1 or count % 60 == 0:
            print(f"\n[CLOCK] Replied to {count} probes; peer={peer[0]}", flush=True)


def start_clock_server(bind: str, port: int):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((bind, port))
    except BaseException:
        sock.close()
        raise
    stop = threading.Event()
    worker = threading.Thread(
        target=clock_server_loop, args=(sock, stop),
        name="clock-probe-server", daemon=True,
    )
    worker.start()
    print(f"[CLOCK] Listening on UDP {bind}:{port}", flush=True)
    return sock, stop, worker


def rtklib_serial_name(dev_path: str) -> str:
    dev_path = str(dev_path).strip()
    if dev_path.startswith("/dev/"):
        p = Path(dev_path)
        if not p.exists():
            if dev_path != DEFAULT_RTCM_PORT:
                raise RuntimeError(
                    f"RTCM port does not exist: {dev_path}\n"
                    "Check ls -l /dev/serial/by-id/ and pass the correct path with --rtcm-port."
                )
            p = discover_ftdi_rtcm_port(dev_path)
            print(f"[RTCM] Default alias is unavailable: {dev_path}")
            print(f"[RTCM] Using detected FTDI port: {p} -> {p.resolve()}")
        return p.resolve().name
    return dev_path


def discover_ftdi_rtcm_port(missing_path: str, by_id_dir: Optional[Path] = None) -> Path:
    """Select an unambiguous FTDI serial port, never the CP2102 NMEA port."""
    if by_id_dir is None:
        by_id_dir = Path("/dev/serial/by-id")
    candidates = {}
    if by_id_dir.is_dir():
        for path in sorted(by_id_dir.iterdir()):
            if path.exists() and ("ftdi" in path.name.lower() or "ft232" in path.name.lower()):
                candidates[str(path.resolve())] = path
    if len(candidates) == 1:
        return next(iter(candidates.values()))

    # Some Pi installations do not populate /dev/serial/by-id. VID 0403 is FTDI.
    if not candidates:
        try:
            from serial.tools import list_ports
        except ImportError:
            list_ports = None
        if list_ports is not None:
            for port in list_ports.comports():
                if port.vid == 0x0403 and Path(port.device).exists():
                    path = Path(port.device)
                    candidates[str(path.resolve())] = path
    if len(candidates) == 1:
        return next(iter(candidates.values()))

    available = []
    if by_id_dir.is_dir():
        available = [str(path) for path in sorted(by_id_dir.iterdir())]
    detail = "\n  ".join(available) if available else "(no /dev/serial/by-id entries)"
    usb_ports = sorted(Path("/dev").glob("ttyUSB*"))
    usb_detail = " ".join(str(path) for path in usb_ports) if usb_ports else "(none)"
    reason = "multiple FTDI ports were found" if candidates else "no FTDI port was found"
    raise RuntimeError(
        f"RTCM port does not exist: {missing_path}; {reason}.\n"
        f"Available serial aliases:\n  {detail}\n"
        f"Detected USB serial devices: {usb_detail}\n"
        "For two CP2102 adapters, identify which one is NMEA and which one accepts RTCM, "
        "then pass both explicitly, for example: --nmea-port /dev/ttyUSB0 --rtcm-port /dev/ttyUSB1."
    )


def require_pyserial():
    if serial is None:
        raise RuntimeError("pyserial is required. Install it with: pip install pyserial")


def send_init_commands(port: str, baudrate: int = 115200, gga_only: bool = True):
    require_pyserial()
    if gga_only:
        cmds = [
            "GPGGA COM0 1\r\n",
            "GNGGA COM0 1\r\n",
            "GPRMC COM0 0\r\n",
            "GNRMC COM0 0\r\n",
            "GPVTG COM0 0\r\n",
            "GNVTG COM0 0\r\n",
            "GPGSA COM0 0\r\n",
            "GNGSA COM0 0\r\n",
            "GPGSV COM0 0\r\n",
            "GLGSV COM0 0\r\n",
            "GBGSV COM0 0\r\n",
            "GAGSV COM0 0\r\n",
            "GQGSV COM0 0\r\n",
            "SAVECONFIG\r\n",
        ]
    else:
        cmds = [
            "GPGGA COM0 1\r\n",
            "GPRMC COM0 1\r\n",
            "GPVTG COM0 1\r\n",
            "GPGSA COM0 1\r\n",
            "SAVECONFIG\r\n",
        ]

    print(f"[INIT] Initializing RTK output port: {port}")
    print(f"[INIT] GGA-only output: {gga_only}")
    with serial.Serial(port, baudrate=baudrate, timeout=1) as ser:
        time.sleep(0.3)
        for cmd in cmds:
            ser.write(cmd.encode("ascii"))
            ser.flush()
            print(f"[INIT] send: {cmd.strip()}")
            time.sleep(0.15)
    print("[INIT] Initialization done")


def start_str2str(
    rtcm_port: str, baudrate: int = 115200,
    host: str = NTRIP_HOST, port: int = NTRIP_PORT,
    mountpoint: str = NTRIP_MOUNTPOINT,
):
    serial_name = rtklib_serial_name(rtcm_port)
    str2str_path = shutil.which("str2str")
    if not str2str_path:
        raise RuntimeError("str2str was not found. Please install RTKLIB and make sure str2str is in PATH.")

    user = NTRIP_USER.strip()
    password = NTRIP_PASS.strip()
    if sys.stdin.isatty():
        if not user:
            user = input("NTRIP username: ").strip()
        if not password:
            password = getpass.getpass("NTRIP password: ").strip()
    if not user or not password:
        raise RuntimeError("Set RTK_NTRIP_USER and RTK_NTRIP_PASS, or enter them interactively.")

    ntrip_url = f"ntrip://{user}:{password}@{host}:{port}/{mountpoint}"
    out_url = f"serial://{serial_name}:{baudrate}:8:n:1:off"

    cmd = [
        str2str_path,
        "-in", ntrip_url,
        "-out", out_url,
        "-p", str(APPROX_LAT), str(APPROX_LON), str(APPROX_ALT),
        "-n", "1000",
    ]
    safe_cmd = [
        str2str_path,
        "-in", f"ntrip://******:******@{host}:{port}/{mountpoint}",
        "-out", out_url,
        "-p", str(APPROX_LAT), str(APPROX_LON), str(APPROX_ALT),
        "-n", "1000",
    ]

    print("[NTRIP] Starting str2str:")
    print(" ".join(safe_cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def relay_output():
        if proc.stdout is None:
            return
        for line in proc.stdout:
            if password:
                line = line.replace(password, "******")
            print(f"[STR2STR] {line.rstrip()}", flush=True)

    output_thread = threading.Thread(target=relay_output, name="str2str-output", daemon=True)
    output_thread.start()
    return proc, password, output_thread


def parse_float(x, default=None):
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def parse_int(x, default=0):
    try:
        if x is None or x == "":
            return default
        return int(float(x))
    except Exception:
        return default


def is_gga(raw: str) -> bool:
    return raw.startswith(("$GPGGA,", "$GNGGA,", "$BDGGA,", "$GAGGA,"))


def get_nmea_type(raw: str) -> str:
    if not raw.startswith("$"):
        return ""
    try:
        return raw.split(",", 1)[0].replace("$", "")
    except Exception:
        return ""


def valid_nmea_checksum(raw: str) -> bool:
    raw = raw.strip()
    if not raw.startswith("$") or "*" not in raw:
        return False
    try:
        data, checksum = raw[1:].split("*", 1)
        checksum = checksum[:2].upper()
        if len(checksum) != 2:
            return False
        calc = 0
        for ch in data:
            calc ^= ord(ch)
        return f"{calc:02X}" == checksum
    except Exception:
        return False


class NMEAFrameExtractor:
    """Recover complete $...*XX frames from a noisy serial byte stream."""

    def __init__(self, max_frame_len: int = 220, max_buffer_len: int = 4096):
        self.buf = bytearray()
        self.max_frame_len = int(max_frame_len)
        self.max_buffer_len = int(max_buffer_len)
        self.discarded_bytes = 0

    @staticmethod
    def _is_hex_pair(data: bytes) -> bool:
        if len(data) != 2:
            return False
        return all(chr(b).upper() in "0123456789ABCDEF" for b in data)

    def feed(self, data: bytes):
        frames = []
        if not data:
            return frames
        self.buf.extend(data)

        while True:
            start = self.buf.find(b"$")
            if start < 0:
                self.discarded_bytes += len(self.buf)
                self.buf.clear()
                break
            if start > 0:
                self.discarded_bytes += start
                del self.buf[:start]

            star = self.buf.find(b"*", 1)
            if star < 0:
                if len(self.buf) > self.max_frame_len:
                    self.discarded_bytes += 1
                    del self.buf[0]
                break
            if star + 3 > len(self.buf):
                break

            candidate = bytes(self.buf[:star + 3])
            if len(candidate) > self.max_frame_len or not self._is_hex_pair(candidate[-2:]):
                next_start = self.buf.find(b"$", 1)
                drop = next_start if next_start > 0 else 1
                self.discarded_bytes += drop
                del self.buf[:drop]
                continue

            del self.buf[:star + 3]
            while self.buf[:1] in (b"\r", b"\n"):
                del self.buf[0]
            frames.append(candidate.decode("ascii", errors="ignore"))

        if len(self.buf) > self.max_buffer_len:
            keep = min(self.max_frame_len, len(self.buf))
            self.discarded_bytes += len(self.buf) - keep
            self.buf = self.buf[-keep:]

        return frames


def make_output_files(log_dir: str) -> Tuple[str, str]:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fixed_file = str(Path(log_dir) / f"rtk_fixed_robust_{ts}.csv")
    raw_file = str(Path(log_dir) / f"rtk_raw_all_robust_{ts}.csv")
    return fixed_file, raw_file


def empty_gga_values():
    return {
        "utc_time": "",
        "lat_nmea": "",
        "lat_dir": "",
        "lon_nmea": "",
        "lon_dir": "",
        "quality": "",
        "sats": 0,
        "hdop": None,
        "alt": None,
        "age": None,
        "station": "",
        "rel_height_to_array": None,
        "parse_ok": False,
    }


def parse_gga(raw: str):
    values = empty_gga_values()
    parts = raw.split(",")
    if len(parts) < 15:
        return values, "gga_field_not_enough"
    try:
        values["utc_time"] = parts[1]
        values["lat_nmea"] = parts[2]
        values["lat_dir"] = parts[3]
        values["lon_nmea"] = parts[4]
        values["lon_dir"] = parts[5]
        values["quality"] = parts[6]
        values["sats"] = parse_int(parts[7], 0)
        values["hdop"] = parse_float(parts[8], 999.0)
        values["alt"] = parse_float(parts[9], None)
        values["age"] = parse_float(parts[13], 999.0)
        station = parts[14]
        values["station"] = station.split("*")[0] if "*" in station else station
        values["parse_ok"] = True
        return values, ""
    except Exception:
        return values, "gga_parse_error"


def reliable_fixed(values) -> bool:
    return (
        values["quality"] == MIN_QUALITY
        and values["alt"] is not None
        and values["age"] is not None
        and values["age"] <= MAX_AGE
        and values["hdop"] is not None
        and values["hdop"] <= MAX_HDOP
        and values["sats"] >= MIN_SATS
    )


def unreliable_reason(values) -> str:
    if values["quality"] != MIN_QUALITY:
        return f"quality_not_fixed_{values['quality']}"
    if values["age"] is None or values["age"] > MAX_AGE:
        return f"age_too_large_{values['age']}"
    if values["hdop"] is None or values["hdop"] > MAX_HDOP:
        return f"hdop_too_large_{values['hdop']}"
    if values["sats"] < MIN_SATS:
        return f"sats_too_few_{values['sats']}"
    if values["alt"] is None:
        return "alt_empty"
    return "not_reliable_fixed"


def log_rtk_nmea(
    nmea_port: str,
    fixed_file: str,
    raw_file: str,
    baudrate: int = 115200,
    array_alt: Optional[float] = None,
    auto_array_samples: int = 0,
    require_checksum: bool = True,
    hold_last_sec: float = 3.0,
    hold_interval_sec: float = 1.0,
    reset_after_bad_sec: float = 5.0,
):
    require_pyserial()
    print(f"[LOG] Fixed CSV file: {fixed_file}")
    print(f"[LOG] Raw NMEA CSV file: {raw_file}")
    print(f"[LOG] Reading RTK NMEA from: {nmea_port}")
    serial_bytes_file = str(Path(raw_file).with_suffix(".serial.bin"))
    print(f"[LOG] Unmodified serial bytes: {serial_bytes_file}")
    print("[LOG] Robust byte-stream resync is enabled")
    print(f"[LOG] Hold last fixed for {hold_last_sec:.1f}s when GGA is temporarily lost")

    fixed_header = [
        "pc_time", "utc_time", "lat_nmea", "lat_dir", "lon_nmea", "lon_dir",
        "quality", "sats", "hdop", "alt_m", "array_alt_m", "rel_height_to_array_m",
        "age", "station", "checksum_ok", "raw", "rtk_status", "hold_age_s",
        "rx_pc_time_ns", "rx_monotonic_ns",
    ]
    raw_header = [
        "pc_time", "line_index", "nmea_type", "is_gga", "checksum_ok", "parse_ok",
        "save_to_fixed", "skip_reason", "utc_time", "lat_nmea", "lat_dir",
        "lon_nmea", "lon_dir", "quality", "sats", "hdop", "alt_m", "array_alt_m",
        "rel_height_to_array_m", "age", "station", "raw", "discarded_bytes",
        "rx_pc_time_ns", "rx_monotonic_ns",
    ]

    array_alt_buffer = []
    raw_count = 0
    gga_count = 0
    bad_checksum_count = 0
    fixed_count = 0
    hold_count = 0
    last_good_fixed = None
    last_good_fixed_time = 0.0
    last_hold_write_time = 0.0
    last_diagnostic_time = time.monotonic()
    received_total = 0
    previous_received_total = 0
    recent_preview = bytearray()
    extractor = NMEAFrameExtractor()

    serial_options = {"exclusive": True} if os.name == "posix" else {}
    with serial.Serial(nmea_port, baudrate=baudrate, timeout=0.05, **serial_options) as ser, \
            open(fixed_file, "w", newline="", encoding="utf-8") as f_fixed, \
            open(raw_file, "w", newline="", encoding="utf-8") as f_raw, \
            open(serial_bytes_file, "wb") as f_bytes:
        print(f"[SERIAL] Opened {nmea_port}; baudrate={ser.baudrate}; DTR={ser.dtr}; RTS={ser.rts}", flush=True)

        fixed_writer = csv.writer(f_fixed)
        raw_writer = csv.writer(f_raw)
        fixed_writer.writerow(fixed_header)
        raw_writer.writerow(raw_header)
        f_fixed.flush()
        f_raw.flush()

        while True:
            chunk_size = max(1, min(int(getattr(ser, "in_waiting", 0) or 1), 1024))
            received_bytes = ser.read(chunk_size)
            rx_pc_time_ns = time.time_ns()
            rx_monotonic_ns = time.monotonic_ns()
            received_total += len(received_bytes)
            if received_bytes:
                f_bytes.write(received_bytes)
                f_bytes.flush()
                recent_preview.extend(received_bytes[:max(0, 160 - len(recent_preview))])
            frames = extractor.feed(received_bytes)
            now_mono = time.monotonic()
            diagnostic_interval = reset_after_bad_sec if reset_after_bad_sec > 0 else 5.0
            if now_mono - last_diagnostic_time >= diagnostic_interval:
                interval_bytes = received_total - previous_received_total
                print(
                    f"\n[RX] port={nmea_port} | bytes_total={received_total} | "
                    f"bytes_interval={interval_bytes} | parsed_frames={raw_count} | "
                    f"gga={gga_count} | checksum_bad={bad_checksum_count} | "
                    f"discarded={extractor.discarded_bytes} | preview={bytes(recent_preview)!r}",
                    flush=True,
                )
                if interval_bytes == 0:
                    print("[RX] No bytes returned by this serial port. Check TX/RX wiring, receiver power/output, USB port identity, and competing readers.", flush=True)
                previous_received_total = received_total
                last_diagnostic_time = now_mono
                recent_preview.clear()

            if not frames:
                if (
                    last_good_fixed is not None
                    and hold_last_sec > 0
                    and now_mono - last_good_fixed_time <= hold_last_sec
                    and now_mono - last_hold_write_time >= hold_interval_sec
                ):
                    hold_count += 1
                    last_hold_write_time = now_mono
                    row = list(last_good_fixed)
                    row[0] = datetime.now().strftime("%F %T")
                    row[16] = "hold_last_fixed"
                    row[17] = round(now_mono - last_good_fixed_time, 3)
                    row[18] = rx_pc_time_ns
                    row[19] = rx_monotonic_ns
                    fixed_writer.writerow(row)
                    f_fixed.flush()

                continue

            for raw in frames:
                raw_count += 1
                pc_time = datetime.now().strftime("%F %T")
                nmea_type = get_nmea_type(raw)
                line_is_gga = is_gga(raw)
                checksum_ok = valid_nmea_checksum(raw)
                if not checksum_ok:
                    bad_checksum_count += 1

                values = empty_gga_values()
                save_to_fixed = False
                skip_reason = ""

                if require_checksum and not checksum_ok:
                    skip_reason = "bad_checksum"
                elif line_is_gga:
                    gga_count += 1
                    values, skip_reason = parse_gga(raw)
                    if values["parse_ok"]:
                        if reliable_fixed(values) and array_alt is None and auto_array_samples > 0:
                            array_alt_buffer.append(values["alt"])
                            if len(array_alt_buffer) >= auto_array_samples:
                                array_alt = sum(array_alt_buffer) / len(array_alt_buffer)
                                print(f"\n[ARRAY] Auto array altitude = {array_alt:.3f} m")

                        if array_alt is not None and values["alt"] is not None:
                            values["rel_height_to_array"] = values["alt"] - array_alt

                        if reliable_fixed(values):
                            fixed_count += 1
                            save_to_fixed = True
                            last_good_fixed_time = now_mono
                            last_hold_write_time = now_mono
                            fixed_row = [
                                pc_time,
                                values["utc_time"],
                                values["lat_nmea"],
                                values["lat_dir"],
                                values["lon_nmea"],
                                values["lon_dir"],
                                values["quality"],
                                values["sats"],
                                values["hdop"],
                                values["alt"],
                                array_alt if array_alt is not None else "",
                                values["rel_height_to_array"] if values["rel_height_to_array"] is not None else "",
                                values["age"],
                                values["station"],
                                checksum_ok,
                                raw,
                                "fixed",
                                0.0,
                                rx_pc_time_ns,
                                rx_monotonic_ns,
                            ]
                            last_good_fixed = fixed_row
                            fixed_writer.writerow(fixed_row)
                            f_fixed.flush()
                        else:
                            skip_reason = unreliable_reason(values)
                else:
                    skip_reason = "not_gga"

                raw_writer.writerow([
                    pc_time,
                    raw_count,
                    nmea_type,
                    line_is_gga,
                    checksum_ok,
                    values["parse_ok"],
                    save_to_fixed,
                    skip_reason,
                    values["utc_time"],
                    values["lat_nmea"],
                    values["lat_dir"],
                    values["lon_nmea"],
                    values["lon_dir"],
                    values["quality"],
                    values["sats"] if values["sats"] is not None else "",
                    values["hdop"] if values["hdop"] is not None else "",
                    values["alt"] if values["alt"] is not None else "",
                    array_alt if array_alt is not None else "",
                    values["rel_height_to_array"] if values["rel_height_to_array"] is not None else "",
                    values["age"] if values["age"] is not None else "",
                    values["station"],
                    raw,
                    extractor.discarded_bytes,
                    rx_pc_time_ns,
                    rx_monotonic_ns,
                ])
                f_raw.flush()

                if line_is_gga or not checksum_ok:
                    alt = values["alt"]
                    hdop = values["hdop"]
                    age = values["age"]
                    rel = values["rel_height_to_array"]
                    status = (
                        f"\r{pc_time} | gga={gga_count} | raw={raw_count} | "
                        f"quality={values['quality'] or '--'} | sats={values['sats'] or '--'} | "
                        f"hdop={'--' if hdop is None else f'{hdop:.2f}'} | "
                        f"alt={'--' if alt is None else f'{alt:.3f}'} m | "
                        f"rel_h={'--' if rel is None else f'{rel:.3f}'} m | "
                        f"age={'--' if age is None else f'{age:.1f}'} s | "
                        f"fixed_saved={'YES' if save_to_fixed else 'NO'} | saved={fixed_count} | "
                        f"hold={hold_count} | bad_checksum={bad_checksum_count} | "
                        f"discarded_bytes={extractor.discarded_bytes} | skip={skip_reason or 'none'}      "
                    )
                    sys.stderr.write(status)
                    sys.stderr.flush()


def main():
    parser = argparse.ArgumentParser(
        description="Robust RTK NTRIP logger with nanosecond receive timestamps and PC clock probes"
    )
    parser.add_argument("--nmea-port", default=DEFAULT_NMEA_PORT)
    parser.add_argument("--rtcm-port", default=DEFAULT_RTCM_PORT)
    parser.add_argument("--ntrip-host", default=NTRIP_HOST)
    parser.add_argument("--ntrip-port", type=int, default=NTRIP_PORT)
    parser.add_argument("--ntrip-mount", default=NTRIP_MOUNTPOINT)
    parser.add_argument("--baudrate", type=int, default=BAUDRATE)
    parser.add_argument("--log-dir", default=str(Path.home() / "rtk_logs"))
    parser.add_argument("--array-alt", type=float, default=None)
    parser.add_argument("--auto-array-samples", type=int, default=0)
    parser.add_argument("--ground-alt", type=float, default=None)
    parser.add_argument("--auto-ground-samples", type=int, default=0)
    parser.add_argument("--skip-init", action="store_true")
    parser.add_argument("--skip-ntrip", action="store_true")
    parser.add_argument("--no-checksum", action="store_true")
    parser.add_argument("--full-nmea-init", action="store_true", help="Keep old multi-sentence NMEA output")
    parser.add_argument("--hold-last-sec", type=float, default=3.0)
    parser.add_argument("--hold-interval-sec", type=float, default=1.0)
    parser.add_argument("--reset-after-bad-sec", type=float, default=5.0, help="Legacy option: now controls RX diagnostic interval; no input bytes are cleared")
    parser.add_argument("--clock-bind", default="0.0.0.0", help="Address for the UDP clock probe server")
    parser.add_argument("--clock-port", type=int, default=DEFAULT_CLOCK_PORT)
    parser.add_argument("--no-clock-server", action="store_true", help="Disable the UDP clock probe server")
    parser.add_argument("--clock-only", action="store_true", help="Run only the UDP server to check hotspot connectivity")
    args = parser.parse_args()
    if not 1 <= args.ntrip_port <= 65535:
        parser.error("--ntrip-port must be in 1..65535")
    args.ntrip_mount = args.ntrip_mount.strip().strip("/")
    if not args.ntrip_mount:
        parser.error("--ntrip-mount cannot be empty")
    if not 1 <= args.clock_port <= 65535:
        parser.error("--clock-port must be in 1..65535")
    if args.clock_only and args.no_clock_server:
        parser.error("--clock-only cannot be combined with --no-clock-server")

    array_alt = args.array_alt
    if array_alt is None and args.ground_alt is not None:
        array_alt = args.ground_alt

    auto_array_samples = args.auto_array_samples
    if auto_array_samples <= 0 and args.auto_ground_samples > 0:
        auto_array_samples = args.auto_ground_samples

    fixed_file = raw_file = None
    str2str_proc = None
    str2str_output_thread = None
    ntrip_password = ""
    clock_server = None

    try:
        if not args.no_clock_server:
            clock_server = start_clock_server(args.clock_bind, args.clock_port)

        if args.clock_only:
            print("[CLOCK] Clock-only mode; press Ctrl+C to stop.", flush=True)
            while True:
                time.sleep(1.0)
        else:
            fixed_file, raw_file = make_output_files(args.log_dir)
            if not args.skip_init:
                send_init_commands(args.nmea_port, args.baudrate, gga_only=not args.full_nmea_init)

            if not args.skip_ntrip:
                str2str_proc, ntrip_password, str2str_output_thread = start_str2str(
                    args.rtcm_port, args.baudrate,
                    args.ntrip_host, args.ntrip_port, args.ntrip_mount,
                )
                time.sleep(1.0)
                if str2str_proc.poll() is not None:
                    raise RuntimeError(
                        "str2str exited immediately. Review the [STR2STR] lines above; "
                        "check NTRIP account, mountpoint, network, or RTCM serial port."
                    )

            log_rtk_nmea(
                nmea_port=args.nmea_port,
                fixed_file=fixed_file,
                raw_file=raw_file,
                baudrate=args.baudrate,
                array_alt=array_alt,
                auto_array_samples=auto_array_samples,
                require_checksum=not args.no_checksum,
                hold_last_sec=args.hold_last_sec,
                hold_interval_sec=args.hold_interval_sec,
                reset_after_bad_sec=args.reset_after_bad_sec,
            )
    except KeyboardInterrupt:
        print()
        print("[STOP] Stopped by user")
    finally:
        if clock_server is not None:
            sock, stop, worker = clock_server
            stop.set()
            sock.close()
            worker.join(timeout=1.0)
        if str2str_proc is not None and str2str_proc.poll() is None:
            print()
            print("[STOP] Closing str2str")
            str2str_proc.send_signal(signal.SIGINT)
            try:
                str2str_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                str2str_proc.kill()
        if str2str_output_thread is not None:
            str2str_output_thread.join(timeout=1.0)
        if fixed_file is not None:
            print()
            for label, path in (("Fixed CSV file", fixed_file), ("Raw NMEA CSV file", raw_file)):
                state = "DONE" if Path(path).exists() else "NOT CREATED"
                print(f"[{state}] {label}: {path}")


if __name__ == "__main__":
    main()


# Example on Raspberry Pi:
# export RTK_NTRIP_USER='fyx9826'
# export RTK_NTRIP_PASS='fyx35999'
# python3 rtk_one_click.py --array-alt 219.0 --hold-last-sec 0

# export RTK_NTRIP_USER='fyx9826'
# export RTK_NTRIP_PASS='fyx35999'
# python3 rtk_one_click.py \
#   --nmea-port /dev/ttyUSB1 \
#   --rtcm-port /dev/ttyUSB0 \
#   --array-alt 219.0 \
#   --hold-last-sec 0
