# record_32ch_with_pose_meta.py
# =========================================================
# 32通道真实数据录制脚本：WAV + audio_time.csv + meta.json + manifest_item
#
# 相比原版新增：
# 1. 记录阵列正前方朝向 array_x_axis_enu_deg
# 2. 记录无人机相对阵列的标称点位 az/distance/height
# 3. 记录对应 RTK 文件路径和 RTK 格式
# 4. 自动生成单条 manifest_item.json
# 5. 可选自动追加到 fixed_point_rtk_manifest.json
#
# 坐标约定：
# 阵列坐标系：
#   x：阵列正前方
#   y：阵列左侧
#   z：竖直向上
#
# 方位角约定：
#   az = 0    -> 阵列正前方
#   az = +90  -> 阵列左侧
#   az = -90  -> 阵列右侧
#
# ENU朝向约定：
#   array_x_axis_enu_deg 表示阵列正前方相对于 East 的角度，逆时针为正
#   朝东 = 0
#   朝北 = 90
#   朝西 = 180 或 -180
#   朝南 = -90
# =========================================================

import argparse
import csv
import json
import math
import platform
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import soundfile as sf
import ftd2xx
from ftd2xx import defines


# =========================================================
# 基本参数
# =========================================================

DEFAULT_SERIAL_NUMBER = b"FTADJN4O"

NUM_CHANNELS = 32
SAMPLE_RATE = 48000

CHUNK = 65536
LATENCY_MS = 2

SYNC = b"\x55\xAA\x5A\xA5"
HEADER_BYTES = 6
PAYLOAD_BYTES = 64
FRAME_BYTES = HEADER_BYTES + PAYLOAD_BYTES


# =========================================================
# 工具函数
# =========================================================

def safe_name(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[^\w\-.一-龥]+", "_", s)
    return s[:80] if s else "record"


def now_str_for_file() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def perf_to_wall(perf_t: float, perf_ref: float, wall_ref: datetime) -> datetime:
    return wall_ref + timedelta(seconds=(perf_t - perf_ref))


def sample_time_wall(
    sample_idx: int,
    audio_t0_perf: float,
    perf_ref: float,
    wall_ref: datetime,
    sample_rate: int,
) -> datetime:
    perf_t = audio_t0_perf + sample_idx / sample_rate
    return perf_to_wall(perf_t, perf_ref, wall_ref)


def az_dist_height_to_xyz(az_deg, distance_m, height_m_rel):
    """
    阵列坐标系：
        x：阵列正前方
        y：阵列左侧
        z：竖直向上
    """
    a = math.radians(float(az_deg))
    x = float(distance_m) * math.cos(a)
    y = float(distance_m) * math.sin(a)
    z = float(height_m_rel)
    return [x, y, z]


def relpath_for_manifest(path: Path, manifest_path: Path):
    """
    把文件路径转换成相对 manifest 所在目录的路径。
    如果转换失败，就使用绝对路径字符串。
    """
    try:
        return str(path.resolve().relative_to(manifest_path.parent.resolve()))
    except Exception:
        try:
            return str(path.resolve())
        except Exception:
            return str(path)


def append_manifest_item(manifest_path: Path, item: dict):
    """
    把当前录音条目追加到 manifest json。
    manifest 格式为 list[dict]。
    """
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, list):
            raise ValueError(f"{manifest_path} 已存在，但不是 JSON list")
    else:
        obj = []

    obj.append(item)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================================================
# FTDI
# =========================================================

def open_ftdi(serial_number: bytes):
    devs = ftd2xx.listDevices(flags=defines.OPEN_BY_SERIAL_NUMBER)
    print("FTDI devices:", devs, flush=True)

    serial_num = serial_number
    if serial_num is None:
        for d in devs or []:
            if d:
                serial_num = d
                break

    if serial_num is None:
        raise RuntimeError("没有有效 FTDI 序列号，请检查设备连接或指定 --serial")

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
# 帧解析器
# =========================================================

class Framed32Parser:
    def __init__(self):
        self.buf = bytearray()
        self.total_frames = 0
        self.counter_jumps = 0
        self.missing_frames_est = 0
        self.last_counter = None

    def feed(self, raw: bytes):
        if raw:
            self.buf.extend(raw)

    def parse_available(self):
        frames = []
        first_counter = None
        last_counter = None

        jumps_before = self.counter_jumps
        missing_before = self.missing_frames_est
        total_before = self.total_frames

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

                    if first_counter is None:
                        first_counter = int(cnt)
                    last_counter = int(cnt)

                if self.last_counter is not None:
                    d = (cnt - self.last_counter) & 0xFFFF

                    if d != 1:
                        self.counter_jumps += 1

                        if 1 < d < 10000:
                            self.missing_frames_est += int(d - 1)

                self.last_counter = cnt
                self.total_frames += 1
                search_pos = i + FRAME_BYTES

            else:
                self.buf = bytearray(self.buf[i:])
                break

        if not frames:
            data = np.zeros((0, NUM_CHANNELS), dtype=np.int16)
        else:
            data = np.stack(frames, axis=0).astype(np.int16)

        info = {
            "n_frames": int(data.shape[0]),
            "first_counter": first_counter,
            "last_counter": last_counter,
            "total_frames_before": int(total_before),
            "total_frames_after": int(self.total_frames),
            "counter_jumps_in_block": int(self.counter_jumps - jumps_before),
            "counter_jumps_total": int(self.counter_jumps),
            "missing_frames_in_block_est": int(self.missing_frames_est - missing_before),
            "missing_frames_total_est": int(self.missing_frames_est),
            "parser_buffer_bytes": int(len(self.buf)),
        }

        return data, info


# =========================================================
# 主函数
# =========================================================

def main():
    ap = argparse.ArgumentParser(
        description="FTDI 32通道录音 + audio_time.csv + meta.json + manifest_item"
    )

    ap.add_argument("--duration_sec", type=float, default=120.0)
    ap.add_argument("--out_dir", type=str, default="./real_recordings")
    ap.add_argument("--name", type=str, default="uav_record")
    ap.add_argument("--out", type=str, default=None)

    ap.add_argument("--serial", type=str, default=DEFAULT_SERIAL_NUMBER.decode("ascii"))
    ap.add_argument("--time_index_step_sec", type=float, default=0.5)
    ap.add_argument("--save_npy", action="store_true")

    ap.add_argument("--wait_enter", action="store_true")
    ap.add_argument("--countdown_sec", type=float, default=0.0)

    # 实验信息
    ap.add_argument("--operator", type=str, default="")
    ap.add_argument("--site", type=str, default="")
    ap.add_argument("--note", type=str, default="")
    ap.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])

    # 阵列信息
    ap.add_argument("--array_height_m", type=float, default=None)
    ap.add_argument(
        "--array_x_axis_enu_deg",
        type=float,
        default=None,
        help=(
            "阵列正前方相对于East方向的角度，逆时针为正。"
            "朝东=0，朝北=90，朝西=180，朝南=-90。"
        ),
    )

    # 固定点位信息：相对于阵列
    ap.add_argument("--az_deg", type=float, default=None,
                    help="无人机相对阵列的标称方位角，正前方0，左正右负")
    ap.add_argument("--distance_m", type=float, default=None,
                    help="无人机到阵列中心的标称水平距离，单位m")
    ap.add_argument("--height_m_rel", type=float, default=None,
                    help="声源中心相对阵列中心的高度，单位m")

    # 如果不想用 az/distance/height，也可以直接给 source_xyz
    ap.add_argument("--source_x_m", type=float, default=None)
    ap.add_argument("--source_y_m", type=float, default=None)
    ap.add_argument("--source_z_m", type=float, default=None)

    # RTK信息
    ap.add_argument("--rtk_file", type=str, default="")
    ap.add_argument(
        "--rtk_format",
        type=str,
        default="nmea",
        choices=["nmea", "enu", "array", "unknown"],
        help="RTK文件格式。你的12_6.csv这类lat_nmea/lon_nmea文件选 nmea",
    )

    # 后续制作数据集时建议截取稳定悬停段
    ap.add_argument(
        "--dataset_start_sec",
        type=float,
        default=0.0,
        help="写入manifest的start_sec，默认0。后面可手动改",
    )
    ap.add_argument(
        "--dataset_end_sec",
        type=float,
        default=0.0,
        help="写入manifest的end_sec，0表示用到结尾。后面可手动改",
    )

    # manifest 输出
    ap.add_argument(
        "--manifest_out",
        type=str,
        default="",
        help="可选：把当前录音信息追加到该manifest json",
    )

    args = ap.parse_args()

    if args.duration_sec <= 0:
        raise ValueError("duration_sec 必须大于 0")

    if args.time_index_step_sec <= 0:
        raise ValueError("time_index_step_sec 必须大于 0")

    # -----------------------------------------------------
    # 计算标称声源位置
    # -----------------------------------------------------
    nominal_source_xyz = None

    if (
        args.source_x_m is not None
        and args.source_y_m is not None
        and args.source_z_m is not None
    ):
        nominal_source_xyz = [
            float(args.source_x_m),
            float(args.source_y_m),
            float(args.source_z_m),
        ]
    elif (
        args.az_deg is not None
        and args.distance_m is not None
        and args.height_m_rel is not None
    ):
        nominal_source_xyz = az_dist_height_to_xyz(
            args.az_deg,
            args.distance_m,
            args.height_m_rel,
        )

    if args.array_x_axis_enu_deg is None:
        print(
            "[WARN] 未指定 --array_x_axis_enu_deg。"
            "如果后续要用RTK补偿，请务必在meta或manifest中补上阵列朝向。",
            flush=True,
        )

    if nominal_source_xyz is None:
        print(
            "[WARN] 未指定标称声源位置。"
            "建议提供 --az_deg --distance_m --height_m_rel，"
            "或者提供 --source_x_m --source_y_m --source_z_m。",
            flush=True,
        )

    # -----------------------------------------------------
    # 输出路径
    # -----------------------------------------------------
    serial_bytes = args.serial.encode("ascii") if args.serial else None

    if args.out:
        wav_path = Path(args.out)
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        base_path = wav_path.with_suffix("")
    else:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        base_name = f"{now_str_for_file()}_{safe_name(args.name)}"
        base_path = out_dir / base_name
        wav_path = base_path.with_suffix(".wav")

    audio_time_path = base_path.with_name(base_path.name + "_audio_time.csv")
    meta_path = base_path.with_name(base_path.name + "_meta.json")
    status_path = base_path.with_name(base_path.name + "_stream_status.csv")
    manifest_item_path = base_path.with_name(base_path.name + "_manifest_item.json")
    npy_path = base_path.with_suffix(".npy") if args.save_npy else None

    print("=" * 80)
    print("32通道录音任务")
    print(f"WAV           : {wav_path}")
    print(f"audio_time    : {audio_time_path}")
    print(f"meta          : {meta_path}")
    print(f"status        : {status_path}")
    print(f"manifest_item : {manifest_item_path}")
    if args.manifest_out:
        print(f"manifest_out  : {args.manifest_out}")
    if npy_path:
        print(f"NPY           : {npy_path}")
    print("=" * 80)

    print("当前实验几何信息：")
    print(f"  array_x_axis_enu_deg = {args.array_x_axis_enu_deg}")
    print(f"  az_deg               = {args.az_deg}")
    print(f"  distance_m           = {args.distance_m}")
    print(f"  height_m_rel         = {args.height_m_rel}")
    print(f"  nominal_source_xyz   = {nominal_source_xyz}")
    print(f"  rtk_file             = {args.rtk_file}")
    print(f"  rtk_format           = {args.rtk_format}")
    print("=" * 80)

    if args.wait_enter:
        input("请先确认 RTK 已经开始记录，然后按 Enter 开始录音...")

    if args.countdown_sec > 0:
        print(f"倒计时 {args.countdown_sec:.1f} 秒后开始录音...")
        time.sleep(args.countdown_sec)

    # -----------------------------------------------------
    # 打开FTDI
    # -----------------------------------------------------
    dev = open_ftdi(serial_bytes)
    parser32 = Framed32Parser()

    target_frames = int(round(args.duration_sec * SAMPLE_RATE))
    index_step_frames = max(1, int(round(args.time_index_step_sec * SAMPLE_RATE)))

    perf_ref = time.perf_counter()
    wall_ref = datetime.now()

    record_start_wall = datetime.now()
    record_start_perf = time.perf_counter()

    audio_t0_perf = None
    audio_t0_wall = None

    written_frames = 0
    time_row_id = 0
    next_index_sample = 0

    npy_chunks = [] if args.save_npy else None

    last_print_perf = time.perf_counter()
    last_status_write_perf = time.perf_counter()

    # -----------------------------------------------------
    # 初始meta
    # -----------------------------------------------------
    meta = {
        "script": "record_32ch_with_pose_meta.py",
        "created_at": fmt_dt(datetime.now()),
        "experiment": {
            "name": args.name,
            "operator": args.operator,
            "site": args.site,
            "note": args.note,
            "split": args.split,
            "rtk_file": args.rtk_file,
            "rtk_format": args.rtk_format,
        },
        "audio": {
            "sample_rate": SAMPLE_RATE,
            "num_channels": NUM_CHANNELS,
            "duration_sec_target": args.duration_sec,
            "target_frames": target_frames,
            "subtype": "PCM_16",
        },
        "array_pose": {
            "array_height_m": args.array_height_m,
            "array_x_axis_enu_deg": args.array_x_axis_enu_deg,
            "definition": (
                "array_x_axis_enu_deg表示阵列正前方相对于East方向的角度，逆时针为正；"
                "朝东=0，朝北=90，朝西=180，朝南=-90。"
            ),
            "array_coordinate_definition": {
                "x": "阵列正前方",
                "y": "阵列左侧",
                "z": "竖直向上",
            },
        },
        "nominal_source": {
            "az_deg": args.az_deg,
            "distance_m": args.distance_m,
            "height_m_rel": args.height_m_rel,
            "source_xyz_m": nominal_source_xyz,
            "definition": (
                "az_deg是相对于阵列正前方的方位角，不是相对于正北；"
                "height_m_rel是声源中心相对阵列中心的高度。"
            ),
        },
        "dataset_hint": {
            "start_sec": args.dataset_start_sec,
            "end_sec": args.dataset_end_sec,
            "rtk_compensation_recommendation": (
                "固定点位数据建议使用rtk_mode=delta，"
                "即 source_xyz(t)=nominal_source_xyz + RTK(t)-RTK_median。"
            ),
        },
        "ftdi": {
            "serial": args.serial,
            "latency_ms": LATENCY_MS,
            "chunk_bytes": CHUNK,
            "sync_hex": SYNC.hex(" "),
            "header_bytes": HEADER_BYTES,
            "payload_bytes": PAYLOAD_BYTES,
            "frame_bytes": FRAME_BYTES,
        },
        "time_base": {
            "record_start_pc_time": fmt_dt(record_start_wall),
            "record_start_perf_counter": record_start_perf,
            "method": (
                "audio_time.csv 使用 audio_t0_perf + sample_index / sample_rate "
                "估计每个音频样本对应的PC时间。audio_t0_perf由第一批有效音频的接收时间反推得到。"
            ),
            "warning": (
                "该方法属于PC时间软同步，不是硬件同步。建议RTK记录和音频记录使用同一台电脑时间；"
                "若使用不同电脑，需要先做系统时间同步。"
            ),
        },
        "files": {
            "wav": str(wav_path),
            "audio_time_csv": str(audio_time_path),
            "stream_status_csv": str(status_path),
            "meta_json": str(meta_path),
            "manifest_item_json": str(manifest_item_path),
            "npy": str(npy_path) if npy_path else "",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "final_status": None,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(
        f"Start recording {args.duration_sec:.2f} s, "
        f"target frames = {target_frames}",
        flush=True,
    )

    audio_time_fields = [
        "chunk_id",
        "pc_time_start",
        "pc_time_end",
        "t_sec_start",
        "t_sec_end",
        "sample_start",
        "sample_end",
        "num_samples",
        "fs",
        "counter_jumps_total",
        "missing_frames_total_est",
        "parser_total_frames",
    ]

    status_fields = [
        "pc_time",
        "elapsed_sec",
        "written_frames",
        "target_frames",
        "written_duration_sec",
        "parser_total_frames",
        "counter_jumps_total",
        "missing_frames_total_est",
        "ftdi_rx_queue_bytes",
        "parser_buffer_bytes",
    ]

    try:
        with sf.SoundFile(
            str(wav_path),
            mode="w",
            samplerate=SAMPLE_RATE,
            channels=NUM_CHANNELS,
            subtype="PCM_16",
        ) as wav_f, \
            open(audio_time_path, "w", newline="", encoding="utf-8") as time_csv_f, \
            open(status_path, "w", newline="", encoding="utf-8") as status_csv_f:

            time_writer = csv.DictWriter(time_csv_f, fieldnames=audio_time_fields)
            time_writer.writeheader()

            status_writer = csv.DictWriter(status_csv_f, fieldnames=status_fields)
            status_writer.writeheader()

            def write_audio_time_rows(final: bool = False):
                nonlocal next_index_sample, time_row_id

                if audio_t0_perf is None:
                    return

                while True:
                    if final:
                        if next_index_sample >= written_frames:
                            break
                        s0 = next_index_sample
                        s1 = written_frames
                    else:
                        if next_index_sample + index_step_frames > written_frames:
                            break
                        s0 = next_index_sample
                        s1 = next_index_sample + index_step_frames

                    if s1 <= s0:
                        break

                    t0_wall = sample_time_wall(
                        s0, audio_t0_perf, perf_ref, wall_ref, SAMPLE_RATE
                    )
                    t1_wall = sample_time_wall(
                        s1, audio_t0_perf, perf_ref, wall_ref, SAMPLE_RATE
                    )

                    time_writer.writerow({
                        "chunk_id": time_row_id,
                        "pc_time_start": fmt_dt(t0_wall),
                        "pc_time_end": fmt_dt(t1_wall),
                        "t_sec_start": f"{s0 / SAMPLE_RATE:.6f}",
                        "t_sec_end": f"{s1 / SAMPLE_RATE:.6f}",
                        "sample_start": int(s0),
                        "sample_end": int(s1),
                        "num_samples": int(s1 - s0),
                        "fs": SAMPLE_RATE,
                        "counter_jumps_total": int(parser32.counter_jumps),
                        "missing_frames_total_est": int(parser32.missing_frames_est),
                        "parser_total_frames": int(parser32.total_frames),
                    })

                    time_row_id += 1
                    next_index_sample = s1

                    if final:
                        break

                time_csv_f.flush()

            while written_frames < target_frames:
                rx = dev.getQueueStatus()

                if rx > 0:
                    raw = dev.read(min(rx, CHUNK))

                    if raw:
                        parser32.feed(raw)
                        x, block_info = parser32.parse_available()

                        if x.shape[0] > 0:
                            block_recv_perf = time.perf_counter()

                            remaining = target_frames - written_frames
                            if x.shape[0] > remaining:
                                x = x[:remaining, :]

                            if audio_t0_perf is None:
                                audio_t0_perf = block_recv_perf - (
                                    (written_frames + x.shape[0]) / SAMPLE_RATE
                                )
                                audio_t0_wall = perf_to_wall(
                                    audio_t0_perf, perf_ref, wall_ref
                                )

                                meta["time_base"]["audio_t0_pc_time_est"] = fmt_dt(audio_t0_wall)
                                meta["time_base"]["audio_t0_perf_counter_est"] = audio_t0_perf

                                with open(meta_path, "w", encoding="utf-8") as f:
                                    json.dump(meta, f, ensure_ascii=False, indent=2)

                                print(
                                    "[TIME] audio_t0_pc_time_est = "
                                    f"{fmt_dt(audio_t0_wall)}",
                                    flush=True,
                                )

                            wav_f.write(x)
                            wav_f.flush()

                            if args.save_npy:
                                npy_chunks.append(x.copy())

                            written_frames += x.shape[0]
                            write_audio_time_rows(final=False)

                else:
                    time.sleep(0.001)

                now_perf = time.perf_counter()

                if now_perf - last_print_perf >= 1.0:
                    elapsed = now_perf - record_start_perf
                    print(
                        f"[REC] elapsed={elapsed:7.2f}s | "
                        f"written={written_frames}/{target_frames} | "
                        f"audio_dur={written_frames / SAMPLE_RATE:7.2f}s | "
                        f"counter_jumps={parser32.counter_jumps} | "
                        f"missing_est={parser32.missing_frames_est}",
                        flush=True,
                    )
                    last_print_perf = now_perf

                if now_perf - last_status_write_perf >= 1.0:
                    try:
                        rx_now = dev.getQueueStatus()
                    except Exception:
                        rx_now = -1

                    status_writer.writerow({
                        "pc_time": fmt_dt(datetime.now()),
                        "elapsed_sec": f"{now_perf - record_start_perf:.6f}",
                        "written_frames": int(written_frames),
                        "target_frames": int(target_frames),
                        "written_duration_sec": f"{written_frames / SAMPLE_RATE:.6f}",
                        "parser_total_frames": int(parser32.total_frames),
                        "counter_jumps_total": int(parser32.counter_jumps),
                        "missing_frames_total_est": int(parser32.missing_frames_est),
                        "ftdi_rx_queue_bytes": int(rx_now),
                        "parser_buffer_bytes": int(len(parser32.buf)),
                    })
                    status_csv_f.flush()
                    last_status_write_perf = now_perf

            write_audio_time_rows(final=True)

    finally:
        try:
            dev.close()
        except Exception:
            pass
        print("FT232H closed.", flush=True)

    record_end_wall = datetime.now()

    if args.save_npy and npy_chunks:
        data_npy = np.concatenate(npy_chunks, axis=0)
        data_npy = data_npy[:target_frames, :]
        np.save(npy_path, data_npy)
        print(f"Saved npy: {npy_path}", flush=True)

    meta["final_status"] = {
        "record_end_pc_time": fmt_dt(record_end_wall),
        "written_frames": int(written_frames),
        "actual_duration_sec": float(written_frames / SAMPLE_RATE),
        "counter_jumps_total": int(parser32.counter_jumps),
        "missing_frames_total_est": int(parser32.missing_frames_est),
        "parser_total_frames": int(parser32.total_frames),
        "audio_time_rows": int(time_row_id),
        "completed": bool(written_frames >= target_frames),
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # -----------------------------------------------------
    # 生成 manifest item
    # -----------------------------------------------------
    manifest_base = Path(args.manifest_out) if args.manifest_out else manifest_item_path

    manifest_item = {
        "name": args.name,
        "split": args.split,

        "wav": relpath_for_manifest(wav_path, manifest_base),
        "audio_time_csv": relpath_for_manifest(audio_time_path, manifest_base),
        "rtk_csv": args.rtk_file,

        "rtk_format": args.rtk_format,

        "az_deg": args.az_deg,
        "distance_m": args.distance_m,
        "height_m_rel": args.height_m_rel,
        "source_xyz_m": nominal_source_xyz,

        "array_x_axis_enu_deg": args.array_x_axis_enu_deg,
        "array_height_m": args.array_height_m,

        "start_sec": args.dataset_start_sec,
        "end_sec": args.dataset_end_sec,

        "meta_json": relpath_for_manifest(meta_path, manifest_base),
        "stream_status_csv": relpath_for_manifest(status_path, manifest_base),

        "note": args.note,
    }

    with open(manifest_item_path, "w", encoding="utf-8") as f:
        json.dump(manifest_item, f, ensure_ascii=False, indent=2)

    if args.manifest_out:
        append_manifest_item(Path(args.manifest_out), manifest_item)

    print("=" * 80)
    print("录音完成")
    print(f"Saved wav           : {wav_path}")
    print(f"Saved audio_time    : {audio_time_path}")
    print(f"Saved status        : {status_path}")
    print(f"Saved meta          : {meta_path}")
    print(f"Saved manifest_item : {manifest_item_path}")
    if args.manifest_out:
        print(f"Appended manifest   : {args.manifest_out}")
    print(f"frames              : {written_frames}")
    print(f"duration            : {written_frames / SAMPLE_RATE:.6f} s")
    print(f"counter_jumps       : {parser32.counter_jumps}")
    print(f"missing_est         : {parser32.missing_frames_est}")
    print("=" * 80)

    if parser32.counter_jumps > 0:
        print(
            "[WARN] 检测到 counter_jumps。后续制作训练集时，建议优先剔除这段录音，"
            "或者至少剔除跳变附近的片段。",
            flush=True,
        )

    if args.array_x_axis_enu_deg is None:
        print(
            "[WARN] 本段没有记录阵列朝向 array_x_axis_enu_deg。"
            "如果后续要用RTK补偿，请在manifest中手动补上。",
            flush=True,
        )

    if nominal_source_xyz is None:
        print(
            "[WARN] 本段没有记录标称声源位置。"
            "如果后续要制作TDOA标签，请在manifest中手动补上az/distance/height或source_xyz_m。",
            flush=True,
        )


if __name__ == "__main__":
    main()


# python record_32ch_with_time_meta.py `
#   --duration_sec 30 `
#   --out_dir real_uav_records `
#   --name az_-90_d8_h3_array_north_west_315 `
#   --az_deg -90 `
#   --distance_m 8 `
#   --height_m_rel 3 `
#   --array_x_axis_enu_deg -45 `
#   --array_height_m 0.5 `
#   --rtk_format nmea `
#   --manifest_out fixed_point_rtk_manifest.json `
#   --wait_enter

# python record_32ch_with_time_meta.py `
#   --duration_sec 90 `
#   --out_dir real_uav_records `
#   --name 6_8_test_1 `
#   --az_deg -90 `
#   --distance_m 4 `
#   --height_m_rel 3 `
#   --array_x_axis_enu_deg -45 `
#   --array_height_m 0.5 `
#   --rtk_format nmea `
#   --manifest_out fixed_point_rtk_manifest.json `
#   --wait_enter


# python record_32ch_with_time_meta.py `
#   --duration_sec 60 `
#   --out_dir real_uav_records `
#   --name 6_8_train_5`
#   --az_deg 90 `
#   --distance_m 12 `
#   --height_m_rel 3 `
#   --array_x_axis_enu_deg 135 `
#   --array_height_m 0.5 `
#   --rtk_format nmea `
#   --manifest_out fixed_point_rtk_manifest.json `
#   --wait_enter

#   array_x_axis_enu_deg = 90 阵列前方朝东为0°，朝北为90°