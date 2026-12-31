"""DriveSense DSX2 binary codec for CPM, BSM and SPaT fields.

This is a project-specific wire format, not an ASN.1 implementation.

Provides deterministic, zero-dependency binary serialization & deserialization with:
  1. Compact binary framing: magic header ``b'DSX2'``, protocol version, message type,
     station ID, millisecond timestamp, payload length, and CRC-16/CCITT-FALSE trailer
  2. Fixed-point quantization (0.01 m position, 0.01 m/s velocity, 0.001 rad heading,
     0.01 m^2 upper-triangular 2x2 covariance) + optional INT8 unit-sphere ReID descriptor
  3. Exact byte-budget auditing comparing:
       - Uncompressed JSON + FP32 embeddings (~620+ B/object)
       - ETSI CPM Compact State Only (22 B/object)
       - ETSI CPM Compact State + INT8 Quantized 16-D ReID (38 B/object)
  4. Real ``tracks.jsonl`` -> binary wire stream encoder with bit-corruption CRC detection
"""

from __future__ import annotations

from binascii import crc_hqx
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
from math import hypot, isfinite
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from ..track_io import read_track_records, track_box
from ..smart_transport.traffic_flow import BirdEyeProjector

WIRE_MAGIC = b"DSX2"
WIRE_VERSION = 1

MSG_TYPE_BSM = 1   # SAE J2735 Basic Safety Message
MSG_TYPE_CPM = 2   # ETSI TS 103 324 Collective Perception Message
MSG_TYPE_SPAT = 3  # SAE J2735 Signal Phase and Timing

# Frame header: 4s magic, B version, B msg_type, H station_id, I timestamp_ms, H payload_len  (14 bytes)
_HDR_STRUCT = struct.Struct("!4sBBHIH")
# Trailer: H crc16  (2 bytes)
_CRC_STRUCT = struct.Struct("!H")

# BSM payload: i x_cm, i y_cm, h vx_cms, h vy_cms, h yaw_mrad, h accel_cms2, B flags (17 bytes)
_BSM_STRUCT = struct.Struct("!iihhhhB")

# SPaT phase entry: B group_id, B state_code, H min_end_ds, H max_end_ds (6 bytes/group)
_SPAT_ENTRY_STRUCT = struct.Struct("!BBHH")

# CPM header: i sensor_x_cm, i sensor_y_cm, h sensor_yaw_mrad, B obj_count, B flags (12 bytes)
_CPM_HDR_STRUCT = struct.Struct("!iihBB")
# CPM object base: H obj_id, B class_id, B conf_u8, i x_cm, i y_cm, h vx_cms, h vy_cms,
#                  H cov_xx_cm2, H cov_yy_cm2, h cov_xy_cm2  (22 bytes/object)
_CPM_OBJ_STRUCT = struct.Struct("!HBBiihhHHh")


def crc16_ccitt(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF), using the native stdlib loop."""
    return crc_hqx(data, 0xFFFF)


def _clamp_int(val: float, lo: int, hi: int) -> int:
    if not isfinite(val):
        raise ValueError("Wire measurements must be finite")
    return max(lo, min(hi, int(round(val))))


def _wrap_frame(msg_type: int, station_id: int, timestamp_ms: int, payload: bytes) -> bytes:
    header = _HDR_STRUCT.pack(WIRE_MAGIC, WIRE_VERSION, msg_type, station_id & 0xFFFF, timestamp_ms & 0xFFFFFFFF, len(payload))
    body = header + payload
    return body + _CRC_STRUCT.pack(crc16_ccitt(body))


def _unwrap_frame(frame: bytes) -> tuple[int, int, int, bytes]:
    if len(frame) < _HDR_STRUCT.size + _CRC_STRUCT.size:
        raise ValueError("Truncated V2X wire frame")
    body = frame[:-_CRC_STRUCT.size]
    rx_crc = _CRC_STRUCT.unpack(frame[-_CRC_STRUCT.size:])[0]
    calc_crc = crc16_ccitt(body)
    if rx_crc != calc_crc:
        raise ValueError(f"CRC-16 mismatch: expected 0x{calc_crc:04X}, got 0x{rx_crc:04X}")
    magic, ver, msg_type, station_id, ts_ms, payload_len = _HDR_STRUCT.unpack(body[:_HDR_STRUCT.size])
    if magic != WIRE_MAGIC:
        raise ValueError(f"Invalid V2X frame magic: {magic!r}")
    if ver != WIRE_VERSION:
        raise ValueError(f"Unsupported V2X wire version: {ver}")
    payload = body[_HDR_STRUCT.size:]
    if len(payload) != payload_len:
        raise ValueError(f"Payload length mismatch: header={payload_len}, actual={len(payload)}")
    return msg_type, station_id, ts_ms, payload


@dataclass(frozen=True)
class BSMMessage:
    """SAE J2735-aligned Basic Safety Message."""

    station_id: int
    timestamp_ms: int
    x_m: float
    y_m: float
    vx_mps: float
    vy_mps: float
    yaw_rad: float
    accel_mps2: float = 0.0
    hard_braking: bool = False


@dataclass(frozen=True)
class CPMPerceivedObject:
    """ETSI TS 103 324 Collective Perception Message object entry."""

    object_id: int
    class_id: int
    confidence: float
    x_m: float
    y_m: float
    vx_mps: float
    vy_mps: float
    cov_xx: float = 0.25
    cov_yy: float = 0.25
    cov_xy: float = 0.0
    embedding: tuple[float, ...] | None = None


@dataclass(frozen=True)
class CPMMessage:
    """ETSI TS 103 324 Collective Perception Message."""

    station_id: int
    timestamp_ms: int
    sensor_x_m: float
    sensor_y_m: float
    sensor_yaw_rad: float
    objects: tuple[CPMPerceivedObject, ...]
    include_reid_int8: bool = False
    reid_dim: int = 16


@dataclass(frozen=True)
class SPaTPhaseGroup:
    """Single signal group state inside a SAE J2735 SPaT message."""

    signal_group_id: int
    state: str  # "RED", "YELLOW", "GREEN"
    min_end_time_s: float
    max_end_time_s: float


@dataclass(frozen=True)
class SPaTMessage:
    """SAE J2735 Signal Phase and Timing message."""

    station_id: int
    timestamp_ms: int
    groups: tuple[SPaTPhaseGroup, ...]


_STATE_TO_CODE = {"RED": 3, "YELLOW": 8, "GREEN": 6}
_CODE_TO_STATE = {v: k for k, v in _STATE_TO_CODE.items()}


def encode_bsm(msg: BSMMessage) -> bytes:
    """Encode an SAE J2735 BSM into a CRC-protected binary frame (33 bytes total)."""
    payload = _BSM_STRUCT.pack(
        _clamp_int(msg.x_m * 100.0, -2**31, 2**31 - 1),
        _clamp_int(msg.y_m * 100.0, -2**31, 2**31 - 1),
        _clamp_int(msg.vx_mps * 100.0, -32768, 32767),
        _clamp_int(msg.vy_mps * 100.0, -32768, 32767),
        _clamp_int(msg.yaw_rad * 1000.0, -32768, 32767),
        _clamp_int(msg.accel_mps2 * 100.0, -32768, 32767),
        1 if msg.hard_braking else 0,
    )
    return _wrap_frame(MSG_TYPE_BSM, msg.station_id, msg.timestamp_ms, payload)


def decode_bsm(frame: bytes) -> BSMMessage:
    """Verify CRC-16 and decode a binary SAE J2735 BSM frame."""
    msg_type, station_id, ts_ms, payload = _unwrap_frame(frame)
    if msg_type != MSG_TYPE_BSM or len(payload) != _BSM_STRUCT.size:
        raise ValueError("Not a valid BSM frame")
    x_cm, y_cm, vx_cms, vy_cms, yaw_mrad, acc_cms2, flags = _BSM_STRUCT.unpack(payload)
    return BSMMessage(
        station_id=station_id,
        timestamp_ms=ts_ms,
        x_m=x_cm / 100.0,
        y_m=y_cm / 100.0,
        vx_mps=vx_cms / 100.0,
        vy_mps=vy_cms / 100.0,
        yaw_rad=yaw_mrad / 1000.0,
        accel_mps2=acc_cms2 / 100.0,
        hard_braking=bool(flags & 1),
    )


def encode_spat(msg: SPaTMessage) -> bytes:
    """Encode an SAE J2735 SPaT message into a CRC-protected binary frame."""
    if len(msg.groups) > 255:
        raise ValueError("At most 255 signal groups fit in one SPaT frame")
    chunks = [struct.pack("!B", len(msg.groups))]
    for g in msg.groups:
        code = _STATE_TO_CODE.get(g.state.upper())
        if code is None:
            raise ValueError("Unknown SPaT state")
        chunks.append(_SPAT_ENTRY_STRUCT.pack(
            g.signal_group_id & 0xFF,
            code,
            _clamp_int(g.min_end_time_s * 10.0, 0, 65535),
            _clamp_int(g.max_end_time_s * 10.0, 0, 65535),
        ))
    return _wrap_frame(MSG_TYPE_SPAT, msg.station_id, msg.timestamp_ms, b"".join(chunks))


def decode_spat(frame: bytes) -> SPaTMessage:
    """Verify CRC-16 and decode a binary SAE J2735 SPaT frame."""
    msg_type, station_id, ts_ms, payload = _unwrap_frame(frame)
    if msg_type != MSG_TYPE_SPAT or len(payload) < 1:
        raise ValueError("Not a valid SPaT frame")
    n_groups = payload[0]
    if len(payload) != 1 + n_groups * _SPAT_ENTRY_STRUCT.size:
        raise ValueError("Corrupt SPaT group count")
    groups = []
    offset = 1
    for _ in range(n_groups):
        gid, code, t_min_ds, t_max_ds = _SPAT_ENTRY_STRUCT.unpack_from(payload, offset)
        offset += _SPAT_ENTRY_STRUCT.size
        if code not in _CODE_TO_STATE:
            raise ValueError("Unknown SPaT state code")
        groups.append(SPaTPhaseGroup(
            signal_group_id=gid,
            state=_CODE_TO_STATE[code],
            min_end_time_s=t_min_ds / 10.0,
            max_end_time_s=t_max_ds / 10.0,
        ))
    return SPaTMessage(station_id=station_id, timestamp_ms=ts_ms, groups=tuple(groups))


def encode_cpm(msg: CPMMessage) -> bytes:
    """Encode an ETSI TS 103 324 CPM frame with quantized covariance and optional INT8 ReID."""
    n_obj = len(msg.objects)
    if n_obj > 255:
        raise ValueError("At most 255 objects fit in one CPM frame")
    reid_dim = msg.reid_dim if msg.include_reid_int8 else 0
    if msg.include_reid_int8 and (isinstance(reid_dim, bool) or
                                 not isinstance(reid_dim, (int, np.integer)) or not 1 <= reid_dim <= 64):
        raise ValueError("Enabled reid_dim must be an integer in [1, 64]")
    flags = (1 if msg.include_reid_int8 else 0) | ((reid_dim & 0x7F) << 1)
    chunks = [_CPM_HDR_STRUCT.pack(
        _clamp_int(msg.sensor_x_m * 100.0, -2**31, 2**31 - 1),
        _clamp_int(msg.sensor_y_m * 100.0, -2**31, 2**31 - 1),
        _clamp_int(msg.sensor_yaw_rad * 1000.0, -32768, 32767),
        n_obj,
        flags & 0xFF,
    )]
    for obj in msg.objects:
        chunks.append(_CPM_OBJ_STRUCT.pack(
            obj.object_id & 0xFFFF,
            obj.class_id & 0xFF,
            _clamp_int(obj.confidence * 255.0, 0, 255),
            _clamp_int(obj.x_m * 100.0, -2**31, 2**31 - 1),
            _clamp_int(obj.y_m * 100.0, -2**31, 2**31 - 1),
            _clamp_int(obj.vx_mps * 100.0, -32768, 32767),
            _clamp_int(obj.vy_mps * 100.0, -32768, 32767),
            _clamp_int(obj.cov_xx * 100.0, 0, 65535),
            _clamp_int(obj.cov_yy * 100.0, 0, 65535),
            _clamp_int(obj.cov_xy * 100.0, -32768, 32767),
        ))
        if msg.include_reid_int8 and reid_dim > 0:
            emb = np.zeros(reid_dim, dtype=np.float64)
            if obj.embedding is not None:
                raw = np.asarray(obj.embedding[:reid_dim], dtype=np.float64)
                if raw.ndim != 1 or not np.isfinite(raw).all():
                    raise ValueError("Expected a finite ReID vector")
                nrm = float(np.linalg.norm(raw))
                if nrm > 1e-8:
                    emb[: len(raw)] = raw / nrm
            q = np.clip(np.round(emb * 127.0), -127, 127).astype(np.int8)
            chunks.append(q.tobytes())
    return _wrap_frame(MSG_TYPE_CPM, msg.station_id, msg.timestamp_ms, b"".join(chunks))


def decode_cpm(frame: bytes) -> CPMMessage:
    """Verify CRC-16 and decode a binary ETSI TS 103 324 CPM frame."""
    msg_type, station_id, ts_ms, payload = _unwrap_frame(frame)
    if msg_type != MSG_TYPE_CPM or len(payload) < _CPM_HDR_STRUCT.size:
        raise ValueError("Not a valid CPM frame")
    sx_cm, sy_cm, syaw_mrad, n_obj, flags = _CPM_HDR_STRUCT.unpack_from(payload, 0)
    has_reid = bool(flags & 1)
    reid_dim = (flags >> 1) & 0x7F
    if reid_dim > 64 or has_reid != (reid_dim > 0):
        raise ValueError("Invalid CPM ReID flags")
    stride = _CPM_OBJ_STRUCT.size + (reid_dim if has_reid else 0)
    expected = _CPM_HDR_STRUCT.size + n_obj * stride
    if len(payload) != expected:
        raise ValueError(f"Corrupt CPM payload length: expected {expected}, got {len(payload)}")

    objs: list[CPMPerceivedObject] = []
    offset = _CPM_HDR_STRUCT.size
    for _ in range(n_obj):
        oid, cid, conf_u8, x_cm, y_cm, vx_cms, vy_cms, cxx, cyy, cxy = _CPM_OBJ_STRUCT.unpack_from(payload, offset)
        offset += _CPM_OBJ_STRUCT.size
        emb_tup: tuple[float, ...] | None = None
        if has_reid and reid_dim > 0:
            q = np.frombuffer(payload[offset : offset + reid_dim], dtype=np.int8).astype(np.float64)
            offset += reid_dim
            nrm = float(np.linalg.norm(q))
            vec = (q / nrm) if nrm > 1e-8 else q
            emb_tup = tuple(round(float(v), 5) for v in vec)
        objs.append(CPMPerceivedObject(
            object_id=oid,
            class_id=cid,
            confidence=round(conf_u8 / 255.0, 4),
            x_m=x_cm / 100.0,
            y_m=y_cm / 100.0,
            vx_mps=vx_cms / 100.0,
            vy_mps=vy_cms / 100.0,
            cov_xx=cxx / 100.0,
            cov_yy=cyy / 100.0,
            cov_xy=cxy / 100.0,
            embedding=emb_tup,
        ))
    return CPMMessage(
        station_id=station_id,
        timestamp_ms=ts_ms,
        sensor_x_m=sx_cm / 100.0,
        sensor_y_m=sy_cm / 100.0,
        sensor_yaw_rad=syaw_mrad / 1000.0,
        objects=tuple(objs),
        include_reid_int8=has_reid,
        reid_dim=reid_dim if has_reid else 0,
    )


@contextmanager
def _stream_output(src: Path, out: Path):
    """Keep the previous file intact if any later record fails validation."""
    if src == out or (out.exists() and src.samefile(out)):
        raise ValueError("Output must be different from the tracks input")
    handle = NamedTemporaryFile(mode="wb", dir=out.parent, delete=False)
    pending = Path(handle.name)
    try:
        with handle:
            yield handle
        pending.replace(out)
    finally:
        pending.unlink(missing_ok=True)


def encode_tracks_jsonl_to_cpm_stream(
    tracks_jsonl: str | Path,
    output_bin: str | Path,
    *,
    station_id: int = 101,
    include_reid_int8: bool = False,
) -> dict[str, Any]:
    """Encode a real DriveSense-X ``tracks.jsonl`` into length-prefixed binary ETSI CPM wire packets."""
    src = Path(tracks_jsonl).resolve()
    out = Path(output_bin).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    proj = BirdEyeProjector()

    n_frames = 0
    n_objects = 0
    total_binary_bytes = 0
    total_json_bytes = 0
    max_pos_quant_err_m = 0.0
    crc_verified_frames = 0

    with _stream_output(src, out) as fh:
        for rec in read_track_records(src):
            if rec.get("type") == "tracks":
                continue
            frame_obj = rec.get("frame") if isinstance(rec.get("frame"), dict) else {}
            ts_s = float(frame_obj.get("time_seconds", rec.get("timestamp", n_frames * 0.2)))
            objs: list[CPMPerceivedObject] = []
            json_objs: list[dict[str, Any]] = []
            for tr in rec.get("tracks", ()):
                tid = int(tr.get("track_id", 0))
                cid = int(tr.get("class_id", 2))
                conf = float(tr.get("confidence", 0.9))
                if "x_m" in tr and "y_m" in tr:
                    xm, ym = float(tr["x_m"]), float(tr["y_m"])
                else:
                    pt = proj.project_bbox_footpoint(track_box(tr))
                    if pt is None:
                        continue
                    xm, ym = float(pt[0]), float(pt[1])
                objs.append(CPMPerceivedObject(
                    object_id=tid, class_id=cid, confidence=conf,
                    x_m=xm, y_m=ym, vx_mps=float(tr.get("vx_mps", 0.0)), vy_mps=float(tr.get("vy_mps", 0.0)),
                    cov_xx=float(tr.get("cov_xx", 0.25)), cov_yy=float(tr.get("cov_yy", 0.25)),
                    cov_xy=float(tr.get("cov_xy", 0.0)),
                    embedding=tr.get("embedding") if include_reid_int8 else None,
                ))
                json_objs.append(asdict(objs[-1]))

            cpm = CPMMessage(
                station_id=station_id,
                timestamp_ms=int(round(ts_s * 1000.0)),
                sensor_x_m=0.0, sensor_y_m=0.0, sensor_yaw_rad=0.0,
                objects=tuple(objs),
                include_reid_int8=include_reid_int8,
            )
            wire = encode_cpm(cpm)
            packet = struct.pack("!I", len(wire)) + wire
            fh.write(packet)

            # Immediate CRC & quantization round-trip verification
            dec = decode_cpm(wire)
            crc_verified_frames += 1
            for o_orig, o_dec in zip(cpm.objects, dec.objects, strict=True):
                max_pos_quant_err_m = max(max_pos_quant_err_m, hypot(o_orig.x_m - o_dec.x_m, o_orig.y_m - o_dec.y_m))

            n_frames += 1
            n_objects += len(objs)
            total_binary_bytes += len(packet)
            total_json_bytes += len(json.dumps({"station_id": station_id, "ts_ms": cpm.timestamp_ms, "objects": json_objs}).encode("utf-8"))

    ratio = total_json_bytes / max(1, total_binary_bytes)
    return {
        "protocol": "drivesense-etsi-cpm-wire-v1",
        "input_jsonl": str(src),
        "output_bin": str(out),
        "frames_encoded": n_frames,
        "crc_verified_frames": crc_verified_frames,
        "objects_encoded": n_objects,
        "binary_total_bytes": total_binary_bytes,
        "json_equivalent_bytes": total_json_bytes,
        "compression_ratio": round(ratio, 2),
        "bytes_per_object_effective": round(total_binary_bytes / max(1, n_objects), 2),
        "max_position_quantization_err_m": round(max_pos_quant_err_m, 5),
    }


def benchmark_v2x_wire_codecs() -> dict[str, Any]:
    """Compare wire size, quantization accuracy & 5 Hz bandwidth across 4 V2X payload encodings (12 objects)."""
    rng = np.random.default_rng(19)
    n_objs = 12
    fps = 5.0
    objs = []
    json_dense_objs = []
    for i in range(n_objs):
        emb_128 = rng.normal(0.0, 1.0, size=128)
        emb_128 = emb_128 / float(np.linalg.norm(emb_128))
        emb_16 = emb_128[:16] / float(np.linalg.norm(emb_128[:16]))
        o = CPMPerceivedObject(
            object_id=i + 1, class_id=0 if i < 3 else 2, confidence=0.92,
            x_m=float(rng.uniform(8.0, 85.0)), y_m=float(rng.uniform(-7.0, 7.0)),
            vx_mps=float(rng.uniform(-8.0, 14.0)), vy_mps=float(rng.uniform(-1.5, 1.5)),
            cov_xx=0.35, cov_yy=0.22, cov_xy=0.04,
            embedding=tuple(float(v) for v in emb_16),
        )
        objs.append(o)
        json_dense_objs.append({
            **asdict(o),
            "embedding": [round(float(v), 5) for v in emb_128],
        })

    # 1. Raw JSON + FP32 128-D feature descriptor (naive feature sharing)
    b_json_dense = len(json.dumps({"station": 101, "ts_ms": 1000, "objects": json_dense_objs}).encode("utf-8"))
    # 2. Compact JSON State-Only
    b_json_state = len(json.dumps({"station": 101, "ts_ms": 1000, "objects": [{k: v for k, v in asdict(o).items() if k != "embedding"} for o in objs]}).encode("utf-8"))
    # 3. Binary ETSI CPM + INT8 16-D ReID
    cpm_reid = CPMMessage(101, 1000, 50.0, 7.0, 0.0, tuple(objs), include_reid_int8=True, reid_dim=16)
    wire_reid = encode_cpm(cpm_reid)
    dec_reid = decode_cpm(wire_reid)
    cos_sims = [
        float(np.dot(np.asarray(o.embedding), np.asarray(d.embedding)))
        for o, d in zip(cpm_reid.objects, dec_reid.objects)
    ]
    # 4. Binary ETSI CPM State-Only (22 B/obj + 28 B header/CRC)
    cpm_state = CPMMessage(101, 1000, 50.0, 7.0, 0.0, tuple(objs), include_reid_int8=False)
    wire_state = encode_cpm(cpm_state)
    dec_state = decode_cpm(wire_state)
    pos_errs = [hypot(o.x_m - d.x_m, o.y_m - d.y_m) for o, d in zip(cpm_state.objects, dec_state.objects)]

    rows = [
        {
            "encoding": "json_fp32_reid128",
            "frame_bytes_12obj": b_json_dense,
            "bytes_per_object": round(b_json_dense / n_objs, 1),
            "bandwidth_kbps_at_5hz": round((b_json_dense * fps) / 1000.0, 2),
            "compression_vs_dense": 1.0,
            "mean_pos_quant_err_mm": 0.0,
            "mean_reid_cosine_fidelity": 1.0,
        },
        {
            "encoding": "json_state_only",
            "frame_bytes_12obj": b_json_state,
            "bytes_per_object": round(b_json_state / n_objs, 1),
            "bandwidth_kbps_at_5hz": round((b_json_state * fps) / 1000.0, 2),
            "compression_vs_dense": round(b_json_dense / b_json_state, 2),
            "mean_pos_quant_err_mm": 0.0,
            "mean_reid_cosine_fidelity": None,
        },
        {
            "encoding": "etsi_cpm_binary_int8_reid16",
            "frame_bytes_12obj": len(wire_reid),
            "bytes_per_object": round(len(wire_reid) / n_objs, 1),
            "bandwidth_kbps_at_5hz": round((len(wire_reid) * fps) / 1000.0, 2),
            "compression_vs_dense": round(b_json_dense / len(wire_reid), 2),
            "mean_pos_quant_err_mm": round(float(np.mean(pos_errs)) * 1000.0, 2),
            "mean_reid_cosine_fidelity": round(float(np.mean(cos_sims)), 5),
        },
        {
            "encoding": "etsi_cpm_binary_state_only",
            "frame_bytes_12obj": len(wire_state),
            "bytes_per_object": round(len(wire_state) / n_objs, 1),
            "bandwidth_kbps_at_5hz": round((len(wire_state) * fps) / 1000.0, 2),
            "compression_vs_dense": round(b_json_dense / len(wire_state), 2),
            "mean_pos_quant_err_mm": round(float(np.mean(pos_errs)) * 1000.0, 2),
            "mean_reid_cosine_fidelity": None,
        },
    ]
    return {
        "protocol": "drivesense-v2x-wire-codec-benchmark-v1",
        "n_objects": n_objs,
        "fps": fps,
        "bsm_frame_bytes": len(encode_bsm(BSMMessage(1, 0, 10.0, 0.0, 12.0, 0.0, 0.0))),
        "spat_4group_frame_bytes": len(encode_spat(SPaTMessage(101, 0, tuple(
            SPaTPhaseGroup(i + 1, "GREEN" if i % 2 == 0 else "RED", 5.0, 12.0) for i in range(4)
        )))),
        "rows": rows,
    }
