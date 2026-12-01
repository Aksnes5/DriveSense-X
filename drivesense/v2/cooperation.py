"""Independent 3D object-message protocol and deterministic, budgeted replay."""

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import atan2, cos, hypot, isfinite, pi, sin
from pathlib import Path

import numpy as np

from ..datasets.common import digest_file


COOP_PROTOCOL = "drivesense-cooperative-object-replay-v1"
GATE_PROTOCOL = "drivesense-cooperative-artifact-gate-v1"


def valid_id(value):
    return isinstance(value, str) and bool(value) and value == value.strip() and len(value) <= 128


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def finite_number(value):
    return type(value) in (float, int) and isfinite(value)


def vec3(values, *, positive=False):
    values = tuple(values)
    if len(values) != 3 or any(not finite_number(v) or (positive and v <= 0) for v in values):
        raise ValueError("expected three finite metric values")
    return tuple(float(v) for v in values)


@dataclass(frozen=True)
class Producer:
    producer_id: str
    role: str
    model_sha256: str
    prediction_stage: str
    provenance_sha256: str
    mode: str

    def __post_init__(self):
        if (not valid_id(self.producer_id) or self.role not in ("vehicle", "roadside")
                or not valid_sha(self.model_sha256) or not valid_sha(self.provenance_sha256)
                or self.prediction_stage != "single-agent-prefusion" or self.mode not in ("synthetic", "real")):
            raise ValueError("invalid or non-independent cooperative producer")


@dataclass(frozen=True)
class ObjectObservation:
    """Upright box, right-handed metric coordinates, yaw about the positive z axis."""

    object_id: str
    category: str
    center_m: tuple[float, float, float]
    size_lwh_m: tuple[float, float, float]
    yaw_rad: float
    confidence: float

    def __post_init__(self):
        if (not valid_id(self.object_id) or not valid_id(self.category)
                or not finite_number(self.yaw_rad) or not finite_number(self.confidence)
                or not 0 <= self.confidence <= 1):
            raise ValueError("invalid object identity, confidence or yaw")
        object.__setattr__(self, "center_m", vec3(self.center_m))
        object.__setattr__(self, "size_lwh_m", vec3(self.size_lwh_m, positive=True))
        yaw = self.yaw_rad if -pi <= self.yaw_rad <= pi else atan2(sin(self.yaw_rad), cos(self.yaw_rad))
        object.__setattr__(self, "yaw_rad", float(yaw))
        object.__setattr__(self, "confidence", float(self.confidence))


@dataclass(frozen=True)
class ObservationPacket:
    producer: Producer
    session: str
    sequence: int
    capture_s: float
    send_s: float
    valid_for_s: float
    clock: str
    reference_frame: str
    observations: tuple[ObjectObservation, ...]

    def __post_init__(self):
        if (not isinstance(self.producer, Producer) or not valid_id(self.session)
                or type(self.sequence) is not int or self.sequence < 0 or not valid_id(self.clock)
                or not valid_id(self.reference_frame) or not all(map(finite_number, (self.capture_s, self.send_s, self.valid_for_s)))
                or self.capture_s < 0 or self.send_s < self.capture_s or self.valid_for_s <= 0
                or not isfinite(self.capture_s + self.valid_for_s)):
            raise ValueError("invalid packet identity, clock, reference frame or lifetime")
        items = tuple(self.observations)
        if any(not isinstance(item, ObjectObservation) for item in items) or len({item.object_id for item in items}) != len(items):
            raise ValueError("invalid or duplicate object in an observation packet")
        object.__setattr__(self, "observations", items)
        for field in ("capture_s", "send_s", "valid_for_s"):
            object.__setattr__(self, field, float(getattr(self, field)))

    @property
    def key(self):
        return self.producer.producer_id, self.session, self.sequence

    def encode(self):
        row = {"protocol": COOP_PROTOCOL, "packet": asdict(self)}
        return json.dumps(row, separators=(",", ":"), ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf-8")

    @classmethod
    def decode(cls, payload):
        if not isinstance(payload, bytes):
            raise ValueError("packet payload must be immutable bytes")
        try:
            data = json.loads(payload)
            if data.get("protocol") != COOP_PROTOCOL:
                raise ValueError("message protocol mismatch")
            fields = dict(data["packet"])
            fields["producer"] = Producer(**fields["producer"])
            fields["observations"] = tuple(ObjectObservation(**row) for row in fields["observations"])
            packet = cls(**fields)
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as error:
            raise ValueError("malformed cooperative packet") from error
        if packet.encode() != payload:
            raise ValueError("noncanonical cooperative packet encoding")
        return packet


@dataclass(frozen=True)
class ReceivedPacket:
    payload: bytes
    arrival_s: float
    clock: str
    trace_mode: str   # synthetic, simulated, or measured trace replay
    transport_bytes: int = 0

    def __post_init__(self):
        if (not isinstance(self.payload, bytes) or not finite_number(self.arrival_s) or self.arrival_s < 0
                or not valid_id(self.clock) or self.trace_mode not in ("synthetic", "simulated", "measured")
                or type(self.transport_bytes) is not int or self.transport_bytes < 0):
            raise ValueError("invalid packet reception metadata")

    @property
    def wire_bytes(self):
        return len(self.payload) + self.transport_bytes


@dataclass(frozen=True)
class RigidTransform:
    """Source sensor at capture to target frame at decision; axis conversion is adapter-owned."""

    source: str
    target: str
    clock: str
    rotation: tuple[tuple[float, float, float], ...]
    translation_m: tuple[float, float, float]
    envelope_sha256: str
    capture_s: float | None = None
    decision_s: float | None = None

    def __post_init__(self):
        if (not all(valid_id(value) for value in (self.source, self.target, self.clock))
                or not valid_sha(self.envelope_sha256) or (self.capture_s is None) != (self.decision_s is None)):
            raise ValueError("invalid calibrated reference frame, clock or evidence")
        if self.capture_s is not None and (
            not finite_number(self.capture_s) or not finite_number(self.decision_s)
            or self.capture_s < 0 or self.decision_s < self.capture_s
        ):
            raise ValueError("noncausal calibration times")
        matrix = np.asarray(self.rotation, dtype=float)
        # Roll/pitch would tilt an upright box. Adapters may supply pre-aligned boxes
        # in a common horizontal frame; this replay never silently drops roll/pitch.
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6)
                or not np.allclose(matrix[2], (0, 0, 1), atol=1e-6)):
            raise ValueError("expected a proper, upright-preserving calibrated rotation")
        object.__setattr__(self, "rotation", tuple(tuple(map(float, row)) for row in matrix))
        object.__setattr__(self, "translation_m", vec3(self.translation_m))

    def matches(self, packet, clock, target, decision_s):
        return (self.source == packet.reference_frame and self.target == target and self.clock == clock
                and (self.capture_s is None or (self.capture_s == packet.capture_s and self.decision_s == decision_s)))

    def apply(self, item):
        matrix = np.asarray(self.rotation)
        center = matrix @ item.center_m + self.translation_m
        angle = atan2(matrix[1, 0], matrix[0, 0])
        return ObjectObservation(item.object_id, item.category, tuple(center.tolist()), item.size_lwh_m,
                                 item.yaw_rad + angle, item.confidence)


@dataclass(frozen=True)
class SourcedObservation:
    observation: ObjectObservation
    producer: Producer
    packet_sequence: int
    session: str
    capture_s: float
    send_s: float
    arrival_s: float
    decision_s: float
    target_frame: str
    alignment_sha256: str | None


@dataclass(frozen=True)
class PacketDecision:
    packet_key: tuple[str, str, int] | None
    arrival_s: float
    reason: str
    wire_bytes: int
    trace_mode: str
    observations_used: int = 0


@dataclass(frozen=True)
class CooperativeFrame:
    protocol: str
    clock: str
    decision_s: float
    reference_frame: str
    observations: tuple[SourcedObservation, ...]
    packet_decisions: tuple[PacketDecision, ...]
    wire_bytes_seen: int
    wire_bytes_within_budget: int

    @property
    def accepted_wire_bytes(self):
        return sum(row.wire_bytes for row in self.packet_decisions if row.reason == "accepted")

    @property
    def packet_counts(self):
        return dict(Counter(row.reason for row in self.packet_decisions))


class CooperativeReplay:
    """Observe receive-time order with an explicit budget and isolated per-session state.

    The receiver-first duplicate rule is deliberately a simple baseline. Transport loss
    and later receptions are supplied by the replay scheduler, independent of box decisions.
    """

    def __init__(self, *, clock, session, vehicle, roadsides, budget_bytes, max_age_s,
                 duplicate_radius_m=1.0, packet_limit_bytes=64_000, trace_modes=None, artifact_manifest=None):
        peers = tuple(roadsides)
        if (not valid_id(clock) or not valid_id(session) or vehicle.role != "vehicle"
                or any(peer.role != "roadside" or peer.mode != vehicle.mode for peer in peers)
                or len({vehicle.producer_id, *(peer.producer_id for peer in peers)}) != len(peers) + 1
                or type(budget_bytes) is not int or budget_bytes < 0 or type(packet_limit_bytes) is not int
                or packet_limit_bytes < 1 or not finite_number(max_age_s) or max_age_s <= 0
                or not finite_number(duplicate_radius_m) or duplicate_radius_m < 0):
            raise ValueError("invalid receiver identity, clock, budget or lifetime")
        self.clock, self.session, self.vehicle = clock, session, vehicle
        self.peers = {peer.producer_id: peer for peer in peers}
        self.budget, self.packet_limit = budget_bytes, packet_limit_bytes
        self.max_age_s, self.duplicate_radius_m = max_age_s, duplicate_radius_m
        allowed_trace = {"synthetic"} if vehicle.mode == "synthetic" else {"simulated", "measured"}
        self.envelope = None
        self.authorized_packets = None
        self.measured_receptions = None
        self.sealed_transforms = None
        if vehicle.mode == "real":
            if artifact_manifest is None:
                raise ValueError("real cooperative replay requires a verified artifact manifest")
            gate, self.authorized_packets, self.measured_receptions, self.sealed_transforms = _verify_artifacts(
                artifact_manifest, require_real=True,
            )
            identified = {Producer(**source) for source in gate["verified_sources"]}
            if {vehicle, *peers} != identified or clock != gate["clock"]:
                raise ValueError("replay producers or clock differ from the artifact manifest")
            self.envelope = gate
            allowed_trace = {gate["trace_mode"]}
        elif artifact_manifest is not None:
            raise ValueError("synthetic replay cannot claim authorization from a real manifest")
        self.trace_modes = frozenset(allowed_trace if trace_modes is None else trace_modes)
        if not self.trace_modes or not self.trace_modes <= allowed_trace:
            raise ValueError("trace provenance inconsistent with producer mode")
        self.seen = set()
        self.last_decision_s = None

    def _check_local(self, packet, decision, target):
        if (packet.producer != self.vehicle or packet.session != self.session or packet.clock != self.clock
                or packet.reference_frame != target or packet.send_s > decision or packet.capture_s > decision
                or decision - packet.capture_s > min(self.max_age_s, packet.valid_for_s)
                or (self.authorized_packets is not None and sha256(packet.encode()).hexdigest() not in self.authorized_packets)):
            raise ValueError("vehicle baseline is not an eligible independently produced observation")
        return [SourcedObservation(item, packet.producer, packet.sequence, packet.session, packet.capture_s,
                                   packet.send_s, packet.send_s, decision, target, None)
                for item in packet.observations]

    def _packet_rejection(self, packet, received, decision):
        if packet.producer != self.peers.get(packet.producer.producer_id) or packet.session != self.session:
            return "source_not_authorized"
        if packet.clock != self.clock or received.clock != self.clock:
            return "clock_mismatch"
        if received.trace_mode not in self.trace_modes:
            return "trace_mismatch"
        if received.arrival_s < packet.send_s:
            return "noncausal_reception"
        identity = sha256(received.payload).hexdigest()
        if self.authorized_packets is not None and identity not in self.authorized_packets:
            return "prediction_not_pinned"
        if self.measured_receptions is not None and (identity, received.arrival_s, received.transport_bytes) not in self.measured_receptions:
            return "receipt_not_pinned"
        if decision - packet.capture_s > min(packet.valid_for_s, self.max_age_s):
            return "expired"
        return None

    def step(self, *, decision_s, target_frame, local, receptions=(), transforms=()):
        if (not valid_id(target_frame) or not finite_number(decision_s) or decision_s < 0
                or (self.last_decision_s is not None and decision_s <= self.last_decision_s)):
            raise ValueError("replay requires strictly increasing decisions in one clock domain")
        if self.envelope is not None and target_frame != self.envelope["coordinate_frame"]:
            raise ValueError("replay target differs from the gated coordinate frame")
        baseline = [] if local is None else self._check_local(local, decision_s, target_frame)
        ordered = sorted(receptions, key=lambda reception: (reception.arrival_s, reception.payload))
        transforms = tuple(transforms) if transforms else self.sealed_transforms or ()
        if self.sealed_transforms is not None and not set(transforms) <= set(self.sealed_transforms):
            raise ValueError("replay transforms differ from the gated calibration values")
        if self.last_decision_s is not None and any(
            reception.arrival_s <= self.last_decision_s for reception in ordered
        ):
            raise ValueError("provide new receptions once, in their actual arrival interval")
        records = []
        seen_bytes = used_bytes = 0
        seen_keys = set(self.seen)
        for received in ordered:
            key = None
            count = 0
            wire = received.wire_bytes
            if received.arrival_s > decision_s:
                # Caller may pass future entries for diagnostic purposes. They have not
                # consumed receiver bytes or appeared as evidence at this decision.
                records.append(PacketDecision(None, received.arrival_s, "arrived_after_decision", wire, received.trace_mode))
                continue
            seen_bytes += wire
            if used_bytes + wire > self.budget:
                reason = "byte_budget"
            else:
                used_bytes += wire
                reason = "packet_size" if len(received.payload) > self.packet_limit else None
                if reason is None:
                    try:
                        packet = ObservationPacket.decode(received.payload)
                    except ValueError:
                        reason = "malformed"
                if reason is None:
                    key = packet.key
                    reason = self._packet_rejection(packet, received, decision_s)
                    if reason is None and key in seen_keys:
                        reason = "duplicate"
                    if reason is None:
                        seen_keys.add(key)
                        compatible = [item for item in transforms if item.matches(packet, self.clock, target_frame, decision_s)
                                      and (self.envelope is None or item.envelope_sha256 == self.envelope["coordinate_calibration_sha256"])]
                        if len(compatible) != 1:
                            reason = "missing_or_ambiguous_transform"
                        else:
                            transform = compatible[0]
                            for observation in packet.observations:
                                item = transform.apply(observation)
                                if any(prev.observation.category == item.category and hypot(
                                    *(a - b for a, b in zip(prev.observation.center_m, item.center_m))
                                ) <= self.duplicate_radius_m for prev in baseline):
                                    continue
                                baseline.append(SourcedObservation(item, packet.producer, packet.sequence, packet.session,
                                    packet.capture_s, packet.send_s, received.arrival_s, decision_s, target_frame,
                                    transform.envelope_sha256))
                                count += 1
                            reason = "accepted"
            records.append(PacketDecision(key, received.arrival_s, reason, wire, received.trace_mode, count))
        self.seen, self.last_decision_s = seen_keys, decision_s
        return CooperativeFrame(COOP_PROTOCOL, self.clock, decision_s, target_frame, tuple(baseline),
                                tuple(records), seen_bytes, used_bytes)


def verify_artifacts(manifest, *, require_real=False):
    """Check file identities and structural provenance without certifying real observations."""
    return _verify_artifacts(manifest, require_real=require_real)[0]


def _verify_artifacts(manifest, *, require_real=False):
    """Verify that all public-source claims are attached to independently identified artifacts.

    A digest proves identity of a file. The reviewer still verifies the contents of the
    permission, calibration, and detector-output evidence before a real result is eligible.
    """
    manifest = Path(manifest).resolve()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("protocol") != GATE_PROTOCOL or data.get("mode") not in ("synthetic", "real"):
        raise ValueError("cooperative artifact gate protocol or mode mismatch")
    if require_real and data["mode"] != "real":
        raise ValueError("synthetic fixture does not satisfy a real-data gate")
    mode = data["mode"]

    def artifact(reference):
        path = (manifest.parent / reference["path"]).resolve()
        if not path.is_relative_to(manifest.parent) or not path.is_file() or not valid_sha(reference["sha256"]):
            raise ValueError("missing or out-of-root cooperative artifact")
        if digest_file(path)["sha256"] != reference["sha256"]:
            raise ValueError(f"cooperative artifact digest mismatch: {path.name}")
        return path

    sources = []
    predictions = set()
    packet_hashes = set()
    registry_keys = set()
    for entry in data["sources"]:
        producer = Producer(**entry["identity"])
        if producer.mode != mode:
            raise ValueError("producer mode differs from the cooperative artifact manifest")
        prediction = artifact(entry["predictions"])
        artifact(entry["model"])
        artifact(entry["provenance"])
        artifact(entry["permission"])
        if (entry["model"]["sha256"] != producer.model_sha256
                or entry["provenance"]["sha256"] != producer.provenance_sha256 or prediction in predictions):
            raise ValueError("shared prediction path or inconsistent cooperative producer identity")
        if mode == "real":
            with prediction.open("rb") as handle:
                count = 0
                for line in handle:
                    payload = line.rstrip(b"\r\n")
                    packet = ObservationPacket.decode(payload)
                    if packet.producer != producer or packet.clock != data.get("clock") or packet.key in registry_keys:
                        raise ValueError("prediction stream is not pinned to its producer and clock")
                    registry_keys.add(packet.key)
                    packet_hashes.add(sha256(payload).hexdigest())
                    count += 1
            if count == 0:
                raise ValueError("empty real cooperative prediction stream")
        predictions.add(prediction)
        sources.append(producer)
    if (len({source.producer_id for source in sources}) != len(sources)
            or sum(source.role == "vehicle" for source in sources) != 1
            or not any(source.role == "roadside" for source in sources)):
        raise ValueError("verified V+I needs distinct vehicle and roadside prediction producers")
    if len({entry["predictions"]["sha256"] for entry in data["sources"]}) != len(sources):
        raise ValueError("vehicle and roadside predictions are byte-identical")
    for key in ("dataset_permission", "ground_truth_3d", "coordinate_calibration", "clock_alignment", "trace_evidence"):
        path = artifact(data[key])
        if path in predictions or data[key]["sha256"] in {entry["predictions"]["sha256"] for entry in data["sources"]}:
            raise ValueError("prediction artifacts must be distinct from reference evidence and GT")
    if (data.get("trace_mode") not in ({"simulated", "measured"} if mode == "real" else {"synthetic"})
            or not valid_id(data.get("coordinate_frame")) or not valid_id(data.get("clock"))):
        raise ValueError("declare a common reference frame, clock and trace provenance")
    sealed_transforms = None
    if mode == "real":
        calibration = json.loads(artifact(data["coordinate_calibration"]).read_text(encoding="utf-8"))
        if calibration.get("protocol") != "drivesense-cooperative-calibration-v1":
            raise ValueError("invalid cooperative calibration protocol")
        digest = data["coordinate_calibration"]["sha256"]
        sealed_transforms = tuple(RigidTransform(**row, envelope_sha256=digest) for row in calibration["transforms"])
        if not sealed_transforms or len(set(sealed_transforms)) != len(sealed_transforms) or any(
            item.clock != data["clock"] or item.target != data["coordinate_frame"] for item in sealed_transforms
        ):
            raise ValueError("cooperative calibration does not establish one clock and reference frame")
    measured = None
    if mode == "real" and data["trace_mode"] == "measured":
        trace = json.loads(artifact(data["trace_evidence"]).read_text(encoding="utf-8"))
        if trace.get("protocol") != "drivesense-cooperative-receipts-v1":
            raise ValueError("invalid measured receipt protocol")
        measured = set()
        for item in trace["receipts"]:
            identity, timestamp, size = item["packet_sha256"], item["arrival_s"], item["transport_bytes"]
            record = identity, timestamp, size
            if (identity not in packet_hashes or not finite_number(timestamp) or timestamp < 0
                    or type(size) is not int or size < 0 or record in measured):
                raise ValueError("invalid or repeated measured receipt")
            measured.add(record)
        if not measured:
            raise ValueError("empty measured receipt log")
    return {"protocol": GATE_PROTOCOL, "manifest_sha256": digest_file(manifest)["sha256"],
            "mode": mode, "trace_mode": data["trace_mode"], "coordinate_frame": data["coordinate_frame"],
            "coordinate_calibration_sha256": data["coordinate_calibration"]["sha256"],
            "clock": data["clock"], "verified_sources": [asdict(source) for source in sources],
            "validation": "SERVER_VALIDATION_PENDING" if mode == "real" else "SYNTHETIC_CONTRACT_ONLY"}, packet_hashes, measured, sealed_transforms


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Verify the declared V+I artifact inputs")
    parser.add_argument("--require-real", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_artifacts(args.manifest, require_real=args.require_real), sort_keys=True))


if __name__ == "__main__":
    main()
