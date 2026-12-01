from dataclasses import asdict
from hashlib import sha256
import json
from math import pi

import pytest

from drivesense.v2.cooperation import (
    GATE_PROTOCOL,
    CooperativeReplay,
    ObjectObservation,
    ObservationPacket,
    Producer,
    ReceivedPacket,
    RigidTransform,
    verify_artifacts,
)


DIGEST = "f" * 64
CAR = ObjectObservation("car", "vehicle", (0., 0., 0.), (4., 2., 1.), 0., .7)
REMOTE = ObjectObservation("truck", "vehicle", (12., 3., 0.), (5., 2., 3.), .4, .8)
CAR_SIDE = Producer("ego", "vehicle", DIGEST, "single-agent-prefusion", DIGEST, "synthetic")
ROAD_SIDE = Producer("rsu", "roadside", DIGEST, "single-agent-prefusion", DIGEST, "synthetic")
CLOCK = "calibrated-fixture"
SESSION = "session"


def packet(source=ROAD_SIDE, *, capture=.25, sequence=0, items=(REMOTE,), reference="rsu_origin", ttl=.5):
    return ObservationPacket(source, SESSION, sequence, capture, capture + .03, ttl, CLOCK, reference, items)


def local(capture=.3, *, producer=CAR_SIDE, sequence=0):
    return packet(producer, capture=capture, sequence=sequence, items=(CAR,), reference="ego")


def transform(*, digest=DIGEST):
    return RigidTransform("rsu_origin", "ego", CLOCK, ((0, -1, 0), (1, 0, 0), (0, 0, 1)), (2., 0., 0.), digest)


def receiver(*, budget=4000, max_age=.5):
    return CooperativeReplay(clock=CLOCK, session=SESSION, vehicle=CAR_SIDE, roadsides=[ROAD_SIDE],
                             budget_bytes=budget, max_age_s=max_age)


def test_packet_round_trips_unicode_and_counts_actual_wire_encoding():
    value = ObjectObservation("pedestre-\u4e2d", "pedestrian", (2, 3, 4), (5, 6, 7), 4., .9)
    message = packet(items=(value,))
    raw = message.encode()
    assert ObservationPacket.decode(raw) == message
    received = ReceivedPacket(raw, .35, CLOCK, "synthetic", transport_bytes=16)
    assert received.wire_bytes == len(raw) + 16
    assert len(raw) > len(raw.decode())
    with pytest.raises(ValueError, match="noncanonical"):
        ObservationPacket.decode(raw + b" ")
    for stage in ("fused", "ground-truth"):
        with pytest.raises(ValueError, match="non-independent"):
            Producer("rejected", "roadside", DIGEST, stage, DIGEST, "synthetic")


def test_vehicle_only_fallback_and_realistic_missing_transform():
    baseline = receiver().step(decision_s=.4, target_frame="ego", local=local())
    delivery = ReceivedPacket(packet().encode(), .35, CLOCK, "synthetic")
    without_transform = receiver().step(decision_s=.4, target_frame="ego", local=local(), receptions=[delivery])
    assert baseline.observations == without_transform.observations
    assert without_transform.packet_counts == {"missing_or_ambiguous_transform": 1}
    applied = receiver().step(decision_s=.4, target_frame="ego", local=local(), receptions=[delivery],
                              transforms=[transform()])
    assert applied.observations[0] == baseline.observations[0]
    remote = applied.observations[1]
    assert remote.observation.center_m == (-1., 12., 0.)
    assert remote.observation.yaw_rad == pytest.approx(.4 + pi / 2)
    assert remote.capture_s < remote.send_s < remote.arrival_s < remote.decision_s
    assert applied.accepted_wire_bytes == delivery.wire_bytes


def test_cutoffs_account_for_duplicate_late_expired_and_received_bytes():
    replay = receiver()
    good = packet()
    output = replay.step(decision_s=.4, target_frame="ego", local=local(),
                         receptions=[ReceivedPacket(good.encode(), .45, CLOCK, "synthetic")], transforms=[transform()])
    assert output.packet_counts == {"arrived_after_decision": 1}
    assert output.wire_bytes_seen == 0 and len(output.observations) == 1
    duplicate_items = [ReceivedPacket(good.encode(), .45, CLOCK, "synthetic", transport_bytes=4),
                       ReceivedPacket(good.encode(), .46, CLOCK, "synthetic", transport_bytes=4)]
    output = replay.step(decision_s=.5, target_frame="ego", local=local(.42), receptions=duplicate_items,
                         transforms=[transform()])
    assert output.packet_counts == {"accepted": 1, "duplicate": 1}
    assert output.wire_bytes_seen == 2 * duplicate_items[0].wire_bytes
    assert output.accepted_wire_bytes == duplicate_items[0].wire_bytes
    output = replay.step(decision_s=.9, target_frame="ego", local=local(.8), transforms=[transform()],
                         receptions=[ReceivedPacket(packet(capture=.32, sequence=2).encode(), .54, CLOCK, "synthetic")])
    assert output.packet_counts == {"expired": 1}
    with pytest.raises(ValueError, match="arriv"):
        replay.step(decision_s=1., target_frame="ego", local=local(.9), receptions=duplicate_items)


def test_budget_cannot_exceed_actual_bytes_and_bad_clocks_or_time_fail():
    payload = packet().encode()
    delivery = ReceivedPacket(payload, .35, CLOCK, "synthetic", transport_bytes=8)
    one_too_small = receiver(budget=delivery.wire_bytes - 1)
    output = one_too_small.step(decision_s=.4, target_frame="ego", local=local(), receptions=[delivery],
                                transforms=[transform()])
    assert output.packet_counts == {"byte_budget": 1}
    assert output.wire_bytes_seen == delivery.wire_bytes and output.wire_bytes_within_budget == 0
    another = receiver()
    output = another.step(decision_s=.4, target_frame="ego", local=local(), transforms=[transform()], receptions=[
        ReceivedPacket(payload, .28, "diff", "synthetic"),
        ReceivedPacket(payload, .26, CLOCK, "synthetic"),
        ReceivedPacket(b"bad", .22, CLOCK, "synthetic"),
    ])
    assert output.packet_counts == {"malformed": 1, "noncausal_reception": 1, "clock_mismatch": 1}
    assert len(output.observations) == 1
    with pytest.raises(ValueError, match="upright"):
        RigidTransform("rsu_origin", "ego", CLOCK, ((1, 0, 0), (0, -1, 0), (0, 0, 1)), (0., 0., 0.), DIGEST)


def artifact(tmp_path, rel, content):
    path = tmp_path / rel
    path.write_bytes(content)
    return {"path": rel, "sha256": sha256(content).hexdigest()}


def gate_fixture(tmp_path, *, mode):
    entries, producers, packets = [], [], []
    for name, role in (("ego", "vehicle"), ("rsu", "roadside")):
        model = artifact(tmp_path, name + "-model.fixture", ("model:" + name).encode())
        provenance = artifact(tmp_path, name + "-provenance.fixture", ("provenance:" + name).encode())
        identity = Producer(name, role, model["sha256"], "single-agent-prefusion", provenance["sha256"], mode)
        message = local(producer=identity) if role == "vehicle" else packet(identity)
        predictions = artifact(tmp_path, name + ".jsonl", message.encode() + b"\n")
        entries.append({"identity": asdict(identity), "predictions": predictions, "model": model, "provenance": provenance,
                        "permission": artifact(tmp_path, name + "-terms.fixture", ("permit:" + name).encode())})
        producers.append(identity)
        packets.append(message)
    if mode == "real":
        trace = json.dumps({"protocol": "drivesense-cooperative-receipts-v1", "receipts": [
            {"packet_sha256": sha256(packets[1].encode()).hexdigest(), "arrival_s": .35, "transport_bytes": 10},
        ]}).encode()
    else:
        trace = b"synthetic fixture"
    manifest = {"protocol": GATE_PROTOCOL, "mode": mode, "sources": entries, "clock": CLOCK, "coordinate_frame": "ego",
                "trace_mode": "synthetic" if mode == "synthetic" else "measured",
                "trace_evidence": artifact(tmp_path, "trace.fixture", trace)}
    for key in ("dataset_permission", "ground_truth_3d", "coordinate_calibration", "clock_alignment"):
        manifest[key] = artifact(tmp_path, key + ".fixture", key.encode())
    if mode == "real":
        transform_row = asdict(transform())
        del transform_row["envelope_sha256"]
        calibration = {"protocol": "drivesense-cooperative-calibration-v1", "transforms": [transform_row]}
        manifest["coordinate_calibration"] = artifact(tmp_path, "calibration.json", json.dumps(calibration).encode())
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest, path, producers, packets


def test_structural_gate_never_promotes_synthetic_or_shared_ground_truth(tmp_path):
    manifest, path, _, _ = gate_fixture(tmp_path, mode="synthetic")
    assert verify_artifacts(path)["validation"] == "SYNTHETIC_CONTRACT_ONLY"
    with pytest.raises(ValueError, match="synthetic"):
        verify_artifacts(path, require_real=True)
    manifest["ground_truth_3d"] = manifest["sources"][0]["predictions"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="GT"):
        verify_artifacts(path)
    manifest["ground_truth_3d"] = artifact(tmp_path, "bad.fixture", b"intact")
    (tmp_path / "bad.fixture").write_bytes(b"corrupted")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_artifacts(path)


def test_declared_real_contract_pins_predictions_transport_and_transform(tmp_path):
    # All files are synthetic fixtures used to exercise the real-mode structural gate,
    # whose result deliberately remains pending independent dataset validation.
    manifest, path, (vehicle, roadside), (vehicle_packet, roadside_packet) = gate_fixture(tmp_path, mode="real")
    assert verify_artifacts(path, require_real=True)["validation"] == "SERVER_VALIDATION_PENDING"
    args = {"clock": CLOCK, "session": SESSION, "vehicle": vehicle, "roadsides": [roadside],
            "budget_bytes": 5000, "max_age_s": .5}
    with pytest.raises(ValueError, match="requires"):
        CooperativeReplay(**args)
    gate = CooperativeReplay(**args, artifact_manifest=path)
    calibration = transform(digest=manifest["coordinate_calibration"]["sha256"])
    unlisted = packet(roadside, sequence=1)
    output = gate.step(decision_s=.4, target_frame="ego", local=vehicle_packet, transforms=[calibration], receptions=[
        ReceivedPacket(unlisted.encode(), .34, CLOCK, "measured", 10),
        ReceivedPacket(roadside_packet.encode(), .35, CLOCK, "measured", 10),
        ReceivedPacket(roadside_packet.encode(), .36, CLOCK, "measured", 10),
    ])
    assert output.packet_counts == {"prediction_not_pinned": 1, "accepted": 1, "receipt_not_pinned": 1}
    assert len(output.observations) == 2
