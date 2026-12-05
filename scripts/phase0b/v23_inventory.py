"""Inventory original Git handoffs and explicitly unverified private assets."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import read_json, write_json


ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    ("V2", "62593ec035641135da428b3eae17867e8881fbb4", "4099b6d99e4fc22c2b43ec962acc80957dcaa42f",
     "research_handoff/v2_server_20261203", "LARGE_ASSET_MANIFEST.json"),
    ("Phase 0B", "da2609690a92c612f269db3ff16a5ded65f1b7dc", "3727cce57639c401a827cde60954463ea6835ee3",
     "research_handoff/v2_1_phase0b_20261204", "UNUPLOADED_LARGE_ASSETS.json"),
)
V22 = "9c16daaa704336610ba681512d2cd4466892a4e2"


def blob(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT)


def classify(path):
    name = path.lower()
    if "seal" in name and not (name.endswith(".mot.json") or name.endswith(".tracks.jsonl")):
        return "seal_or_sealed_evidence"
    for text, kind in ((".cache.jsonl", "detection_cache"), (".pin.json", "cache_pin"),
                       (".mot.json", "mot_with_per_sequence"), (".tracks.jsonl", "predictions"),
                       ("runtime.json", "runtime"), ("receipt.json", "task_receipt"),
                       ("bootstrap", "bootstrap"), ("e07_bdd_det_ap", "det_ap"),
                       ("negative_results", "scientific_negative_result"), (".npz", "feature_or_training_arrays"),
                       (".pt", "checkpoint"), (".safetensors", "checkpoint")):
        if text in name:
            return kind
    return "research_metadata"


def relative_server_path(value):
    p = PurePosixPath(value)
    if not p.is_absolute() and ".." not in p.parts:
        return p.as_posix()
    for marker in ("runs", "artifacts", "weights", "data"):
        if marker in p.parts:
            return PurePosixPath(*p.parts[p.parts.index(marker):]).as_posix()
    return None


def inventory():
    entries = []

    def add(name, commit, producer, path, sha, availability, reference, **extra):
        scope = "final_sealed" if "/final/" in f"/{path}/" or "final_seal/" in path else (
            "development" if any(s in path for s in ("/dev/", "/arms/", "e07_det", "e01b_cache", "overrides.phase0b"))
            else "see_source_evidence")
        kind = classify(path)
        entries.append({
            "id": f"{name}/{path}", "experiment": name, "source_git_sha": commit,
            "producer_code_sha": producer, "type": kind, "expected_location": path, "sha256": sha,
            "byte_verification": availability, "compatibility": "HISTORICAL_ONLY" if scope == "final_sealed"
            else ("REUSABLE_IF_COMPATIBLE" if availability == "SERVER_VERIFICATION_PENDING" and sha else
                  "HISTORICAL_ONLY"),
            "scope": scope, "configuration": None, "model_identity": None, "preprocessing": None,
            "evaluation_protocol": None, "dependencies": [reference],
            "reuse_scope": "read-only historical analysis" if availability == "VERIFIED_LOCAL"
            else "private asset validation and provenance admission required",
            "server_verification": [] if availability == "VERIFIED_LOCAL" else [
                "Presence, original digest, exact input scope, producer contract and independently trusted provenance"],
            **extra,
        })

    for name, commit, producer, base, large_name in SOURCES:
        manifest_path = f"{base}/HANDOFF_MANIFEST.json"
        manifest = json.loads(blob(commit, manifest_path))["files"]
        pairs = (manifest.items() if isinstance(manifest, dict) else ((item["path"], item) for item in manifest))
        for relative, metadata in pairs:
            path = f"{base}/{relative}"
            raw = blob(commit, path)
            actual = sha256(raw).hexdigest()
            source_match = actual == metadata["sha256"] and len(raw) == metadata["bytes"]
            crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            reconstructed = sha256(crlf).hexdigest() == metadata["sha256"] and len(crlf) == metadata["bytes"]
            details = {"manifest_source_sha256": metadata["sha256"],
                       "manifest_match": "EXACT" if source_match else ("CRLF_RECONSTRUCTED" if reconstructed else "MISMATCH")}
            if not source_match and not reconstructed:
                details.update(compatibility="INCOMPATIBLE", reuse_scope="Git blob differs from declared original evidence")
            if relative.endswith(".mot.json"):
                report = json.loads(raw)
                prov = report.get("run_provenance") or {}
                details.update({"configuration": (prov.get("config") or {}).get("detector"),
                           "model_identity": {k: v.get("sha256") for k, v in (prov.get("models") or {}).items()},
                           "evaluation_protocol": report.get("evaluator_schema_version"),
                           "dependencies": {"manifest": manifest_path, "predictions": report.get("predictions_sha256"),
                                            "annotation_scope_sha256": sha256(json.dumps(
                                                report.get("annotation_sha256"), sort_keys=True).encode()).hexdigest()}})
                if details["configuration"]:
                    details["configuration"].pop("weights", None)
                    details["configuration"].pop("strong_weights", None)
            add(name, commit, producer, path, actual, "VERIFIED_LOCAL", manifest_path, **details)
        private = json.loads(blob(commit, f"{base}/{large_name}"))
        if isinstance(private, dict):
            private = private.get("assets", private.get("items", []))
        for row in private:
            path = relative_server_path(row.get("server_path") or row.get("path") or row["relative_path"])
            if path and classify(path) != "research_metadata":
                add(name, commit, producer, path, row.get("sha256"), "SERVER_VERIFICATION_PENDING", f"{base}/{large_name}")

    base = "review/v2_2_detector_first"
    plan_file = f"{base}/V2_2_MINIMAL_EXPERIMENT_PLAN.json"
    pins = json.loads(blob(V22, plan_file))["pins"]
    for name, key in (("artifacts/cache/mot-val.cache.jsonl", "historical_mot_cache_sha256_for_reference_only"),
                      ("artifacts/cache/mot-val.cache.jsonl.pin.json", "historical_mot_cache_pin_sha256_for_reference_only")):
        add("Phase 0B", SOURCES[1][1], SOURCES[1][2], name, pins[key], "SERVER_VERIFICATION_PENDING", plan_file,
            model_identity={"sha256": pins["detector_weights_sha256"], "architecture": "YOLO11n"},
            scope="val cache; evaluate only bound 100 development sequences and 20030 frames",
            configuration={"resolution": 640, "precision": "fp32", "confidence": .1, "nms_iou": .7, "max_det": 300},
            preprocessing="rgb-uint8-to-bgr-ultralytics-rect-false-v1", evaluation_protocol="Cache V2")
    for name in ("V2_2_EXECUTION_READINESS.json", "V2_2_END_TO_END_REHEARSAL_RECEIPTS.json", "PHASE0B_E08_COMPACT_REPARSE.json"):
        path = f"{base}/{name}"
        add("V2.2", V22, V22, path, sha256(blob(V22, path)).hexdigest(), "VERIFIED_LOCAL", plan_file,
            scope="compact historical reparse" if name.startswith("PHASE0B") else "local synthetic or readiness")
    for name in ("A0-offline-live", "A1-offline-live", "A1-960-cache", "bound-dinov2-per-crop-feature-cache"):
        add("V2.3 requests", V22, None, name, None, "MISSING", plan_file, compatibility="MISSING",
            reuse_scope="No matching bytes and trusted producer receipt in available Git evidence")
    return {"protocol": "drivesense-v2.3-historical-inventory-v1", "assets": list({row["id"]: row for row in entries}.values())}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh inventory destination")
    write_json(args.output, inventory())


if __name__ == "__main__":
    main()
