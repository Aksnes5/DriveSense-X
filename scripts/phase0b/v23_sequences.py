"""Immutable MOT sequence jobs and offline extraction of live detector outputs."""

from argparse import ArgumentParser, Namespace
from dataclasses import replace
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.cache_contract import CACHE_VERSION, detector_contract, read_cache_pin, validate_header
from drivesense.core import array_sha256, load_config, read_lines
from drivesense.datasets.common import atomic_file, file_name, json_line, read_json, write_json
from drivesense.datasets.partitions import load_policy, verified_membership
from drivesense.runtime import cache_detections, frame_signature, infer, ready_frames
from drivesense.tracking import Detection
from scripts.phase0b.v23_reuse import digest, hash_value, verify_file


PROTOCOL = "drivesense-v2.3-mot-sequence-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fixed_mot(cfg):
    require(cfg.batch_size == 1 and not cfg.detector.adaptive_resolution and not cfg.detector.strong_weights
            and not cfg.routing and not cfg.perturbation and cfg.frame_stride == 1
            and cfg.camera_motion == "none" and cfg.replay_fps is None and cfg.replay_deadline_ms is None
            and not cfg.latency_budget_ms and not cfg.gpu_memory_budget_mb,
            "Sequence jobs require fixed, single-frame, unpaced MOT execution")


def summarize_frames(rows):
    count, stream_sha = 0, sha256()
    seen, previous_time = set(), -1.
    for row in rows:
        frame, rgb = row["frame"], row["rgb_sha256"]
        require(frame["name"] not in seen and frame["index"] == count
                and 0 <= frame["time_seconds"] >= previous_time,
                "Duplicate, missing, or out-of-order frame")
        seen.add(frame["name"])
        previous_time = frame["time_seconds"]
        stream_sha.update(json_line([frame, rgb]).encode())
        count += 1
    require(count > 0, "Missing all frames")
    return {"frames": count, "ordered_decoded_sha256": stream_sha.hexdigest()}


def scope(source, cfg, policy_path):
    fixed_mot(cfg)
    policy = load_policy(policy_path)
    require(source.name == "val" and source.parent.name == "track", "Use the official images/track/val root")
    verified_membership(source, policy, "val")
    selected = sorted(policy["development"])
    sealed = {(source / name).resolve() for name in policy["final"]}
    for sequence in selected:
        directory = source / sequence
        require(not directory.is_symlink() and all(
            not sealed.intersection((path.resolve(), *path.resolve().parents)) for path in directory.iterdir()
        ), "A development directory or frame redirects to sealed scope")
    inputs = Namespace(source=source, source_kind="mot")
    stream = ready_frames(inputs, cfg, set(selected))
    sequences = {}
    try:
        for name, frames in groupby(stream, lambda arrival: arrival.frame.sequence):
            require(name not in sequences, f"Repeated source sequence {name}")
            sequences[name] = summarize_frames(
                {"frame": frame_signature(item.frame), "rgb_sha256": array_sha256(item.frame.image)} for item in frames
            )
    finally:
        stream.close()
    require(set(sequences) == set(selected), "Incomplete decoded development scope")
    return {"protocol": PROTOCOL, "role": "development", "policy_sha256": digest(policy_path),
            "sequence_order": list(sequences), "sequences": sequences}


def check_rows(path, binding, sequence, kind):
    rows = read_lines(path)
    try:
        header = next(rows)
        require(header["type"] == kind, f"Expected a {kind} shard")

        def checked():
            for row in rows:
                require(row["frame"]["sequence"] == sequence, "Sequence shard contains foreign frames")
                if kind == "detection_cache":
                    for item in row["detections"]:
                        Detection(tuple(item["bbox"]), item["confidence"], item["class_id"])
                yield row

        identity = summarize_frames(checked())
    finally:
        rows.close()
    require(identity == binding["sequences"][sequence], f"Decoded frame scope differs for {sequence}")
    return header


def pin_cache(path, header):
    contract, models = validate_header(header)
    write_json(path.with_suffix(path.suffix + ".pin.json"), {
        "version": CACHE_VERSION, "sha256": digest(path), "contract": contract, "detector_models": models,
    })


def producer_git_sha():
    root = Path(__file__).resolve().parents[2]
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def detector_projection(path, config):
    cfg = load_config(config)
    rows = read_lines(path)
    try:
        header = next(rows)
        contract, models = validate_header(header)
    finally:
        rows.close()
    expected = detector_contract(cfg, Namespace(source=contract["source"]["name"], source_kind="mot"))
    expected["source"] = {"kind": "mot", "name": contract["source"]["name"]}
    require(expected == contract, "Projected detector-only contract does not match this shard")
    if cfg.detector.weights and Path(cfg.detector.weights).is_file():
        verify_file(cfg.detector.weights, models["detector"]["sha256"])
    return hash_value({"contract": contract, "models": models})


def shard_receipt(path, binding, sequence, kind, config, source_sha=None, *, producer=None):
    return {"protocol": PROTOCOL, "scope_sha256": hash_value(binding), "sequence": sequence,
            "kind": kind, "config_sha256": digest(config), "sha256": digest(path), "source_sha256": source_sha,
            "producer_git_sha": producer or producer_git_sha(),
            "detector_projection_sha256": detector_projection(path, config) if kind == "detection_cache" else None,
            **binding["sequences"][sequence]}


def receipt_path(path):
    return path.with_suffix(path.suffix + ".sequence.json")


def admissible(path, binding, sequence, kind, config, source_sha):
    rec = read_json(receipt_path(path))
    producer = rec.get("producer_git_sha")
    require(bool(producer), "Legacy shard requires an independently trusted import")
    expected = shard_receipt(path, binding, sequence, kind, config, source_sha, producer=producer)
    if kind == "detection_cache":
        expected["config_sha256"] = rec["config_sha256"]
    require(rec == expected,
            f"Sequence bytes, config, dependency or scope changed for {sequence}")
    header = check_rows(path, binding, sequence, kind)
    if kind == "detection_cache":
        validate_header(header, read_cache_pin(path.with_suffix(path.suffix + ".pin.json"), path))
    return header


def sequence_job(args, binding):
    sequence = file_name(args.sequence, "development sequence")
    cfg = load_config(args.config)
    fixed_mot(cfg)
    require(binding["protocol"] == PROTOCOL and binding["role"] == "development"
            and sequence in load_policy(args.policy)["development"]
            and sequence in binding["sequences"] and digest(args.policy) == binding["policy_sha256"],
            "Sequence is outside the bound development scope")
    verified_membership(args.source, load_policy(args.policy), "val")
    match = Namespace(source=str(args.source), source_kind="mot", output=args.output, selected_sequences={sequence},
                      capture_detector_input=args.capture_detector_input)
    kind, source_sha = ("tracks" if args.cache else "detection_cache"), None
    if args.cache:
        source_sha = digest(args.cache)
    if args.output.exists() or receipt_path(args.output).exists():
        admissible(args.output, binding, sequence, kind, args.config, source_sha)
        if kind == "tracks":
            require(read_json(receipt_path(args.output))["producer_git_sha"] == producer_git_sha(),
                    "Tracker producer differs; use the trusted cross-version registry")
        return "REUSED"
    if args.cache:
        baseline = (getattr(args, "allow_motion_baseline", False) and cfg.tracker_kind in ("bytetrack", "ocsort")
                    and cfg.run_profile == "baseline" and not cfg.baseline_weights and not cfg.event_audit)
        require((baseline or cfg.tracker_kind == "adaptive" and cfg.tracker.get("association") == "iou")
                and not any((cfg.encoder_checkpoint, cfg.association_checkpoint, cfg.refresh_encoder_checkpoint, cfg.v2)),
                "Sequence replay currently supports the zero-appearance adaptive IoU controls")
        pin = args.cache.with_suffix(args.cache.suffix + ".pin.json")
        check_rows(args.cache, binding, sequence, "detection_cache")
        match.__dict__.update(
            cache=args.cache, cache_pin=pin, debug=False, video=None, measure_source_identity=True,
            prevalidated_scoped_cache=True,
            evaluation_scope={"role": "development", "sequences": [sequence], "policy_sha256": binding["policy_sha256"]},
        )
        cfg = replace(cfg, device="cpu", detector=replace(cfg.detector, weights=None))
        infer(match, cfg)
        require(source_sha == digest(args.cache), "Detection cache changed during replay")
    else:
        cache_detections(match, cfg)
    check_rows(args.output, binding, sequence, kind)
    write_json(receipt_path(args.output), shard_receipt(args.output, binding, sequence, kind, args.config, source_sha))
    return "COMPUTED"


def merge(args, binding):
    paths = read_json(args.shards)
    names = binding["sequence_order"]
    require(len(names) == len(set(names)) and set(paths) == set(names) == set(binding["sequences"]),
            "Merge requires the exact development set, with unique sequence IDs")
    paths = {name: Path(path) for name, path in paths.items()}
    require(len({p.resolve() for p in paths.values()}) == len(paths), "Shared shard path across sequences")
    deps = read_json(args.dependencies) if args.dependencies else {}
    kind = args.kind
    if kind == "tracks":
        require(set(deps) == set(names), "Each track shard requires its original DET cache SHA")
    headers = {name: admissible(paths[name], binding, name, kind, args.config, deps.get(name)) for name in names}
    first = headers[names[0]]
    if kind == "detection_cache":
        require(all(validate_header(header) == validate_header(first) for header in headers.values()),
                "Mixed detector contract or weights in detection shards")
    else:
        require(len({read_json(receipt_path(paths[name]))["producer_git_sha"] for name in names}) == 1,
                "Mixed tracker producers across prediction shards")
        template = {k: v for k, v in first["manifest"].items() if k != "evaluation_scope"
                    and k != "detection_cache_sha256"}
        require(all({k: v for k, v in header["manifest"].items() if k not in
                     ("evaluation_scope", "detection_cache_sha256")} == template for header in headers.values()),
                "Mixed tracker configurations or replay sources")
        first["manifest"] = {**template, "sequence_det_sha256": deps,
                             "measurement_mode": "cache_replay",
                             "evaluation_scope": {"role": "development", "sequences": sorted(names),
                                                  "policy_sha256": binding["policy_sha256"]}}
    originals = {name: digest(paths[name]) for name in names}
    if args.output.exists():
        raise ValueError("A merged output must be new")
    with atomic_file(args.output) as handle:
        handle.write(json_line(first) + "\n")
        for name in names:
            rows = read_lines(paths[name])
            next(rows)
            for row in rows:
                handle.write(json_line(row) + "\n")
            verify_file(paths[name], originals[name])
    if kind == "detection_cache":
        pin_cache(args.output, first)
    write_json(receipt_path(args.output), {"protocol": PROTOCOL, "scope_sha256": hash_value(binding),
                                         "source_shards": originals, "sha256": digest(args.output)})


def extract_live(args, binding):
    cfg = load_config(args.config)
    fixed_mot(cfg)
    verify_file(args.live, args.live_sha256)
    rows = read_lines(args.live)
    header = next(rows)
    manifest = header["manifest"]
    require(header["type"] == "tracks" and manifest["measurement_mode"] == "offline"
            and manifest["evaluation_scope"]["role"] == "development"
            and manifest["evaluation_scope"]["policy_sha256"] == binding["policy_sha256"]
            and set(manifest["evaluation_scope"]["sequences"]) == set(binding["sequences"]),
            "Source is not a trusted development live run")
    expected = detector_contract(cfg, Namespace(source=args.source, source_kind="mot"))
    native = manifest["config"]
    require(all(native["detector"][key] == value for key, value in expected["detector"].items())
            and native["precision"] == expected["precision"] and native["fps"] == expected["fps_override"]
            and native["frame_stride"] == expected["frame_stride"], "Live detector settings differ from config")
    weight = manifest["models"]["detector"]["sha256"]
    if cfg.detector.weights:
        verify_file(cfg.detector.weights, weight)
    cache_header = {"type": "detection_cache", "version": CACHE_VERSION, "manifest": manifest,
                    "contract": expected, "detector_models": {"detector": {"sha256": weight, "backend": "pytorch"}}}
    handled = []
    for name, group in groupby(rows, lambda row: row["frame"]["sequence"]):
        require(name in binding["sequences"] and name not in handled, "Foreign or repeated live sequence")
        cached = []
        for row in group:
            choice = row["detector"]
            require(choice["resolution"] == cfg.detector.resolution and choice["model_sha256"] == weight,
                    "Executed live detector identity changed")
            cached.append({"frame": row["frame"], "rgb_sha256": row["rgb_sha256"], "detector": choice,
                           "detections": row["detector_input_to_tracking"]})
        require(summarize_frames(cached) == binding["sequences"][name], f"Frame scope mismatch: {name}")
        handled.append(name)
        path = args.output / f"{file_name(name, 'sequence')}.jsonl"
        if path.exists():
            admissible(path, binding, name, "detection_cache", args.config, args.live_sha256)
            continue
        with atomic_file(path) as out:
            out.write(json_line(cache_header) + "\n")
            for row in cached:
                out.write(json_line(row) + "\n")
        pin_cache(path, cache_header)
        write_json(receipt_path(path), shard_receipt(path, binding, name, "detection_cache", args.config, args.live_sha256))
    require(handled == binding["sequence_order"], "Live recording did not cover the exact development stream")
    verify_file(args.live, args.live_sha256)


def project_historical_shard(path, header, rows, binding, name, config, origin_sha):
    """Recover missing metadata only after matching the pinned origin's exact projection."""
    lines = [json_line(header), *(json_line(row) for row in rows)]
    expected = sha256()
    for line in lines:
        expected.update((line + "\n").encode())
    pin = path.with_suffix(path.suffix + ".pin.json")
    proof = receipt_path(path)
    if not path.exists():
        require(not pin.exists() and not proof.exists(), f"Historical shard is missing but metadata exists: {name}")
        with atomic_file(path) as out:
            for line in lines:
                out.write(line + "\n")
    verify_file(path, expected.hexdigest())
    if pin.exists():
        validate_header(header, read_cache_pin(pin, path))
    else:
        pin_cache(path, header)
    if not proof.exists():
        write_json(proof, shard_receipt(path, binding, name, "detection_cache", config, origin_sha))
    admissible(path, binding, name, "detection_cache", config, origin_sha)


def historical_cache(args, binding):
    """Check the two published Phase 0B digests before accessing private cache rows."""
    plan = read_json(Path(__file__).resolve().parents[2] /
                     "review/v2_2_detector_first/V2_2_MINIMAL_EXPERIMENT_PLAN.json")
    pins = plan["pins"]
    cache, pin_path = args.cache, args.pin
    verify_file(cache, pins["historical_mot_cache_sha256_for_reference_only"])
    verify_file(pin_path, pins["historical_mot_cache_pin_sha256_for_reference_only"])
    verify_file(args.policy, pins["split_policy_sha256"])
    require(binding["policy_sha256"] == pins["split_policy_sha256"] and binding["role"] == "development"
            and set(binding["sequences"]) == load_policy(args.policy)["development"],
            "Historical validation requires the known, complete development binding")
    cfg = load_config(args.config)
    fixed_mot(cfg)
    rows = read_lines(cache)
    header = next(rows)
    contract, models = validate_header(header, read_cache_pin(pin_path, cache))
    require(contract == detector_contract(cfg, Namespace(source=args.source, source_kind="mot"))
            and cfg.detector.kind == "yolo" and cfg.detector.resolution == 640
            and cfg.precision == "fp32" and cfg.detector.confidence == .1 and cfg.detector.iou == .7
            and cfg.detector.class_space == "coco" and cfg.detector.max_detections == 300
            and models == {"detector": {"backend": "pytorch", "sha256": pins["detector_weights_sha256"]}}
            and header["manifest"]["dependencies"]["ultralytics"] == "8.3.203",
            "Historical 640 model, backend, dependency, preprocessing or detector configuration is incompatible")
    received = set()
    coverage = binding["sequences"]
    for name, group in groupby(rows, lambda row: row["frame"]["sequence"]):
        if name not in coverage:
            continue
        require(name not in received, f"Repeated development sequence: {name}")
        items = list(group)
        require(summarize_frames(items) == coverage[name], f"Historical decoded content or clock differs: {name}")
        require(all(row["detector"]["resolution"] == 640 and row["detector"]["name"] == "base"
                    and row["detector"]["batch_size"] == 1 for row in items), "Historical detector choices differ")
        received.add(name)
    require(received == set(coverage) and sum(v["frames"] for v in coverage.values()) == plan["scope"]["mot_frames"],
            "Historical cache is missing required development frames")
    require(not args.output.exists(), "Choose a new compatibility report")
    write_json(args.output, {"protocol": PROTOCOL, "status": "REUSABLE_IF_COMPATIBLE",
                             "validated_uses": ["development_cache_replay", "coverage_diagnostic"],
                             "excluded_uses": ["offline_live_timing", "official_v2.2_live_A0_substitution"],
                             "source_cache_sha256": digest(cache), "source_pin_sha256": digest(pin_path),
                             "source_execution_sha": plan["frozen_phase0b_code_sha"], "scope_sha256": hash_value(binding)})
    if args.shards_dir:
        verify_file(cache, pins["historical_mot_cache_sha256_for_reference_only"])
        rows = read_lines(cache)
        next(rows)
        for name, group in groupby(rows, lambda row: row["frame"]["sequence"]):
            if name not in coverage:
                continue
            path = args.shards_dir / f"{file_name(name, 'sequence')}.jsonl"
            project_historical_shard(path, header, group, binding, name, args.config,
                                     pins["historical_mot_cache_sha256_for_reference_only"])
        verify_file(cache, pins["historical_mot_cache_sha256_for_reference_only"])


def schedule(args, binding):
    """Construct a fresh Watchdog DAG containing only missing independent sequence jobs."""
    require(not args.output.exists(), "Use a new DAG path")
    require(not args.cache_dir or args.cache_dir.resolve() != args.shards_dir.resolve(), "Keep cache and track shards separate")
    tasks, dispositions = [], {}
    kind = "tracks" if args.cache_dir else "detection_cache"
    for name in binding["sequence_order"]:
        file_name(name, "sequence")
        output = args.shards_dir / f"{name}.jsonl"
        candidate = args.cache_dir / f"{name}.jsonl" if args.cache_dir else None
        source_sha = args.origin_sha256
        try:
            if candidate:
                source_sha = digest(candidate)
                cache_pin = candidate.with_suffix(".jsonl.pin.json")
                validate_header(check_rows(candidate, binding, name, "detection_cache"), read_cache_pin(cache_pin, candidate))
            if output.exists() or receipt_path(output).exists():
                admissible(output, binding, name, kind, args.config, source_sha)
                dispositions[name] = "REUSE"
                continue
        except (OSError, ValueError, KeyError, StopIteration) as exc:
            dispositions[name] = {"status": "QUARANTINE_REQUIRED", "reason": str(exc)}
            continue
        if not candidate and args.origin_sha256:
            dispositions[name] = "MISSING_IMPORTED_SHARD_VALIDATE_ORIGINAL_BEFORE_REGENERATING"
            continue
        outputs = [output, receipt_path(output), output.with_suffix(".runtime.json" if candidate else ".jsonl.pin.json")]
        inputs = [args.config, args.binding, args.policy]
        argv = [Path(__file__).resolve(), "sequence", "--binding", args.binding, "--config", args.config,
                "--policy", args.policy, "--source", args.source, "--sequence", name, "--output", output]
        if candidate:
            argv.extend(("--cache", candidate))
            inputs.extend((candidate, cache_pin))
        else:
            argv.append("--capture-detector-input")
            weight = load_config(args.config).detector.weights
            require(weight, "A missing detector shard requires the fixed model file")
            inputs.append(weight)
        tasks.append({"id": f"{kind}-{name}", "stage": "V23", "argv": list(map(str, argv)),
                      "resource": "cpu" if candidate else "gpu", "exclusive_gpu": not bool(candidate),
                      "input_files": list(map(str, inputs)), "expected_outputs": list(map(str, outputs))})
        dispositions[name] = "CPU_REPLAY" if candidate else "GPU_DETECT"
    write_json(args.output, {"protocol": PROTOCOL, "dry_run": True, "tasks": tasks, "sequences": dispositions})


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare, job, union, live, historical, schedule_parser = (commands.add_parser(name) for name in (
        "bind", "sequence", "merge", "extract-live", "verify-historical-640", "schedule"))
    for cmd in (prepare, job, union, live, historical, schedule_parser):
        cmd.add_argument("--config", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    for cmd in (job, union, live, historical, schedule_parser):
        cmd.add_argument("--binding", type=Path, required=True)
    for cmd in (prepare, job, live, historical, schedule_parser):
        cmd.add_argument("--source", type=Path, required=True)
    for cmd in (prepare, job, historical, schedule_parser):
        cmd.add_argument("--policy", type=Path, required=True)
    job.add_argument("--sequence", required=True)
    job.add_argument("--cache", type=Path)
    job.add_argument("--capture-detector-input", action="store_true")
    job.add_argument("--allow-motion-baseline", action="store_true")
    union.add_argument("--shards", type=Path, required=True)
    union.add_argument("--dependencies", type=Path)
    union.add_argument("--kind", choices=("detection_cache", "tracks"), required=True)
    live.add_argument("--live", type=Path, required=True)
    live.add_argument("--live-sha256", required=True)
    historical.add_argument("--cache", type=Path, required=True)
    historical.add_argument("--pin", type=Path, required=True)
    historical.add_argument("--shards-dir", type=Path)
    schedule_parser.add_argument("--shards-dir", type=Path, required=True)
    schedule_parser.add_argument("--cache-dir", type=Path)
    schedule_parser.add_argument("--origin-sha256")
    args = parser.parse_args(argv)
    try:
        if args.command == "bind":
            require(not args.output.exists(), "The development binding must be new")
            write_json(args.output, scope(args.source, load_config(args.config), args.policy))
        else:
            binding = read_json(args.binding)
            if args.command == "sequence":
                print(sequence_job(args, binding))
            elif args.command == "merge":
                merge(args, binding)
            elif args.command == "extract-live":
                extract_live(args, binding)
            elif args.command == "verify-historical-640":
                historical_cache(args, binding)
            else:
                schedule(args, binding)
    except (KeyError, TypeError, OSError, ValueError, StopIteration) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
