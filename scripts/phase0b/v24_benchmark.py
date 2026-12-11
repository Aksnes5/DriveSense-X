"""Development-only fixed-cache B0/B1 runner built on the incremental Watchdog catalog."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from copy import deepcopy
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.cache_contract import detector_contract, read_cache_pin, validate_header
from drivesense.core import load_config, read_lines
from drivesense.datasets.common import file_name, json_line, read_json, write_json
from drivesense.datasets.partitions import load_policy
from drivesense.evaluation import evaluate_mot
from scripts.phase0b import v23_sequences as sequences, v24_reuse as reuse
from scripts.phase0b.prepare_v2_2_detector_first import official_evaluators
from scripts.phase0b.v22_evidence import strict_read
from scripts.phase0b.run_e08_synthesis import paired_sequence_bootstrap
from scripts.phase0b.run_phase0b import package_handoff
from scripts.phase0b.v23_diagnostics import match, read_pins, scoped_rows
from scripts.phase0b.v23_reuse import digest, verify_file
from scripts.phase0b.v23_sequences import require
from scripts.phase0b.watchdog import SingleInstanceLock


SCRIPT = "scripts/phase0b/v24_benchmark.py"
PLAN = reuse.ROOT / "review/v2_4_incremental_motion/B0_B1_EXECUTION_PLAN.json"
ARMS = ("b0", "b1")
HANDOFF_TASKS = ("b0-evaluate", "b1-evaluate", "recovery-audit", "scientific-screen")
HANDOFF_OUTPUTS = ("b0-evaluate-mot.json", "b1-evaluate-mot.json", "recovery-audit-audit.json",
                   "scientific-screen-screen.json")


def screen_job(request):
    jobs = [job for job in request["tasks"] if job["id"] == "scientific-screen"]
    require(len(jobs) == 1, "Handoff requires exactly one scientific screen declaration")
    return jobs[0]


def recovery_audit(predictions, gt, policy):
    rows = read_lines(predictions)
    next(rows)
    previous, counts = {}, Counter()
    by_sequence = {}
    for row, _, labels in scoped_rows(rows, gt, policy):
        seq = row["frame"]["sequence"]
        frame = row["frame"]["index"]
        local = by_sequence.setdefault(seq, Counter())
        pairs, ambiguity, alternates = match(labels, row["tracks"])
        current = {row["tracks"][right]["track_id"]: labels[left][0] for left, right in pairs
                   if left not in ambiguity and left not in alternates}
        for edge in row.get("geometry_recovery", ()):
            local["considered"] += 1
            local[f"decision/{edge['reason']}"] += 1
            if not edge["committed"]:
                continue
            tid = edge["track_id"]
            anchor = previous.get((seq, tid))
            raw, ambiguous_gt, alternatives_gt = match(labels, [{"bbox": edge["detection_box"],
                                                                 "class_id": edge["class_id"]}])
            raw_identity = labels[raw[0][0]][0] if raw else None
            if ambiguous_gt or alternatives_gt:
                outcome = "ambiguous"
            elif tid not in current or anchor is None or raw_identity is None or raw_identity != current[tid]:
                outcome = "unattributable"
            elif frame - anchor[1] <= 0:
                outcome = "ambiguous"
            else:
                outcome = "consistent" if anchor[0] == current[tid] else "wrong_identity"
            local["committed"] += 1
            local[outcome] += 1
        for tid, label in current.items():
            previous[seq, tid] = (label, frame)
    for local in by_sequence.values():
        counts.update(local)
    known = counts["consistent"] + counts["wrong_identity"]
    return {"counts": dict(counts), "by_sequence": by_sequence, "resolved": known,
            "wrong_recovery_rate": counts["wrong_identity"] / known if known else None,
            "attribution": "automatic same-class one-to-one GT at IoU >= 0.5; ambiguous or missing anchors are unresolved"}


def ground_truth_index(root, names):
    return {name: digest(root / f"{file_name(name, 'GT sequence')}.json") for name in names}


def check_ground_truth(root, index):
    expected = read_json(index)
    require(expected == ground_truth_index(root, expected), "Bound MOT annotation bytes changed")


def synthesize(a, b, audit, binding, protocol):
    names = set(binding["sequences"])
    for report in (a, b):
        require(set(report["per_sequence"]) == names
                and report["summary"]["schema"] == "drivesense-mot-summary-v2",
                "MOT output does not cover the registered population")
    require(a["annotation_sha256"] == b["annotation_sha256"] and a["evaluator"] == b["evaluator"],
            "Evaluation inputs differ")
    left, right = a["summary"], b["summary"]
    endpoints = ("HOTA_HUMAN", "HOTA_VEHICLE", "AssA_HUMAN", "FP_HUMAN", "FN_HUMAN", "IDSW_HUMAN")
    delta = {key: right[key] - left[key] for key in endpoints}
    boot = paired_sequence_bootstrap(a["per_sequence"], b["per_sequence"], expected_sequences=names,
                                     trackeval_aggregate_delta=delta["HOTA_HUMAN"], **protocol["bootstrap"])
    rules = protocol["screen"]
    counts = audit["counts"]
    commits = counts.get("committed", 0)
    enough = (boot["statistically_valid_for_gate"] and left["GT_Dets_HUMAN"] > 0
              and commits >= rules["min_commits"] and audit["resolved"] >= commits * rules["min_resolved_fraction"])
    checks = {
        "human_hota_positive": delta["HOTA_HUMAN"] > 0,
        "sequence_lower_bound_positive": boot.get("ci95_low") is not None and boot["ci95_low"] > 0,
        "human_fp_within_constraint": right["FP_HUMAN"] <= left["FP_HUMAN"] * (1 + rules["max_fp_increase"]),
        "human_fn_within_constraint": right["FN_HUMAN"] <= left["FN_HUMAN"] * (1 + rules["max_fn_increase"]),
        "human_idsw_within_constraint": right["IDSW_HUMAN"] <= left["IDSW_HUMAN"] * (1 + rules["max_idsw_increase"]),
        "vehicle_hota_within_constraint": delta["HOTA_VEHICLE"] >= -rules["max_vehicle_hota_drop"],
        "wrong_recovery_within_constraint": audit["wrong_recovery_rate"] is not None
            and audit["wrong_recovery_rate"] <= rules["max_wrong_recovery_rate"],
    }
    verdict = "INCONCLUSIVE" if not enough else ("SCIENTIFIC_PASS" if all(checks.values()) else "SCIENTIFIC_FAIL")
    return {"protocol": protocol["protocol"], "status": verdict, "official_delta": delta,
            "bootstrap": boot, "screen": checks, "sufficient_support": enough,
            "recovery": audit, "measurement_mode": "fixed_cache_replay"}


def build_request(args, protocol, binding, cache_index, prepared):
    """Generate stage commands from the registered controls and bound files."""
    data = read_json(args.base)
    data["device"] = "cpu"
    data["detector"]["weights"] = None
    require(data["tracker_kind"] == "adaptive" and data["tracker"]["association"] == "iou"
            and not data["tracker"].get("geometry_recovery") and not data.get("v2"), "Expected the frozen B0 control")
    configs = {}
    for arm in ARMS:
        this = deepcopy(data)
        if arm == "b1":
            this["tracker"]["geometry_recovery"] = True
        configs[arm] = prepared / f"{arm}.config.json"
        write_json(configs[arm], this)
    env, scope_path = (prepared / name for name in ("environment.json", "scope.json"))
    common = {"environment": reuse.source(env), "scope": reuse.source(scope_path)}
    tasks = []
    producers = read_json(args.producers) if getattr(args, "producers", None) else {}

    def job(tid, stage, command, inputs, outputs, *, deps=None, spec=None, parameters=None):
        producer = producers.get(tid, producers.get(stage, args.producer))
        require(re.fullmatch(r"[0-9a-f]{40}", producer) is not None, f"Invalid stage producer for {tid}")
        tasks.append({"id": tid, "stage": stage, "producer": producer,
                      "environment": common["environment"]["sha256"],
                      "scope": {"role": "development", "sha256": common["scope"]["sha256"]},
                      "command": [SCRIPT, *command], "inputs": {**common, **inputs},
                      "outputs": outputs, "dependencies": deps or {}, "resource": "cpu",
                      "acceptance_spec": spec, "parameters": parameters or {}})

    names = binding["sequence_order"]
    seq_outputs = ["tracks.jsonl", "tracks.jsonl.sequence.json", "tracks.runtime.json"]
    for arm in ARMS:
        for name in names:
            path = Path(cache_index[name]["path"])
            pin = path.with_suffix(".jsonl.pin.json")
            job(f"{arm}-{name}", "track",
                ["sequence", "--name", name, "--source", str(args.source), "--policy", "{in:policy}", "--scope",
                 "{in:scope}", "--config", "{in:config}", "--cache", "{in:cache}", "--cache-pin", "{in:pin}",
                 "--output", "{out:tracks.jsonl}", "--proof", "{out:tracks.jsonl.sequence.json}",
                 "--runtime", "{out:tracks.runtime.json}"],
                {"config": reuse.source(configs[arm]), "policy": reuse.source(args.policy),
                 "cache": cache_index[name], "pin": reuse.source(pin)}, seq_outputs, parameters={"arm": arm, "sequence": name})
        deps = {f"track-{i}": [f"{arm}-{name}", seq_outputs[0]] for i, name in enumerate(names)}
        proofs = {f"proof-{i}": [f"{arm}-{name}", seq_outputs[1]] for i, name in enumerate(names)}
        job(f"{arm}-merge", "track",
            ["merge", "--scope", "{in:scope}", "--config", "{in:config}", "--cache-index", "{in:cache-index}",
             "--tracks", *["{in:" + name + "}" for name in deps], "--proofs", *["{in:" + name + "}" for name in proofs],
             "--output", "{out:merged.jsonl}"],
            {"config": reuse.source(configs[arm]), "cache-index": reuse.source(prepared / "cache-index.json")},
            ["merged.jsonl"], deps={**deps, **proofs})
        evaluator_args = ["--trackeval-root", str(args.trackeval_root)]
        evaluator_inputs = {}
        if args.trackeval_archive:
            evaluator_args += ["--trackeval-archive", "{in:evaluator}"]
            evaluator_inputs["evaluator"] = reuse.source(args.trackeval_archive)
        job(f"{arm}-evaluate", "evaluate",
            ["evaluate", "--tracks", "{in:tracks}", "--gt", str(args.gt), "--gt-index", "{in:gt-index}",
             *evaluator_args, "--output", "{out:mot.json}"],
            {"gt-index": reuse.source(prepared / "gt-index.json"), **evaluator_inputs}, ["mot.json"],
            deps={"tracks": [f"{arm}-merge", "merged.jsonl"]}, parameters={"evaluator_commit": read_pins()["trackeval_commit"]})
    job("recovery-audit", "diagnostic",
        ["audit", "--tracks", "{in:tracks}", "--gt", str(args.gt), "--gt-index", "{in:gt-index}",
         "--policy", "{in:policy}", "--output", "{out:audit.json}"],
        {"gt-index": reuse.source(prepared / "gt-index.json"), "policy": reuse.source(args.policy)}, ["audit.json"],
        deps={"tracks": ["b1-merge", "merged.jsonl"]})
    job("scientific-screen", "statistics",
        ["screen", "--a", "{in:a}", "--b", "{in:b}", "--audit", "{in:audit}", "--scope", "{in:scope}",
         "--protocol", "{in:protocol}", "--output", "{out:screen.json}"],
        {"protocol": reuse.source(prepared / "protocol.json")}, ["screen.json"],
        deps={"a": ["b0-evaluate", "mot.json"], "b": ["b1-evaluate", "mot.json"], "audit": ["recovery-audit", "audit.json"]},
        spec={"validator": "v24_scientific"})
    return {"protocol": reuse.PROTOCOL, "tasks": tasks}


def verify_frozen_base(path):
    pins = read_pins()
    frozen = reuse.ROOT / pins["historical_base_config"]
    verify_file(frozen, pins["historical_base_config_sha256"])

    def contract(file):
        data = read_json(file)
        data.pop("device", None)
        data["detector"].pop("weights", None)
        return data

    require(contract(path) == contract(frozen), "B0 tracking and detector settings differ from the frozen control")


def prepare(args):
    if not args.cache_index or not args.cache_index_sha256:
        raise ValueError("Supply a trusted fixed-640 cache index after historical validation")
    verify_file(args.cache_index, args.cache_index_sha256)
    protocol = read_json(PLAN)
    cfg = load_config(args.base)
    binding = sequences.scope(args.source, cfg, args.policy)
    require(binding["policy_sha256"] == read_pins()["split_policy_sha256"]
            and len(binding["sequences"]) == 100
            and sum(v["frames"] for v in binding["sequences"].values()) == 20030,
            "Full production runner requires the frozen 100-sequence development scope")
    cache_index = read_json(args.cache_index)
    names = binding["sequence_order"]
    require(set(cache_index) == set(names), "Cache index must cover the exact development scope")
    contract = detector_contract(cfg, Namespace(source=args.source, source_kind="mot"))
    require(cfg.detector.resolution == 640 and cfg.detector.kind == "yolo" and cfg.precision == "fp32"
            and cfg.detector.confidence == .1 and cfg.detector.iou == .7 and cfg.detector.class_space == "coco",
            "Expected the frozen fixed-640 detector contract")
    for name in names:
        item = cache_index[name]
        path = Path(item["path"])
        verify_file(path, item["sha256"])
        verify_file(path.with_suffix(".jsonl.pin.json"), item["pin_sha256"])
        header = sequences.check_rows(path, binding, name, "detection_cache")
        actual, models = validate_header(header, read_cache_pin(path.with_suffix(".jsonl.pin.json"), path))
        require(actual == contract and models["detector"]["sha256"] == read_pins()["detector_weights_sha256"],
                f"Incompatible model/preprocessing for {name}")
    official_evaluators(args.trackeval_root, args.trackeval_archive, read_pins())
    inputs = {
        "environment.json": reuse.environment(), "scope.json": binding, "gt-index.json": ground_truth_index(args.gt, names),
        "cache-index.json": cache_index, "protocol.json": protocol,
    }
    prepared = args.run / "prepared" / reuse.hash_value({**inputs, "base_sha256": digest(args.base)})
    prepared.mkdir(parents=True, exist_ok=True)
    for name, value in inputs.items():
        if (prepared / name).exists() and read_json(prepared / name) != value:
            raise ValueError(f"Prepared evidence changed: {name}")
        write_json(prepared / name, value)
    request = build_request(args, protocol, binding, cache_index, prepared)
    write_json(args.run / "request.json", request)
    return request


def bind_historical(args):
    """After verifying the original private cache, project only development sequences."""
    require(args.historical_cache and args.historical_pin, "No trusted shard index or original historical cache/pin")
    binding = sequences.scope(args.source, load_config(args.base), args.policy)
    report = args.run / f"historical-640-{reuse.hash_value(binding)[:12]}.json"
    cache_dir = args.run / "historical-640-shards" if args.execute_cpu else None
    if report.exists():
        from tempfile import mkdtemp
        report = Path(mkdtemp(prefix="historical-audit-", dir=args.run)) / "historical-640.json"
    sequences.historical_cache(Namespace(cache=args.historical_cache, pin=args.historical_pin, policy=args.policy,
        config=args.base, source=args.source, output=report, shards_dir=cache_dir), binding)
    if not cache_dir:
        write_json(args.run / "reuse-dry-run.json", {
            "history": "verified within the bound development scope", "source": reuse.source(report),
            "gpu_tasks_required": 0, "estimated_gpu_hours": None,
            "conditional": "project cache shards and construct the exact CPU task list only after authorization",
        })
        return False
    index = {name: {**reuse.source(cache_dir / f"{name}.jsonl"),
                    "pin_sha256": digest(cache_dir / f"{name}.jsonl.pin.json")} for name in binding["sequence_order"]}
    args.cache_index = args.run / "verified-historical-cache-index.json"
    if args.cache_index.exists() and read_json(args.cache_index) != index:
        raise ValueError("Previously verified historical index changed")
    write_json(args.cache_index, index)
    args.cache_index_sha256 = digest(args.cache_index)
    return True


def task(args):
    action = args.command
    if action == "sequence":
        require(args.cache_pin == args.cache.with_suffix(".jsonl.pin.json")
                and args.proof == sequences.receipt_path(args.output)
                and args.runtime == args.output.with_suffix(".runtime.json"), "Unexpected shard sidecar binding")
        args.sequence, args.capture_detector_input = args.name, False
        return sequences.sequence_job(args, read_json(args.scope))
    if action == "merge":
        bound, index = read_json(args.scope), read_json(args.cache_index)
        names = bound["sequence_order"]
        require(args.proofs == [sequences.receipt_path(path) for path in args.tracks], "Shard proof paths differ")
        args.shards = args.output.parent / "shards.json"
        args.dependencies = args.output.parent / "dependencies.json"
        args.kind = "tracks"
        write_json(args.shards, {key: str(path) for key, path in zip(names, args.tracks, strict=True)})
        write_json(args.dependencies, {name: index[name]["sha256"] for name in names})
        return sequences.merge(args, bound)
    if action in ("evaluate", "audit"):
        check_ground_truth(args.gt, args.gt_index)
        if action == "evaluate":
            pins = read_pins()
            official_evaluators(args.trackeval_root, args.trackeval_archive, pins)
            report = evaluate_mot(Namespace(ground_truth=args.gt, predictions=args.tracks, output=args.output))
            write_json(args.output, {**report, "trackeval_source_commit": pins["trackeval_commit"]})
        else:
            write_json(args.output, recovery_audit(args.tracks, args.gt, load_policy(args.policy)))
        return check_ground_truth(args.gt, args.gt_index)
    write_json(args.output, synthesize(*(read_json(path) for path in
                                      (args.a, args.b, args.audit, args.scope, args.protocol))))


def handoff(result, run, dest):
    run, dest = run.resolve(), dest.resolve()
    require(not (run.is_relative_to(dest) or dest.is_relative_to(run)) and not dest.exists(),
            "Handoff destination must be disjoint and new")
    with TemporaryDirectory(prefix=".v24-handoff-", dir=run.parent) as folder:
        staging = Path(folder)
        required = {}

        def copy(relative, item):
            verify_file(item["path"], item["sha256"])
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item["path"], target)
            required[relative] = item["sha256"]

        for name in ("V2_4_RUN_SUMMARY.json", "request.json"):
            copy(name, reuse.source(run / name))
        screen = screen_job(read_json(run / "request.json"))
        for name in ("scope", "protocol"):
            copy(f"review-inputs/{name}.json", screen["inputs"][name])
        for tid in HANDOFF_TASKS:
            status = result["tasks"].get(tid) or {}
            for name, item in status.get("outputs", {}).items():
                copy(f"deliverables/{tid}-{file_name(name, 'handoff output')}", item)
        for tid, status in result["tasks"].items():
            if "original_receipt" in status:
                copy(f"receipts/{file_name(tid, 'task')}.json", status["original_receipt"])
        for attempt in sorted(run.glob("wave-*")):
            if attempt.is_symlink():
                continue
            watchdog = attempt / "watchdog"
            state = watchdog / "watchdog_state.json"
            if state.is_file():
                copy(f"watchdog/{attempt.name}.json", reuse.source(state))
            for diagnostic in sorted((watchdog / "failure_diagnostics").glob("*.failure.json")):
                if diagnostic.is_file() and not diagnostic.is_symlink():
                    copy(f"watchdog/{attempt.name}/failures/{diagnostic.name}", reuse.source(diagnostic))
        return package_handoff(staging, dest, required_files=tuple(required),
                               required_file_sha256=required, replace_existing=False)


def verify_handoff(root, expected_manifest_sha256=None):
    root = root.resolve()
    manifest_path = root / "HANDOFF_MANIFEST.json"
    if expected_manifest_sha256 is not None:
        verify_file(manifest_path, expected_manifest_sha256)
    manifest = strict_read(manifest_path)
    files = manifest["files"]
    require(manifest["protocol"] == "drivesense-v2_1-phase0b-handoff-v2"
            and manifest["file_count"] == len(files), "Handoff manifest protocol or count differs")

    def member(name):
        require(name in files, f"Required evidence is absent from manifest: {name}")
        return strict_read(root / name)

    for name, item in files.items():
        path = (root / name).resolve(strict=True)
        require(path.is_relative_to(root) and path.is_file() and path.stat().st_size == item["bytes"],
                f"Invalid handoff member: {name}")
        verify_file(path, item["sha256"])
    summary = member("V2_4_RUN_SUMMARY.json")
    request = member("request.json")
    require(request["protocol"] == reuse.PROTOCOL, "Handoff request protocol differs")
    screen = screen_job(request)
    jobs = {job["id"]: job for job in request["tasks"]}
    tasks = summary["tasks"]
    require(len(jobs) == len(request["tasks"]) and jobs.keys() == tasks.keys(), "Handoff summary task set differs")
    for name in ("scope", "protocol"):
        relative = f"review-inputs/{name}.json"
        require(files[relative]["sha256"] == screen["inputs"][name]["sha256"], "Screen input binding differs")
    for tid, status in tasks.items():
        if status["action"] == "REUSE":
            relative = f"receipts/{file_name(tid, 'task')}.json"
            receipt = member(relative)
            job = jobs[tid]
            inputs = {item["sha256"] for item in job["inputs"].values()}
            inputs.update(tasks[dep]["outputs"][name]["sha256"] for dep, name in job["dependencies"].values())
            require(files[relative]["sha256"] == status["original_receipt"]["sha256"]
                    and receipt["task_id"] == tid and receipt["exit_code"] == 0
                    and receipt["producer_git_sha"] == job["producer"]
                    and inputs <= set(receipt["input_digests"].values())
                    and receipt["acceptance_verdict"]["engineering_ok"]
                    and receipt["acceptance_verdict"]["scientific_status"] == status["scientific_status"]
                    and Counter(item["sha256"] for item in status["outputs"].values())
                    == Counter(receipt["output_digests"].values()), f"Receipt differs from declared stage: {tid}")
    status = summary["scientific_status"]
    replayed = False
    for tid, name in zip(HANDOFF_TASKS, HANDOFF_OUTPUTS, strict=True):
        stage = tasks[tid]
        path = f"deliverables/{name}"
        if stage["action"] == "REUSE":
            artifact, = stage["outputs"].values()
            require(files[path]["sha256"] == artifact["sha256"], f"Stage output differs: {tid}")
        else:
            require(path not in files, f"Unaccepted stage output was packaged: {tid}")
    if tasks["scientific-screen"]["action"] == "REUSE":
        a, b, audit, verdict = (member(f"deliverables/{name}") for name in HANDOFF_OUTPUTS)
        recomputed = synthesize(a, b, audit, member("review-inputs/scope.json"), member("review-inputs/protocol.json"))
        require(recomputed == verdict and recomputed["status"] == status, "Offline scientific verdict differs")
        replayed = True
    else:
        require(status == "INCONCLUSIVE", "Partial handoff must report INCONCLUSIVE")
    return {"manifest_sha256": digest(manifest_path), "verified_files": len(files),
            "scientific_status": status, "screen_recomputed": replayed}


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run, seq, merge, evaluation, audit, screen = (commands.add_parser(name) for name in
        ("run", "sequence", "merge", "evaluate", "audit", "screen"))
    for name in ("source", "policy", "base", "gt", "trackeval-root", "registry", "run"):
        run.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    for name in ("trackeval-archive", "handoff", "cache-index", "historical-cache", "historical-pin", "producers"):
        run.add_argument("--" + name, type=lambda s: Path(s).resolve())
    run.add_argument("--producer", required=True)
    run.add_argument("--cache-index-sha256")
    run.add_argument("--execute-cpu", action="store_true")
    seq.add_argument("--name", required=True)
    for command, fields in ((seq, "source policy scope config cache cache-pin proof runtime"),
                            (merge, "scope config cache-index"), (evaluation, "gt gt-index tracks trackeval-root"),
                            (audit, "gt gt-index tracks policy"), (screen, "a b audit scope protocol")):
        for name in fields.split():
            command.add_argument("--" + name, type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--trackeval-archive", type=Path)
    for flag in ("tracks", "proofs"):
        merge.add_argument("--" + flag, nargs="+", type=Path, required=True)
    verify = commands.add_parser("verify-handoff")
    verify.add_argument("--handoff", type=Path, required=True)
    verify.add_argument("--expected-manifest-sha256")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify-handoff":
            print(json_line(verify_handoff(args.handoff, args.expected_manifest_sha256)))
            return 0
        if args.command != "run":
            task(args)
            return 0
        require(args.producer == reuse.clean_producer(), "Use the approved V2.4 producer checkout")
        verify_frozen_base(args.base)
        require(not (args.registry.is_relative_to(args.run) or args.run.is_relative_to(args.registry)),
                "Keep the private catalog/key and the run/handoff separate")
        with SingleInstanceLock(args.run):
            if not args.cache_index and not bind_historical(args):
                return 0
            request = prepare(args)
            registry = reuse.Registry(args.registry)
            initial = reuse.wave(request, registry.read())
            write_json(args.run / "reuse-dry-run.json", {"tasks": initial, "gpu_tasks_required": 0, "estimated_gpu_hours": None})
            if not args.execute_cpu:
                return 0
            result = reuse.execute(request, registry, args.run, watchdog_options={"device": "cpu"})
            status = result["tasks"]["scientific-screen"].get("scientific_status", "INCONCLUSIVE")
            write_json(args.run / "V2_4_RUN_SUMMARY.json", {**result, "scientific_status": status, "gpu_tasks_executed": 0})
            if args.handoff:
                handoff(result, args.run, args.handoff)
            return int(bool(result["failed_this_session"]) or result["tasks"]["scientific-screen"]["action"] != "REUSE")
    except (ValueError, KeyError, OSError, TypeError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
