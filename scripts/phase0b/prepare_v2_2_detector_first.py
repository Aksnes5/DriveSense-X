#!/usr/bin/env python3
"""Bind or summarize the two V2.2 development-only arms with the existing Watchdog."""

from argparse import ArgumentParser, Namespace
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.core import array_sha256, load_config
from drivesense.datasets.acquisition import IMAGE_SUFFIXES
from drivesense.datasets.bdd100k import frames
from drivesense.datasets.common import digest_file, file_name, json_line, read_json, write_json
from drivesense.datasets.partitions import load_policy, verified_membership
from drivesense.experiments import resolve
from drivesense.gates import require_tracking_inputs
from drivesense.runtime import frame_signature, ready_frames
from scripts.phase0b.audit_matrix_and_cli import run_full_audit
from scripts.phase0b.watchdog import compute_code_sha256, compute_task_fingerprint, verify_task_receipt


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "review/v2_2_detector_first/V2_2_MINIMAL_EXPERIMENT_PLAN.json"
PROTOCOL = "drivesense-v2.2-detector-first-development-v1"
ARMS = ("a0-yolo11n-640-iou", "a1-yolo11n-960-iou")


def file_sha(path):
    return digest_file(path)["sha256"]


def require_sha(path, expected):
    if not path.is_file() or file_sha(path) != expected:
        raise ValueError(f"Missing or mismatched pinned input: {path}")


def clean_checkout(path, sha):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

    if not re.fullmatch(r"[0-9a-f]{40}", sha) or git("rev-parse", "HEAD") != sha or git(
        "status", "--porcelain", "--untracked-files=normal"
    ):
        raise ValueError(f"Expected the approved clean checkout {sha}: {path}")


def official_evaluators(trackeval_root, archive, pins):
    if archive is None:
        clean_checkout(trackeval_root, pins["trackeval_commit"])
    else:
        require_sha(archive, pins["trackeval_archive_sha256"])
        prefix = f"TrackEval-{pins['trackeval_commit']}/trackeval/"
        with ZipFile(archive) as source:
            expected = {info.filename.removeprefix(prefix): sha256(source.read(info)).hexdigest()
                        for info in source.infolist() if info.filename.startswith(prefix) and not info.is_dir()}
        installed = {p.relative_to(trackeval_root / "trackeval").as_posix(): file_sha(p)
                     for p in (trackeval_root / "trackeval").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
        if not expected or expected != installed:
            raise ValueError("The imported TrackEval program differs from the locked source archive")
    spec = find_spec("trackeval")
    if spec is None or not spec.origin or not Path(spec.origin).resolve().is_relative_to(trackeval_root):
        raise ValueError("Use PYTHONPATH to select the pinned TrackEval checkout in this Python environment")
    if find_spec("pycocotools") is None:
        raise ValueError("Official DET AP requires pycocotools in the current Python environment")
    return str(Path(spec.origin).resolve())


def image_digest(rows, blocked):
    digest = sha256()
    for name, path in sorted(rows):
        original = path.resolve(strict=True)
        if blocked.intersection((original, *original.parents)):
            raise ValueError(f"Image path resolves within the sealed scope: {name}")
        digest.update((json_line([name, file_sha(path)]) + "\n").encode())
    return digest.hexdigest()


def decoded_images(source, kind, cfg, selected=None):
    digest = sha256()
    stream = ready_frames(Namespace(source=source, source_kind=kind), cfg, selected)
    counts = {}
    try:
        for item in stream:
            frame = item.frame
            digest.update(json_line([frame_signature(frame), array_sha256(frame.image)]).encode())
            counts[frame.sequence] = counts.get(frame.sequence, 0) + 1
    finally:
        stream.close()
    return {"frames_sha256": digest.hexdigest(), "counts": counts}


def source_assets(args, plan):
    pins, scope = plan["pins"], plan["scope"]
    require_sha(args.weights, pins["detector_weights_sha256"])
    require_sha(args.split_policy, pins["split_policy_sha256"])
    if args.weights.suffix.lower() != ".pt":
        raise ValueError("The two arms require the pinned YOLO11n .pt weights")

    if args.mot_images.name != "val" or args.mot_images.parent.name != "track":
        raise ValueError("Use the official BDD MOT images/track/val root")
    policy = load_policy(args.split_policy)
    verified_membership(args.mot_images, policy, "val")
    development = sorted(policy["development"])
    blocked = {(args.mot_images / name).resolve() for name in policy["final"]}
    if len(development) != scope["mot_sequences"]:
        raise ValueError("The installed development sequence count differs from the preregistration")

    mot_rows, labels = [], {}
    for name in development:
        directory = args.mot_images / name
        gt = args.mot_gt / f"{name}.json"
        if gt.resolve().name != f"{name}.json":
            raise ValueError(f"MOT annotation redirects to a different sequence: {name}")
        labels[gt.name] = file_sha(gt)
        images = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        if not images:
            raise ValueError(f"No development images for {name}")
        mot_rows.extend((f"{name}/{image.name}", image) for image in images)
    if len(mot_rows) != scope["mot_frames"]:
        raise ValueError("The development image count differs from the preregistration")

    det_gt = args.det_subset / "det_val_dev_only.json"
    det_images = args.det_subset / "images"
    require_sha(det_gt, pins["det_development_annotations_sha256"])
    det_names = set()
    for row in frames(det_gt):
        name = file_name(row["name"], "DET keyframe")
        video = row.get("videoName") or Path(name).stem
        if video not in policy["development"] or Path(name).stem in policy["final"] or name in det_names:
            raise ValueError("DET annotations contain an unidentified, non-development or duplicate image")
        det_names.add(name)
    files = {path.name for path in det_images.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES}
    if files != det_names or len(files) != scope["det_keyframes"]:
        raise ValueError("DET source must contain exactly the pinned development keyframes")
    return {
        "evaluation_role": "development", "sequences": development,
        "det_keyframes": sorted(files),
        "prepared_only": True, "git_sha": args.expected_code_sha, "code_sha256": compute_code_sha256(ROOT),
        "pins": pins,
        "mot_development_images_sha256": image_digest(mot_rows, blocked),
        "mot_development_annotations_sha256": labels,
        "det_development_images_sha256": image_digest([(n, det_images / n) for n in files], blocked),
        "det_development_annotations_sha256": file_sha(det_gt),
        "inputs": {name: str(vars(args)[name]) if vars(args)[name] is not None else None for name in (
            "weights", "split_policy", "mot_images", "mot_gt", "det_subset", "trackeval_root", "trackeval_archive"
        )},
    }


def build_dag(args, config, assets, *, rehearsal=False):
    root = args.output_dir
    policy, bound = str(args.split_policy), root / "resolved_assets.json"
    common = [bound, config / "research-plan.json", args.weights, args.split_policy]
    tasks = []

    def add(task_id, argv, outputs, evidence, *, needs=(), terminal=(), gpu=False, validator=None):
        tasks.append({
            "id": task_id, "stage": "V22", "argv": list(map(str, argv)),
            "resource": "gpu" if gpu and not rehearsal else "cpu", "exclusive_gpu": gpu and not rehearsal,
            "min_free_mib": 4096 if gpu else 0, "needs": list(needs), "all_terminal_needs": list(terminal),
            "input_files": list(map(str, [*common, *evidence])), "expected_outputs": list(map(str, outputs)),
            "acceptance_spec": validator or {"validator": "default"},
        })

    for arm in ARMS:
        mot = root / "arms" / arm
        matrix, base = config / "matrix.json", config / "mot.base.json"
        add(f"{arm}-mot", [
            "-m", "drivesense", "run-experiments", "--matrix", matrix, "--config", base, "--case", arm,
            "--source", args.mot_images, "--source-kind", "mot", "--ground-truth", args.mot_gt,
            "--split-policy", policy, "--evaluation-role", "development", "--capture-detector-input", "--output", mot,
        ], [mot / "results.json", mot / f"{arm}.mot.json", mot / f"{arm}.events.json", mot / f"{arm}.tracks.jsonl",
            mot / f"{arm}.tracks.runtime.json", mot / f"{arm}.config.json"],
            [matrix, base, config / f"{arm}.mot.json",
             *[args.mot_gt / label for label in assets["mot_development_annotations_sha256"]]],
            gpu=True, validator={"validator": "tracking_arm", "arm_id": arm, "require_zero_appearance": True,
                                 "v22_root": str(root)})
        cache = root / "det" / f"{arm}.jsonl"
        pin = cache.with_suffix(".jsonl.pin.json")
        det_cfg = config / f"{arm}.det.json"
        ann = args.det_subset / "det_val_dev_only.json"
        add(f"{arm}-det-cache", [
            "-m", "drivesense", "cache-detections", "--config", det_cfg, "--source", args.det_subset / "images",
            "--source-kind", "sequence", "--capture-detector-input", "--output", cache,
        ], [cache, pin], [det_cfg, ann], gpu=True,
            validator={"validator": "e07_det", "det_stage": "cache", "v22_root": str(root), "arm_id": arm})
        for kind, classes in (("ap", []), ("pedestrian-ap", ["--classes", "pedestrian"])):
            report = root / "det" / f"{arm}.{kind}.json"
            add(f"{arm}-det-{kind}", [
                "-m", "drivesense.v2.det_eval", "--ground-truth", ann, "--predictions", cache, "--cache-pin", pin,
                "--split-policy", policy, "--operating-iou", "0.50", "--operating-conf", "0.45",
                "--require-exact-scope", *classes, "--output", report,
            ], [report], [ann, cache, pin], needs=[f"{arm}-det-cache"],
                validator={"validator": "e07_det", "det_stage": "ap", "v22_root": str(root), "arm_id": arm,
                           "pedestrian_only": bool(classes)})
    add("V22_development_summary", [Path(__file__).resolve(), "summarize", "--output-dir", root],
        [root / "V2_2_DEVELOPMENT_SUMMARY.json"], [], terminal=[task["id"] for task in tasks],
        validator={"validator": "v22_summary"})
    return {"protocol": PROTOCOL, "allowed_evaluation_role": "development", "locked_roles": ["final"], "tasks": tasks}


def bind(args, *, plan_override=None, rehearsal=False, parent_sha=None):
    out = args.output_dir
    if out.exists() != args.check:
        raise ValueError("Choose a fresh output directory or use --check for an existing binding")
    plan = plan_override if plan_override is not None else read_json(PLAN)
    if plan["research_protocol"] != PROTOCOL or tuple(plan["cases"]) != ARMS or plan["execution_authorized"] is not False:
        raise ValueError("Unknown detector-first preregistration")
    if not (rehearsal and args.device == "cpu") and not re.fullmatch(r"cuda:\d+", args.device):
        raise ValueError("Bind the explicitly selected CUDA device")
    clean_checkout(ROOT, args.expected_code_sha)
    assets = source_assets(args, plan)
    assets["trackeval_module"] = official_evaluators(args.trackeval_root, args.trackeval_archive, plan["pins"])
    assets["cohort"] = "synthetic_rehearsal" if rehearsal else ("smoke" if parent_sha else "formal")
    if parent_sha:
        assets["formal_binding_sha256"] = parent_sha
    source = ROOT / plan["pins"]["historical_base_config"]
    require_sha(source, plan["pins"]["historical_base_config_sha256"])
    base = read_json(source)
    base["detector"]["weights"], base["device"] = str(args.weights), args.device
    config = out / "configs"
    payloads = {
        "configs/research-plan.json": plan,
        "configs/mot.base.json": base,
        "configs/matrix.json": {k: plan[k] for k in ("version", "cases", "strict_ab_pairs")},
        "dag.json": build_dag(args, config, assets, rehearsal=rehearsal),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".v22-bind-", dir=out.parent) as tmp:
        stage = Path(tmp) / "binding"
        for name, payload in payloads.items():
            write_json(stage / name, payload)
        mot_cfg = load_config(stage / "configs/mot.base.json")
        assets["decoded_mot"] = decoded_images(args.mot_images, "mot", mot_cfg, set(assets["sequences"]))
        assets["decoded_det"] = decoded_images(args.det_subset / "images", "sequence", mot_cfg)
        if (sum(assets["decoded_mot"]["counts"].values()) != plan["scope"]["mot_frames"]
                or sum(assets["decoded_det"]["counts"].values()) != plan["scope"]["det_keyframes"]):
            raise ValueError("Decoded frame counts differ from the bound scope")
        for row in resolve(stage / "configs/matrix.json", stage / "configs/mot.base.json", None):
            cfg = deepcopy(row["config"])
            mot_name = f"configs/{row['case']}.mot.json"
            write_json(stage / mot_name, cfg)
            payloads[mot_name] = deepcopy(cfg)
            cfg["detector"]["confidence"] = plan["evaluation"]["det_candidate_confidence"]
            name = f"configs/{row['case']}.det.json"
            write_json(stage / name, cfg)
            require_tracking_inputs(load_config(stage / name))
            payloads[name] = cfg
        audit = run_full_audit(stage / "configs/matrix.json", stage / "configs/mot.base.json", stage / "dag.json")
        pairs = audit["strict_ab_audit"]["pairs"]
        if not audit["passed"] or len(pairs) != 1 or pairs[0]["actual_diff_keys"] != ["detector.resolution"]:
            raise ValueError("Real CLI or single-factor A/B validation failed")
        audit_name = "audits/preflight_cli_and_ab_audit.json"
        write_json(stage / audit_name, audit)
        payloads[audit_name] = audit
        assets["generated_files_sha256"] = {name: file_sha(stage / name) for name in payloads}
        assets["research_plan_sha256"] = assets["generated_files_sha256"]["configs/research-plan.json"]
        write_json(stage / "resolved_assets.json", assets)
        payloads["resolved_assets.json"] = assets
        if args.check:
            for name in payloads:
                if not (out / name).is_file() or (out / name).read_bytes() != (stage / name).read_bytes():
                    raise ValueError(f"Prepared input or binding changed: {name}; prepare a fresh run")
        else:
            stage.rename(out)
    return {"prepared_only": True, "dag": str(out / "dag.json"), "configured_arms": len(ARMS)}


def load_binding(root):
    assets = read_json(root / "resolved_assets.json")
    code = compute_code_sha256(ROOT)
    if (assets["code_sha256"] != code
            or any(file_sha(root / name) != expected for name, expected in assets["generated_files_sha256"].items())):
        raise ValueError("Generated binding files or runtime code differ from preparation")
    return assets, read_json(root / "configs/research-plan.json"), read_json(root / "dag.json")


def summary_source_check(assets, plan):
    inputs = {key: Path(value) if value is not None else None for key, value in assets["inputs"].items()}
    live = source_assets(Namespace(expected_code_sha=assets["git_sha"], **inputs), plan)
    for key, value in live.items():
        if assets[key] != value:
            raise ValueError(f"Bound input changed after preparation: {key}")
    if official_evaluators(inputs["trackeval_root"], inputs["trackeval_archive"], plan["pins"]) != assets["trackeval_module"]:
        raise ValueError("TrackEval installation changed after preparation")


def summarize(root):
    from scripts.phase0b.v22_evidence import inspect_ap, inspect_cache, inspect_mot, screen_pair, strict_read

    report = {"protocol": PROTOCOL, "status": "INCONCLUSIVE", "arms": {}, "unavailable": {}}
    try:
        assets, plan, dag = load_binding(root)
        report.update(scope=assets["cohort"], scientific_screen=plan["evaluation"]["screen"],
                      source_binding_sha256=file_sha(root / "resolved_assets.json"))
        summary_source_check(assets, plan)
        cases = {case["case"]: case["config"] for case in resolve(
            root / "configs/matrix.json", root / "configs/mot.base.json", None,
        )}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report["unavailable"]["binding"] = str(exc)
        write_json(root / "V2_2_DEVELOPMENT_SUMMARY.json", report)
        return report

    receipts = root / "watchdog/receipts"
    code = assets["code_sha256"]
    fingerprints, accepted, failures = {}, {}, {}
    for task in dag["tasks"]:
        tid = task["id"]
        if tid == "V22_development_summary":
            continue
        fingerprints[tid] = compute_task_fingerprint(task, code_sha256=code, upstream_fps=fingerprints, receipts_dir=receipts)
        try:
            if any(dep not in accepted for dep in task["needs"]):
                raise ValueError("An upstream receipt was rejected")
            receipt = strict_read(receipts / f"{tid}.receipt.json")
            ok, reason = verify_task_receipt(task, receipt, fingerprints[tid], code)
            if not ok:
                raise ValueError(reason)
            accepted[tid] = task
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            failures[tid] = str(exc)
    report["unavailable"].update(failures)
    mot_per_sequence = []
    for arm in ARMS:
        ids = [f"{arm}-{key}" for key in ("mot", "det-cache", "det-ap", "det-pedestrian-ap")]
        if any(tid not in accepted for tid in ids):
            continue
        try:
            mot_task, cache_task, ap_task, pedestrian_task = (accepted[tid] for tid in ids)
            if read_json(Path(mot_task["expected_outputs"][-1])) != cases[arm]:
                raise ValueError("Execution config differs from the registered case")
            mot, runtime, mot_sample, events = inspect_mot(mot_task, assets)
            det_sample = inspect_cache(cache_task, assets)
            ap, pedestrian = (inspect_ap(task, assets) for task in (ap_task, pedestrian_task))
            eval_spec = plan["evaluation"]
            report["arms"][arm] = {
                "source_frames_sha256": runtime["source_contract"]["frames_sha256"],
                "official_mot": {key: mot["summary"][key] for key in [
                    "HOTA_HUMAN", "GT_Dets_HUMAN", "HOTA_BIKE", "HOTA_CLASS_MACRO", "TP_HUMAN",
                    *eval_spec["mot_diagnostics"],
                ]},
                "det_overall": ap["overall"], "det_per_class": ap["per_class"],
                "unsupported_classes": ap["unsupported_classes"], "operating_point": ap["operating_point"],
                "official_pedestrian_ap50": pedestrian["pycocotools_cross_check"]["pycocotools_official"]["AP50"],
                "mot_input_sample": mot_sample, "det_input_sample": det_sample,
                "events": {key: value for key, value in events.items() if key != "output"},
                "resources": {
                    "offline_live_wall_ms": runtime["ready_to_result_latency"],
                    "cuda_synchronized_detector_wall_ms": runtime["detector_batch_latency"] if mot_sample["device"] != "cpu" else None,
                    "detector_batch_wall_ms": runtime["detector_batch_latency"],
                    "detector_cold_load_latency": runtime["detector_cold_load_latency"],
                    "gpu_kernel_only_ms": None, "paced_e2e_deadline_latency": None,
                    "peak_torch_vram_mb": runtime["peak_torch_vram_mb"], "encoded_crops": runtime["encoded_crops"],
                    "feature_extraction_calls": runtime["feature_extraction_calls"],
                },
                "mot_json_sha256": file_sha(Path(mot_task["expected_outputs"][1])),
            }
            mot_per_sequence.append(mot["per_sequence"])
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, StopIteration) as exc:
            report["unavailable"][arm] = str(exc)
    if not report["unavailable"] and len(report["arms"]) == len(ARMS):
        pair = [report["arms"][arm] for arm in ARMS]
        if any(pair[0][sample]["source_to_bdd_class_indices"] != pair[1][sample]["source_to_bdd_class_indices"]
               for sample in ("mot_input_sample", "det_input_sample")):
            report["unavailable"]["pair"] = "The executed detector class mappings differ"
        elif any(pair[0]["det_per_class"][cls]["all"]["gt_count"] != pair[1]["det_per_class"][cls]["all"]["gt_count"]
                 for cls in pair[0]["det_per_class"]):
            report["unavailable"]["pair"] = "DET ground-truth denominators differ"
        elif assets["cohort"] == "smoke":
            report["smoke_evidence_complete"] = True
        else:
            report.update(screen_pair(pair, mot_per_sequence, assets["sequences"], plan["evaluation"]))
    write_json(root / "V2_2_DEVELOPMENT_SUMMARY.json", report)
    return report


def build_parser():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("bind", help="Static and CPU-only preparation; starts no jobs")
    for flag in ("weights", "split-policy", "mot-images", "mot-gt", "det-subset", "trackeval-root"):
        prepare.add_argument(f"--{flag}", required=True, type=lambda s: Path(s).resolve())
    prepare.add_argument("--expected-code-sha", required=True)
    prepare.add_argument("--trackeval-archive", type=lambda s: Path(s).resolve(),
                         help="Locked local ZIP for the existing unpacked TrackEval source")
    prepare.add_argument("--device", default="cuda:0")
    prepare.add_argument("--check", action="store_true")
    commands.add_parser("summarize")
    package = commands.add_parser("package")
    package.add_argument("--handoff-dir", required=True, type=lambda s: Path(s).resolve())
    smoke = commands.add_parser("prepare-smoke")
    smoke.add_argument("--formal-dir", required=True, type=lambda s: Path(s).resolve())
    worker = commands.add_parser("worker")
    worker.add_argument("--smoke-dir", type=lambda s: Path(s).resolve())
    worker.add_argument("--handoff-dir", required=True, type=lambda s: Path(s).resolve())
    worker.add_argument("--retry-failed", action="store_true")
    for command in (smoke, worker):
        command.add_argument("--expected-code-sha", required=True)
    for command in tuple(commands.choices.values()):
        command.add_argument("--output-dir", required=True, type=lambda s: Path(s).resolve())
    verify = commands.add_parser("verify-package")
    verify.add_argument("--handoff-dir", required=True, type=lambda s: Path(s).resolve())
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "bind":
            result = bind(args)
        elif args.command == "summarize":
            result = summarize(args.output_dir)
        else:
            from scripts.phase0b import v22_server

            if args.command == "verify-package":
                result = v22_server.verify_package(args.handoff_dir)
            elif args.command == "package":
                result = v22_server.package(args.output_dir, args.handoff_dir)
            elif args.command == "prepare-smoke":
                result = v22_server.prepare_smoke(args.formal_dir, args.output_dir, args.expected_code_sha)
            else:
                return v22_server.run_worker(args.output_dir, args.handoff_dir, args.expected_code_sha,
                                             smoke=args.smoke_dir, retry_failed=args.retry_failed)
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json_line(result))


if __name__ == "__main__":
    raise SystemExit(main())
