#!/usr/bin/env python3
"""Bind or summarize the two V2.2 development-only arms with the existing Watchdog."""

from argparse import ArgumentParser, Namespace
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from math import isfinite
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.cache_contract import detector_contract
from drivesense.core import load_config
from drivesense.datasets.acquisition import IMAGE_SUFFIXES
from drivesense.datasets.bdd100k import frames
from drivesense.datasets.common import digest_file, file_name, json_line, read_json, write_json
from drivesense.datasets.partitions import load_policy, verified_membership
from drivesense.experiments import resolve
from drivesense.gates import require_tracking_inputs
from scripts.phase0b.audit_matrix_and_cli import run_full_audit
from scripts.phase0b.run_e08_synthesis import paired_sequence_bootstrap
from scripts.phase0b.run_phase0b import package_handoff
from scripts.phase0b.watchdog import compute_code_sha256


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


def bind_assets(args, plan):
    pins, scope = plan["pins"], plan["scope"]
    clean_checkout(ROOT, args.expected_code_sha)
    evaluator = official_evaluators(args.trackeval_root, args.trackeval_archive, pins)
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
        "prepared_only": True, "git_sha": args.expected_code_sha, "code_sha256": compute_code_sha256(ROOT),
        "research_plan_sha256": file_sha(PLAN), "pins": pins, "trackeval_module": evaluator,
        "mot_development_images_sha256": image_digest(mot_rows, blocked),
        "mot_development_annotations_sha256": labels,
        "det_development_images_sha256": image_digest([(n, det_images / n) for n in files], blocked),
        "det_development_annotations_sha256": file_sha(det_gt),
        "inputs": {name: str(vars(args)[name]) if vars(args)[name] is not None else None for name in (
            "weights", "split_policy", "mot_images", "mot_gt", "det_subset", "trackeval_root", "trackeval_archive"
        )},
    }


def build_dag(args, config, assets):
    root = args.output_dir
    policy, bound = str(args.split_policy), root / "resolved_assets.json"
    common = [bound, args.weights, args.split_policy]
    tasks = []

    def add(task_id, argv, outputs, evidence, *, needs=(), terminal=(), gpu=False, validator=None):
        tasks.append({
            "id": task_id, "stage": "V22", "argv": list(map(str, argv)),
            "resource": "gpu" if gpu else "cpu", "exclusive_gpu": gpu,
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
            "--split-policy", policy, "--evaluation-role", "development", "--output", mot,
        ], [mot / "results.json", mot / f"{arm}.mot.json", mot / f"{arm}.events.json", mot / f"{arm}.tracks.jsonl",
            mot / f"{arm}.tracks.runtime.json"],
            [matrix, base, *[args.mot_gt / label for label in assets["mot_development_annotations_sha256"]]],
            gpu=True, validator={"validator": "tracking_arm", "arm_id": arm, "require_zero_appearance": True})
        cache = root / "det" / f"{arm}.jsonl"
        pin = cache.with_suffix(".jsonl.pin.json")
        det_cfg = config / f"{arm}.det.json"
        ann = args.det_subset / "det_val_dev_only.json"
        add(f"{arm}-det-cache", [
            "-m", "drivesense", "cache-detections", "--config", det_cfg, "--source", args.det_subset / "images",
            "--source-kind", "sequence", "--output", cache,
        ], [cache, pin], [det_cfg, ann], gpu=True, validator={"validator": "e07_det", "det_stage": "cache"})
        for kind, classes in (("ap", []), ("pedestrian-ap", ["--classes", "pedestrian"])):
            report = root / "det" / f"{arm}.{kind}.json"
            add(f"{arm}-det-{kind}", [
                "-m", "drivesense.v2.det_eval", "--ground-truth", ann, "--predictions", cache, "--cache-pin", pin,
                "--split-policy", policy, "--operating-iou", "0.50", "--operating-conf", "0.45",
                *classes, "--output", report,
            ], [report], [ann], needs=[f"{arm}-det-cache"], validator={"validator": "e07_det", "det_stage": "ap"})
    add("V22_development_summary", [Path(__file__).resolve(), "summarize", "--output-dir", root],
        [root / "V2_2_DEVELOPMENT_SUMMARY.json"], [PLAN], terminal=[task["id"] for task in tasks])
    return {"protocol": PROTOCOL, "allowed_evaluation_role": "development", "locked_roles": ["final"], "tasks": tasks}


def bind(args):
    out = args.output_dir
    if out.exists() != args.check:
        raise ValueError("Choose a fresh output directory or use --check for an existing binding")
    plan = read_json(PLAN)
    if plan["research_protocol"] != PROTOCOL or tuple(plan["cases"]) != ARMS or plan["execution_authorized"] is not False:
        raise ValueError("Unknown detector-first preregistration")
    if not re.fullmatch(r"cuda:\d+", args.device):
        raise ValueError("Bind the explicitly selected CUDA device")
    assets = bind_assets(args, plan)
    source = ROOT / plan["pins"]["historical_base_config"]
    require_sha(source, plan["pins"]["historical_base_config_sha256"])
    base = read_json(source)
    base["detector"]["weights"], base["device"] = str(args.weights), args.device
    config = out / "configs"
    payloads = {
        "resolved_assets.json": assets,
        "configs/mot.base.json": base,
        "configs/matrix.json": {k: plan[k] for k in ("version", "cases", "strict_ab_pairs")},
        "dag.json": build_dag(args, config, assets),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".v22-bind-", dir=out.parent) as tmp:
        stage = Path(tmp) / "binding"
        for name, payload in payloads.items():
            write_json(stage / name, payload)
        for row in resolve(stage / "configs/matrix.json", stage / "configs/mot.base.json", None):
            cfg = deepcopy(row["config"])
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
        if args.check:
            for name in payloads:
                if not (out / name).is_file() or (out / name).read_bytes() != (stage / name).read_bytes():
                    raise ValueError(f"Prepared input or binding changed: {name}; prepare a fresh run")
        else:
            stage.rename(out)
    return {"prepared_only": True, "dag": str(out / "dag.json"), "configured_arms": len(ARMS)}


def accepted_digest(root, task_id, path, code_sha):
    receipt = read_json(root / "watchdog/receipts" / f"{task_id}.receipt.json")
    digest = file_sha(path)
    if (receipt.get("task_id") != task_id or receipt.get("code_sha256") != code_sha or receipt.get("exit_code") != 0
            or receipt.get("acceptance_verdict", {}).get("engineering_ok") is not True
            or receipt.get("output_digests", {}).get(str(path)) != digest):
        raise ValueError(f"No valid task receipt for {task_id}/{path.name}")
    return digest


def accepted_output(root, task_id, path, code_sha):
    accepted_digest(root, task_id, path, code_sha)
    return read_json(path)


def summarize(root):
    plan, assets = read_json(PLAN), read_json(root / "resolved_assets.json")
    code = compute_code_sha256(ROOT)
    if assets["research_plan_sha256"] != file_sha(PLAN) or assets["code_sha256"] != code:
        raise ValueError("Completed run has a different plan or code inventory")
    expected_seqs = set(assets["sequences"])
    eval_spec = plan["evaluation"]
    report = {"protocol": PROTOCOL, "scope": "REUSED_DEVELOPMENT_DIAGNOSTIC",
              "status": "INCONCLUSIVE", "arms": {}, "unavailable": {}}
    mot_by_arm = {}
    for arm in ARMS:
        directory = root / "arms" / arm
        try:
            result, = accepted_output(root, f"{arm}-mot", directory / "results.json", code)
            runtime = result["result"]
            mot = accepted_output(root, f"{arm}-mot", directory / f"{arm}.mot.json", code)
            ap = accepted_output(root, f"{arm}-det-ap", root / "det" / f"{arm}.ap.json", code)
            cache = root / "det" / f"{arm}.jsonl"
            cache_sha = accepted_digest(root, f"{arm}-det-cache", cache, code)
            pin = accepted_output(root, f"{arm}-det-cache", cache.with_suffix(".jsonl.pin.json"), code)
            weight_sha = assets["pins"]["detector_weights_sha256"]
            if (result["case"] != arm or runtime["measurement_mode"] != "offline"
                    or runtime["effective_modules"]["association"] != "iou" or runtime["cache_replay_fps"] is not None
                    or runtime["encoded_crops"] != 0 or runtime["feature_extraction_calls"] != 0
                    or runtime["evaluation_scope"]["role"] != "development"
                    or set(runtime["evaluation_scope"]["sequences"]) != expected_seqs
                    or runtime["evaluation_scope"]["policy_sha256"] != assets["pins"]["split_policy_sha256"]
                    or runtime["frame_counts"]["processed"] != plan["scope"]["mot_frames"]
                    or not runtime["source_contract"]["frames_sha256"]
                    or set(mot["per_sequence"]) != expected_seqs
                    or mot["annotation_sha256"] != assets["mot_development_annotations_sha256"]
                    or mot["evaluator"]["module_file"] != assets["trackeval_module"]
                    or mot["run_provenance"]["models"]["detector"]["sha256"] != weight_sha
                    or mot["run_provenance"]["config"]["detector"]["resolution"] != (
                        plan["cases"][arm]["overrides"].get("detector", {}).get("resolution", 640))
                    or pin["detector_models"]["detector"]["sha256"] != weight_sha or pin["sha256"] != cache_sha
                    or pin["contract"] != detector_contract(
                        load_config(root / f"configs/{arm}.det.json"),
                        Namespace(source=Path(assets["inputs"]["det_subset"]) / "images", source_kind="sequence")
                    )):
                raise ValueError("MOT, DET or evaluator provenance differs from the registered scope")
            pedestrian = accepted_output(
                root, f"{arm}-det-pedestrian-ap", root / "det" / f"{arm}.pedestrian-ap.json", code
            )
            for det in (ap, pedestrian):
                if (det["official_pycocotools_used"] is not True or det["FILTERED_CACHE_NOT_STANDARD_AP"]
                        or det["frames_evaluated"] != plan["scope"]["det_keyframes"]
                        or det["detector_cache_confidence"] != eval_spec["det_candidate_confidence"]
                        or det["operating_point"] != {"confidence": eval_spec["det_operating_confidence"],
                                                     "iou": eval_spec["det_operating_iou"]}
                        or det["provenance"] != {"predictions_sha256": cache_sha,
                                                 "ground_truth_sha256": assets["det_development_annotations_sha256"],
                                                 "split_policy_sha256": assets["pins"]["split_policy_sha256"],
                                                 "final_split_excluded": True}):
                    raise ValueError("AP does not attest to the registered cache, operating point and scope")
            if set(pedestrian["per_class"]) != {"pedestrian"}:
                raise ValueError("Expected the separate official single-category pedestrian AP")
            report["arms"][arm] = {
                "source_frames_sha256": runtime["source_contract"]["frames_sha256"],
                "official_mot": {name: mot["summary"][name] for name in ["HOTA_HUMAN", *eval_spec["mot_diagnostics"]]},
                "det_overall": ap["overall"], "det_per_class": ap["per_class"],
                "unsupported_classes": ap["unsupported_classes"],
                "operating_point": ap["operating_point"],
                "official_pedestrian_ap50": pedestrian["pycocotools_cross_check"]["pycocotools_official"]["AP50"],
                "resources": {
                    "offline_live_wall_ms": runtime["ready_to_result_latency"],
                    "cuda_synchronized_detector_wall_ms": runtime["detector_batch_latency"],
                    "gpu_kernel_only_ms": None, "paced_e2e_deadline_latency": None,
                    "peak_torch_vram_mb": runtime["peak_torch_vram_mb"], "encoded_crops": runtime["encoded_crops"],
                },
            }
            report["arms"][arm]["mot_json_sha256"] = file_sha(directory / f"{arm}.mot.json")
            mot_by_arm[arm] = mot
        except (OSError, ValueError, TypeError, KeyError) as exc:
            report["unavailable"][arm] = str(exc)
    if not report["unavailable"]:
        old, new = (report["arms"][arm] for arm in ARMS)
        if old["source_frames_sha256"] != new["source_frames_sha256"]:
            report["unavailable"]["pair"] = "Decoded MOT source digests disagree"
        else:
            control, treatment = (mot_by_arm[arm] for arm in ARMS)
            official = {key: new["official_mot"][key] - value for key, value in old["official_mot"].items()
                        if isinstance(value, (int, float)) and isfinite(value)
                        and isinstance(new["official_mot"][key], (int, float)) and isfinite(new["official_mot"][key])}
            bootstrap = paired_sequence_bootstrap(
                control["per_sequence"], treatment["per_sequence"], expected_sequences=expected_seqs,
                trackeval_aggregate_delta=official.get("HOTA_HUMAN"), **eval_spec["bootstrap"],
            )
            ap_scores = [row["official_pedestrian_ap50"] for row in (old, new)]
            ap_delta = ap_scores[1] - ap_scores[0] if all(isinstance(v, (int, float)) and isfinite(v)
                                                         for v in ap_scores) else None
            report.update(official_aggregate_delta=official, sequence_equal_bootstrap=bootstrap,
                          pedestrian_ap50_delta=ap_delta)
            screen = eval_spec["screen"]
            if (bootstrap["statistically_valid_for_gate"]
                    and {"HOTA_HUMAN", "HOTA_VEHICLE", "FP_HUMAN"} <= official.keys()
                    and ap_delta is not None):
                passes = (ap_delta > screen["minimum_pedestrian_ap50_delta_exclusive"]
                          and official["HOTA_HUMAN"] > screen["minimum_aggregate_human_hota_delta_exclusive"]
                          and bootstrap["ci95_low"] > screen["minimum_sequence_equal_ci95_lower_exclusive"]
                          and official["HOTA_VEHICLE"] >= -screen["maximum_vehicle_hota_drop"]
                          and official["FP_HUMAN"] <= old["official_mot"]["FP_HUMAN"]
                          * screen["maximum_human_fp_relative_increase"])
                report["status"] = "PROMISING_DEVELOPMENT_SIGNAL" if passes else "RETAIN_A0_ON_DEVELOPMENT"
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
    for command in commands.choices.values():
        command.add_argument("--output-dir", required=True, type=lambda s: Path(s).resolve())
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
            if args.handoff_dir.exists() or args.handoff_dir.is_relative_to(args.output_dir):
                raise ValueError("Package into a fresh sibling directory")
            result = package_handoff(args.output_dir, args.handoff_dir, required_files=(
                "resolved_assets.json", "V2_2_DEVELOPMENT_SUMMARY.json", "audits/preflight_cli_and_ab_audit.json",
            ))
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json_line(result))


if __name__ == "__main__":
    main()
