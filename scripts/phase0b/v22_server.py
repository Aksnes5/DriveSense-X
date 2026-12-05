"""Staged V2.2 worker and portable audit of a private evidence package."""

from argparse import Namespace
from copy import deepcopy
from importlib import metadata
from pathlib import Path
import shutil
import subprocess
import sys

from drivesense.datasets.bdd100k import frame_index, frames
from drivesense.datasets.common import read_json, write_json
from drivesense.sources import natural_key
from scripts.phase0b import prepare_v2_2_detector_first as v22
from scripts.phase0b.run_phase0b import MAX_HANDOFF_FILE_BYTES, package_handoff
from scripts.phase0b.server_env_check import run_env_preflight
from scripts.phase0b.v22_evidence import file_sha, require, screen_pair, strict_read
from scripts.phase0b.watchdog import TERMINAL_ENGINEERING_OK, WatchdogDAGRunner


def disjoint(a, b):
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def bound_args(root, assets):
    inputs = {key: Path(value) if value is not None else None for key, value in assets["inputs"].items()}
    base = read_json(root / "configs/mot.base.json")
    return Namespace(output_dir=root, expected_code_sha=assets["git_sha"], device=base["device"], check=True, **inputs)


def prepare_smoke(formal, smoke, approved_sha):
    assets, plan, _ = v22.load_binding(formal)
    require(assets["cohort"] == "formal" and assets["git_sha"] == approved_sha, "Expected the approved formal binding")
    v22.clean_checkout(v22.ROOT, approved_sha)
    v22.summary_source_check(assets, plan)
    inputs = smoke.with_name(smoke.name + ".inputs")
    require(disjoint(formal, smoke) and disjoint(formal, inputs)
            and not smoke.exists() and not inputs.exists(), "Use fresh smoke output and asset directories")
    bound = bound_args(formal, assets)
    policy = read_json(bound.split_policy)
    settings = plan["smoke"]
    det_gt = list(frames(bound.det_subset / "det_val_dev_only.json"))
    det_gt.sort(key=lambda row: (not any(label["category"] == "pedestrian" for label in row.get("labels") or []),
                                 row["name"]))
    selected_det = det_gt[:settings["det_keyframes"]]
    videos = {row.get("videoName") or Path(row["name"]).stem for row in selected_det}
    sequences = sorted(set(assets["sequences"][:settings["mot_prefix_sequences"]]) | videos)
    require(len(selected_det) == settings["det_keyframes"] and set(sequences) <= set(assets["sequences"]),
            "Smoke selection lacks the preregistered development image scope")
    smoke_mot, smoke_gt = inputs / "images/track/val", inputs / "gt"
    smoke_det = inputs / "det"
    for seq in policy["final"]:
        (smoke_mot / seq).mkdir(parents=True)
    mot_count = 0
    for seq in sequences:
        rows = sorted(frames(bound.mot_gt / f"{seq}.json"), key=frame_index)[:settings["frames_per_sequence"]]
        require(len(rows) == settings["frames_per_sequence"], f"Not enough development frames for smoke: {seq}")
        folder = smoke_mot / seq
        folder.mkdir(parents=True)
        require(sorted((row["name"] for row in rows), key=lambda name: natural_key(Path(name)))
                == [row["name"] for row in rows], f"Smoke image names and time order disagree: {seq}")
        for row in rows:
            shutil.copyfile(bound.mot_images / seq / row["name"], folder / row["name"])
        write_json(smoke_gt / f"{seq}.json", rows)
        mot_count += len(rows)
    (smoke_det / "images").mkdir(parents=True)
    for row in selected_det:
        shutil.copyfile(bound.det_subset / "images" / row["name"], smoke_det / "images" / row["name"])
    write_json(smoke_det / "det_val_dev_only.json", selected_det)
    smoke_policy = inputs / "policy.json"
    write_json(smoke_policy, {**policy, "development": sequences})
    smoke_plan = deepcopy(plan)
    smoke_plan["scope"].update(mot_sequences=len(sequences), mot_frames=mot_count, det_keyframes=len(selected_det))
    smoke_plan["pins"].update(split_policy_sha256=file_sha(smoke_policy),
                              det_development_annotations_sha256=file_sha(smoke_det / "det_val_dev_only.json"))
    return v22.bind(Namespace(**{**vars(bound), "output_dir": smoke, "check": False,
                                 "mot_images": smoke_mot, "mot_gt": smoke_gt, "det_subset": smoke_det,
                                 "split_policy": smoke_policy}), plan_override=smoke_plan,
                    parent_sha=file_sha(formal / "resolved_assets.json"))


def run_worker(root, handoff, approved_sha, *, smoke=None, retry_failed=False):
    require(disjoint(root, handoff) and not handoff.exists(), "Use a fresh private handoff outside the run")
    state, exit_code = {"experiment_status": "PREFLIGHT_BLOCKED", "scientific_status": "INCONCLUSIVE",
                        "handoff_status": "PENDING"}, 2
    checked_binding = False
    try:
        assets, plan, _ = v22.load_binding(root)
        require(assets["git_sha"] == approved_sha and assets["cohort"] in ("formal", "smoke"),
                "The run is not a binding of the approved server checkout")
        bound = bound_args(root, assets)
        require(bound.device.startswith("cuda:"), "Server runs require an explicitly bound CUDA device")
        if assets["cohort"] == "formal":
            require(smoke is not None and disjoint(root, smoke) and disjoint(handoff, smoke),
                    "Formal execution requires an independently bound smoke directory")
            smoke_assets, _, _ = v22.load_binding(smoke)
            smoke_state = read_json(smoke / "V2_2_RUN_COMPLETION.json")
            require(smoke_assets["cohort"] == "smoke"
                    and smoke_assets["formal_binding_sha256"] == file_sha(root / "resolved_assets.json")
                    and smoke_state["experiment_status"] == "COMPLETED" and smoke_state["watchdog_exit_code"] == 0
                    and smoke_state["handoff_status"] == "PACKAGED"
                    and bound_args(smoke, smoke_assets).device == bound.device
                    and smoke_state["python"] == str(Path(sys.executable).resolve())
                    and smoke_state["evaluator_versions"] == evaluator_versions()
                    and v22.summarize(smoke).get("smoke_evidence_complete") is True,
                    "A current, accepted GPU smoke result is required for this formal binding")
        else:
            require(smoke is None, "Do not supply an upstream smoke path for a smoke run")
        v22.bind(bound, plan_override=plan, parent_sha=assets.get("formal_binding_sha256"))
        checked_binding = True
        gpu_index = int(bound.device.split(":")[1])
        versions = evaluator_versions()
        state.update(evaluator_versions=versions, python=str(Path(sys.executable).resolve()))
        require(versions == plan["server_evaluator_versions"], "Pinned Ultralytics or pycocotools version differs")
        env = run_env_preflight(repo_root=v22.ROOT, output_dir=root, expected_sha=approved_sha,
                                device=bound.device, gpu_index=gpu_index, require_gpu_deps=True,
                                output_json=root / "audits/env.json")
        require(env["ready"] is True, "Server preflight blocked. See audits/env.json")
        state["experiment_status"] = "RUNNING"
        runner = WatchdogDAGRunner(root / "dag.json", root / "watchdog", device=bound.device, gpu_index=gpu_index,
                                   health_check_seconds=300, full_inspection_seconds=1800, external_recheck_seconds=1800)
        result = runner.execute(retry_failed=retry_failed)
        exit_code = int(any(status not in TERMINAL_ENGINEERING_OK for status in result["tasks"].values()))
        state.update(experiment_status="FAILED" if exit_code else "COMPLETED",
                     watchdog_exit_code=exit_code, tasks=result["tasks"])
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
        state["failure"] = f"{type(exc).__name__}: {exc}"
        if state["experiment_status"] == "RUNNING":
            state["experiment_status"] = "FAILED"
            exit_code = 1
    if checked_binding and state["experiment_status"] in ("COMPLETED", "FAILED"):
        summary = v22.summarize(root)
        if not exit_code and (summary["unavailable"] or (assets["cohort"] == "smoke"
                                                        and not summary.get("smoke_evidence_complete"))):
            state["experiment_status"] = "FAILED"
            exit_code = 1
    else:
        summary = {"scope": "blocked", "status": "INCONCLUSIVE", "arms": {},
                   "unavailable": {"preflight": state.get("failure", "Preflight incomplete")}}
        # Preserve an already-completed summary through refused re-launches.
        if (root / "V2_2_DEVELOPMENT_SUMMARY.json").exists():
            raise ValueError(state.get("failure", "Existing run cannot be overwritten"))
        write_json(root / "V2_2_DEVELOPMENT_SUMMARY.json", summary)
    state["scientific_status"] = summary["status"]
    return finalize_worker(root, handoff, state, exit_code)


def finalize_worker(root, handoff, state, exit_code):
    """Publish a private handoff and preserve the original engineering exit status."""
    state["worker_exit_code"] = exit_code
    receipt = root / "V2_2_RUN_COMPLETION.json"
    write_json(receipt, state)
    try:
        manifest = package(root, handoff)
        state.update(handoff_status="PACKAGED", handoff_manifest_sha256=file_sha(handoff / "HANDOFF_MANIFEST.json"),
                     handoff_file_count=manifest["file_count"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        state.update(handoff_status="FAILED", handoff_error=str(exc))
    write_json(receipt, state)
    return exit_code or (0 if state["handoff_status"] == "PACKAGED" else 3)


def evaluator_versions():
    return {name: metadata.version(name) for name in ("ultralytics", "pycocotools")}


def package(root, handoff):
    require(disjoint(root, handoff) and not handoff.exists(), "Use a fresh disjoint handoff directory")
    summary = read_json(root / "V2_2_DEVELOPMENT_SUMMARY.json")
    required = ["V2_2_DEVELOPMENT_SUMMARY.json"]
    verified = {}
    for rel in ("resolved_assets.json", "audits/preflight_cli_and_ab_audit.json", "configs/research-plan.json",
                "dag.json", "watchdog/watchdog_state.json", "audits/env.json", "V2_2_RUN_COMPLETION.json"):
        if (root / rel).exists():
            required.append(rel)
    for arm, row in summary["arms"].items():
        prefix = f"arms/{arm}/{arm}"
        mot = root / f"{prefix}.mot.json"
        require(file_sha(mot) == row["mot_json_sha256"], "Accepted MOT changed before packaging")
        if mot.stat().st_size <= MAX_HANDOFF_FILE_BYTES:
            required.append(f"{prefix}.mot.json")
            verified[f"{prefix}.mot.json"] = row["mot_json_sha256"]
        else:
            full = strict_read(mot)
            relative = f"audits/{arm}.compact-mot.json"
            write_json(root / relative, {
                "source_mot_sha256": row["mot_json_sha256"], "summary": full["summary"],
                "per_sequence": {name: {group: seq[group] for group in ("HUMAN", "VEHICLE", "BIKE",
                                                                     "cls_comb_cls_av", "cls_comb_det_av")}
                                 for name, seq in full["per_sequence"].items()},
                "per_sequence_superclass_policy": full["per_sequence_superclass_policy"],
            })
            required.append(relative)
        for task, paths in (("mot", [f"{prefix}.config.json", f"{prefix}.tracks.runtime.json"]),
                            ("det-ap", [f"det/{arm}.ap.json"]),
                            ("det-pedestrian-ap", [f"det/{arm}.pedestrian-ap.json"])):
            receipt = strict_read(root / f"watchdog/receipts/{arm}-{task}.receipt.json")
            for path in paths:
                required.append(path)
                verified[path] = receipt["output_digests"][str(root / path)]
    required.extend(p.relative_to(root).as_posix() for p in (root / "watchdog/receipts").glob("*.receipt.json"))
    return package_handoff(root, handoff, required_files=tuple(required), replace_existing=False,
                           required_file_sha256=verified, exclude_file=lambda rel: rel.endswith(".events.json"))


def verify_package(handoff):
    manifest = strict_read(handoff / "HANDOFF_MANIFEST.json")
    for name, entry in manifest["files"].items():
        path = (handoff / name).resolve(strict=True)
        require(path.is_relative_to(handoff) and path.stat().st_size == entry["bytes"]
                and file_sha(path) == entry["sha256"], f"Invalid handoff member {name}")
    report = strict_read(handoff / "V2_2_DEVELOPMENT_SUMMARY.json")
    if report["unavailable"] or report["scope"] == "smoke":
        return {"scientific_status": report["status"], "paired_screen_recomputed": False,
                "verified_files": len(manifest["files"])}
    plan = strict_read(handoff / "configs/research-plan.json")
    assets = strict_read(handoff / "resolved_assets.json")
    require(report["source_binding_sha256"] == file_sha(handoff / "resolved_assets.json"), "Summary binding differs")
    inputs, groups = [], []
    for arm in v22.ARMS:
        expected = report["arms"][arm]["mot_json_sha256"]
        full = handoff / f"arms/{arm}/{arm}.mot.json"
        if full.is_file():
            require(file_sha(full) == expected, "Official MOT digest differs")
            data = strict_read(full)
        else:
            data = strict_read(handoff / f"audits/{arm}.compact-mot.json")
            require(data["source_mot_sha256"] == expected, "Compact MOT source digest differs")
        ap = strict_read(handoff / f"det/{arm}.pedestrian-ap.json")
        inputs.append({"official_mot": {k: data["summary"][k] for k in report["arms"][arm]["official_mot"]},
                       "official_pedestrian_ap50": ap["pycocotools_cross_check"]["pycocotools_official"]["AP50"]})
        groups.append(data["per_sequence"])
    replay = screen_pair(inputs, groups, assets["sequences"], plan["evaluation"])
    require(all(report[key] == value for key, value in replay.items()), "Scientific screen differs on offline recomputation")
    return {"scientific_status": report["status"], "paired_screen_recomputed": True,
            "verified_files": len(manifest["files"])}
