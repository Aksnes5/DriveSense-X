"""Test complete crop plans against the same held-out tracker state and inputs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from ..datasets.common import atomic_file, digest_file, json_line, read_json, write_json
from ..datasets.partitions import load_policy
from .binding import cost_signature, value_signature
from .mining import add_replay_arguments, fixed_replay
from .value import CROP_LIMIT_STATUSES, ENCODER_COST_SCOPE, CostProfile, CropValueModel, plan_crops
from .value_mining import MAX_ROLLOUT_FRAMES, ValueReplayMiner, _native_windows


PROTOCOL = "drivesense-v2-heldout-crop-plan-intervention-v1"
OPTIMIZERS = ("greedy", "beam", "factorized")


def compare_plans(prepared, *, model, cost, planning_ms, reserve_ms, max_crops, beam_width=8,
                  expansion_limit=4096):
    """Use the current candidate pool for planning and offline identities only for scoring."""
    hard_limit = min(max_crops, prepared.bound)
    controls = dict(policy="value", hard_limit=hard_limit, remaining_ms=planning_ms, fallback=(), model=model, cost=cost,
                    expected_model_signature=model.signature, expected_cost_signature=cost.signature,
                    reserve_ms=reserve_ms, beam_width=beam_width, expansion_limit=expansion_limit)
    decisions = {method: plan_crops(prepared.candidates, optimizer=method, **controls) for method in OPTIMIZERS}
    _, opportunities = prepared.truth.loss({})
    future_opportunities = sum(truth.loss({})[1] for truth in prepared.future_truth)
    if not opportunities:
        raise ValueError("Whole-plan scoring needs an anchored current identity opportunity")
    results = {}
    evaluations = {}
    for method, decision in decisions.items():
        if decision.reason.startswith("fallback_") or len(decision.requested) > hard_limit:
            raise ValueError(f"Invalid or fallback crop plan in {method!r}")
        requested = decision.requested
        budget_omissions = tuple(sorted(step.index for step in decision.trace if step.status in CROP_LIMIT_STATUSES))
        action = requested, budget_omissions
        if action not in evaluations:
            result = prepared.apply(prepared.snapshot.fork(), prepared.current.detections, requested,
                                    crop_budget=hard_limit, budget_omissions=budget_omissions)
            if tuple(sorted(result.applied)) != requested or len(result.future_matches) != len(prepared.future_truth):
                raise ValueError("Whole-plan branch did not apply its declared crop set or continuation")
            current_errors = prepared.truth.loss(result.matches)[0]
            future_errors = sum(truth.loss(matches)[0] for truth, matches in
                                zip(prepared.future_truth, result.future_matches, strict=True)) if future_opportunities else None
            evaluations[action] = current_errors, future_errors
        current_errors, future_errors = evaluations[action]
        chosen = set(requested)
        score = sum(step.value for step in decision.trace if step.index in chosen and step.value is not None)
        if not isfinite(score):
            raise ValueError("Nonfinite modeled crop plan value")
        results[method] = {
            "encoded_crops": list(requested), "budget_omissions": list(budget_omissions),
            "estimated_cost_ms": decision.estimated_ms, "modeled_ordered_path_value": score,
            "current_errors": current_errors, "future_errors": future_errors, "reason": decision.reason,
            "search": asdict(decision.search) if decision.search is not None else None,
        }
    return {"arms": results, "current_opportunities": opportunities, "future_opportunities": future_opportunities,
            "unique_branches": len(evaluations), "hard_limit": hard_limit}


def _add_contrast(counts, reference, candidate, current, future, future_weight):
    counts["frames"] += 1
    counts["current_opportunities"] += current
    counts["future_opportunities"] += future
    for label, data in (("greedy", reference), ("candidate", candidate)):
        counts[f"{label}_crops"] += len(data["encoded_crops"])
        counts[f"{label}_current_errors"] += data["current_errors"]
        if future:
            counts[f"{label}_future_errors"] += data["future_errors"]
    gain = candidate["modeled_ordered_path_value"] - reference["modeled_ordered_path_value"]
    higher = gain > 1e-9
    same_set = reference["encoded_crops"] == candidate["encoded_crops"]
    current_gain = reference["current_errors"] - candidate["current_errors"]
    counts["modeled_gain_sum"] += gain
    counts["higher_modeled_value_frames"] += higher
    counts["same_crop_set_different_modeled_value_frames"] += same_set and abs(gain) > 1e-9
    counts["different_budget_omission_frames"] += reference["budget_omissions"] != candidate["budget_omissions"]
    counts["higher_modeled_value_with_current_harm_frames"] += higher and current_gain < 0
    counts["different_current_error_frames"] += current_gain != 0
    future_gain = 0
    if future:
        future_gain = reference["future_errors"] - candidate["future_errors"]
        counts["future_scored_frames"] += 1
        counts["future_scored_higher_modeled_value_frames"] += higher
        counts["higher_modeled_value_with_future_harm_frames"] += higher and future_gain < 0
        counts["different_future_error_frames"] += future_gain != 0
    if not future_weight or future:
        aligned_gain = current_gain + (future_weight * future_gain / future if future_weight else 0.)
        counts["objective_aligned_frames"] += 1
        counts["objective_aligned_actual_gain_sum"] += aligned_gain


class WholePlanSummary:
    def __init__(self, future_weight=0.):
        self.future_weight = future_weight
        self.frames = Counter()
        self.pairs = {method: {scope: Counter() for scope in ("common_budget", "same_crop_count", "different_plan_same_count")}
                      for method in OPTIMIZERS[1:]}

    def add(self, record):
        self.frames["offered"] += 1
        self.frames[f"status:{record['status']}"] += 1
        self.frames[f"continuation:{record['rollout_status']}"] += 1
        if record["status"] != "compared":
            return
        self.frames["actual_branches"] += record["unique_branches"]
        reference = record["arms"]["greedy"]
        for method, scopes in self.pairs.items():
            candidate = record["arms"][method]
            search = candidate["search"]
            if search:
                self.frames[f"{method}:{search['status']}"] += 1
            offered = record["current_opportunities"], record["future_opportunities"], self.future_weight
            _add_contrast(scopes["common_budget"], reference, candidate, *offered)
            if len(candidate["encoded_crops"]) == len(reference["encoded_crops"]):
                _add_contrast(scopes["same_crop_count"], reference, candidate, *offered)
                if candidate["encoded_crops"] != reference["encoded_crops"]:
                    _add_contrast(scopes["different_plan_same_count"], reference, candidate, *offered)

    def report(self):
        groups = {method: {scope: {"frames": 0, **counts} for scope, counts in scopes.items()}
                  for method, scopes in self.pairs.items()}
        return {"frames": dict(self.frames), "supported_comparisons": bool(self.frames["status:compared"]),
                "candidate_vs_greedy": groups}


def _file_record(path, kind):
    raw = Path(path).read_bytes()
    return kind.from_dict(json.loads(raw.decode("utf-8-sig"))), sha256(raw).hexdigest()


def _scope_digest(items):
    return sha256(json_line(items).encode("utf-8")).hexdigest()


def _frame_witness(witness, prepared):
    record = {key: witness[key] for key in ("kind", "sequence", "frame_index", "detector_input", "snapshot")}
    record["candidate_pool_sha256"] = _scope_digest(witness["crop_candidates"])
    record["continuation"] = witness.get("rollout")
    record["rollout_status"] = witness.get("rollout", {}).get("status", "disabled")
    if prepared is not None:
        record["status"] = "compared"
        record["identity_supervision_sha256"] = _scope_digest([
            [sorted(truth.detections.items()), sorted(truth.tracks.items())]
            for truth in (prepared.truth, *prepared.future_truth)
        ])
    elif not witness["crop_candidates"]:
        record["status"] = "no_current_candidates"
    elif witness["action"]["budget"] == 0:
        record["status"] = "zero_reference_crop_cap"
    else:
        record["status"] = "no_trusted_current_anchor"
    return record


def audit_whole_plans(args):
    if args.role != "development" or args.observation_policy != "selective":
        raise ValueError("Whole-plan calibration uses only held-out development with a selective reference")
    if (not 0 <= args.rollout_frames <= MAX_ROLLOUT_FRAMES or not isfinite(args.planning_ms)
            or not isfinite(args.reserve_ms) or not 0 <= args.reserve_ms < args.planning_ms
            or not 1 <= args.max_crops <= 32 or not 1 <= args.beam_width <= 32
            or not 1 <= args.expansion_limit <= 65_536):
        raise ValueError("Invalid declared crop plan audit limits")
    outputs = [Path(path).resolve() for path in (args.output, args.frame_witness) if path is not None]
    if len(set(outputs)) != len(outputs) or any(path.exists() for path in outputs):
        raise ValueError("Choose distinct fresh crop plan audit outputs")
    model, model_sha = _file_record(args.checkpoint, CropValueModel)
    cost, cost_sha = _file_record(args.cost_profile, CostProfile)
    policy = load_policy(args.policy)
    policy_sha = digest_file(args.policy)["sha256"]
    fit = model.provenance or {}
    if (fit.get("split_policy_sha256") != policy_sha or not fit.get("training_sequences")
            or not set(fit["training_sequences"]) <= policy["train"]):
        raise ValueError("Whole-plan value checkpoint lacks disjoint fitting provenance")
    if fit.get("reference_observation_policy") != "selective":
        raise ValueError("Whole-plan audit requires value fitting from the same selective reference policy")
    if fit.get("value_target") == "rollout" and fit.get("rollout_frames") != args.rollout_frames:
        raise ValueError("Whole-plan search audit must use the fitted continuation horizon")
    if cost.kind != "measured" or cost.scope == ENCODER_COST_SCOPE and args.reserve_ms <= 0:
        raise ValueError("Whole-plan audit requires measured costs and a positive reserve for encoder-only capture")

    future_weight = fit["future_weight"] if fit.get("value_target") == "rollout" else 0.
    total = WholePlanSummary(future_weight)
    sequences = defaultdict(lambda: WholePlanSummary(future_weight))
    with fixed_replay(args, allow_integrated=True, allow_road=True) as replay:
        manifest = replay.manifest
        if (manifest["split_policy_sha256"] != policy_sha
                or fit["detection_cache_sha256"] == manifest["detection_cache_sha256"]
                or model.signature != value_signature(replay.cfg, replay.contract)):
            raise ValueError("Whole-plan replay and value artifacts use incompatible or reused inputs")
        if cost.signature != cost_signature(replay.cfg):
            raise ValueError("Whole-plan cost artifact does not match current device, encoder and batch size")
        fit_tracker = fit.get("reference_tracker_policy")
        if fit_tracker is not None and fit_tracker != manifest.get("tracker_policy"):
            raise ValueError("Whole-plan replay tracker policy differs from fitting")
        road_options = getattr(replay.cfg, "v2", {})
        road_artifacts = {name: digest_file(Path(road_options[name]))["sha256"]
                          for name in ("road_head", "road_backbone", "road_replay") if road_options.get(name)}
        miner = ValueReplayMiner(replay.tracker, replay.encoder, rollout_frames=args.rollout_frames, unique_anchors=True)
        study = {"protocol": PROTOCOL, "role": args.role, "scope": "one_forced_plan_same_policy_continuation",
                 "current_intervention": ["encoded_crop_set", "budget_omission_signal"], "vru_reserve": 0,
                 "budget_mode": "declared_cost_table_no_paced_clock", "truth": "unique_preintervention_anchors",
                 "appearance_mode": "memoized_single_crop_fixed_rgb", "objective_future_weight": future_weight,
                 "reference_tracker_policy_verified": fit_tracker is not None,
                 "road_context": {"manifest_sha256": getattr(replay.road, "sha256", None),
                                  "model_sha256": replay.road.model_sha256, "registered_artifacts": road_artifacts}
                 if replay.road else None,
                 "checkpoint": {"sha256": model_sha, "signature": model.signature, "fitting": fit},
                 "cost_profile": {"sha256": cost_sha, "signature": cost.signature, "scope": cost.scope,
                                  "capture_sha256": cost.capture_sha256},
                 "controls": {name: getattr(args, name) for name in ("planning_ms", "reserve_ms", "max_crops", "beam_width",
                                                                       "expansion_limit", "rollout_frames")},
                 "replay": manifest}
        windows = _native_windows(replay.frames, args.rollout_frames, motion_mode=replay.cfg.camera_motion, road_provider=replay.road)
        with (atomic_file(args.frame_witness) if args.frame_witness else nullcontext()) as handle:
            if handle is not None:
                handle.write(json_line({"kind": "manifest", **study}) + "\n")
            for current, following in windows:
                witness, prepared = miner.prepare(current, following)
                record = _frame_witness(witness, prepared)
                if prepared:
                    record.update(compare_plans(prepared, model=model, cost=cost, planning_ms=args.planning_ms,
                                                reserve_ms=args.reserve_ms, max_crops=args.max_crops, beam_width=args.beam_width,
                                                expansion_limit=args.expansion_limit))
                total.add(record)
                sequences[current.sequence].add(record)
                if handle is not None:
                    handle.write(json_line(record) + "\n")
            if handle is not None:
                handle.write(json_line({"kind": "complete", **total.report()}) + "\n")
        study.update(summary=total.report(), by_sequence={name: result.report() for name, result in sorted(sequences.items())},
                     reference_counts=dict(miner.stat), frame_witness_sha256=(digest_file(args.frame_witness)["sha256"]
                                                                              if args.frame_witness else None))
    write_json(args.output, study)
    return study


def main():
    parser = ArgumentParser(description=__doc__)
    add_replay_arguments(parser)
    for name in ("checkpoint", "cost-profile"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--frame-witness", type=Path)
    parser.add_argument("--planning-ms", type=float, required=True)
    parser.add_argument("--reserve-ms", type=float, required=True)
    parser.add_argument("--max-crops", type=int, required=True)
    parser.add_argument("--rollout-frames", type=int, choices=range(MAX_ROLLOUT_FRAMES + 1), default=2)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--expansion-limit", type=int, default=4096)
    args = parser.parse_args()
    try:
        result = audit_whole_plans(args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json_line({"protocol": PROTOCOL, "output": str(args.output), "frames": result["summary"]["frames"]}))


if __name__ == "__main__":
    main()
