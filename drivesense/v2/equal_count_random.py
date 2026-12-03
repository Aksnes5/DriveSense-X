"""Reference-matched equal-count random diagnostic separating all four evidence levels (Section 5).

Explicitly distinguishes:
  A. ``A_RANDOM_ACTION_PLAN_ONLY``: sampling schedule only — CANNOT prove random tracking HOTA/AssA!
  B. ``B_COMMON_STATE_COUNTERFACTUAL_REPLAY``: forks real tracker from identical starting state,
     identical detections, identical candidate pool, identical crop count, and identical appearance
     encoder to compare immediate identity outcomes (strictly local counterfactual, NOT full-sequence
     closed-loop HOTA).
  C. ``C_INDEPENDENT_CLOSED_LOOP_RANDOM``: full-sequence independent random rollout reporting actual
     executed crop deviation and independent state evolution.
  D. ``D_FIXED_COUNT4_RANDOM_CONTROL``: fixed max_features=4 random control (NOT equal-count evidence).
"""

from argparse import ArgumentParser
import copy
import json
from pathlib import Path
from random import Random
from typing import Any, Callable

from ..core import read_lines
from ..datasets.common import write_json


EQUAL_COUNT_PROTOCOL = "drivesense-v2_1-equal-count-random-v2"

EVIDENCE_LEVEL_PLAN_ONLY = "A_RANDOM_ACTION_PLAN_ONLY"
EVIDENCE_LEVEL_COMMON_STATE_CF = "B_COMMON_STATE_COUNTERFACTUAL_REPLAY"
EVIDENCE_LEVEL_CLOSED_LOOP = "C_INDEPENDENT_CLOSED_LOOP_RANDOM"
EVIDENCE_LEVEL_FIXED_COUNT4 = "D_FIXED_COUNT4_RANDOM_CONTROL"


def sample_common_state_equal_count_random(
    reference_tracks_jsonl: Path,
    *,
    seed: int = 19,
    output: Path | None = None,
) -> dict[str, Any]:
    """Generate a per-frame reference-matched random action plan ONLY (Level A).

    Explicitly marks ``evidence_level = A_RANDOM_ACTION_PLAN_ONLY`` and
    ``supports_tracking_metric_claims = False`` so E08 NEVER mistakes a sampling plan
    for evaluated random tracking HOTA/AssA/identity outcomes.
    """
    rng = Random(seed)
    rows = read_lines(Path(reference_tracks_jsonl).resolve())
    header = next(rows, None)
    if not header or header.get("type") != "tracks":
        raise ValueError(f"Expected a DriveSense tracks JSONL at {reference_tracks_jsonl}")

    frame_records = []
    strict_frames = 0
    degraded_frames = 0
    total_ref_crops = 0
    total_rand_crops = 0

    for row in rows:
        frame = row.get("frame") or {}
        frame_id = f"{frame.get('sequence', '')}/{frame.get('name', '')}"
        v2_ev = row.get("v2_evidence") or {}
        action = v2_ev.get("action") or {}
        app_work = row.get("appearance_work") or {}

        ref_requested = action.get("actual_crops")
        decisions = action.get("decisions") or []
        if ref_requested is not None and decisions:
            candidate_ids = sorted(int(item[0]) for item in decisions)
            ref_count = len(ref_requested)
            if ref_count <= len(candidate_ids):
                sampled = sorted(rng.sample(candidate_ids, ref_count))
                strict_frames += 1
                match_mode = "COMMON_STATE_STRICT_MATCH"
                mismatch_reason = None
            else:
                sampled = list(candidate_ids)
                degraded_frames += 1
                match_mode = "APPROXIMATE_CLOSED_LOOP_DEGRADED"
                mismatch_reason = "reference_count_exceeded_logged_candidate_pool"
        else:
            ref_count = int(app_work.get("encoded_crops", 0))
            eligible = int(app_work.get("eligible_crops", ref_count))
            candidate_ids = list(range(max(eligible, 0)))
            k = min(ref_count, len(candidate_ids))
            sampled = sorted(rng.sample(candidate_ids, k)) if k > 0 else []
            degraded_frames += 1
            match_mode = "APPROXIMATE_CLOSED_LOOP_DEGRADED"
            mismatch_reason = "reference_log_missing_per_frame_candidate_identities_trace_false"

        rand_count = len(sampled)
        total_ref_crops += ref_count
        total_rand_crops += rand_count
        frame_records.append({
            "frame_id": frame_id,
            "candidate_ids": candidate_ids,
            "reference_crop_count": ref_count,
            "random_crop_count": rand_count,
            "sampled_candidate_ids": sampled,
            "count_diff": rand_count - ref_count,
            "match_mode": match_mode,
            "mismatch_reason": mismatch_reason,
        })

    overall_mode = (
        "COMMON_STATE_STRICT_MATCH"
        if degraded_frames == 0 and strict_frames > 0
        else "APPROXIMATE_CLOSED_LOOP_DEGRADED"
    )
    report = {
        "protocol": EQUAL_COUNT_PROTOCOL,
        "evidence_level": EVIDENCE_LEVEL_PLAN_ONLY,
        "supports_tracking_metric_claims": False,
        "supports_full_sequence_closed_loop_hota": False,
        "OFFLINE_DIAGNOSTIC_REPLAY": True,
        "overall_pairing_mode": overall_mode,
        "seed": int(seed),
        "reference_tracks_jsonl": str(Path(reference_tracks_jsonl).resolve()),
        "frames_total": len(frame_records),
        "strict_matched_frames": strict_frames,
        "degraded_frames": degraded_frames,
        "total_reference_crops": total_ref_crops,
        "total_random_crops": total_rand_crops,
        "total_count_diff": total_rand_crops - total_ref_crops,
        "per_frame": frame_records,
    }
    if output is not None:
        write_json(Path(output), report)
    return report


def run_common_state_random_counterfactual(
    *,
    tracker_state: Any,
    detections: list[Any],
    timestamp: float,
    image: Any,
    encoder: Callable[[Any, list[Any]], Any],
    candidate_indices: list[int],
    reference_selected: list[int],
    step_fn: Callable[[Any, list[Any], float, Any, Callable, list[int]], dict[str, Any]],
    seed: int = 19,
) -> dict[str, Any]:
    """Execute a genuine Level-B common-state counterfactual replay from an IDENTICAL tracker state.

    Deep-copies ``tracker_state`` into two identical branches (reference vs uniform random of identical
    cardinality drawn from ``candidate_indices``), runs ``step_fn`` on the exact same detections, image,
    and appearance encoder, and reports **actual** executed crop counts and identity outcomes.
    Explicitly tagged ``LOCAL_COUNTERFACTUAL_NOT_FULL_SEQUENCE_CLOSED_LOOP_HOTA``.
    """
    cand = sorted(set(int(i) for i in candidate_indices))
    ref_sel = sorted(set(int(i) for i in reference_selected))
    if not set(ref_sel) <= set(cand):
        raise ValueError("reference_selected must be a subset of candidate_indices")
    rng = Random(seed)
    rand_sel = sorted(rng.sample(cand, len(ref_sel)))

    branch_ref = copy.deepcopy(tracker_state)
    branch_rand = copy.deepcopy(tracker_state)
    ref_out = step_fn(branch_ref, detections, timestamp, image, encoder, ref_sel)
    rand_out = step_fn(branch_rand, detections, timestamp, image, encoder, rand_sel)

    ref_actual = int(ref_out["actual_encoded_crops"])
    rand_actual = int(rand_out["actual_encoded_crops"])
    return {
        "protocol": EQUAL_COUNT_PROTOCOL,
        "evidence_level": EVIDENCE_LEVEL_COMMON_STATE_CF,
        "scope_warning": "LOCAL_COUNTERFACTUAL_NOT_FULL_SEQUENCE_CLOSED_LOOP_HOTA",
        "supports_tracking_metric_claims": True,
        "supports_full_sequence_closed_loop_hota": False,
        "seed": int(seed),
        "candidate_indices": cand,
        "planned_crop_count": len(ref_sel),
        "reference": {
            "selected_indices": ref_sel,
            "actual_encoded_crops": ref_actual,
            "identity_outcomes": ref_out.get("identity_outcomes"),
            "same_id_matches": ref_out.get("same_id_matches"),
        },
        "random_equal_count": {
            "selected_indices": rand_sel,
            "actual_encoded_crops": rand_actual,
            "identity_outcomes": rand_out.get("identity_outcomes"),
            "same_id_matches": rand_out.get("same_id_matches"),
        },
        "actual_crop_count_diff": rand_actual - ref_actual,
        "exact_actual_count_match": ref_actual == rand_actual,
    }


def summarize_closed_loop_random_comparison(
    *,
    reference_arm: dict[str, Any],
    random_arm: dict[str, Any],
    is_fixed_count4: bool = False,
) -> dict[str, Any]:
    """Honestly compare a closed-loop random arm against a reference arm with actual crop deviation."""
    ref_crops = reference_arm.get("encoded_crops")
    rand_crops = random_arm.get("encoded_crops")
    crop_diff = (int(rand_crops) - int(ref_crops)) if (ref_crops is not None and rand_crops is not None) else None
    rel_diff = (float(crop_diff) / float(ref_crops)) if (crop_diff is not None and ref_crops and ref_crops > 0) else None
    level = EVIDENCE_LEVEL_FIXED_COUNT4 if is_fixed_count4 else EVIDENCE_LEVEL_CLOSED_LOOP
    return {
        "protocol": EQUAL_COUNT_PROTOCOL,
        "evidence_level": level,
        "supports_strict_equal_count_g4": (
            not is_fixed_count4
            and crop_diff is not None
            and rel_diff is not None
            and abs(rel_diff) <= 0.05
        ),
        "reference_arm_id": reference_arm.get("arm_id"),
        "random_arm_id": random_arm.get("arm_id"),
        "reference_actual_crops": ref_crops,
        "random_actual_crops": rand_crops,
        "actual_crop_diff": crop_diff,
        "actual_crop_rel_diff": rel_diff,
        "independent_state_evolution": True,
        "note": (
            "Fixed max_features=4 random control is NOT strict equal-count evidence."
            if is_fixed_count4
            else "Closed-loop independent state evolution; strict G4 credit requires actual crop deviation <= 5%."
        ),
    }


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference-tracks", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    rep = sample_common_state_equal_count_random(args.reference_tracks, seed=args.seed, output=args.output)
    print(json.dumps({
        "evidence_level": rep["evidence_level"],
        "supports_tracking_metric_claims": rep["supports_tracking_metric_claims"],
        "overall_pairing_mode": rep["overall_pairing_mode"],
        "frames_total": rep["frames_total"],
        "total_reference_crops": rep["total_reference_crops"],
        "total_random_crops": rep["total_random_crops"],
        "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
