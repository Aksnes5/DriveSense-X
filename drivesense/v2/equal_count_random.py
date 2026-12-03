"""Reference-matched equal-count random diagnostic separating common-state vs closed-loop controls (Section 8)."""

from argparse import ArgumentParser
import json
from pathlib import Path
from random import Random
from typing import Any

from ..core import read_lines
from ..datasets.common import write_json


EQUAL_COUNT_PROTOCOL = "drivesense-v2_1-equal-count-random-v1"


def sample_common_state_equal_count_random(
    reference_tracks_jsonl: Path,
    *,
    seed: int = 19,
    output: Path | None = None,
) -> dict[str, Any]:
    """Read a reference arm's per-frame candidate pool and exact crop count, then sample the exact
    same number of crops uniformly at random from the IDENTICAL candidate pool on every frame.

    Explicitly records per-frame:
      - frame_id, candidate_ids, reference_crop_count, random_crop_count, count_diff, mismatch_reason.
    Distinguishes ``COMMON_STATE_STRICT_MATCH`` from ``APPROXIMATE_CLOSED_LOOP_DEGRADED`` whenever
    per-frame candidate identities are unavailable in the reference log.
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

        # Extract candidate pool and reference crop count without ever using future frames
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
            # Candidate IDs were not logged (e.g. trace=False) -> degrade honestly to count-only diagnostic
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
        "overall_pairing_mode": rep["overall_pairing_mode"],
        "frames_total": rep["frames_total"],
        "total_reference_crops": rep["total_reference_crops"],
        "total_random_crops": rep["total_random_crops"],
        "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
