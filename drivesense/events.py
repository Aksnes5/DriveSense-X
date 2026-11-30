"""First-visible and reappearance metrics from recorded detector-to-track provenance."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import fsum
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .datasets.bdd100k import ALIASES, TRACK_CLASSES, attributes, flag, frame_index, frames, pixel_box
from .datasets.common import digest_file, file_name, write_json
from .evaluation import recorded_results
from .tracking.association import pairwise_iou

EVENT_PROTOCOL = "bdd-mot-visible-events-v2"
HORIZONS = (0, 1, 2)
MIN_IOU = .5


def observations(original, width, height):
    visible, occluded = [], set()
    seen = set()
    for item in original.get("labels") or ():
        category = ALIASES.get(item["category"], item["category"])
        if category not in TRACK_CLASSES:
            continue
        attrs = attributes(item)
        if any(flag(attrs, key) for key in ("crowd", "ignore", "iscrowd")):
            continue
        box = pixel_box(item.get("box2d"), width, height)
        if box is None:
            continue
        if item.get("id") is None:
            raise ValueError("A BDD event observation is missing a ground-truth identity")
        identity = str(item["id"])
        if identity in seen:
            raise ValueError("Duplicate identity in one BDD frame")
        seen.add(identity)
        if flag(attrs, "occluded"):
            occluded.add(identity)
        else:
            visible.append((identity, TRACK_CLASSES.index(category), box))
    return visible, occluded


def coverage_assignment(overlaps, valid):
    """Return an optimum and the alternate detection indices for ambiguous, always-matched rows."""
    rows, cols = overlaps.shape
    if not valid.any():
        return [], set(), {}

    cardinality = np.count_nonzero(maximum_bipartite_matching(csr_matrix(valid)) >= 0)
    costs = np.zeros((rows, cols + rows - cardinality))
    costs[:, :cols] = np.where(valid, -overlaps, np.inf)
    left_ids, right_ids = linear_sum_assignment(costs)
    pairs = [(left, right) for left, right in zip(left_ids.tolist(), right_ids.tolist()) if right < cols]
    optimum = fsum(overlaps[left, right] for left, right in pairs)

    def preserves_optimum(left, replacement):
        # The number of dummy columns is fixed, so every feasible assignment still matches cardinality rows.
        original = costs[left].copy()
        costs[left] = replacement
        try:
            left_ids, right_ids = linear_sum_assignment(costs)
        except ValueError:  # The constrained assignment is infeasible.
            return False
        finally:
            costs[left] = original
        return fsum(overlaps[i, j] for i, j in zip(left_ids, right_ids) if j < cols) == optimum

    coverage_ambiguous, alternate_matches = set(), {}
    matched = dict(pairs)
    for left in np.flatnonzero(valid.any(axis=1)).tolist():
        right = matched.get(left)
        restricted = costs[left].copy()
        if right is None:
            restricted[cols:] = np.inf
            if preserves_optimum(left, restricted):
                coverage_ambiguous.add(left)
            continue
        if np.count_nonzero(valid[left]) == np.count_nonzero(valid[:, right]) == 1:
            continue  # An isolated edge is present in every maximum matching.
        restricted[right] = np.inf
        if preserves_optimum(left, restricted):
            restricted[:cols] = np.inf
            if cardinality < rows and preserves_optimum(left, restricted):
                coverage_ambiguous.add(left)
            else:
                alternatives = []
                for candidate in np.flatnonzero(valid[left]).tolist():
                    if candidate != right:
                        restricted.fill(np.inf)
                        restricted[candidate] = costs[left, candidate]
                        if preserves_optimum(left, restricted):
                            alternatives.append(candidate)
                if alternatives:
                    alternate_matches[left] = alternatives
    return pairs, coverage_ambiguous, alternate_matches


def matched_outcome(item, track_rows, visible_box):
    state = item["state"]
    if state == "tentative":
        return "confirmation_pending", None
    if state == "unassigned":
        return "association_failure", None
    if state == "below_tracker_threshold":
        return "below_tracker_threshold", None
    if state == "confirmed":
        track_id = item["track_id"]
        track = track_rows.get(track_id)
        if track is None or track["class_id"] != item["class_id"]:
            raise ValueError("A confirmed association has no matching track output")
        coverage = pairwise_iou([visible_box], [track["bbox"]])[0, 0]
        return ("confirmed", track_id) if coverage >= MIN_IOU else ("track_localization_failure", None)
    raise ValueError(f"Unknown detection outcome {state!r}")


def outcomes(row, visible):
    status = row.get("replay", {}).get("status")
    if status in ("dropped", "late"):
        return [(status + "_frame", None) for _ in visible], {}
    detections = row["detections"]
    track_rows = {item["track_id"]: item for item in row["tracks"]}
    result = [("detector_miss", None) for _ in visible]
    overlaps = pairwise_iou([item[2] for item in visible], [item["bbox"] for item in detections])
    classes = np.asarray([item[1] for item in visible])
    valid = (overlaps >= MIN_IOU) & (classes[:, None] == [item["class_id"] for item in detections])
    pairs, coverage_ambiguous, alternate_matches = coverage_assignment(overlaps, valid)
    for left in coverage_ambiguous:
        result[left] = ("coverage_ambiguous", None)
    for left, right in pairs:
        if left in coverage_ambiguous:
            continue
        box = visible[left][2]
        state = matched_outcome(detections[right], track_rows, box)
        possible = {state}
        possible.update(matched_outcome(detections[other], track_rows, box)
                        for other in alternate_matches.get(left, ()))
        if len(possible) > 1:
            confirmed = sum(stage == "confirmed" for stage, _ in possible)
            if confirmed == len(possible):
                state = ("identity_ambiguous", None)
            elif confirmed == 0:
                state = ("stage_ambiguous", None)
            else:
                state = ("attribution_ambiguous", None)
        result[left] = state
    # Counts by class are invariant across ties because edges never cross classes.
    matched = Counter(visible[left][1] for left, _ in pairs)
    equivalent = Counter(visible[left][1] for left in coverage_ambiguous.union(alternate_matches))
    coverage = {
        TRACK_CLASSES[category]: Counter({
            "eligible_observations": count, "matched_observations": matched[category],
            "unmatched_observations": count - matched[category],
            "equivalent_pairing_observations": equivalent[category],
        })
        for category, count in Counter(classes.tolist()).items()
    }
    return result, coverage


@dataclass
class VisibleEpisode:
    kind: str
    category: int
    start: int
    end: int
    anchor_id: int | None
    anchor_ambiguous: bool = False
    saw_occlusion: bool = False
    first_detection: int | None = None
    first_track: int | None = None
    first_same_id: int | None = None
    last_track_id: int | None = None
    first_coverage_ambiguity: int | None = None
    first_attribution_ambiguity: int | None = None
    last_identity_ambiguous: bool = False

    def record(self, index, state, track_id, counts):
        self.end = index
        counts["visible_observations"] += 1
        counts[state] += 1
        if state == "coverage_ambiguous" and self.first_coverage_ambiguity is None:
            self.first_coverage_ambiguity = index - self.start
        if state in ("coverage_ambiguous", "attribution_ambiguous", "identity_ambiguous"):
            if self.first_attribution_ambiguity is None:
                self.first_attribution_ambiguity = index - self.start
            self.last_track_id = None
            self.last_identity_ambiguous = True
        if self.first_detection is None and state not in ("detector_miss", "late_frame", "dropped_frame",
                                                           "coverage_ambiguous"):
            self.first_detection = index - self.start
        if self.first_track is None and (track_id is not None or state == "identity_ambiguous"):
            self.first_track = index - self.start
        if track_id is not None:
            if self.last_track_id is not None and self.last_track_id != track_id:
                counts["identity_change"] += 1
            self.last_track_id = track_id
            self.last_identity_ambiguous = False
            if self.first_same_id is None and track_id == self.anchor_id:
                self.first_same_id = index - self.start
            elif self.anchor_id is not None and track_id != self.anchor_id:
                counts["reappearance_wrong_id_observations"] += 1

    def finish(self, counts, last_index):
        counts["episodes"] += 1
        if self.kind == "left_censored":
            return
        followups = {
            "detection": (self.first_detection, self.first_coverage_ambiguity),
            "track": (self.first_track, self.first_attribution_ambiguity),
        }
        if self.anchor_id is not None:
            followups["same_id"] = (self.first_same_id, self.first_attribution_ambiguity)
            counts["episodes_with_prior_id"] += 1
        if self.anchor_ambiguous:
            counts["episodes_with_ambiguous_prior_id"] += 1
        observed = self.end - self.start
        for label, (delay, ambiguous) in followups.items():
            if ambiguous is not None and (delay is None or ambiguous < delay):
                counts[f"{label}_delay_ambiguous"] += 1
            elif delay is None:
                counts[f"{label}_no_hit"] += 1
            else:
                counts[f"{label}_delay_{delay}"] += 1
            for horizon in HORIZONS:
                if delay is not None and delay <= horizon:
                    disposition = "hit"
                elif ambiguous is not None and ambiguous <= horizon:
                    disposition = "ambiguous"
                elif observed >= horizon:
                    disposition = "miss"
                else:
                    disposition = "sequence_boundary" if self.end == last_index else "visibility_ended"
                counts[f"{label}_within_{horizon}_{disposition}"] += 1


def sequence_metrics(path, predictions):
    originals = sorted(frames(path), key=frame_index)
    indices = [frame_index(item) for item in originals]
    if len(indices) != len(set(indices)):
        raise ValueError(f"Duplicate BDD frame indices in {path.name}")
    counts = defaultdict(Counter)
    coverage = defaultdict(Counter)
    episodes, categories = {}, {}
    for position, (original, row) in enumerate(zip(originals, predictions, strict=True)):
        signature = row["frame"]
        if signature["name"] != original["name"] or signature["index"] != position:
            raise ValueError(f"BDD event coverage or frame order mismatch in {path.name}")
        visible, occluded = observations(original, signature["width"], signature["height"])
        for identity in occluded & episodes.keys():
            episodes[identity].saw_occlusion = True
        states, frame_coverage = outcomes(row, visible)
        for category, value in frame_coverage.items():
            coverage[category].update(value)
        for (identity, category, _), (state, track_id) in zip(visible, states, strict=True):
            if categories.setdefault(identity, category) != category:
                raise ValueError("Ground-truth class changed within a track")
            current = episodes.get(identity)
            population = TRACK_CLASSES[category]
            if current is None or position > current.end + 1:
                anchor = None
                anchor_ambiguous = False
                if current is None:
                    kind = "left_censored" if position == 0 else "newly_visible"
                else:
                    current.finish(counts[(population, current.kind)], len(originals) - 1)
                    anchor = current.last_track_id
                    anchor_ambiguous = current.last_identity_ambiguous
                    kind = "occlusion_marked_reappearance" if current.saw_occlusion else "visibility_gap_reappearance"
                current = VisibleEpisode(kind, category, position, position, anchor, anchor_ambiguous)
                episodes[identity] = current
            current.record(position, state, track_id, counts[(population, current.kind)])
    for episode in episodes.values():
        episode.finish(counts[(TRACK_CLASSES[episode.category], episode.kind)], len(originals) - 1)
    return counts, coverage


def nested_counts(counts):
    result = {}
    for (category, kind), values in sorted(counts.items()):
        result.setdefault(category, {})[kind] = dict(sorted(values.items()))
    return result


def evaluate_events(args):
    header, rows = recorded_results(args.predictions, "tracks")
    manifest = header["manifest"]
    scope = manifest.get("evaluation_scope") or {}
    if (manifest.get("detection_attribution") != 1 or manifest.get("source", {}).get("kind") != "mot"
            or manifest["config"]["frame_stride"] != 1 or scope.get("role") not in ("development", "final")
            or not scope.get("sequences") or scope.get("role") == "final" and not scope.get("final_seal_sha256")):
        raise ValueError("Event evaluation needs attributed native BDD MOT predictions with a formal evaluation scope")
    pending = set(scope["sequences"])
    evidence = scope.get("core_evidence")
    sealed_labels = None
    if evidence is not None or scope["role"] == "final":
        if not isinstance(evidence, dict) or evidence.get("event_protocol") != EVENT_PROTOCOL:
            raise ValueError(f"Event evidence must be sealed for {EVENT_PROTOCOL}")
        sealed_labels = evidence.get("labels_sha256")
        if not isinstance(sealed_labels, dict):
            raise ValueError("Event evidence is missing sealed annotation digests")
    combined = defaultdict(Counter)
    combined_coverage = defaultdict(Counter)
    sequences, label_digests = {}, {}
    sequence_coverage = {}
    for sequence, predictions in groupby(rows, key=lambda item: item["frame"]["sequence"]):
        file_name(sequence, "BDD sequence")
        if sequence not in pending:
            raise ValueError(f"Unexpected or repeated event sequence {sequence}")
        pending.remove(sequence)
        path = Path(args.ground_truth) / f"{sequence}.json"
        label_digests[sequence] = digest_file(path)["sha256"]
        if sealed_labels is not None and sealed_labels.get(sequence) != label_digests[sequence]:
            raise ValueError(f"Annotation changed after sealing {sequence}")
        counts, coverage = sequence_metrics(path, predictions)
        for key, value in counts.items():
            combined[key].update(value)
        for category, value in coverage.items():
            combined_coverage[category].update(value)
        sequences[sequence] = nested_counts(counts)
        sequence_coverage[sequence] = dict(sorted(coverage.items()))
    if pending:
        raise ValueError("Missing predictions for sealed event sequences")
    report = {
        "protocol": EVENT_PROTOCOL, "minimum_iou": MIN_IOU, "horizons_frames": HORIZONS,
        "unit": "native_annotation_frame", "evaluation_scope": scope,
        "predictions_sha256": digest_file(args.predictions)["sha256"], "annotation_sha256": label_digests,
        "by_class": nested_counts(combined), "by_sequence": sequences,
        "detector_coverage": {"by_class": dict(sorted(combined_coverage.items())), "by_sequence": sequence_coverage},
    }
    write_json(args.output, report)
    return report
