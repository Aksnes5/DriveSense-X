"""Sparse, frame-local candidate components and two-axis competition."""

from collections import defaultdict
from heapq import heappop, heappush

import numpy as np

from ..tracking.association import assign


GROUP_FORMAT = "frame-components-v1"


def connected_components(pairs):
    """Group existing edges through shared tracks/detections without making new edges."""
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for track, detection in pairs:
        parent[root((1, detection))] = root((0, track))
    components = defaultdict(list)
    for index, (track, _) in enumerate(pairs):
        components[root((0, track))].append(index)
    return list(components.values())


class ComponentReservoir:
    """Keep seeded priorities subject to an edge budget. Never split a component."""

    def __init__(self, capacity, edge_limit, seed):
        if type(capacity) is not int or type(edge_limit) is not int or min(capacity, edge_limit) < 1:
            raise ValueError("Component sampling budgets must be positive integers")
        self.capacity, self.edge_limit = capacity, min(capacity, edge_limit)
        self.rng = np.random.default_rng(seed)
        self.heap = []
        self.edges = self.seen = self.seen_edges = 0
        self.oversize = self.oversize_edges = 0

    def add(self, size, materialize):
        self.seen += 1
        self.seen_edges += size
        if size > self.edge_limit:
            self.oversize += 1
            self.oversize_edges += size
            return
        priority = self.rng.random()
        if self.edges + size > self.capacity and priority > -self.heap[0][0]:
            return
        heappush(self.heap, (-priority, self.seen, size, materialize()))
        self.edges += size
        while self.edges > self.capacity:
            self.edges -= heappop(self.heap)[2]

    def retained(self):
        return [payload for _, _, _, payload in sorted(self.heap, key=lambda item: item[1])]

    def audit(self):
        return {
            "components_seen": self.seen, "edges_seen": self.seen_edges,
            "components_retained": len(self.heap), "edges_retained": self.edges,
            "oversize_components_excluded": self.oversize, "oversize_edges_excluded": self.oversize_edges,
            "capacity_components_excluded": self.seen - self.oversize - len(self.heap),
            "capacity_edges_excluded": self.seen_edges - self.oversize_edges - self.edges,
            "partial_components_retained": 0,
        }


def validate_groups(keys, component, trusted, labels, sequences):
    size = len(labels)
    if (keys.shape != (size, 5) or keys.dtype.kind not in "iu" or component.shape != (size,)
            or component.dtype.kind not in "iu" or trusted.shape != (size,) or trusted.dtype != np.bool_
            or np.any(keys < 0) or np.any(component < 0) or np.any(keys[:, 0] >= len(sequences))
            or np.any(keys[:, 2] != 0) or np.any(keys[:, 3] < 1) or np.any((labels == 1) & ~trusted)):
        raise ValueError("Invalid temporal competition keys, labels or scope")
    rows, cols, frames, edges = {}, {}, {}, set()
    members = defaultdict(list)
    for index, (key, group) in enumerate(zip(keys.tolist(), component.tolist())):
        frame, track, detection = tuple(key[:3]), key[3], key[4]
        edge = (*frame, track, detection)
        if (edge in edges or frames.setdefault(group, frame) != frame
                or rows.setdefault((*frame, track), group) != group
                or cols.setdefault((*frame, detection), group) != group):
            raise ValueError("Duplicate edge or split/cross-frame competition component")
        edges.add(edge)
        members[group].append(index)
    for indices in members.values():
        if len(connected_components(keys[indices, 3:5].tolist())) != 1:
            raise ValueError("Disconnected edges in a competition component")
    return list(members.values())


def competition_groups(keys, trusted, labels):
    directions = [defaultdict(list), defaultdict(list)]
    for index in np.flatnonzero(trusted).tolist():
        for direction, column in enumerate((3, 4)):
            key = tuple(keys[index, [0, 1, 2, column]])
            directions[direction][key].append(index)
    result = []
    for axis in directions:
        groups = []
        for indices in axis.values():
            positives = [index for index in indices if labels[index] == 1]
            negatives = [index for index in indices if labels[index] == 0]
            if len(positives) == 1 and negatives:
                groups.append((positives[0], negatives))
        result.append(groups)
    return result


def component_batches(components, batch_size, seed):
    """Use the same seeded, whole-component batch order for both objectives."""
    if batch_size < max(map(len, components), default=1):
        raise ValueError("Batch size must fit a complete retained competition component")
    batches, batch = [], []
    for index in np.random.default_rng(seed).permutation(len(components)):
        rows = components[index]
        if len(batch) + len(rows) > batch_size:
            batches.append(batch)
            batch = []
        batch.extend(rows)
    if batch:
        batches.append(batch)
    return batches


def ranking_loss(torch, logits, groups, margin, temperature):
    # An empty direction is a differentiable zero, and always gets half the weight.
    zero = logits[:0].sum()
    losses = []
    for direction in groups:
        terms = []
        for pos, negatives in direction:
            differences = (logits[negatives] - logits[pos] + margin) / temperature
            terms.append(torch.logsumexp(torch.cat((logits.new_zeros(1), differences)), dim=0))
        losses.append(torch.stack(terms).mean() if terms else zero)
    return (losses[0] + losses[1]) / 2


def competition_metrics(keys, trusted, labels, scores, components, limit):
    report = {}
    for name, groups in zip(("row", "column"), competition_groups(keys, trusted, labels)):
        ranks, margins = [], []
        for pos, negatives in groups:
            # Count a tie conservatively as competition, never an arbitrary Top-1 hit.
            ranks.append(1 + int(np.count_nonzero(scores[negatives] >= scores[pos])))
            margins.append(float(scores[pos] - scores[negatives].max()))
        report[name] = {"groups": len(ranks), "positives": len(ranks), "negatives": sum(len(n) for _, n in groups),
                        "mean_rank": float(np.mean(ranks)) if ranks else None,
                        "top_1": ranks.count(1) / len(ranks) if ranks else None,
                        "mean_score_margin": float(np.mean(margins)) if margins else None}
    correct = incorrect = unassigned_positive = 0
    for indices in components:
        tracks = {key: index for index, key in enumerate(sorted(set(keys[indices, 3].tolist())))}
        detections = {key: index for index, key in enumerate(sorted(set(keys[indices, 4].tolist())))}
        costs = np.full((len(tracks), len(detections)), np.inf)
        edge_indices = {}
        for index in indices:
            edge = tracks[keys[index, 3]], detections[keys[index, 4]]
            costs[edge] = 1 - scores[index]
            edge_indices[edge] = index
        chosen = [edge_indices[edge] for edge in assign(costs, limit)]
        hits = int(labels[chosen].sum())
        correct += hits
        incorrect += len(chosen) - hits
        unassigned_positive += int(labels[indices].sum()) - hits
    report["retained_assignment"] = {
        "correct_edges": correct, "incorrect_edges": incorrect, "positive_edges_not_chosen": unassigned_positive,
        "accuracy_on_chosen_edges": correct / (correct + incorrect) if correct + incorrect else None,
    }
    return report
