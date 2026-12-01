"""Bounded lookahead over order-dependent appearance values."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class CropPath:
    indices: tuple[int, ...] = ()
    marginals: tuple[float, ...] = ()
    total: float = 0.

    def append(self, index, value):
        total = self.total + value
        if not isfinite(total):
            raise ValueError("Nonfinite accumulated crop value")
        return CropPath((*self.indices, index), (*self.marginals, value), total)

    @property
    def order(self):
        # Prefer using fewer crops for the same estimated value.
        return -self.total, len(self.indices), self.indices


@dataclass(frozen=True)
class CropSearchEvidence:
    strategy: str
    status: str
    expansions: int
    model_queries: int
    completed_depth: int
    expected_suffix_value: float | None = None
    optimal_for_model: bool | None = None
    completed_components: int | None = None


@dataclass(frozen=True)
class CropSearch:
    by_depth: tuple[CropPath, ...]
    evidence: CropSearchEvidence

    def best_within(self, capacity):
        return min(self.by_depth[:capacity + 1], key=lambda path: path.order)


def search_crops(candidates, prefix_components, capacity, score, *, width, expansion_limit,
                 has_time=None):
    """Optimize only the optional suffix of a fixed protected admission prefix.

    The score callback reads (candidate, previously selected in component, total
    previously selected). Hence paths ending at the same *set* have identical
    future marginal values and can be merged by their cumulative score. The best
    witnessed path at each depth is retained for dispatch-time budget changes.
    """
    nodes = sorted(candidates, key=lambda item: item.index)
    components = {item.index: item.component for item in nodes}
    if (len(components) != len(nodes) or type(capacity) is not int or capacity < 0
            or type(width) is not int or not 1 <= width <= 32
            or type(expansion_limit) is not int or not 1 <= expansion_limit <= 65_536):
        raise ValueError("Invalid crop lookahead candidates or bounded search controls")
    depth_limit = min(capacity, len(nodes))
    prefix = Counter(prefix_components)
    prefix_length = sum(prefix.values())
    frontier = [CropPath()]
    paths = [CropPath()]
    cached = {}
    expansions = completed_depth = 0
    status = "complete"
    for depth in range(depth_limit):
        next_frontier = {}
        for path in frontier:
            chosen = frozenset(path.indices)
            selected = prefix + Counter(components[index] for index in chosen)
            for candidate in nodes:
                if candidate.index in chosen:
                    continue
                if expansions >= expansion_limit:
                    status = "expansion_limit"
                    break
                if has_time is not None and expansions % 32 == 0 and not has_time():
                    status = "planning_time_limit"
                    break
                key = candidate.index, selected[candidate.component], prefix_length + depth
                expansions += 1
                if key not in cached:
                    value = float(score(candidate, *key[1:]))
                    if not isfinite(value):
                        return CropSearch((), CropSearchEvidence(
                            "beam", "nonfinite_value", expansions, len(cached) + 1, completed_depth,
                        ))
                    cached[key] = value
                if not isfinite(path.total + cached[key]):
                    return CropSearch((), CropSearchEvidence(
                        "beam", "nonfinite_value", expansions, len(cached), completed_depth,
                    ))
                new = path.append(candidate.index, cached[key])
                new_set = chosen | {candidate.index}
                old = next_frontier.get(new_set)
                if old is None or new.order < old.order:
                    next_frontier[new_set] = new
            if status != "complete":
                break
        if not next_frontier:
            break
        frontier = sorted(next_frontier.values(), key=lambda path: path.order)[:width]
        paths.append(frontier[0])
        if status != "complete":
            break
        completed_depth = depth + 1
    return CropSearch(tuple(paths), CropSearchEvidence(
        "beam", status, expansions, len(cached), completed_depth,
    ))
