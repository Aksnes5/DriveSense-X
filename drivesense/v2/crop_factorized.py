"""Factor the existing linear crop objective into independent competition groups."""

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

from .crop_search import CropPath, CropSearch, CropSearchEvidence


@dataclass
class _Work:
    limit: int
    has_time: Callable[[], bool] | None
    completed: int = 0
    queries: int = 0
    status: str = "complete"

    def step(self):
        if self.completed >= self.limit:
            self.status = "expansion_limit"
        elif self.has_time is not None and self.completed % 32 == 0 and not self.has_time():
            self.status = "planning_time_limit"
        else:
            self.completed += 1
            return True
        return False


def _best(previous, candidate):
    return candidate if previous is None or candidate.order < previous.order else previous


def _group_paths(terms, initial_count, capacity, work):
    """Swapping an inverted slope pair increases value, so sort then select by count."""
    paths = [CropPath()]
    for index, base, slope in sorted(terms, key=lambda term: (term[2], term[0])):
        if len(paths) <= capacity:
            paths.append(None)
        for count in range(len(paths) - 1, 0, -1):
            if not work.step():
                return None
            extension = paths[count - 1].append(index, base + slope * (initial_count + count - 1))
            paths[count] = _best(paths[count], extension)
    return paths


def _merge_paths(current, group, capacity, work):
    """Allocate a shared crop count across groups while holding their optimal orders."""
    merged = [None] * min(capacity + 1, len(current) + len(group) - 1)
    for left_count, left in enumerate(current):
        for right_count, right in enumerate(group[:capacity - left_count + 1]):
            if not work.step():
                return None
            joined = CropPath(left.indices + right.indices, left.marginals + right.marginals, left.total + right.total)
            if not isfinite(joined.total):
                raise ArithmeticError
            merged[left_count + right_count] = _best(merged[left_count + right_count], joined)
    return merged


def search_linear_crops(candidates, prefix_components, capacity, terms, global_slope, *, expansion_limit,
                        has_time=None):
    """Solve a linear marginal objective through grouping and count allocation.

    ``terms(candidate)`` returns the zero-count intercept and the coefficient of
    the previously selected count in its competition group. The remaining term
    is ``global_slope * total_selected``. At fixed final cardinality its sum is
    constant, so a count DP can optimize group values before adding it back.
    Each uncapped completed state transition solves the fitted objective. A
    truncated search returns a feasible best witness with no optimality claim.
    """
    nodes = sorted(candidates, key=lambda item: item.index)
    if (len({candidate.index for candidate in nodes}) != len(nodes) or type(capacity) is not int or capacity < 0
            or type(expansion_limit) is not int or not 1 <= expansion_limit <= 65_536):
        raise ValueError("Invalid factorized crop search inputs")
    prefix = Counter(prefix_components)
    prefix_length = sum(prefix.values())
    capacity = min(capacity, len(nodes))
    work = _Work(expansion_limit, has_time)
    groups = defaultdict(list)
    best_single = None
    paths = [CropPath()]
    finished_groups = 0

    def evidence(status, depth, *, complete):
        return CropSearchEvidence("factorized", status, work.completed, work.queries, depth,
                                  optimal_for_model=complete, completed_components=finished_groups)

    if not capacity:
        return CropSearch(tuple(paths), evidence("complete", 0, complete=True))
    try:
        if not isfinite(global_slope):
            raise ArithmeticError
        for candidate in nodes:
            if not work.step():
                break
            base, slope = terms(candidate)
            work.queries += 1
            if not isfinite(base) or not isfinite(slope):
                raise ArithmeticError
            component = candidate.component
            groups[component].append((candidate.index, base, slope))
            single = CropPath().append(candidate.index, base + slope * prefix[component])
            best_single = _best(best_single, single)

        if work.status == "complete" and capacity > 1:
            for component, group in sorted(groups.items()):
                local = _group_paths(group, prefix[component], capacity, work)
                if local is None:
                    break
                merged = _merge_paths(paths, local, capacity, work)
                if merged is None:
                    break
                paths = merged
                finished_groups += 1

        if best_single is not None:
            if len(paths) == 1:
                paths.append(best_single)
            else:
                paths[1] = _best(paths[1], best_single)
        applied = []
        for path in paths:
            adjusted = CropPath()
            for position, (index, marginal) in enumerate(zip(path.indices, path.marginals, strict=True), prefix_length):
                adjusted = adjusted.append(index, marginal + global_slope * position)
            applied.append(adjusted)
    except (ArithmeticError, ValueError):
        return CropSearch((), evidence("nonfinite_value", 0, complete=False))
    complete = work.status == "complete"
    verified_depth = len(applied) - 1 if complete else int(work.queries == len(nodes))
    return CropSearch(tuple(applied), evidence(work.status, verified_depth, complete=complete))
