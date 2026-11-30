"""Bounded, quality-aware per-track appearance memory."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .types import unit_embedding


MEMORY_POLICIES = ("latest", "ema", "fifo", "quality", "diversity")


@dataclass(frozen=True)
class MemoryItem:
    embedding: np.ndarray
    quality: float
    timestamp: float
    confidence: float
    reliability: float


@dataclass(frozen=True)
class AppearanceEvidence:
    similarity: float
    consistency: float
    reliability: float
    source: str


class AppearanceMemory:
    def __init__(
        self, policy="diversity", capacity=6, half_life=4.0, update_interval=0.0,
        min_quality=.30, redundancy=.95, ema_alpha=.85, top_k=3,
    ):
        if policy not in MEMORY_POLICIES:
            raise ValueError(f"Unknown memory policy: {policy}")
        if type(capacity) is not int or capacity < 1 or type(top_k) is not int or top_k < 1:
            raise ValueError("Memory capacity and retrieval size must be positive integers")
        if not isfinite(half_life) or half_life <= 0 or not isfinite(update_interval) or update_interval < 0:
            raise ValueError("Memory half-life must be positive and update interval nonnegative")
        if not all(0 <= value <= 1 for value in (min_quality, redundancy, ema_alpha)):
            raise ValueError("Memory weights must be in [0, 1]")
        self.policy = policy
        self.capacity = capacity
        self.half_life = half_life
        self.update_interval = update_interval
        self.min_quality = min_quality
        self.redundancy = redundancy
        self.ema_alpha = ema_alpha
        self.top_k = top_k
        self._items: list[MemoryItem] = []
        self.last_update: float | None = None
        self.pending: MemoryItem | None = None

    @property
    def items(self) -> tuple[MemoryItem, ...]:
        return tuple(self._items)

    def clear(self) -> None:
        self._items.clear()
        self.last_update = None
        self.pending = None

    def _weight(self, item: MemoryItem, timestamp: float) -> float:
        decay = 2.0 ** (-max(0.0, timestamp - item.timestamp) / self.half_life)
        return item.quality * item.reliability * decay

    def admit(self, embedding, quality: float, timestamp: float, confidence=1.0, reliability=1.0) -> bool:
        if not isfinite(timestamp) or not all(0 <= value <= 1 for value in (quality, confidence, reliability)):
            raise ValueError("Invalid appearance timestamp or weights")
        if self.last_update is not None and timestamp - self.last_update < self.update_interval:
            return False
        if quality < self.min_quality:
            return False
        vector = unit_embedding(embedding)
        if self._items and self._items[0].embedding.shape != vector.shape:
            raise ValueError("Embedding dimension changed for an existing track")
        item = MemoryItem(vector, quality, timestamp, confidence, reliability)
        if self.policy == "latest":
            self._items[:] = [item]
        elif self.policy == "ema":
            if self._items:
                previous = self._items[0]
                blended = self.ema_alpha * previous.embedding + (1 - self.ema_alpha) * vector
                if not np.any(blended):
                    return False
                item = MemoryItem(unit_embedding(blended), quality, timestamp, confidence, reliability)
            self._items[:] = [item]
        elif self.policy == "fifo":
            self._items.append(item)
            self._items[:] = self._items[-self.capacity:]
        elif self.policy == "quality":
            self._items.append(item)
            self._items.sort(key=lambda entry: (-self._weight(entry, timestamp), -entry.timestamp))
            self._items[:] = self._items[:self.capacity]
            if not any(entry is item for entry in self._items):
                return False
        elif not self._select_diverse(item):
            return False
        self.last_update = timestamp
        return True

    def _select_diverse(self, item: MemoryItem) -> bool:
        if not self._items:
            self._items.append(item)
            return True
        similarities = np.array([other.embedding @ item.embedding for other in self._items])
        position = int(similarities.argmax())
        if similarities[position] >= self.redundancy:
            kept = self._items[position]
            if self._weight(item, item.timestamp) < self._weight(kept, item.timestamp):
                return False
            self._items[position] = item
            return True
        candidates = self._items + [item]
        if len(candidates) <= self.capacity:
            self._items[:] = candidates
            return True
        embeddings = np.stack([candidate.embedding for candidate in candidates])
        cosine = embeddings @ embeddings.T
        np.fill_diagonal(cosine, -1)
        novelty = 1 - np.clip(cosine.max(axis=1), 0, 1)
        utilities = np.array([self._weight(entry, item.timestamp) for entry in candidates]) * (.5 + .5 * novelty)
        drop = int(utilities.argmin())
        if drop == len(self._items):
            return False
        self._items[:] = [entry for index, entry in enumerate(candidates) if index != drop]
        return True

    def compare(self, embedding, timestamp: float) -> AppearanceEvidence | None:
        if not self._items:
            return None
        query = unit_embedding(embedding)
        if self._items[0].embedding.shape != query.shape:
            raise ValueError("Query embedding dimension differs from the memory dimension")
        weights = np.array([self._weight(item, timestamp) for item in self._items])
        if not np.any(weights > 0):
            return None
        cosine = np.clip(np.array([item.embedding @ query for item in self._items]), -1, 1)
        scores = (cosine + 1) / 2
        order = np.argsort(-(scores + .20 * weights), kind="stable")[:self.top_k]
        best = int(order[0])
        retained = order[weights[order] > 0]
        consistency = float(np.average(scores[retained], weights=weights[retained])) if len(retained) else float(scores[best])
        source = self.policy if self.policy == "ema" else ("historical" if self._items[best].timestamp < self.last_update else "latest")
        return AppearanceEvidence(float(scores[best]), consistency, float(weights[best]), source)
