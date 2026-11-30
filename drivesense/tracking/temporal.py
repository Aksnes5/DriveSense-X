"""Pack causal track appearance history for supervised cross-attention."""

import numpy as np

TOKEN_FIELDS = ("relative_age", "quality", "confidence", "reliability", "normalized_vx", "normalized_vy")
TOKEN_METADATA = len(TOKEN_FIELDS)


def temporal_pair(items, embedding, timestamp, slots, dimension, observed=()):
    query = np.zeros(dimension, dtype=np.float32)
    tokens = np.zeros((slots, dimension + TOKEN_METADATA), dtype=np.float32)
    valid = np.zeros(slots, dtype=bool)
    if embedding is not None:
        query[:] = embedding
        history = sorted(items, key=lambda item: item.timestamp, reverse=True)[:slots]
        for index, item in enumerate(history):
            tokens[index, :dimension] = item.embedding
            age = max(0., timestamp - item.timestamp)
            earlier = [(time, box) for time, box in observed if time <= item.timestamp][-2:]
            vx, vy = 0., 0.
            if len(earlier) == 2:
                (prev_t, prev), (now_t, now) = earlier
                elapsed = max(.01, now_t - prev_t)
                dx = (now[0] + now[2] - prev[0] - prev[2]) / (2 * (now[2] - now[0]) * elapsed)
                dy = (now[1] + now[3] - prev[1] - prev[3]) / (2 * (now[3] - now[1]) * elapsed)
                vx, vy = np.clip((dx, dy), -1., 1.)
            tokens[index, dimension:] = age / (1. + age), item.quality, item.confidence, item.reliability, vx, vy
            valid[index] = True
    return query, tokens, valid
