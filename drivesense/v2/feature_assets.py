"""Content-addressed CPU storage for explicitly identified appearance vectors."""

import base64
from hashlib import sha256
from pathlib import Path
import math
import os
import re
from tempfile import TemporaryDirectory

import numpy as np

from drivesense.datasets.common import json_line, read_json, write_json


SCHEMA = "drivesense-v2.4-crop-embedding-v1"


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _key(identity):
    return sha256(json_line(identity).encode()).hexdigest()


def identity(*, image_sha256, bbox, crop, encoder, weights_sha256, projection_sha256, preprocess,
             precision, dimension, normalization="l2"):
    """The caller supplies the original RGB frame digest and the actual input crop pixels."""
    if not _sha(image_sha256) or not _sha(weights_sha256) or (
        projection_sha256 is not None and not _sha(projection_sha256)
    ):
        raise ValueError("Frame, encoder, and optional projection require SHA-256 identities")
    if (len(bbox) != 4 or any(not math.isfinite(x) for x in bbox) or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]
            or not isinstance(crop, np.ndarray) or crop.dtype != np.uint8 or crop.ndim != 3
            or crop.shape[-1] != 3 or not crop.size):
        raise ValueError("Expected nonempty RGB uint8 crop and finite xyxy coordinates")
    if (not encoder or not preprocess or precision not in ("fp32", "fp16", "bf16")
            or type(dimension) is not int or dimension < 1 or normalization not in ("l2", "none")):
        raise ValueError("Missing appearance preprocessing, dimensions or numeric contract")
    return {"schema": SCHEMA, "image_sha256": image_sha256, "bbox": list(map(float, bbox)),
            "crop_pixel_sha256": sha256(np.ascontiguousarray(crop)).hexdigest(), "crop_shape": list(crop.shape),
            "encoder": encoder, "weights_sha256": weights_sha256, "projection_sha256": projection_sha256,
            "preprocess": preprocess, "precision": precision, "dimension": dimension,
            "normalization": normalization, "storage_dtype": "<f4"}


def _vector(spec, vector):
    value = np.ascontiguousarray(vector, dtype="<f4")
    if value.shape != (spec["dimension"],) or not np.isfinite(value).all():
        raise ValueError("Feature dimension or finite-value check failed")
    if spec["normalization"] == "l2" and not np.isclose(np.linalg.norm(value), 1., atol=1e-4, rtol=0.):
        raise ValueError("Feature disagrees with the declared L2 normalization")
    return value


class FeatureStore:
    def __init__(self, root):
        self.root = Path(root)

    def path(self, spec):
        key = _key(spec)
        return self.root / key[:2] / f"{key}.json"

    def get(self, spec):
        path = self.path(spec)
        if not path.is_file():
            return None
        body = read_json(path)
        if body.get("identity") != spec:
            raise ValueError("Stored feature identity mismatch")
        raw = base64.b64decode(body["vector"], validate=True)
        if sha256(raw).hexdigest() != body["vector_sha256"]:
            raise ValueError("Stored feature vector is corrupt")
        return _vector(spec, np.frombuffer(raw, dtype="<f4")).copy()

    def lookup(self, specs):
        hits, missing, corrupt = {}, [], {}
        for spec in specs:
            key = _key(spec)
            try:
                found = self.get(spec)
            except (ValueError, KeyError, OSError) as exc:
                corrupt[key] = str(exc)
                continue
            if found is None:
                missing.append(key)
            else:
                hits[key] = found
        return {"hits": hits, "missing": missing, "corrupt": corrupt}

    def put(self, spec, vector):
        raw = _vector(spec, vector).tobytes()
        path = self.path(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent, prefix=".feature-") as temporary:
            staging = Path(temporary) / "vector.json"
            write_json(staging, {"identity": spec, "vector_sha256": sha256(raw).hexdigest(),
                                 "vector": base64.b64encode(raw).decode("ascii")})
            try:
                os.link(staging, path)
            except FileExistsError:
                previous = self.get(spec)
                if previous is None or previous.tobytes() != raw:
                    raise ValueError("Another vector already occupies this feature identity")
        return path
