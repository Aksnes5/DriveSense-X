# Architecture

~~~mermaid
flowchart LR
    A[Video or image sequence] --> B[Ordered decoder and bounded prefetch]
    B --> C[Detector policy or verified detection cache]
    C --> D[Motion and sparse appearance scheduling]
    D --> E[Track memory and association]
    E --> F[JSONL results and optional video]
    E --> G[Image-plane forecasting]
    G --> F
    F --> H[TrackEval and experiment reports]
~~~

| Boundary | Contract | Implementation |
| --- | --- | --- |
| Frame | Contiguous host RGB `uint8[H,W,3]`, sequence key, zero-based source position, timestamp in seconds | `drivesense/core.py` and `sources.py` |
| Detection and Track | Host half-open `xyxy` pixel coordinates, zero-based class IDs, confidence in [0,1], optional unit-length float32 embedding, track IDs local to each sequence | `tracking/types.py` |
| Detector | List of frames to one detection list per frame. Ultralytics receives contiguous BGR internally. | `detectors.py` |
| Appearance | Crop boxes and RGB frame to `float32[N,D]` normalized descriptors. Model batches are RGB `float[N,3,H,W]` normalized in the crop adapter. | `learning/appearance.py` and `deployment.py` |
| Motion and association | Constant-velocity state with covariance, time-aware prediction, uncertainty gating, candidate features, optional same-identity probabilities, rectangular assignment with unmatched costs | `tracking/motion.py` and `tracking/association.py` |
| Memory and budget | Bounded per-track descriptors, admission and retrieval by quality/diversity, half-life, extraction counts, and age-based reuse | `tracking/memory.py` and `tracking/scheduling.py` |
| Baselines | BoxMOT adapter and isolated QDTrack subprocess with local checkpoint paths | `baselines/` |
| Outputs | Versioned JSONL, model digests, precision, frame ordering, runtime JSON, optional annotated MP4 and TrackEval-compatible format | `runtime.py` and `evaluation.py` |

The tracker processes high-confidence observations first and uses a stricter second stage for low-confidence observations. Missing features, occlusion, variable time steps and empty frames can all reach the same association entry point. Crop quality scores and the phase-correlation option are based on image observations. Camera compensation updates the prediction before association. Memory and scheduling reset on sequence boundaries.

The detector policy can use fixed-size batches plus bounded asynchronous image preparation. Model switching, adaptive resolution and live timing feedback operate one frame at a time so each decision uses the previous frame. Running two detectors can increase resident memory. The artifact provenance records source options and model hashes.

The appearance and association modules train from MOT annotations. Identities are scoped by video and split. The learned association model consumes the same candidate feature representation as the tracker. Ground-truth-derived perturbed observations provide supervised identity targets.

## V1.2 appearance and detector routing

The detector factory normalizes native YOLO, RT-DETR and RF-DETR into the same source-pixel interface. Online routing selects exactly one backend per frame, independent of forecasting and feature cadence. The temporal tracker keeps motion, IDs and disjoint appearance banks when a refresh encoder changes embedding spaces. The learned association checkpoint binds its appearance SHA and split; its token-level paths share the existing one-to-one assignment and rejection rules. [Routing](CROSS_ARCHITECTURE_ROUTING.md) · [Temporal attention](TEMPORAL_ATTENTION_ASSOCIATION.md)
