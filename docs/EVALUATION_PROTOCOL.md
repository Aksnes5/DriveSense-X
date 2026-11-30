# Evaluation protocol

## Tracking

The MOT run emits one prediction entry for each frame, including empty frames. `evaluate-mot` checks the exact sequence names, frame names, order and coverage. It normalizes raw BDD validation annotations and predictions for pinned TrackEval. Crowd boxes and distractor categories remain available to the dataset reader. TrackEval produces HOTA, DetA, AssA, IDF1, MOTA and ID switches. Fraction-valued scores are stored in the evaluator scale, and ID switches are counts. A frame-stride experiment samples the same timeline in ground truth and predictions. Use the unmodified official split for benchmark reporting and label sampled timelines as robustness tests. [TrackEval BDD format](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/docs/BDD100k-format.txt)

~~~bash
python -m drivesense evaluate-mot --ground-truth "$RAW/labels/box_track_20/val" \
  --predictions artifacts/mot-val.tracks.jsonl --output artifacts/mot-val.metrics.json
~~~

For QDTrack, pass the baseline run's `predictions/` folder. It uses validated per-sequence BDD JSON. The wrapper maps newer/older schema fields and supplies legacy NumPy dtype names inside the pinned evaluator modules. Source files in the pinned archive stay untouched.

## Offline visible events

Use `evaluate-events` with native-stride, attribution-enabled MOT predictions and their original annotations. The `bdd-mot-visible-events-v2` report records class-gated maximum coverage at IoU ≥ 0.5 and uses total IoU to break coverage ties. If equally optimal assignments disagree on whether an individual object has coverage, its event attribution is unresolved. If they only disagree on the track stage or ID, detection coverage is still known. Use `detector_coverage` for class and sequence totals over timely or unpaced observations. Compare events under one protocol version. [Geometry example, denominators and seal compatibility](P0_EVENT_EVALUATION_CORRECTION.md)

## Detection and conditions

~~~bash
python -m drivesense cache-detections --config configs/detection.bdd.example.json \
  --source "$RAW/images/100k/val" --source-kind sequence --output artifacts/det-val.jsonl
python -m drivesense evaluate-detection --ground-truth "$RAW/labels/det_20/det_val.json" \
  --predictions artifacts/det-val.jsonl --cache-pin artifacts/det-val.jsonl.pin.json \
  --split-policy "$POLICY" --group-by timeofday weather scene --output artifacts/det-val.metrics.json
~~~

This command runs COCO bbox AP on BDD2020 boxes using COCO crowd treatment. Compare nighttime and daytime through `timeofday`, rain through `weather` and road environments through `scene`. The report identifies the original annotation and prediction digests and the number of images in each group. For a published official-leaderboard reproduction, use the corresponding release's official evaluator and document differences from COCO AP. [BDD box conversion notes](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst) · [COCO API](https://github.com/cocodataset/cocoapi)

## Appearance, robustness and forecasting

ReID uses image retrieval metrics on held-out sequence IDs. Learned matching is evaluated on held-out positive and competing negative candidates. Keep training and validation feature indexes separate. For robustness tests, seed transformations per original frame ID and repeat the same input/perturbation recipe across variants. Label such data as controlled distortions. Reserve synthetic fixtures for correctness tests.

Forecasting ADE and FDE are measured in pixel coordinates on eligible held-out contiguous windows. Report coverage and per-call latency alongside ADE/FDE. A value of zero on a constant-velocity synthetic fixture is an implementation check.
