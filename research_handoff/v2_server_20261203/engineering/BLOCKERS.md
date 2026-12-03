# Blockers and stopped branches

No external data/licence blocker remains for the single-vehicle MOT mainline.

- DINOv3: gated licence, not acquired. DINOv2 used as the licensed backbone.
- RF-DETR native weights: not verified; detector comparison not run. YOLO11n is the
  fixed detector; COCO has no rider class and coverage is reported as a gap.
- Official `bdd100k_det_20_labels.zip` content was mislabelled (2000 jpgs, no
  annotations); replaced by the official `bdd100k_labels.zip` (100k per-image
  DET labels). Keyframe images fetched in parallel.
- Road-wait branch stopped as a negative result: the waiting rule did not change
  actual crops (registered, stress, and greedy workloads). Intervention/effect/
  casebook tasks are SKIPPED_WITH_REASON, not failed infrastructure.
