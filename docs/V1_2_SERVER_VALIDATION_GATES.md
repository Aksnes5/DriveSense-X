# V1.2 server validation gates

Execute model checks only on the authorized A6000. Preserve the model and input hashes, package versions, actual GPU UUID, mixed-precision policy and result files. Treat missing authorizations, data or artifacts as blocked.

| Stage | Evidence |
| --- | --- |
| S0 | Immutable Git checkout, verified source receipts, dependency and GPU checks, enough disk for batches and checkpoints, complete BDD manifest and sealed sequence policy |
| S1 | Native RF-DETR single and batch parity, measured gradient test and FP32/autocast reports. DINOv2/DINOv3 forward and trainable-parameter gradient checks. Original YOLO, BoxMOT and QDTrack gates |
| S2 | RF-DETR BDD train then Lightning resume on local data. DINOv3 crop forward/backward and resume. Mine real cached proposals for both temporal architectures and confirm the expected padded masks, finite gradients and compatible checkpoints |
| S3 | Shared-cache E11/E12 development. Require actual appearance features, scorer calls and nonempty historical visual attention. Report candidate metrics separately from TrackEval |
| S4 | Fixed controls and live E13 with identical source and cadence. Require both real detectors and transitions for dynamic cases. Measure route costs, cold loads, latency tails, memory and cache rates. Compute Pareto using live measurements |
| S5 | V1.1 forecasting and robustness, optional prototypes, E16 ablations, selected final seal and result handoff |

Use `python -m drivesense.validation --list` to enumerate smoke gates. Test RF-DETR `--case rfdetr --variant small --artifact weights/rf-detr-small.pth --resolution 512 --image <approved-jpeg>`. Test DINOv3 `--case dinov3 --mode projection --backbone-path weights/dinov3-vit-local`. Test both `temporal-cross-attention` and `temporal-transformer`, then repeat from the trained artifact. Each command also needs `--execute --device cuda:0 --output <new-json>`.

At the start of each expensive model job use a batch-size pilot. Record wall throughput, input stage timing, allocated and reserved memory, shared GPU telemetry, checkpoint speed and accumulation. Offload optional SAM 2 state, keep one GPU job active, and choose explicit model residency before routing measurements. Verify ONNX output and native Torch parity before any deployment statement. Verify TensorRT in its own dependency profile.

Do not promote a candidate with inactive routing, absent visual history or silent backend substitution. Preserve per-attempt logs. The final split may be evaluated only after the authorized development decision and seal. [Server execution prompt](SERVER_EXECUTION_PROMPT.md)
