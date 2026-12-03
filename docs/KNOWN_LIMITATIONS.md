# Known limitations

- Real BDD100K input, packaged weight formats and time/accuracy measurements require server validation. The historical BDD100K 2020 label links can be unavailable. The scripts support locally acquired archives and authorized replacement URLs.
- The independent tracker currently uses image-plane boxes and optional translation-only phase correlation. BoxMOT baselines offer their upstream camera-motion methods. Motion or forecasting outputs are pixels/seconds for perception experiments.
- Association training supports jittered annotations and verified proposals from fixed YOLO or RF-DETR caches. Ambiguous and contaminated histories are excluded from supervision. Real proposal distribution, tuning robustness and transfer to the final MOT partition remain `SERVER_VALIDATION_PENDING`.
- V1 detection caches must be regenerated as v2. Older appearance ONNX exports need to be re-exported to carry training metadata for formal visual runs.
- The final seal checks the declared configuration and artifacts against a saved local record. It depends on retaining that record before viewing final labels or metrics.
- The asynchronous producer prefetches frame decoding and controlled preprocessing. GPU inference, tracking and serialization preserve source order. The implementation measures batch streams within a sequence. Cross-stream GPU multiplexing and a custom native GPU pipeline are optional extensions.
- The inference memory threshold is based on reported free GPU memory. Backend allocations and model residency depend on the runtime. Native BoxMOT profiling, GPU parity and TensorRT engine validation remain server work.
- DINOv2 fine-tuning and export depend on the pinned Torch/Transformers environment and a local backbone artifact. The optional OSNet dependency has a separate installation path. Original QDTrack runs in a legacy environment isolated from the main project.
- Optional extensions still outside the current delivery include LoRA, a web dashboard and a DriveSense-X C++ runtime. KITTI uses a separate image-plane protocol, and current forecasts do not use calibrated 3D ground truth.

## V1.2 constraints

- Native RF-DETR evaluation requires supported local PyTorch artifacts. Standalone RF ONNX and TensorRT export paths need parity testing. Forced native FP16 is disabled.
- DINOv3 supports ViT artifacts. DINOv3 ConvNeXt and LoRA require further design and validation.
- Rooted fixed-model training traces and the chosen causal features provide a per-frame learning proxy. Long-horizon ID gains, alternate detector bias, calibration quality and GPU memory trade-offs require empirical verification.
- Typed appearance banks are deliberately disjoint. A learned scorer remains bound to one appearance space.
- Shared ROI reuse and SAM 2 clip propagation remain standalone probes. Cross-model shared identity optimization, online mask-assisted recovery and formal E14/E15 comparisons are unavailable. [V1.2 gates](V1_2_SERVER_VALIDATION_GATES.md)

## V2 road reservation diagnostics

- Shared-state intervention estimates apply to pre-existing confirmed identities with trusted detector matches. Report the detector coverage and uncertain or missing supervision alongside the estimates. Use annotation-led road service episodes for population coverage and first sightings.
- Shared-state replay uses declared budgets and fixed single-crop appearance. Overlapping windows reuse observations and can share identities. Report sequence support and measure latency, VRAM, and timely delivery in separate paced runs of the chosen whole configuration.
- The sequence effect report describes the registered set of changed-action windows with equal crop counts. The bootstrap treats the registered videos as clusters. Common footage or capture conditions can create dependence across videos. Retain coverage, per-sequence effects and leave-one-sequence-out results when interpreting the signal.
- The annotation-led slices use visible image-plane MOT boxes and metadata in the original frame records. Shared counts and detector-linked counts describe the registered native windows. Development verification reconstructs trusted proposal links from the original cache, crop index, and supervision thresholds. Detector recall and deployment delivery rates use the existing annotation-led event evaluation and paced experiment protocols.
- The cache-frame fingerprint binds the input image digest, frame signature, and ordered proposals recorded by Cache V2. Branch inputs and tracker state digests remain replay witnesses. Re-executing the tracker is the separate check for model and state behavior.
- The road wait casebook selects examples within a registered endpoint. It shows crop and memory receipts and track outcomes only where both branches were recorded. An absent trusted detector link or frozen-ID pair leaves that attribution unresolved. Use the full support, uncertainty, and separate paced measurements for conclusions about a candidate.
- The path audit covers eligible window and identity pairs through one registered native offset. Overlapping windows can count the same road user several times. An interval without a trusted pair leaves identity continuity unknown. First observed timing and the order of paired deviations are descriptive and use native frames.
