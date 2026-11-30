# Known limitations

- Real BDD100K input, packaged weight formats and time/accuracy measurements require server validation. The historical BDD100K 2020 label links can be unavailable. The scripts support locally acquired archives and authorized replacement URLs.
- The independent tracker currently uses image-plane boxes and optional translation-only phase correlation. BoxMOT baselines offer their upstream camera-motion methods. Motion or forecasting outputs are pixels/seconds for perception experiments.
- Association training supports jittered annotations and verified YOLO proposals. Ambiguous and contaminated histories are excluded from supervision. Real proposal distribution, tuning robustness and transfer to the final MOT partition remain `SERVER_VALIDATION_PENDING`.
- V1 detection caches must be regenerated as v2. Older appearance ONNX exports need to be re-exported to carry training metadata for formal visual runs.
- The final seal checks the declared configuration and artifacts against a saved local record. It depends on retaining that record before viewing final labels or metrics.
- The asynchronous producer prefetches frame decoding and controlled preprocessing. GPU inference, tracking and serialization preserve source order. The implementation measures batch streams within a sequence. Cross-stream GPU multiplexing and a custom native GPU pipeline are optional extensions.
- The inference memory threshold is based on reported free GPU memory. Backend allocations and model residency depend on the runtime. Native BoxMOT profiling, GPU parity and TensorRT engine validation remain server work.
- DINOv2 fine-tuning and export depend on the pinned Torch/Transformers environment and a local backbone artifact. The optional OSNet dependency has a separate installation path. Original QDTrack runs in a legacy environment isolated from the main project.
- Optional extensions still outside the current delivery include LoRA, a web dashboard and a DriveSense-X C++ runtime. KITTI uses a separate image-plane protocol, and current forecasts do not use calibrated 3D ground truth.
