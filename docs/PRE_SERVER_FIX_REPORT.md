# Pre-server fix report

| Root cause | Fix | Regression evidence |
| --- | --- | --- |
| Null appearance and implicit learned fallback | Explicit run profiles plus loaded artifact and executed-module checks. Demo can opt into the heuristic fallback. | E3/E4/E5/E9 reject missing artifacts, visual output rejects zero extraction, learned mismatch is rejected. |
| Cache v1 dropped paths without comparing model identity | Cache v2 verifies detector SHA and backend or a trusted cache pin, exact preprocessing contract and ordered RGB hashes. | Different weights with identical options, wrong backend, stale version, source swap, precision and tamper failures. |
| Jittered labels omitted detector errors; previous tracks could be relabeled after an ID switch | Real YOLO cache mining with class-aware one-to-one matching, raw identity verification, hard negatives and quarantined track histories. Preserve jittered training as a control. | Duplicate, crowd, class error, false-positive, missed observation, empty frame and contaminated-anchor cases. |
| Model selection and final reporting used the same validation population | Explicit disjoint sequence roles. Learned checkpoint binds its policy and final MOT requires a predeclared seal. | Overlap and post-seal artifact mutation rejection. |
| BDD detection validation can contain stills from final MOT videos | Exclude those sequence IDs at YOLO conversion, verify the export at training time and apply the same exclusion to development AP. | Synthetic DET export drops a final MOT keyframe and retains the development keyframe. |
| One failure stopped a matrix, and replay throughput looked like live FPS | Separate case statuses and replay FPS, recoverable ordered server jobs with per-attempt resource and log records. | Sibling run survives failure, selective retry and GPU occupancy blocking. |
| Backend, metric loss and resume paths accepted silent mismatches | Strict backend/device checks, valid metric anchors, recorded resume protocol and actual server gates. | CPU boundary tests and gate CLI checks. Real model execution and accelerator parity remain server work. |

The Windows suite passed 79 tests and 18 subtests. One optional PyTorch test was skipped. The experiment planner resolved 46 cases, shell syntax checks passed, and the stage and model gate entry points were inspected without executing models. Regression tests use synthetic inputs. [Server validation gates](SERVER_VALIDATION_GATES.md) · [Pre-server audit](PRE_SERVER_AUDIT.md)
