# CV evidence mapping

| Candidate description | Source evidence | Local validation | Real experiment evidence |
| --- | --- | --- | --- |
| Designed modular video-perception and reproducible evaluation tooling | `core.py`, `runtime.py`, `experiments.py`, `evaluation.py`, `docs/ARCHITECTURE.md` | Synthetic ordered pipeline and TrackEval invocation | Pending |
| Implemented uncertainty-aware multi-object association with bounded temporal embeddings | `tracking/association.py`, `tracking/memory.py`, `tracking/tracker.py` | CPU geometry, memory, candidate gates and ID lifecycle tests | E3/E4/E9 pending |
| Implemented adaptive appearance extraction and ordered detector batching | `tracking/scheduling.py`, `runtime.py`, `sources.py` | Timing and ordered-batch smoke tests | E5 FPS and feature count pending |
| Built supervised vehicle appearance and learnable association workflows | `learning/appearance.py`, `learning/training.py`, `learning/association.py` | Identity scope, preprocessing and candidate generation tests | Training, retrieval and downstream MOT validation pending |
| Integrated original BoxMOT and QDTrack baselines, plus official TrackEval | `baselines/`, `upstream.lock.json`, `UPSTREAM_AUDIT.md` | Revision and adapter tests with synthetic inputs | Original baselines on BDD pending |
| Implemented 2D trajectory prediction baselines and learned model entry points | `forecasting.py` | Constant-velocity and Kalman CPU fixtures | E7 annotated validation and training pending |
| Implemented local deployment paths and GPU instrumentation | `detectors.py`, `deployment.py`, `core.py` | Configuration and bounded batch tests | Deployment parity, FPS and actual A6000 memory use pending |

A CV can describe implemented engineering and local tests. Attach a real experiment report before listing model training completed, benchmark accuracy, performance or gains.
