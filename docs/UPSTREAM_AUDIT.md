# Upstream source audit

## Acquired revisions

| Component | Source and reason for the pin | Development evidence |
| --- | --- | --- |
| BoxMOT | v25.0.0, commit `857628343860db1ea48ea50db7a73c25b7a3be13`. This release exposes typed batch and packed-array updates plus an explicit ReID configuration interface. The PyPI source distribution avoids the benchmark assets bundled by the repository. | All 594 files shared by the release source package and the exact GitHub commit archive were byte-identical, including 441 Python files. The package contains one additional metadata file. |
| QDTrack | Commit `c5b10472d7bdd3b9ab75255dd10e48e21f48c54f`. The documented BDD100K configuration reflects implementation changes in `640e3668f3f29be820a878cdc7d14e9a535e53b2`. | The pinned source archive, install guide, BDD100K model config, model, training and conversion paths were inspected locally. |
| TrackEval | Commit `12c8791b303e0a0b50f753af204249e622d0281a`. Pinned reference implementation of BDD100K tracking metrics. | The BDD reader, HOTA, CLEAR and Identity metric sources were inspected locally. |

The BoxMOT v25 release notes identify breaking changes relative to v23, including
replacing the earlier detector façade, moving ReID configuration outside tracker
factory options and changing the benchmark cache layout. The DriveSense-X adapter
uses the verified v25 public interfaces. The other BoxMOT versions are separate
comparison points. The untagged QDTrack source and the reference evaluator are
locked by commit. [BoxMOT v25 release](https://github.com/mikel-brostrom/boxmot/releases/tag/v25.0.0) ·
[BoxMOT source distribution](https://pypi.org/project/boxmot/25.0.0/#files) ·
[QDTrack history](https://github.com/SysCV/qdtrack/commits/c5b10472d7bdd3b9ab75255dd10e48e21f48c54f/) ·
[QDTrack tags](https://github.com/SysCV/qdtrack/tags) ·
[TrackEval pin](https://github.com/JonathonLuiten/TrackEval/commit/12c8791b303e0a0b50f753af204249e622d0281a)

## BoxMOT code reviewed

| Area | Exact path at the pinned source |
| --- | --- |
| Detector contract, batch implementation and resolution options | `boxmot/detectors/specs.py`, `factory.py`, and `backends/{ultralytics,yolox,rtdetr}.py` |
| Appearance encoder, crops and lazy per-frame inference | `boxmot/reid/{specs,factory,adapters}.py`, `boxmot/trackers/common/appearance/live.py` |
| ReID fit and model tooling | `boxmot/reid/training/{trainer,losses,evaluator}.py`, recipes under `training/recipes/`, and `boxmot/reid/exporters/workflow.py` |
| Tracker update and model options | `boxmot/trackers/{factory,registry,base,protocols,specs}.py`, `boxmot/structures/{detections,tracks}.py` |
| IoU, embedding distance, confidence fusion and assignment | `boxmot/trackers/common/association/{iou,matching,stages,velocity,strongsort,boost}.py` |
| Kalman, gating, camera motion and track lifetime | `boxmot/motion/kalman_filters/`, `boxmot/motion/cmc/`, `boxmot/trackers/common/{motion/cmc,tracking/lifecycle,association/strongsort}.py` |
| Materialization and reusable detection/embedding stages | `boxmot/engine/materialization/{workflow,state}.py`, `stages/{detect,embed,finalize}.py` |
| Benchmark, export and deployment | `boxmot/engine/eval/{replay,evaluator,motmetrics}.py`, `boxmot/reid/exporters/backends/`, `docs/guides/deployment.md` |
| Native API | `boxmot/native/cpp/trackers/base/include/boxmot/trackers/base/c_api_v2.hpp`, `docs/native/index.md`, backend selections in `boxmot/trackers/registry.py` |

BoxMOT supports Python 3.10 through 3.13. Its source metadata requires Torch
at least 2.2.1 and below 3, torchvision at least 0.17.1 and below 1, NumPy at
least 2.2 and OpenCV 4.7 through the 4.x line. The upstream installation guide
provides lock-backed CPU and CUDA 13.0 profiles for a full checkout. For the
locked source distribution, use the compatible Python and PyTorch setup in
the server handoff. The source acquisition command verifies the same pinned
release archive before extracting to the local installation directory.

~~~bash
python -m drivesense.baselines sources --project boxmot
python -m pip install ./third_party/sources/boxmot
~~~

Its default appearance trackers request embeddings. Supply a compatible
local ReID checkpoint or a DriveSense-X encoder. The adapter refuses a missing
local artifact before BoxMOT can attempt its default weight acquisition.
Geometry-only ByteTrack, OC-SORT and SFSORT accept detection rows and a frame.
A timestamp is forwarded only when the upstream tracker is configured for
variable time intervals. [BoxMOT packaging metadata](https://github.com/mikel-brostrom/boxmot/blob/857628343860db1ea48ea50db7a73c25b7a3be13/pyproject.toml) ·
[Installation modes](https://github.com/mikel-brostrom/boxmot/blob/857628343860db1ea48ea50db7a73c25b7a3be13/docs/getting-started/installation.md)

## Original QDTrack

The BDD100K recipe uses Faster R-CNN with ResNet-50 and FPN and a RoIAlign
embedding branch. It assigns proposal positives using IoU and uses paired
frames, instance-balanced positives and IoU-balanced negatives. The
quasi-dense embedding head uses multi-positive cross-entropy and an auxiliary
hard-mined L2 objective. Association operates on a bounded tracklet and backdrop
memory using class-masked bi-softmax and a confidence-ordered assignment.
The BDD100K config uses 8 categories and also includes detection stills in
its training pipeline. Sources include
`configs/_base_/{faster_rcnn_r50_fpn,qdtrack_faster_rcnn_r50_fpn}.py`,
`configs/bdd100k/qdtrack-frcnn_r50_fpn_12e_bdd100k.py` and
`qdtrack/models/{roi_heads,losses,trackers}/`. [QDTrack source](https://github.com/SysCV/qdtrack/tree/c5b10472d7bdd3b9ab75255dd10e48e21f48c54f) ·
[Original method](https://openaccess.thecvf.com/content/CVPR2021/html/Pang_Quasi-Dense_Similarity_Learning_for_Multiple_Object_Tracking_CVPR_2021_paper.html)

The original project requires MMCV 1.6.1 and MMDetection 2.25.1. This reference
run uses a separate Python 3.10 environment because its Torch/CUDA and NumPy
interfaces are older. On Linux x86-64 with compatible NVIDIA hardware and
driver, the following wheel combination matches OpenMMLab's published ABI.
The compiled operation import and model run are server verification steps.

~~~bash
python3.10 -m venv .venv-qdtrack
QD_PY="$PWD/.venv-qdtrack/bin/python"
"$QD_PY" -m pip install 'numpy==1.23.5' 'scipy==1.10.1'
"$QD_PY" -m pip install 'torch==1.12.0+cu113' 'torchvision==0.13.0+cu113' \
  --extra-index-url https://download.pytorch.org/whl/cu113
"$QD_PY" -m pip install --only-binary mmcv-full 'mmcv-full==1.6.1' \
  -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.12.0/index.html
"$QD_PY" -m pip install 'mmdet==2.25.1' 'scalabel==0.3.0' 'pydantic<2' \
  'opencv-python<4.12' 'numpy==1.23.5' 'scipy==1.10.1' lvis motmetrics pycocotools seaborn "yapf<0.40.2"
"$QD_PY" -c 'import torch, mmcv, mmdet; from mmcv.ops import roi_align; print(torch.cuda.is_available(), mmcv.__version__, mmdet.__version__)'
~~~

The COCO-Video input is generated by the DriveSense-X converter from MOT val.
Use the original validation JSON and TrackEval for reported BDD100K metrics.
The isolated wrapper runs the original QDTrack prediction tool with a local
checkpoint and calls its tracker initialization on every video boundary.
The pinned upstream export tool imports an undefined conversion helper.
DriveSense-X instead reads the original tool's class-indexed track results and
serializes per-sequence predictions against the source frame index. [QDTrack installation](https://github.com/SysCV/qdtrack/blob/c5b10472d7bdd3b9ab75255dd10e48e21f48c54f/docs/INSTALL.md) ·
[QDTrack run protocol](https://github.com/SysCV/qdtrack/blob/c5b10472d7bdd3b9ab75255dd10e48e21f48c54f/docs/GET_STARTED.md) ·
[PyTorch wheel versions](https://pytorch.org/get-started/previous-versions/) ·
[MMCV wheel index](https://download.openmmlab.com/mmcv/dist/cu113/torch1.12.0/index.html)

~~~bash
python -m drivesense.baselines prepare-qdtrack --root "$RAW" --output "$PREP/qdtrack-val.json"
python -m drivesense.baselines qdtrack --python "$QD_PY" --source third_party/sources/qdtrack \
  --images "$RAW/images/track/val" --annotations "$PREP/qdtrack-val.json" \
  --checkpoint /path/to/qdtrack-bdd100k.pth --output runs/qdtrack-val
~~~

## TrackEval compatibility

The pinned BDD reader expects per-sequence lists of frames sorted by integer
`index`, with one prediction frame per ground-truth frame. The BDD reader
and HOTA/Identity use legacy NumPy aliases that were removed from recent
versions. The evaluation path supplies the compatibility normalization for
these APIs and preserves the released evaluator metric code.
[BDD reader](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/datasets/bdd100k.py) ·
[HOTA implementation](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/hota.py)

## Modern vision source review

The additional RF-DETR, DINOv2, DINOv3, SAM 2 and MOTIP sources have exact pins and local receipts. [Modern audit](MODERN_VISION_UPSTREAM_AUDIT.md) · [Source lock](../upstream.lock.json)
