# Optional KITTI Tracking 2D protocol

The offline tools use the left color images and the public training labels from
the official KITTI Tracking release. The release has 21 labeled training
sequences and 29 testing sequences. The official benchmark evaluates Car and
Pedestrian. [KITTI Tracking benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)

```text
KITTI/
  training/image_02/<sequence>/<frame>.png
  training/label_02/<sequence>.txt
  testing/image_02/<sequence>/<frame>.png
```

```bash
python -m drivesense.datasets.kitti verify \
  --root /data/KITTI --partition all --output artifacts/kitti/manifest.json
```

The verifier checks the original sequence IDs, continuous zero-based frame
names, image dimensions, and finite 2D labels with unique per-frame track IDs.
Use `--decode-images` to check the PNG payloads. A deliberately incomplete
fixture can use `--allow-subset`. Track identities are scoped to the official
partition and sequence. [KITTI file and annotation layout](https://github.com/JonathonLuiten/TrackEval/blob/master/docs/KITTI-format.txt)

Select a sequence-level train/validation map from the official training
partition. Both lists must be nonempty and disjoint. Use the full installed
training partition in the map for formal runs. A sample fixture map is
`{"train":["0000"],"val":["0001"]}`.

```bash
python -m drivesense.datasets.kitti export-mot \
  --root /data/KITTI --splits /data/kitti-train-val.json --split val --class car \
  --output artifacts/kitti/val-car

python -m drivesense.datasets.kitti export-mot \
  --root /data/KITTI --split test --class car --output artifacts/kitti/test
```

The export stages one class, with a sequence map, `seqinfo.ini` and 1-based
MOT image and ground-truth indices. Bounding boxes use 1-based top-left
coordinates and pixel widths and heights. The `gt.txt` class field is `1` in
this custom single-class export. The test export contains images and metadata.
Image files are hardlinked by default. Use `--image-mode copy` or
`--image-mode symlink` when the export and source are on different filesystems.
[KITTI preprocessing](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/datasets/kitti_2d_box.py)
[MOT-format dataset layout](https://github.com/JonathonLuiten/TrackEval/blob/master/docs/MOTChallenge-Official/Readme.md)

The export includes valid target-class rows with truncation 0 and occlusion
0–2. Its sidecar retains all original 2D label types, including DontCare and
similar-class distractors. For official scores, evaluate using KITTI format and
TrackEval's KITTI evaluator with the original labels, which additionally
handle ignored overlaps, distractors and short detections. [KITTI evaluator](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/datasets/kitti_2d_box.py)

When running DriveSense-X on a KITTI image-sequence directory, configure
`fps: 10` for nominal timestamps. Any forecast produced on this path is in
image coordinates. [KITTI recording rate](https://www.cvlibs.net/datasets/kitti/raw_data.php)
