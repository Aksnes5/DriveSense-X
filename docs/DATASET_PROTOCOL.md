# BDD100K data protocol

## Release and layout

| Task | Images | Annotations |
| --- | --- | --- |
| DET | `images/100k/{train,val,test}` | `labels/det_20/det_{train,val}.json` |
| MOT and ReID | `images/track/{train,val}/<sequence>/` | `labels/box_track_20/{train,val}/<sequence>.json` |

The acquisition profiles cover keyframes and MOT train/validation frames. The
combined keyframe ZIP can also contain test images. MOT test frames may be
placed in `images/track/test` for the isolation check. Raw archive extraction
recognizes the canonical directories and the older `labels-20/det` and
`labels-20/box-track` layouts. A manually extracted root or its immediate
parent can be passed to the preparation commands. [Download formats](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) · [BDD100K model zoo setup](https://github.com/SysCV/bdd100k-models/blob/main/doc/PREPARE_DATASET.md) · [MOT challenge format](https://github.com/JonathonLuiten/TrackEval/blob/master/docs/BDD100k-format.txt)

## Integrity and isolation

- `plan` reads the source configuration and local file state. `download` verifies
  the ZIP structure, CRC and any configured byte length or expected hash before
  promoting a partial file. `unpack` checks the archive hash and the installed
  payload CRCs. Published MD5 values are provided for the corresponding combined
  keyframe and DET/MOT annotation packages. For a shard without a published
  digest, its CRC checks internal consistency and its computed SHA-256 records
  the bytes used in the experiment.
- `verify` rejects missing annotated images and duplicate frame indices. It
  requires annotated DET counts of at least 69,863 train and 10,000 val, and
  1,400 MOT train and 200 val sequences. Every installed MOT sequence must have
  a matching annotation file and frame set. `--allow-subset` relaxes the size
  thresholds and allows unused whole MOT annotation sequences. DET subset
  fixtures require the annotation JSON to reference the included images.
- Sequence IDs are checked across all installed images in train, val and test.
  A DET keyframe and a MOT sequence may use the same ID within their official
  split. The manifest records installed split counts and selected annotation
  file digests. Its image index hash covers relative paths and byte sizes of
  annotated images. Use `--decode-images` for a full decode check.
- Archive receipts, if available, are recorded in the manifest. Preserve the
  manifest alongside the generated training inputs to identify the dataset
  revision used in an experiment.

## Output formats

- YOLO labels use zero-based BDD category IDs and normalized center `xywh`.
  Input inclusive Scalabel corners are converted to half-open pixel bounds and
  clipped to the decoded image dimensions. Unannotated source images are
  excluded. `metadata.jsonl` tracks the original split, weather, scene and
  time of day for grouped analysis.
- The ReID index contains one row per usable box in MOT train. Each row identifies
  a relative image path, a half-open `bbox_xyxy`, a `[sequence_id, track_id]`
  identity and the frame index. Relative seconds are derived from the index and
  the 5 Hz sampling rate. The JSONL points to source frames for downstream crop
  extraction. Validation and test IDs are excluded from the training index.
- Both training exports filter crowd/ignore regions and categories outside the
  task definition. Invalid boxes are counted in the manifest. Use the untouched
  labels and BDD100K evaluation rules when reporting benchmark scores, including
  the official distractor and crowd handling. [Label schema and coordinates](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst) · [Tracking evaluation format](https://github.com/JonathonLuiten/TrackEval/blob/master/docs/BDD100k-format.txt)
