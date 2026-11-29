# DriveSense

DriveSense is a research project for adaptive visual perception in driving video.
The first implementation stage provides an offline-first data workflow for BDD100K
2020 detection, multi-object tracking and appearance learning.

Run the CLI from the repository root with Python 3.10 or later.

~~~bash
python3 -m drivesense.datasets plan --profile all --archives data/bdd100k-archives
python3 -m drivesense.datasets --help
~~~

The workflow checks archive digests and dataset splits, converts detection
annotations to normalized YOLO labels, and exports a train-only ReID crop index.
Download requires curl. Image conversion, image decoding and synthetic tests
require Pillow.

- [Ubuntu server runbook / 中文工程说明](docs/SERVER_HANDOFF.md)
- [Dataset format, validation and provenance](docs/DATASET_PROTOCOL.md)
- [Editable download source configuration](configs/bdd100k.sources.example.json)

Run the synthetic CPU tests with `python3 -m unittest discover -s tests -v`.
Real BDD100K archives and downstream training remain server validation work.
