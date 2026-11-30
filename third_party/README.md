# Pinned upstream sources

Run from the DriveSense-X checkout root. On a connected host, fetch and verify the public upstream source packages using the pinned commits and SHA-256 values in `upstream.lock.json`.

~~~bash
python -m drivesense.baselines sources
~~~

Use `--project boxmot`, `--project qdtrack`, or `--project trackeval` to fetch a single component. After extraction, install the optional BoxMOT and TrackEval packages from the verified source trees.

~~~bash
python -m pip install ./third_party/sources/boxmot
python -m pip install ./third_party/sources/trackeval
~~~

On an offline host, place the original `boxmot-25.0.0.tar.gz`, `qdtrack.zip`, and `trackeval.zip` in `third_party/source-archives` and use `python -m drivesense.baselines sources --archives third_party/source-archives`. The same installation paths apply. QDTrack uses its own Python environment. [QDTrack setup](../docs/UPSTREAM_AUDIT.md#original-qdtrack)

The fetcher keeps each upstream license and source receipt in `third_party/sources`. A digest mismatch stops extraction. Both source and archive directories are local dependencies excluded from the public repository. [License inventory](../docs/LICENSE_AND_ATTRIBUTION.md)
