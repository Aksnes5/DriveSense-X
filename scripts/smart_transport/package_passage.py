"""Build an offline report from validated DriveSense-X passage artifacts.

Usage: python -m scripts.smart_transport.package_passage --input artifacts --output release
Place each extracted artifact in its own subfolder named after the artifact.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from drivesense.datasets.common import write_json
from scripts.smart_transport.fixed_timing_control import benchmark
from scripts.smart_transport.passage_endurance import PROFILES
from scripts.smart_transport.replay_passage import replay
from scripts.smart_transport.report_endurance import report as long_report, markdown as long_markdown
from scripts.smart_transport.report_passage import report as short_report, markdown as short_markdown
from scripts.smart_transport.signal_study import SCENARIOS

ROOT = Path(__file__).resolve().parents[2]
SPECS = {
    "check": ("check", 4000, 512, ["nominal"]),
    "stress": ("robustness", 5000, 256, ["nominal", "loss", "miss", "slow"]),
    "outage": ("robustness", 6000, 32, ["outage"]),
    "endurance": ("endurance", 7000, 256, ["nominal"]),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_sources(spec):
    for name, expected in spec["source"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or path.suffix != ".py" or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source mismatch for {name}")


def collate(source, output, study):
    group, first, count, conditions = SPECS[study]
    long = study == "endurance"
    profiles = PROFILES if long else SCENARIOS
    report_name = "endurance_summary.json" if long else "passage_summary.json"
    reference = None
    combined = {} if long else {c: {} for c in conditions}
    trips = 0
    for p in profiles:
        bundle = source / (group+"-"+p)
        root = bundle / study
        spec = read(root / "protocol.json")
        if (spec["profiles"] != [p] or spec["seeds"] != list(range(first, first+count))
                or spec["conditions"] != conditions):
            raise ValueError(f"Wrong study or seeds in {root}")
        if not long and set(spec["arms"]) != ({"passage", "fixed", "clear", "debounce"}
                                              if study == "check" else {"passage", "fixed", "clear"}):
            raise ValueError("Unexpected short-study controls")
        check_sources(spec)
        normalized = dict(spec, profiles=list(profiles))
        if reference is not None and reference != normalized:
            raise ValueError("Protocol changed across profiles")
        reference = normalized
        original = bundle / (study+"_report") / report_name
        # Read all raw seeds and rerun the independent demand and metric checks.
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (long_report if long else short_report)(root, dest)
            result = read(dest / report_name)
            if result != read(original):
                raise ValueError(f"Summary drift in {original}")
        if long:
            combined[p] = result["results"][p]
            trips += combined[p]["trips"]
        else:
            trips += result["trips"]
            for condition in conditions:
                combined[condition][p] = result["results"][condition][p]
    summary = dict(protocol=reference, results=combined, trips=trips)
    doc = long_markdown(reference, combined) if long else short_markdown(summary)
    if study == "check" and doc != (ROOT / "docs/PASSAGE_VALIDATION.md").read_text(encoding="utf-8"):
        raise ValueError("Reproduction differs from published main report")
    write_json(output / (study+".json"), summary)
    (output / (study+".md")).write_text(doc, encoding="utf-8")
    print(f"verified {study} {trips} trips per arm", flush=True)
    return combined


def assemble(source, output):
    output.mkdir(parents=True, exist_ok=True)
    studies = {name: collate(source, output, name) for name in SPECS}
    single = source / "check-overload"
    trace = replay(single / "check", "overload", 4000)
    if trace != read(single / "replay.json") or trace["first_difference"] != 117:
        raise ValueError("Unexpected decision replay")
    timing = source / "fixed-timing-control"
    original = read(timing / "timing_summary.json")
    # Fail on missing data instead of filling gaps during packaging.
    for phase, seeds in (("fit", range(8000, 8064)), ("test", range(9000, 9128))):
        for profile in SCENARIOS:
            if not all((timing / phase / profile / f"{s}.json").is_file() for s in seeds):
                raise ValueError("Incomplete timing study")
    # The timing routine refreshes its summary files. Keep the evidence read-only.
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp) / "timing"
        shutil.copytree(timing, scratch)
        spec, selected, scores = benchmark(scratch, SCENARIOS, 1, range(8000, 8064), range(9000, 9128))
    fit = json.loads(json.dumps(dict(protocol=spec, calibration=selected, results=scores)))
    if fit != original:
        raise ValueError("Timing calibration or held-out results differ")
    frames = deepcopy(trace)
    for arm in frames["traces"].values():
        arm["frames"] = arm["frames"][:720]
    data = dict(main=studies["check"]["nominal"], long=studies["endurance"],
                stress=studies["stress"], outage=studies["outage"]["outage"],
                timing=fit, replay=frames)
    template = (ROOT / "docs/passage_lab.html").read_text(encoding="utf-8")
    marker = "/*EXTRA_DATA*/null"
    if template.count(marker) != 1:
        raise ValueError("Unexpected HTML template")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (output / "DriveSenseX.html").write_text(template.replace(marker, payload), encoding="utf-8")
    for name in ("stress", "outage", "endurance"):
        print(f"BEGIN {name}")
        print((output / (name+".md")).read_text(encoding="utf-8"))
        print(f"END {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.input, args.output)
