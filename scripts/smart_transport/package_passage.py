"""Build an offline report from validated DriveSense-X passage artifacts.

Usage: python -m scripts.smart_transport.package_passage --input artifacts --output release
Place each extracted artifact in its own subfolder named after the artifact.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from drivesense.datasets.common import write_json
from scripts.smart_transport.fixed_timing_control import evaluate, markdown as timing_markdown, timing_protocol
from scripts.smart_transport.passage_study import SOURCES, digest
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


ENDURANCE = "scripts/smart_transport/passage_endurance.py"
TIMING = "scripts/smart_transport/fixed_timing_control.py"

# Read-only compatibility for the f5b7e22 evidence. Each pair pins the
# entire source inventory before and after the boundary fixes, including
# the study-specific driver. Never substitute a new hash into a saved row.
# Simulation and resume still require an exact live manifest.
ARCHIVED_PAIRS = {
    None: (
        "fac8a807f2196e95d9df3bf6035ca927110b658a1269d68a66892d41b33f228f",
        "105d25c4702ced121f51beb772a0c1eba11fc5b15ae5b7ef80b894b5a3a7cf3f",
    ),
    ENDURANCE: (
        "2258316aa827732d6e8a68554687fd677c6c1dc191c9a236cc0ed3c444f094f5",
        "f0137f3b5f59556e459bec861f62f9b010b0069c99e269e9bdd6c9c88f84f90b",
    ),
    TIMING: (
        "348d90d41be24516aa6a1ab7d8b0e33c4ff4f157355874818fd53460ca5ad896",
        "f3bc73acce4bd37dfbe56e787e8d12666915b3d9658d98b72d9244706adcc4cf",
    ),
}


def check_sources(spec, driver=None, shared=None):
    names = (*SOURCES, driver) if driver else SOURCES
    recorded = spec["source"]
    if set(recorded) != set(names):
        raise ValueError("Missing or unexpected source files")
    if shared is not None and any(recorded[n] != shared[n] for n in SOURCES):
        raise ValueError("Mixed source versions across studies")
    current = {n: sha256((ROOT / n).read_bytes()).hexdigest() for n in names}
    if current != recorded and (digest(recorded), digest(current)) != ARCHIVED_PAIRS[driver]:
        raise ValueError("Source mismatch for experiment")


def collate(source, output, study, shared=None):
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
        check_sources(spec, ENDURANCE if long else None, shared)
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


def verify_timing(timing, output, shared):
    spec = read(timing / "protocol.json")
    check_sources(spec, TIMING, shared)
    expected = timing_protocol(SCENARIOS, range(8000, 8064), range(9000, 9128))
    if dict(expected, source=spec["source"]) != spec:
        raise ValueError("Unexpected fixed timing protocol")
    _, selected, scores = evaluate(timing, spec)
    # Disk JSON is sorted. Preserve the generator's field order in the
    # offline payload while retaining every archived value and digest.
    ordered = dict(expected)
    ordered["source"] = {k: spec["source"][k] for k in expected["source"]}
    fit = json.loads(json.dumps(dict(protocol=ordered, calibration=selected, results=scores), allow_nan=False))
    if (fit != read(timing / "timing_summary.json")
            or fit["calibration"] != read(timing / "selection.json")):
        raise ValueError("Timing calibration or held-out results differ")
    # Publish the report derived from the checked raw records only.
    doc = timing_markdown(spec, selected, scores)
    if doc != (timing / "TIMING.md").read_text(encoding="utf-8"):
        raise ValueError("Timing report differs from verified data")
    (output / "timing.md").write_text(doc, encoding="utf-8")
    return fit


def assemble(source, output):
    output.mkdir(parents=True, exist_ok=True)
    shared = read(source / "check-overload" / "check" / "protocol.json")["source"]
    check_sources({"source": shared})
    studies = {name: collate(source, output, name, shared) for name in SPECS}
    single = source / "check-overload"
    trace = replay(single / "check", "overload", 4000)
    if trace != read(single / "replay.json") or trace["first_difference"] != 117:
        raise ValueError("Unexpected decision replay")
    timing = source / "fixed-timing-control"
    fit = verify_timing(timing, output, shared)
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
