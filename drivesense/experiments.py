"""Resolve controlled JSON configuration overrides and run reproducible tracking cases."""

from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .core import load_config
from .datasets.common import file_name, read_json, write_json


def merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve(matrix: Path, base_config: Path, selected: list[str] | None) -> list[dict]:
    definitions = read_json(matrix)
    if definitions.get("version") != 1 or not isinstance(definitions.get("cases"), dict):
        raise ValueError("Expected an experiment matrix with version 1 and a cases object")
    cases = definitions["cases"]
    names = list(dict.fromkeys(selected)) if selected else list(cases)
    missing = set(names) - cases.keys()
    if missing:
        raise ValueError(f"Unknown experiment cases: {', '.join(sorted(missing))}")
    base = asdict(load_config(base_config.resolve()))
    outputs = []
    for name in names:
        file_name(name, "experiment name")
        item = cases[name]
        overrides = item.get("overrides", {})
        if not isinstance(overrides, dict):
            raise ValueError(f"{name}: overrides must be an object")
        paths = {
            "detector": ("weights", "strong_weights"),
            "forecast": ("checkpoint",),
        }
        for group, keys in paths.items():
            values = overrides.get(group, {})
            for key in keys:
                if values.get(key):
                    values[key] = str((matrix.parent / values[key]).resolve())
        for key in ("encoder_checkpoint", "association_checkpoint", "baseline_weights"):
            if overrides.get(key):
                overrides[key] = str((matrix.parent / overrides[key]).resolve())
        config = merge(base, overrides)
        outputs.append({"case": name, "label": item["label"], "cache": item.get("cache", True), "config": config})
    return outputs


def execute(args):
    plan = resolve(args.matrix.resolve(), args.config.resolve(), args.case)
    args.output.mkdir(parents=True, exist_ok=True)
    for case in plan:
        path = args.output / f"{case['case']}.config.json"
        write_json(path, case["config"])
        load_config(path.resolve())
    write_json(args.output / "plan.json", plan)
    if args.command == "experiment-plan":
        return {"cases": [case["case"] for case in plan], "plan": str(args.output / "plan.json")}

    from .evaluation import evaluate_mot
    from .runtime import infer

    if args.ground_truth and args.source_kind != "mot":
        raise ValueError("Tracking metrics require --source-kind mot")
    records = []
    for case in plan:
        name = case["case"]
        cfg = load_config((args.output / f"{name}.config.json").resolve())
        prediction = args.output / f"{name}.tracks.jsonl"
        options = Namespace(source=args.source, source_kind=args.source_kind, output=prediction,
                            cache=args.cache if case["cache"] else None, video=None, debug=False)
        metrics = infer(options, cfg)
        if args.ground_truth:
            metrics["mot"] = evaluate_mot(Namespace(
                ground_truth=args.ground_truth, predictions=prediction, output=args.output / f"{name}.mot.json",
            ))["metrics"]
        records.append({"case": name, "label": case["label"], "result": metrics})
        write_json(args.output / "results.json", records)
    return {"cases": len(records), "results": str(args.output / "results.json")}
