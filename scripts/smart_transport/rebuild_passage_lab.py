"""Rebuild the published lab from saved shards or run the full simulation.

Default mode validates existing evidence only. Opt in to native simulation
with --simulate. Each stage is a separate Python process so native SUMO state
cannot leak into the next stage. A fresh output directory is required.
"""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.smart_transport.passage_endurance import PROFILES
from scripts.smart_transport.signal_study import SCENARIOS


def commands(evidence, output, workers, simulate):
    """Yield module arguments as vectors, never shell commands."""
    if workers < 1:
        raise ValueError("Use at least one worker")
    if simulate:
        for profile in SCENARIOS:
            shared = ["--workers", str(workers), "--profiles", profile]
            check = evidence / ("check-"+profile)
            stress = evidence / ("robustness-"+profile)
            for parent, study, start, count, arms, conditions in [
                (check, "check", 4000, 512, ["fixed", "clear", "debounce", "passage"], ["nominal"]),
                (stress, "stress", 5000, 256, ["fixed", "clear", "passage"], ["nominal", "loss", "miss", "slow"]),
                (stress, "outage", 6000, 32, ["fixed", "clear", "passage"], ["outage"]),
            ]:
                root = parent / study
                yield ["passage_study", *shared, "--first-seed", str(start), "--count", str(count),
                       "--arms", *arms, "--conditions", *conditions, "--output", str(root)]
                yield ["report_passage", "--study", str(root), "--output", str(parent / (study+"_report"))]
            if profile == "overload":
                yield ["replay_passage", "--study", str(check / "check"), "--output", str(check / "replay.json")]
            if profile in PROFILES:
                folder = evidence / ("endurance-"+profile)
                yield ["passage_endurance", *shared, "--count", "256", "--output", str(folder / "endurance")]
                yield ["report_endurance", "--study", str(folder / "endurance"),
                       "--output", str(folder / "endurance_report")]
        yield ["fixed_timing_control", "--workers", str(workers),
               "--output", str(evidence / "fixed-timing-control")]
    for module in ("package_passage", "passage_sensitivity"):
        yield [module, "--input", str(evidence), "--output", str(output)]


def rebuild(evidence, output, workers, simulate, dry_run):
    root = Path(__file__).resolve().parents[2]
    evidence, output = evidence.resolve(), output.resolve()
    if output.is_relative_to(evidence) or evidence.is_relative_to(output):
        raise ValueError("Keep the release and evidence in separate directories")
    if output.exists() and not dry_run:
        raise FileExistsError("Choose an unused output directory")
    if not simulate and not dry_run and not (evidence / "check-overload" / "replay.json").is_file():
        raise FileNotFoundError("Point --evidence at the directory containing check-overload")
    if dry_run:
        _build(evidence, output, workers, simulate, dry_run, root)
        return
    # Publish only after the reports, sensitivity checks and bundled
    # assets all succeed. Preserve resumable evidence on failure.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".lab-") as tmp:
        stage = Path(tmp) / "release"
        _build(evidence, stage, workers, simulate, dry_run, root)
        if output.exists():
            raise FileExistsError("Output appeared during build")
        stage.rename(output)


def _build(evidence, output, workers, simulate, dry_run, root):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for name, *args in commands(evidence, output, workers, simulate):
        cmd = [sys.executable, "-m", "scripts.smart_transport."+name, *args]
        print(shlex.join(cmd), flush=True)
        if not dry_run:
            subprocess.run(cmd, cwd=root, env=env, check=True)
    if dry_run:
        return
    for source, target in [
        ("PASSAGE_PROTOCOL.md", "PASSAGE_PROTOCOL.md"),
        ("PASSAGE_ENDURANCE_PLAN.md", "PASSAGE_ENDURANCE_PLAN.md"),
        ("passage_lab.html", "compact.html"),
    ]:
        shutil.copyfile(root / "docs" / source, output / target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--simulate", action="store_true", help="Run the full study, resuming existing valid trials")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without writing or running")
    args = parser.parse_args()
    rebuild(args.evidence, args.output, args.workers, args.simulate, args.dry_run)
