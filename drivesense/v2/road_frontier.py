"""Compare measured road service against executed crops on a registered paced study."""

from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from re import fullmatch
from statistics import fmean

from ..core import PACED_HARDWARE_PROTOCOL
from ..datasets.common import file_name, json_line, write_json
from ..learning.contract import sha256_string
from .config import ARTIFACT_FIELDS
from .observability import REAPPEARANCE, ROAD_AUDIT_PROTOCOL
from .road_compare import PROTOCOL as PAIR_PROTOCOL, _track_stream, compare_roads
from .road_episodes import COHORTS, EPISODE_PROTOCOL, METRICS


STUDY_PROTOCOL = "drivesense-road-operating-study-v1"
REPORT_PROTOCOL = "drivesense-road-operating-frontier-v1"


@dataclass(frozen=True)
class ServiceEndpoint:
    cohort: str
    stratum: str
    metric: str
    horizon_ms: int
    minimum_episodes: int = 20
    minimum_sequences: int = 3

    def __post_init__(self):
        if (self.cohort not in COHORTS or self.metric not in METRICS
                or self.metric == "same_id_recovery" and self.cohort not in REAPPEARANCE
                or type(self.horizon_ms) is not int or self.horizon_ms < 1
                or not isinstance(self.stratum, str) or not self.stratum.strip()
                or type(self.minimum_episodes) is not int or self.minimum_episodes < 1
                or type(self.minimum_sequences) is not int or self.minimum_sequences < 2):
            raise ValueError("Invalid road service endpoint or evidence support")

    def read(self, report):
        group = report["service_episodes"]["cohorts"].get(self.cohort, {}).get(self.stratum, {})
        outcomes = group.get("within_horizon", {}).get("service_ms", {}).get(str(self.horizon_ms), {}).get(self.metric, {})
        hit = outcomes.get("hit")
        if not hit:
            return {"hit": None, "episode_starts": 0, "supported_episode_starts": 0,
                    "sequences_with_class_support": 0, "dispositions": {}, "supported": False,
                    "informative_episode_starts": {"baseline": 0, "candidate": 0},
                    "informative_support": {"baseline": False, "candidate": False}}
        known = group["supported_informative_within_horizon"]["service_ms"][str(self.horizon_ms)][self.metric]
        class_coverage = (group["supported_episodes"] >= self.minimum_episodes
                          and group["sequences_with_support"] >= self.minimum_sequences
                          and hit["paired_sequence_bootstrap_95"] is not None)
        support = {arm: class_coverage and count >= self.minimum_episodes for arm, count in known.items()}
        return {
            "hit": hit,
            "episode_starts": hit["denominator"],
            "supported_episode_starts": group["supported_episodes"],
            "sequences_with_class_support": group["sequences_with_support"],
            "dispositions": {name: {field: result[field] for field in ("baseline_count", "candidate_count")}
                             for name, result in outcomes.items()},
            "informative_episode_starts": known, "informative_support": support,
            "supported": all(support.values()),
        }


@dataclass(frozen=True)
class RecordedRun:
    seed: int
    tracks: Path
    digest: str


def _loss_pp(value):
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 100:
        raise ValueError("Loss margin must be a finite percentage-point value between 0 and 100")
    return float(value)


def _registered_arm(record, plan_dir, seeds):
    if not isinstance(record, dict) or set(record) != {"name", "runs"} or not isinstance(record["runs"], list):
        raise ValueError("Each arm requires a name and a list of pinned runs")
    name = file_name(record["name"], "operating point name")
    registered = {}
    for row in record["runs"]:
        if not isinstance(row, dict) or set(row) != {"seed", "tracks", "sha256"}:
            raise ValueError("A registered run requires seed, tracks and sha256")
        seed, path, digest = row["seed"], row["tracks"], row["sha256"]
        if (type(seed) is not int or seed not in seeds or seed in registered
                or not isinstance(path, str) or not path.strip() or not sha256_string(digest)):
            raise ValueError("Run seeds must be unique and track artifacts must be SHA-256 pinned")
        registered[seed] = RecordedRun(seed, (plan_dir / path).resolve(), digest)
    if set(registered) != set(seeds):
        raise ValueError("Every arm must cover each registered seed")
    return name, registered


def _read_study(record, plan_dir: Path):
    required = {"protocol", "seeds", "reference", "candidates", "primary", "protections", "timely_max_loss_pp"}
    if (not isinstance(record, dict) or not required <= record.keys()
            or set(record) - required - {"bootstrap_seed", "bootstrap_replicates"}
            or record["protocol"] != STUDY_PROTOCOL):
        raise ValueError(f"Expected a registered {STUDY_PROTOCOL} study")
    seeds = record["seeds"]
    if (not isinstance(seeds, list) or not seeds or len(seeds) > 20
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("Register 1 to 20 unique runtime seeds")
    primary = ServiceEndpoint(**record["primary"])
    protections = record["protections"]
    if not isinstance(protections, list):
        raise ValueError("Protective rules must be a list")
    rules = []
    for rule in protections:
        if not isinstance(rule, dict) or "max_loss_pp" not in rule:
            raise ValueError("Each protective rule needs a maximum loss in percentage points")
        fields = dict(rule)
        margin = _loss_pp(fields.pop("max_loss_pp"))
        rules.append((ServiceEndpoint(**fields), margin))
    boot_seed, samples = record.get("bootstrap_seed", 19), record.get("bootstrap_replicates", 2000)
    if (type(boot_seed) is not int or not 0 <= boot_seed < 2**32
            or type(samples) is not int or not 100 <= samples <= 20_000):
        raise ValueError("Choose a bootstrap seed and 100 to 20000 replicates")
    if not isinstance(record["candidates"], list) or not record["candidates"]:
        raise ValueError("Register at least one candidate against the reference")
    arms = [_registered_arm(item, plan_dir, seeds) for item in (record["reference"], *record["candidates"])]
    if len({name for name, _ in arms}) != len(arms):
        raise ValueError("Operating point names must be unique")
    runs = [run for _, by_seed in arms for run in by_seed.values()]
    if len({run.tracks for run in runs}) != len(runs) or len({run.digest for run in runs}) != len(runs):
        raise ValueError("Each arm and seed needs its own independently recorded tracks")
    return tuple(seeds), arms, primary, rules, _loss_pp(record["timely_max_loss_pp"]), boot_seed, samples


def _hardware(manifest, device):
    stamp = manifest.get("paced_hardware")
    if (not isinstance(stamp, dict) or set(stamp) != {"protocol", "host", "accelerator"}
            or stamp["protocol"] != PACED_HARDWARE_PROTOCOL):
        raise ValueError("A paced run lacks its recorded execution hardware")
    host, accelerator = stamp["host"], stamp["accelerator"]
    if (not isinstance(host, dict) or set(host) != {"architecture", "processor", "logical_cpus"}
            or any(not isinstance(host[key], str) or not host[key].strip() for key in ("architecture", "processor"))
            or type(host["logical_cpus"]) is not int or host["logical_cpus"] < 1):
        raise ValueError("A paced run has incomplete host hardware evidence")
    if device.startswith("cuda"):
        if (not isinstance(accelerator, dict)
                or set(accelerator) != {"name", "total_memory_bytes", "compute_capability", "multiprocessors", "cuda_runtime"}
                or any(not isinstance(accelerator[key], str) or not accelerator[key].strip()
                       for key in ("name", "cuda_runtime"))
                or any(type(accelerator[key]) is not int or accelerator[key] < 1
                       for key in ("total_memory_bytes", "multiprocessors"))
                or not isinstance(accelerator["compute_capability"], list) or len(accelerator["compute_capability"]) != 2
                or any(type(item) is not int or item < 0 for item in accelerator["compute_capability"])):
            raise ValueError("A paced CUDA run lacks comparable accelerator evidence")
    elif device != "cpu" or accelerator is not None:
        raise ValueError("Execution hardware conflicts with the configured device")
    return stamp


def _manifest(run):
    with _track_stream(run.tracks) as (manifest, _):
        cfg = manifest.get("config")
    scope = manifest.get("evaluation_scope")
    if (manifest.get("measurement_mode") != "paced_replay"
            or not isinstance(scope, dict) or scope.get("role") != "development"):
        raise ValueError("Operating-point selection requires paced development runs")
    model_records = manifest.get("models")
    if (not isinstance(cfg, dict) or not isinstance(cfg.get("detector"), dict)
            or any(not isinstance(cfg.get(key, {}), dict) for key in ("forecast", "v2"))
            or not isinstance(model_records, dict) or any(not isinstance(item, dict) for item in model_records.values())):
        raise ValueError("A paced run lacks usable operating and model configuration")
    v2 = cfg.get("v2") or {}
    if (type(cfg.get("seed")) is not int or cfg["seed"] != run.seed
            or v2 and (type(v2.get("seed")) is not int or v2["seed"] != run.seed)):
        raise ValueError("Run seed differs from its registered runtime seed")
    if (any(not isinstance(manifest.get(key), str) or not manifest[key].strip() for key in ("python", "platform"))
            or not isinstance(manifest.get("dependencies"), dict) or not manifest["dependencies"].get("numpy")):
        raise ValueError("A paced run lacks its recorded software environment")
    if not sha256_string(model_records.get("encoder", {}).get("sha256")):
        raise ValueError("Operating-point study requires the fixed appearance encoder")
    if type(cfg.get("queue_size")) is not int or cfg["queue_size"] < 0:
        raise ValueError("A paced run lacks its recorded queue configuration")
    if not isinstance(cfg.get("device"), str) or not fullmatch(r"cpu|cuda(?::[0-9]+)?", cfg["device"]):
        raise ValueError("A paced run has an invalid configured device")
    hardware = _hardware(manifest, cfg["device"])
    config = deepcopy(cfg)
    config.pop("seed")
    if config.get("v2"):
        config["v2"].pop("seed", None)
    # Retain all other effective per-arm configuration, including train artifacts.
    models = {name: item.get("sha256") for name, item in model_records.items()}
    if not all(sha256_string(digest) for digest in models.values()):
        raise ValueError("A paced arm contains an unpinned model artifact")

    def pin(section, key, role):
        if section.get(key):
            if role not in models:
                raise ValueError("A paced arm contains an unpinned configured artifact")
            section[key] = models[role]

    pin(config["detector"], "weights", "detector")
    for key, role in (("encoder_checkpoint", "encoder"), ("association_checkpoint", "association"),
                      ("baseline_weights", "baseline_encoder"), ("refresh_encoder_checkpoint", "refresh_encoder")):
        pin(config, key, role)
    pin(config.get("forecast", {}), "checkpoint", "forecast")
    for key in ARTIFACT_FIELDS:
        pin(config.get("v2", {}), key, f"v2_{key}")
    arm_identity = sha256(json_line([config, models, manifest.get("effective_modules")]).encode("utf-8")).hexdigest()
    return hardware, cfg["queue_size"], arm_identity


def _guard(estimate, supported, margin_pp):
    if not supported:
        return "insufficient_support"
    lower, upper = estimate["paired_sequence_bootstrap_95"]
    margin = -margin_pp / 100
    if lower >= margin - 1e-12:
        return "within_margin"
    return "regression" if upper < margin - 1e-12 else "uncertain"


def _report_seed(pair, primary, protections, timely_margin):
    main = primary.read(pair)
    resources = pair["crops_per_offered_frame"]
    timing = pair["deadline_outcomes"]
    protection = []
    for rule, margin in protections:
        evidence = rule.read(pair)
        protection.append({"endpoint": asdict(rule), "max_loss_pp": margin, **evidence,
                           "status": _guard(evidence["hit"], evidence["supported"], margin)})
    timing_supported = timing["timely"]["paired_sequence_bootstrap_95"] is not None
    timely_status = _guard(timing["timely"], timing_supported, timely_margin)
    return {
        "reference_tracks_sha256": pair["baseline_tracks_sha256"],
        "candidate_tracks_sha256": pair["candidate_tracks_sha256"],
        "primary": main, "crops_per_offered_frame": resources, "deadline_outcomes": timing,
        "protected_endpoints": protection, "timely_status": timely_status,
        "passes_protection": (main["supported"] and timely_status == "within_margin"
                              and all(row["status"] == "within_margin" for row in protection)),
    }


def _attested_data(pair):
    if (pair["protocol"] != PAIR_PROTOCOL or pair["road_audit_protocol"] != ROAD_AUDIT_PROTOCOL
            or pair["service_episodes"]["protocol"] != EPISODE_PROTOCOL
            or pair["contract"]["mode"] != "paced_replay" or not pair["crops_per_offered_frame"]):
        raise ValueError("Study inputs use incompatible measurement or road evaluation protocols")
    return {key: pair[key] for key in ("contract", "source_frames_sha256", "annotation_population_sha256",
                                      "labels_sha256", "planned_frames", "unlabeled_frames")} | {
        "cohort_population_sha256": pair["service_episodes"]["cohort_population_sha256"],
        "road_audit_protocol": ROAD_AUDIT_PROTOCOL, "service_episode_protocol": EPISODE_PROTOCOL,
    }


def _reference_seed(seed_report):
    def self_compare(row):
        if row is None:
            return None
        result = dict(row)
        result.update(candidate=row["baseline"], candidate_count=row["baseline_count"], difference=0.)
        if row["paired_sequence_bootstrap_95"] is not None:
            result["paired_sequence_bootstrap_95"] = [0., 0.]
        return result

    def base_evidence(row):
        known = row["informative_episode_starts"]["baseline"]
        support = row["informative_support"]["baseline"]
        return {**row, "hit": self_compare(row["hit"]),
                "supported": support, "informative_support": {"baseline": support, "candidate": support},
                "informative_episode_starts": {"baseline": known, "candidate": known},
                "dispositions": {name: {**counts, "candidate_count": counts["baseline_count"]}
                                 for name, counts in row["dispositions"].items()}}

    primary = base_evidence(seed_report["primary"])
    resources = self_compare(seed_report["crops_per_offered_frame"])
    timing = {key: self_compare(value) for key, value in seed_report["deadline_outcomes"].items()}
    protection = [base_evidence(row) for row in seed_report["protected_endpoints"]]
    for row in protection:
        row["status"] = _guard(row["hit"], row["supported"], row["max_loss_pp"])
    timely = timing["timely"]
    timely_status = _guard(timely, timely["paired_sequence_bootstrap_95"] is not None, 0.)
    base = seed_report["reference_tracks_sha256"]
    return {"reference_tracks_sha256": base, "candidate_tracks_sha256": base, "primary": primary,
            "crops_per_offered_frame": resources, "deadline_outcomes": timing, "protected_endpoints": protection,
            "timely_status": timely_status, "passes_protection": (primary["supported"] and timely_status == "within_margin"
                                                               and all(row["status"] == "within_margin" for row in protection))}


def _point(name, records, config_digest, seeds):
    quality = [records[seed]["primary"]["hit"] for seed in seeds]
    quality = [row["candidate"] for row in quality] if all(quality) else None
    crops = [records[seed]["crops_per_offered_frame"]["candidate"] for seed in seeds]
    return {"name": name, "method_config_sha256": config_digest, "by_seed": {str(seed): records[seed] for seed in seeds},
            "quality_mean": fmean(quality) if quality else None,
            "quality_seed_range": [min(quality), max(quality)] if quality else None,
            "crops_per_offered_frame_mean": fmean(crops),
            "crops_per_offered_frame_seed_range": [min(crops), max(crops)],
            "passes_protection": all(records[seed]["passes_protection"] for seed in seeds)}


def _nominal_dominates(a, b):
    ax, ay = a["crops_per_offered_frame_mean"], a["quality_mean"]
    bx, by = b["crops_per_offered_frame_mean"], b["quality_mean"]
    return ax <= bx and ay >= by and (ax < bx or ay > by)


def _robust_dominates(a, b):
    strict = False
    for seed, left in a["by_seed"].items():
        right = b["by_seed"][seed]
        lx, rx = (arm["crops_per_offered_frame"]["paired_sequence_bootstrap_95"] for arm in (left, right))
        ly, ry = (arm["primary"]["hit"]["paired_sequence_bootstrap_95"] for arm in (left, right))
        if any(bound is None for bound in (lx, rx, ly, ry)) or lx[1] > rx[0] or ly[0] < ry[1]:
            return False
        strict |= lx[1] < rx[0] or ly[0] > ry[1]
    return strict


def _frontier(points, dominates):
    admitted = [point for point in points if point["passes_protection"]]
    return [point["name"] for point in admitted
            if not any(other is not point and dominates(other, point) for other in admitted)]


def analyze_road_frontier(study: Path, ground_truth: Path) -> dict:
    """Assess candidate operating points. Repeats probe stability without pooling scenes."""
    study = Path(study).resolve()
    study_bytes = study.read_bytes()
    seeds, arms, primary, rules, timely_margin, boot_seed, samples = _read_study(
        json.loads(study_bytes.decode("utf-8-sig")), study.parent,
    )
    service_horizons = tuple(sorted({primary.horizon_ms, *(rule.horizon_ms for rule, _ in rules)}))
    base_name, reference = arms[0]
    hardware = queue_size = attested = None
    methods = {}
    for name, runs in arms:
        for run in runs.values():
            stamp, queue, identity = _manifest(run)
            if hardware is None:
                hardware, queue_size = stamp, queue
            if stamp != hardware or queue != queue_size:
                raise ValueError("Operating-point arms disagree on hardware or queue configuration")
            if methods.setdefault(name, identity) != identity:
                raise ValueError("Each arm must preserve its method and artifacts across runtime seeds")
    bases = {}
    points = []
    for name, runs in arms[1:]:
        records = {}
        for seed in seeds:
            left, right = reference[seed], runs[seed]
            pair = compare_roads(left.tracks, right.tracks, ground_truth, seed=boot_seed, samples=samples,
                                 service_episodes=True, service_horizons_ms=service_horizons)
            if (pair["baseline_tracks_sha256"] != left.digest or pair["candidate_tracks_sha256"] != right.digest):
                raise ValueError("A road result differs from its registered tracks digest")
            observed = _attested_data(pair)
            if attested is None:
                attested = observed
            if observed != attested:
                raise ValueError("Operating-point arms do not share exact offered frames, GT and road cohorts")
            records[seed] = _report_seed(pair, primary, rules, timely_margin)
            if seed not in bases:
                bases[seed] = _reference_seed(records[seed])
        points.append(_point(name, records, methods[name], seeds))
    points.insert(0, _point(base_name, bases, methods[base_name], seeds))
    return {
        "protocol": REPORT_PROTOCOL, "study_sha256": sha256(study_bytes).hexdigest(),
        "reference": base_name, "primary_endpoint": asdict(primary),
        "timely_max_loss_pp": timely_margin, "workload": attested, "paced_hardware": hardware,
        "queue_size": queue_size, "seeds": list(seeds), "bootstrap": {"seed": boot_seed, "replicates": samples},
        "resource": "executed_crops_per_offered_frame", "quality": "verified_service_hits_per_all_annotated_episode_starts",
        "conservative_rule": "separation_of_reference_relative_sequence_intervals_in_every_seed",
        "points": points, "nominal_pareto": _frontier(points, _nominal_dominates),
        "conservative_pareto": _frontier(points, _robust_dominates),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("study", "ground-truth", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output path")
    try:
        report = analyze_road_frontier(args.study, args.ground_truth)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    write_json(args.output, report)
    print(json_line({"output": str(args.output), "protocol": REPORT_PROTOCOL,
                     "conservative_pareto": report["conservative_pareto"]}))


if __name__ == "__main__":
    main()
