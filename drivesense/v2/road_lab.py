"""Reproduce complementary crop choices and delayed identity effects without model files."""

from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import atomic_file
from ..tracking import Detection, TrackerConfig
from .config import V2Options
from .tracker import V2Tracker
from .value import VALUE_FEATURES, CostProfile, CropCandidate, CropValueModel, plan_crops
from .value_mining import ReplayObservation, ValueReplayMiner


PROTOCOL = "drivesense-synthetic-road-identity-lab-v1"

# Fixed two-pedestrian crossing. Each observation is (person, left edge, confidence).
# A missing observation removes the current detector box from the scripted input.
HARM_CROSSING = (
    ((1, 47, .75), (0, 4, .96)),
    ((1, 34, .96), (0, 10, .86)),
    ((0, 17, .75),),
    ((1, 23, .63), (0, 20, .96)),
    ((0, 28, .75),),
    ((1, 6, .75), (0, 35, .75)),
    ((0, 36, .75), (1, 2, .75)),
    ((1, 2, .86), (0, 41, .75)),
    ((1, 2, .86), (0, 46, .63)),
)
GAIN_CROSSING = (
    ((0, 9, .96), (1, 44, .96)),
    ((0, 16, .75), (1, 44, .63)),
    ((0, 15, .86),),
    ((0, 21, .96), (1, 29, .86)),
    ((0, 18, .86), (1, 28, .75)),
    (),
    ((0, 22, .86), (1, 14, .75)),
    ((0, 28, .96),),
    ((1, 5, .96), (0, 29, .75)),
)


def _crossing(scenario, fixture, width):
    pedestrian = TRACK_CLASSES.index("pedestrian")
    for index, positions in enumerate(fixture):
        image = np.zeros((80, 90, 3), dtype=np.uint8)
        detections, identities = [], []
        for person, x, confidence in positions:
            y = 8 + 3 * person
            image[y + 1, x + 1, person] = 255
            detections.append(Detection((x, y, x + width, y + 24), confidence, pedestrian))
            identities.append(f"walker-{person}")
        yield ReplayObservation(scenario, index, index / 5, image, tuple(detections),
                                tuple(identities), ("matched",) * len(detections))


def _encode_marker(image, boxes):
    """Derive the fixture appearance from RGB at each crop; the encoder never reads identities."""
    return np.asarray([image[int(y) + 1, int(x) + 1, :2] / 255. for x, y, _, _ in boxes], dtype=np.float32)


def _continuation_results(scenario, fixture, width):
    rows = list(_crossing(scenario, fixture, width))
    tracker = V2Tracker(TrackerConfig(scheduler="ambiguity", max_features=2),
                        options=V2Options(capture_training=True, trace=True))
    miner = ValueReplayMiner(tracker, _encode_marker, rollout_frames=2)
    effects = []
    for index, row in enumerate(rows):
        witness, trials = miner.step(row.sequence, index, row.timestamp, row.rgb, row.detections,
                                     row.identities, row.statuses, continuation=rows[index + 1:index + 3])
        for trial in trials:
            effects.append({"frame": index, "detection": trial.candidate,
                            "chosen_without_intervention": list(trial.selected), "immediate": trial.delta,
                            "immediate_opportunities": trial.opportunities, "future": trial.future_delta,
                            "future_opportunities": trial.future_opportunities,
                            "continuation_status": witness["rollout"]["status"]})
    return {"effects": effects, "frames": len(rows), "horizon_frames": miner.rollout_frames,
            "statistics": dict(miner.stat)}


def _allocation_results():
    options = [CropCandidate(0, 0, confidence=.9), CropCandidate(1, 1, confidence=.6),
               CropCandidate(2, 1, confidence=.5)]
    identity = "a" * 64
    scores = SimpleNamespace(signature=identity, predict=lambda values: values[6] + .9 * values[9])
    cost = CostProfile(identity, "synthetic", ((1, 2.), (2, 4.)), ((1, 1), (2, 1)))
    controls = dict(policy="value", hard_limit=2, remaining_ms=5., fallback=(), model=scores, cost=cost,
                    expected_model_signature=identity, expected_cost_signature=identity, allow_synthetic=True)
    arms = (("greedy", plan_crops(options, **controls)), ("beam", plan_crops(options, optimizer="beam", **controls)),
            ("beam_reduced_at_dispatch", plan_crops(options, optimizer="beam", dispatch_clock=lambda: 3., **controls)))
    return {label: {"crops": list(decision.requested), "synthetic_cost_ms": decision.estimated_ms,
                    "modeled_value": sum(step.value for step in decision.trace
                                         if step.index in decision.requested and step.value is not None)}
            for label, decision in arms}


def _linear_objective(signature, coefficients, *, intercept=0.):
    count = len(VALUE_FEATURES)
    return CropValueModel(signature, (0.,) * count, (1.,) * count,
                          tuple(coefficients.get(feature, 0.) for feature in VALUE_FEATURES), intercept, 1)


def crowded_allocation():
    """Replay the same interaction under three crop limits and three optimizers."""
    identity = "a" * 64
    raw = [CropCandidate(index, index, confidence=.9 - index / 20) for index in range(10)] + [
        CropCandidate(index, 10, confidence=.1, ambiguity=1.) for index in (10, 11)
    ]
    cost = CostProfile(identity, "synthetic", tuple((size, 2. * size) for size in range(1, 4)),
                       tuple((size, 1) for size in range(1, 4)))
    model = _linear_objective(identity, {"confidence": 1., "component_selected_ambiguity": 3.})
    common = dict(policy="value", hard_limit=3, fallback=(), cost=cost, model=model,
                  expected_model_signature=identity, expected_cost_signature=identity, allow_synthetic=True)
    budgets = []
    for size in range(1, 4):
        controls = dict(common, remaining_ms=2. * size)
        decisions = {name: plan_crops(raw, optimizer=name, **controls) for name in ("greedy", "beam", "factorized")}
        budgets.append({"crop_limit": size, "synthetic_budget_ms": 2 * size, "arms": {
            name: {"crops": list(decision.requested),
                   "modeled_value": round(sum(step.value for step in decision.trace
                                              if step.index in decision.requested and step.value is not None), 8),
                   "work": decision.search.expansions if decision.search else None,
                   "model_queries": decision.search.model_queries if decision.search else None,
                   "optimal_for_model": decision.search.optimal_for_model if decision.search else None}
            for name, decision in decisions.items()
        }})
    return {"candidates": [{"index": item.index, "component": item.component, "base": item.confidence,
                            "group_slope": model.count_slopes()[1] * item.ambiguity} for item in raw],
            "budgets": budgets}


def optimizer_study(trials, *, seed=19):
    """Compare approximate search to an independent, exhaustive six-target oracle."""
    if type(trials) is not int or not 1 <= trials <= 128:
        raise ValueError("Choose between 1 and 128 trials per synthetic regime")
    rng = np.random.default_rng(seed)
    identity = "a" * 64
    cost = CostProfile(identity, "synthetic", ((1, 1.), (2, 2.), (3, 3.), (4, 4.)),
                       ((1, 1), (2, 1), (3, 1), (4, 1)))
    controls = dict(policy="value", remaining_ms=4., fallback=(), cost=cost,
                    expected_model_signature=identity, expected_cost_signature=identity, allow_synthetic=True)
    regimes = {"additive": (0, 1), "substitutes": (-7, 0), "complements": (1, 8), "mixed": (-7, 8)}
    keys = ("greedy", "beam_width_2", "beam_width_8", "factorized")
    model = _linear_objective(identity, {"confidence": 14., "component_selected": -7.,
                                        "component_selected_ambiguity": 14.}, intercept=-5.)
    report = {}
    for regime, bounds in regimes.items():
        regrets = {name: [] for name in keys}
        expansions = {name: [] for name in keys if name != "greedy"}
        for _ in range(trials):
            base = rng.integers(-5, 10, size=6).tolist()
            interactions = rng.integers(*bounds, size=6).tolist()
            capacity = int(rng.integers(2, 5))

            def exact(path):
                before = []
                total = 0
                for index in path:
                    total += base[index] + interactions[index] * before.count(index % 3)
                    before.append(index % 3)
                return total

            optimum = max(exact(path) for size in range(capacity + 1) for path in permutations(range(6), size))
            raw = [CropCandidate(index, index % 3, confidence=(base[index] + 5) / 14,
                                 ambiguity=(interactions[index] + 7) / 14) for index in range(6)]
            decisions = (
                plan_crops(raw, hard_limit=capacity, model=model, **controls),
                plan_crops(raw, hard_limit=capacity, model=model, optimizer="beam", beam_width=2, **controls),
                plan_crops(raw, hard_limit=capacity, model=model, optimizer="beam", beam_width=8, **controls),
                plan_crops(raw, hard_limit=capacity, model=model, optimizer="factorized", **controls),
            )
            for name, decision in zip(keys, decisions, strict=True):
                chosen = set(decision.requested)
                ordered = tuple(step.index for step in decision.trace if step.index in chosen)
                discrepancy = optimum - exact(ordered)
                if discrepancy < 0:
                    raise RuntimeError("Optimizer exceeded the exhaustive crop objective")
                regrets[name].append(discrepancy)
                if name in expansions:
                    expansions[name].append(decision.search.expansions)
        report[regime] = {
            name: {"exact_optima": sum(value == 0 for value in rows), "mean_regret": float(np.mean(rows)),
                   "max_expansions": max(expansions[name]) if name in expansions else None}
            for name, rows in regrets.items()
        }
    return {"trials_per_regime": trials, "seed": seed, "objective": "synthetic_path_value_without_road_performance_claim",
            "regimes": report}


def run_lab(*, study_trials=0):
    report = {"protocol": PROTOCOL, "evidence": "SYNTHETIC_CONTRACT_ONLY", "real_validation": "SERVER_VALIDATION_PENDING",
            "continuations": {"delayed_harm": _continuation_results("crossing-delayed-harm", HARM_CROSSING, 23),
                              "recovery_gain": _continuation_results("crossing-recovery-gain", GAIN_CROSSING, 28)},
            "allocation": _allocation_results(), "crowded_allocation": crowded_allocation()}
    if study_trials:
        report["optimizer_study"] = optimizer_study(study_trials)
    return report


def render_markdown(report):
    lines = [
        "# 路口身份与外观计算实验室",
        "",
        "合成机制验证。真实数据、模型和设备效果为 SERVER_VALIDATION_PENDING。",
        "",
        "## 一次追加外观为何会改变后续身份",
        "",
        "两名行人交错时，先克隆同一轨迹状态，再比较取与不取某个 crop。之后两条分支使用相同的按需策略。"
        "表里是跟踪器实际执行得到的符号效应。正数表示少一次身份错误，负数表示多一次。",
        "",
        "| 例子 | 帧 | 检测索引 | 当前收益 | 后续两帧收益 | 后续可信机会 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for label, scenario in zip(("延迟退化", "身份恢复"), report["continuations"].values(), strict=True):
        for result in scenario["effects"]:
            if result["future"]:
                lines.append(f'| {label} | {result["frame"]} | {result["detection"]} | {result["immediate"]:+d} '
                             f'| {result["future"]:+d} | {result["future_opportunities"]} |')
    lines.extend(["", "## 计算预算变小时该重选哪个组合", "",
                  "| 策略 | 选择的检测索引 | 模拟成本 | 模型估值 |", "| --- | --- | --- | --- |"])
    labels = {"greedy": "逐次贪心", "beam": "组合搜索", "beam_reduced_at_dispatch": "编码前预算缩短"}
    for label, result in report["allocation"].items():
        values = ", ".join(map(str, result["crops"]))
        lines.append(f'| {labels[label]} | {values} | {result["synthetic_cost_ms"]:g} ms '
                     f'| {result["modeled_value"]:.2f} |')
    lines.extend(["", "这里的估值和成本来自固定反例。真实道路上需要检查收益、身份错误、时限和保护类别。", "",
                  "## 拥挤候选的组内协同", "",
                  "12 个候选中，10、11 属于同一竞争组。两者单独估值很低，第二次提取依赖组内已经选择第一次。",
                  "", "| crop 上限 | 策略 | 所选检测 | 模型估值 |", "| --- | --- | --- | --- |"])
    for budget in report["crowded_allocation"]["budgets"]:
        for arm, result in budget["arms"].items():
            crops = ", ".join(map(str, result["crops"]))
            lines.append(f'| {budget["crop_limit"]} | {arm} | {crops} | {result["modeled_value"]:g} |')
    lines.append("")
    if study := report.get("optimizer_study"):
        lines.extend(["## 合成组合问题的穷举对照", "",
                      "| 模型情形 | 策略 | 命中最优 | 平均估值差 | 最大扩展 |",
                      "| --- | --- | --- | --- | --- |"])
        for regime, metrics in study["regimes"].items():
            for arm, result in metrics.items():
                search_work = result["max_expansions"]
                lines.append(f'| {regime} | {arm} | {result["exact_optima"]}/{study["trials_per_regime"]} '
                             f'| {result["mean_regret"]:.2f} | {"—" if search_work is None else search_work} |')
        lines.append("")
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--study-trials", type=int, choices=range(129), default=0,
                        help="Run a bounded exhaustive study per synthetic regime")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("choose a fresh output path")
    result = run_lab(study_trials=args.study_trials)
    body = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n" if args.format == "json" else (
        render_markdown(result)
    )
    if args.output is None:
        print(body, end="")
    else:
        with atomic_file(args.output) as handle:
            handle.write(body)


if __name__ == "__main__":
    main()
