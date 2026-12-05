from argparse import Namespace
from pathlib import Path

import pytest

from drivesense.cache_contract import detector_contract
from drivesense.core import load_config
from drivesense.datasets.common import read_json, write_json
from scripts.phase0b import prepare_v2_2_detector_first as detector_first


@pytest.fixture
def registered_run(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    plan = read_json(repo / "review/v2_2_detector_first/V2_2_MINIMAL_EXPERIMENT_PLAN.json")
    frozen = repo / plan["pins"]["historical_base_config"]
    plan["pins"]["historical_base_config"] = str(frozen)
    sha = detector_first.file_sha
    args = Namespace(
        expected_code_sha="a" * 40, output_dir=tmp_path / "out", weights=tmp_path / "model.pt",
        split_policy=tmp_path / "policy.json", mot_images=tmp_path / "images/track/val",
        mot_gt=tmp_path / "gt", det_subset=tmp_path / "det", trackeval_root=tmp_path / "TrackEval",
        trackeval_archive=None, device="cuda:0", check=False,
    )
    args.weights.write_bytes(b"synthetic without model state")
    development = [f"dev{i}" for i in range(5)]
    image = args.mot_images / "dev0/01.jpg"
    for sequence in [*development, "sealed"]:
        current = args.mot_images / sequence
        current.mkdir(parents=True)
        (current / "01.jpg").write_bytes(sequence.encode())
    for sequence in development:
        write_json(args.mot_gt / f"{sequence}.json", [{"name": "01.jpg", "labels": []}])
    write_json(args.split_policy, {"version": 1, "train": ["train"], "development": development, "final": ["sealed"]})
    det_gt = args.det_subset / "det_val_dev_only.json"
    write_json(det_gt, [{"name": "dev0.jpg", "labels": []}])
    (args.det_subset / "images").mkdir()
    (args.det_subset / "images/dev0.jpg").write_bytes(b"dev-det")
    plan["scope"].update(mot_sequences=5, mot_frames=5, det_keyframes=1)
    plan["pins"].update(detector_weights_sha256=sha(args.weights), split_policy_sha256=sha(args.split_policy),
                        det_development_annotations_sha256=sha(det_gt))
    plan_path = tmp_path / "plan.json"
    write_json(plan_path, plan)
    monkeypatch.setattr(detector_first, "PLAN", plan_path)
    monkeypatch.setattr(detector_first, "clean_checkout", lambda *unused: None)
    monkeypatch.setattr(detector_first, "official_evaluators", lambda *unused: "verified-trackeval")
    monkeypatch.setattr(detector_first, "compute_code_sha256", lambda *unused: "d" * 64)
    return args, plan, development, image


def test_bind_is_single_factor_development_only_and_resume_rechecks_bytes(registered_run):
    args, _, development, image = registered_run
    assert detector_first.bind(args)["prepared_only"]
    root = args.output_dir
    dag = read_json(root / "dag.json")
    assert dag["locked_roles"] == ["final"]
    assert len(dag["tasks"]) == 9
    assert sum(task["resource"] == "gpu" for task in dag["tasks"]) == 4
    for task in dag["tasks"]:
        assert "sealed" not in " ".join(task["argv"] + task["input_files"])
    for case in read_json(root / "configs/matrix.json")["cases"].values():
        assert not case["cache"]
    assets = read_json(root / "resolved_assets.json")
    assert assets["sequences"] == development
    assert set(assets["mot_development_annotations_sha256"]) == {f"{name}.json" for name in development}
    with pytest.raises(ValueError, match="fresh output"):
        detector_first.bind(args)
    args.check = True
    assert detector_first.bind(args)["configured_arms"] == 2
    image.write_bytes(b"content changed after preparation")
    with pytest.raises(ValueError, match="Prepared input or binding changed"):
        detector_first.bind(args)


def test_bind_rejects_extra_det_images_without_creating_dag(registered_run):
    args, _, _, _ = registered_run
    (args.det_subset / "images/sealed.jpg").write_bytes(b"sealed")
    with pytest.raises(ValueError, match="exactly the pinned development"):
        detector_first.bind(args)
    assert not args.output_dir.exists()


def test_summary_reads_official_ap_and_refuses_changed_receipted_result(registered_run):
    args, plan, development, _ = registered_run
    detector_first.bind(args)
    root = args.output_dir
    assets = read_json(root / "resolved_assets.json")
    pins = assets["pins"]
    write = write_json

    def receipt(task, paths):
        write(root / f"watchdog/receipts/{task}.receipt.json", {
            "task_id": task, "code_sha256": assets["code_sha256"], "exit_code": 0,
            "acceptance_verdict": {"engineering_ok": True},
            "output_digests": {str(p): detector_first.file_sha(p) for p in paths},
        })

    for index, arm in enumerate(detector_first.ARMS):
        det_dir = root / "det"
        det_dir.mkdir(exist_ok=True)
        cache = det_dir / f"{arm}.jsonl"
        cache.write_text("{}\n", encoding="utf-8")
        cache_sha = detector_first.file_sha(cache)
        pin = cache.with_suffix(".jsonl.pin.json")
        contract = detector_contract(load_config(root / f"configs/{arm}.det.json"),
                                     Namespace(source=args.det_subset / "images", source_kind="sequence"))
        detector_model = {"sha256": pins["detector_weights_sha256"]}
        write(pin, {"sha256": cache_sha, "contract": contract, "detector_models": {"detector": detector_model}})
        receipt(f"{arm}-det-cache", [cache, pin])
        for suffix in ("ap", "pedestrian-ap"):
            ap_json = det_dir / f"{arm}.{suffix}.json"
            write(ap_json, {
                "overall": {"AP50": 0.2 + index / 10},
                "per_class": {"pedestrian": {"all": {"AP50": 0.75}}}, "unsupported_classes": ["rider"],
                "official_pycocotools_used": True, "FILTERED_CACHE_NOT_STANDARD_AP": False,
                "detector_cache_confidence": 0.001, "frames_evaluated": 1,
                "operating_point": {"confidence": 0.45, "iou": 0.5},
                "pycocotools_cross_check": {"pycocotools_official": {"AP50": 0.2 + index / 10}},
                "provenance": {"final_split_excluded": True, "predictions_sha256": cache_sha,
                               "ground_truth_sha256": pins["det_development_annotations_sha256"],
                               "split_policy_sha256": pins["split_policy_sha256"]},
            })
            receipt(f"{arm}-det-{suffix}", [ap_json])
        directory = root / "arms" / arm
        results, mot = directory / "results.json", directory / f"{arm}.mot.json"
        write(results, [{"case": arm, "result": {
            "measurement_mode": "offline", "cache_replay_fps": None, "effective_modules": {"association": "iou"},
            "encoded_crops": 0, "feature_extraction_calls": 0,
            "evaluation_scope": {"role": "development", "sequences": development,
                                 "policy_sha256": pins["split_policy_sha256"]},
            "frame_counts": {"processed": 5}, "source_contract": {"frames_sha256": "same-pixels"},
            "ready_to_result_latency": {}, "detector_batch_latency": {}, "peak_torch_vram_mb": 6,
        }}])
        mot_values = dict.fromkeys(plan["evaluation"]["mot_diagnostics"], 0.2)
        mot_values.update(HOTA_HUMAN=0.2 + index / 10, FP_HUMAN=10)
        write(mot, {
            "summary": mot_values,
            "per_sequence": {name: {"HUMAN": {"HOTA": 0.2 + index / 10, "GT_Dets": 10}} for name in development},
            "annotation_sha256": assets["mot_development_annotations_sha256"],
            "evaluator": {"module_file": assets["trackeval_module"]},
            "run_provenance": {"models": {"detector": detector_model},
                               "config": {"detector": {"resolution": (640, 960)[index]}}},
        })
        receipt(f"{arm}-mot", [results, mot])
    summary = detector_first.summarize(root)
    assert summary["status"] == "PROMISING_DEVELOPMENT_SIGNAL"
    assert summary["pedestrian_ap50_delta"] == pytest.approx(0.1)
    assert summary["official_aggregate_delta"]["HOTA_HUMAN"] == pytest.approx(0.1)
    assert summary["sequence_equal_bootstrap"]["sequence_equal_weight_mean_delta"] == pytest.approx(0.1)
    ap_json.write_text("{}\n", encoding="utf-8")
    summary = detector_first.summarize(root)
    assert summary["status"] == "INCONCLUSIVE"
    assert "No valid task receipt" in summary["unavailable"][detector_first.ARMS[1]]
