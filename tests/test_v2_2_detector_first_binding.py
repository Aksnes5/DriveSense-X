from argparse import Namespace
from pathlib import Path

import pytest
from PIL import Image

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
        Image.new("RGB", (32, 24)).save(current / "01.jpg")
    for sequence in development:
        write_json(args.mot_gt / f"{sequence}.json", [{"name": "01.jpg", "labels": []}])
    write_json(args.split_policy, {"version": 1, "train": ["train"], "development": development, "final": ["sealed"]})
    det_gt = args.det_subset / "det_val_dev_only.json"
    write_json(det_gt, [{"name": "dev0.jpg", "labels": []}])
    (args.det_subset / "images").mkdir()
    Image.new("RGB", (32, 24)).save(args.det_subset / "images/dev0.jpg")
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
    Image.new("RGB", (32, 24), "red").save(image)
    with pytest.raises(ValueError, match="Prepared input or binding changed"):
        detector_first.bind(args)


def test_bind_rejects_extra_det_images_without_creating_dag(registered_run):
    args, _, _, _ = registered_run
    (args.det_subset / "images/sealed.jpg").write_bytes(b"sealed")
    with pytest.raises(ValueError, match="exactly the pinned development"):
        detector_first.bind(args)
    assert not args.output_dir.exists()


def test_output_hash_and_task_id_alone_do_not_authorize_old_results(registered_run):
    args, _, _, _ = registered_run
    detector_first.bind(args)
    root = args.output_dir
    arm = detector_first.ARMS[0]
    task = f"{arm}-mot"
    results = root / f"arms/{arm}/results.json"
    write_json(results, [{"case": arm, "status": "passed"}])
    assets = read_json(root / "resolved_assets.json")
    write_json(root / f"watchdog/receipts/{task}.receipt.json", {
        "task_id": task, "code_sha256": assets["code_sha256"], "exit_code": 0,
        "acceptance_verdict": {"engineering_ok": True},
        "output_digests": {str(results): detector_first.file_sha(results)},
    })
    report = detector_first.summarize(root)
    assert report["status"] == "INCONCLUSIVE"
    assert report["unavailable"][task] == "receipt_task_or_command_mismatch"
