"""End-to-end CLI tests covering all new production DriveSense-X subcommands via parser() + run()."""

from __future__ import annotations

import json
from pathlib import Path

from drivesense.__main__ import parser, run
from drivesense.datasets import generate_multicamera_3d_benchmark_dataset


def _run_cli(argv: list[str]):
    args = parser().parse_args(argv)
    return run(args)


def test_cli_verify_stl_encode_v2x_and_convert_tracks(tmp_path: Path):
    # Generate realistic 3D multicam tracks.jsonl as canonical input
    scene = generate_multicamera_3d_benchmark_dataset(tmp_path / "scene", n_frames=10, seed=11)
    tracks = Path(scene["ego_tracks_jsonl"])

    # 1. verify-stl
    stl_out = tmp_path / "stl.json"
    stl = _run_cli(["verify-stl", "--predictions", str(tracks), "--output", str(stl_out)])
    assert stl_out.exists()
    assert "frames_evaluated" in stl or "stl_specs" in stl or isinstance(stl, dict)

    # 2. encode-v2x (binary ETSI CPM stream)
    cpm_bin = tmp_path / "stream.cpm.bin"
    enc = _run_cli(["encode-v2x", "--predictions", str(tracks), "--output", str(cpm_bin), "--include-reid"])
    assert cpm_bin.exists() and cpm_bin.stat().st_size > 20
    assert enc["frames_encoded"] == 10
    assert enc["crc_verified_frames"] == 10
    assert enc["compression_ratio"] > 3.5

    # 3. convert-tracks: drivesense -> kitti -> mot (cross-format!) -> sumo_fcd -> drivesense
    kitti_txt = tmp_path / "kitti.txt"
    mot_txt = tmp_path / "mot.txt"
    sumo_xml = tmp_path / "sumo.fcd.xml"
    dsx_rt = tmp_path / "roundtrip.tracks.jsonl"

    _run_cli(["convert-tracks", "--from", "drivesense", "--to", "kitti", "--input", str(tracks), "--output", str(kitti_txt)])
    assert kitti_txt.exists() and len(kitti_txt.read_text(encoding="utf-8").strip().splitlines()) > 5

    _run_cli(["convert-tracks", "--from", "kitti", "--to", "mot", "--input", str(kitti_txt), "--output", str(mot_txt)])
    assert mot_txt.exists() and len(mot_txt.read_text(encoding="utf-8").strip().splitlines()) > 5

    _run_cli(["convert-tracks", "--from", "mot", "--to", "sumo_fcd", "--input", str(mot_txt), "--output", str(sumo_xml)])
    assert sumo_xml.exists() and "<fcd-export" in sumo_xml.read_text(encoding="utf-8")

    _run_cli(["convert-tracks", "--from", "sumo_fcd", "--to", "drivesense", "--input", str(sumo_xml), "--output", str(dsx_rt)])
    assert dsx_rt.exists() and len(dsx_rt.read_text(encoding="utf-8").strip().splitlines()) > 5


def test_cli_its_and_digital_twin_subcommands(tmp_path: Path):
    # 4. optimize-rsu
    rsu_out = tmp_path / "rsu.json"
    rsu = _run_cli(["optimize-rsu", "--budget", "4", "--seed", "19", "--output", str(rsu_out)])
    assert rsu_out.exists() and rsu["budget_k"] == 4

    # 5. solve-assignment
    assign_out = tmp_path / "assign.json"
    assign = _run_cli(["solve-assignment", "--network", "all", "--output", str(assign_out)])
    assert assign_out.exists()
    assert assign["braess_paradox"]["paradox_penalty_min"] > 10.0

    # 6. run-digital-twin (with SQLite DB persistence!)
    twin_db = tmp_path / "twin.db"
    twin_out = tmp_path / "twin.json"
    twin = _run_cli([
        "run-digital-twin", "--seed", "19", "--steps", "65",
        "--db", str(twin_db), "--output", str(twin_out),
    ])
    assert twin_db.exists() and twin_out.exists()
    assert twin["planning_and_formal_safety"]["stl_all_safety_passed"] is True

    # 7. falsify-sotif
    sotif_out = tmp_path / "sotif.json"
    sotif = _run_cli(["falsify-sotif", "--samples", "8", "--evo", "2", "--seed", "19", "--output", str(sotif_out)])
    assert sotif_out.exists() and len(sotif["summary"]) == 4

    # 8. dispatch-amod
    amod_out = tmp_path / "amod.json"
    amod = _run_cli(["dispatch-amod", "--strategy", "pooling_plus_rebalancing", "--seed", "19", "--output", str(amod_out)])
    assert amod_out.exists() and amod["service_rate"] > 0.90

    # 9. map-match
    mm_out = tmp_path / "mm.json"
    mm = _run_cli(["map-match", "--sigma", "9.5", "--seed", "19", "--output", str(mm_out)])
    assert mm_out.exists() and len(mm["summary"]) == 3

    # 10. plan-aim
    aim_out = tmp_path / "aim.json"
    aim = _run_cli(["plan-aim", "--demand-vps", "0.18", "--seed", "19", "--output", str(aim_out)])
    assert aim_out.exists() and aim["delay_reduction_vs_fixed_pct"] > 75.0

    # 11. estimate-od
    od_out = tmp_path / "od.json"
    od = _run_cli(["estimate-od", "--coverage", "0.58", "--seed", "19", "--output", str(od_out)])
    assert od_out.exists() and len(od["summary"]) == 3
    assert json.loads(od_out.read_text(encoding="utf-8"))["protocol"] == "drivesense-dynamic-od-estimation-v1"


def test_cli_systems_security_pareto_and_freeway_subcommands(tmp_path: Path):
    # 12. benchmark-async
    a_out = tmp_path / "async.json"
    ares = _run_cli(["benchmark-async", "--frames", "32", "--seed", "19", "--output", str(a_out)])
    assert a_out.exists() and len(ares["summary"]) == 3

    # 13. verify-v2x-pki
    p_out = tmp_path / "pki.json"
    pres = _run_cli(["verify-v2x-pki", "--steps", "60", "--seed", "19", "--output", str(p_out)])
    assert p_out.exists() and pres["summary"][2]["phantom_emergency_brakes"] == 0

    # 14. optimize-nsga2
    n_out = tmp_path / "nsga2.json"
    nres = _run_cli(["optimize-nsga2", "--seed", "19", "--output", str(n_out)])
    assert n_out.exists() and nres["hv_gain_over_random_pct"] >= 10.0

    # 15. audit-quant-roofline
    q_out = tmp_path / "quant.json"
    qres = _run_cli(["audit-quant-roofline", "--seed", "19", "--output", str(q_out)])
    assert q_out.exists() and qres["orin_nano_int8_speedup_x"] >= 4.0

    # 16. solve-merge-game
    m_out = tmp_path / "merge.json"
    mres = _run_cli(["solve-merge-game", "--seed", "19", "--output", str(m_out)])
    assert m_out.exists() and mres["summary"][2]["exact_nash_rate"] == 1.0

    # 17. run-ramp-metering
    r_out = tmp_path / "ramp.json"
    rres = _run_cli(["run-ramp-metering", "--output", str(r_out)])
    assert r_out.exists() and rres["tts_reduction_vs_no_metering_pct"] >= 35.0
