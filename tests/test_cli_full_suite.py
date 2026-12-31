"""End-to-end CLI tests covering all focused DriveSense-X Core subcommands via parser() + run()."""

from __future__ import annotations

from pathlib import Path

from drivesense.__main__ import parser, run
from drivesense.datasets import generate_multicamera_3d_benchmark_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(argv: list[str]):
    args = parser().parse_args(argv)
    return run(args)


def test_cli_encode_v2x_and_convert_tracks(tmp_path: Path):
    scene = generate_multicamera_3d_benchmark_dataset(tmp_path / "scene", n_frames=10, seed=11)
    tracks = Path(scene["ego_tracks_jsonl"])

    # 1. Binary CRC-16 ETSI TS 103 324 CPM wire codec
    cpm_bin = tmp_path / "stream.cpm.bin"
    enc = _run_cli(["encode-v2x", "--predictions", str(tracks), "--output", str(cpm_bin), "--include-reid"])
    assert cpm_bin.exists() and cpm_bin.stat().st_size > 20
    assert enc["frames_encoded"] == 10
    assert enc["crc_verified_frames"] == 10
    assert enc["compression_ratio"] > 3.5

    # 2. Cross-format track converter: drivesense -> kitti -> mot -> sumo_fcd -> drivesense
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


def test_cli_bdd_real_evidence_and_3d_perception(tmp_path: Path):
    # Real RTX A6000 BDD100K evidence audit
    bdd_out = tmp_path / "bdd.json"
    bdd = _run_cli(["audit-bdd-evidence", "--repo-root", str(REPO_ROOT), "--output", str(bdd_out)])
    assert bdd_out.exists()
    assert bdd["arms_count"] == 28
    assert bdd["key_findings"]["g2_pairs_passed"] == "6/6"

    # 3D LiDAR RANSAC + DBSCAN + L-Shape
    l3_out = tmp_path / "lidar3d.json"
    l3 = _run_cli(["detect-lidar-3d", "--frames", "4", "--seed", "42", "--output", str(l3_out)])
    assert l3_out.exists() and l3["ground_segmentation"]["ransac_f1"] >= 0.98

    # 6-DoF LiDAR-Camera SE(3) GNC-IRLS Calibration
    lc_out = tmp_path / "calib.json"
    lc = _run_cli(["calibrate-lidar-cam", "--trials", "4", "--seed", "42", "--output", str(lc_out)])
    assert lc_out.exists() and lc["methods"]["gnc_se3_irls"]["mean_rot_err_deg"] < 0.1

    # 3D Multi-Res NDT Registration
    nd_out = tmp_path / "ndt.json"
    nd = _run_cli(["register-ndt-3d", "--trials", "4", "--seed", "42", "--output", str(nd_out)])
    assert nd_out.exists() and nd["methods"]["multires_3d_ndt_se3"]["convergence_rate_lt_0p25m"] == 1.0

    # Monocular 3D Epipolar VO
    vo_out = tmp_path / "vo.json"
    vo = _run_cli(["solve-epipolar-vo", "--frames", "8", "--seed", "42", "--output", str(vo_out)])
    assert vo_out.exists() and vo["methods"]["ransac_epipolar_cheirality_vo"]["mean_rot_err_deg"] < 1.5

    # Vertical-depth CS CLI checks: BDD100K failure audit, 4-regime MOT ablation, 3D Camera-LiDAR Fusion, Edge Profiler
    bf_out = tmp_path / "bdd_failures.json"
    bf = _run_cli(["audit-bdd-failures", "--repo-root", str(REPO_ROOT), "--output", str(bf_out)])
    assert bf_out.exists() and bf["sequences_audited"] == 100
    assert bf["recall_hota_correlation"]["vehicle_pearson_r"] > 0.65

    ta_out = tmp_path / "tracker_ablation.json"
    ta = _run_cli(["ablate-trackers", "--frames", "24", "--seed", "42", "--output", str(ta_out)])
    assert ta_out.exists() and len(ta["overall_summary"]) == 5

    cf_out = tmp_path / "cam_lidar.json"
    cf = _run_cli(["fuse-camera-lidar", "--frames", "2", "--seed", "42", "--output", str(cf_out)])
    assert cf_out.exists() and cf["gnc_recalibrated_match_rate"] >= 0.90

    ep_out = tmp_path / "edge_prof.json"
    ep = _run_cli(["profile-edge-runtime", "--repo-root", str(REPO_ROOT), "--output", str(ep_out)])
    assert ep_out.exists() and ep["int8_calibration"]["kl_sqnr_gain_over_minmax_db"] > 10.0
    assert ep["fused_graph_ir_proof"]["formal_verification"]["zero_aliasing_proven"] is True

    # Sprint 2 vertical-depth CS CLI checks: Deep BDD100K audit, Pixel CMC, BEV Occupancy, CTRA EKF, CPU Kernels, Grid A*+LQR
    bd_out = tmp_path / "bdd_deep.json"
    bd = _run_cli(["audit-bdd-deep", "--repo-root", str(REPO_ROOT), "--output", str(bd_out)])
    assert bd_out.exists() and bd["oracle_error_decomposition"]["HUMAN"]["detector_share_of_total_error_pct"] > 90.0

    vc_out = tmp_path / "vcmc.json"
    vc = _run_cli(["benchmark-visual-cmc", "--frames", "12", "--seed", "42", "--output", str(vc_out)])
    assert vc_out.exists() and vc["methods"]["ransac_pyramidal_lk_ours"]["shift_rmse_px"] < 0.15

    occ_out = tmp_path / "bev_occ.json"
    occ = _run_cli(["benchmark-bev-occupancy", "--steps", "14", "--seed", "42", "--output", str(occ_out)])
    assert occ_out.exists() and occ["vru_blindspot_recall_gain_pp"] > 70.0

    ekf_out = tmp_path / "ctra_ekf.json"
    ekf = _run_cli(["benchmark-ctra-ekf", "--steps", "80", "--seed", "42", "--output", str(ekf_out)])
    assert ekf_out.exists() and ekf["summary"]["outlier_rejection_recall_pct"] >= 90.0

    ipm_out = tmp_path / "ipm_lanes.json"
    ipm = _run_cli(["benchmark-ipm-lanes", "--frames", "8", "--seed", "42", "--output", str(ipm_out)])
    assert ipm_out.exists() and ipm["summary"]["corridor_rmse_reduction_pct"] > 50.0

    ck_out = tmp_path / "cpu_kernels.json"
    ck = _run_cli(["benchmark-cpu-kernels", "--seed", "42", "--output", str(ck_out)])
    assert ck_out.exists() and ck["headline_speedups"]["kdtree_speedup_at_3500_x"] > 8.0

    ga_out = tmp_path / "grid_astar.json"
    ga = _run_cli(["navigate-grid-astar", "--seed", "42", "--output", str(ga_out)])
    assert ga_out.exists() and ga["methods"]["coop_astar_edt_spline_lqr"]["vru_collision"] is False

    # Sprint 3 pure-CS CLI checks: Detection Losses, MOT Verifier, Stereo SGM, Surround BEV, AMCL, ONNX, RTOS, Behavior FSM, MPPI
    dl_out = tmp_path / "det_losses.json"
    dl = _run_cli(["benchmark-det-losses", "--seed", "19", "--output", str(dl_out)])
    assert dl_out.exists() and dl["summary"]["ciou_non_overlap_final_iou"] > 0.90

    mv_out = tmp_path / "mot_ver.json"
    mv = _run_cli(["verify-mot-metrics", "--frames", "30", "--seed", "19", "--output", str(mv_out)])
    assert mv_out.exists() and mv["summary"]["perfect_hota"] == 1.0

    st_out = tmp_path / "stereo.json"
    st = _run_cli(["benchmark-stereo-depth", "--seed", "19", "--output", str(st_out)])
    assert st_out.exists() and st["summary"]["mismatch_bad1_reduction_pct"] > 75.0

    sr_out = tmp_path / "surround.json"
    sr = _run_cli(["benchmark-surround-bev", "--frames", "16", "--seed", "19", "--output", str(sr_out)])
    assert sr_out.exists() and sr["summary"]["idsw_reduction_pct"] >= 90.0

    am_out = tmp_path / "amcl.json"
    am = _run_cli(["benchmark-amcl-localization", "--seeds", "7", "--steps", "50", "--output", str(am_out)])
    assert am_out.exists() and am["summary"]["kidnap_augmented_amcl_recovery_rate"] == 1.0

    rt_out = tmp_path / "rtos.json"
    rt = _run_cli(["benchmark-rtos-systems", "--seed", "19", "--output", str(rt_out)])
    assert rt_out.exists() and rt["summary"]["edf_shed_critical_timely_pct"] == 100.0

    bh_out = tmp_path / "behavior.json"
    bh = _run_cli(["simulate-ad-behavior", "--seeds", "19", "--output", str(bh_out)])
    assert bh_out.exists() and bh["summary"]["coop_emergency_brake_steps"] == 0.0

    mp_out = tmp_path / "mppi.json"
    mp = _run_cli(["plan-mppi", "--seeds", "7", "--samples", "128", "--output", str(mp_out)])
    assert mp_out.exists() and mp["summary"]["mppi_warm_collisions"] == 0

    bt_out = tmp_path / "bev_tf.json"
    bt = _run_cli(["benchmark-bev-transformer", "--train", "16", "--test", "8", "--seed", "19", "--output", str(bt_out)])
    assert bt_out.exists() and bt["summary"]["bevformer_nominal_iou"] > bt["summary"]["ipm_nominal_iou"]

    sq_out = tmp_path / "spline_qp.json"
    sq = _run_cli(["optimize-spline-qp", "--output", str(sq_out)])
    assert sq_out.exists() and sq["summary"]["qp_corridor_violations"] == 0 and sq["summary"]["qp_friction_violations"] == 0

    dc_out = tmp_path / "dist_cons.json"
    dc = _run_cli(["benchmark-distributed-consensus", "--trials", "20", "--seed", "19", "--output", str(dc_out)])
    assert dc_out.exists() and dc["summary"]["byzantine_detection_recall_pct"] >= 98.0

    vio_out = tmp_path / "imu_vio.json"
    vio = _run_cli(["benchmark-imu-vio", "--seed", "19", "--output", str(vio_out)])
    assert vio_out.exists() and vio["summary"]["vio_full_blackout_rmse_m"] < 0.15

    ood_out = tmp_path / "ood.json"
    ood = _run_cli(["benchmark-ood-uncertainty", "--seed", "19", "--output", str(ood_out)])
    assert ood_out.exists() and ood["summary"]["epistemic_mi_ood_auroc"] > 0.95

    sys_out = tmp_path / "sys_roof.json"
    sysr = _run_cli(["benchmark-systems-roofline", "--seed", "19", "--output", str(sys_out)])
    assert sys_out.exists() and sysr["summary"]["soa_exact_match"] is True and sysr["summary"]["spsc_torn_frames"] == 0


def test_cli_realtime_edge_systems_and_compiler(tmp_path: Path):
    # OS-threaded async ring buffer
    a_out = tmp_path / "async.json"
    ares = _run_cli(["benchmark-async", "--frames", "32", "--seed", "19", "--output", str(a_out)])
    assert a_out.exists() and len(ares["summary"]) == 3

    # FP16/INT8 PTQ & Jetson Orin Roofline
    q_out = tmp_path / "quant.json"
    qres = _run_cli(["audit-quant-roofline", "--output", str(q_out)])
    assert q_out.exists() and qres["orin_nano_int8_speedup_x"] >= 4.0

    # Operator fusion & static liveness memory-arena compiler
    tc_out = tmp_path / "comp.json"
    tc = _run_cli(["compile-edge-graph", "--seed", "42", "--output", str(tc_out)])
    assert tc_out.exists() and tc["improvements"]["peak_memory_reduction_pct"] >= 75.0

    # Edge hardware deployment optimizer
    e_out = tmp_path / "edge.json"
    er = _run_cli(["optimize-edge", "--hardware", "jetson_agx_orin", "--target-fps", "30", "--output", str(e_out)])
    assert e_out.exists() and "recommended_config" in er


def test_cli_forecasting_planning_and_5layer_corridor(tmp_path: Path):
    # Social Attention Transformer
    sa_out = tmp_path / "social_attn.json"
    sares = _run_cli(["train-social-attn", "--seed", "17", "--output", str(sa_out)])
    assert sa_out.exists() and sares["ade_reduction_vs_nonsocial_mlp_pct"] > 50.0

    # Classical planners: Frenet Optimal Lattice & Kinematic Bicycle NMPC
    fr_out = tmp_path / "frenet.json"
    fr = _run_cli(["plan-frenet-lattice", "--output", str(fr_out)])
    assert fr_out.exists() and fr["completed_overtake"] is True

    nm_out = tmp_path / "nmpc.json"
    nm = _run_cli(["plan-bicycle-nmpc", "--output", str(nm_out)])
    assert nm_out.exists() and nm["completed_overtake"] is True

    ptc_out = tmp_path / "path_track.json"
    ptc = _run_cli(["track-path-control", "--speed", "13.0", "--seed", "42", "--output", str(ptc_out)])
    assert ptc_out.exists() and ptc["lqr_cte_reduction_vs_pure_pursuit_pct"] >= 75.0

    # End-to-End 5-Layer AD + Cooperative Corridor Integration
    e2e_out = tmp_path / "corridor_e2e.json"
    e2e = _run_cli(["run-ad-corridor", "--seeds", "11", "23", "--output", str(e2e_out)])
    assert e2e_out.exists() and len(e2e["summary"]) == 3
    by_mode = {r["mode"]: r for r in e2e["summary"]}
    assert by_mode["drivesense_full_integrated"]["timely_rate_30hz_mean"] >= 0.92
    assert by_mode["drivesense_full_integrated"]["blind_spot_recovery_rate_mean"] >= 0.85

    # End-to-End 7-Fault Injection & Compound-Fault CTMC Dependability
    fres_out = tmp_path / "fault_resilience.json"
    fres = _run_cli(["fault-resilience", "--seed", "19", "--trials", "10", "--output", str(fres_out)])
    assert fres_out.exists()
    assert fres["summary"]["fault_sla_passed"] == 7
    assert fres["summary"]["drivesense_mean_survival_pct"] >= 90.0
    assert fres["summary"]["ctmc_mttuf_gain_x"] > 50.0


def test_track_adapters_preserve_native_and_legacy_rectangles(tmp_path):
    import csv
    import json
    from drivesense.datasets.adapters import (
        dsx_jsonl_to_kitti_tracking, dsx_jsonl_to_motchallenge,
        kitti_tracking_to_dsx_jsonl, motchallenge_to_dsx_jsonl,
    )
    from drivesense.track_io import read_track_records

    src = tmp_path / "scene.jsonl"
    kitti, mot = tmp_path / "kitti.txt", tmp_path / "mot.txt"
    converted = tmp_path / "converted.jsonl"
    corners = [600., 405., 643., 500.]
    extent = [600., 405., 43., 95.]
    legacy = {"schema_version": "drivesense-tracks-v2", "source_format": "kitti_tracking"}
    for header, key, box in [({}, "bbox", corners), ({}, "bbox_xywh", extent),
                             (legacy, "bbox", extent), (dict(legacy, bbox_format="xyxy"), "bbox", corners)]:
        row = {"frame": {"index": 17}, "tracks": [{"track_id": 2, key: box, "class_id": 2}]}
        src.write_text(json.dumps({"type": "tracks", **header}) + "\n" + json.dumps(row) + "\n")
        dsx_jsonl_to_kitti_tracking(src, kitti)
        dsx_jsonl_to_motchallenge(src, mot)
        assert list(map(float, kitti.read_text().split()[6:10])) == corners
        assert list(map(float, next(csv.reader(mot.read_text().splitlines()))[:6])) == [18, 2, *extent]
        for export, file in [(kitti_tracking_to_dsx_jsonl, kitti), (motchallenge_to_dsx_jsonl, mot)]:
            export(file, converted)
            meta, frame = read_track_records(converted)
            assert meta["bbox_format"] == "xyxy"
            assert frame["frame"]["index"] == 17
            assert frame["tracks"][0]["bbox"] == corners


def test_cpm_stream_preserves_source_on_failure_and_counts_prefixes(tmp_path):
    import json
    import struct
    import pytest
    from drivesense.cooperation.v2x_codec import decode_cpm, encode_tracks_jsonl_to_cpm_stream

    src, out = tmp_path / "src.jsonl", tmp_path / "frames.bin"
    obj = {"track_id": 8, "x_m": 8., "y_m": 2., "embedding": [0., 1.], "cov_xx": .75}
    valid = '{"type":"tracks"}\n' + json.dumps({"tracks": [obj]}) + "\n"
    src.write_text(valid)
    with pytest.raises(ValueError):
        encode_tracks_jsonl_to_cpm_stream(src, src)
    assert src.read_text() == valid
    manifest = encode_tracks_jsonl_to_cpm_stream(src, out, include_reid_int8=True)
    wire = out.read_bytes()
    assert manifest["binary_total_bytes"] == len(wire) == struct.unpack("!I", wire[:4])[0] + 4
    msg = decode_cpm(wire[4:])
    assert msg.timestamp_ms == 0
    assert msg.objects[0].cov_xx == .75
    assert msg.objects[0].embedding[1] == 1.
    src.write_text(valid + json.dumps({"tracks": [obj] * 256}) + "\n")
    with pytest.raises(ValueError, match="255"):
        encode_tracks_jsonl_to_cpm_stream(src, out)
    assert out.read_bytes() == wire


def test_wire_rejects_invalid_values_and_overfull_phase_list():
    import pytest
    from drivesense.cooperation.v2x_codec import (
        CPMMessage, SPaTMessage, SPaTPhaseGroup, encode_cpm, encode_spat, decode_spat,
    )
    phase = SPaTPhaseGroup(1, "GREEN", 0., 1.)
    good = SPaTMessage(1, 1, (phase,) * 255)
    assert decode_spat(encode_spat(good)) == good
    with pytest.raises(ValueError):
        encode_spat(SPaTMessage(1, 1, (phase,) * 256))
    with pytest.raises(ValueError):
        encode_spat(SPaTMessage(1, 1, (SPaTPhaseGroup(1, "INVALID", 0., 1.),)))
    with pytest.raises(ValueError):
        encode_cpm(CPMMessage(1, 1, float("nan"), 0., 0., ()))


def test_sumo_roundtrip_keeps_actor_identity_velocity_and_subsecond_time(tmp_path):
    import json
    import xml.etree.ElementTree as ET
    import pytest
    from drivesense.datasets.adapters import dsx_jsonl_to_sumo_fcd_xml, sumo_fcd_xml_to_dsx_jsonl

    source = tmp_path / "scene.xml"
    source.write_text("""<fcd-export>
    <timestep time="1.00037">
      <vehicle id="a&amp;b" x="2.312" y="-3.414" speed="4.136" angle="270" type="truck"/>
      <person id="a&amp;b" x="0" y="4" speed="1.5" angle="180"/>
      <vehicle id="c" x="10" y="1" speed="0" angle="33" type="passenger"/>
    </timestep><timestep time="1.00137"/></fcd-export>""")
    middle, final = tmp_path / "tracks.jsonl", tmp_path / "final.xml"
    result = sumo_fcd_xml_to_dsx_jsonl(source, middle)
    assert result["unique_actors"] == 3
    row = json.loads(middle.read_text().splitlines()[1])
    assert len({o["track_id"] for o in row["tracks"]}) == 3
    dsx_jsonl_to_sumo_fcd_xml(middle, final)
    frames = list(ET.parse(final).getroot())
    assert [float(f.get("time")) for f in frames] == pytest.approx([1.00037, 1.00137])
    car, person, parked = frames[0]
    assert [car.get("id"), person.get("id"), parked.get("id")] == ["a&b", "a&b", "c"]
    assert float(car.get("x")) == pytest.approx(2.312)
    assert float(car.get("y")) == pytest.approx(-3.414)
    assert float(car.get("speed")) == pytest.approx(4.136)
    assert [float(x.get("angle")) for x in frames[0]] == pytest.approx([270., 180., 33.])


def test_sumo_export_infers_heading_and_speed_from_velocity(tmp_path):
    import json
    import xml.etree.ElementTree as ET
    import pytest
    from drivesense.datasets.adapters import dsx_jsonl_to_sumo_fcd_xml

    source, output = tmp_path / "native.jsonl", tmp_path / "out.xml"
    source.write_text(json.dumps({"tracks": [
        dict(track_id=1, class_id=2, x_m=2., y_m=4., vx_mps=-3., vy_mps=4.)
    ]}) + "\n")
    dsx_jsonl_to_sumo_fcd_xml(source, output)
    vehicle = ET.parse(output).find("timestep/vehicle")
    assert float(vehicle.get("speed")) == 5.
    assert float(vehicle.get("angle")) == pytest.approx(323.130102, abs=.00001)


def test_converters_leave_source_and_existing_destination_intact_on_error(tmp_path):
    import json
    import pytest
    from drivesense.datasets.adapters import (
        dsx_jsonl_to_motchallenge, dsx_jsonl_to_kitti_tracking, dsx_jsonl_to_sumo_fcd_xml,
        kitti_tracking_to_dsx_jsonl, motchallenge_to_dsx_jsonl,
    )

    source, output = tmp_path / "input.jsonl", tmp_path / "output.txt"
    row = {"tracks": [{"track_id": 1, "bbox": [10, 500, 20, 510]}]}
    text = json.dumps(row) + "\n"
    for fn in (dsx_jsonl_to_motchallenge, dsx_jsonl_to_kitti_tracking, dsx_jsonl_to_sumo_fcd_xml):
        source.write_text(text)
        with pytest.raises(ValueError):
            fn(source, source)
        assert source.read_text() == text
        source.write_text(text + '{"tracks":[{"track_id": 4}]}\n')
        output.write_text("previous result")
        with pytest.raises(ValueError):
            fn(source, output)
        assert output.read_text() == "previous result"
    for fn in (kitti_tracking_to_dsx_jsonl, motchallenge_to_dsx_jsonl):
        for invalid in (0., -1., float("nan"), float("inf")):
            with pytest.raises(ValueError):
                fn(source, output, fps=invalid)


def test_importers_reject_partial_or_nonfinite_frames_without_publishing(tmp_path):
    import pytest
    from drivesense.datasets.adapters import (
        kitti_tracking_to_dsx_jsonl, motchallenge_to_dsx_jsonl, sumo_fcd_xml_to_dsx_jsonl,
    )

    src, dst = tmp_path / "in.txt", tmp_path / "save.jsonl"
    dst.write_text("keep")
    for convert, bad in (
        (motchallenge_to_dsx_jsonl, "1,2,10,20,30,40\n2,3,4"),
        (motchallenge_to_dsx_jsonl, "1,2,10,20,-1,40"),
        (motchallenge_to_dsx_jsonl, "1,2,10,20,30,40,nan"),
        (kitti_tracking_to_dsx_jsonl, "0 1 Car 0 0 0 1 2 3 4\n1 1 Car"),
        (kitti_tracking_to_dsx_jsonl, "0 1 Car 0 0 0 1 2 inf 4"),
        (sumo_fcd_xml_to_dsx_jsonl, '<fcd-export><timestep time="nan"/></fcd-export>'),
        (sumo_fcd_xml_to_dsx_jsonl, '<fcd-export><timestep><vehicle id="a" x="0"/></timestep></fcd-export>'),
    ):
        src.write_text(bad)
        with pytest.raises(ValueError):
            convert(src, dst)
        assert dst.read_text() == "keep"
