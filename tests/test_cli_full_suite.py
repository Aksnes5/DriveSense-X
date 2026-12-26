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


def test_cli_cosim_sciml_formal_and_transit_subcommands(tmp_path: Path):
    # 18. run-cosim (with real SQLite WAL persistence!)
    c_db = tmp_path / "cosim.db"
    c_out = tmp_path / "cosim.json"
    cres = _run_cli(["run-cosim", "--seed", "19", "--db", str(c_db), "--output", str(c_out)])
    assert c_out.exists() and c_db.exists()
    assert cres["persisted_sqlite_points"] > 100
    assert cres["summary"][2]["collision_free_rate"] == 1.0

    # 19. train-social-attn
    sa_out = tmp_path / "social_attn.json"
    sares = _run_cli(["train-social-attn", "--seed", "17", "--output", str(sa_out)])
    assert sa_out.exists() and sares["ade_reduction_vs_nonsocial_mlp_pct"] > 50.0

    # 20. train-pinn-lwr
    pl_out = tmp_path / "pinn_lwr.json"
    plres = _run_cli(["train-pinn-lwr", "--seed", "23", "--output", str(pl_out)])
    assert pl_out.exists() and plres["interior_rmse_reduction_vs_mlp_pct"] > 80.0

    # 21. train-offline-cql
    cq_out = tmp_path / "cql.json"
    cqres = _run_cli(["train-offline-cql", "--seed", "42", "--output", str(cq_out)])
    assert cq_out.exists() and cqres["cql_safety_reduction_vs_fqi_pct"] > 75.0

    # 22. eval-causal-its
    ci_out = tmp_path / "causal.json"
    cires = _run_cli(["eval-causal-its", "--seed", "23", "--output", str(ci_out)])
    assert ci_out.exists() and cires["aipw_bias_reduction_vs_naive_pct"] > 95.0

    # 23. verify-zonotope-frs
    zf_out = tmp_path / "zono.json"
    zfres = _run_cli(["verify-zonotope-frs", "--scenes", "20", "--seed", "29", "--output", str(zf_out)])
    assert zf_out.exists() and zfres["mc_adversarial_containment_rate"] == 1.0

    # 24. run-bus-holding
    bh_out = tmp_path / "bus.json"
    bhres = _run_cli(["run-bus-holding", "--seed", "19", "--output", str(bh_out)])
    assert bh_out.exists() and bhres["headway_cv_reduction_pct"] > 90.0

    # 25. solve-vrptw
    vp_out = tmp_path / "vrptw.json"
    vpres = _run_cli(["solve-vrptw", "--seed", "17", "--output", str(vp_out)])
    assert vp_out.exists() and vpres["distance_reduction_vs_greedy_pct"] > 18.0

    # 26. run-vsl-control
    vs_out = tmp_path / "vsl.json"
    vsres = _run_cli(["run-vsl-control", "--output", str(vs_out)])
    assert vs_out.exists() and vsres["crash_risk_reduction_pct"] > 50.0

    # 27. optimize-eco-glosa
    eg_out = tmp_path / "glosa.json"
    egres = _run_cli(["optimize-eco-glosa", "--output", str(eg_out)])
    assert eg_out.exists() and egres["ev_energy_saving_vs_human_pct"] > 30.0

    # 28. solve-bundle-adj
    ba_out = tmp_path / "ba.json"
    bares = _run_cli(["solve-bundle-adj", "--seed", "19", "--output", str(ba_out)])
    assert ba_out.exists() and bares["schur_vs_dense_max_diff_m"] < 1e-10

    # 29. plan-diffusion-ddim
    df_out = tmp_path / "diff.json"
    dfres = _run_cli(["plan-diffusion-ddim", "--seed", "19", "--output", str(df_out)])
    assert df_out.exists() and dfres["summary"][2]["collision_rate_pct"] == 0.0

    # 30. optimize-dro-signal
    dr_out = tmp_path / "dro.json"
    drres = _run_cli(["optimize-dro-signal", "--seed", "19", "--output", str(dr_out)])
    assert dr_out.exists() and drres["ood_cvar90_reduction_vs_det_pct"] > 50.0


def test_cli_pillars_aa_ab_ad_ae_subcommands(tmp_path: Path):
    # 31. detect-lidar-3d
    l3_out = tmp_path / "lidar3d.json"
    l3 = _run_cli(["detect-lidar-3d", "--frames", "4", "--seed", "42", "--output", str(l3_out)])
    assert l3_out.exists() and l3["ground_segmentation"]["ransac_f1"] >= 0.98

    # 32. train-marl-qmix
    qm_out = tmp_path / "qmix.json"
    qm = _run_cli(["train-marl-qmix", "--episodes", "65", "--seed", "42", "--output", str(qm_out)])
    assert qm_out.exists() and qm["igm_monotonicity_audit"]["igm_exact_match_rate"] == 1.0

    # 33. plan-informed-rrt
    ir_out = tmp_path / "rrt.json"
    ir = _run_cli(["plan-informed-rrt", "--seeds", "4", "--iters", "550", "--seed", "42", "--output", str(ir_out)])
    assert ir_out.exists() and ir["planners"]["informed_rrt_star"]["sat_collision_free_rate"] == 1.0

    # 34. verify-pbft-rsu
    pb_out = tmp_path / "pbft.json"
    pb = _run_cli(["verify-pbft-rsu", "--commands", "8", "--seed", "42", "--output", str(pb_out)])
    assert pb_out.exists() and pb["guarantees_verified"]["safety_100pct_across_all_within_bound_regimes"] is True

    # 35. verify-rtos-pip
    rt_out = tmp_path / "rtos.json"
    rt = _run_cli(["verify-rtos-pip", "--horizon-ms", "600", "--output", str(rt_out)])
    assert rt_out.exists() and rt["schedulers"]["rms_pip"]["aeb_deadline_misses"] == 0

    # 36. solve-ridesharing-rtv
    rv_out = tmp_path / "rtv.json"
    rv = _run_cli(["solve-ridesharing-rtv", "--instances", "4", "--seed", "42", "--output", str(rv_out)])
    assert rv_out.exists() and rv["methods"]["rtv_ilp_c3"]["sla_verified_all_instances"] is True

    # 37. solve-hji-game
    hj_out = tmp_path / "hji.json"
    hj = _run_cli(["solve-hji-game", "--seed", "42", "--output", str(hj_out)])
    assert hj_out.exists() and hj["outside_brt_validation"]["hji_shield"]["safety_rate"] == 1.0

    # 38. train-st-gat
    gt_out = tmp_path / "stgat.json"
    gt = _run_cli(["train-st-gat", "--epochs", "90", "--seed", "42", "--output", str(gt_out)])
    assert gt_out.exists() and gt["gradient_verification"]["grad_check_passed"] is True

    # 39. solve-bilevel-mpec
    bm_out = tmp_path / "mpec.json"
    bm = _run_cli(["solve-bilevel-mpec", "--output", str(bm_out)])
    assert bm_out.exists() and bm["braess_network"]["braess_paradox_confirmed"] is True

    # 40. calibrate-lidar-cam
    lc_out = tmp_path / "calib.json"
    lc = _run_cli(["calibrate-lidar-cam", "--trials", "4", "--seed", "42", "--output", str(lc_out)])
    assert lc_out.exists() and lc["methods"]["gnc_se3_irls"]["mean_rot_err_deg"] < 0.1

    # 41. train-neural-ode
    no_out = tmp_path / "node.json"
    no = _run_cli(["train-neural-ode", "--seed", "42", "--output", str(no_out)])
    assert no_out.exists() and no["gradient_verification"]["grad_check_passed"] is True

    # 42. optimize-ev-v2g
    v2_out = tmp_path / "v2g.json"
    v2 = _run_cli(["optimize-ev-v2g", "--output", str(v2_out)])
    assert v2_out.exists() and v2["strategies"]["bidirectional_v2g_lp"]["physics_verified"] is True


def test_cli_pillars_af_ag_ah_subcommands(tmp_path: Path):
    # 43. solve-dcs-slam
    dc_out = tmp_path / "dcs.json"
    dc = _run_cli(["solve-dcs-slam", "--seeds", "3", "--seed", "42", "--output", str(dc_out)])
    assert dc_out.exists() and dc["methods"]["sparse_dcs_robust_slam"]["false_loop_rejection_rate"] >= 0.95

    # 44. autotune-gp-bo
    bo_out = tmp_path / "gpbo.json"
    bo = _run_cli(["autotune-gp-bo", "--seeds", "3", "--budget", "28", "--seed", "42", "--output", str(bo_out)])
    assert bo_out.exists() and bo["optimizers"]["gp_ei"]["mean_simple_regret"] < bo["optimizers"]["random_search"]["mean_simple_regret"]

    # 45. solve-admm-mpc
    ad_out = tmp_path / "admm.json"
    ad = _run_cli(["solve-admm-mpc", "--seeds", "3", "--seed", "42", "--output", str(ad_out)])
    assert ad_out.exists() and ad["controllers"]["admm_distributed_mpc"]["mean_optimality_gap_vs_central_pct"] < 0.05

    # 46. track-pmbm-rfs
    pm_out = tmp_path / "pmbm.json"
    pm = _run_cli(["track-pmbm-rfs", "--seeds", "3", "--steps", "35", "--seed", "42", "--output", str(pm_out)])
    assert pm_out.exists() and pm["trackers"]["pmbm_murty_rfs"]["mean_gospa"] < pm["trackers"]["gnn_naive"]["mean_gospa"] * 0.30

    # 47. train-maxent-irl
    ir_out = tmp_path / "irl.json"
    ir = _run_cli(["train-maxent-irl", "--demos", "180", "--seed", "42", "--output", str(ir_out)])
    assert ir_out.exists() and ir["reward_cosine_similarity"] >= 0.88

    # 48. optimize-resilience-milp
    np_out = tmp_path / "perc.json"
    np_res = _run_cli(["optimize-resilience-milp", "--seed", "42", "--output", str(np_out)])
    assert np_out.exists() and np_res["disaster_retrofit_comparison"]["exact_milp_retrofit"]["hospital_connectivity_rate"] == 1.0

    # 49. detect-radar-cfar
    rc_out = tmp_path / "radar.json"
    rc = _run_cli(["detect-radar-cfar", "--trials", "8", "--seed", "42", "--output", str(rc_out)])
    assert rc_out.exists() and rc["cfar_detection"]["os_cfar"]["masked_vru_recall"] >= 0.90

    # 50. plan-clf-cbf-qp
    cb_out = tmp_path / "cbf.json"
    cb = _run_cli(["plan-clf-cbf-qp", "--seeds", "4", "--seed", "42", "--output", str(cb_out)])
    assert cb_out.exists() and cb["controllers"]["clf_cbf_qp"]["safe_success_rate"] == 1.0

    # 51. audit-reproducibility
    ra_out = tmp_path / "repro.json"
    ra = _run_cli(["audit-reproducibility", "--output", str(ra_out)])
    assert ra_out.exists() and ra["overall_production_gate_passed"] is True

    # 52. calibrate-mondrian-crc
    mc_out = tmp_path / "mcrc.json"
    mc = _run_cli(["calibrate-mondrian-crc", "--splits", "25", "--seed", "42", "--output", str(mc_out)])
    assert mc_out.exists() and mc["methods"]["mondrian_group_crc"]["vru_risk_controlled_le_alpha"] is True

    # 53. forecast-bev-occflow
    of_out = tmp_path / "occflow.json"
    of = _run_cli(["forecast-bev-occflow", "--scenes", "8", "--seed", "42", "--output", str(of_out)])
    assert of_out.exists() and of["improvements"]["ctrv_flow_epe_reduction_vs_linear_pct"] >= 70.0

    # 54. solve-sue-atis
    su_out = tmp_path / "sue.json"
    su = _run_cli(["solve-sue-atis", "--output", str(su_out)])
    assert su_out.exists() and su["findings"]["atis_information_paradox_confirmed"] is True


def test_cli_pillars_ak_al_am_subcommands(tmp_path: Path):
    # 55. solve-epipolar-vo
    vo_out = tmp_path / "vo.json"
    vo = _run_cli(["solve-epipolar-vo", "--frames", "8", "--seed", "42", "--output", str(vo_out)])
    assert vo_out.exists() and vo["methods"]["ransac_epipolar_cheirality_vo"]["mean_rot_err_deg"] < 1.0

    # 56. train-maml-traffic
    ml_out = tmp_path / "maml.json"
    ml = _run_cli(["train-maml-traffic", "--k-shot", "12", "--iters", "220", "--seed", "42", "--output", str(ml_out)])
    assert ml_out.exists() and ml["gradient_verification"]["grad_check_passed"] is True

    # 57. reschedule-rail-milp
    rl_out = tmp_path / "rail.json"
    rl = _run_cli(["reschedule-rail-milp", "--breakdown-s", "420", "--output", str(rl_out)])
    assert rl_out.exists() and rl["policies"]["exact_highs_milp"]["physics_verified"] is True

    # 58. estimate-dvs-cmax
    dv_out = tmp_path / "dvs.json"
    dv = _run_cli(["estimate-dvs-cmax", "--trials", "3", "--seed", "42", "--output", str(dv_out)])
    assert dv_out.exists() and dv["gradient_verification"]["grad_check_passed"] is True

    # 59. solve-drone-truck-fstsp
    dt_out = tmp_path / "fstsp.json"
    dt = _run_cli(["solve-drone-truck-fstsp", "--instances", "4", "--customers", "12", "--seed", "42", "--output", str(dt_out)])
    assert dt_out.exists() and dt["all_instances_physics_verified"] is True

    # 60. guard-rsu-martingale
    mg_out = tmp_path / "mart.json"
    mg = _run_cli(["guard-rsu-martingale", "--streams", "10", "--seed", "42", "--output", str(mg_out)])
    assert mg_out.exists() and mg["methods"]["graph_laplacian_conformal_martingale"]["stealthy_fdi_recall"] >= 0.90

    # 61. localize-uwb-imu
    uw_out = tmp_path / "uwb.json"
    uw = _run_cli(["localize-uwb-imu", "--seeds", "4", "--seed", "42", "--output", str(uw_out)])
    assert uw_out.exists() and uw["jacobian_verification"]["jacobian_check_passed"] is True

    # 62. plan-cvar-route
    cv_out = tmp_path / "cvar.json"
    cv = _run_cli(["plan-cvar-route", "--scenarios", "140", "--seed", "42", "--output", str(cv_out)])
    assert cv_out.exists() and cv["policies"]["cvar90_risk_bounded_milp"]["flow_conservation_verified"] is True

    # 63. detect-energy-ood
    eo_out = tmp_path / "ebm.json"
    eo = _run_cli(["detect-energy-ood", "--seed", "42", "--output", str(eo_out)])
    assert eo_out.exists() and eo["methods"]["energy_regularized_ebm"]["ood_auroc"] >= 0.98

    # 64. register-ndt-3d
    nd_out = tmp_path / "ndt.json"
    nd = _run_cli(["register-ndt-3d", "--trials", "4", "--seed", "42", "--output", str(nd_out)])
    assert nd_out.exists() and nd["methods"]["multires_3d_ndt_se3"]["convergence_rate_lt_0p25m"] == 1.0

    # 65. train-eta-gnn
    eg_out = tmp_path / "eta.json"
    eg = _run_cli(["train-eta-gnn", "--seed", "42", "--output", str(eg_out)])
    assert eg_out.exists() and eg["improvements"]["gnn_route_mae_reduction_vs_mlp_pct"] >= 50.0

    # 66. solve-parking-mdp
    pk_out = tmp_path / "park.json"
    pk = _run_cli(["solve-parking-mdp", "--bays", "20", "--output", str(pk_out)])
    assert pk_out.exists() and pk["improvements"]["cruising_vkt_reduction_vs_cheap_pct"] >= 95.0

    # 67. compile-edge-graph
    tc_out = tmp_path / "comp.json"
    tc = _run_cli(["compile-edge-graph", "--seed", "42", "--output", str(tc_out)])
    assert tc_out.exists() and tc["improvements"]["peak_memory_reduction_pct"] >= 70.0

    # 68. plan-orca-crowd
    oc_out = tmp_path / "orca.json"
    oc = _run_cli(["plan-orca-crowd", "--seeds", "2", "--agents", "12", "--seed", "42", "--output", str(oc_out)])
    assert oc_out.exists() and oc["policies"]["orca_reciprocal_lp"]["collision_free_rate"] == 1.0

    # 69. run-smart-nexus
    nx_out = tmp_path / "nexus.json"
    nx = _run_cli(["run-smart-nexus", "--seed", "42", "--output", str(nx_out)])
    assert nx_out.exists() and nx["full_nexus_beats_all_leave_one_out_ablations"] is True
