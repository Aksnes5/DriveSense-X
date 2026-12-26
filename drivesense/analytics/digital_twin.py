"""End-to-End Closed-Loop Unified Digital Twin Pipeline & Animated Multi-Panel Visualizer.

Connects every major DriveSense-X subsystem into ONE verifiable closed-loop corridor run:
  1. Heterogeneous Camera + 4D Polar-Doppler Radar + Delayed-RSU OOSM-EKF Fusion
  2. Byzantine Page-CUSUM Sensor Fault Isolation & Auto-Quarantine (live mid-run RSU glitch)
  3. Real Binary ETSI TS 103 324 CPM Wire Encoding (CRC-16) over 3GPP C-V2X Burst-Fade Channel
  4. 3-Mode Bayesian IMM + Online AgACI Non-Stationary Conformal Ellipses
  5. 12-Step Receding-Horizon Conformal MPC + GLOSA SPaT Eco-Approach + CBF Safety Guard
  6. Mobileye RSS & Quantitative Signal Temporal Logic (STL) Formal Safety Certification
  7. Macroscopic Godunov CTM + Gaspari-Cohn Localized EnKF Corridor Density Assimilation
  8. Persistent SQLite WAL TelemetryStore Ingestion + Zero-OpenCV Animated Diagnostic GIF
"""

from __future__ import annotations

import json
from math import hypot, isfinite, sqrt
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..cooperation import (
    AgeOfInformationMonitor,
    CPMMessage,
    CPMPerceivedObject,
    CV2XLinkConfig,
    GilbertElliottBurstChannel,
    HeteroMeasurement,
    HeterogeneousOOSMEKF,
    decode_cpm,
    encode_cpm,
    radar_measurement_model,
)
from ..forecasting_prob import IMMForecaster
from ..planning import (
    ConformalMPCConfig,
    GLOSAEcoAdvisor,
    RecedingHorizonConformalMPC,
    SPaTPhaseWindow,
    audit_rss_safety_envelope,
    verify_planner_traces_stl,
)
from ..smart_transport import CTMConfig, CTMEnsembleKalmanAssimilator, ctm_step
from ..uncertainty import AggregatedAdaptiveConformal, CrossSensorFaultIsolator


def run_unified_digital_twin_pipeline(
    *,
    seed: int = 19,
    n_steps: int = 125,
    dt_s: float = 0.2,
    persist_db_path: str | Path | None = None,
    render_gif_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the full closed-loop DriveSense-X Digital Twin across all 8 subsystems."""
    rng = np.random.default_rng(int(seed))
    spat = SPaTPhaseWindow(
        stop_line_x_m=125.0,
        green_start_s=12.5,
        green_end_s=36.0,
        next_green_start_s=62.5,
        next_green_end_s=86.0,
    )
    glosa = GLOSAEcoAdvisor(v_min_mps=3.5, v_max_mps=13.5)
    mpc = RecedingHorizonConformalMPC(ConformalMPCConfig(horizon=12, dt_s=dt_s, safety_buffer_m=2.4))
    imm = IMMForecaster(meas_noise_std=0.22)
    agaci = AggregatedAdaptiveConformal(target_coverage=0.90, window_size=30)
    agaci.reset(np.linspace(0.6, 2.2, 25))
    cusum_iso = CrossSensorFaultIsolator()
    v2x_ch = GilbertElliottBurstChannel(CV2XLinkConfig(), seed=int(seed) + 33)
    aoi_mon = AgeOfInformationMonitor(stale_init_ms=1000.0)

    # Macroscopic corridor CTM-EnKF running alongside microscopic AV loop
    ctm_cfg = CTMConfig(num_cells=12, cell_length_m=100.0, dt_s=4.0, free_flow_speed_mps=20.0)
    ctm_true_k = np.full(ctm_cfg.num_cells, 0.030, dtype=np.float64)
    ctm_enkf = CTMEnsembleKalmanAssimilator(ctm_cfg, ensemble_size=30, seed=int(seed))

    # Scenario actors: Ego AV, Darting Crossing VRU at x=76 m, Lead Bus at x=48 m
    ego_x, ego_v, prev_a = 0.0, 11.5, 0.0
    vru_x, vru_y = 76.0, 4.6
    vru_vy_true = -1.35
    dart_start_s = 1.6
    bus_x, bus_v = 46.0, 6.2
    bus_y = 3.2  # adjacent lane heavy bus

    # Heterogeneous OOSM-EKF tracking the crossing VRU
    vru_ekf = HeterogeneousOOSMEKF(
        np.array([vru_x, vru_y, 0.0, 0.0], dtype=np.float64),
        np.diag([1.5, 1.5, 2.0, 2.0]),
        init_time_s=0.0,
        process_accel_std=1.8,
    )

    vru_hist_t: list[float] = []
    vru_hist_xy: list[list[float]] = []
    delayed_cpm_wire: bytes | None = None
    delayed_cpm_ts: float = 0.0

    # Fault injection window on RSU (steps 22..32 -> t = 4.4s .. 6.4s)
    fault_s, fault_e = 22, 33

    # Telemetry logs
    frames_log: list[dict[str, Any]] = []
    dsx_records: list[dict[str, Any]] = []
    ekf_sq_errs: list[float] = []
    total_cpm_bytes = 0
    cpm_packets_rx = 0
    cpm_packets_tx = 0
    rsu_quarantine_steps = 0
    rss_violations = 0
    ctm_rmses: list[float] = []

    t_list, x_list, v_list, a_list, sep_list = [], [], [], [], []
    prev_fc_mu: np.ndarray | None = None
    prev_fc_cov: np.ndarray | None = None

    for k in range(n_steps):
        t_s = round(k * dt_s, 3)
        now_ms = t_s * 1000.0
        # 1. Ground-truth actor physics (VRU crosses full carriageway to far sidewalk y = -6.0 m)
        if t_s >= dart_start_s and vru_y > -6.0:
            vru_y += vru_vy_true * dt_s
        vru_vy_now = vru_vy_true if (t_s >= dart_start_s and vru_y > -6.0) else 0.0
        bus_x += bus_v * dt_s
        vru_gt = np.array([vru_x, vru_y, 0.0, vru_vy_now], dtype=np.float64)

        # 2. Online AgACI conformal update against 1-step-prior IMM prediction
        if prev_fc_mu is not None and prev_fc_cov is not None:
            diff_1 = vru_gt[:2] - prev_fc_mu
            maha_1 = sqrt(max(0.0, float(diff_1 @ np.linalg.solve(prev_fc_cov, diff_1))))
            agaci.update(maha_1)

        # 3. Generate heterogeneous sensor observations (Camera + 4D Radar + RSU)
        dx_rel = max(3.0, vru_x - ego_x)
        sx_cam = 0.30 + 0.0014 * (dx_rel ** 2)
        sy_cam = 0.18 + 0.006 * dx_rel
        z_cam = np.array([vru_x + rng.normal(0.0, sx_cam), vru_y + rng.normal(0.0, sy_cam)])
        r_cam = np.diag([sx_cam ** 2, sy_cam ** 2])

        h_rad, _ = radar_measurement_model(np.array([vru_x - ego_x, vru_y, -ego_v, vru_vy_now]))
        z_rad_rel = h_rad + np.array([rng.normal(0.0, 0.25), rng.normal(0.0, 0.028), rng.normal(0.0, 0.18)])
        # Convert radar polar to Cartesian for Byzantine consistency voter
        z_rad_xy = np.array([
            ego_x + z_rad_rel[0] * np.cos(z_rad_rel[1]),
            z_rad_rel[0] * np.sin(z_rad_rel[1]),
        ])

        z_rsu = np.array([vru_x + rng.normal(0.0, 0.28), vru_y + rng.normal(0.0, 0.28)])
        if fault_s <= k < fault_e:
            z_rsu = z_rsu + np.array([4.5, -2.4], dtype=np.float64)  # live RSU calibration fault!

        # 4. Byzantine CUSUM Cross-Sensor Fault Isolation
        iso = cusum_iso.fuse_with_fault_isolation({
            "camera": (z_cam, max(sx_cam, 0.45)),
            "radar": (z_rad_xy, 0.42),
            "rsu": (z_rsu, 0.30),
        })
        rsu_quarantined = "rsu" in iso["quarantined_sensors"]
        if rsu_quarantined:
            rsu_quarantine_steps += 1

        # 5. Binary ETSI TS 103 324 CPM Wire Encoding + 3GPP C-V2X Burst-Fade Channel
        v2x_ch.advance_slot()
        cpm_msg = CPMMessage(
            station_id=101,
            timestamp_ms=int(round(now_ms)),
            sensor_x_m=75.0,
            sensor_y_m=8.0,
            sensor_yaw_rad=0.0,
            objects=(
                CPMPerceivedObject(1, 0, 0.94, float(z_rsu[0]), float(z_rsu[1]), 0.0, vru_vy_now, 0.09, 0.09, 0.0),
                CPMPerceivedObject(2, 4, 0.97, float(bus_x), float(bus_y), bus_v, 0.0, 0.12, 0.10, 0.0),
            ),
            include_reid_int8=False,
        )
        wire_now = encode_cpm(cpm_msg)
        cpm_packets_tx += 1
        delivered, lat_ms = v2x_ch.deliver_packet(
            distance_m=max(10.0, abs(75.0 - ego_x)),
            num_connected_vehicles=35,
            per_vehicle_kbps=2.8,
            nlos=True,
        )
        total_cpm_bytes += len(wire_now)

        # 6. Heterogeneous OOSM-EKF fusion (Camera + Radar + 1-frame delayed binary CPM RSU if not quarantined!)
        vru_ekf.predict_to(t_s)
        vru_ekf.update(HeteroMeasurement(t_s, "camera", z_cam, r_cam))
        vru_ekf.update(HeteroMeasurement(t_s, "rsu_bev", z_rad_xy, np.diag([0.38 ** 2, 0.42 ** 2])))
        if delayed_cpm_wire is not None and not rsu_quarantined:
            dec_cpm = decode_cpm(delayed_cpm_wire)  # real CRC-16 check + fixed-point decode!
            vru_obj = dec_cpm.objects[0]
            vru_ekf.update(
                HeteroMeasurement(delayed_cpm_ts, "rsu_bev", np.array([vru_obj.x_m, vru_obj.y_m]), np.diag([0.30 ** 2, 0.30 ** 2])),
                allow_oosm_replay=True,
            )

        if delivered:
            cpm_packets_rx += 1
            aoi_mon.record_receipt(1, now_ms - lat_ms)
            delayed_cpm_wire = wire_now
            delayed_cpm_ts = t_s
        else:
            delayed_cpm_wire = None
        aoi_mon.observe_step(now_ms, [1], {1})
        ekf_sq_errs.append(float((vru_ekf.x[0] - vru_x) ** 2 + (vru_ekf.x[1] - vru_y) ** 2))

        # 7. 3-Mode IMM + Online AgACI Conformal Forecast Tube
        vru_hist_t.append(t_s)
        vru_hist_xy.append([float(vru_ekf.x[0]), float(vru_ekf.x[1])])
        q_agaci = agaci.current_quantile()
        if len(vru_hist_t) >= 3:
            fc = imm.forecast(
                np.asarray(vru_hist_t[-6:], dtype=np.float64),
                np.asarray(vru_hist_xy[-6:], dtype=np.float64),
                horizon=12,
                dt_s=dt_s,
            )
            vru_means = fc.combined_means
            vru_radii = np.array([
                min(2.6, 0.55 * q_agaci * sqrt(max(float(fc.combined_covariances[h, 0, 0] + fc.combined_covariances[h, 1, 1]), 0.1)))
                for h in range(12)
            ], dtype=np.float64)
            vru_forecasts = [fc]
            prev_fc_mu = fc.combined_means[0].copy()
            prev_fc_cov = fc.combined_covariances[0].copy()
        else:
            vru_means = np.column_stack((np.full(12, vru_ekf.x[0]), np.full(12, vru_ekf.x[1])))
            vru_radii = np.full(12, 0.85, dtype=np.float64)
            vru_forecasts = []

        # 8. Receding-Horizon Conformal MPC + GLOSA SPaT + CBF Safety Guard
        v_adv = glosa.recommend_speed(ego_x, t_s, spat)
        red_active = (t_s < spat.green_start_s) and (ego_x < spat.stop_line_x_m)
        u_cmd, mpc_diag = mpc.solve_step(
            ego_x=ego_x,
            ego_v=ego_v,
            prev_accel=prev_a,
            v_ref_mps=v_adv,
            vru_horizon_means=vru_means,
            vru_horizon_radii=vru_radii,
            vru_forecasts=vru_forecasts,
            red_stop_line_x_m=spat.stop_line_x_m if red_active else None,
        )

        # 9. Mobileye RSS Audit
        rss = audit_rss_safety_envelope(
            ego_x, 0.0, ego_v, 0.0,
            [
                {"track_id": 1, "class_id": 0, "x_m": vru_x, "y_m": vru_y, "vx_mps": 0.0, "vy_mps": vru_vy_now, "half_length_m": 0.45, "half_width_m": 0.45},
                {"track_id": 2, "class_id": 4, "x_m": bus_x, "y_m": bus_y, "vx_mps": bus_v, "vy_mps": 0.0, "half_length_m": 5.2, "half_width_m": 1.25},
            ],
        )
        if not rss["rss_compliant"]:
            rss_violations += 1

        # 10. Macroscopic CTM-EnKF corridor step (every 4.0 s = 20 steps)
        if k % 20 == 0:
            cap_sc = np.ones(ctm_cfg.num_cells)
            if 20 <= k <= 60:
                cap_sc[8] = 0.35
            ctm_true_k, _ = ctm_step(ctm_true_k, ctm_cfg, inflow_vps=0.45, cell_capacity_scale=cap_sc)
            ctm_enkf.predict(inflow_vps=0.45)
            sens = [2, 6, 10]
            obs_k = np.clip(ctm_true_k[sens] + rng.normal(0.0, 0.004, size=len(sens)), 0.0, ctm_cfg.k_jam_vpm)
            est_k = ctm_enkf.assimilate(sens, obs_k, obs_std_vpm=0.004)
            ctm_rmses.append(float(np.sqrt(np.mean(((est_k - ctm_true_k) * 1000.0) ** 2))))

        vru_sep = hypot(vru_x - ego_x, vru_y)
        t_list.append(t_s)
        x_list.append(round(ego_x, 2))
        v_list.append(round(ego_v, 2))
        a_list.append(round(u_cmd, 3))
        sep_list.append(round(vru_sep, 2))

        frames_log.append({
            "t_s": t_s,
            "ego_x": round(ego_x, 2),
            "ego_v": round(ego_v, 2),
            "u_cmd": round(u_cmd, 2),
            "mpc_horizon_x": mpc_diag["horizon_x"],
            "vru_x": round(vru_x, 2),
            "vru_y": round(vru_y, 2),
            "vru_est_x": round(float(vru_ekf.x[0]), 2),
            "vru_est_y": round(float(vru_ekf.x[1]), 2),
            "vru_radius_m": round(float(vru_radii[3]), 2),
            "vru_sep_m": round(vru_sep, 2),
            "bus_x": round(bus_x, 2),
            "bus_y": round(bus_y, 2),
            "signal": "RED" if t_s < spat.green_start_s else "GREEN",
            "rsu_fault_injected": bool(fault_s <= k < fault_e),
            "rsu_quarantined": rsu_quarantined,
            "v2x_delivered": delivered,
            "vru_aoi_ms": round(aoi_mon.current_aoi_ms(1, now_ms), 1),
            "agaci_q": round(q_agaci, 2),
            "rss_compliant": bool(rss["rss_compliant"]),
        })

        dsx_records.append({
            "frame": {"sequence": f"digital_twin_s{seed}", "index": k, "time_seconds": t_s},
            "tracks": [
                {"track_id": 1, "class_id": 0, "x_m": round(float(vru_ekf.x[0]), 3), "y_m": round(float(vru_ekf.x[1]), 3), "confidence": 0.94, "bbox": [600, 380, 30, 60]},
                {"track_id": 2, "class_id": 4, "x_m": round(bus_x, 3), "y_m": round(bus_y, 3), "confidence": 0.97, "bbox": [700, 360, 80, 50]},
            ],
        })

        # Advance Ego AV kinematics
        v_next = max(0.0, min(14.5, ego_v + u_cmd * dt_s))
        ego_x += 0.5 * (ego_v + v_next) * dt_s
        ego_v = v_next
        prev_a = u_cmd

    # Formal Quantitative STL Certification over entire episode
    stl = verify_planner_traces_stl(
        {"unified_digital_twin": {"t_s": t_list, "x_m": x_list, "v_mps": v_list, "a_mps2": a_list, "vru_sep_m": sep_list}},
        dt_s=dt_s,
        goal_x_m=150.0,
    )
    stl_row = stl["rows"][0]

    # Persist into SQLite WAL TelemetryStore
    db_summary: dict[str, Any]
    with tempfile.TemporaryDirectory() as td:
        tmp_jsonl = Path(td) / "digital_twin.tracks.jsonl"
        with tmp_jsonl.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "tracks", "schema_version": "drivesense-tracks-v2"}) + "\n")
            for rec in dsx_records:
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        target_db = Path(persist_db_path) if persist_db_path is not None else (Path(td) / "digital_twin.db")
        from ..storage import TelemetryStore
        with TelemetryStore(target_db) as store:
            ing = store.ingest_tracks_jsonl(tmp_jsonl, run_label=f"digital_twin_s{seed}")
            db_summary = {
                "run_id": ing["run_id"],
                "frames_stored": ing["frames_count"],
                "points_stored": ing["track_points_inserted"],
                "source_sha256": ing["source_sha256"][:16],
            }

    gif_written = None
    if render_gif_path is not None:
        gif_written = render_unified_digital_twin_gif(frames_log, stl_row, Path(render_gif_path))

    aoi_sum = aoi_mon.summary()
    return {
        "protocol": "drivesense-unified-digital-twin-v1",
        "seed": int(seed),
        "n_steps": n_steps,
        "perception_and_fusion": {
            "vru_oosm_ekf_rmse_m": round(sqrt(float(np.mean(ekf_sq_errs))), 3),
            "oosm_replays_applied": vru_ekf.oosm_updates_applied,
            "rsu_fault_window_steps": [fault_s, fault_e],
            "rsu_quarantined_steps": rsu_quarantine_steps,
        },
        "v2x_wireless_and_codec": {
            "etsi_cpm_tx_packets": cpm_packets_tx,
            "etsi_cpm_rx_packets": cpm_packets_rx,
            "pdr": round(cpm_packets_rx / max(1, cpm_packets_tx), 3),
            "total_wire_bytes": total_cpm_bytes,
            "mean_bytes_per_packet": round(total_cpm_bytes / max(1, cpm_packets_tx), 1),
            "vru_mean_aoi_ms": aoi_sum["occ_vru_mean_aoi_ms"],
            "vru_p95_aoi_ms": aoi_sum["occ_vru_p95_aoi_ms"],
        },
        "planning_and_formal_safety": {
            "final_ego_x_m": round(ego_x, 2),
            "min_vru_separation_m": round(min(sep_list), 2),
            "rss_violation_frames": rss_violations,
            "stl_specs_passed": stl_row["specs_passed"],
            "stl_specs_total": stl_row["specs_total"],
            "stl_all_safety_passed": stl_row["all_safety_passed"],
            "stl_rho_vru_3m": stl_row["details"]["phi_2_vru_near_miss_free"]["robustness_t0"],
            "stl_rho_collision": stl_row["details"]["phi_1_collision_free"]["robustness_t0"],
        },
        "macroscopic_ctm_enkf": {
            "mean_corridor_density_rmse_vpkm": round(float(np.mean(ctm_rmses)), 2) if ctm_rmses else 0.0,
        },
        "sqlite_telemetry": db_summary,
        "gif_path": str(gif_written) if gif_written else None,
        "frames": frames_log,
    }


def render_unified_digital_twin_gif(
    frames: list[dict[str, Any]],
    stl_row: dict[str, Any],
    output_gif: Path,
    *,
    fps: float = 8.0,
) -> Path:
    """Render a zero-OpenCV multi-panel animated Digital Twin GIF via Pillow."""
    out = Path(output_gif).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    W, H = 920, 480
    pil_frames: list[Image.Image] = []

    rho_vru = stl_row["details"]["phi_2_vru_near_miss_free"]["robustness_t0"]
    stl_ok = stl_row["all_safety_passed"]

    for idx, f in enumerate(frames[::2]):  # 45 crisp frames
        img = Image.new("RGB", (W, H), (11, 18, 32))
        dr = ImageDraw.Draw(img)

        # Header banner
        dr.rectangle([0, 0, W, 38], fill=(15, 23, 42))
        dr.text((16, 12), f"DriveSense-X Unified Digital Twin  |  t = {f['t_s']:4.1f}s  |  Signal: {f['signal']}  |  STL Safe: {'PASS' if stl_ok else 'FAIL'} (rho={rho_vru:+.2f}m)", fill=(226, 232, 240))

        # --- TOP PANEL: 2D Bird's-Eye Urban Corridor (x in [0, 175m], y in [-8, +8m]) ---
        bx0, by0, bx1, by1 = 20, 50, W - 20, 255
        dr.rectangle([bx0, by0, bx1, by1], fill=(20, 30, 46), outline=(51, 65, 85), width=2)
        sx = lambda xm: bx0 + 18 + (max(0.0, min(175.0, xm)) / 175.0) * (bx1 - bx0 - 36)
        sy = lambda ym: (by0 + by1) * 0.52 - ym * 10.5

        # Lane dashed dividers
        for ly in (-3.5, 0.0, 3.5):
            yy = sy(ly)
            for xx in range(bx0 + 20, bx1 - 20, 26):
                dr.line([(xx, yy), (min(bx1 - 20, xx + 14), yy)], fill=(51, 65, 85), width=1)

        # Stop line & SPaT signal light
        x_stop = sx(125.0)
        dr.line([(x_stop, sy(6.5)), (x_stop, sy(-6.5))], fill=(203, 213, 225), width=3)
        sig_col = (239, 68, 68) if f["signal"] == "RED" else (16, 185, 129)
        dr.ellipse([x_stop - 8, by0 + 8, x_stop + 8, by0 + 24], fill=sig_col, outline=(255, 255, 255))

        # RSU pole + wireless ETSI CPM link ray
        rsu_x, rsu_y = sx(75.0), sy(7.4)
        rsu_col = (239, 68, 68) if f["rsu_quarantined"] else (56, 189, 248)
        dr.ellipse([rsu_x - 6, rsu_y - 6, rsu_x + 6, rsu_y + 6], fill=rsu_col, outline=(255, 255, 255))
        dr.text((rsu_x + 10, rsu_y - 6), "RSU [QUARANTINED]" if f["rsu_quarantined"] else "RSU [ETSI CPM]", fill=rsu_col)
        if f["v2x_delivered"] and not f["rsu_quarantined"]:
            dr.line([(rsu_x, rsu_y), (sx(f["ego_x"]), sy(0.0))], fill=(56, 189, 248), width=1)

        # Heavy bus
        bus_px, bus_py = sx(f["bus_x"]), sy(f["bus_y"])
        dr.rectangle([bus_px - 22, bus_py - 10, bus_px + 22, bus_py + 10], fill=(245, 158, 11), outline=(255, 255, 255))

        # Conformal-MPC predicted longitudinal horizon line
        hx = f["mpc_horizon_x"]
        if hx:
            dr.line([(sx(f["ego_x"]), sy(0.0)), (sx(hx[-1]), sy(0.0))], fill=(56, 189, 248), width=3)

        # Ego AV
        ex, ey = sx(f["ego_x"]), sy(0.0)
        dr.rectangle([ex - 14, ey - 8, ex + 14, ey + 8], fill=(14, 165, 233), outline=(255, 255, 255), width=2)
        dr.text((ex - 12, ey + 11), f"EGO {f['ego_v']:.1f}m/s", fill=(125, 211, 252))

        # Crossing VRU + Online AgACI Conformal Uncertainty Circle
        vx_p, vy_p = sx(f["vru_x"]), sy(f["vru_y"])
        rad_px = max(8.0, f["vru_radius_m"] * 7.5)
        dr.ellipse([vx_p - rad_px, vy_p - rad_px, vx_p + rad_px, vy_p + rad_px], outline=(244, 63, 94), width=2)
        dr.ellipse([vx_p - 5, vy_p - 5, vx_p + 5, vy_p + 5], fill=(244, 63, 94), outline=(255, 255, 255))
        dr.text((vx_p + 9, vy_p - 6), f"VRU (sep={f['vru_sep_m']:.1f}m)", fill=(253, 164, 175))

        # --- BOTTOM LEFT: Live Speed & VRU Separation Sparkline ---
        px0, py0, px1, py1 = 20, 270, 520, H - 18
        dr.rectangle([px0, py0, px1, py1], fill=(15, 23, 42), outline=(51, 65, 85), width=1)
        dr.text((px0 + 12, py0 + 8), "Closed-Loop Conformal-MPC Speed (cyan) & VRU Separation (amber)", fill=(203, 213, 225))
        hist = frames[: idx * 2 + 1]
        if len(hist) >= 2:
            n_tot = max(1, len(frames) - 1)
            pts_v = [(px0 + 16 + (i / n_tot) * (px1 - px0 - 32), py1 - 18 - (h["ego_v"] / 15.0) * (py1 - py0 - 52)) for i, h in enumerate(hist)]
            pts_s = [(px0 + 16 + (i / n_tot) * (px1 - px0 - 32), py1 - 18 - (min(25.0, h["vru_sep_m"]) / 25.0) * (py1 - py0 - 52)) for i, h in enumerate(hist)]
            # 3.0m STL safety threshold line
            y3 = py1 - 18 - (3.0 / 25.0) * (py1 - py0 - 52)
            dr.line([(px0 + 16, y3), (px1 - 16, y3)], fill=(239, 68, 68), width=1)
            dr.line(pts_v, fill=(56, 189, 248), width=2)
            dr.line(pts_s, fill=(245, 158, 11), width=2)

        # --- BOTTOM RIGHT: Live Subsystem Telemetry HUD ---
        hx0, hy0, hx1, hy1 = 536, 270, W - 20, H - 18
        dr.rectangle([hx0, hy0, hx1, hy1], fill=(15, 23, 42), outline=(51, 65, 85), width=1)
        dr.text((hx0 + 14, hy0 + 10), "LIVE SUBSYSTEM TELEMETRY HUD", fill=(56, 189, 248))
        hud_lines = [
            (f"MPC Accel Command:   {f['u_cmd']:+5.2f} m/s^2", (226, 232, 240)),
            (f"AgACI Conformal q_t: {f['agaci_q']:5.2f}  (r={f['vru_radius_m']:.2f}m)", (167, 139, 250)),
            (f"3GPP C-V2X VRU AoI:  {f['vru_aoi_ms']:5.1f} ms  ({'RX' if f['v2x_delivered'] else 'FADE'})", (16, 185, 129) if f["v2x_delivered"] else (245, 158, 11)),
            (f"CUSUM RSU Monitor:   {'QUARANTINED!' if f['rsu_quarantined'] else 'HEALTHY (3/3)'}", (239, 68, 68) if f["rsu_quarantined"] else (16, 185, 129)),
            (f"Mobileye RSS Audit:  {'COMPLIANT' if f['rss_compliant'] else 'WARNING'}", (16, 185, 129) if f["rss_compliant"] else (245, 158, 11)),
            (f"STL Safety Specs:    {stl_row['specs_passed']}/{stl_row['specs_total']}  (rho_3m={rho_vru:+.2f}m)", (16, 185, 129) if stl_ok else (239, 68, 68)),
        ]
        for li, (txt, col) in enumerate(hud_lines):
            dr.text((hx0 + 14, hy0 + 36 + li * 24), txt, fill=col)

        pil_frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))

    duration_ms = max(40, int(round(1000.0 / max(fps, 1.0))))
    pil_frames[0].save(
        out,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out
