"""End-to-end integration tests for the Unified Closed-Loop Full-Stack Co-Simulation Engine."""

from __future__ import annotations

from pathlib import Path

from drivesense.simulation import (
    CoSimConfig,
    benchmark_closed_loop_full_stack,
    render_closed_loop_cosim_gif,
    run_closed_loop_episode,
)
from drivesense.storage import TelemetryStore


def test_closed_loop_full_stack_ablation_and_sqlite_persistence(tmp_path: Path) -> None:
    """Full DriveSense-X stack beats Ego-Only on safety/STL and beats Unsecured V2I on phantom brakes & jerk."""
    res = benchmark_closed_loop_full_stack(seeds=(19, 31, 47))
    by_a = {r["architecture"]: r for r in res["summary"]}
    ego = by_a["ego_only_unshielded"]
    spoof = by_a["v2i_unsecured_under_spoof"]
    ours = by_a["drivesense_full_stack_ours"]

    # 1. Ego-only collides in bus occlusion trap (STL violated)
    assert ego["collision_free_rate"] == 0.0
    assert ego["stl_rho_vru_mean"] < 0.0
    assert ego["stl_pass_rate"] == 0.0

    # 2. Unsecured V2I falls for Sybil ghosts -> phantom brakes & harsh jerk
    assert spoof["phantom_brakes_mean"] >= 7.0
    assert spoof["mean_jerk_mps3"] > 4.5

    # 3. DriveSense-X Full Stack passes all safety, security, STL, comfort & efficiency metrics!
    assert ours["collision_free_rate"] == 1.0
    assert ours["stl_pass_rate"] == 1.0
    assert ours["stl_rho_vru_mean"] > 0.0
    assert ours["phantom_brakes_mean"] == 0.0
    assert ours["rogue_blocked_mean"] >= 7.0
    assert ours["mean_jerk_mps3"] < spoof["mean_jerk_mps3"] * 0.55

    # 4. Verify real SQLite WAL persistence & single-episode telemetry integrity
    db_path = tmp_path / "cosim_telemetry.db"
    ep = run_closed_loop_episode("drivesense_full_stack_ours", CoSimConfig(), seed=19, persist_db_path=db_path)
    assert ep["rogue_rsu_revoked"] is True
    assert ep["signal_vru_extensions"] >= 1
    assert ep["cpm_wire_bytes"] > 2000
    assert ep["sqlite_points_persisted"] == 2 * CoSimConfig().n_steps
    assert db_path.exists()

    store = TelemetryStore(db_path)
    runs = store.list_runs()
    assert len(runs) == 1 and "drivesense_full_stack_ours" in runs[0]["run_label"]
    hm = store.query_spatial_heatmap(runs[0]["run_id"])
    assert hm["total_points"] > 0
    store.close()


def test_closed_loop_cosim_gif_export(tmp_path: Path) -> None:
    """Render side-by-side 3-stack closed-loop comparison animated GIF."""
    gif_path = tmp_path / "cosim_test.gif"
    out = render_closed_loop_cosim_gif(gif_path, seed=19)
    assert gif_path.exists()
    assert out["frames_rendered"] >= 35
    assert gif_path.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
