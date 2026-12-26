"""Regression tests for Pillar X: Zonotope FRS Shield, OTel Span Profiler/Resilience, and Bellman DP GLOSA."""

from __future__ import annotations

import math

import numpy as np

from drivesense.analytics import (
    CircuitBreaker,
    SpanTracer,
    TokenBucketRateLimiter,
    benchmark_systems_resilience_and_tracing,
)
from drivesense.planning import (
    Zonotope,
    benchmark_zonotope_reachability_shield,
    zonotopes_intersect,
    zonotopes_intersect_lp,
)
from drivesense.smart_transport import benchmark_eco_driving_glosa_dp


def test_zonotope_sat_matches_exact_lp_and_beats_aabb_with_full_soundness() -> None:
    # 1. Exact mathematical equivalence check: O(p^2) 2D SAT == HiGHS LP on 60 random zonotope pairs!
    rng = np.random.default_rng(77)
    for _ in range(60):
        z1 = Zonotope(center=rng.uniform(-2.0, 2.0, size=2), generators=rng.uniform(-0.8, 0.8, size=(2, 4)))
        z2 = Zonotope(center=rng.uniform(-2.0, 2.0, size=2), generators=rng.uniform(-0.8, 0.8, size=(2, 4)))
        assert zonotopes_intersect(z1, z2) == zonotopes_intersect_lp(z1, z2)

    # 2. Exact McMullen 2D area check on a rotated rectangle (2*a by 2*b => area = 4*a*b)
    ang = math.radians(37.0)
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    rect = Zonotope(center=np.zeros(2), generators=R @ np.diag([2.5, 1.2]))
    assert abs(rect.exact_area_2d() - 4.0 * 2.5 * 1.2) < 1e-9

    # 3. Full 40-scene benchmark: 100% soundness, 0% false alarms, >40% area reduction vs AABB!
    res = benchmark_zonotope_reachability_shield()
    by_v = {r["verifier"]: r for r in res["summary"]}
    nom = by_v["nominal_point_checker"]
    aabb = by_v["interval_aabb_hull"]
    ours = by_v["zonotope_frs_shield_ours"]

    assert res["mc_adversarial_containment_rate"] == 1.0
    assert res["mc_adversarial_samples"] == 1000
    assert nom["missed_collision_rate_pct"] > 30.0
    assert aabb["false_alarm_abort_rate_pct"] > 20.0
    assert ours["missed_collision_rate_pct"] == 0.0
    assert ours["false_alarm_abort_rate_pct"] == 0.0
    assert ours["accuracy_pct"] == 100.0
    assert res["overapprox_area_reduction_vs_aabb_pct"] > 40.0
    assert res["representative_scene"]


def test_otel_span_tracer_token_bucket_and_circuit_breaker_slash_p99() -> None:
    # Unit verify SpanTracer parent-child lineage + OTLP JSON export
    tracer = SpanTracer(service_name="unit-test")
    with tracer.span("parent", simulated_duration_ms=10.0) as p_sp:
        with tracer.span("child", simulated_duration_ms=4.0) as c_sp:
            pass
    assert c_sp.parent_span_id == p_sp.span_id
    assert c_sp.trace_id == p_sp.trace_id
    otlp = tracer.export_otlp_json()
    assert otlp["total_spans"] == 2
    assert otlp["stage_summary"]["child"]["mean_ms"] == 4.0

    # Unit verify TokenBucket shedding under burst
    tb = TokenBucketRateLimiter(rate_per_s=10.0, burst_capacity=3.0)
    assert [tb.allow(0.0) for _ in range(5)] == [True, True, True, False, False]
    assert tb.allow(0.2) is True  # replenished 2 tokens after 0.2 s

    # Unit verify CircuitBreaker CLOSED -> OPEN -> HALF_OPEN -> CLOSED lifecycle
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_s=1.0, latency_sla_ms=10.0)
    assert cb.can_call(0.0) is True
    cb.record_outcome(0.0, 25.0, failed=True)
    cb.record_outcome(0.1, 25.0, failed=True)
    assert cb.state == "OPEN"
    assert cb.can_call(0.5) is False
    assert cb.can_call(1.2) is True
    assert cb.state == "HALF_OPEN"
    cb.record_outcome(1.2, 4.0, failed=False)
    assert cb.state == "CLOSED"

    # Full 400-frame chaos benchmark: >80% p99 cut and >95% SLA preservation!
    res = benchmark_systems_resilience_and_tracing()
    by_m = {r["mode"]: r for r in res["summary"]}
    unp = by_m["unprotected_monolithic"]
    ours = by_m["traced_resilient_gateway_ours"]
    assert res["p99_reduction_pct"] > 80.0
    assert ours["p99_latency_ms"] < 50.0 < unp["p99_latency_ms"]
    assert ours["sla_timely_rate_pct"] >= 95.0
    assert ours["circuit_breaker_trips"] >= 1
    assert ours["circuit_final_state"] == "CLOSED"


def test_bellman_dp_eco_glosa_achieves_zero_stops_and_major_energy_savings() -> None:
    res = benchmark_eco_driving_glosa_dp()
    by_c = {r["controller"]: r for r in res["summary"]}
    hum = by_c["human_cruise_stop_go"]
    myo = by_c["myopic_single_signal_glosa"]
    dp = by_c["bellman_dp_eco_glosa_ours"]

    assert hum["red_stops_mean"] >= 1.0
    assert dp["red_stops_mean"] == 0.0
    assert dp["idle_time_s_mean"] == 0.0
    assert dp["ev_energy_wh_mean"] < myo["ev_energy_wh_mean"] < hum["ev_energy_wh_mean"]
    assert dp["ice_co2_g_mean"] < myo["ice_co2_g_mean"] < hum["ice_co2_g_mean"]
    assert res["ev_energy_saving_vs_human_pct"] > 30.0
    assert res["ice_co2_saving_vs_human_pct"] > 20.0
