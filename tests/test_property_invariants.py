"""Property-Based Randomized Mathematical Invariant Suite across DriveSense-X Core Engines.

Fuzz-tests fundamental mathematical axioms (Lie group closure, PSD covariance preservation,
Bayes commutativity, CVaR sub-additivity, Zonotope affine/Minkowski containment, KKT complementarity,
VCG individual rationality, CRC-16 bit-flip detection, and Sherman-Morrison exact inverse identity)
over randomized inputs to guarantee algorithmic rigor beyond fixed benchmark fixtures.
"""

from __future__ import annotations

import math

import numpy as np

from drivesense.cooperation import (
    CPMMessage,
    CPMPerceivedObject,
    SE2Pose,
    SparseOGMConfig,
    binary_shannon_entropy_bits,
    decode_cpm,
    encode_cpm,
    fuse_logodds_grids,
    logodds_to_prob,
    se2_between,
    se2_compose,
    se2_inverse,
    so3_exp,
)
from drivesense.learning import DisjointLinUCB
from drivesense.planning import (
    PlatoonCBFConfig,
    Zonotope,
    compute_var_and_cvar,
    rockafellar_uryasev_variational_cvar,
    solve_cbf_qp_exact_kkt,
    zonotopes_intersect,
)
from drivesense.smart_transport import (
    covariance_intersection_2d,
    run_vcg_curb_auction,
    verify_vcg_dsic_truthfulness,
)


def test_property_so3_and_se2_lie_group_axioms() -> None:
    """Randomized fuzz test: SO(3) orthogonality, det=+1, inverse; SE(2) associativity & identity."""
    rng = np.random.default_rng(101)
    for _ in range(40):
        w = rng.normal(0.0, 1.5, size=3)
        R = so3_exp(w)
        R_inv = so3_exp(-w)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-11)
        assert np.allclose(R @ R_inv, np.eye(3), atol=1e-11)
        assert abs(np.linalg.det(R) - 1.0) < 1e-11

        a = SE2Pose(*rng.uniform(-10.0, 10.0, size=3).tolist())
        b = SE2Pose(*rng.uniform(-10.0, 10.0, size=3).tolist())
        c = SE2Pose(*rng.uniform(-10.0, 10.0, size=3).tolist())
        # Associativity: (a o b) o c == a o (b o c)
        lhs = se2_compose(se2_compose(a, b), c)
        rhs = se2_compose(a, se2_compose(b, c))
        assert np.allclose([lhs.x, lhs.y], [rhs.x, rhs.y], atol=1e-9)
        assert abs(np.sin(lhs.yaw - rhs.yaw)) < 1e-9 and np.cos(lhs.yaw - rhs.yaw) > 1.0 - 1e-9
        # Inverse & between: a o se2_between(a, b) == b
        rel = se2_between(a, b)
        rec = se2_compose(a, rel)
        assert np.allclose([rec.x, rec.y], [b.x, b.y], atol=1e-9)
        id_p = se2_compose(a, se2_inverse(a))
        assert np.allclose([id_p.x, id_p.y], [0.0, 0.0], atol=1e-9)


def test_property_covariance_intersection_psd_and_trace_bound() -> None:
    """Randomized fuzz test: 2D Covariance Intersection preserves symmetry, PD, and D-optimal determinant bound."""
    rng = np.random.default_rng(202)
    for _ in range(40):
        A1 = rng.normal(0.0, 1.0, size=(2, 2))
        A2 = rng.normal(0.0, 1.0, size=(2, 2))
        P1 = A1 @ A1.T + 0.1 * np.eye(2)
        P2 = A2 @ A2.T + 0.1 * np.eye(2)
        m1, m2 = rng.normal(0.0, 5.0, size=2), rng.normal(0.0, 5.0, size=2)
        mf, Pf, omega = covariance_intersection_2d(m1, P1, m2, P2)
        assert 0.0 <= omega <= 1.0
        assert np.allclose(Pf, Pf.T, atol=1e-10)
        eigs = np.linalg.eigvalsh(Pf)
        assert np.all(eigs > 0.0)
        # D-optimal CI minimizes det(P) (95% confidence ellipse area) -> never exceeds min(det(P1), det(P2))!
        assert float(np.linalg.det(Pf)) <= min(float(np.linalg.det(P1)), float(np.linalg.det(P2))) + 1e-6
        assert np.all(np.isfinite(mf))


def test_property_cvar_coherence_monotonicity_and_variational_exactness() -> None:
    """Fuzz-verify Artzner coherent risk axioms (translation invariance, homogeneity, sub-additivity, VaR<=CVaR)."""
    rng = np.random.default_rng(303)
    for _ in range(25):
        x = rng.normal(2.0, 3.0, size=120)
        y = rng.normal(-1.0, 2.5, size=120)
        alpha = float(rng.choice([0.80, 0.90, 0.95]))
        var_x, cvar_x = compute_var_and_cvar(x, alpha)
        var_y, cvar_y = compute_var_and_cvar(y, alpha)
        _, cvar_xy = compute_var_and_cvar(x + y, alpha)
        cvar_ru = rockafellar_uryasev_variational_cvar(x, alpha)

        assert cvar_x >= var_x - 1e-9
        assert abs(cvar_x - cvar_ru) < 1e-9
        # Sub-additivity (coherence!)
        assert cvar_xy <= cvar_x + cvar_y + 1e-6
        # Translation invariance: CVaR(X + c) == CVaR(X) + c
        shift = 4.25
        _, cvar_shift = compute_var_and_cvar(x + shift, alpha)
        assert abs(cvar_shift - (cvar_x + shift)) < 1e-9
        # Positive homogeneity: CVaR(3 * X) == 3 * CVaR(X)
        _, cvar_3x = compute_var_and_cvar(3.0 * x, alpha)
        assert abs(cvar_3x - 3.0 * cvar_x) < 1e-9


def test_property_zonotope_containment_minkowski_and_girard_soundness() -> None:
    """Fuzz-verify: random points inside Z1, Z2 always lie in Z1 (+) Z2 and in Girard-reduced Z."""
    rng = np.random.default_rng(404)
    for _ in range(30):
        z1 = Zonotope(center=rng.uniform(-3, 3, size=2), generators=rng.uniform(-1, 1, size=(2, 5)))
        z2 = Zonotope(center=rng.uniform(-3, 3, size=2), generators=rng.uniform(-1, 1, size=(2, 4)))
        z_sum = z1.minkowski_sum(z2)
        z_red = z_sum.reduce_girard(max_gens=4)

        # Sample random beta1, beta2 in [-1, 1] -> p1 + p2 MUST lie in BOTH z_sum and z_red!
        b1 = rng.uniform(-1.0, 1.0, size=5)
        b2 = rng.uniform(-1.0, 1.0, size=4)
        p_sum = (z1.center + z1.generators @ b1) + (z2.center + z2.generators @ b2)
        pt_z = Zonotope(center=p_sum, generators=np.zeros((2, 0)))
        assert zonotopes_intersect(z_sum, pt_z) is True
        assert zonotopes_intersect(z_red, pt_z) is True
        # Soundness implies area(reduce(Z)) >= area(Z)!
        assert z_red.exact_area_2d() + 1e-9 >= z_sum.exact_area_2d()


def test_property_cbf_qp_kkt_complementarity_and_vcg_individual_rationality() -> None:
    """Fuzz-verify exact KKT primal/dual feasibility on CBF-QP & VCG non-negative payments + IR."""
    rng = np.random.default_rng(505)
    cbf_cfg = PlatoonCBFConfig()
    for _ in range(40):
        u_nom = float(rng.uniform(-4.0, 2.5))
        gap = float(rng.uniform(2.5, 25.0))
        v_e = float(rng.uniform(4.0, 22.0))
        v_l = float(rng.uniform(0.0, 22.0))
        a_l = float(rng.uniform(-5.0, 1.5))
        out = solve_cbf_qp_exact_kkt(u_nom, gap, v_e, v_l, a_l, cbf_cfg)
        assert cbf_cfg.a_min_mps2 - 1e-9 <= out["u_star"] <= cbf_cfg.a_max_mps2 + 1e-9
        assert out["lambda_cbf"] >= -1e-9
        assert out["kkt_complementarity_err"] < 1e-9

    # Randomized VCG curbside auctions: every winner pays 0 <= price <= bid (IR) AND 0 profitable deviations (DSIC)!
    for sd in range(10):
        r = np.random.default_rng(600 + sd)
        bids = [float(x) for x in r.uniform(3.0, 25.0, size=7)]
        weights = [int(x) for x in r.integers(1, 3, size=7)]
        auc = run_vcg_curb_auction(bids, weights, capacity=5)
        for idx, pay in auc["payments_usd"].items():
            assert -1e-9 <= pay <= bids[idx] + 1e-9
        dsic = verify_vcg_dsic_truthfulness(bids, weights, capacity=5)
        assert dsic["profitable_deviations"] == 0


def test_property_bayes_logodds_sherman_morrison_and_etsi_crc_corruption() -> None:
    """Fuzz-verify Bayes log-odds commutativity, Sherman-Morrison exact inverse, & CRC-16 tamper detection."""
    rng = np.random.default_rng(707)
    cfg = SparseOGMConfig(l_min=-100.0, l_max=100.0)
    a = rng.normal(0.0, 2.0, size=(8, 8))
    b = rng.normal(0.0, 2.0, size=(8, 8))
    assert np.allclose(fuse_logodds_grids(a, b, cfg), fuse_logodds_grids(b, a, cfg))
    # Binary entropy concavity & symmetry: H(p) == H(1 - p) in [0, 1]
    ps = logodds_to_prob(a)
    assert np.allclose(binary_shannon_entropy_bits(ps), binary_shannon_entropy_bits(1.0 - ps), atol=1e-12)

    # Sherman-Morrison LinUCB A_inv exact match against direct np.linalg.inv!
    bandit = DisjointLinUCB(n_arms=3, d=6, alpha=1.0, ridge=1.0)
    A_ref = np.eye(6)
    for _ in range(35):
        x = rng.normal(0.0, 1.0, size=6)
        r = float(rng.normal(0.0, 1.0))
        bandit.update(0, x, r)
        A_ref = A_ref + np.outer(x, x)
    assert float(np.max(np.abs(bandit.A_inv[0] - np.linalg.inv(A_ref)))) < 1e-12

    # ETSI CPM binary codec roundtrip & single-bit flip CRC-16 rejection!
    msg = CPMMessage(
        station_id=101, timestamp_ms=123456, sensor_x_m=12.5, sensor_y_m=-3.2, sensor_yaw_rad=0.15,
        objects=(CPMPerceivedObject(7, 0, 0.92, 24.3, -1.1, 1.2, 0.4),),
    )
    raw = encode_cpm(msg)
    dec = decode_cpm(raw)
    assert dec.station_id == 101 and len(dec.objects) == 1
    # Flip a single bit in payload -> CRC-16 MUST raise ValueError!
    corrupted = bytearray(raw)
    corrupted[len(raw) // 2] ^= 0x01
    try:
        decode_cpm(bytes(corrupted))
        assert False, "Corrupted ETSI CPM packet should have failed CRC-16 check"
    except ValueError:
        pass


def test_property_oriented_3d_box_iou_and_sat_equivalence():
    """Fuzz 100 randomized 3D boxes & oriented rectangles for IoU metric axioms & SAT parity."""
    from drivesense.cooperation.lidar_3d_detection import (
        Box3D,
        convex_polygon_intersection_area,
        oriented_box_3d_iou,
    )
    from drivesense.planning.kinodynamic_rrt_star import OrientedRect, sat_rect_collision

    rng = np.random.default_rng(707)
    for _ in range(100):
        b1 = Box3D(
            float(rng.uniform(-5, 5)),
            float(rng.uniform(-5, 5)),
            float(rng.uniform(-1, 2)),
            float(rng.uniform(1.0, 5.0)),
            float(rng.uniform(0.8, 2.5)),
            float(rng.uniform(1.0, 2.5)),
            float(rng.uniform(-math.pi, math.pi)),
        )
        b2 = Box3D(
            float(rng.uniform(-5, 5)),
            float(rng.uniform(-5, 5)),
            float(rng.uniform(-1, 2)),
            float(rng.uniform(1.0, 5.0)),
            float(rng.uniform(0.8, 2.5)),
            float(rng.uniform(1.0, 2.5)),
            float(rng.uniform(-math.pi, math.pi)),
        )
        assert abs(oriented_box_3d_iou(b1, b1) - 1.0) < 1e-12
        i12 = oriented_box_3d_iou(b1, b2)
        i21 = oriented_box_3d_iou(b2, b1)
        assert 0.0 <= i12 <= 1.0 + 1e-12
        assert abs(i12 - i21) < 1e-12
        # Translation invariance
        dx, dy, dz = float(rng.uniform(-20, 20)), float(rng.uniform(-20, 20)), float(rng.uniform(-5, 5))
        b1s = Box3D(b1.cx + dx, b1.cy + dy, b1.cz + dz, b1.length, b1.width, b1.height, b1.yaw)
        b2s = Box3D(b2.cx + dx, b2.cy + dy, b2.cz + dz, b2.length, b2.width, b2.height, b2.yaw)
        assert abs(oriented_box_3d_iou(b1s, b2s) - i12) < 1e-11

        # Exact SAT vs Sutherland-Hodgman polygon area parity (non-degenerate overlap)
        r1 = OrientedRect(b1.cx, b1.cy, b1.length, b1.width, b1.yaw)
        r2 = OrientedRect(b2.cx, b2.cy, b2.length, b2.width, b2.yaw)
        area = convex_polygon_intersection_area(r1.corners(), r2.corners())
        hit = sat_rect_collision(r1, r2)
        if area > 1e-6:
            assert hit is True
        if not hit:
            assert area < 1e-9


def test_property_qmix_monotonicity_and_prolate_ellipse_fuzz():
    """Fuzz QMIX hypernetwork strict monotonicity & Informed RRT* prolate hyperspheroid."""
    from drivesense.smart_transport.marl_qmix_corridor import QMIXHyperMixer
    from drivesense.planning.kinodynamic_rrt_star import sample_prolate_ellipse_2d

    rng = np.random.default_rng(808)
    mixer = QMIXHyperMixer(n_agents=4, state_dim=14, embed_dim=10, rng=rng)
    qs = rng.normal(0.0, 2.0, size=(80, 4))
    sts = rng.normal(0.0, 1.5, size=(80, 14))
    q_tot, cache = mixer.forward(qs, sts)
    dq, _ = mixer.backward(np.ones(80), cache)
    assert float(np.min(dq)) > 0.0
    # Finite monotonicity check: increasing any agent's Q strictly increases Q_tot
    for i in range(4):
        qs_hi = qs.copy()
        qs_hi[:, i] += 0.25
        q_tot_hi, _ = mixer.forward(qs_hi, sts)
        assert bool(np.all(q_tot_hi > q_tot))

    for _ in range(150):
        s = rng.uniform(-30, 30, size=2)
        g = rng.uniform(-30, 30, size=2)
        c_min = float(np.linalg.norm(g - s))
        c_best = c_min + float(rng.uniform(0.5, 25.0))
        x = sample_prolate_ellipse_2d(s, g, c_best, rng)
        assert float(np.linalg.norm(x - s) + np.linalg.norm(x - g)) <= c_best + 1e-9


def test_property_bpr_beckmann_calculus_and_so3_geodesic_metric():
    """Verify exact Fundamental Theorem of Calculus for Beckmann potential & SO(3) metric axioms."""
    from drivesense.smart_transport.bilevel_congestion_pricing import BPRLink
    from drivesense.cooperation.lidar_camera_extrinsic_calib import rotation_error_deg, so3_exp

    rng = np.random.default_rng(909)
    eps = 1e-5
    for _ in range(80):
        lk = BPRLink(
            0,
            "fuzz",
            t0_min=float(rng.uniform(1.0, 25.0)),
            alpha=float(rng.uniform(0.1, 4.0)),
            capacity_vph=float(rng.uniform(800.0, 3500.0)),
            power=float(rng.choice([2.0, 3.0, 4.0])),
        )
        x = float(rng.uniform(50.0, 4000.0))
        num_t = (lk.beckmann_integral(x + eps) - lk.beckmann_integral(x - eps)) / (2.0 * eps)
        assert abs(num_t - lk.time_min(x)) / max(1.0, lk.time_min(x)) < 1e-7
        num_dt = (lk.time_min(x + eps) - lk.time_min(x - eps)) / (2.0 * eps)
        assert abs(num_dt - lk.dtime_dflow(x)) / max(1e-4, abs(lk.dtime_dflow(x))) < 1e-6

    # SO(3) geodesic metric axioms: identity, symmetry, triangle inequality
    for _ in range(60):
        R1 = so3_exp(rng.normal(0.0, 0.7, size=3))
        R2 = so3_exp(rng.normal(0.0, 0.7, size=3))
        R3 = so3_exp(rng.normal(0.0, 0.7, size=3))
        assert rotation_error_deg(R1, R1) < 1e-5
        assert abs(rotation_error_deg(R1, R2) - rotation_error_deg(R2, R1)) < 1e-5
        assert rotation_error_deg(R1, R3) <= rotation_error_deg(R1, R2) + rotation_error_deg(R2, R3) + 1e-5


def test_property_rtos_liu_layland_and_exact_rta_monotonicity():
    """Verify Liu-Layland bound decreases monotonically in n & WCRT never shrinks when WCET rises."""
    from drivesense.runtime_rtos_scheduler import (
        RTOSTaskSpec,
        exact_response_time_analysis,
        liu_layland_bound,
    )

    bounds = [liu_layland_bound(n) for n in range(1, 20)]
    assert all(bounds[i] > bounds[i + 1] for i in range(len(bounds) - 1))
    assert bounds[-1] > math.log(2.0)

    rng = np.random.default_rng(1010)
    for _ in range(40):
        c1 = int(rng.integers(1, 5))
        c2 = int(rng.integers(2, 8))
        t_base = [
            RTOSTaskSpec("hi", 20, 20, c1, 2),
            RTOSTaskSpec("lo", 50, 50, c2, 1),
        ]
        t_heavy = [
            RTOSTaskSpec("hi", 20, 20, c1 + 1, 2),
            RTOSTaskSpec("lo", 50, 50, c2, 1),
        ]
        r_base = exact_response_time_analysis(t_base)["per_task_rta"]["lo"]["wcrt_ms"]
        r_heavy = exact_response_time_analysis(t_heavy)["per_task_rta"]["lo"]["wcrt_ms"]
        assert r_heavy >= r_base


def test_property_essential_manifold_demazure_and_hartley_invariants():
    """Fuzz 80 random 3x3 matrices & 2D point clouds for Demazure cubic identity & Hartley scaling."""
    from drivesense.cooperation.visual_odometry_epipolar import (
        essential_demazure_residual,
        hartley_normalize_2d,
        project_to_essential_manifold,
    )

    rng = np.random.default_rng(1111)
    for _ in range(80):
        E = project_to_essential_manifold(rng.normal(0.0, 2.0, size=(3, 3)))
        s = np.linalg.svd(E, compute_uv=False)
        assert abs(float(s[0]) - 1.0) < 1e-12
        assert abs(float(s[1]) - 1.0) < 1e-12
        assert abs(float(s[2])) < 1e-12
        assert abs(float(np.linalg.det(E))) < 1e-12
        assert essential_demazure_residual(E) < 1e-12

    for _ in range(40):
        pts = rng.uniform(-500.0, 800.0, size=(25, 2))
        norm_pts, T = hartley_normalize_2d(pts)
        assert float(np.linalg.norm(np.mean(norm_pts, axis=0))) < 1e-11
        assert abs(float(np.mean(np.linalg.norm(norm_pts, axis=1))) - math.sqrt(2.0)) < 1e-11
        # Exact similarity matrix invertibility
        assert abs(float(np.linalg.det(T))) > 1e-12


def test_property_helmholtz_energy_equivariance_and_graph_laplacian_psd():
    """Verify Helmholtz free-energy constant-shift equivariance E(f + c) = E(f) - c & Laplacian PSD."""
    from drivesense.learning.energy_based_ood_trajectory_filter import helmholtz_free_energy
    from drivesense.analytics.conformal_telemetry_anomaly_guard import build_rsu_grid_graph, conformal_p_value

    rng = np.random.default_rng(1212)
    for _ in range(60):
        logits = rng.normal(0.0, 3.0, size=(12, 5))
        c = float(rng.uniform(-5.0, 5.0))
        T = float(rng.uniform(0.5, 4.0))
        e1 = helmholtz_free_energy(logits + c, temperature=T)
        e2 = helmholtz_free_energy(logits, temperature=T) - c
        assert float(np.max(np.abs(e1 - e2))) < 1e-11
        # Free energy strictly bounded above by -max_c f_c(x)
        assert bool(np.all(helmholtz_free_energy(logits, temperature=T) <= -np.max(logits, axis=1) + 1e-11))

    A, D, L_rw = build_rsu_grid_graph(4, 4)
    L = D - A
    eigs = np.linalg.eigvalsh(L)
    assert float(eigs[0]) > -1e-12 and float(eigs[1]) > 0.1  # Connected graph: exactly one zero eigenvalue
    for _ in range(40):
        x = rng.normal(0.0, 2.0, size=16)
        assert float(x @ L @ x) >= -1e-12
    cal = rng.uniform(0.0, 10.0, size=100)
    for sc in (-5.0, 0.0, 5.0, 15.0):
        p = conformal_p_value(sc, cal, rng)
        assert 0.0 < p <= 1.0


def test_property_fstsp_exact_dp_dominates_truck_only_for_all_tours():
    """Fuzz 25 random urban delivery tours: exact synchronized-rendezvous DP NEVER exceeds truck-only time."""
    from drivesense.smart_transport.drone_truck_last_mile_vrp import (
        _road_time_min,
        exact_synchronized_sortie_dp,
        generate_urban_delivery_instance,
    )

    rng = np.random.default_rng(1313)
    for s in range(25):
        depot, custs = generate_urban_delivery_instance(n_customers=8, seed=100 + s)
        coords = [depot] + [(c.x_km, c.y_km) for c in custs]
        elig = [False] + [c.drone_eligible for c in custs]
        perm = [0] + rng.permutation(np.arange(1, 9)).tolist() + [0]
        truck_time = sum(_road_time_min(coords[perm[i]], coords[perm[i + 1]]) for i in range(len(perm) - 1))
        dp_time, _, _ = exact_synchronized_sortie_dp(perm, coords, elig, max_span=4)
        assert dp_time <= truck_time + 1e-9


