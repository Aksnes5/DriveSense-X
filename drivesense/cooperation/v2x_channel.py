"""3GPP TR 37.885 Urban C-V2X wireless channel, Gilbert-Elliott burst fades & Age of Information (AoI).

Replaces idealized i.i.d. packet drops with physics-grounded V2X link modeling:
  1. 5.9 GHz ITS-band log-distance path loss + NLoS heavy-vehicle shadowing penalty
  2. Channel Busy Ratio (CBR) contention delay and multi-vehicle collision probability
  3. 2-state Gilbert-Elliott Markov burst-loss fading channel (correlated consecutive drops)
  4. Exact per-target Age of Information (AoI) Delta_i(t) = t - t_gen,i tracking for
     safety-critical occluded Vulnerable Road Users (VRUs)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp, log10
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CV2XLinkConfig:
    """3GPP TR 37.885 5.9 GHz urban C-V2X physical & MAC layer parameters."""

    carrier_freq_ghz: float = 5.9
    tx_power_dbm: float = 23.0
    noise_floor_dbm: float = -95.0
    nlos_shadowing_db: float = 12.0       # attenuation when line-of-sight blocked by bus/building
    channel_capacity_kbps: float = 480.0  # shared 10 MHz ITS subchannel effective CPM payload capacity
    base_mac_latency_ms: float = 22.0
    snr_threshold_db: float = 6.0         # QPSK 1/2 decoding threshold
    ge_p_good_to_bad: float = 0.08        # per-frame Markov transition into deep fade
    ge_p_bad_to_good: float = 0.35        # per-frame Markov recovery out of deep fade (E[burst] ~ 2.9 frames)
    ge_drop_good: float = 0.015
    ge_drop_bad: float = 0.70


def cv2x_path_loss_db(distance_m: float, *, carrier_freq_ghz: float = 5.9, nlos: bool = False, nlos_penalty_db: float = 12.0) -> float:
    """3GPP TR 37.885 urban V2X path loss (dB) at distance d >= 3 m."""
    d = max(3.0, float(distance_m))
    pl = 38.77 + 16.7 * log10(d) + 18.2 * log10(max(0.5, float(carrier_freq_ghz)))
    return float(pl + (nlos_penalty_db if nlos else 0.0))


def cv2x_link_metrics(
    distance_m: float,
    *,
    num_connected_vehicles: int = 20,
    per_vehicle_kbps: float = 3.0,
    nlos: bool = False,
    cfg: CV2XLinkConfig = CV2XLinkConfig(),
) -> dict[str, float]:
    """Compute SNR (dB), Channel Busy Ratio (CBR), MAC latency (ms), and PHY+MAC drop rate."""
    pl_db = cv2x_path_loss_db(distance_m, carrier_freq_ghz=cfg.carrier_freq_ghz, nlos=nlos, nlos_penalty_db=cfg.nlos_shadowing_db)
    snr_db = cfg.tx_power_dbm - pl_db - cfg.noise_floor_dbm
    # Smooth logistic PHY BLER around decoding threshold
    phy_bler = 1.0 / (1.0 + exp(0.85 * (snr_db - cfg.snr_threshold_db)))

    offered_kbps = max(0.0, float(num_connected_vehicles) * float(per_vehicle_kbps))
    cbr = min(0.98, offered_kbps / max(cfg.channel_capacity_kbps, 1.0))
    # Contention collision probability & M/M/1-like MAC queueing delay under high CBR
    mac_collision = 0.45 * (cbr ** 2.2)
    mac_latency_ms = cfg.base_mac_latency_ms + 18.0 * (cbr / max(0.08, 1.0 - cbr))
    total_drop = 1.0 - (1.0 - phy_bler) * (1.0 - mac_collision)
    return {
        "distance_m": round(float(distance_m), 1),
        "path_loss_db": round(pl_db, 2),
        "snr_db": round(snr_db, 2),
        "cbr": round(cbr, 4),
        "phy_bler": round(phy_bler, 4),
        "mac_collision_prob": round(mac_collision, 4),
        "expected_latency_ms": round(mac_latency_ms, 2),
        "expected_pdr": round(1.0 - total_drop, 4),
    }


class GilbertElliottBurstChannel:
    """2-state Markov correlated burst-fade wireless channel."""

    def __init__(self, cfg: CV2XLinkConfig = CV2XLinkConfig(), *, seed: int = 19):
        self.cfg = cfg
        self._fade_rng = np.random.default_rng(seed)
        self._pkt_rng = np.random.default_rng(seed + 10007)
        self.in_bad_state = False
        self.steps = 0
        self.bad_steps = 0
        self.current_burst_len = 0
        self.max_burst_len = 0

    def advance_slot(self) -> bool:
        """Advance the frame-level Markov fade state by one time slot; return ``in_bad_state``."""
        self.steps += 1
        if self.in_bad_state:
            if self._fade_rng.random() < self.cfg.ge_p_bad_to_good:
                self.in_bad_state = False
        else:
            if self._fade_rng.random() < self.cfg.ge_p_good_to_bad:
                self.in_bad_state = True
        if self.in_bad_state:
            self.bad_steps += 1
            self.current_burst_len += 1
            if self.current_burst_len > self.max_burst_len:
                self.max_burst_len = self.current_burst_len
        else:
            self.current_burst_len = 0
        return self.in_bad_state

    def deliver_packet(
        self,
        *,
        distance_m: float,
        num_connected_vehicles: int,
        per_vehicle_kbps: float,
        nlos: bool = False,
    ) -> tuple[bool, float]:
        """Attempt packet delivery under the current Markov fade state."""
        link = cv2x_link_metrics(
            distance_m,
            num_connected_vehicles=num_connected_vehicles,
            per_vehicle_kbps=per_vehicle_kbps,
            nlos=nlos,
            cfg=self.cfg,
        )
        burst_drop = self.cfg.ge_drop_bad if self.in_bad_state else self.cfg.ge_drop_good
        p_deliver = link["expected_pdr"] * (1.0 - burst_drop)
        delivered = bool(self._pkt_rng.random() < p_deliver)
        jitter = float(self._pkt_rng.gamma(shape=2.0, scale=4.0))
        lat_ms = link["expected_latency_ms"] + jitter + (35.0 if self.in_bad_state else 0.0)
        return delivered, lat_ms

    def step_and_deliver(
        self,
        *,
        distance_m: float,
        num_connected_vehicles: int,
        per_vehicle_kbps: float,
        nlos: bool = False,
    ) -> tuple[bool, float]:
        """Advance Markov fading state by one slot and attempt delivery."""
        self.advance_slot()
        return self.deliver_packet(
            distance_m=distance_m,
            num_connected_vehicles=num_connected_vehicles,
            per_vehicle_kbps=per_vehicle_kbps,
            nlos=nlos,
        )


class AgeOfInformationMonitor:
    """Tracks per-target Age of Information (AoI) Delta_i(t) = t - t_last_rx_gen_i."""

    def __init__(self, *, stale_init_ms: float = 1500.0):
        self.stale_init_ms = float(stale_init_ms)
        self._last_gen_ms: dict[int, float] = {}
        self._samples_all_ms: list[float] = []
        self._samples_vru_ms: list[float] = []

    def record_receipt(self, target_id: int, generation_time_ms: float) -> None:
        prev = self._last_gen_ms.get(target_id, -1e9)
        if generation_time_ms > prev:
            self._last_gen_ms[target_id] = float(generation_time_ms)

    def current_aoi_ms(self, target_id: int, now_ms: float) -> float:
        gen = self._last_gen_ms.get(target_id)
        if gen is None:
            return self.stale_init_ms
        return max(0.0, float(now_ms) - gen)

    def observe_step(self, now_ms: float, active_target_ids: list[int], occluded_vru_ids: set[int]) -> None:
        for tid in active_target_ids:
            aoi = self.current_aoi_ms(tid, now_ms)
            self._samples_all_ms.append(aoi)
            if tid in occluded_vru_ids:
                self._samples_vru_ms.append(aoi)

    def summary(self) -> dict[str, float]:
        def _stats(arr: list[float]) -> tuple[float, float, float]:
            if not arr:
                return 0.0, 0.0, 0.0
            a = np.asarray(arr, dtype=np.float64)
            return float(np.mean(a)), float(np.percentile(a, 95)), float(np.max(a))

        m_all, p95_all, max_all = _stats(self._samples_all_ms)
        m_vru, p95_vru, max_vru = _stats(self._samples_vru_ms)
        vru_arr = np.asarray(self._samples_vru_ms, dtype=np.float64)
        stale_500 = float(np.mean(vru_arr > 500.0)) if vru_arr.size else 0.0
        return {
            "all_mean_aoi_ms": round(m_all, 1),
            "all_p95_aoi_ms": round(p95_all, 1),
            "all_max_aoi_ms": round(max_all, 1),
            "occ_vru_mean_aoi_ms": round(m_vru, 1),
            "occ_vru_p95_aoi_ms": round(p95_vru, 1),
            "occ_vru_max_aoi_ms": round(max_vru, 1),
            "occ_vru_stale_gt_500ms_rate": round(stale_500, 4),
        }


def benchmark_v2x_congestion_and_aoi(
    *,
    vehicle_densities: tuple[int, ...] = (10, 25, 45, 70),
    seeds: tuple[int, ...] = (19, 31, 47, 61, 73),
    n_steps: int = 160,
    dt_ms: float = 200.0,
) -> dict[str, Any]:
    """Compare AoI & PDR under 3GPP C-V2X congestion + Gilbert-Elliott burst fades.

    Tests 14 active road users in the RSU zone (including 3 occluded crossing VRUs)
    under 3 scheduling policies across rising network congestion (10 -> 70 connected vehicles),
    subject to a tight 2.5 KB/s (500 B/frame at 5 Hz) local RSU broadcast budget:
      1. ``full_broadcast``: 560 B/object dense CPM -> 1-2 objects/frame + 9.2 kbps/veh fleet CBR load
      2. ``random_compact``: 48 B/object compact CPM -> 8 objects/frame + 2.8 kbps/veh uniform random subset
      3. ``uncertainty_aoi_selective``: 48 B/object compact CPM prioritizing occluded VRUs + highest AoI
    """
    n_targets = 14
    occ_vrus = {0, 1, 2}
    policies = ("full_broadcast", "random_compact", "uncertainty_aoi_selective")
    rows: list[dict[str, Any]] = []

    for n_veh in vehicle_densities:
        for pol in policies:
            per_seed = []
            for sd in seeds:
                # Common Random Numbers across densities & policies for low-variance comparison
                ch = GilbertElliottBurstChannel(seed=int(sd) + 101)
                rng = np.random.default_rng(int(sd) + 555)
                aoi = AgeOfInformationMonitor(stale_init_ms=1500.0)
                tx_count = rx_count = 0
                latencies = []

                if pol == "full_broadcast":
                    # Dense feature + state CPM (~560 B/obj) floods fleet channel & fits <=2 objs/frame
                    per_veh_kbps = 9.2
                    max_pkts = 2
                else:
                    # Compact 48 B/obj Gaussian state CPM keeps fleet CBR low & fits 8 objs/frame
                    per_veh_kbps = 2.8
                    max_pkts = 8

                rr_cursor = 0
                for step in range(n_steps):
                    now_ms = step * dt_ms
                    ch.advance_slot()
                    if pol == "full_broadcast":
                        chosen = [(rr_cursor + k) % n_targets for k in range(max_pkts)]
                        rr_cursor = (rr_cursor + max_pkts) % n_targets
                    elif pol == "random_compact":
                        chosen = [int(i) for i in rng.choice(n_targets, size=max_pkts, replace=False)]
                    else:
                        # Causal AoI + Occluded-VRU Priority Scheduler
                        scored = []
                        for tid in range(n_targets):
                            cur_a = aoi.current_aoi_ms(tid, now_ms)
                            vru_bonus = 2400.0 if tid in occ_vrus else 0.0
                            scored.append((vru_bonus + cur_a, tid))
                        scored.sort(reverse=True)
                        chosen = [tid for _, tid in scored[:max_pkts]]

                    for tid in chosen:
                        tx_count += 1
                        dist = 35.0 + 4.5 * tid
                        delivered, lat_ms = ch.deliver_packet(
                            distance_m=dist,
                            num_connected_vehicles=n_veh,
                            per_vehicle_kbps=per_veh_kbps,
                            nlos=(tid in occ_vrus),
                        )
                        if delivered:
                            rx_count += 1
                            latencies.append(lat_ms)
                            aoi.record_receipt(tid, now_ms - lat_ms)

                    aoi.observe_step(now_ms, list(range(n_targets)), occ_vrus)

                st = aoi.summary()
                link_ref = cv2x_link_metrics(55.0, num_connected_vehicles=n_veh, per_vehicle_kbps=per_veh_kbps)
                per_seed.append({
                    **st,
                    "pdr": rx_count / max(1, tx_count),
                    "cbr": link_ref["cbr"],
                    "mean_rx_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
                    "max_fade_burst_frames": float(ch.max_burst_len),
                })

            agg: dict[str, Any] = {"connected_vehicles": n_veh, "policy": pol, "n_seeds": len(seeds)}
            for k in (
                "all_mean_aoi_ms",
                "occ_vru_mean_aoi_ms",
                "occ_vru_p95_aoi_ms",
                "occ_vru_stale_gt_500ms_rate",
                "pdr",
                "cbr",
                "mean_rx_latency_ms",
                "max_fade_burst_frames",
            ):
                vals = np.array([it[k] for it in per_seed], dtype=np.float64)
                agg[k] = round(float(np.mean(vals)), 3)
            rows.append(agg)

    return {
        "protocol": "drivesense-cv2x-burst-aoi-v1",
        "vehicle_densities": list(vehicle_densities),
        "rows": rows,
    }
