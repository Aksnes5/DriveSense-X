# Association Probability Calibration & Weighted-BCE Prior Repair (P0-1)

## 1. Verified Root Cause (Evidence Grade: A)

Independent code inspection of `drivesense/learning/association.py`, `drivesense/learning/temporal.py`, `drivesense/v2/temporal.py`, and historical server training manifests (`research_handoff/v2_server_20261203/training/association/train.manifest.json`) confirms a severe training-inference probability scale mismatch:

1. **Training objective**: Association/temporal models are trained with `BCEWithLogitsLoss(pos_weight = n_neg / n_pos)`.
   - Historical D1 (`training/association/train.manifest.json`): `retained_positive_pairs = 37,453`, `retained_negative_pairs = 2,547` $\Rightarrow$ `pos_weight = 2547 / 37453 ≈ 0.068005` ($\log(\text{pos\_weight}) \approx -2.6882$).
   - Historical V2 temporal (`training/temporal/train.manifest.json`): `edges_retained = 40,000` (exact `pos`/`neg` ratio `~0.061` to be read directly from server `temporal-train.npz` without guessing; $\log(0.061) \approx -2.7969$).
2. **Inference path**: Both `load_association_scorer` and `load_temporal_scorer` previously applied raw `torch.sigmoid(logits)` and passed `cost = 1 - p_raw` directly into Hungarian assignment (`assign(costs, limit)` with `max_cost = 0.65`, i.e., acceptance requires `p >= 0.35`).
3. **Mathematical shift**: Under ideal class-weighted BCE with weight $w = \text{pos\_weight}$ on positives:
   $$\text{logit}_{\text{weighted}}(x) = \text{logit}_{\text{posterior}}(x) + \log(w)$$
   Because $w \approx 0.061\text{--}0.068 \ll 1$, $\log(w) \approx -2.7\text{ to }-2.8$ shifts all logits downward by nearly 3 logit units!
   - Example verified in `tests/test_v2_1_calibration.py::test_minimal_counterexample_biased_logit_rejects_true_match_prior_correction_rescues`:
     A true match with calibrated posterior $p = 0.72$ (cost $= 0.28 \le 0.65$, clearly acceptable) has raw weighted-BCE probability $p_{\text{raw}} \approx 0.136$ (cost $= 0.864 > 0.65$) and is **falsely rejected** by Hungarian assignment, spawning false track terminations and ID switches.

---

## 2. Theoretical Correction & Auxiliary-Loss Caveat

The exact inverse log-odds shift for pure weighted BCE is:
$$\text{logit}_{\text{corrected}}(x) = \text{logit}_{\text{weighted}}(x) - \log(\text{pos\_weight})$$
$$p_{\text{corrected}}(x) = \sigma(\text{logit}_{\text{corrected}}(x))$$

**Critical Scientific Caveat (Ranking & Window Auxiliary Losses)**:
- When a checkpoint is trained with **pure weighted BCE** (`assoc-bce`), subtracting $\log(\text{pos\_weight})$ recovers the exact Bayes posterior under the empirical training class prior (`exact_posterior_guarantee = True`).
- When a checkpoint includes **pairwise ranking or GT visibility window auxiliary losses** (`assoc-rank`, `v2/temporal-window`), the optimum is no longer pure weighted BCE; subtracting $\log(\text{pos\_weight})$ remains a principled zero-retrain first-order prior correction, **but** `CalibrationSpec` explicitly sets `has_auxiliary_losses = True` and `exact_posterior_guarantee = False`. Post-hoc `temperature_scaling` or `affine_logit_calibration` fitted strictly on the `development`/`calibration` split should be compared alongside analytic prior correction in Phase 0B (`E03`/`E04`).

---

## 3. Contract, Sidecar Integrity & Safety Guards

Implemented in `drivesense/learning/calibration.py` (`CALIBRATION_PROTOCOL = "drivesense-association-calibration-v1"`):

1. **Four Explicit Modes**:
   - `legacy_raw`: reproduces exact historical behavior (default).
   - `weighted_bce_prior_correction`: subtracts $\log(\text{positive\_weight})$ using verified training counts only.
   - `temperature_scaling`: divides logits by $T > 0$ fitted strictly on `development` or `calibration` split.
   - `affine_logit_calibration`: applies $a \cdot z + b$ ($a > 0$) fitted strictly on `development` or `calibration` split.
2. **Zero Guessing Policy**:
   - `resolve_calibration_spec` refuses to apply `weighted_bce_prior_correction` if neither checkpoint-embedded counts nor a SHA-256-verified sidecar supplies `positive_weight`. Hardcoding `0.068` or `0.061` by model name is structurally impossible.
3. **Immutable Historical Checkpoints**:
   - Historical `.pt` files are never rewritten. Instead, `scripts/phase0b/prepare_calibration_sidecars.py` reads exact `positive_pairs`/`negative_pairs` from the authoritative training `.npz` (or manifest when explicit) and writes a JSON sidecar bound to `checkpoint_sha256` (and `training_data_sha256` when available). Any byte change to `.pt` triggers an immediate SHA-256 mismatch error.
4. **Anti-Leakage Guard**:
   - Both `CalibrationSpec.__post_init__` and `fit_temperature_scaling`/`fit_affine_calibration` reject `role="final"` unconditionally.
5. **Numerical & Composition Guards**:
   - `safe_sigmoid` clips logits to `[-60, 60]` and uses overflow-safe branching; `wrap_logit_scorer` sets `_calibration_applied = True` and rejects double-wrapping.
6. **Future Checkpoints**:
   - `train_association`, `train_temporal`, and `train_missing_temporal` now persist `calibration_metadata` (`positive_weight`, `positive_pairs`, `negative_pairs`, `has_auxiliary_losses`, `exact_posterior_guarantee`) directly into new checkpoints.

---

## 4. Phase 0B Verification Plan (`SERVER_VALIDATION_PENDING`)

- **E03**: Evaluate historical `assoc-bce/last.pt` (reads embedded `retained_positive_pairs`/`retained_negative_pairs`) and `assoc-rank/last.pt` under `legacy_raw` vs `weighted_bce_prior_correction` (both `full` and `selective` schedulers).
- **E04**: Generate SHA-bound sidecar for `runs/v2/temporal-window/last.pt` from `temporal-train.npz`, then run the 2×2 matrix `{full, selective} × {legacy_raw, weighted_bce_prior_correction}` with `v2_missing_query_activated: true` on the selective arms.
- **Diagnostic outputs**: Compare `HOTA_HUMAN`, `HOTA_VEHICLE`, `AssA`, `IDF1`, `IDSW`, `accepted_pairs`, `rejected_pairs`, `new_tracks`, and per-slice calibration reliability before deciding whether post-hoc `temperature_scaling`/`affine_logit_calibration` is additionally needed.
