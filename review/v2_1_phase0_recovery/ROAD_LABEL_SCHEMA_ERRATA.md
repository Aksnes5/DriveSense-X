# Road Drivable-Area Label Schema Errata & Recovery Analysis (P0-4)

## 1. Nature of the Anomaly (Evidence Grade: B → Pending Server PNG Confirmation for Grade A)

In `drivesense/v2/road.py` (`454f8a4`), `CLASSES = ("direct", "alternative", "background")` assumed the **BDD100K 2020** drivable mask encoding (`0=direct, 1=alternative, 2=background, 255=ignore`). However, the historical server semantic audit (`research_handoff/v2_server_20261203/diagnostics/road/road-semantic-dev.json`) revealed an anomalous pixel distribution across the development keyframes:

| Raw Mask ID | Assumed Label (2020 Schema) | Annotated Pixels | Share of All Pixels | Raw IoU |
| :---: | :--- | ---: | ---: | ---: |
| `0` | `direct` | 75,630,603 | **82.06%** | `0.9005` |
| `1` | `alternative` | 12,277,768 | **13.32%** | `0.3364` |
| `2` | `background` | 4,251,629 | **4.61%** | `0.2397` |

In dashcam driving scenes, ~82% of pixels are **background** (sky, buildings, vehicles, sidewalks), ~13% are **direct drivable lane**, and ~5% are **alternative drivable lane** — which matches the **BDD100K 2018** drivable mask encoding (`0=background, 1=direct, 2=alternative`).

> **Epistemic Discipline**: Pixel distributions alone provide **strong circumstantial evidence (Grade B)**, NOT final proof. Final confirmation (Grade A) requires running `scripts/phase0b/verify_road_masks_readonly.py` on the server's raw PNG masks (`labels/drivable/masks/{train,val}/*.png`) to inspect image mode (`L`/`P`), palette RGB entries, filenames, and top-20%-row sky pixel IDs.

---

## 2. Exact Re-derivation on Historical Confusion Matrix (Grade A Math, Conditional on 2018 Schema)

Using the exact 3×3 confusion matrix from `road-semantic-dev.json`:
```text
C_raw = [
  [70115145,   831618,  4683840],
  [ 1774476,  4480238,  6023054],
  [  455979,   210544,  3585106]
]
```
Applying `drivesense.v2.road.remap_confusion_matrix(C_raw, "bdd100k-drivable-2018")` (`0→background, 1→direct, 2→alternative`) produces the exact canonical comparison:

| Metric | Historical Report (Raw 2020 Assumption) | Re-indexed Under `bdd100k-drivable-2018` | Mathematical Explanation |
| :--- | :---: | :---: | :--- |
| `direct` IoU | `0.9005` *(actually background!)* | **`0.3364`** | Raw ID `1` is direct lane. |
| `alternative` IoU | `0.3364` *(actually direct!)* | **`0.2397`** | Raw ID `2` is alternative lane. |
| `background` IoU | `0.2397` *(actually alternative!)* | **`0.9005`** | Raw ID `0` is background (82.1% of pixels). |
| **Merged `drivable` IoU** (`direct ∪ alternative`) | `0.8716` *(merged bg + direct!)* | **`0.6486`** | True drivable union (`ID 1 ∪ ID 2`) without background inflation. |
| **Mean Drivable Class IoU** | `0.6184` | **`0.2880`** | Mean of `direct (0.3364)` and `alternative (0.2397)`. |
| Mean All-Class IoU (3-class) | `0.4922` | **`0.4922`** | Invariant under class permutation. |
| Pixel Accuracy | `0.8483` | **`0.8483`** | Invariant under class permutation. |

**Key Research Consequence**: The historical "0.872 drivable IoU" was an artifact of merging background (ID 0) + direct lane (ID 1). Under the 2018 schema, the frozen DINOv2 linear patch head achieves a real merged drivable IoU of **0.6486** and a 2-class drivable mIoU of **0.2880** (`direct=0.3364`, `alternative=0.2397`). Furthermore, downstream `RoadContext.sample()` previously computed `drivable = values[:, :2].sum()` — meaning **runtime road feedback was summing `background + direct` instead of `direct + alternative`!**

---

## 3. Exactness Conditions for Channel Permutation vs Retraining

`drivesense.v2.road.permute_road_head(head, source_label_schema)` permutes output columns `(weights[:, order], bias[order])` so canonical `(direct, alternative, background)` receives source channels `(1, 2, 0)` for `bdd100k-drivable-2018`.

- **When `permute_road_head` is mathematically exact (up to initialization symmetry)**:
  1. Training objective is **symmetric unweighted three-way cross-entropy** (confirmed in `fit_road_head`: `_softmax` + unweighted mean gradient).
  2. No class-specific weights, focal exponents, or asymmetric thresholds were used.
  3. No runtime feedback loop depended on channel indices during training (confirmed: `fit_road_head` trains offline on static frozen patches).
  4. Only tiny RNG column-order differences in `rng.normal(0, 0.01, size=(D, 3))` break exact bitwise identity with retraining from scratch; in function space, permuting the converged linear head is equivalent to retraining under symmetric initialization.
- **When retraining is required**:
  - Whenever class weights, asymmetric losses, or multi-task heads are introduced, OR if `road_context` / `motion-road` downstream models were trained on the mis-indexed `RoadContext` probability sidecar (any downstream consumer of the inverted sidecar **must** be re-exported and retrained after fixing the head).

---

## 4. Phase 0A Code Protections Implemented

1. Explicit `SOURCE_LABEL_SCHEMAS` registry (`bdd100k-drivable-2020`, `bdd100k-drivable-2018`) and `road_schema_contract()` in `drivesense/v2/road.py`.
2. `remap_road_mask()` fails closed on any unknown schema or unexpected pixel ID while preserving `ignore_index = 255`.
3. `RoadHead` records `label_schema` provenance when trained via `fit_road_head(..., source_label_schema=...)` or recovered via `permute_road_head(...)`.
4. CLI entrypoints `python -m drivesense.v2.road train-head`, `permute-head`, and `python -m drivesense.v2.road_semantic_audit` **require** `--source-label-schema` explicitly (no silent defaults).
5. Road-semantics feedback remains **disabled** in Phase 0B tracking runs until server PNG schema verification (`verify_road_masks_readonly.py`) completes and confirms whether road context warrants Phase 1 reactivation.
