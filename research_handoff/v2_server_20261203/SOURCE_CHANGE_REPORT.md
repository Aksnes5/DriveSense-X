# Source change report — server fixes

Frozen approved commit: `2aba0df75d2bc15535af84fb92337dca9423fd35`
Server effective commit: `454f8a4bbf1275e0fa6af3874a6c264409747136`
Branch: `server/v2-final-delivery-20261203` (based on the two fixes below; original history preserved)

The two changes are minimal engineering fixes. Neither changes data, weights,
metrics, evaluation protocols or the final seal, and neither invalidates any
recorded artifact. They are documented here so an independent reviewer can diff
them rather than trusting the report.

---

## Fix 1 — `9cfdaf7` accept str paths in `digest_file`

**Problem.** `drivesense/learning/association.py` passes
`cfg.encoder_checkpoint` (a `str` loaded from JSON) to `digest_file`, which
assumed a `Path` and raised `AttributeError: 'str' object has no attribute
'open'`. This blocked D1 association mining.

**Trigger.** Any detector config with `encoder_checkpoint` set, i.e. every real
mining run. The Windows synthetic suite did not exercise this path.

**Files.** `drivesense/datasets/common.py`, new `tests/test_server_fixes.py`.

**Diff.**

```diff
 def digest_file(path: Path, algorithms=("sha256",)) -> dict[str, str]:
+    path = Path(path)
     digests = {name: hashlib.new(name, usedforsecurity=False) for name in algorithms}
```

Regression test: `digest_file(str(sample)) == digest_file(sample)`.

**Impact.** Only type normalisation. The returned digests are byte-identical to
the `Path` call. No file, annotation, weight, cache, checkpoint or metric is
affected. No artifact was invalidated. The fix enabled the successful
`S2-ASSOC-BUILD` attempt-3 run; attempts 1–2 failed before computing data and are
preserved in the logs.

---

## Fix 2 — `454f8a4` serialize Path values in V2 CLI stdout

**Problem.** `drivesense/v2/__main__.py` printed the handler result with
`json_line`. `train_missing_temporal` returns a structure containing a
`PosixPath`, so the CLI crashed **after training had already completed and the
checkpoint had been saved**. All four temporal training tasks were therefore
marked failed with exit code 1 despite 10 completed epochs.

**Trigger.** Any V2 CLI handler returning a `Path`; observed on
`train-temporal` (four variants) and `train-motion`.

**Files.** `drivesense/v2/__main__.py`, `tests/test_server_fixes.py`.

**Diff.**

```diff
+def printable(value):
+    """Convert Path values (and containers of them) for JSON stdout."""
+    if isinstance(value, Path):
+        return str(value)
+    if isinstance(value, dict):
+        return {str(key): printable(item) for key, item in value.items()}
+    if isinstance(value, (list, tuple)):
+        return [printable(item) for item in value]
+    return value
+
 def main():
     args = parser().parse_args()
-    print(json_line(args.handler(args)))
+    print(json_line(printable(args.handler(args))))
```

Regression test: `printable` converts nested `Path` values.

**Impact.** Stdout serialization only. Training, checkpoints, data and metrics
are untouched. The four temporal variants and the motion model were re-run with
the fix to obtain clean `rc=0` lineage; the attempt-1 checkpoints are preserved
under `runs/quarantine/temporal-*` on the server and are **not** the ones used
downstream. Because the fix does not touch training code, the retrained
checkpoints are the same configuration; GPU non-determinism means they are not
claimed to be byte-identical.

No other source file was modified. `git diff 2aba0df..454f8a4` touches exactly
three files: `drivesense/datasets/common.py`, `drivesense/v2/__main__.py`,
`tests/test_server_fixes.py`.

---

## Test evidence on disk

| Receipt | Result |
|---|---|
| `engineering/pytest-s0.xml` | 551 passed, 1 skipped (pinned TrackEval not yet installed) |
| `engineering/pytest-s0-trackeval.xml` | 552 passed, 0 skipped |
| `engineering/pytest-server-fixes.xml` | 2 passed (the two regression tests above, CPU-only) |

The combined full-suite run after both fixes printed **554 passed, 0 skipped** to
the server console and is recorded in `reports/PROGRESS.md`. A single combined
JUnit XML for that 554-test run was not persisted; the three XML files above
cover the same tests (552 before the two regression tests + the 2 regression
tests). This limitation is stated rather than papered over.

## Execution SHA by experiment

Most experiment rows executed at `454f8a4`. The six core development cases
(`quality-full/selective-heuristic`, `quality-full/selective-attention` with BCE
and rank) executed at `9cfdaf7`. Caches, appearance training and the earliest
tooling ran at the frozen `2aba0df`. `ALL_RESULTS.csv`/`ALL_RESULTS.json` carry a
per-experiment `code_sha`; manual/audit tasks without a process start time have
`code_sha = null` in `EXPERIMENT_INVENTORY.csv`. None of the fixes changes
detection, appearance, cache or metric computation.
