# DriveSense-X Watchdog Acceptance Report

- generated: 2026-12-02T19:23:32+00:00
- sandbox: `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense/artifacts/server_execution/watchdog/acceptance/project` (synthetic only; no real training touched)
- result: **24/24 checks passed**

## Checks

| # | check | result | detail |
|---|---|---|---|
| 1 | sandbox watchdog first pass runs | PASS | `{"ok": true, "ts": "2026-12-02T19:23:31+00:00", "git_sha": null, "counts": {"BLOCKED_EXTERNAL": 1, "RUNNING": 2, "PENDING": 1}, "anomalies": [{"task": "-", "kind": "foreign_gpu_process", "detail": "[{` |
| 2 | crash detected and auto-restarted | PASS | `{"attempts": 2, "blocked_reason": null, "ended_at": null, "escalation": null, "exit_code": null, "fingerprint": "41e96060a83a4446", "fingerprint_repeats": 1, "health": "EXITED", "last_action": "restart", "last_error_line": "[runner] exit rc=3 elapsed=0.0s", "last_reason": "auto-recover after rc=3", ` |
| 3 | crash task completes after recovery | PASS | `{"attempts": 2, "blocked_reason": null, "completed_at": "2026-12-02T19:23:31+00:00", "ended_at": "2026-12-02T19:23:31+00:00", "escalation": null, "exit_code": 0, "failure_reason": null, "fingerprint": "41e96060a83a4446", "fingerprint_repeats": 1, "health": "EXITED", "last_action": "restart", "last_e` |
| 4 | artifact-less exit 0 rejected | PASS | `{"attempts": 1, "blocked_reason": null, "ended_at": "2026-12-02T19:23:31+00:00", "escalation": null, "exit_code": 0, "failure_reason": "artifacts_missing", "fingerprint": "1b04f6a5113c365a", "fingerprint_repeats": 1, "health": "EXITED", "last_action": "launch", "last_error_line": "[runner] exit rc=0` |
| 5 | external-blocked task stays blocked | PASS | `{"attempts": 0, "blocked_reason": "synthetic external dependency", "status": "BLOCKED_EXTERNAL"}` |
| 6 | blocked task does not stop independent tasks | PASS | `` |
| 7 | external unblock auto-resumes and completes | PASS | `{"attempts": 1, "blocked_reason": null, "completed_at": "2026-12-02T19:23:31+00:00", "ended_at": "2026-12-02T19:23:31+00:00", "escalation": null, "exit_code": 0, "failure_reason": null, "health": "EXITED", "last_action": "relaunch", "last_reason": "exit 0", "log": "/media/bn/37b77782-9321-42a0-8a20-` |
| 8 | duplicate launch refused | PASS | `refusing duplicate launch: A-DUP already RUNNING pid=2479834 ` |
| 9 | single-instance lock works | PASS | `{"ok": true, "skipped": "another watchdog instance is running"}` |
| 10 | persistent HEARTBEAT.json | PASS | `` |
| 11 | persistent WATCHDOG_STATE.json | PASS | `` |
| 12 | persistent HEALTH_HISTORY.jsonl | PASS | `` |
| 13 | persistent RESOURCE_HISTORY.jsonl | PASS | `` |
| 14 | persistent RETRY_HISTORY.jsonl | PASS | `` |
| 15 | persistent RECOVERY_HISTORY.jsonl | PASS | `` |
| 16 | incident reports written | PASS | `1 report(s)` |
| 17 | crontab entry installed | PASS | `` |
| 18 | crontab period is 1800s | PASS | `*/30 * * * * /media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense/ops/watchdog/cron_entry.sh # drivesense-x-watchdog` |
| 19 | resident loop running | PASS | `2393464 /bin/bash /media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense/ops/watchdog/watchdog_loop.sh` |
| 20 | loop is session-independent | PASS | `loop sid=2393464 agent sid=2479713` |
| 21 | manual trigger succeeds on real project | PASS | `{"ok": true, "ts": "2026-12-02T19:23:32+00:00", "git_sha": "2aba0df75d2bc15535af84fb92337dca9423fd35", "counts": {"COMPLETED": 22, "BLOCKED_DEPENDENCY": 25, "PENDING": 1, "RUNNING": 1}, "anomalies": [` |
| 22 | manual trigger updates heartbeat | PASS | `2026-12-02T19:23:31+00:00 -> 2026-12-02T19:23:32+00:00` |
| 23 | watchdog never kills processes | PASS | `` |
| 24 | other projects still running (not touched) | PASS | `observed: rag_thesis_precision, bn-net-watchdog` |

## Deployment facts

- Cron: `*/30 * * * * <project>/ops/watchdog/cron_entry.sh` (user crontab, additive).
- Resident loop: `ops/watchdog/watchdog_loop.sh` under `setsid`, flock-protected.
- Full audit cadence: every 60 s by the loop, plus an explicit `--full` every 1800 s from cron.
- State: `artifacts/server_execution/TASK_STATE.json` (atomic, flock).
- History: `HEALTH_HISTORY.jsonl`, `RESOURCE_HISTORY.jsonl`, `RETRY_HISTORY.jsonl`, `RECOVERY_HISTORY.jsonl`.
- Incidents: `artifacts/server_execution/watchdog/INCIDENT_REPORTS/`.
- Stop: `ops/watchdog/stop_watchdog.sh` (creates STOP, removes this project's cron line).

## Remaining limitations

- Automatic LLM escalation is not performed by the watchdog; unresolvable faults are
  packaged as incidents and `escalation=agent_review` for a server-side agent to pick up.
- Fault recovery is launch/resume based; the watchdog never kills a live process.
- The sandbox symlinks the real `ops/` tree; it exercises the deployed code, not a copy.
