#!/usr/bin/env python3
"""Lightweight OpenSSH remote controller for Windows laptop -> Ubuntu A6000 Phase 0B execution (Section 8).

Uses system OpenSSH (ssh/scp) and Python stdlib ONLY. Never stores plaintext passwords or private keys;
relies on ~/.ssh/config or key-based auth. Mutating remote commands (preflight/start/resume/stop)
strictly require ``--confirm-remote-exec`` to prevent accidental execution.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any


REMOTE_CTL_PROTOCOL = "drivesense-v2_1-remote-ctl-v1"
FORBIDDEN_PROFILE_KEYS = frozenset({"password", "passwd", "passphrase", "private_key", "secret", "token"})
MUTATING_ACTIONS = frozenset({"preflight", "start", "resume", "stop"})


def load_remote_profile(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Remote profile must be a JSON object")
    bad = [k for k in data if k.lower() in FORBIDDEN_PROFILE_KEYS]
    if bad:
        raise ValueError(f"SECURITY_REFUSED: plaintext credential keys forbidden in remote profile: {bad}")
    return data


def _q(val: str) -> str:
    return shlex.quote(str(val))


def build_remote_command(
    action: str,
    *,
    host: str,
    remote_repo: str,
    remote_output_dir: str,
    remote_asset_root: str | None = None,
    port: int | None = None,
    expected_sha: str | None = None,
    task_id: str | None = None,
    tail_lines: int = 50,
    local_dest: Path | None = None,
    extra_args: list[str] | None = None,
    confirm_remote_exec: bool = False,
) -> list[str]:
    """Construct the exact OpenSSH argv without executing it (enables deterministic local testing)."""
    if action in MUTATING_ACTIONS and not confirm_remote_exec:
        raise ValueError(
            f"REMOTE_EXEC_CONFIRMATION_REQUIRED: action '{action}' requires explicit --confirm-remote-exec flag."
        )

    ssh_base = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    scp_base = ["scp", "-r", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if port is not None:
        ssh_base.extend(["-p", str(int(port))])
        scp_base.extend(["-P", str(int(port))])

    if action == "pull-handoff":
        if local_dest is None:
            raise ValueError("--local-dest is required for pull-handoff")
        remote_src = f"{host}:{remote_output_dir.rstrip('/')}/handoff_phase0b"
        return [*scp_base, remote_src, str(Path(local_dest))]

    out_q = _q(remote_output_dir)
    repo_q = _q(remote_repo)
    extra_q = " ".join(_q(x) for x in (extra_args or []))

    if action == "status":
        remote_cmd = f"bash {repo_q}/scripts/phase0b/launch_phase0b_linux.sh --status {out_q}"
    elif action == "gpu":
        remote_cmd = "nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader && echo '---PROCESSES---' && nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader"
    elif action == "tasks":
        remote_cmd = (
            f"python3 -c \"import json; d=json.load(open({remote_output_dir + '/watchdog/watchdog_state.json'!r})); "
            "print(json.dumps({k: {'status': v.get('status'), 'attempts': v.get('attempts'), 'failure_category': v.get('failure_category')} "
            "for k, v in sorted(d.get('tasks', {}).items())}, indent=2))\""
        )
    elif action == "logs":
        if task_id:
            remote_cmd = f"tail -n {int(tail_lines)} $(ls -1t {out_q}/watchdog/logs/{_q(task_id)}.attempt*.log | head -n 1)"
        else:
            remote_cmd = f"tail -n {int(tail_lines)} {out_q}/watchdog/launcher.log"
    elif action == "failures":
        remote_cmd = (
            f"python3 -c \"import json, pathlib; p=pathlib.Path({remote_output_dir + '/watchdog/failure_diagnostics'!r}); "
            "print(json.dumps([json.loads(f.read_text()) for f in sorted(p.glob('*.failure.json'))] if p.is_dir() else [], indent=2))\""
        )
    elif action == "metrics":
        remote_cmd = (
            f"cat {out_q}/audits/e08_scientific_adjudication.json 2>/dev/null "
            f"|| cat {out_q}/audits/e08_pareto_frontier.json 2>/dev/null "
            "|| echo '{\"status\": \"E08_NOT_READY_YET\"}'"
        )
    elif action == "inspections":
        remote_cmd = (
            f"python3 -c \"import json; d=json.load(open({remote_output_dir + '/watchdog/watchdog_state.json'!r})); "
            f"print(json.dumps(d.get('inspections', [])[-{int(tail_lines)}:], indent=2))\""
        )
    elif action == "preflight":
        if not remote_asset_root:
            raise ValueError("--remote-asset-root is required for preflight")
        sha_part = f" {_q(expected_sha)}" if expected_sha else ""
        remote_cmd = f"bash {repo_q}/scripts/phase0b/server_preflight.sh {_q(remote_asset_root)} {out_q}{sha_part} {extra_q}".strip()
    elif action == "start":
        if not remote_asset_root:
            raise ValueError("--remote-asset-root is required for start")
        remote_cmd = (
            f"bash {repo_q}/scripts/phase0b/launch_phase0b_linux.sh {_q(remote_asset_root)} {out_q} "
            f"--device cuda:0 --gpu-index 0 --min-free-mib 4096 --health-check-seconds 300 "
            f"--full-inspection-seconds 1800 --external-recheck-seconds 1800 --max-retries 2 {extra_q}"
        ).strip()
    elif action == "resume":
        if not remote_asset_root:
            raise ValueError("--remote-asset-root is required for resume")
        remote_cmd = (
            f"bash {repo_q}/scripts/phase0b/launch_phase0b_linux.sh {_q(remote_asset_root)} {out_q} "
            f"--device cuda:0 --gpu-index 0 --min-free-mib 4096 --health-check-seconds 300 "
            f"--full-inspection-seconds 1800 --external-recheck-seconds 1800 --max-retries 2 --retry-failed {extra_q}"
        ).strip()
    elif action == "stop":
        remote_cmd = f"bash {repo_q}/scripts/phase0b/launch_phase0b_linux.sh --stop {out_q}"
    else:
        raise ValueError(f"Unsupported remote action: {action}")

    return [*ssh_base, host, remote_cmd]


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(
        "status", "gpu", "tasks", "logs", "failures", "metrics", "inspections",
        "pull-handoff", "preflight", "start", "resume", "stop",
    ))
    parser.add_argument("--profile", type=Path, default=None, help="Local gitignored JSON profile (host, remote_repo, remote_asset_root, remote_output_dir; NO passwords)")
    parser.add_argument("--host", default=None, help="SSH host alias from ~/.ssh/config or user@hostname")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--remote-repo", default=None)
    parser.add_argument("--remote-asset-root", default=None)
    parser.add_argument("--remote-output-dir", default=None)
    parser.add_argument("--expected-sha", default=None)
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--tail-lines", type=int, default=50)
    parser.add_argument("--local-dest", type=Path, default=None)
    parser.add_argument("--extra-arg", action="append", default=[])
    parser.add_argument("--confirm-remote-exec", action="store_true", help="Required for mutating remote commands (preflight/start/resume/stop)")
    parser.add_argument("--print-only", action="store_true", help="Print the exact OpenSSH command without executing it")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    prof = load_remote_profile(args.profile)
    host = args.host or prof.get("host")
    remote_repo = args.remote_repo or prof.get("remote_repo")
    remote_asset_root = args.remote_asset_root or prof.get("remote_asset_root")
    remote_output_dir = args.remote_output_dir or prof.get("remote_output_dir")
    port = args.port if args.port is not None else prof.get("port")
    if not host or not remote_repo or not remote_output_dir:
        raise SystemExit("Require --host, --remote-repo, and --remote-output-dir (via CLI or --profile)")

    cmd = build_remote_command(
        args.action,
        host=host, remote_repo=remote_repo, remote_output_dir=remote_output_dir,
        remote_asset_root=remote_asset_root, port=port, expected_sha=args.expected_sha,
        task_id=args.task_id, tail_lines=args.tail_lines, local_dest=args.local_dest,
        extra_args=args.extra_arg, confirm_remote_exec=args.confirm_remote_exec,
    )
    if args.print_only:
        print(json.dumps({"protocol": REMOTE_CTL_PROTOCOL, "command": cmd}, indent=2))
        return
    if args.action == "pull-handoff" and args.local_dest is not None:
        args.local_dest.mkdir(parents=True, exist_ok=True)
    cp = subprocess.run(cmd)
    if cp.returncode != 0:
        raise SystemExit(cp.returncode)


if __name__ == "__main__":
    main()
