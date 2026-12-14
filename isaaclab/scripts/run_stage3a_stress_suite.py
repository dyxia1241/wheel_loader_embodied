#!/usr/bin/env python3
"""Serial orchestrator for the pre-registered Stage 3A 4-dimension stress suite.

Runs the unchanged Stage 2D pure onboard-vision checkpoint across all 9 pre-registered
stress profiles without ever overlapping GPU workloads:
  - Batch 0 (1 Isaac Sim launch): all 4 runtime-wrapper profiles (latency & odom slip).
  - Batches 1..5 (5 clean serial Isaac Sim launches): 5 USD scene/physics profiles.

Writes per-profile reports into `--output-dir/` and an aggregated summary JSON at
`--summary-output`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ISAACLAB_DIR.parent
WORKSPACE_ROOT = REPO_ROOT.parent
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from wheel_loader_task.stage3_stress_suite import (
    STAGE3A_PROFILES,
    STAGE3A_PROFILES_BY_NAME,
    get_stage3a_profile,
    stage3a_suite_sha256,
)
from wheel_loader_task.two_scoop_transfer_contract import (
    FROZEN_EVAL_SEEDS,
    frozen_contract_sha256,
)


DEFAULT_TRAINING_REPORT = (
    REPO_ROOT
    / "runs"
    / "two_scoop_act_rl_v17_4cyc_n10_clamp_rgb"
    / "training_report.json"
)
DEFAULT_BASELINE_EVAL = (
    ISAACLAB_DIR
    / "reports"
    / "two_scoop_act_rl_v17_4cyc_n10_clamp_rgb_5seed_eval.json"
)
DEFAULT_ACT_PYTHON = WORKSPACE_ROOT / "env_act" / "bin" / "python"
DEFAULT_ISAAC_PYTHON = WORKSPACE_ROOT / "IsaacLab" / "env_isaaclab" / "bin" / "python"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-report", type=Path, default=DEFAULT_TRAINING_REPORT)
    parser.add_argument("--baseline-eval", type=Path, default=DEFAULT_BASELINE_EVAL)
    parser.add_argument(
        "--profiles",
        type=str,
        nargs="+",
        default=[p.name for p in STAGE3A_PROFILES],
        choices=list(STAGE3A_PROFILES_BY_NAME.keys()),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(FROZEN_EVAL_SEEDS))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ISAACLAB_DIR / "reports" / "stage3a_stress_runs",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=ISAACLAB_DIR / "reports" / "stage3a_stress_summary.json",
    )
    parser.add_argument("--act-python", type=Path, default=DEFAULT_ACT_PYTHON)
    parser.add_argument("--isaac-python", type=Path, default=DEFAULT_ISAAC_PYTHON)
    parser.add_argument("--server-threads", type=int, default=4)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip profiles whose output JSON already exists with matching seeds & suite digest.",
    )
    return parser.parse_args()


def _wait_for_socket(sock_path: Path, proc: subprocess.Popen[str], timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ACT server exited prematurely with code {proc.returncode}.")
        if sock_path.exists():
            return
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for ACT server socket {sock_path}.")


def _run_batch(
    batch_profiles: list[str],
    *,
    args: argparse.Namespace,
    batch_label: str,
) -> None:
    sock_path = Path(
        f"/tmp/wheel_loader_two_scoop_act_s3a_{os.getpid()}_{batch_label}.sock"
    )
    sock_path.unlink(missing_ok=True)
    server_report = args.output_dir / f"_server_{batch_label}.json"

    server_cmd = [
        str(args.act_python),
        str(ISAACLAB_DIR / "scripts" / "serve_two_scoop_act.py"),
        "--training-report",
        str(args.training_report.resolve()),
        "--socket",
        str(sock_path),
        "--report",
        str(server_report),
        "--threads",
        str(args.server_threads),
        "--accept-timeout-s",
        "180.0",
    ]
    eval_cmd = [
        str(args.isaac_python),
        str(ISAACLAB_DIR / "scripts" / "eval_two_scoop_stage3a_stress.py"),
        "--socket",
        str(sock_path),
        "--profiles",
        *batch_profiles,
        "--output-dir",
        str(args.output_dir.resolve()),
        "--seeds",
        *[str(s) for s in args.seeds],
    ]

    print(f"\n=== [stage3a-runner] starting batch={batch_label} profiles={batch_profiles} ===", flush=True)
    env_vars = dict(os.environ)
    env_vars.setdefault("OMP_NUM_THREADS", str(args.server_threads))
    env_vars.setdefault("MKL_NUM_THREADS", str(args.server_threads))

    server_proc = subprocess.Popen(
        server_cmd,
        cwd=str(ISAACLAB_DIR),
        env=env_vars,
        text=True,
    )
    try:
        _wait_for_socket(sock_path, server_proc)
        res = subprocess.run(
            eval_cmd,
            cwd=str(ISAACLAB_DIR),
            env=env_vars,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Isaac Sim batch {batch_label} failed with exit code {res.returncode}."
            )
        missing = [
            name for name in batch_profiles if not (args.output_dir / f"{name}.json").is_file()
        ]
        if missing:
            raise RuntimeError(
                f"Isaac Sim batch {batch_label} exited without writing reports for: {missing}."
            )
        server_proc.wait(timeout=30.0)
        if server_proc.returncode != 0:
            raise RuntimeError(
                f"ACT server for batch {batch_label} exited with code {server_proc.returncode}."
            )
    finally:
        if server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait()
        sock_path.unlink(missing_ok=True)


def _existing_matches(path: Path, seeds: list[int], suite_sha: str) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text())
        return (
            data.get("stage3a_suite_sha256") == suite_sha
            and data.get("seeds") == [int(s) for s in seeds]
            and data.get("frozen_contract_sha256") == frozen_contract_sha256()
        )
    except Exception:
        return False


def _summarize_failures(per_seed: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in per_seed:
        if not row.get("passed"):
            reason = row.get("failure_reason") or f"failed@{row.get('stage')}"
            counts[str(reason)] += 1
    return dict(counts)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suite_sha = stage3a_suite_sha256()
    selected = [get_stage3a_profile(name) for name in args.profiles]

    todo = [
        p
        for p in selected
        if not (
            args.resume
            and _existing_matches(args.output_dir / f"{p.name}.json", args.seeds, suite_sha)
        )
    ]

    runtime_todo = [p.name for p in todo if not p.requires_usd_scene_rebuild]
    usd_todo = [p.name for p in todo if p.requires_usd_scene_rebuild]

    t0 = time.perf_counter()
    if runtime_todo:
        _run_batch(runtime_todo, args=args, batch_label="runtime_wrappers")
    for name in usd_todo:
        _run_batch([name], args=args, batch_label=name)

    baseline_summary: dict[str, Any] | None = None
    if args.baseline_eval.is_file():
        b = json.loads(args.baseline_eval.read_text())
        baseline_summary = {
            "source": str(args.baseline_eval),
            "checkpoint_sha256": b.get("checkpoint_sha256"),
            "seeds": b.get("seeds"),
            "passed_seeds": b.get("passed_seeds"),
            "total_seeds": b.get("total_seeds"),
            "pass_rate": b.get("pass_rate"),
            "avg_unique_delivered": b.get("avg_unique_delivered"),
            "safety_violation_seeds": sum(
                1 for r in b.get("per_seed", []) if any(r.get("safety_flags", {}).values())
            ),
        }

    rows: list[dict[str, Any]] = []
    by_dim: dict[str, list[dict[str, Any]]] = {}
    for p in selected:
        report_path = args.output_dir / f"{p.name}.json"
        if not report_path.is_file():
            raise FileNotFoundError(f"Expected Stage 3A profile report missing: {report_path}")
        rep = json.loads(report_path.read_text())
        row = {
            "name": p.name,
            "dimension": p.dimension,
            "zh_label": p.zh_label,
            "passed_seeds": int(rep["passed_seeds"]),
            "total_seeds": int(rep["total_seeds"]),
            "pass_rate": float(rep["pass_rate"]),
            "safety_violation_seeds": int(rep["safety_violation_seeds"]),
            "avg_unique_delivered": float(rep["avg_unique_delivered"]),
            "total_wall_s": float(rep["total_wall_s"]),
            "failure_reasons": _summarize_failures(rep["per_seed"]),
            "perturbation_verification": rep["perturbation_verification"],
            "report_file": str(report_path),
        }
        rows.append(row)
        by_dim.setdefault(p.dimension, []).append(row)

    dimension_summary = {}
    for dim, dim_rows in by_dim.items():
        tot_pass = sum(r["passed_seeds"] for r in dim_rows)
        tot_seeds = sum(r["total_seeds"] for r in dim_rows)
        tot_viol = sum(r["safety_violation_seeds"] for r in dim_rows)
        dimension_summary[dim] = {
            "profiles": len(dim_rows),
            "passed_seeds": tot_pass,
            "total_seeds": tot_seeds,
            "pass_rate": round(tot_pass / max(1, tot_seeds), 4),
            "safety_violation_seeds": tot_viol,
            "avg_unique_delivered": round(
                sum(r["avg_unique_delivered"] for r in dim_rows) / max(1, len(dim_rows)), 2
            ),
        }

    summary = {
        "schema": "wheel_loader_stage3a_stress_summary_v1",
        "stage3a_suite_sha256": suite_sha,
        "frozen_contract_sha256": frozen_contract_sha256(),
        "training_report": str(args.training_report),
        "seeds": [int(s) for s in args.seeds],
        "baseline_clean": baseline_summary,
        "dimension_summary": dimension_summary,
        "profiles": rows,
        "runner_wall_s": round(time.perf_counter() - t0, 2),
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    print("\n================ STAGE 3A STRESS SUMMARY ================", flush=True)
    if baseline_summary is not None:
        print(
            f"  [baseline clean]          pass={baseline_summary['passed_seeds']}/{baseline_summary['total_seeds']} "
            f"viol={baseline_summary['safety_violation_seeds']} deliv={baseline_summary['avg_unique_delivered']}",
            flush=True,
        )
    for r in rows:
        print(
            f"  {r['name']:28s} pass={r['passed_seeds']}/{r['total_seeds']} "
            f"viol={r['safety_violation_seeds']} deliv={r['avg_unique_delivered']:5.1f} "
            f"failures={r['failure_reasons']}",
            flush=True,
        )
    print(f"Saved summary -> {args.summary_output}", flush=True)


if __name__ == "__main__":
    main()
