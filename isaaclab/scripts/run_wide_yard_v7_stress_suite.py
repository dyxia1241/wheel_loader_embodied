#!/usr/bin/env python3
"""Serial orchestrator for the V7 W4 5-dimension stress & hydraulic smoothness suite.

Strictly obeys single-GPU serial discipline:
1. Launches ONE CPU-only `serve_wide_yard_v7_act.py` + ONE Isaac Sim process per batch
   (all runtime-only profiles share one launch; each USD/physics profile gets its own
   clean Isaac Sim launch to prevent stale PhysX material/light state).
2. Supports `--resume` (skips already-completed profile JSONs) and `--profiles` subsetting.
3. Aggregates all profile results into one canonical JSON summary report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from wheel_loader_task.wide_yard_v7_stress_suite import (
    V7_STRESS_PROFILES,
    get_v7_stress_profile,
    v7_stress_suite_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--profiles", type=str, nargs="*", default=None)
    parser.add_argument("--episodes-per-mode", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true", default=False)
    return parser.parse_args()


def _run_batch(
    *,
    act_python: Path,
    isaac_python: Path,
    training_report: Path,
    profile_names: list[str],
    output_dir: Path,
    episodes_per_mode: int,
    threads: int,
    batch_tag: str,
) -> None:
    sock_path = Path(f"/tmp/wheel_loader_v7_act_stress_{batch_tag}.sock")
    srv_report = Path(f"/tmp/wheel_loader_v7_act_stress_{batch_tag}_server.json")
    sock_path.unlink(missing_ok=True)

    srv_proc = subprocess.Popen(
        [
            str(act_python),
            str(ISAACLAB_DIR / "scripts" / "serve_wide_yard_v7_act.py"),
            "--training-report",
            str(training_report.resolve()),
            "--socket",
            str(sock_path),
            "--report",
            str(srv_report),
            "--threads",
            str(threads),
        ],
        cwd=str(ISAACLAB_DIR),
    )
    try:
        deadline = time.perf_counter() + 45.0
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                raise RuntimeError(f"ACT server exited prematurely (rc={srv_proc.returncode}).")
            if time.perf_counter() > deadline:
                raise RuntimeError(f"Timed out waiting for socket {sock_path}.")
            time.sleep(0.2)

        eval_cmd = [
            str(isaac_python),
            str(ISAACLAB_DIR / "scripts" / "eval_wide_yard_v7_stress.py"),
            "--socket",
            str(sock_path),
            "--profiles",
            *profile_names,
            "--output-dir",
            str(output_dir.resolve()),
            "--episodes-per-mode",
            str(episodes_per_mode),
        ]
        subprocess.run(eval_cmd, cwd=str(ISAACLAB_DIR), check=True)
    finally:
        try:
            srv_proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            srv_proc.terminate()
            srv_proc.wait(timeout=5.0)
        sock_path.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    workspace_root = ISAACLAB_DIR.parents[1]
    act_python = workspace_root / "env_act" / "bin" / "python"
    isaac_python = workspace_root / "IsaacLab" / "env_isaaclab" / "bin" / "python"

    selected = (
        [get_v7_stress_profile(n) for n in args.profiles]
        if args.profiles
        else list(V7_STRESS_PROFILES)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)

    def _is_done(name: str) -> bool:
        pfile = args.output_dir / f"{name}.json"
        return args.resume and pfile.is_file() and pfile.stat().st_size > 10

    runtime_batch = [
        p.name for p in selected
        if (not p.requires_usd_scene_rebuild) and (not _is_done(p.name))
    ]
    usd_batches = [
        p.name for p in selected
        if p.requires_usd_scene_rebuild and (not _is_done(p.name))
    ]

    t0 = time.perf_counter()
    if runtime_batch:
        print(f"[suite] running runtime batch ({len(runtime_batch)} profiles): {runtime_batch}", flush=True)
        _run_batch(
            act_python=act_python,
            isaac_python=isaac_python,
            training_report=args.training_report,
            profile_names=runtime_batch,
            output_dir=args.output_dir,
            episodes_per_mode=int(args.episodes_per_mode),
            threads=int(args.threads),
            batch_tag="runtime",
        )

    for idx, pname in enumerate(usd_batches):
        print(f"[suite] running USD profile ({idx + 1}/{len(usd_batches)}): {pname}", flush=True)
        _run_batch(
            act_python=act_python,
            isaac_python=isaac_python,
            training_report=args.training_report,
            profile_names=[pname],
            output_dir=args.output_dir,
            episodes_per_mode=int(args.episodes_per_mode),
            threads=int(args.threads),
            batch_tag=f"usd_{idx}_{pname}",
        )

    # Aggregate all selected profile reports.
    rows: list[dict[str, Any]] = []
    stress_only_succ = 0
    stress_only_total = 0
    for p in selected:
        pfile = args.output_dir / f"{p.name}.json"
        if not pfile.is_file():
            raise FileNotFoundError(f"Expected profile report missing: {pfile}")
        data = json.loads(pfile.read_text())
        n_ep = int(data["total_episodes"])
        n_ok = sum(1 for e in data["episodes"] if e["succeeded"])
        if p.dimension != "hydraulics":
            stress_only_succ += n_ok
            stress_only_total += n_ep
        rows.append(
            {
                "name": p.name,
                "dimension": p.dimension,
                "zh_label": p.zh_label,
                "passed_episodes": n_ok,
                "total_episodes": n_ep,
                "success_rate": data["overall_success_rate"],
                "volume_equiv_success_rate": data["volume_equiv_success_rate"],
                "adaptive_3mode_success_rate": data["adaptive_3mode_success_rate"],
                "wall_safe_rate": data["overall_wall_safe_rate"],
                "mean_final_mass_kg": data["overall_mean_final_mass_kg"],
                "mean_final_rocks": data["overall_mean_final_rocks"],
                "mean_airborne_rock_steps": data["mean_airborne_rock_steps"],
                "mean_high_flung_rock_steps": data["mean_high_flung_rock_steps"],
                "max_free_rock_speed_m_s": data["max_free_rock_speed_m_s"],
                "max_free_rock_z_m": data["max_free_rock_z_m"],
                "rgb_step0_luma_mean": data["rgb_step0_luma_mean"],
            }
        )

    summary = {
        "schema": "wheel_loader_wide_yard_v7_stress_summary_v1",
        "suite_sha256": v7_stress_suite_sha256(),
        "training_report": str(args.training_report),
        "stress_only_passed": stress_only_succ,
        "stress_only_total": stress_only_total,
        "stress_only_pass_rate": round(stress_only_succ / max(1, stress_only_total), 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "profiles": rows,
    }
    args.summary_output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        f"[suite DONE] stress_only={stress_only_succ}/{stress_only_total} "
        f"({summary['stress_only_pass_rate']*100:.1f}%) wall={summary['wall_seconds']:.1f}s "
        f"-> {args.summary_output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
