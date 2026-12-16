#!/usr/bin/env python3
"""Reproducible headless Ignition Gazebo + ROS 2 Humble closed-loop smoke verification (Stage 3C).

Verifies end-to-end real-time visual closed loop on CPU without privileged information:
  1. Launches headless Ignition Gazebo (`wheel_loader_gazebo_headless.launch.py`)
  2. Launches the isolated pure-CPU ACT inference server (`serve_two_scoop_act.py`)
  3. Launches `vision_scoop_policy_node.py` with `use_sim_time:=true`
  4. Waits for live `/camera`, `/joint_states`, and `/model/wheel_loader/odometry`
  5. Enables closed-loop policy via `/vision_scoop_policy/set_enabled (True)`
  6. Records live status, actuator commands, joint & odometry response for `--run-sim-s`
  7. Disables policy via `/vision_scoop_policy/set_enabled (False)` and verifies safe-stop
  8. Writes a structured verification JSON report and tears down all child processes cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool


class ClosedLoopObserver(Node):
    """Subscribes to live Gazebo sensors, policy status, and controller commands."""

    def __init__(self) -> None:
        super().__init__("stage3c_closed_loop_observer")
        sensor_qos = QoSPresetProfiles.SENSOR_DATA.value

        self.statuses: list[dict[str, Any]] = []
        self.wheel_cmds: list[list[float]] = []
        self.art_cmds: list[list[float]] = []
        self.boom_cmds: list[list[float]] = []
        self.bucket_cmds: list[list[float]] = []
        self.joint_history: list[dict[str, float]] = []
        self.odom_xy: list[tuple[float, float]] = []

        self.create_subscription(String, "/vision_scoop_policy/status", self._status_cb, 10)
        self.create_subscription(
            Float64MultiArray, "/wheel_velocity_controller/commands", self._wheel_cb, 10
        )
        self.create_subscription(
            Float64MultiArray, "/articulation_velocity_controller/commands", self._art_cb, 10
        )
        self.create_subscription(
            Float64MultiArray, "/boom_position_controller/commands", self._boom_cb, 10
        )
        self.create_subscription(
            Float64MultiArray, "/bucket_position_controller/commands", self._bucket_cb, 10
        )
        self.create_subscription(JointState, "/joint_states", self._joint_cb, 10)
        self.create_subscription(
            Odometry, "/model/wheel_loader/odometry", self._odom_cb, sensor_qos
        )
        self.enable_cli = self.create_client(SetBool, "/vision_scoop_policy/set_enabled")

    def _status_cb(self, msg: String) -> None:
        try:
            self.statuses.append(json.loads(msg.data))
        except json.JSONDecodeError:
            pass

    def _wheel_cb(self, msg: Float64MultiArray) -> None:
        self.wheel_cmds.append([float(v) for v in msg.data])

    def _art_cb(self, msg: Float64MultiArray) -> None:
        self.art_cmds.append([float(v) for v in msg.data])

    def _boom_cb(self, msg: Float64MultiArray) -> None:
        self.boom_cmds.append([float(v) for v in msg.data])

    def _bucket_cb(self, msg: Float64MultiArray) -> None:
        self.bucket_cmds.append([float(v) for v in msg.data])

    def _joint_cb(self, msg: JointState) -> None:
        snap = {}
        for i, name in enumerate(msg.name):
            if i < len(msg.position):
                snap[name] = float(msg.position[i])
        if "boom_lift_joint" in snap and "bucket_tilt_joint" in snap:
            self.joint_history.append(snap)

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.odom_xy.append((float(p.x), float(p.y)))

    def spin_until(self, predicate, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if predicate():
                return True
        return False

    def set_enabled(self, flag: bool, timeout_s: float = 10.0) -> tuple[bool, str]:
        if not self.enable_cli.wait_for_service(timeout_sec=timeout_s):
            return False, "service_unavailable"
        req = SetBool.Request()
        req.data = bool(flag)
        fut = self.enable_cli.call_async(req)
        ok = self.spin_until(fut.done, timeout_s=timeout_s)
        if not ok or fut.result() is None:
            return False, "service_timeout"
        res = fut.result()
        return bool(res.success), str(res.message)


def _terminate_process_group(proc: subprocess.Popen | None, name: str) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        proc.wait(timeout=8.0)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5.0)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
    print(f"[verify] stopped {name}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--act-python", type=Path, required=True)
    parser.add_argument("--server-script", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--socket",
        type=Path,
        default=Path("/tmp/wheel_loader_two_scoop_act_ros2_verify.sock"),
    )
    parser.add_argument(
        "--server-report",
        type=Path,
        default=Path("/tmp/wheel_loader_two_scoop_act_ros2_server_verify.json"),
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--run-wall-s", type=float, default=6.0)
    parser.add_argument("--startup-timeout-s", type=float, default=45.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.socket.unlink(missing_ok=True)
    args.server_report.unlink(missing_ok=True)

    env = os.environ.copy()
    fastdds_cfg = (
        Path(__file__).resolve().parents[1] / "config" / "fastdds_no_shm.xml"
    )
    if fastdds_cfg.exists() and "FASTRTPS_DEFAULT_PROFILES_FILE" not in env:
        env["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(fastdds_cfg)

    gazebo_proc: subprocess.Popen | None = None
    server_proc: subprocess.Popen | None = None
    policy_proc: subprocess.Popen | None = None

    rclpy.init()
    observer = ClosedLoopObserver()
    try:
        # 1. Start pure-CPU ACT inference server
        server_proc = subprocess.Popen(
            [
                str(args.act_python),
                str(args.server_script),
                "--training-report",
                str(args.training_report),
                "--socket",
                str(args.socket),
                "--report",
                str(args.server_report),
                "--threads",
                str(args.threads),
                "--accept-timeout-s",
                "120",
            ],
            env=env,
            preexec_fn=os.setsid,
        )
        t_wait = time.monotonic()
        while not args.socket.exists():
            if server_proc.poll() is not None:
                raise RuntimeError("Pure-CPU ACT server exited before creating socket.")
            if time.monotonic() - t_wait > 30.0:
                raise TimeoutError("Timed out waiting for CPU ACT socket.")
            time.sleep(0.1)
        print(f"[verify] CPU ACT server socket ready: {args.socket}", flush=True)

        # 2. Start headless Ignition Gazebo (construction_site.sdf includes Sensors/ogre2 plugin for /camera)
        gazebo_proc = subprocess.Popen(
            [
                "ros2",
                "launch",
                "wheel_loader_description",
                "wheel_loader_gazebo.launch.py",
                "gui:=false",
            ],
            env=env,
            preexec_fn=os.setsid,
        )

        # 3. Start ROS 2 vision scoop policy node (auto_start=false, shutdown_server_on_exit=true)
        policy_proc = subprocess.Popen(
            [
                "ros2",
                "run",
                "wheel_loader_description",
                "vision_scoop_policy_node.py",
                "--ros-args",
                "-p",
                "use_sim_time:=true",
                "-p",
                "auto_start:=false",
                "-p",
                "shutdown_server_on_exit:=true",
                "-p",
                f"act_socket_path:={args.socket}",
            ],
            env=env,
            preexec_fn=os.setsid,
        )

        # 4. Wait until live camera, joint_states, and odometry are all flowing into policy node
        ready = observer.spin_until(
            lambda: bool(observer.statuses)
            and observer.statuses[-1]["rx_counts"]["camera"] >= 3
            and observer.statuses[-1]["rx_counts"]["joint_states"] >= 3
            and observer.statuses[-1]["rx_counts"]["odometry"] >= 3
            and len(observer.joint_history) >= 3
            and len(observer.odom_xy) >= 3,
            timeout_s=args.startup_timeout_s,
        )
        if not ready:
            last = observer.statuses[-1] if observer.statuses else None
            raise RuntimeError(f"Sensors failed to come online within timeout. last_status={last}")

        # Wait until all four ros2_control actuator controllers are active and subscribed
        cmd_topics = (
            "/wheel_velocity_controller/commands",
            "/articulation_velocity_controller/commands",
            "/boom_position_controller/commands",
            "/bucket_position_controller/commands",
        )
        controllers_ready = observer.spin_until(
            lambda: all(observer.count_subscribers(topic) >= 2 for topic in cmd_topics),
            timeout_s=args.startup_timeout_s,
        )
        if not controllers_ready:
            sub_counts = {t: observer.count_subscribers(t) for t in cmd_topics}
            raise RuntimeError(f"ros2_control controllers did not activate in time: {sub_counts}")
        print(
            f"[verify] all 4 ros2_control controllers active: "
            f"{ {t: observer.count_subscribers(t) for t in cmd_topics} }",
            flush=True,
        )

        start_joint = dict(observer.joint_history[-1])
        start_odom = observer.odom_xy[-1]
        start_wheel_count = len(observer.wheel_cmds)

        # 5. Enable active closed-loop visual inference
        en_ok, en_msg = observer.set_enabled(True)
        if not en_ok:
            raise RuntimeError(f"Failed to enable vision policy: {en_msg}")
        print(f"[verify] enabled policy: {en_msg}", flush=True)

        # 6. Spin during active closed-loop execution
        active_statuses: list[dict[str, Any]] = []
        run_deadline = time.monotonic() + float(args.run_wall_s)
        prev_len = len(observer.statuses)
        while time.monotonic() < run_deadline:
            rclpy.spin_once(observer, timeout_sec=0.05)
            if len(observer.statuses) > prev_len:
                for st in observer.statuses[prev_len:]:
                    if st.get("reason") == "active":
                        active_statuses.append(st)
                prev_len = len(observer.statuses)

        # 7. Disable policy and verify immediate safe-stop command
        dis_ok, dis_msg = observer.set_enabled(False)
        if not dis_ok:
            raise RuntimeError(f"Failed to disable vision policy: {dis_msg}")
        stop_seen = observer.spin_until(
            lambda: bool(observer.statuses)
            and observer.statuses[-1].get("command") is not None
            and observer.statuses[-1]["command"]["safe_stop"] is True
            and observer.statuses[-1]["command"]["wheel_velocities"] == [0.0, 0.0, 0.0, 0.0]
            and observer.statuses[-1]["command"]["articulation_velocity"] == 0.0,
            timeout_s=5.0,
        )
        print(f"[verify] disabled policy: {dis_msg} safe_stop_verified={stop_seen}", flush=True)

        end_joint = dict(observer.joint_history[-1])
        end_odom = observer.odom_xy[-1]

        # Shut down policy node first so it sends clean IPC shutdown to CPU server
        _terminate_process_group(policy_proc, "vision_scoop_policy_node")
        policy_proc = None
        if server_proc is not None:
            try:
                server_proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                _terminate_process_group(server_proc, "serve_two_scoop_act")
            server_proc = None

        server_report_data = (
            json.loads(args.server_report.read_text()) if args.server_report.exists() else None
        )

        # Compute quantitative closed-loop metrics
        active_wheels = observer.wheel_cmds[start_wheel_count:]
        latencies = [float(st["last_latency_ms"]) for st in active_statuses if st.get("last_latency_ms", 0) > 0]
        max_abs_wheel_cmd = max((abs(v) for row in active_wheels for v in row), default=0.0)
        max_abs_art_cmd = max((abs(v) for row in observer.art_cmds for v in row), default=0.0)
        boom_vals = [row[0] for row in observer.boom_cmds if row]
        bucket_vals = [row[0] for row in observer.bucket_cmds if row]

        odom_disp_m = float(np.hypot(end_odom[0] - start_odom[0], end_odom[1] - start_odom[1]))
        boom_delta_rad = abs(end_joint["boom_lift_joint"] - start_joint["boom_lift_joint"])
        bucket_delta_rad = abs(end_joint["bucket_tilt_joint"] - start_joint["bucket_tilt_joint"])
        wheel_pos_delta_rad = max(
            abs(end_joint.get(k, 0.0) - start_joint.get(k, 0.0))
            for k in (
                "front_left_wheel_joint",
                "front_right_wheel_joint",
                "rear_left_wheel_joint",
                "rear_right_wheel_joint",
            )
        )

        bounds_ok = (
            max_abs_wheel_cmd <= 1.05 + 1e-6
            and max_abs_art_cmd <= 1.50 + 1e-6
            and (not boom_vals or (min(boom_vals) >= -0.15 - 1e-6 and max(boom_vals) <= 0.65 + 1e-6))
            and (not bucket_vals or (min(bucket_vals) >= -0.98 - 1e-6 and max(bucket_vals) <= 0.72 + 1e-6))
        )
        physical_motion_ok = (
            odom_disp_m > 0.01
            or wheel_pos_delta_rad > 0.05
            or boom_delta_rad > 0.01
            or bucket_delta_rad > 0.01
        )
        passed = bool(
            len(active_statuses) >= 20
            and bounds_ok
            and stop_seen
            and physical_motion_ok
            and server_report_data is not None
            and server_report_data.get("device") == "cpu"
            and server_report_data.get("privileged_features_received") is False
            and int(server_report_data.get("requests", 0)) >= 20
        )

        report = {
            "schema": "wheel_loader_stage3c_ros2_gazebo_verify_v1",
            "passed": passed,
            "training_report": str(args.training_report),
            "active_control_steps": len(active_statuses),
            "commands_published": {
                "wheel": len(active_wheels),
                "articulation": len(observer.art_cmds),
                "boom": len(observer.boom_cmds),
                "bucket": len(observer.bucket_cmds),
            },
            "safety_bounds_verified": bounds_ok,
            "safe_stop_verified": stop_seen,
            "physical_gazebo_response_verified": physical_motion_ok,
            "command_extrema": {
                "max_abs_wheel_rad_s": round(max_abs_wheel_cmd, 4),
                "max_abs_articulation_rad_s": round(max_abs_art_cmd, 4),
                "boom_range_rad": [round(min(boom_vals), 4), round(max(boom_vals), 4)]
                if boom_vals
                else None,
                "bucket_range_rad": [round(min(bucket_vals), 4), round(max(bucket_vals), 4)]
                if bucket_vals
                else None,
            },
            "gazebo_physical_delta": {
                "odom_displacement_m": round(odom_disp_m, 4),
                "max_wheel_joint_delta_rad": round(wheel_pos_delta_rad, 4),
                "boom_joint_delta_rad": round(boom_delta_rad, 4),
                "bucket_joint_delta_rad": round(bucket_delta_rad, 4),
            },
            "ros2_end_to_end_latency_ms": {
                "median": round(float(np.median(latencies)), 3) if latencies else None,
                "p95": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
            },
            "cpu_server_report": server_report_data,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        if not passed:
            sys.exit(1)
    finally:
        observer.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        _terminate_process_group(policy_proc, "vision_scoop_policy_node")
        _terminate_process_group(server_proc, "serve_two_scoop_act")
        _terminate_process_group(gazebo_proc, "gazebo_headless")
        args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
