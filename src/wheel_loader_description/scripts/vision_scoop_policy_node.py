#!/usr/bin/env python3
"""Standard ROS 2 Humble closed-loop visual scoop policy node (Stage 3C).

Subscribes to deployable onboard topics (`/camera`, `/joint_states`, `/model/wheel_loader/odometry`),
queries the isolated pure-CPU ACT inference server over a local Unix socket, applies hard physical
joint/velocity safety clamps + hydraulic slew-rate limits + stale-sensor watchdogs, and publishes
directly to the four existing ros2_control actuator command topics.
"""

from __future__ import annotations

import json
import time
from typing import Optional

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger

from wheel_loader_description.vision_scoop_policy_core import (
    ActSocketClient,
    ActionSafetyFilter,
    EntryLocalOdometryTracker,
    PolicyCommand,
    PolicySafetyConfig,
    REQUIRED_JOINT_NAMES,
    build_v2_observation_state,
    check_sensor_watchdog,
    decode_ros_image_to_rgb240x320,
)


class VisionScoopPolicyNode(Node):
    """Closed-loop visual local scoop policy node aligned with wheel_loader_controllers.yaml."""

    def __init__(self) -> None:
        super().__init__("vision_scoop_policy_node")

        # Topics & IPC
        self.socket_path = str(
            self.declare_parameter(
                "act_socket_path",
                "/tmp/wheel_loader_two_scoop_act_ros2.sock",
            ).value
        )
        self.socket_timeout_s = float(
            self.declare_parameter("act_socket_timeout_s", 5.0).value
        )
        self.camera_topic = str(self.declare_parameter("camera_topic", "/camera").value)
        self.joint_states_topic = str(
            self.declare_parameter("joint_states_topic", "/joint_states").value
        )
        self.odom_topic = str(
            self.declare_parameter("odom_topic", "/model/wheel_loader/odometry").value
        )
        self.wheel_cmd_topic = str(
            self.declare_parameter(
                "wheel_cmd_topic", "/wheel_velocity_controller/commands"
            ).value
        )
        self.articulation_cmd_topic = str(
            self.declare_parameter(
                "articulation_cmd_topic", "/articulation_velocity_controller/commands"
            ).value
        )
        self.boom_cmd_topic = str(
            self.declare_parameter(
                "boom_cmd_topic", "/boom_position_controller/commands"
            ).value
        )
        self.bucket_cmd_topic = str(
            self.declare_parameter(
                "bucket_cmd_topic", "/bucket_position_controller/commands"
            ).value
        )
        self.status_topic = str(
            self.declare_parameter(
                "status_topic", "/vision_scoop_policy/status"
            ).value
        )
        self.auto_start = bool(self.declare_parameter("auto_start", False).value)
        self.shutdown_server_on_exit = bool(
            self.declare_parameter("shutdown_server_on_exit", False).value
        )

        # Safety & control parameters
        self.safety_cfg = PolicySafetyConfig(
            control_hz=float(self.declare_parameter("control_hz", 30.0).value),
            safe_wheel_vel_range=(
                float(self.declare_parameter("min_wheel_vel_rad_s", -1.05).value),
                float(self.declare_parameter("max_wheel_vel_rad_s", 1.05).value),
            ),
            safe_steering_pos_range=(
                float(self.declare_parameter("min_steering_rad", -0.48).value),
                float(self.declare_parameter("max_steering_rad", 0.48).value),
            ),
            safe_steering_vel_range=(
                float(self.declare_parameter("min_steering_vel_rad_s", -1.50).value),
                float(self.declare_parameter("max_steering_vel_rad_s", 1.50).value),
            ),
            hard_steering_limit_rad=float(
                self.declare_parameter("hard_steering_limit_rad", 0.610865).value
            ),
            steering_kp=float(self.declare_parameter("steering_kp", 3.0).value),
            steering_deadband_rad=float(
                self.declare_parameter("steering_deadband_rad", 0.005).value
            ),
            safe_boom_pos_range=(
                float(self.declare_parameter("min_boom_rad", -0.15).value),
                float(self.declare_parameter("max_boom_rad", 0.65).value),
            ),
            safe_bucket_pos_range=(
                float(self.declare_parameter("min_bucket_rad", -0.98).value),
                float(self.declare_parameter("max_bucket_rad", 0.72).value),
            ),
            max_boom_rate_rad_s=float(
                self.declare_parameter("max_boom_rate_rad_s", 0.60).value
            ),
            max_bucket_rate_rad_s=float(
                self.declare_parameter("max_bucket_rate_rad_s", 0.90).value
            ),
            max_camera_age_s=float(
                self.declare_parameter("max_camera_age_s", 0.50).value
            ),
            max_joint_state_age_s=float(
                self.declare_parameter("max_joint_state_age_s", 0.50).value
            ),
            max_odom_age_s=float(self.declare_parameter("max_odom_age_s", 0.50).value),
            max_episode_duration_s=float(
                self.declare_parameter("max_episode_duration_s", 28.0).value
            ),
            twist_in_body_frame=bool(
                self.declare_parameter("twist_in_body_frame", True).value
            ),
        )

        # Runtime state
        self.client = ActSocketClient(self.socket_path, timeout_s=self.socket_timeout_s)
        self.odom_tracker = EntryLocalOdometryTracker()
        self.safety_filter = ActionSafetyFilter(self.safety_cfg)

        self._enabled = self.auto_start
        self._episode_start_s: Optional[float] = None
        self._last_step_s: Optional[float] = None

        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_camera_s: Optional[float] = None
        self._latest_joint_pos: dict[str, float] = {}
        self._latest_joint_vel: dict[str, float] = {}
        self._latest_joint_s: Optional[float] = None
        self._latest_odom: Optional[Odometry] = None
        self._latest_odom_s: Optional[float] = None

        self._camera_rx_count = 0
        self._joint_rx_count = 0
        self._odom_rx_count = 0
        self._inference_count = 0
        self._safe_stop_count = 0
        self._last_latency_ms = 0.0
        self._last_reason = "idle"
        self._last_connect_attempt_wall_s = 0.0

        # Subscriptions (SensorDataQoS for camera & Gazebo odom, reliable 10 for joint_states)
        sensor_qos = QoSPresetProfiles.SENSOR_DATA.value
        self.create_subscription(Image, self.camera_topic, self._camera_cb, sensor_qos)
        self.create_subscription(JointState, self.joint_states_topic, self._joint_cb, 10)
        self.create_subscription(Odometry, self.odom_topic, self._odom_cb, sensor_qos)

        # Publishers aligned with config/wheel_loader_controllers.yaml
        self.wheel_pub = self.create_publisher(Float64MultiArray, self.wheel_cmd_topic, 10)
        self.articulation_pub = self.create_publisher(
            Float64MultiArray, self.articulation_cmd_topic, 10
        )
        self.boom_pub = self.create_publisher(Float64MultiArray, self.boom_cmd_topic, 10)
        self.bucket_pub = self.create_publisher(Float64MultiArray, self.bucket_cmd_topic, 10)
        self.status_pub = self.create_publisher(String, self.status_topic, 10)

        # Services
        self.create_service(SetBool, "/vision_scoop_policy/set_enabled", self._set_enabled_srv)
        self.create_service(Trigger, "/vision_scoop_policy/reset_episode", self._reset_episode_srv)

        period_s = 1.0 / max(self.safety_cfg.control_hz, 1.0)
        self.timer = self.create_timer(period_s, self._control_tick)

        self.get_logger().info(
            f"VisionScoopPolicyNode started (control={self.safety_cfg.control_hz:.1f}Hz, "
            f"socket={self.socket_path}, auto_start={self.auto_start})"
        )

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _camera_cb(self, msg: Image) -> None:
        try:
            self._latest_rgb = decode_ros_image_to_rgb240x320(
                data=msg.data,
                width=int(msg.width),
                height=int(msg.height),
                encoding=str(msg.encoding),
                step=int(msg.step),
            )
            self._latest_camera_s = self._now_s()
            self._camera_rx_count += 1
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"Failed to decode camera frame: {exc}")

    def _joint_cb(self, msg: JointState) -> None:
        for i, name in enumerate(msg.name):
            if i < len(msg.position):
                self._latest_joint_pos[name] = float(msg.position[i])
            if i < len(msg.velocity):
                self._latest_joint_vel[name] = float(msg.velocity[i])
        if all(name in self._latest_joint_pos for name in REQUIRED_JOINT_NAMES):
            self._latest_joint_s = self._now_s()
            self._joint_rx_count += 1

    def _odom_cb(self, msg: Odometry) -> None:
        self._latest_odom = msg
        self._latest_odom_s = self._now_s()
        self._odom_rx_count += 1

    def _ensure_connected(self) -> bool:
        if self.client.connected:
            return True
        now_wall = time.monotonic()
        if (now_wall - self._last_connect_attempt_wall_s) < 0.5:
            return False
        self._last_connect_attempt_wall_s = now_wall
        try:
            info = self.client.connect()
            self.get_logger().info(
                f"Connected to CPU ACT server: mode={info.get('mode')} "
                f"layout={info.get('state_layout')} device={info.get('device')} "
                f"sha256={str(info.get('checkpoint_sha256', ''))[:12]}"
            )
            return True
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"Waiting for ACT server at {self.socket_path}: {exc}")
            return False

    def _reset_episode_state(self) -> None:
        self.odom_tracker.clear()
        self._episode_start_s = None
        self.safety_filter.reset(
            current_boom_rad=self._latest_joint_pos.get("boom_lift_joint"),
            current_bucket_rad=self._latest_joint_pos.get("bucket_tilt_joint"),
        )
        if self.client.connected:
            try:
                self.client.reset()
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f"ACT reset failed; dropping socket: {exc}")
                self.client.close()

    def _set_enabled_srv(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        want = bool(request.data)
        if want and not self._enabled:
            self._reset_episode_state()
            self._enabled = True
            response.success = True
            response.message = "Vision scoop policy enabled (entry odom & ACT reset)."
        elif not want:
            self._enabled = False
            self._episode_start_s = None
            cmd = self._emit_safe_stop("disabled_by_service")
            response.success = True
            response.message = f"Vision scoop policy disabled; safe-stop published ({cmd.reason})."
        else:
            response.success = True
            response.message = "Vision scoop policy already enabled."
        return response

    def _reset_episode_srv(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self._reset_episode_state()
        response.success = True
        response.message = "Entry-local odometry and ACT chunk buffer reset."
        return response

    def _publish_command(self, cmd: PolicyCommand) -> None:
        wheel_msg = Float64MultiArray()
        wheel_msg.data = list(cmd.wheel_velocities)
        self.wheel_pub.publish(wheel_msg)

        art_msg = Float64MultiArray()
        art_msg.data = [float(cmd.articulation_velocity)]
        self.articulation_pub.publish(art_msg)

        boom_msg = Float64MultiArray()
        boom_msg.data = [float(cmd.boom_position)]
        self.boom_pub.publish(boom_msg)

        bucket_msg = Float64MultiArray()
        bucket_msg.data = [float(cmd.bucket_position)]
        self.bucket_pub.publish(bucket_msg)

    def _emit_safe_stop(self, reason: str) -> PolicyCommand:
        boom_cur = float(self._latest_joint_pos.get("boom_lift_joint", 0.0))
        bucket_cur = float(self._latest_joint_pos.get("bucket_tilt_joint", 0.0))
        cmd = self.safety_filter.safe_stop(
            current_boom_rad=boom_cur,
            current_bucket_rad=bucket_cur,
            reason=reason,
        )
        self._publish_command(cmd)
        self._safe_stop_count += 1
        self._last_reason = reason
        self._publish_status(cmd)
        return cmd

    def _publish_status(self, cmd: Optional[PolicyCommand]) -> None:
        payload = {
            "enabled": self._enabled,
            "connected": self.client.connected,
            "reason": self._last_reason,
            "inference_count": self._inference_count,
            "safe_stop_count": self._safe_stop_count,
            "last_latency_ms": round(self._last_latency_ms, 3),
            "rx_counts": {
                "camera": self._camera_rx_count,
                "joint_states": self._joint_rx_count,
                "odometry": self._odom_rx_count,
            },
            "local_odom": {
                "latched": self.odom_tracker.is_latched,
                "dx_m": round(self.odom_tracker.last_dx_m, 4),
                "dy_m": round(self.odom_tracker.last_dy_m, 4),
                "max_dx_m": round(self.odom_tracker.max_dx_m, 4),
            },
            "command": None
            if cmd is None
            else {
                "wheel_velocities": [round(v, 4) for v in cmd.wheel_velocities],
                "articulation_velocity": round(cmd.articulation_velocity, 4),
                "boom_position": round(cmd.boom_position, 4),
                "bucket_position": round(cmd.bucket_position, 4),
                "safe_stop": cmd.safe_stop,
                "clamped": cmd.clamped,
            },
            "server": {
                "mode": self.client.server_info.get("mode"),
                "device": self.client.server_info.get("device"),
                "state_layout": self.client.server_info.get("state_layout"),
                "checkpoint_sha256": self.client.server_info.get("checkpoint_sha256"),
            },
        }
        msg = String()
        msg.data = json.dumps(payload, allow_nan=False)
        self.status_pub.publish(msg)

    def _control_tick(self) -> None:
        now_s = self._now_s()
        dt_s = (
            1.0 / max(self.safety_cfg.control_hz, 1.0)
            if self._last_step_s is None
            else max(now_s - self._last_step_s, 1.0 / max(self.safety_cfg.control_hz, 1.0))
        )
        self._last_step_s = now_s

        if not self._enabled:
            self._last_reason = "disabled"
            self._publish_status(None)
            return

        ok, reason = check_sensor_watchdog(
            now_s=now_s,
            camera_stamp_s=self._latest_camera_s,
            joint_state_stamp_s=self._latest_joint_s,
            odom_stamp_s=self._latest_odom_s,
            episode_start_s=self._episode_start_s,
            config=self.safety_cfg,
        )
        if not ok:
            if reason == "episode_budget_reached":
                self._enabled = False
            self._emit_safe_stop(reason)
            return

        if not self._ensure_connected():
            self._emit_safe_stop("act_server_disconnected")
            return

        assert self._latest_odom is not None and self._latest_rgb is not None
        if self._episode_start_s is None:
            self._episode_start_s = now_s
            self.odom_tracker.clear()
            self.safety_filter.reset(
                current_boom_rad=self._latest_joint_pos["boom_lift_joint"],
                current_bucket_rad=self._latest_joint_pos["bucket_tilt_joint"],
            )
            try:
                self.client.reset()
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f"ACT reset on episode start failed: {exc}")
                self.client.close()
                self._emit_safe_stop("act_reset_error")
                return

        pose = self._latest_odom.pose.pose
        twist = self._latest_odom.twist.twist
        try:
            state_23 = build_v2_observation_state(
                odom_pos_xyz=(pose.position.x, pose.position.y, pose.position.z),
                odom_quat_xyzw=(
                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w,
                ),
                odom_lin_vel_xyz=(twist.linear.x, twist.linear.y, twist.linear.z),
                odom_ang_vel_xyz=(twist.angular.x, twist.angular.y, twist.angular.z),
                joint_positions=self._latest_joint_pos,
                joint_velocities=self._latest_joint_vel,
                odom_tracker=self.odom_tracker,
                config=self.safety_cfg,
            )
            t0 = time.perf_counter()
            raw_action = self.client.act(state_23, self._latest_rgb)
            self._last_latency_ms = (time.perf_counter() - t0) * 1000.0
            self._inference_count += 1
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"Inference step failed; commanding safe stop: {exc}")
            self.client.close()
            self._emit_safe_stop("inference_error")
            return

        cmd = self.safety_filter.map_action(
            raw_action,
            current_articulation_rad=self._latest_joint_pos["articulation_joint"],
            current_boom_rad=self._latest_joint_pos["boom_lift_joint"],
            current_bucket_rad=self._latest_joint_pos["bucket_tilt_joint"],
            dt_s=dt_s,
        )
        self._publish_command(cmd)
        self._last_reason = cmd.reason
        self._publish_status(cmd)

    def destroy_node(self) -> bool:
        try:
            if self.shutdown_server_on_exit and self.client.connected:
                self.client.shutdown()
            else:
                self.client.close()
        except Exception:  # noqa: BLE001
            self.client.close()
        return super().destroy_node()


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node = VisionScoopPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
