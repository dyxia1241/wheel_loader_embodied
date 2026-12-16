"""Offline unit tests for Stage 3C ROS 2 visual scoop policy state, safety, and IPC."""

from __future__ import annotations

import math
from pathlib import Path
import socket
import sys
import threading

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ROS_PKG_ROOT = REPO_ROOT / "src" / "wheel_loader_description"
ISAACLAB_ROOT = REPO_ROOT / "isaaclab"
for path in (str(ROS_PKG_ROOT), str(ISAACLAB_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from lerobot_bridge.act_ipc import receive_message, send_message
from two_scoop_act import EntryLocalOdometryTracker as IsaacOdomTracker
from wheel_loader_description.vision_scoop_policy_core import (
    ACTION_DIM,
    ActSocketClient,
    ActionSafetyFilter,
    EntryLocalOdometryTracker,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PolicySafetyConfig,
    STATE_DIM,
    build_v2_observation_state,
    check_sensor_watchdog,
    decode_ros_image_to_rgb240x320,
)


def _sample_joints(
    art: float = 0.0,
    boom: float = -0.10,
    bucket: float = 0.40,
    wheel_vel: float = 0.60,
) -> tuple[dict[str, float], dict[str, float]]:
    pos = {
        "front_left_wheel_joint": 0.0,
        "front_right_wheel_joint": 0.0,
        "rear_left_wheel_joint": 0.0,
        "rear_right_wheel_joint": 0.0,
        "articulation_joint": art,
        "boom_lift_joint": boom,
        "bucket_tilt_joint": bucket,
    }
    vel = {
        "rear_left_wheel_joint": wheel_vel * 1.0,
        "rear_right_wheel_joint": wheel_vel * 1.1,
        "front_left_wheel_joint": wheel_vel * 1.2,
        "front_right_wheel_joint": wheel_vel * 1.3,
        "articulation_joint": 0.05,
        "boom_lift_joint": 0.03,
        "bucket_tilt_joint": -0.04,
    }
    return pos, vel


def test_v2_observation_state_matches_isaac_lab_contract_and_body_twist_rotation() -> None:
    cfg = PolicySafetyConfig()
    ros_tracker = EntryLocalOdometryTracker()
    isaac_tracker = IsaacOdomTracker()

    yaw = math.radians(90.0)
    quat = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
    pos, vel = _sample_joints(art=0.1222, boom=0.24, bucket=0.13, wheel_vel=1.2)

    # Body forward velocity (1.0, 0, 0) at yaw=90 deg -> world velocity (0, 1.0, 0).
    s0 = build_v2_observation_state(
        odom_pos_xyz=(2.0, 3.0, 0.8),
        odom_quat_xyzw=quat,
        odom_lin_vel_xyz=(1.0, 0.0, 0.0),
        odom_ang_vel_xyz=(0.0, 0.0, 0.3),
        joint_positions=pos,
        joint_velocities=vel,
        odom_tracker=ros_tracker,
        config=cfg,
    )
    assert s0.shape == (STATE_DIM,)
    assert s0.dtype == np.float32
    np.testing.assert_allclose(s0[0:3], [0.0, 0.2, 0.0], atol=1e-5)
    np.testing.assert_allclose(s0[3:6], [0.0, 0.0, 0.1], atol=1e-5)
    np.testing.assert_allclose(s0[6:9], [0.0, 1.0, 0.0], atol=1e-5)
    # state[9:13] matches Isaac Lab USD order: (rear_left, rear_right, front_left, front_right)
    np.testing.assert_allclose(s0[9:13], [0.1, 0.11, 0.12, 0.13], atol=1e-5)
    # Articulation normalizes with +-0.611 rad (matching Isaac Lab), boom [-0.17, 0.65], bucket [-1.04, 1.30].
    assert s0[13] == pytest.approx(0.2, abs=1e-4)
    assert s0[14] == pytest.approx(0.0, abs=1e-4)
    assert s0[15] == pytest.approx(0.0, abs=1e-4)
    np.testing.assert_allclose(s0[16:19], [0.05, 0.1, -0.1], atol=1e-5)
    np.testing.assert_allclose(s0[19:23], [0.0, 0.0, 0.0, 0.0], atol=1e-6)

    # Verify exact parity with Isaac Lab's EntryLocalOdometryTracker after forward + lateral + reverse motion.
    isaac_raw0 = np.zeros((STATE_DIM,), dtype=np.float32)
    isaac_raw0[:19] = s0[:19]
    isaac_s0 = isaac_tracker.build_v2_state(isaac_raw0, (2.0, 3.0))
    np.testing.assert_allclose(s0, isaac_s0, atol=1e-6)

    yaw2 = math.radians(105.0)
    quat2 = (0.0, 0.0, math.sin(yaw2 / 2.0), math.cos(yaw2 / 2.0))
    s1 = build_v2_observation_state(
        odom_pos_xyz=(1.5, 5.0, 0.8),  # +2.0 m along entry +Y, +0.5 m left (-X)
        odom_quat_xyzw=quat2,
        odom_lin_vel_xyz=(0.5, 0.0, 0.0),
        odom_ang_vel_xyz=(0.0, 0.0, 0.0),
        joint_positions=pos,
        joint_velocities=vel,
        odom_tracker=ros_tracker,
        config=cfg,
    )
    isaac_raw1 = np.zeros((STATE_DIM,), dtype=np.float32)
    isaac_raw1[:19] = s1[:19]
    isaac_s1 = isaac_tracker.build_v2_state(isaac_raw1, (1.5, 5.0))
    np.testing.assert_allclose(s1, isaac_s1, atol=1e-6)
    assert s1[19] == pytest.approx(2.0 / 4.0, abs=1e-5)
    assert s1[20] == pytest.approx(0.5, abs=1e-5)
    assert s1[21] == pytest.approx(math.sin(math.radians(15.0)), abs=1e-5)
    assert s1[22] == pytest.approx(2.0 / 4.0, abs=1e-5)


def test_decode_ros_image_handles_encodings_padding_and_resize() -> None:
    h, w = 480, 640
    rgb_src = np.zeros((h, w, 3), dtype=np.uint8)
    rgb_src[:, :, 0] = 200
    rgb_src[:, :, 1] = 100
    rgb_src[:, :, 2] = 50

    out_rgb = decode_ros_image_to_rgb240x320(
        data=rgb_src.tobytes(), width=w, height=h, encoding="rgb8"
    )
    assert out_rgb.shape == (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    assert out_rgb.dtype == np.uint8
    np.testing.assert_array_equal(out_rgb[10, 10], [200, 100, 50])

    # BGR8 with 8 bytes of row padding
    bgr_src = rgb_src[:, :, ::-1]
    padded = np.concatenate(
        [bgr_src.reshape(h, w * 3), np.full((h, 8), 99, dtype=np.uint8)], axis=1
    )
    out_bgr = decode_ros_image_to_rgb240x320(
        data=padded.tobytes(), width=w, height=h, encoding="bgr8", step=w * 3 + 8
    )
    assert out_bgr.shape == (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    np.testing.assert_array_equal(out_bgr[120, 160], [200, 100, 50])

    bgra = np.concatenate([bgr_src, np.full((h, w, 1), 255, dtype=np.uint8)], axis=2)
    out_bgra = decode_ros_image_to_rgb240x320(
        data=bgra.tobytes(), width=w, height=h, encoding="bgra8"
    )
    np.testing.assert_array_equal(out_bgra[50, 50], [200, 100, 50])

    with pytest.raises(ValueError, match="Unsupported ROS image encoding"):
        decode_ros_image_to_rgb240x320(data=b"\x00" * 16, width=2, height=2, encoding="mono8")


def test_action_safety_filter_clamps_slew_rates_and_rejects_non_finite() -> None:
    cfg = PolicySafetyConfig()
    filt = ActionSafetyFilter(cfg)
    filt.reset(current_boom_rad=0.0, current_bucket_rad=0.0)

    # Full forward + right turn + extreme boom/bucket -> clamped inside safe bounds + slew-limited.
    cmd = filt.map_action(
        [1.5, 0.5, 1.0, 1.0],
        current_articulation_rad=0.0,
        current_boom_rad=0.0,
        current_bucket_rad=0.0,
        dt_s=0.1,
    )
    assert not cmd.safe_stop
    assert cmd.clamped
    # Differential drive: turn=+0.5 -> left=1.05*(1-0.175), right=min(1.05, 1.05*1.175)
    assert cmd.wheel_velocities[0] == pytest.approx(1.05 * (1.0 - 0.35 * 0.5), abs=1e-5)
    assert cmd.wheel_velocities[1] == pytest.approx(1.05, abs=1e-5)
    assert cmd.wheel_velocities[2] == cmd.wheel_velocities[0]
    assert cmd.wheel_velocities[3] == cmd.wheel_velocities[1]
    assert cmd.articulation_velocity == pytest.approx(3.0 * 0.24, abs=1e-5)
    # Slew rate limited to 0.60*0.1=0.06 rad and 0.90*0.1=0.09 rad
    assert cmd.boom_position == pytest.approx(0.06, abs=1e-5)
    assert cmd.bucket_position == pytest.approx(0.09, abs=1e-5)

    # Hard articulation limit stop: at +0.62 rad requesting positive velocity must be zeroed.
    cmd_lim = filt.map_action(
        [0.0, 1.0, 0.0, 0.0],
        current_articulation_rad=0.62,
        current_boom_rad=0.06,
        current_bucket_rad=0.09,
        dt_s=0.1,
    )
    assert cmd_lim.articulation_velocity <= 0.0

    # Non-finite action triggers immediate safe stop holding last boom/bucket position.
    cmd_nan = filt.map_action(
        [float("nan"), 0.0, 0.0, 0.0],
        current_articulation_rad=0.0,
        current_boom_rad=0.06,
        current_bucket_rad=0.09,
        dt_s=0.1,
    )
    assert cmd_nan.safe_stop
    assert cmd_nan.wheel_velocities == (0.0, 0.0, 0.0, 0.0)
    assert cmd_nan.articulation_velocity == 0.0
    assert cmd_nan.boom_position == pytest.approx(cmd_lim.boom_position, abs=1e-6)
    assert cmd_nan.bucket_position == pytest.approx(cmd_lim.bucket_position, abs=1e-6)


def test_sensor_watchdog_catches_missing_stale_and_episode_budget() -> None:
    cfg = PolicySafetyConfig(
        max_camera_age_s=0.5,
        max_joint_state_age_s=0.5,
        max_odom_age_s=0.5,
        max_episode_duration_s=28.0,
    )
    assert check_sensor_watchdog(
        now_s=10.0,
        camera_stamp_s=None,
        joint_state_stamp_s=9.9,
        odom_stamp_s=9.9,
        episode_start_s=None,
        config=cfg,
    ) == (False, "waiting_for_camera")
    assert check_sensor_watchdog(
        now_s=10.0,
        camera_stamp_s=9.2,
        joint_state_stamp_s=9.9,
        odom_stamp_s=9.9,
        episode_start_s=9.0,
        config=cfg,
    ) == (False, "stale_camera")
    assert check_sensor_watchdog(
        now_s=38.0,
        camera_stamp_s=37.9,
        joint_state_stamp_s=37.9,
        odom_stamp_s=37.9,
        episode_start_s=10.0,
        config=cfg,
    ) == (False, "episode_budget_reached")
    assert check_sensor_watchdog(
        now_s=15.0,
        camera_stamp_s=14.9,
        joint_state_stamp_s=14.9,
        odom_stamp_s=14.9,
        episode_start_s=10.0,
        config=cfg,
    ) == (True, "ok")


def test_act_socket_client_roundtrip_matches_serve_two_scoop_act_protocol() -> None:
    sock_path = Path("/tmp/wheel_loader_two_scoop_act_unit_test.sock")
    sock_path.unlink(missing_ok=True)
    received_commands: list[str] = []

    def _mock_server() -> None:
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(str(sock_path))
            srv.listen(1)
            srv.settimeout(5.0)
            conn, _ = srv.accept()
            with conn:
                while True:
                    msg = receive_message(conn)
                    cmd = msg["command"]
                    received_commands.append(cmd)
                    if cmd == "hello":
                        send_message(
                            conn,
                            {
                                "status": "ok",
                                "mode": "rgb_and_robot_state",
                                "state_layout": "proprio19_entry_odom4",
                                "state_dim": STATE_DIM,
                                "action_dim": ACTION_DIM,
                                "device": "cpu",
                                "checkpoint_sha256": "deadbeef",
                            },
                        )
                    elif cmd == "reset":
                        send_message(conn, {"status": "ok"})
                    elif cmd == "act":
                        assert set(msg) == {"command", "state", "rgb"}
                        assert msg["state"].shape == (STATE_DIM,)
                        assert msg["rgb"].shape == (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
                        send_message(
                            conn,
                            {
                                "status": "ok",
                                "action": np.array([0.25, -0.1, -0.5, 0.1], dtype=np.float32),
                            },
                        )
                    elif cmd == "shutdown":
                        send_message(conn, {"status": "ok"})
                        break
        finally:
            srv.close()

    thread = threading.Thread(target=_mock_server, daemon=True)
    thread.start()
    try:
        client = ActSocketClient(str(sock_path), timeout_s=5.0)
        # Wait briefly for socket bind
        for _ in range(50):
            if sock_path.exists():
                break
            threading.Event().wait(0.02)
        info = client.connect()
        assert info["device"] == "cpu"
        client.reset()
        action = client.act(
            np.zeros((STATE_DIM,), dtype=np.float32),
            np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8),
        )
        np.testing.assert_allclose(action, [0.25, -0.1, -0.5, 0.1], atol=1e-6)
        client.shutdown()
        thread.join(timeout=5.0)
        assert received_commands == ["hello", "reset", "act", "shutdown"]
    finally:
        sock_path.unlink(missing_ok=True)
