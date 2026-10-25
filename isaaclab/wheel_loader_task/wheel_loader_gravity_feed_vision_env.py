"""RGB observation wrapper for the V2 gravity-fed task."""

from __future__ import annotations

import torch

from .wheel_loader_gravity_feed_env import WheelLoaderGravityFeedEnv
from .wheel_loader_gravity_feed_vision_env_cfg import (
    WheelLoaderGravityFeedVisionEnvCfg,
)


class WheelLoaderGravityFeedVisionEnv(WheelLoaderGravityFeedEnv):
    cfg: WheelLoaderGravityFeedVisionEnvCfg

    def __init__(
        self,
        cfg: WheelLoaderGravityFeedVisionEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        super().__init__(cfg, render_mode, **kwargs)
        self.policy_camera = self.scene["policy_camera"]
        self._last_camera_frame = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self._camera_timestamp_s = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )

    def _get_observations(self) -> dict[str, dict[str, torch.Tensor]]:
        diagnostic_state = self._get_state_observation()
        # Indices 3:22 are robot-only signals: base linear/angular velocity,
        # forward direction, four wheel velocities, and steering/boom/bucket
        # position and velocity.  Object truth, absolute position, time, and
        # previous actions stay out of the V2 actor input.
        state = diagnostic_state[:, 3:22]
        if state.shape[-1] != self.cfg.actor_proprio_dim:
            raise RuntimeError(
                f"Unexpected V2 proprioception width: {state.shape[-1]}."
            )
        camera_data = self.policy_camera.data
        if camera_data.output is None or "rgb" not in camera_data.output:
            raise RuntimeError("V2 policy camera did not produce an RGB buffer.")
        rgb = camera_data.output["rgb"].torch
        expected_shape = (
            self.num_envs,
            self.cfg.scene.policy_camera.height,
            self.cfg.scene.policy_camera.width,
            3,
        )
        if tuple(rgb.shape) != expected_shape or rgb.dtype != torch.uint8:
            raise RuntimeError(
                f"Unexpected V2 RGB buffer: shape={tuple(rgb.shape)} dtype={rgb.dtype}."
            )

        frame = self.policy_camera.frame.torch.to(dtype=torch.long)
        sample_time_s = torch.full(
            (self.num_envs,),
            float(self.common_step_counter) * self.step_dt,
            dtype=torch.float32,
            device=self.device,
        )
        new_frame = frame != self._last_camera_frame
        self._camera_timestamp_s[:] = torch.where(
            new_frame, sample_time_s, self._camera_timestamp_s
        )
        self._last_camera_frame[:] = frame
        self.extras["sensor_metadata"] = {
            "policy_camera": {
                "frame": frame.clone(),
                "timestamp_s": self._camera_timestamp_s.clone(),
                "intrinsic_matrix": camera_data.intrinsic_matrices.torch.clone(),
                "position_w": camera_data.pos_w.torch.clone(),
                "quaternion_xyzw_w": camera_data.quat_w_world.torch.clone(),
            }
        }
        return {"policy": {"state": state, "rgb": rgb}}


__all__ = ["WheelLoaderGravityFeedVisionEnv"]
