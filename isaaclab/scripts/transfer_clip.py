"""Stream one fixed-camera transfer clip without storing frames on the GPU."""

from pathlib import Path

import imageio_ffmpeg
import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg


SIZE = (960, 540)
PLAYBACK_FPS = 15


def camera_cfg():
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/FirstTransferCamera",
        width=SIZE[0], height=SIZE[1], update_period=0.0, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=26.0, horizontal_aperture=24.0),
    )


class FirstTransferClip:
    def __init__(self, task, path):
        self.task = task
        self.path = Path(path).resolve()
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.staging = self.path.with_name(f".{self.path.stem}.partial.mp4")
        self.camera = task.scene["first_transfer_camera"]
        self.camera.set_world_poses_from_view(
            eyes=task.actions.new_tensor([[19.0, -18.5, 16.5]]),
            targets=task.actions.new_tensor([[4.2, -3.0, .55]]),
        )
        self.stride = max(1, round(1.0 / (7.5 * task.step_dt)))
        self.writer = imageio_ffmpeg.write_frames(str(self.staging), SIZE, fps=PLAYBACK_FPS,
            codec="libx264", pix_fmt_out="yuv420p", macro_block_size=2, quality=7,
            output_params=["-threads", "2", "-movflags", "+faststart"])
        self.writer.send(None)
        self.frames = 0

    def capture(self, step, *, final=False):
        if self.writer is None or (not final and step % self.stride != 0):
            return
        self.task.sim.render()
        self.camera.update(0.0, force_recompute=True)
        data = self.camera.data.output["rgb"].torch[0, ..., :3].cpu().numpy()
        if data.dtype != np.uint8:
            scale = 255.0 if data.max() <= 1.0 else 1.0
            data = np.clip(data * scale, 0, 255).astype(np.uint8)
        self.writer.send(np.ascontiguousarray(data))
        self.frames += 1

    def finish(self, completion):
        self.capture(completion["steps"], final=True)
        self.writer.close()
        self.writer = None
        if self.frames < 10 or not self.staging.is_file() or not self.staging.stat().st_size:
            raise RuntimeError("First-transfer video is empty or incomplete.")
        self.staging.replace(self.path)
        return {"path": str(self.path), "frames": self.frames, "fps": PLAYBACK_FPS,
            "speedup": PLAYBACK_FPS * self.stride * self.task.step_dt,
            "through_step": completion["steps"], "action_prefix_sha256": completion["action_prefix_sha256"]}

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        self.staging.unlink(missing_ok=True)
