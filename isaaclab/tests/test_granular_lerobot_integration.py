"""Optional CPU LeRobot regression using a temporary two-frame format fixture."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HAS_VIDEO_DATASET = all(importlib.util.find_spec(name) is not None for name in ("av", "lerobot"))


@unittest.skipUnless(HAS_VIDEO_DATASET, "Requires the isolated CPU LeRobot environment")
class GranularLeRobotFormatTest(unittest.TestCase):
    local_scope = False

    def test_video_and_numeric_columns_survive_write_and_reload(self):
        import av
        import numpy as np
        sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
        from lerobot_bridge.contract import canonical_json_sha256
        from lerobot_bridge.granular_contract import (FEATURES, IMAGE_KEY, STAGING_SCHEMA,
            LOCAL_STAGING_SCHEMA, LOCAL_RECORDING_SCOPE, build_dataset_contract)
        from lerobot_bridge.staging import sha256_file

        with tempfile.TemporaryDirectory(prefix="granular_format_test_", dir=PROJECT_ROOT / "isaaclab/data") as temporary:
            root = Path(temporary)
            staging = root / "staging"
            staging.mkdir()
            observation = {
                "actor_state_dim": 23, "privileged_qa_dim": 996,
                "physical_action_ranges": [[-1.05, 1.05], [-0.48, 0.48], [-0.17, 0.45], [-1.04, 1.30]],
            }
            observation["sha256"] = canonical_json_sha256(observation)
            options = {"recording_scope": LOCAL_RECORDING_SCOPE} if self.local_scope else {}
            contract = build_dataset_contract("test_granular_rgb", observation, "a" * 64, "b" * 64, **options)
            arrays = {key: np.zeros((2, *feature["shape"]), dtype=feature["dtype"])
                      for key, feature in FEATURES.items() if key != IMAGE_KEY}
            arrays["sim.timestamp_s"][1, 0] = 1 / 30
            arrays["sim.camera_frame"][1, 0] = 1
            for key in ("next.done", "next.truncated", "sim.milestone_success"):
                arrays[key][-1, 0] = True
            np.savez_compressed(staging / "episode.npz", **arrays)
            with av.open(str(staging / "policy_camera.mp4"), "w") as output:
                stream = output.add_stream("libx264", rate=30)
                stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
                for index in range(2):
                    rgb = np.full((240, 320, 3), index * 127, dtype=np.uint8)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                        output.mux(packet)
                for packet in stream.encode():
                    output.mux(packet)
            manifest = {
                "schema": LOCAL_STAGING_SCHEMA if self.local_scope else STAGING_SCHEMA,
                "status": "complete", "dataset_contract": contract,
                "samples": 2, "whole_pile_completed": False, "milestone_success": True,
                "artifacts": {name: {"sha256": sha256_file(staging / name)}
                              for name in ("episode.npz", "policy_camera.mp4")},
            }
            if self.local_scope:
                manifest["recording_origin_step"] = 7168
            (staging / "manifest.json").write_text(json.dumps(manifest))
            result = subprocess.run([
                sys.executable, str(PROJECT_ROOT / "isaaclab/scripts/lerobot/convert_granular_staged_episode.py"),
                "--staging-dir", str(staging), "--output-dir", str(root / "dataset"),
                "--report", str(root / "report.json"), "--repo-id", "local/granular_format_test",
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((root / "report.json").read_text())
            self.assertTrue(report["passed"])
            self.assertEqual(report["decoded_converted_video_frames"], 2)
            self.assertEqual(report["maximum_reload_state_error"], 0.0)
            self.assertEqual(report["maximum_reload_action_error"], 0.0)
            self.assertEqual(report["validated_numerical_rows"], 2)
            self.assertFalse(report["whole_pile_completed"])


class GranularLocalLeRobotFormatTest(GranularLeRobotFormatTest):
    local_scope = True


if __name__ == "__main__":
    unittest.main()
