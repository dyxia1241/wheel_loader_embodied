"""Offline CPU tests for V6 two-scoop modeling, frozen task contract, and hierarchical planner."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import torch

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ISAACLAB_DIR / "scripts"
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from wheel_loader_task.chamfered_granule_mesh import (
    build_chamfered_cube_mesh,
    build_thin_cutting_wedge_mesh,
)
from wheel_loader_task.hierarchical_transfer_planner import (
    FixedPlannerConfig,
    FixedTransferPlanner,
    LoaderObservationSnapshot,
    PlannerStage,
)
from wheel_loader_task.scoop_skill_interface import (
    LearnedScoopSkillAdapter,
    ScoopSkillContext,
    ScoopSkillResult,
)
from wheel_loader_task.two_scoop_asset_paths import (
    BUCKET_WIDTH_M,
    GRANULE_COLLISION_CHAMFER_M,
    GRANULE_COLLISION_HALF_EXTENT_M,
    GRANULE_COLLISION_MESH_OBJ,
    GRANULE_MASS_KG,
    GRANULE_VISUAL_MESH_OBJ,
    THIN_WEDGE_MESH_OBJ,
    TWO_SCOOP_GRANULE_URDF,
    TWO_SCOOP_LOADER_URDF,
    WEDGE_REAR_SEAM_OVERLAP_M,
    WEDGE_REAR_THICKNESS_M,
    WEDGE_TIP_THICKNESS_M,
    asset_digest as two_scoop_asset_digest,
    two_scoop_granule_usd_path,
    two_scoop_loader_usd_path,
    two_scoop_manifest_path,
)
from wheel_loader_task.two_scoop_transfer_contract import (
    EPISODE_LENGTH_S,
    FROZEN_ASSET_PROFILE,
    FROZEN_SCENE_PROFILE,
    PARTICLE_COUNT,
    TARGET_CYCLES,
    evaluate_two_scoop_episode,
    frozen_contract_dict,
    frozen_contract_sha256,
    validate_frozen_two_scoop_cfg,
)


class _FakeScoopSkill:
    """Deterministic fake scoop skill for offline FSM verification."""

    def __init__(
        self,
        name: str,
        outcomes_by_call: list[tuple[bool, tuple[int, ...], str]],
        steps_per_call: int = 3,
    ) -> None:
        self.name = name
        self._outcomes = list(outcomes_by_call)
        self._steps_per_call = steps_per_call
        self._call_index = -1
        self.contexts: list[ScoopSkillContext] = []

    def reset(self, context: ScoopSkillContext) -> None:
        self.contexts.append(context)
        self._call_index += 1

    def step(self, step_in_skill: int) -> tuple[torch.Tensor | None, ScoopSkillResult | None]:
        if step_in_skill < self._steps_per_call:
            return torch.zeros((1, 4), dtype=torch.float32), None
        accepted, ids, reason = self._outcomes[self._call_index]
        return None, ScoopSkillResult(
            accepted=accepted,
            reason=reason,
            loaded_particle_ids=ids,
            steps=step_in_skill,
            duration_s=step_in_skill * 0.1,
            skill_name=self.name,
        )


class _FakeSubController:
    """Minimal step-bounded stand-in for SourceRecoverySetup / FixedSourceReturn."""

    def __init__(self, steps: int = 2, ready: bool = True, reason: str = "ok") -> None:
        self._steps = steps
        self._count = 0
        self.result: dict[str, object] | None = None
        self._ready = ready
        self._reason = reason

    def action(self, step_index: int | None = None) -> torch.Tensor | None:
        if self._count < self._steps:
            self._count += 1
            return torch.zeros((1, 4), dtype=torch.float32)
        self.result = {"ready": self._ready, "reason": self._reason, "final_lip_x_m": 6.8}
        return None


class _FakeTask:
    """Lightweight CPU stub matching attributes touched by FixedTransferPlanner."""

    def __init__(self) -> None:
        self.step_dt = 0.1
        self.device = torch.device("cpu")
        self._expert_phase = torch.zeros((1,), dtype=torch.long)
        self._contained = torch.zeros((1, 32), dtype=torch.bool)
        self._delivered = torch.zeros((1, 32), dtype=torch.bool)
        self._credited_delivery = torch.zeros((1, 32), dtype=torch.bool)
        self.extras: dict[str, object] = {}


class _ScriptedAccessor:
    """Scripted world/kinematics accessor for deterministic planner FSM tests."""

    def __init__(self, task: _FakeTask) -> None:
        self.task = task
        self.step_dt = task.step_dt
        self.device = task.device
        self.snapshot = LoaderObservationSnapshot(
            root_x_m=-3.0,
            root_y_m=0.0,
            root_speed_m_s=0.3,
            front_heading_rad=0.0,
            rear_heading_rad=0.0,
            steering_rad=0.0,
            boom_rad=0.1,
            bucket_rad=0.72,
            hopper_clearance_m=8.0,
            contained_ids=frozenset(),
            stable_delivered_ids=frozenset(),
            active_residual_ids=frozenset(),
            payload_over_receiver_count=0,
            safety_flags={
                "wheel_material_contact_violation": False,
                "hopper_safety_violation": False,
                "out_of_bounds": False,
            },
        )
        self.synced_phases: list[tuple[PlannerStage, str]] = []

    def read_snapshot(self) -> LoaderObservationSnapshot:
        return self.snapshot

    def targets_to_action(
        self, wheel_speed: float, boom_rad: float, bucket_rad: float, steering_rad: float
    ) -> torch.Tensor:
        return torch.tensor(
            [[wheel_speed, boom_rad, bucket_rad, steering_rad]], dtype=torch.float32
        )

    def rate_limit_action(
        self,
        desired: torch.Tensor,
        previous: torch.Tensor | None,
        limits: tuple[float, float, float, float],
    ) -> torch.Tensor:
        if previous is None:
            return desired
        lim = torch.tensor([limits], dtype=torch.float32)
        return previous + torch.clamp(desired - previous, -lim, lim)

    def sync_env_phase_hint(self, stage: PlannerStage, *, substage: str = "") -> None:
        self.synced_phases.append((stage, substage))
        if stage == PlannerStage.DUMP_AND_VERIFY:
            self.task._expert_phase.fill_(11 if substage == "tip_and_shake" else 12)
        else:
            self.task._expert_phase.fill_(0)


class TestStep1V6Modeling(unittest.TestCase):
    """Verify V6 chamfered granule and thin-wedge bucket geometry & USD assets."""

    def test_chamfered_granule_mesh_exact_convex_topology_and_mass_properties(self) -> None:
        mesh = build_chamfered_cube_mesh(
            half_extent_m=GRANULE_COLLISION_HALF_EXTENT_M,
            chamfer_m=GRANULE_COLLISION_CHAMFER_M,
            name="granule_test",
        )
        self.assertEqual(len(mesh.vertices), 24)
        self.assertEqual(len(mesh.faces), 26)
        self.assertEqual(len(mesh.triangles()), 44)  # 6*2 + 12*2 + 8*1

        # Euler characteristic V - E + F = 2 for closed convex polyhedron.
        edges = set()
        for face in mesh.faces:
            n = len(face)
            for i in range(n):
                a, b = face[i], face[(i + 1) % n]
                edges.add((min(a, b), max(a, b)))
        self.assertEqual(len(edges), 48)
        self.assertEqual(len(mesh.vertices) - len(edges) + len(mesh.faces), 2)

        # Exact bounding box and bevel clearance vs thin wedge tip.
        mins, maxs = mesh.bounding_box()
        half = GRANULE_COLLISION_HALF_EXTENT_M
        size_m = 2.0 * half
        for axis in range(3):
            self.assertAlmostEqual(mins[axis], -half, places=9)
            self.assertAlmostEqual(maxs[axis], half, places=9)
        self.assertGreater(GRANULE_COLLISION_CHAMFER_M, WEDGE_TIP_THICKNESS_M)
        flat_width = size_m - 2.0 * GRANULE_COLLISION_CHAMFER_M
        self.assertGreater(flat_width, 0.70 * size_m)

        # Analytical volume of 45-deg edge-chamfered cube:
        # 12 edge prisms of length (s - 2c) and area c^2/2 plus 8 corners losing (5/6)c^3
        # => V = s^3 - 6*s*c^2 + (16/3)*c^3.
        s = size_m
        c = GRANULE_COLLISION_CHAMFER_M
        analytical_vol = s**3 - 6.0 * s * (c**2) + (16.0 / 3.0) * (c**3)
        self.assertAlmostEqual(mesh.volume_m3(), analytical_vol, places=9)
        ixx, iyy, izz = mesh.diagonal_inertia(GRANULE_MASS_KG)
        self.assertGreater(ixx, 0.0)
        self.assertAlmostEqual(ixx, iyy, places=9)
        self.assertAlmostEqual(iyy, izz, places=9)

        obj_text = mesh.to_obj_text()
        self.assertIn("o granule_test", obj_text)
        self.assertEqual(obj_text.count("\nv "), 24)
        self.assertEqual(obj_text.count("\nf "), 26)

    def test_thin_cutting_wedge_geometry_and_flat_bottom(self) -> None:
        plate_length = 0.80
        wedge = build_thin_cutting_wedge_mesh(
            width_m=BUCKET_WIDTH_M,
            plate_length_m=plate_length,
            rear_thickness_m=WEDGE_REAR_THICKNESS_M,
            tip_thickness_m=WEDGE_TIP_THICKNESS_M,
            rear_seam_overlap_m=WEDGE_REAR_SEAM_OVERLAP_M,
            name="wedge_test",
        )
        self.assertEqual(len(wedge.vertices), 8)
        self.assertEqual(len(wedge.faces), 6)
        self.assertEqual(len(wedge.triangles()), 12)
        mins, maxs = wedge.bounding_box()
        self.assertAlmostEqual(mins[1], -0.5 * BUCKET_WIDTH_M, places=9)
        self.assertAlmostEqual(maxs[1], 0.5 * BUCKET_WIDTH_M, places=9)

        # Exact volume of trapezoidal prism with length = plate_length + rear_seam_overlap
        total_length = plate_length + WEDGE_REAR_SEAM_OVERLAP_M
        expected_vol = (
            BUCKET_WIDTH_M
            * total_length
            * 0.5
            * (WEDGE_REAR_THICKNESS_M + WEDGE_TIP_THICKNESS_M)
        )
        self.assertAlmostEqual(wedge.volume_m3(), expected_vol, places=9)

        # Verify tip thickness is 1.8 cm (distance between bottom-tip vertex 1 and top-tip vertex 5)
        tip_bot = wedge.vertices[1]
        tip_top = wedge.vertices[5]
        tip_dist = math.dist(tip_bot, tip_top)
        self.assertAlmostEqual(tip_dist, WEDGE_TIP_THICKNESS_M, places=9)

        with self.assertRaises(ValueError):
            build_chamfered_cube_mesh(half_extent_m=0.115, chamfer_m=0.06)
        with self.assertRaises(ValueError):
            build_thin_cutting_wedge_mesh(
                width_m=2.8, plate_length_m=0.8, rear_thickness_m=0.02, tip_thickness_m=0.05
            )

    def test_generated_v6_urdfs_and_usd_audit(self) -> None:
        for path in (
            THIN_WEDGE_MESH_OBJ,
            GRANULE_VISUAL_MESH_OBJ,
            GRANULE_COLLISION_MESH_OBJ,
            TWO_SCOOP_LOADER_URDF,
            TWO_SCOOP_GRANULE_URDF,
            two_scoop_manifest_path(),
        ):
            self.assertTrue(path.exists(), f"Missing generated V6 artifact: {path}")

        loader_xml = TWO_SCOOP_LOADER_URDF.read_text(encoding="utf-8")
        loader_root = ET.fromstring(loader_xml)
        self.assertEqual(loader_root.tag, "robot")
        self.assertIn("thin_cutting_wedge.obj", loader_xml)
        self.assertNotIn("bucket_inner_lip", loader_xml)

        granule_xml = TWO_SCOOP_GRANULE_URDF.read_text(encoding="utf-8")
        granule_root = ET.fromstring(granule_xml)
        self.assertEqual(granule_root.tag, "robot")
        self.assertIn("chamfered_granule_collision.obj", granule_xml)
        self.assertIn("chamfered_granule_visual.obj", granule_xml)
        mass_elem = granule_root.find(".//inertial/mass")
        self.assertIsNotNone(mass_elem)
        self.assertAlmostEqual(float(mass_elem.attrib["value"]), GRANULE_MASS_KG, places=4)

        # Full composed OpenUSD audit (CPU only via pxr).
        import build_two_scoop_assets

        audit = build_two_scoop_assets.audit_two_scoop_assets(
            two_scoop_loader_usd_path(),
            two_scoop_granule_usd_path(),
        )
        self.assertTrue(audit["passed"])
        self.assertAlmostEqual(
            audit["bucket_audit"]["actual_floor_width_m"], BUCKET_WIDTH_M, places=4
        )
        self.assertTrue(audit["has_thin_cutting_wedge"])
        self.assertEqual(audit["legacy_obstructor_colliders"], [])
        self.assertLess(audit["cutting_lip_calibration_error_m"], 1e-4)
        self.assertEqual(audit["granule_collider_name"], "chamfered_collision")
        self.assertEqual(audit["granule_vertex_count"], 24)
        self.assertTrue(audit["granule_bevel_clears_wedge_tip"])

        manifest_data = two_scoop_manifest_path().read_text(encoding="utf-8")
        self.assertIn(two_scoop_asset_digest(), manifest_data)


class TestStep2FrozenContractAndConfig(unittest.TestCase):
    """Verify frozen two-scoop contract lock and acceptance evaluator."""

    def test_contract_digest_and_evaluation_rules(self) -> None:
        digest_a = frozen_contract_sha256()
        digest_b = frozen_contract_sha256()
        self.assertEqual(digest_a, digest_b)
        self.assertEqual(len(digest_a), 64)
        contract = frozen_contract_dict()
        self.assertEqual(contract["target_cycles"], TARGET_CYCLES)
        self.assertEqual(contract["scene_profile"], FROZEN_SCENE_PROFILE)
        self.assertEqual(contract["asset_profile"], FROZEN_ASSET_PROFILE)

        valid_trips = [
            {
                "trip": 1,
                "loaded_particle_ids": [0, 1, 2, 3, 4, 5],
                "new_delivered_ids": [0, 1, 2, 3, 4, 5],
                "lost_earlier_ids": [],
                "residual_count": 0,
            },
            {
                "trip": 2,
                "loaded_particle_ids": [10, 11, 12, 13],
                "new_delivered_ids": [10, 11, 12, 13],
                "lost_earlier_ids": [],
                "residual_count": 0,
            },
        ]
        zero_safety = {
            "wheel_material_contact_violation": False,
            "hopper_safety_violation": False,
            "out_of_bounds": False,
        }
        ok = evaluate_two_scoop_episode(
            trip_records=valid_trips, safety_flags=zero_safety, elapsed_s=145.0
        )
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["reasons"], [])
        self.assertEqual(ok["total_unique_delivered"], 10)

        # Reject residual above Trip 2 cap (2)
        bad_residual = [valid_trips[0], {**valid_trips[1], "residual_count": 3}]
        res_fail = evaluate_two_scoop_episode(
            trip_records=bad_residual, safety_flags=zero_safety, elapsed_s=145.0
        )
        self.assertFalse(res_fail["passed"])
        self.assertTrue(any("residual_above_max" in r for r in res_fail["reasons"]))

        # Reject lost earlier deposits
        bad_loss = [valid_trips[0], {**valid_trips[1], "lost_earlier_ids": [0]}]
        loss_fail = evaluate_two_scoop_episode(
            trip_records=bad_loss, safety_flags=zero_safety, elapsed_s=145.0
        )
        self.assertFalse(loss_fail["passed"])
        self.assertTrue(any("lost_earlier_deposits" in r for r in loss_fail["reasons"]))

        # Reject safety violation
        bad_safety = {**zero_safety, "hopper_safety_violation": True}
        safety_fail = evaluate_two_scoop_episode(
            trip_records=valid_trips, safety_flags=bad_safety, elapsed_s=145.0
        )
        self.assertFalse(safety_fail["passed"])
        self.assertIn("safety_violation:hopper_safety_violation", safety_fail["reasons"])

        # Reject episode budget exceeded
        budget_fail = evaluate_two_scoop_episode(
            trip_records=valid_trips,
            safety_flags=zero_safety,
            elapsed_s=EPISODE_LENGTH_S + 1.0,
        )
        self.assertFalse(budget_fail["passed"])
        self.assertIn("episode_time_budget_exceeded", budget_fail["reasons"])

    def test_frozen_env_cfg_validation_rejects_drift(self) -> None:
        from types import SimpleNamespace

        valid_cfg = SimpleNamespace(
            particle_count=PARTICLE_COUNT,
            target_cycles=TARGET_CYCLES,
            episode_length_s=EPISODE_LENGTH_S,
            transfer_apron_v1=True,
            steeper_transfer_apron=True,
            side_cheek_apron=True,
            raised_pickup_apron=False,
            gravity_funnel_apron=False,
            cycle_minimum_success_cubes=(6, 4),
            cycle_minimum_delivered_cubes=(5, 2),
            cycle_maximum_residual_particles=(4, 2),
            maximum_out_of_bounds_particles=0,
            frozen_scene_profile=FROZEN_SCENE_PROFILE,
            frozen_asset_profile=FROZEN_ASSET_PROFILE,
            frozen_contract_sha256=frozen_contract_sha256(),
        )
        validate_frozen_two_scoop_cfg(valid_cfg)

        for field_name, bad_val in (
            ("target_cycles", 3),
            ("particle_count", 240),
            ("episode_length_s", 450.0),
            ("side_cheek_apron", False),
            ("gravity_funnel_apron", True),
            ("cycle_minimum_delivered_cubes", (4, 2)),
            ("frozen_scene_profile", "mutated_scene"),
            ("frozen_contract_sha256", "0" * 64),
        ):
            drifted = SimpleNamespace(**vars(valid_cfg))
            setattr(drifted, field_name, bad_val)
            with self.assertRaises(ValueError, msg=f"Expected rejection for {field_name}"):
                validate_frozen_two_scoop_cfg(drifted)

    def test_side_cheek_apron_geometry_clears_bucket_and_drains_wings(self) -> None:
        from wheel_loader_task import transfer_apron_layout as tal

        # Bucket half-width (1.40 m) sits cleanly inside the 3.10 m flat center lane.
        self.assertGreaterEqual(
            0.5 * tal.CHEEK_CHANNEL_WIDTH_M - 0.5 * BUCKET_WIDTH_M, 0.14
        )
        # Center corridor keeps exact 4 / 14 / 24 deg longitudinal height.
        for x in (6.5, 7.5, 8.2, 9.8):
            flat_z = tal.support_height(x, 0.0, steeper=True, side_cheeks=False)
            cheek_center_z = tal.support_height(x, 0.0, steeper=True, side_cheeks=True)
            cheek_edge_z = tal.support_height(x, 1.45, steeper=True, side_cheeks=True)
            cheek_wing_z = tal.support_height(x, 1.95, steeper=True, side_cheeks=True)
            self.assertAlmostEqual(flat_z, cheek_center_z, places=6)
            self.assertAlmostEqual(flat_z, cheek_edge_z, places=6)
            expected_rise = math.tan(math.radians(tal.CHEEK_SIDE_PITCH_DEG)) * (
                1.95 - 0.5 * tal.CHEEK_CHANNEL_WIDTH_M
            )
            self.assertAlmostEqual(cheek_wing_z - flat_z, expected_rise, places=6)

        # Every side-cheek slab has unit quaternion and non-zero dimensions.
        for sign in (1, -1):
            for seg in tal.cheek_segments():
                geom = tal.cheek_side_geometry(sign, *seg)
                self.assertTrue(all(dim > 0.05 for dim in geom["size"]))
                q_norm = sum(v * v for v in geom["rotation_xyzw"])
                self.assertAlmostEqual(q_norm, 1.0, places=6)

        # All 160 initial granules stay comfortably inside the flat center channel.
        pts = tal.particle_positions(steeper=True, side_cheeks=True)
        self.assertEqual(len(pts), PARTICLE_COUNT)
        self.assertLess(max(abs(p[1]) for p in pts), 0.5 * tal.CHEEK_CHANNEL_WIDTH_M - 0.30)


class TestStep2HierarchicalPlannerFSM(unittest.TestCase):
    """Verify full 2-trip FixedTransferPlanner FSM and pluggable scoop skill swapping."""

    def _fast_cfg(self) -> FixedPlannerConfig:
        return FixedPlannerConfig(
            initial_settle_s=0.2,
            reverse_clear_timeout_s=1.0,
            dump_shake_s=0.2,
            dump_timeout_s=0.4,
            redump_settle_s=0.2,
            return_unload_s=0.2,
            return_straighten_s=0.2,
            episode_budget_s=120.0,
        )

    def _advance_world(
        self,
        planner: FixedTransferPlanner,
        accessor: _ScriptedAccessor,
        *,
        sticky_trip1_once: bool = False,
        state: dict[str, object],
    ) -> None:
        """Advance scripted kinematics in response to planner stage."""
        stage = planner.stage
        snap = accessor.snapshot

        if stage == PlannerStage.REVERSE_CLEAR:
            accessor.snapshot = replace(
                snap, root_x_m=-1.2, root_y_m=-1.5, hopper_clearance_m=6.0
            )
        elif stage == PlannerStage.TRANSIT_TO_RECEIVER:
            loaded = set(planner._trip_loaded_ids)
            accessor.snapshot = replace(
                snap,
                root_x_m=3.2,
                root_y_m=-2.3,
                front_heading_rad=-0.78,
                hopper_clearance_m=0.80,
                contained_ids=frozenset(loaded),
                active_residual_ids=frozenset(loaded),
                payload_over_receiver_count=len(loaded),
            )
        elif stage == PlannerStage.DUMP_AND_VERIFY:
            loaded = set(planner._trip_loaded_ids)
            if planner._dump_substage == "tip_and_shake":
                # Keep 3 granules stuck during the first dump attempt so
                # delivered (3) < Trip 1 min_delivered_same_id (5), forcing redump.
                if sticky_trip1_once and planner.trip_index == 1 and planner.redump_attempt == 0:
                    sticky_set = frozenset(sorted(loaded)[:3])
                    accessor.snapshot = replace(snap, active_residual_ids=sticky_set)
                else:
                    accessor.snapshot = replace(snap, active_residual_ids=frozenset())
            else:
                # Release & verify: back clear of hopper and stabilize deliveries
                if sticky_trip1_once and planner.trip_index == 1 and planner.redump_attempt == 0:
                    sticky_set = frozenset(sorted(loaded)[:3])
                    delivered_now = loaded - sticky_set
                    accessor.snapshot = replace(
                        snap,
                        hopper_clearance_m=2.70,
                        stable_delivered_ids=snap.stable_delivered_ids | frozenset(delivered_now),
                        active_residual_ids=sticky_set,
                    )
                else:
                    accessor.snapshot = replace(
                        snap,
                        hopper_clearance_m=2.70,
                        stable_delivered_ids=snap.stable_delivered_ids | frozenset(loaded),
                        contained_ids=frozenset(),
                        active_residual_ids=frozenset(),
                        payload_over_receiver_count=0,
                    )
        elif stage == PlannerStage.RETURN_TO_SOURCE:
            if planner._return_substage == "backout_to_yard":
                accessor.snapshot = replace(
                    snap,
                    root_x_m=-3.1,
                    root_y_m=0.1,
                    hopper_clearance_m=6.0,
                )

    def test_full_two_trip_episode_with_retry_and_redump(self) -> None:
        task = _FakeTask()
        accessor = _ScriptedAccessor(task)
        # Trip 1 attempt 1 fails -> retries and succeeds with 6 particles.
        # Trip 2 succeeds on attempt 1 with 4 particles.
        skill = _FakeScoopSkill(
            name="mock_expert_scoop",
            outcomes_by_call=[
                (False, (0, 1), "underfilled_attempt_1"),
                (True, (0, 1, 2, 3, 4, 5), "captured_trip1"),
                (True, (10, 11, 12, 13), "captured_trip2"),
            ],
            steps_per_call=2,
        )
        planner = FixedTransferPlanner(
            task=task,
            scoop_skill=skill,
            config=self._fast_cfg(),
            accessor=accessor,
            setup_factory=lambda *_: _FakeSubController(steps=2),
            return_factory=lambda *_: _FakeSubController(steps=2),
        )

        world_state: dict[str, object] = {"redump_done": False}
        for _ in range(200):
            action = planner.step()
            if action is None:
                break
            self._advance_world(planner, accessor, sticky_trip1_once=True, state=world_state)

        summary = planner.summary()
        self.assertEqual(planner.stage, PlannerStage.COMPLETE)
        self.assertTrue(summary["passed"], f"Unexpected failure: {summary}")
        self.assertEqual(len(summary["trip_records"]), 2)
        self.assertEqual(summary["trip_records"][0]["scoop_attempts"], 2)
        self.assertEqual(summary["trip_records"][0]["redump_attempts"], 1)
        self.assertEqual(summary["trip_records"][1]["scoop_attempts"], 1)
        self.assertEqual(summary["evaluation"]["total_unique_delivered"], 10)
        # Verify fast dump circuit phase hint was synced during DUMP_AND_VERIFY.
        self.assertIn((PlannerStage.DUMP_AND_VERIFY, "tip_and_shake"), accessor.synced_phases)
        self.assertIn((PlannerStage.DUMP_AND_VERIFY, "release_and_verify"), accessor.synced_phases)
        self.assertIn((PlannerStage.RETURN_TO_SOURCE, "unload_articulation"), accessor.synced_phases)
        self.assertIn((PlannerStage.RETURN_TO_SOURCE, "fixed_source_line"), accessor.synced_phases)

    def test_pluggable_learned_scoop_skill_adapter_swaps_in_cleanly(self) -> None:
        task = _FakeTask()
        accessor = _ScriptedAccessor(task)
        calls = {"trip": 0}

        def observation_fn(t: _FakeTask, ctx: ScoopSkillContext, step_idx: int) -> dict[str, int]:
            return {"trip": ctx.trip_index, "step": step_idx}

        def policy_fn(obs: dict[str, int]) -> torch.Tensor:
            # Simulate policy filling bucket during scoop steps (>=6 on Trip 1, >=4 on Trip 2).
            ids = (0, 1, 2, 3, 4, 5) if obs["trip"] == 1 else (10, 11, 12, 13)
            t_contained = torch.zeros((1, 32), dtype=torch.bool)
            for idx in ids:
                t_contained[0, idx] = True
            task._contained[:] = t_contained
            return torch.tensor([[0.2, 0.1, -0.3, 0.0]], dtype=torch.float32)

        def retention_checker(
            t: _FakeTask, ctx: ScoopSkillContext, step_idx: int
        ) -> tuple[bool, tuple[int, ...], dict]:
            ids = tuple(int(i) for i in t._contained[0].nonzero().flatten().tolist())
            return (len(ids) >= ctx.required_loaded, ids, {"boom_rad": 0.42})

        learned_skill = LearnedScoopSkillAdapter(
            task=task,
            policy_fn=policy_fn,
            skill_name="mock_act_policy",
            observation_fn=observation_fn,
            retention_checker=retention_checker,
            stable_hold_s=0.2,
        )
        planner = FixedTransferPlanner(
            task=task,
            scoop_skill=learned_skill,
            config=self._fast_cfg(),
            accessor=accessor,
            setup_factory=lambda *_: _FakeSubController(steps=1),
            return_factory=lambda *_: _FakeSubController(steps=1),
        )

        world_state: dict[str, object] = {}
        for _ in range(200):
            action = planner.step()
            if action is None:
                break
            self._advance_world(planner, accessor, sticky_trip1_once=False, state=world_state)

        summary = planner.summary()
        self.assertTrue(summary["passed"], f"Unexpected failure: {summary}")
        self.assertEqual(summary["scoop_skill"], "mock_act_policy")
        self.assertEqual(summary["trip_records"][0]["skill_name"], "mock_act_policy")
        self.assertEqual(summary["trip_records"][1]["skill_name"], "mock_act_policy")
        self.assertEqual(summary["evaluation"]["total_unique_delivered"], 10)

    def test_safety_violation_and_budget_timeout_abort_immediately(self) -> None:
        task = _FakeTask()
        accessor = _ScriptedAccessor(task)
        accessor.snapshot = replace(
            accessor.snapshot,
            safety_flags={
                "wheel_material_contact_violation": True,
                "hopper_safety_violation": False,
                "out_of_bounds": False,
            },
        )
        skill = _FakeScoopSkill("unused", [])
        planner = FixedTransferPlanner(
            task=task, scoop_skill=skill, config=self._fast_cfg(), accessor=accessor
        )
        self.assertIsNone(planner.step())
        self.assertEqual(planner.stage, PlannerStage.FAILED)
        self.assertEqual(planner.failure_reason, "safety_violation:wheel_material_contact_violation")
        self.assertFalse(planner.summary()["passed"])

        # Budget timeout check
        accessor_timeout = _ScriptedAccessor(task)
        tiny_budget_cfg = replace(self._fast_cfg(), episode_budget_s=0.15, initial_settle_s=5.0)
        planner_timeout = FixedTransferPlanner(
            task=task, scoop_skill=skill, config=tiny_budget_cfg, accessor=accessor_timeout
        )
        for _ in range(10):
            if planner_timeout.step() is None:
                break
        self.assertEqual(planner_timeout.stage, PlannerStage.FAILED)
        self.assertEqual(planner_timeout.failure_reason, "episode_budget_exceeded")
        self.assertFalse(planner_timeout.summary()["passed"])

    def test_transit_requires_alignment_before_dump_and_uses_high_boom(self) -> None:
        task = _FakeTask()
        accessor = _ScriptedAccessor(task)
        cfg = self._fast_cfg()
        skill = _FakeScoopSkill("fake", [(True, (0, 1, 2, 3, 4, 5), "ok")])
        planner = FixedTransferPlanner(
            task=task, scoop_skill=skill, config=cfg, accessor=accessor
        )
        # Put planner directly into TRANSIT_TO_RECEIVER with payload over receiver
        # but grossly misaligned (+90 deg off) -> must NOT dump prematurely.
        planner._trip_loaded_ids = (0, 1, 2, 3, 4, 5)
        planner._enter_stage(PlannerStage.TRANSIT_TO_RECEIVER)
        accessor.snapshot = replace(
            accessor.snapshot,
            root_x_m=3.2,
            root_y_m=-2.3,
            front_heading_rad=0.20,
            hopper_clearance_m=0.80,
            payload_over_receiver_count=6,
        )
        act = planner.step()
        self.assertIsNotNone(act)
        self.assertEqual(planner.stage, PlannerStage.TRANSIT_TO_RECEIVER)
        # Pre-lift boom must raise toward dump_first_boom_rad when near hopper.
        self.assertGreaterEqual(cfg.dump_first_boom_rad, 0.45)
        self.assertGreaterEqual(cfg.separation_boom_rad, 0.50)

        # Once aligned toward receiver_navigation_target_xy, dump engages cleanly.
        accessor.snapshot = replace(accessor.snapshot, front_heading_rad=-0.78)
        planner.step()
        self.assertEqual(planner.stage, PlannerStage.DUMP_AND_VERIFY)

    def test_two_scoop_reset_clears_stale_extras(self) -> None:
        """Stale task_metrics from a failed episode must not survive _reset_idx."""
        from unittest.mock import patch

        from wheel_loader_task.two_scoop_transfer_env import TwoScoopTransferEnv
        from wheel_loader_task.wheel_loader_granular_multicycle_env import (
            WheelLoaderGranularMultiCycleEnv,
        )

        dummy = TwoScoopTransferEnv.__new__(TwoScoopTransferEnv)
        dummy._stable_delivery_steps = torch.tensor([[12, 5]], dtype=torch.long)
        dummy.extras = {
            "task_metrics": {"wheel_material_contact_violation": torch.tensor([True])},
            "two_scoop": {"stable_delivered_mask": torch.tensor([[True, False]])},
            "whole_pile": {"completed": torch.tensor([False])},
            "keep_me": 1,
        }
        with patch.object(WheelLoaderGranularMultiCycleEnv, "_reset_idx", return_value=None):
            dummy._reset_idx(torch.tensor([0]))

        self.assertEqual(dummy._stable_delivery_steps.tolist(), [[0, 0]])
        for key in ("task_metrics", "two_scoop", "whole_pile"):
            self.assertNotIn(key, dummy.extras)
        self.assertEqual(dummy.extras["keep_me"], 1)


if __name__ == "__main__":
    unittest.main()
