"""Frozen canonical contract for the two-scoop short-transfer task.

Pure-Python specification with zero Isaac Lab dependencies so asset builders,
planners, evaluation scripts and offline tests all enforce the exact same
rules before any simulation or training begins.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json


TWO_SCOOP_TRANSFER_TASK_ID = "Isaac-WheelLoader-TwoScoopTransfer-Direct-v0"
FROZEN_SCENE_PROFILE = "transfer_apron_cheeked_v1"
FROZEN_ASSET_PROFILE = "two_scoop_v6"

PARTICLE_COUNT = 160
TARGET_CYCLES = 2
EPISODE_LENGTH_S = 300.0
LOCAL_SCOOP_BUDGET_S = 28.0
MAX_SCOOP_ATTEMPTS_PER_TRIP = 2
FROZEN_EVAL_SEEDS = (42, 43, 44, 45, 46)

# Balanced 4 / 14 / 24 deg longitudinal apron with 38 deg brushed-steel side cheeks
# outside a 3.10 m flat center bucket corridor (keeps realistic excavation resistance
# while letting side-wing spillage slide back toward the center lane).
FROZEN_APRON_PITCHES_DEG = (4.0, 14.0, 24.0)
FROZEN_APRON_WORKING_WIDTH_M = 4.10
FROZEN_APRON_CHANNEL_WIDTH_M = 3.10
FROZEN_APRON_MOUTH_WIDTH_M = 4.50
FROZEN_APRON_SIDE_CHEEK_DEG = 38.0


@dataclass(frozen=True)
class TripContract:
    trip: int
    min_loaded: int
    min_delivered_same_id: int
    max_residual: int


FROZEN_TRIPS: tuple[TripContract, ...] = (
    TripContract(trip=1, min_loaded=6, min_delivered_same_id=5, max_residual=4),
    TripContract(trip=2, min_loaded=4, min_delivered_same_id=2, max_residual=2),
)


def trip_contract(trip_index: int) -> TripContract:
    for entry in FROZEN_TRIPS:
        if entry.trip == trip_index:
            return entry
    raise ValueError(f"Invalid trip_index {trip_index}; frozen task has trips 1 and 2.")


def frozen_contract_dict() -> dict:
    return {
        "schema": "wheel_loader_two_scoop_transfer_contract_v1",
        "task_id": TWO_SCOOP_TRANSFER_TASK_ID,
        "scene_profile": FROZEN_SCENE_PROFILE,
        "asset_profile": FROZEN_ASSET_PROFILE,
        "particle_count": PARTICLE_COUNT,
        "target_cycles": TARGET_CYCLES,
        "episode_length_s": EPISODE_LENGTH_S,
        "local_scoop_budget_s": LOCAL_SCOOP_BUDGET_S,
        "max_scoop_attempts_per_trip": MAX_SCOOP_ATTEMPTS_PER_TRIP,
        "apron_pitches_deg": list(FROZEN_APRON_PITCHES_DEG),
        "apron_working_width_m": FROZEN_APRON_WORKING_WIDTH_M,
        "apron_channel_width_m": FROZEN_APRON_CHANNEL_WIDTH_M,
        "apron_mouth_width_m": FROZEN_APRON_MOUTH_WIDTH_M,
        "apron_side_cheek_deg": FROZEN_APRON_SIDE_CHEEK_DEG,
        "trips": [asdict(entry) for entry in FROZEN_TRIPS],
        "safety": {
            "max_wheel_material_contact_violations": 0,
            "max_hopper_safety_violations": 0,
            "max_out_of_bounds_particles": 0,
            "max_lost_earlier_deposits": 0,
        },
        "eval_seeds": list(FROZEN_EVAL_SEEDS),
    }


def frozen_contract_sha256() -> str:
    payload = json.dumps(
        frozen_contract_dict(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def evaluate_two_scoop_episode(
    *,
    trip_records: list[dict],
    safety_flags: dict[str, bool],
    elapsed_s: float,
) -> dict:
    """Apply frozen pre-registered acceptance criteria to a completed rollout."""
    reasons: list[str] = []
    for key in (
        "wheel_material_contact_violation",
        "hopper_safety_violation",
        "out_of_bounds",
    ):
        if bool(safety_flags.get(key, False)):
            reasons.append(f"safety_violation:{key}")
    if elapsed_s > EPISODE_LENGTH_S + 1.0e-6:
        reasons.append("episode_time_budget_exceeded")
    if len(trip_records) < TARGET_CYCLES:
        reasons.append(f"incomplete_trips:{len(trip_records)}/{TARGET_CYCLES}")

    seen_delivered: set[int] = set()
    trip_verdicts: list[dict] = []
    for contract in FROZEN_TRIPS:
        record = next(
            (item for item in trip_records if int(item.get("trip", -1)) == contract.trip),
            None,
        )
        if record is None:
            trip_verdicts.append(
                {"trip": contract.trip, "passed": False, "reasons": ["missing_trip"]}
            )
            continue
        loaded_ids = set(int(i) for i in record.get("loaded_particle_ids", ()))
        new_delivered_ids = set(int(i) for i in record.get("new_delivered_ids", ()))
        same_id_delivered = sorted(loaded_ids.intersection(new_delivered_ids))
        lost_ids = sorted(int(i) for i in record.get("lost_earlier_ids", ()))
        residual = int(record.get("residual_count", 0))

        t_reasons: list[str] = []
        if len(loaded_ids) < contract.min_loaded:
            t_reasons.append(
                f"loaded_below_min:{len(loaded_ids)}<{contract.min_loaded}"
            )
        if len(same_id_delivered) < contract.min_delivered_same_id:
            t_reasons.append(
                f"same_id_delivered_below_min:{len(same_id_delivered)}<{contract.min_delivered_same_id}"
            )
        if residual > contract.max_residual:
            t_reasons.append(
                f"residual_above_max:{residual}>{contract.max_residual}"
            )
        if lost_ids:
            t_reasons.append(f"lost_earlier_deposits:{len(lost_ids)}")
        overlap_with_prior = new_delivered_ids.intersection(seen_delivered)
        if overlap_with_prior:
            t_reasons.append(f"duplicate_delivery_credit:{len(overlap_with_prior)}")
        seen_delivered.update(new_delivered_ids)

        passed = not t_reasons
        if not passed:
            reasons.extend(f"trip_{contract.trip}:{r}" for r in t_reasons)
        trip_verdicts.append(
            {
                "trip": contract.trip,
                "passed": passed,
                "loaded_count": len(loaded_ids),
                "same_id_delivered_count": len(same_id_delivered),
                "new_delivered_count": len(new_delivered_ids),
                "residual_count": residual,
                "lost_earlier_count": len(lost_ids),
                "reasons": t_reasons,
            }
        )

    return {
        "schema": "wheel_loader_two_scoop_evaluation_v1",
        "contract_sha256": frozen_contract_sha256(),
        "passed": not reasons,
        "elapsed_s": float(elapsed_s),
        "completed_trips": len(trip_records),
        "total_unique_delivered": len(seen_delivered),
        "trip_verdicts": trip_verdicts,
        "reasons": reasons,
    }


def validate_frozen_two_scoop_cfg(cfg: object) -> None:
    """Reject accidental drift from the frozen two-scoop scene or acceptance spec."""
    if int(getattr(cfg, "particle_count", -1)) != PARTICLE_COUNT:
        raise ValueError(
            f"TwoScoopTransferEnv requires exactly {PARTICLE_COUNT} particles."
        )
    if int(getattr(cfg, "target_cycles", -1)) != TARGET_CYCLES:
        raise ValueError(
            f"TwoScoopTransferEnv is frozen to {TARGET_CYCLES} cycles."
        )
    if abs(float(getattr(cfg, "episode_length_s", -1.0)) - EPISODE_LENGTH_S) > 1.0e-6:
        raise ValueError(
            f"TwoScoopTransferEnv is frozen to episode_length_s={EPISODE_LENGTH_S}."
        )
    if not (
        getattr(cfg, "transfer_apron_v1", False)
        and getattr(cfg, "steeper_transfer_apron", False)
        and getattr(cfg, "side_cheek_apron", False)
    ):
        raise ValueError(
            "TwoScoopTransferEnv requires the 4/14/24 deg side-cheeked transfer apron."
        )
    if getattr(cfg, "raised_pickup_apron", False) or getattr(
        cfg, "gravity_funnel_apron", False
    ):
        raise ValueError(
            "Alternate apron variants are disabled in the frozen two-scoop task."
        )
    expected_loaded = tuple(entry.min_loaded for entry in FROZEN_TRIPS)
    expected_delivered = tuple(entry.min_delivered_same_id for entry in FROZEN_TRIPS)
    expected_residual = tuple(entry.max_residual for entry in FROZEN_TRIPS)
    if tuple(getattr(cfg, "cycle_minimum_success_cubes", ())) != expected_loaded:
        raise ValueError(f"Frozen cycle_minimum_success_cubes must be {expected_loaded}.")
    if tuple(getattr(cfg, "cycle_minimum_delivered_cubes", ())) != expected_delivered:
        raise ValueError(
            f"Frozen cycle_minimum_delivered_cubes must be {expected_delivered}."
        )
    if tuple(getattr(cfg, "cycle_maximum_residual_particles", ())) != expected_residual:
        raise ValueError(
            f"Frozen cycle_maximum_residual_particles must be {expected_residual}."
        )
    if int(getattr(cfg, "maximum_out_of_bounds_particles", -1)) != 0:
        raise ValueError("Frozen task allows zero out-of-bounds particles.")
    if getattr(cfg, "frozen_scene_profile", None) != FROZEN_SCENE_PROFILE:
        raise ValueError(
            f"Unexpected scene profile: {getattr(cfg, 'frozen_scene_profile', None)}"
        )
    if getattr(cfg, "frozen_asset_profile", None) != FROZEN_ASSET_PROFILE:
        raise ValueError(
            f"Unexpected asset profile: {getattr(cfg, 'frozen_asset_profile', None)}"
        )
    if getattr(cfg, "frozen_contract_sha256", None) != frozen_contract_sha256():
        raise ValueError(
            "TwoScoopTransferEnvCfg contract digest does not match frozen spec."
        )


__all__ = [
    "EPISODE_LENGTH_S",
    "FROZEN_APRON_CHANNEL_WIDTH_M",
    "FROZEN_APRON_MOUTH_WIDTH_M",
    "FROZEN_APRON_PITCHES_DEG",
    "FROZEN_APRON_SIDE_CHEEK_DEG",
    "FROZEN_APRON_WORKING_WIDTH_M",
    "FROZEN_ASSET_PROFILE",
    "FROZEN_EVAL_SEEDS",
    "FROZEN_SCENE_PROFILE",
    "FROZEN_TRIPS",
    "LOCAL_SCOOP_BUDGET_S",
    "MAX_SCOOP_ATTEMPTS_PER_TRIP",
    "PARTICLE_COUNT",
    "TARGET_CYCLES",
    "TWO_SCOOP_TRANSFER_TASK_ID",
    "TripContract",
    "evaluate_two_scoop_episode",
    "frozen_contract_dict",
    "frozen_contract_sha256",
    "trip_contract",
    "validate_frozen_two_scoop_cfg",
]
