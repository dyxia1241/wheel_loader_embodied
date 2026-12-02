"""Pluggable local scoop-skill interface decoupled from transport/return planning.

A scoop skill ONLY owns the bounded local loading window after the fixed
planner has aligned and lowered the bucket at the material face:
    insert -> curl -> breakout -> verified lift
Transport, reversing clear of the pile, dumping, and returning to the source
bay are strictly owned by `FixedTransferPlanner`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ScoopSkillContext:
    """Read-only context supplied by the fixed planner at skill handoff."""

    trip_index: int
    attempt_index: int
    required_loaded: int
    required_delivered: int
    max_duration_s: float
    entry_lip_x_m: float | None = None
    lane_y_m: float = 0.0


@dataclass(frozen=True)
class ScoopSkillResult:
    """Structured outcome returned by a scoop skill upon handoff back."""

    accepted: bool
    reason: str
    loaded_particle_ids: tuple[int, ...]
    steps: int
    duration_s: float
    skill_name: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


class ScoopSkillPolicy(ABC):
    """Protocol implemented by both expert and learned local scoop skills."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable identifier logged into evaluation manifests."""

    @abstractmethod
    def reset(self, context: ScoopSkillContext) -> None:
        """Prepare internal state for a new bounded local scoop window."""

    @abstractmethod
    def step(self, step_index: int) -> tuple[Any | None, ScoopSkillResult | None]:
        """Return `(action, None)` while scooping or `(None, result)` on handoff."""


class ExpertScoopSkillAdapter(ScoopSkillPolicy):
    """Adapts `GreedyScoopExpert` to the bounded local `ScoopSkillPolicy` API."""

    def __init__(
        self,
        task,
        *,
        maximum_cut_x_m: float | None = None,
        low_apron_entry: bool = True,
        match_apron_pitch: bool = False,
        expert_factory: Callable | None = None,
    ) -> None:
        self.task = task
        self.maximum_cut_x_m = maximum_cut_x_m
        self.low_apron_entry = low_apron_entry
        self.match_apron_pitch = match_apron_pitch
        self._expert_factory = expert_factory
        self._expert = None
        self._context: ScoopSkillContext | None = None

    @property
    def name(self) -> str:
        if self.match_apron_pitch:
            return "expert_greedy_scoop_apron_pitch"
        if self.low_apron_entry:
            return "expert_greedy_scoop_low_apron"
        return "expert_greedy_scoop"

    def reset(self, context: ScoopSkillContext) -> None:
        self._context = context
        if self._expert_factory is not None:
            self._expert = self._expert_factory(self.task, context)
            return
        from .greedy_scoop_expert import GreedyScoopExpert

        self._expert = GreedyScoopExpert(
            self.task,
            maximum_cut_x_m=self.maximum_cut_x_m,
            low_apron_entry=self.low_apron_entry,
            match_apron_pitch=self.match_apron_pitch,
        )
        self._expert.scoop_steps = round(context.max_duration_s / float(self.task.step_dt))

    def step(self, step_index: int) -> tuple[Any | None, ScoopSkillResult | None]:
        if self._expert is None or self._context is None:
            raise RuntimeError("ExpertScoopSkillAdapter.reset() must be called before step().")
        action = self._expert.action(step_index)
        if action is not None:
            return action, None
        raw = dict(getattr(self._expert, "result", None) or {})
        loaded_ids = tuple(
            int(i) for i in raw.get("transport_retained_ids", ())
        )
        accepted = bool(raw.get("accepted", False)) and (
            len(loaded_ids) >= self._context.required_loaded
        )
        reason = str(raw.get("reason", "completed" if accepted else "insufficient_load"))
        if bool(raw.get("accepted", False)) and not accepted:
            reason = f"loaded_below_contract:{len(loaded_ids)}<{self._context.required_loaded}"
        result = ScoopSkillResult(
            accepted=accepted,
            reason=reason,
            loaded_particle_ids=loaded_ids,
            steps=step_index,
            duration_s=step_index * float(self.task.step_dt),
            skill_name=self.name,
            diagnostics=raw,
        )
        self._expert = None
        return None, result


class LearnedScoopSkillAdapter(ScoopSkillPolicy):
    """Drop-in wrapper for learned policies (ACT / Diffusion / VLA) inside the
    local scoop window, paired with a physical lift-and-retention verifier.

    The learned policy only emits 4-DoF actions during the bounded local scoop
    window; once physical retention + lift clearance are verified (or the window
    times out), control immediately hands back to `FixedTransferPlanner`.
    """

    def __init__(
        self,
        task,
        policy_fn: Callable[[Any], Any],
        *,
        skill_name: str = "learned_local_scoop_policy",
        observation_fn: Callable[[Any, ScoopSkillContext, int], Any] | None = None,
        policy_reset_fn: Callable[[ScoopSkillContext], None] | None = None,
        retention_checker: Callable[[Any, ScoopSkillContext, int], tuple[bool, tuple[int, ...], dict]] | None = None,
        lift_boom_threshold_rad: float = 0.28,
        stable_hold_s: float = 0.50,
    ) -> None:
        self.task = task
        self.policy_fn = policy_fn
        self._skill_name = skill_name
        self.observation_fn = observation_fn
        self.policy_reset_fn = policy_reset_fn
        self.retention_checker = retention_checker
        self.lift_boom_threshold_rad = float(lift_boom_threshold_rad)
        self.stable_hold_s = float(stable_hold_s)
        self._context: ScoopSkillContext | None = None
        self._stable_ticks = 0
        self._last_loaded_ids: tuple[int, ...] = ()
        self._max_steps = 0

    @property
    def name(self) -> str:
        return self._skill_name

    def reset(self, context: ScoopSkillContext) -> None:
        self._context = context
        self._stable_ticks = 0
        self._last_loaded_ids = ()
        self._max_steps = max(1, round(context.max_duration_s / float(self.task.step_dt)))
        if self.policy_reset_fn is not None:
            self.policy_reset_fn(context)

    def _default_observation(self, context: ScoopSkillContext, step_index: int) -> Any:
        if hasattr(self.task, "_get_observations"):
            obs = self.task._get_observations()
            if isinstance(obs, dict) and "policy" in obs:
                return obs["policy"]
            return obs
        return {"trip_index": context.trip_index, "step_index": step_index}

    def _default_retention_check(
        self, context: ScoopSkillContext
    ) -> tuple[bool, tuple[int, ...], dict]:
        task = self.task
        boom = float(task.loader.data.joint_pos.torch[0, task.boom_joint_ids[0]])
        contained = (
            task._contained[0] & (~task._credited_delivery[0]) & (~task._in_hopper[0])
        )
        loaded_ids = tuple(int(i) for i in contained.nonzero().flatten().tolist())
        lifted = boom >= self.lift_boom_threshold_rad
        ready = lifted and (len(loaded_ids) >= context.required_loaded)
        return ready, loaded_ids, {"boom_rad": boom, "lifted": lifted}

    def step(self, step_index: int) -> tuple[Any | None, ScoopSkillResult | None]:
        if self._context is None:
            raise RuntimeError("LearnedScoopSkillAdapter.reset() must be called before step().")
        ctx = self._context
        step_dt = float(self.task.step_dt)
        required_hold_ticks = max(1, round(self.stable_hold_s / step_dt))

        if self.retention_checker is not None:
            ready, loaded_ids, diag = self.retention_checker(self.task, ctx, step_index)
        else:
            ready, loaded_ids, diag = self._default_retention_check(ctx)

        self._last_loaded_ids = tuple(int(i) for i in loaded_ids)
        self._stable_ticks = self._stable_ticks + 1 if ready else 0

        if self._stable_ticks >= required_hold_ticks:
            result = ScoopSkillResult(
                accepted=True,
                reason="learned_scoop_verified",
                loaded_particle_ids=self._last_loaded_ids,
                steps=step_index,
                duration_s=step_index * step_dt,
                skill_name=self.name,
                diagnostics={"stable_ticks": self._stable_ticks, **diag},
            )
            self._context = None
            return None, result

        if step_index >= self._max_steps:
            result = ScoopSkillResult(
                accepted=False,
                reason="learned_scoop_timeout",
                loaded_particle_ids=self._last_loaded_ids,
                steps=step_index,
                duration_s=step_index * step_dt,
                skill_name=self.name,
                diagnostics={"stable_ticks": self._stable_ticks, **diag},
            )
            self._context = None
            return None, result

        obs = (
            self.observation_fn(self.task, ctx, step_index)
            if self.observation_fn is not None
            else self._default_observation(ctx, step_index)
        )
        action = self.policy_fn(obs)
        return action, None


__all__ = [
    "ExpertScoopSkillAdapter",
    "LearnedScoopSkillAdapter",
    "ScoopSkillContext",
    "ScoopSkillPolicy",
    "ScoopSkillResult",
]
