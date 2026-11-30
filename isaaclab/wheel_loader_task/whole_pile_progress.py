"""CPU-only progress accounting for bounded, uninterrupted pile transfer."""

from __future__ import annotations

from dataclasses import dataclass, field


def uses_local_scoop(trip: int, explicit_trips: tuple[int, ...], *, repeat: bool) -> bool:
    """Keep the original prefix, optionally reuse its local skill from trip three."""
    return trip in explicit_trips or (repeat and trip >= 3)


@dataclass
class TransferProgress:
    inventory: int
    max_trips: int
    no_delivery_seconds: float
    stable_ids: set[int] = field(default_factory=set)
    delivered_ids: set[int] = field(default_factory=set)
    curve: list[dict] = field(default_factory=list)
    last_delivery_time_s: float = 0.0
    last_time_s: float = 0.0
    lost_delivery_ids: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.inventory < 1 or self.max_trips < 1 or self.no_delivery_seconds <= 0:
            raise ValueError("Transfer budgets must be positive.")

    def update(self, *, time_s: float, completed_trips: int, stable_ids: set[int],
               receiver_ids: set[int] | None = None) -> str | None:
        if time_s < self.last_time_s or completed_trips < 0:
            raise ValueError("Progress time and trip count must be nonnegative and time monotonic.")
        if not stable_ids.issubset(range(self.inventory)):
            raise ValueError("Stable delivery IDs must belong to the original inventory.")
        receiver_ids = stable_ids if receiver_ids is None else receiver_ids
        if not stable_ids.issubset(receiver_ids) or not receiver_ids.issubset(range(self.inventory)):
            raise ValueError("Stable material must physically remain inside the receiver.")
        self.last_time_s = time_s
        new_ids = stable_ids - self.delivered_ids
        # New deposits can briefly jostle settled material. This differs from
        # an earlier deposit physically leaving the receiver's capture volume.
        self.lost_delivery_ids.update(self.delivered_ids - receiver_ids)
        if new_ids:
            self.last_delivery_time_s = time_s
        if not self.curve or stable_ids != self.stable_ids or completed_trips != self.curve[-1]["completed_trips"]:
            self.curve.append({
                "time_s": round(time_s, 5), "completed_trips": completed_trips,
                "stable_delivered": len(stable_ids), "new_delivery_ids": sorted(new_ids),
                "lost_delivery_ids": sorted(self.lost_delivery_ids),
                "temporarily_unsettled_ids": sorted((self.delivered_ids & receiver_ids) - stable_ids),
            })
        self.delivered_ids.update(stable_ids)
        self.stable_ids = set(stable_ids)
        if self.lost_delivery_ids:
            return "previous_delivery_lost"
        # A full inventory is evaluated by the environment, including vehicle clearance.
        if len(stable_ids) == self.inventory:
            return None
        if completed_trips >= self.max_trips:
            return "productive_trip_budget_reached"
        if time_s - self.last_delivery_time_s >= self.no_delivery_seconds:
            return "stable_delivery_stagnation"
        return None

    def summary(self) -> dict:
        return {
            "initial_particles": self.inventory,
            "stable_delivered_particles": len(self.stable_ids),
            "transfer_fraction": len(self.stable_ids) / self.inventory,
            "maximum_productive_trips": self.max_trips,
            "no_delivery_budget_s": self.no_delivery_seconds,
            "seconds_since_last_delivery": round(self.last_time_s - self.last_delivery_time_s, 5),
            "lost_delivery_ids": sorted(self.lost_delivery_ids),
            "ever_stably_delivered_ids": sorted(self.delivered_ids),
            "temporarily_unsettled_ids": sorted(self.delivered_ids - self.stable_ids - self.lost_delivery_ids),
            "cumulative_delivery_curve": self.curve,
        }
