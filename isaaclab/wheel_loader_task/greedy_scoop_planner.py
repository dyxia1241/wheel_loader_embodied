"""Deterministic, material-dependent cut plans for repeated whole-pile transfer."""

import math

from .granular_multicycle_layout import FEED_BACK_WALL_CENTER, FEED_BACK_WALL_SIZE
from .pile_cut_selection import source_support_height


def rear_wall_cut_boundary():
    """Reserve 30 cm between the cutting edge and the actual rear wall."""
    return FEED_BACK_WALL_CENTER[0] - FEED_BACK_WALL_SIZE[0] / 2 - .30


def source_entry_ready(root_x, rear_heading, front_heading, steering, minimum_y, maximum_y):
    """A physical entry-pose gate, independent of the remaining-pile centroid."""
    return (-1.5 <= root_x <= .2 and abs(rear_heading) <= .20 and abs(front_heading) <= .15
        and abs(steering) <= .30 and max(abs(minimum_y), abs(maximum_y)) <= 1.70)

def plan_greedy_cut(positions, *, maximum_cut_x_m=None, support_height=source_support_height):
    boundary = rear_wall_cut_boundary()
    cap = boundary if maximum_cut_x_m is None else maximum_cut_x_m
    if not math.isfinite(cap) or not 8.1 <= cap <= boundary + 1e-9:
        raise ValueError("A configured cut limit must stay in front of the physical rear wall.")
    cap = min(cap, boundary)
    low = [(float(x), float(y), float(z)) for x, y, z in positions
        if all(math.isfinite(v) for v in (x, y, z)) and 5.6 <= x <= boundary + .30 and abs(y) <= 1.70
        and .03 <= z - support_height(x) <= 1.0]
    if not low:
        return {"feasible": False, "reason": "no_supported_source_material", "candidate_count": 0}
    xs = sorted(x for x, _, _ in low)
    rear = xs[math.ceil(.90 * (len(xs) - 1))]
    target = min(cap, max(7.3, xs[-1] + .30))
    scores = [{"lane_y_m": y, "count": sum(target - 1.6 <= x <= target + .5 and abs(py-y) <= 1.15
        for x, py, _ in low)} for y in (-.20, 0.0, .20)]
    best = max(scores, key=lambda r: (r["count"], -abs(r["lane_y_m"])))
    return {"feasible": True, "reason": "deepest_supported_material_with_physical_wall_boundary",
        "candidate_count": len(low), "rear_material_quantile_x_m": rear,
        "rear_material_maximum_x_m": xs[-1], "target_x_m": target,
        "maximum_cut_x_m": cap, "explicit_depth_limit": maximum_cut_x_m,
        "physical_rear_wall_boundary_x_m": boundary,
        "lane_y_m": best["lane_y_m"], "lane_scores": scores,
        "material_beyond_cut_limit": sum(x > cap for x, _, _ in low)}
