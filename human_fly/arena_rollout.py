"""Canonical Stage 14 arena course scoring and rollout utilities shared by eval & viewer."""
from __future__ import annotations

from typing import Any


DEFAULT_COURSE_TIME_TARGETS_S: dict[str, float] = {
    'vis-01-waypoint-slalom': 24.0,
    'vis-02-low-bar-duck': 27.0,
    'vis-03-obstacle-sidestep-hit': 22.0,
    'vis-04-full-obstacle-course': 32.0,
    'vis-05-stairs-up-down': 28.0,
    'vis-06-debris-gauntlet': 28.0,
    'vis-06b-corridor-debris': 28.0,
    'vis-07-knockdown-getup': 29.0,
    'vis-08-rough-rock-field': 34.0,
    'vis-09-loose-rock-scree': 34.0,
    'vis-10-corridor-double-bar-roll': 24.0,
    'vis-11-curved-hills': 27.0,
    'vis-12-turn-gauntlet': 38.0,
    'vis-13-scurve-marathon': 46.0,
    'vis-14-bottomless-pit-ledge': 28.0,
    'vis-15-sarlacc-pit-gauntlet': 28.0,
    'vis-16-wallmine-maze-sprint': 24.0,
    'vis-17-ultimate-kitchen-sink-gauntlet': 44.0,
    'vis-18-hazard-combos-gauntlet': 38.0,
    'vis-19-multipath-labyrinth-60s': 56.0,
}

WALL_MINE_BODY_NAMES: tuple[str, ...] = (
    'pelvis', 'thoracic1', 'hand_r', 'hand_l',
    'humerus_r', 'humerus_l', 'ulna_r', 'ulna_l', 'head_neck',
    'femur_r', 'femur_l', 'tibia_r', 'tibia_l',
)
MINE_CONTACT_BODY_NAMES = WALL_MINE_BODY_NAMES


def scenario_time_target_s(scenario: dict[str, Any]) -> float:
    """Return calibrated time target in seconds for any Stage 13/14 vision scenario."""
    if 'time_target_s' in scenario and scenario['time_target_s'] is not None:
        return float(scenario['time_target_s'])
    return float(DEFAULT_COURSE_TIME_TARGETS_S.get(str(scenario.get('slug', '')), 30.0))


def compute_course_score(
    *,
    pace_tier: str,
    time_target_s: float,
    survived_s: float,
    completed_finish: bool,
    fall_penalty: float,
    mines_triggered: int,
    pit_or_sarlacc_death: bool,
    unrecovered_falls: int = 0,
) -> float:
    """Canonical 3-tier pace course score (single-counted pit/Sarlacc death, no double fall penalty)."""
    # Avoid double-counting: if pit/Sarlacc death caused termination, cap fall_penalty contribution so death is -12 once
    eff_fall_pen = float(fall_penalty)
    if pit_or_sarlacc_death and unrecovered_falls > 0:
        eff_fall_pen = max(0.0, eff_fall_pen - 10.5)
    t_bonus = float(max(-5.0, min(10.0, float(time_target_s) - float(survived_s)))) if completed_finish else 0.0
    fin_bonus = 20.0 if completed_finish else 0.0
    return round(
        fin_bonus
        + t_bonus
        - eff_fall_pen
        - 6.0 * int(mines_triggered)
        - (12.0 if pit_or_sarlacc_death else 0.0),
        2,
    )
