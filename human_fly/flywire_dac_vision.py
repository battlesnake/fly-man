"""Ego-centric 128-D visual scene encoder and obstacle-course scenarios for Stage 5 Phase 2.

Transforms local scene geometry (waypoint target, overhead low-clearance bar,
and lateral blocking pillar) into a smooth 128-D visual sensory vector for the
unmodified FlyWire upstream pathway (`S -> L_pre -> U`).

`scene_target_cmd4` computes target locomotion commands ONLY for offline Phase 2a
training supervision and closed-loop metric scoring; at runtime in Phase 2b and the
viewer, `FlyWireDACPolicy` receives strictly `vision_obs` (128-D) and proprioception.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

VISION_DIM = 128

_BEARING_CENTERS = np.linspace(-math.pi, math.pi, 16, endpoint=False, dtype=np.float32)
_DIST_CENTERS = np.array([0.25, 0.75, 1.5, 2.5, 4.0, 6.0, 9.0, 14.0], dtype=np.float32)
_BAR_DX_CENTERS = np.array([-0.5, 0.25, 1.0, 2.0], dtype=np.float32)
_BAR_H_CENTERS = np.array([0.45, 0.74, 0.90, 1.08], dtype=np.float32)
_OBS_DX_CENTERS = np.array([-0.2, 0.6, 1.5, 2.5], dtype=np.float32)
_OBS_DY_CENTERS = np.array([-0.75, -0.25, 0.25, 0.75], dtype=np.float32)
_FOURIER_FREQS = (1.0, 2.0, 4.0, 8.0)


def world_to_ego(
    wx: float | torch.Tensor,
    wy: float | torch.Tensor,
    pelvis_x: float | torch.Tensor,
    pelvis_y: float | torch.Tensor,
    c_h: float | torch.Tensor,
    s_h: float | torch.Tensor,
):
    """Project world XY coordinates into pelvis heading-aligned ego `(dx, dy)`."""
    rx = wx - pelvis_x
    ry = wy - pelvis_y
    dx = c_h * rx + s_h * ry
    dy = -s_h * rx + c_h * ry
    return dx, dy


def encode_egocentric_scene_128(
    *,
    goal_dx: torch.Tensor,
    goal_dy: torch.Tensor,
    pace_mode: torch.Tensor,
    bar_active: torch.Tensor,
    bar_dx: torch.Tensor,
    bar_dy: torch.Tensor,
    bar_h: torch.Tensor,
    obs_active: torch.Tensor,
    obs_dx: torch.Tensor,
    obs_dy: torch.Tensor,
    obs_r: torch.Tensor,
) -> torch.Tensor:
    """Encode batched ego-centric navigation/obstacle scene inputs into `(B, 128)` features."""
    dev = goal_dx.device
    dtype = torch.float32
    goal_dx = goal_dx.to(dtype)
    goal_dy = goal_dy.to(dtype)
    pace_mode = pace_mode.to(dtype)
    bar_active = bar_active.to(dtype)
    bar_dx = bar_dx.to(dtype)
    bar_dy = bar_dy.to(dtype)
    bar_h = bar_h.to(dtype)
    obs_active = obs_active.to(dtype)
    obs_dx = obs_dx.to(dtype)
    obs_dy = obs_dy.to(dtype)
    obs_r = obs_r.to(dtype)

    dist = torch.hypot(goal_dx, goal_dy).clamp_min(1e-6)
    dtheta = torch.atan2(goal_dy, goal_dx)
    in_goal = (dist < 0.45).to(dtype)

    # 1. Waypoint bearing von-Mises RFs (16) + 3 scalars = 19 dims
    b_centers = torch.as_tensor(_BEARING_CENTERS, device=dev, dtype=dtype).unsqueeze(0)
    bearing_rf = torch.exp(3.5 * (torch.cos(dtheta.unsqueeze(1) - b_centers) - 1.0))
    bearing_scalars = torch.stack((
        torch.cos(dtheta),
        torch.sin(dtheta),
        dtheta / math.pi,
    ), dim=1)

    # 2. Waypoint distance RBFs (8) + 5 pace/goal scalars = 13 dims
    d_centers = torch.as_tensor(_DIST_CENTERS, device=dev, dtype=dtype).unsqueeze(0)
    dist_rf = torch.exp(-((dist.unsqueeze(1) - d_centers) / (0.45 * d_centers + 0.35)).square())
    pace_scalars = torch.stack((
        (dist / 15.0).clamp(0.0, 1.5),
        in_goal,
        (pace_mode / 2.0).clamp(0.0, 1.2),
        (pace_mode < 0.1).to(dtype),
        (pace_mode >= 1.4).to(dtype),
    ), dim=1)

    # 3. Overhead low-clearance bar (7 scalars + 16 2D-RBFs = 23 dims)
    approaching_bar = ((bar_active > 0.5) & (bar_dx > -0.2) & (bar_dx < 2.2) & (bar_dy.abs() < 1.35)).to(dtype)
    under_bar = ((bar_active > 0.5) & (bar_dx > -0.60) & (bar_dx < 0.60) & (bar_dy.abs() < 1.25)).to(dtype)
    should_duck = ((bar_active > 0.5) & (bar_h < 0.90) & (bar_dx > -0.60) & (bar_dx < 1.80) & (bar_dy.abs() < 1.25)).to(dtype)
    bar_scalars = torch.stack((
        bar_active,
        (bar_dx / 6.0).clamp(-1.0, 2.0),
        (bar_dy / 3.0).clamp(-1.0, 1.0),
        ((bar_h - 0.92) / 0.25).clamp(-2.5, 2.0),
        approaching_bar,
        under_bar,
        should_duck,
    ), dim=1)
    bx_c = torch.as_tensor(_BAR_DX_CENTERS, device=dev, dtype=dtype)
    bh_c = torch.as_tensor(_BAR_H_CENTERS, device=dev, dtype=dtype)
    gx_b, gh_b = torch.meshgrid(bx_c, bh_c, indexing='ij')
    bar_rf = bar_active.unsqueeze(1) * torch.exp(
        -((bar_dx.unsqueeze(1) - gx_b.reshape(1, -1)) / 0.85).square()
        - ((bar_h.unsqueeze(1) - gh_b.reshape(1, -1)) / 0.08).square()
    )

    # 4. Lateral blocking pillar (9 scalars + 16 2D-RBFs = 25 dims)
    obs_blocking = ((obs_active > 0.5) & (obs_dx > -0.30) & (obs_dx < 2.20) & (obs_dy.abs() < (obs_r + 0.44))).to(dtype)
    pass_left = (obs_dy <= 0.02).to(dtype)
    pass_right = (obs_dy > 0.02).to(dtype)
    should_step_l = obs_blocking * pass_left
    should_step_r = obs_blocking * pass_right
    obs_scalars = torch.stack((
        obs_active,
        (obs_dx / 6.0).clamp(-1.0, 2.0),
        (obs_dy / 3.0).clamp(-1.0, 1.0),
        (obs_r / 0.6).clamp(0.0, 1.5),
        pass_left * obs_active,
        pass_right * obs_active,
        obs_blocking,
        should_step_l,
        should_step_r,
    ), dim=1)
    ox_c = torch.as_tensor(_OBS_DX_CENTERS, device=dev, dtype=dtype)
    oy_c = torch.as_tensor(_OBS_DY_CENTERS, device=dev, dtype=dtype)
    gx_o, gy_o = torch.meshgrid(ox_c, oy_c, indexing='ij')
    obs_rf = obs_active.unsqueeze(1) * torch.exp(
        -((obs_dx.unsqueeze(1) - gx_o.reshape(1, -1)) / 0.90).square()
        - ((obs_dy.unsqueeze(1) - gy_o.reshape(1, -1)) / 0.45).square()
    )

    # 5. Multi-frequency Fourier scene phase encodings (6 vars x 4 freqs x 2 = 48 dims)
    f_vars = torch.stack((
        dtheta / math.pi,
        (dist / 10.0).clamp(0.0, 1.5),
        (bar_active * (bar_dx / 3.0)).clamp(-1.5, 1.5),
        (bar_active * ((bar_h - 0.85) * 4.0)).clamp(-1.5, 1.5),
        (obs_active * (obs_dx / 3.0)).clamp(-1.5, 1.5),
        (obs_active * (obs_dy / 1.5)).clamp(-1.5, 1.5),
    ), dim=1)
    f_parts = []
    for freq in _FOURIER_FREQS:
        ang = math.pi * freq * f_vars
        f_parts.append(torch.sin(ang))
        f_parts.append(torch.cos(ang))
    fourier = torch.cat(f_parts, dim=1)

    vis = torch.cat((
        bearing_rf, bearing_scalars,
        dist_rf, pace_scalars,
        bar_scalars, bar_rf,
        obs_scalars, obs_rf,
        fourier,
    ), dim=1)
    if vis.shape[1] != VISION_DIM:
        raise RuntimeError(f'Expected VISION_DIM={VISION_DIM}, got {vis.shape[1]}')
    return vis


def scene_target_cmd4(
    *,
    goal_dx: torch.Tensor,
    goal_dy: torch.Tensor,
    pace_mode: torch.Tensor,
    bar_active: torch.Tensor,
    bar_dx: torch.Tensor,
    bar_dy: torch.Tensor,
    bar_h: torch.Tensor,
    obs_active: torch.Tensor,
    obs_dx: torch.Tensor,
    obs_dy: torch.Tensor,
    obs_r: torch.Tensor,
) -> torch.Tensor:
    """Oracle visual-to-command teacher `[v_fwd, v_lat, yaw_rate, height_cmd]` used ONLY for Phase 2 training."""
    dist = torch.hypot(goal_dx, goal_dy)
    dtheta = torch.atan2(goal_dy, goal_dx)
    in_goal = (dist < 0.45) | (pace_mode <= 0.05)

    yaw_raw = (1.05 * dtheta).clamp(-0.78, 0.78)
    turn_slow = torch.cos(dtheta).clamp(0.62, 1.0)
    dist_slow = (dist / 1.2).clamp(0.0, 1.0)
    vf_base = (1.05 * pace_mode * turn_slow * dist_slow).clamp(0.0, 1.95)
    sharp_turn = yaw_raw.abs() > 0.35
    vf_base = torch.where(sharp_turn, torch.minimum(vf_base, 0.92 - 0.18 * yaw_raw.abs()), vf_base)

    is_roll_bar = (bar_active > 0.5) & (bar_h < 0.58) & (bar_dy.abs() < 1.45)
    is_duck_bar = (bar_active > 0.5) & (bar_h >= 0.58) & (bar_h < 0.90) & (bar_dy.abs() < 1.45)
    is_rough_ground = (bar_active > 0.5) & (bar_h >= 0.90) & (bar_h < 0.98) & (bar_dy.abs() < 1.65)
    is_step_over = (bar_active > 0.5) & (bar_h >= 0.98) & (bar_dy.abs() < 1.65)
    # Staged barrier duck & rise: stay speed-regulated from pre-duck through full upright rise (-1.95 -> -1.25 m)
    bar_pre_w = torch.where(
        is_duck_bar & (bar_dx > -1.95) & (bar_dx < 4.60),
        torch.minimum(((4.60 - bar_dx) / 1.80).clamp(0.0, 1.0), ((bar_dx + 1.95) / 0.70).clamp(0.0, 1.0)),
        torch.zeros_like(vf_base),
    )
    bar_entry = ((2.35 - bar_dx) / 1.00).clamp(0.0, 1.0)
    bar_exit = ((bar_dx + 1.55) / 1.15).clamp(0.0, 1.0)
    duck_w = torch.where(is_duck_bar, torch.minimum(bar_entry, bar_exit), torch.zeros_like(vf_base))
    rough_w = torch.where(
        is_rough_ground,
        torch.minimum(((2.40 - bar_dx) / 0.85).clamp(0.0, 1.0), ((bar_dx + 0.65) / 0.50).clamp(0.0, 1.0)),
        torch.zeros_like(vf_base),
    )
    bar_step_exit = ((bar_dx + 0.65) / 0.35).clamp(0.0, 1.0)
    bar_step_entry = ((2.35 - bar_dx) / 0.85).clamp(0.0, 1.0)
    step_w = torch.where(
        is_step_over,
        torch.minimum(bar_step_entry, bar_step_exit),
        torch.zeros_like(vf_base),
    )
    roll_in_win = is_roll_bar & (bar_dx > -0.15) & (bar_dx < 1.08)
    roll_approach = is_roll_bar & (bar_dx >= -0.15) & (bar_dx < 3.80)
    height_cmd = torch.where(
        roll_in_win,
        torch.full_like(vf_base, -0.23),
        -0.16 * duck_w + 0.054 * step_w - 0.095 * rough_w,
    )
    vf_base = torch.where(roll_approach, torch.full_like(vf_base, 1.80), vf_base)
    vf_base = torch.where(bar_pre_w > 0.05, torch.minimum(vf_base, 1.05 - 0.35 * bar_pre_w), vf_base)
    vf_base = torch.where(rough_w > 0.05, torch.minimum(vf_base, 0.78 - 0.08 * rough_w), vf_base)
    vf_base = torch.where(step_w > 0.05, torch.minimum(vf_base, 0.80 - 0.14 * step_w), vf_base)

    obs_in_y = (obs_active > 0.5) & (obs_dy.abs() < (obs_r + 0.44)) & (~roll_approach)
    block_depth = ((obs_r + 0.44 - obs_dy.abs()) / (obs_r + 0.44)).clamp(0.0, 1.0)
    decel_w = torch.where(
        obs_in_y & (obs_dx > -0.40) & (obs_dx < 4.00),
        ((4.00 - obs_dx) / 1.90).clamp(0.0, 1.0) * block_depth,
        torch.zeros_like(vf_base),
    )
    vf_approach = torch.minimum(vf_base, 0.68 + (vf_base - 0.68) * (1.0 - decel_w))

    lat_entry = ((3.10 - obs_dx) / 1.50).clamp(0.0, 1.0)
    lat_exit = ((obs_dx + 0.45) / 0.60).clamp(0.0, 1.0)
    lat_w = torch.where(obs_in_y, torch.minimum(lat_entry, lat_exit) * block_depth, torch.zeros_like(obs_dy))
    pass_sign = torch.where(obs_dy <= 0.16, torch.ones_like(obs_dy), -torch.ones_like(obs_dy))
    v_lat = pass_sign * (0.55 * lat_w + 0.30 * block_depth * (lat_w > 0.05).float())
    v_lat = v_lat * (1.0 - 0.80 * step_w) * (1.0 - 0.80 * rough_w)
    vf_cmd = torch.where(lat_w > 0.15, vf_approach.clamp_max(0.72), vf_approach)
    vf_cmd = torch.where(roll_approach, torch.full_like(vf_cmd, 1.80), vf_cmd)

    bar_align = (bar_active > 0.5) & (bar_h < 0.90) & (bar_dx > 1.20) & (bar_dx < 5.20) & (bar_dy.abs() < 3.50)
    bar_theta = torch.atan2(bar_dy, bar_dx.clamp_min(0.60))
    bar_yaw = (1.35 * bar_theta).clamp(-0.78, 0.78)
    bar_align_w = torch.where(bar_align, ((5.20 - bar_dx) / 1.60).clamp(0.0, 1.0), torch.zeros_like(vf_base))
    no_obs = lat_w < 0.08
    # Zero lateral bar-centering while lowering CoM so braking+ducking stays planar and upright
    v_lat_bar = torch.zeros_like(vf_base)
    v_lat = torch.where(no_obs | roll_approach, v_lat_bar, v_lat)
    yaw_base = torch.where(bar_align & (no_obs | roll_approach), (1.0 - 0.80 * bar_align_w) * yaw_raw + (0.80 * bar_align_w) * bar_yaw, yaw_raw)
    yaw_cmd = yaw_base * (1.0 - 0.65 * lat_w) * (1.0 - 0.75 * duck_w) * (1.0 - 0.60 * step_w)
    v_lat = torch.where(roll_in_win, torch.zeros_like(v_lat), v_lat)
    yaw_cmd = torch.where(roll_in_win, torch.zeros_like(yaw_cmd), yaw_cmd)

    vf_cmd = torch.where(in_goal, torch.zeros_like(vf_cmd), vf_cmd)
    v_lat = torch.where(in_goal, torch.zeros_like(v_lat), v_lat)
    yaw_cmd = torch.where(in_goal, torch.zeros_like(yaw_cmd), yaw_cmd)
    height_cmd = torch.where(in_goal, torch.zeros_like(height_cmd), height_cmd)
    return torch.stack((vf_cmd, v_lat, yaw_cmd, height_cmd), dim=-1)


VISION_SCENARIO_SPECS: dict[str, dict[str, Any]] = {
    'vis-01-waypoint-slalom': dict(
        slug='vis-01-waypoint-slalom',
        title='Stage 5 Phase 2 · Autonomous Vision Waypoint Slalom (Zero Manual Clamping)',
        reason='Upstream FlyWire vision circuit S->L_pre->U fires binary triggers strictly from ego-centric waypoint bearing/distance to steer smoothly through 4 gates.',
        horizon_ticks=1000,
        pace_mode=1.0,
        waypoints=[(3.5, 0.0), (7.0, 2.6), (10.5, -1.8), (15.0, 0.0)],
        low_bars=[],
        pillars=[],
        pulses=[],
    ),
    'vis-02-low-bar-duck': dict(
        slug='vis-02-low-bar-duck',
        title='Stage 5 Phase 2 · Autonomous Vision Low-Bar Duck & Rise',
        reason='Approaching an overhead 1.56 m bar causes S->L_pre->U to trigger smooth U_height crouch (-0.16 m) cleanly before rising back to normal gait.',
        horizon_ticks=1000,
        pace_mode=1.0,
        waypoints=[(5.5, 0.0), (16.0, 0.0)],
        low_bars=[dict(x=4.5, y=0.0, height=0.76, bar_bottom_z=1.56, width_y=2.8, depth_x=0.22)],
        pillars=[],
        pulses=[],
    ),
    'vis-03-obstacle-sidestep-hit': dict(
        slug='vis-03-obstacle-sidestep-hit',
        title='Stage 5 Phase 2 · Autonomous Vision Pillar Sidestep + 135 N Swatter Strike',
        reason='Visually detects a 0.45 m pillar at 3.6 m, triggers U_lat pure sideways strafe to clear it, and survives a 135 N torso swatter strike at t=10 s.',
        horizon_ticks=1000,
        pace_mode=1.0,
        waypoints=[(15.0, 0.0)],
        low_bars=[],
        pillars=[dict(x=3.6, y=0.06, radius=0.45)],
        pulses=[dict(start_tick=500, duration_ticks=8, body='thoracic1', force=[125.0, 50.0, 0.0])],
    ),
    'vis-04-full-obstacle-course': dict(
        slug='vis-04-full-obstacle-course',
        title='Stage 10 · Full Obstacle Course (Solid Corridor Curb -> Pillar -> Low Bar -> Guarded Step)',
        reason='End-to-end S->L_pre->U->H->L_post->M: crosses a corridor-flanked floor curb, sidesteps a solid 0.42 m pillar, pre-decelerates and rises cleanly across a solid 1.56 m bar, and ascends a corridor-guarded 8 cm step within 30 s.',
        horizon_ticks=1500,
        pace_mode=1.05,
        waypoints=[(7.4, 0.0), (11.2, 0.0), (14.8, 0.0)],
        low_bars=[dict(x=9.6, y=0.0, height=0.76, bar_bottom_z=1.56, width_y=2.8, depth_x=0.22)],
        pillars=[
            dict(x=2.3, y=-1.45, radius=0.42),
            dict(x=2.3, y=1.45, radius=0.42),
            dict(x=4.2, y=0.08, radius=0.42),
            dict(x=11.8, y=-1.40, radius=0.42),
            dict(x=11.8, y=1.40, radius=0.42),
            dict(x=12.6, y=-1.40, radius=0.42),
            dict(x=12.6, y=1.40, radius=0.42),
        ],
        steps=[dict(x=12.4, y=0.0, z_top=0.08, size_x=1.10, size_y=2.20, size_z=0.08)],
        debris=[dict(x=2.3, y=0.0, size_x=0.22, size_y=2.30, size_z=0.075)],
        banana_peels=[dict(x=6.2, y=-0.38, radius=0.18, avoid=True)],
        rollers=[dict(x=11.0, y=-0.25, radius=0.055, length=0.84)],
        landmines=[],
        pulses=[],
    ),
    'vis-05-stairs-up-down': dict(
        slug='vis-05-stairs-up-down',
        title='Stage 10 · Steeper Multi-Level Steps Up & Down + Corridor-Walled Debris',
        reason='Climbs 4 steeper 10 cm risers up to 0.38 m, descends cleanly back to flat ground, steps over a corridor-walled debris curb (no bypass), and ascends a second 0.30 m staircase.',
        horizon_ticks=1400,
        pace_mode=0.95,
        waypoints=[(5.9, 0.0), (11.1, 0.0), (16.5, 0.0)],
        low_bars=[],
        pillars=[
            dict(x=11.1, y=-1.45, radius=0.42),
            dict(x=11.1, y=1.45, radius=0.42),
        ],
        steps=[
            dict(x=2.6, y=0.0, z_top=0.08, size_x=1.10, size_y=2.80, size_z=0.08),
            dict(x=3.7, y=0.0, z_top=0.18, size_x=1.10, size_y=2.80, size_z=0.18),
            dict(x=4.8, y=0.0, z_top=0.28, size_x=1.10, size_y=2.80, size_z=0.28),
            dict(x=5.9, y=0.0, z_top=0.38, size_x=1.10, size_y=2.80, size_z=0.38),
            dict(x=7.0, y=0.0, z_top=0.28, size_x=1.10, size_y=2.80, size_z=0.28),
            dict(x=8.1, y=0.0, z_top=0.18, size_x=1.10, size_y=2.80, size_z=0.18),
            dict(x=9.2, y=0.0, z_top=0.08, size_x=1.10, size_y=2.80, size_z=0.08),
            dict(x=13.0, y=0.0, z_top=0.10, size_x=1.10, size_y=2.80, size_z=0.10),
            dict(x=14.1, y=0.0, z_top=0.20, size_x=1.10, size_y=2.80, size_z=0.20),
            dict(x=15.2, y=0.0, z_top=0.30, size_x=1.10, size_y=2.80, size_z=0.30),
        ],
        debris=[dict(x=11.1, y=0.0, size_x=0.22, size_y=2.20, size_z=0.08)],
        banana_peels=[],
        rollers=[],
        landmines=[],
        pulses=[],
    ),
    'vis-06-debris-gauntlet': dict(
        slug='vis-06-debris-gauntlet',
        title='Stage 6 · Floor Debris Gauntlet (Banana Peel, Roller, Curbs & Landmines)',
        reason='Navigates heterogeneous floor hazards: wooden curb, slick banana peel, physics-coupled rolling cylinder, armed pressure landmines (one avoided, one close to path), and end step.',
        horizon_ticks=1000,
        pace_mode=0.95,
        waypoints=[(6.0, 0.0), (11.5, 0.0), (15.5, 0.0)],
        low_bars=[],
        pillars=[],
        steps=[dict(x=13.5, y=0.0, z_top=0.08, size_x=1.10, size_y=2.80, size_z=0.08)],
        debris=[
            dict(x=2.8, y=0.0, size_x=0.22, size_y=1.20, size_z=0.075),
            dict(x=10.4, y=0.15, size_x=0.22, size_y=1.20, size_z=0.075),
        ],
        banana_peels=[
            dict(x=4.6, y=0.04, radius=0.18, avoid=True),
            dict(x=11.9, y=-0.08, radius=0.18, avoid=False),
        ],
        rollers=[
            dict(x=6.4, y=0.0, radius=0.055, length=0.84),
            dict(x=9.0, y=-0.10, radius=0.055, length=0.84),
        ],
        landmines=[
            dict(x=7.7, y=0.06, radius=0.15, avoid=True),
            dict(x=5.6, y=0.0, radius=0.15, avoid=False),
        ],
        pulses=[],
    ),
    'vis-06b-corridor-debris': dict(
        slug='vis-06b-corridor-debris',
        title='Stage 10 · Corridor-Walled Debris Gauntlet (Solid Pillars & Full-Width Curbs)',
        reason='Physically solid corridor pillars at y=+-1.35 m block bypass routes, forcing vision S->L_pre->U->H->L_post->M to step cleanly over full-width floor curbs and a final 8 cm step.',
        horizon_ticks=1000,
        pace_mode=0.95,
        waypoints=[(5.5, 0.0), (10.5, 0.0), (15.0, 0.0)],
        low_bars=[],
        pillars=[
            dict(x=2.6, y=-1.35, radius=0.42), dict(x=2.6, y=1.35, radius=0.42),
            dict(x=5.2, y=-1.35, radius=0.42), dict(x=5.2, y=1.35, radius=0.42),
            dict(x=7.8, y=-1.35, radius=0.42), dict(x=7.8, y=1.35, radius=0.42),
            dict(x=10.4, y=-1.35, radius=0.42), dict(x=10.4, y=1.35, radius=0.42),
            dict(x=13.0, y=-1.35, radius=0.42), dict(x=13.0, y=1.35, radius=0.42),
        ],
        steps=[dict(x=13.0, y=0.0, z_top=0.08, size_x=1.10, size_y=2.20, size_z=0.08)],
        debris=[
            dict(x=2.6, y=0.0, size_x=0.22, size_y=2.30, size_z=0.075),
            dict(x=6.4, y=0.0, size_x=0.22, size_y=2.30, size_z=0.075),
            dict(x=10.2, y=0.0, size_x=0.22, size_y=2.30, size_z=0.075),
        ],
        banana_peels=[],
        rollers=[],
        landmines=[],
        pulses=[],
    ),
    'vis-07-knockdown-getup': dict(
        slug='vis-07-knockdown-getup',
        title='Stage 10 · Heavy Knockdown -> Physical Flat-Floor Get-Up -> Continue Walking',
        reason='Receives a heavy knockdown swatter strike (-340 N at t=3.2 s) causing a flat-floor fall, physically stands back up with zero assist within 6 s, and resumes walking through a second strike.',
        horizon_ticks=1250,
        pace_mode=1.0,
        waypoints=[(7.0, 0.0), (15.0, 0.0)],
        low_bars=[],
        pillars=[],
        steps=[],
        debris=[],
        banana_peels=[],
        rollers=[],
        landmines=[],
        pulses=[
            dict(start_tick=160, duration_ticks=14, body='thoracic1', force=[-340.0, -110.0, 0.0]),
            dict(start_tick=720, duration_ticks=8, body='head_neck', force=[180.0, 90.0, 0.0]),
        ],
    ),
    'vis-08-rough-rock-field': dict(
        slug='vis-08-rough-rock-field',
        title='Stage 10 · Corridor Rough Rock Field (Lowered CoM + Proprioceptive Balance)',
        reason='Cues athletic lowered CoM (height -0.095 m) entering a corridor of 18 tilted irregular rock slabs while proprioception P->L_prop->M absorbs sudden ankle/knee pitch disturbances.',
        horizon_ticks=1250,
        pace_mode=0.90,
        waypoints=[(7.0, 0.0), (14.5, 0.0)],
        low_bars=[],
        pillars=[
            dict(x=3.0, y=-1.40, radius=0.42), dict(x=3.0, y=1.40, radius=0.42),
            dict(x=6.0, y=-1.40, radius=0.42), dict(x=6.0, y=1.40, radius=0.42),
            dict(x=9.0, y=-1.40, radius=0.42), dict(x=9.0, y=1.40, radius=0.42),
            dict(x=12.0, y=-1.40, radius=0.42), dict(x=12.0, y=1.40, radius=0.42),
        ],
        rocks=[
            dict(x=2.7 + 0.48 * i, y=((-0.55 + 0.275 * ((i * 3) % 5))), z_top=(0.055 + 0.015 * (i % 4)), roll=(0.12 if i % 2 == 0 else -0.10), pitch=(0.10 if i % 3 == 0 else -0.12), yaw=(0.35 * i))
            for i in range(18)
        ],
        rough_zones=[dict(x_lo=2.2, x_hi=11.6)],
        pulses=[],
    ),
    'vis-09-loose-rock-scree': dict(
        slug='vis-09-loose-rock-scree',
        title='Stage 10 · Corridor Dynamic Loose-Rock Scree (Touch & Reactive Balance)',
        reason='Combines fixed base rocks with 8 physics-coupled free-joint loose rocks that shift underfoot, forcing athletic lowered CoM and reactive proprioceptive P->L_prop->M balance.',
        horizon_ticks=1250,
        pace_mode=0.88,
        waypoints=[(7.0, 0.0), (14.5, 0.0)],
        low_bars=[],
        pillars=[
            dict(x=3.0, y=-1.40, radius=0.42), dict(x=3.0, y=1.40, radius=0.42),
            dict(x=6.2, y=-1.40, radius=0.42), dict(x=6.2, y=1.40, radius=0.42),
            dict(x=9.4, y=-1.40, radius=0.42), dict(x=9.4, y=1.40, radius=0.42),
            dict(x=12.4, y=-1.40, radius=0.42), dict(x=12.4, y=1.40, radius=0.42),
        ],
        rocks=[
            dict(x=2.8 + 0.85 * i, y=(-0.44 if i % 2 == 0 else 0.44), z_top=(0.055 + 0.012 * (i % 3)), roll=(0.08 if i % 2 else -0.09), pitch=(-0.08 if i % 3 else 0.09), yaw=(0.4 * i))
            for i in range(10)
        ],
        loose_rocks=[
            dict(x=3.2 + 0.90 * i, y=(-0.26 + 0.16 * (i % 4)), yaw=(0.45 * i))
            for i in range(8)
        ],
        banana_peels=[dict(x=4.8, y=-0.38, radius=0.18, avoid=True)],
        rollers=[dict(x=7.6, y=0.0, radius=0.055, length=0.84)],
        rough_zones=[dict(x_lo=2.2, x_hi=11.6)],
        pulses=[],
    ),
    'vis-10-corridor-double-bar-roll': dict(
        slug='vis-10-corridor-double-bar-roll',
        title='Stage 10 · Corridor Double-Bar Dive/Roll & Continue',
        reason='Physically solid corridor walls + solid [0.32 m, 1.25 m] upper/lower bars force a genuine forward dive/roll through the aperture, then rolling out or physically standing back up to continue walking.',
        horizon_ticks=1250,
        pace_mode=1.15,
        roll_grace_s=6.0,
        waypoints=[(6.5, 0.0), (14.5, 0.0)],
        low_bars=[dict(x=4.8, y=0.0, height=0.45, bar_bottom_z=1.25, lower_bar_top_z=0.32, width_y=2.8, depth_x=0.22, is_roll_gate=True)],
        pillars=[
            dict(x=2.6, y=-1.35, radius=0.42), dict(x=2.6, y=1.35, radius=0.42),
            dict(x=4.8, y=-1.35, radius=0.42), dict(x=4.8, y=1.35, radius=0.42),
            dict(x=7.0, y=-1.35, radius=0.42), dict(x=7.0, y=1.35, radius=0.42),
        ],
        pulses=[],
    ),
}


def eval_vision_scenario_step(
    scenario: dict[str, Any],
    *,
    pelvis_xy: np.ndarray,
    c_h: float,
    s_h: float,
    origin_xy: np.ndarray,
    origin_ch: float,
    origin_sh: float,
    wp_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any], int]:
    """Compute `(vis_128, oracle_cmd4, info, next_wp_idx)` for one live scenario tick."""
    rel_x = float(pelvis_xy[0] - origin_xy[0])
    rel_y = float(pelvis_xy[1] - origin_xy[1])
    # Coordinates in the episode's initial forward/left frame
    loc_x = origin_ch * rel_x + origin_sh * rel_y
    loc_y = -origin_sh * rel_x + origin_ch * rel_y

    wps = scenario['waypoints']
    wp_idx = min(wp_idx, len(wps) - 1)
    wx_loc, wy_loc = wps[wp_idx]
    if (math.hypot(wx_loc - loc_x, wy_loc - loc_y) < 1.05 or loc_x > wx_loc + 1.00) and wp_idx < len(wps) - 1:
        wp_idx += 1
        wx_loc, wy_loc = wps[wp_idx]

    # Transform episode-local point back to world XY, then into live pelvis ego frame
    def _loc_to_ego(lx: float, ly: float) -> tuple[float, float]:
        world_x = float(origin_xy[0]) + origin_ch * lx - origin_sh * ly
        world_y = float(origin_xy[1]) + origin_sh * lx + origin_ch * ly
        return world_to_ego(world_x, world_y, float(pelvis_xy[0]), float(pelvis_xy[1]), c_h, s_h)

    gdx, gdy = _loc_to_ego(wx_loc, wy_loc)

    # Nearest low bar / double-bar roll gate / step-over elevation cue in local frame
    bar_act, bdx, bdy, bh, bar_half_w = 0.0, 12.0, 0.0, 2.0, 1.2
    bar_roll_gate = False
    bar_bot_z, bar_low_z, bar_loc_x = 1.56, 0.0, 0.0
    for bar in scenario.get('low_bars', ()):
        is_rg = bool(bar.get('is_roll_gate', False) or bar.get('lower_bar_top_z', 0.0) > 0.0)
        if is_rg and loc_x > float(bar['x']) + 0.15:
            continue
        ex, ey = _loc_to_ego(float(bar['x']), float(bar['y']))
        if -1.95 <= ex <= 6.0 and (not bar_act or abs(ex) < abs(bdx)):
            bar_act, bdx, bdy, bh = 1.0, ex, ey, float(bar['height'])
            bar_half_w = 0.5 * float(bar.get('width_y', 2.4))
            bar_roll_gate = bool(bar.get('is_roll_gate', False) or bar.get('lower_bar_top_z', 0.0) > 0.0)
            bar_bot_z = float(bar.get('bar_bottom_z', 1.56))
            bar_low_z = float(bar.get('lower_bar_top_z', 0.0))
            bar_loc_x = float(bar['x'])
    if bar_act < 0.5:
        for obj_key in ('steps', 'debris'):
            for it in scenario.get(obj_key, ()):
                ex, ey = _loc_to_ego(float(it['x']), float(it['y']))
                half_x = 0.5 * float(it.get('size_x', 0.30))
                ex_front = ex - half_x
                ex_back = ex + half_x
                wide_step = (obj_key == 'steps') and (float(it.get('size_y', 1.2)) >= 1.8)
                # For wide platforms (e.g. stairs/corridor steps), trigger step-over only near the rising edge
                in_win = (-0.35 <= ex_front <= 1.35) if wide_step else (ex_back >= -0.25 and ex_front <= 2.35)
                if in_win and abs(ey) < 1.65:
                    ex_eff = max(0.25, ex_front) if ex_front > 0.0 else max(-0.20, ex_front)
                    if (not bar_act) or abs(ex_eff) < abs(bdx):
                        bar_act, bdx, bdy, bh = 1.0, ex_eff, ey, 1.08

    if bar_act < 0.5:
        for rz in scenario.get('rough_zones', ()):
            x_lo = float(rz['x_lo'])
            x_hi = float(rz['x_hi'])
            if (x_lo - 1.50) <= loc_x <= (x_hi + 0.40):
                bdx_r = max(0.35, x_lo - loc_x) if loc_x < x_lo else 0.50
                bar_act, bdx, bdy, bh = 1.0, bdx_r, 0.0, 0.92
                break

    # Nearest blocking pillar or avoidable floor hazard (prioritize hazards actually near path y)
    obs_act, odx, ody, orad = 0.0, 12.0, 0.0, 0.0
    obs_blocking = False
    for pil in scenario.get('pillars', ()):
        ex, ey = _loc_to_ego(float(pil['x']), float(pil['y']))
        prad = float(pil['radius'])
        if -0.8 <= ex <= 6.0:
            is_blk = abs(ey) < (prad + 0.44)
            better = (not obs_act) or (is_blk and not obs_blocking) or ((is_blk == obs_blocking) and (abs(ex), abs(ey)) < (abs(odx), abs(ody)))
            if better:
                obs_act, odx, ody, orad, obs_blocking = 1.0, ex, ey, prad, is_blk
    for haz_key in ('banana_peels', 'landmines', 'rollers'):
        for hz in scenario.get(haz_key, ()):
            if not hz.get('avoid', True):
                continue
            ex, ey = _loc_to_ego(float(hz['x']), float(hz['y']))
            rad_base = 0.45 if haz_key == 'rollers' else max(0.42, float(hz.get('radius', 0.18)) + 0.24)
            if -0.5 <= ex <= 5.5:
                is_blk = abs(ey) < (rad_base + 0.72)
                better = (not obs_act) or (is_blk and not obs_blocking) or ((is_blk == obs_blocking) and (abs(ex), abs(ey)) < (abs(odx), abs(ody)))
                if better:
                    obs_act, odx, ody, orad, obs_blocking = 1.0, ex, ey, rad_base, is_blk

    real_goal_dist = math.hypot(gdx, gdy)
    at_finish = (wp_idx == len(wps) - 1) and (real_goal_dist < 0.85 or loc_x >= wx_loc - 0.35)
    pace = 0.0 if at_finish else float(scenario.get('pace_mode', 1.0))
    vis_gdx, vis_gdy = (0.15, 0.0) if at_finish else (gdx, gdy)
    kw = dict(
        goal_dx=torch.tensor([vis_gdx], dtype=torch.float32),
        goal_dy=torch.tensor([vis_gdy], dtype=torch.float32),
        pace_mode=torch.tensor([pace], dtype=torch.float32),
        bar_active=torch.tensor([bar_act], dtype=torch.float32),
        bar_dx=torch.tensor([bdx], dtype=torch.float32),
        bar_dy=torch.tensor([bdy], dtype=torch.float32),
        bar_h=torch.tensor([bh], dtype=torch.float32),
        obs_active=torch.tensor([obs_act], dtype=torch.float32),
        obs_dx=torch.tensor([odx], dtype=torch.float32),
        obs_dy=torch.tensor([ody], dtype=torch.float32),
        obs_r=torch.tensor([orad], dtype=torch.float32),
    )
    vis_128 = encode_egocentric_scene_128(**kw)
    cmd4 = scene_target_cmd4(**kw)
    under_bar_now = bool(bar_act > 0.5 and -0.45 <= bdx <= 0.45 and abs(bdy) < bar_half_w)
    in_roll_zone = any(
        bool(b.get('is_roll_gate', False) or b.get('lower_bar_top_z', 0.0) > 0.0)
        and (float(b['x']) - 1.80 <= loc_x <= float(b['x']) + 2.50)
        and abs(loc_y - float(b['y'])) < 0.5 * float(b.get('width_y', 2.4))
        for b in scenario.get('low_bars', ())
    )
    min_pil_clear = float(math.hypot(odx, ody) - orad) if obs_act > 0.5 else 9.9
    info = dict(
        loc_x=loc_x, loc_y=loc_y, wp_idx=wp_idx, goal_dist=real_goal_dist,
        under_bar=under_bar_now, in_roll_zone=in_roll_zone,
        bar_bottom_z=bar_bot_z, lower_bar_top_z=bar_low_z, bar_loc_x=bar_loc_x,
        min_pil_clear=min_pil_clear,
        bar_world=(
            float(origin_xy[0]) + origin_ch * float(scenario['low_bars'][0]['x']) - origin_sh * float(scenario['low_bars'][0]['y']),
            float(origin_xy[1]) + origin_sh * float(scenario['low_bars'][0]['x']) + origin_ch * float(scenario['low_bars'][0]['y']),
        ) if scenario.get('low_bars') else None,
        pil_world=(
            float(origin_xy[0]) + origin_ch * float(scenario['pillars'][0]['x']) - origin_sh * float(scenario['pillars'][0]['y']),
            float(origin_xy[1]) + origin_sh * float(scenario['pillars'][0]['x']) + origin_ch * float(scenario['pillars'][0]['y']),
        ) if scenario.get('pillars') else None,
    )
    return vis_128, cmd4, info, wp_idx
