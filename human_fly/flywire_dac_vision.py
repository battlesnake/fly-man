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

from human_fly.terrain_arena import compute_hazard_gaze_cue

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
        (pace_mode >= 1.20).to(dtype),
    ), dim=1)

    # 3. Overhead low-clearance bar & double-bar roll gate (7 scalars + 16 2D-RBFs = 23 dims)
    approaching_bar = ((bar_active > 0.5) & (bar_dx > -0.2) & (bar_dx < 2.2) & (bar_dy.abs() < 1.35)).to(dtype)
    roll_win_sig = ((bar_active > 0.5) & (bar_h < 0.58) & (bar_dx > -0.15) & (bar_dx < 1.35) & (bar_dy.abs() < 1.35)).to(dtype)
    should_duck = ((bar_active > 0.5) & (bar_h >= 0.58) & (bar_h < 0.90) & (bar_dx > -0.60) & (bar_dx < 1.80) & (bar_dy.abs() < 1.25)).to(dtype)
    bar_scalars = torch.stack((
        bar_active,
        (bar_dx / 6.0).clamp(-1.0, 2.0),
        (bar_dy / 3.0).clamp(-1.0, 1.0),
        ((bar_h - 0.92) / 0.25).clamp(-2.5, 2.0),
        approaching_bar,
        roll_win_sig,
        should_duck,
    ), dim=1)
    bx_c = torch.as_tensor(_BAR_DX_CENTERS, device=dev, dtype=dtype)
    bh_c = torch.as_tensor(_BAR_H_CENTERS, device=dev, dtype=dtype)
    gx_b, gh_b = torch.meshgrid(bx_c, bh_c, indexing='ij')
    bar_rf = bar_active.unsqueeze(1) * torch.exp(
        -((bar_dx.unsqueeze(1) - gx_b.reshape(1, -1)) / 0.85).square()
        - ((bar_h.unsqueeze(1) - gh_b.reshape(1, -1)) / 0.08).square()
    )

    # 4. Lateral blocking pillar / pit / Sarlacc (9 scalars + 16 2D-RBFs = 25 dims)
    obs_blocking = ((obs_active > 0.5) & (obs_dx > -0.30) & (obs_dx < 2.20) & (obs_dy.abs() < (obs_r + 0.44))).to(dtype)
    pass_left = (obs_dy <= 0.16).to(dtype)
    pass_right = (obs_dy > 0.16).to(dtype)
    should_step_l = obs_blocking * pass_left
    should_step_r = obs_blocking * pass_right
    obs_scalars = torch.stack((
        obs_active,
        (obs_dx / 6.0).clamp(-1.0, 2.0),
        (obs_dy / 3.0).clamp(-1.0, 1.0),
        (obs_r / 0.6).clamp(0.0, 3.0),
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
    roll_in_win = is_roll_bar & (bar_dx > -0.15) & (bar_dx < 1.35)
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
        obs_in_y & (obs_dx > -0.35) & (obs_dx < 3.40),
        ((3.40 - obs_dx) / 1.80).clamp(0.0, 1.0) * block_depth,
        torch.zeros_like(vf_base),
    )
    # Curved-arc path planning: keep brisk forward stride and arc around mid-range obstacles (1.5..4.6 m)
    # instead of slowing to tiny crab-steps; reserve crisp sideways strafe for close-range (< 1.85 m) dodges.
    vf_approach = torch.minimum(vf_base, 0.80 + (vf_base - 0.80) * (1.0 - decel_w))
    arc_entry = ((4.60 - obs_dx) / 1.50).clamp(0.0, 1.0)
    arc_exit = ((obs_dx - 0.90) / 0.70).clamp(0.0, 1.0)
    arc_w = torch.where(obs_in_y, torch.minimum(arc_entry, arc_exit) * block_depth, torch.zeros_like(obs_dy))

    lat_entry = ((2.45 - obs_dx) / 1.05).clamp(0.0, 1.0)
    lat_exit = ((obs_dx + 0.40) / 0.55).clamp(0.0, 1.0)
    lat_w = torch.where(obs_in_y, torch.minimum(lat_entry, lat_exit) * block_depth, torch.zeros_like(obs_dy))
    pass_sign = torch.where(obs_dy <= 0.16, torch.ones_like(obs_dy), -torch.ones_like(obs_dy))
    v_lat = pass_sign * (0.52 * lat_w + 0.24 * block_depth * (lat_w > 0.08).float())
    # Only damp lateral avoidance during step-over when the hazard is behind the step, never when a close floor hazard is right ahead
    obs_priority = obs_in_y & (obs_dx > -0.35) & (obs_dx < 2.60) & ((bar_active < 0.5) | (obs_dx < bar_dx + 0.45))
    step_lat_damp = torch.where(obs_priority, 0.20 * step_w, 0.85 * step_w)
    v_lat = v_lat * (1.0 - step_lat_damp) * (1.0 - 0.75 * rough_w)
    vf_cmd = torch.where(lat_w > 0.15, vf_approach.clamp_max(0.84), vf_approach)
    vf_cmd = torch.where(roll_approach, torch.full_like(vf_cmd, 1.80), vf_cmd)

    bar_align = (bar_active > 0.5) & (bar_h < 0.90) & (bar_dx > 1.20) & (bar_dx < 5.20) & (bar_dy.abs() < 3.50)
    bar_theta = torch.atan2(bar_dy, bar_dx.clamp_min(0.60))
    bar_yaw = (1.35 * bar_theta).clamp(-0.78, 0.78)
    bar_align_w = torch.where(bar_align, ((5.20 - bar_dx) / 1.60).clamp(0.0, 1.0), torch.zeros_like(vf_base))
    no_obs = (lat_w < 0.08) & (arc_w < 0.08)
    # Zero lateral bar-centering while lowering CoM so braking+ducking stays planar and upright
    v_lat_bar = torch.zeros_like(vf_base)
    v_lat = torch.where((lat_w < 0.08) | roll_approach, v_lat_bar, v_lat)
    yaw_detour = (yaw_raw + pass_sign * 0.44 * arc_w * (1.0 - step_lat_damp) * (1.0 - 0.75 * rough_w)).clamp(-0.78, 0.78)
    yaw_base = torch.where(bar_align & (no_obs | roll_approach), (1.0 - 0.80 * bar_align_w) * yaw_raw + (0.80 * bar_align_w) * bar_yaw, yaw_detour)
    yaw_cmd = yaw_base * (1.0 - 0.45 * lat_w) * (1.0 - 0.75 * duck_w) * (1.0 - 0.60 * step_w)
    v_lat = torch.where(roll_in_win, torch.zeros_like(v_lat), v_lat)
    yaw_cmd = torch.where(roll_in_win, torch.zeros_like(yaw_cmd), yaw_cmd)

    vf_cmd = torch.where(in_goal, torch.zeros_like(vf_cmd), vf_cmd)
    v_lat = torch.where(in_goal, torch.zeros_like(v_lat), v_lat)
    yaw_cmd = torch.where(in_goal, torch.zeros_like(yaw_cmd), yaw_cmd)
    height_cmd = torch.where(in_goal, torch.zeros_like(height_cmd), height_cmd)
    return torch.stack((vf_cmd, v_lat, yaw_cmd, height_cmd), dim=-1)


def _wall_run(x0: float, y0: float, x1: float, y1: float, *, seg_len: float = 2.8) -> list[dict[str, float]]:
    """Tile smooth overlapping 3.0 m solid wall segments along a line from `(x0, y0)` to `(x1, y1)`."""
    dx, dy = float(x1) - float(x0), float(y1) - float(y0)
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return []
    yaw = math.atan2(dy, dx)
    n = max(1, int(math.ceil(dist / max(0.5, seg_len))))
    out = []
    for i in range(n):
        t = (i + 0.5) / n
        out.append(dict(x=round(x0 + dx * t, 3), y=round(y0 + dy * t, 3), yaw=round(yaw, 4), size_x=3.0, size_y=0.26, size_z=1.8))
    return out


def _curved_hill(x0: float, y0: float, yaw: float = 0.0, *, scale_z: float = 1.0, camber: float = 0.0) -> list[dict[str, float]]:
    """Build a 6-slab smooth arched curved hill (up -> crest -> down) along heading `yaw`."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    profile = (
        (0.00, 0.075 * scale_z, -0.105 * scale_z, camber * 0.5),
        (1.30, 0.220 * scale_z, -0.120 * scale_z, camber),
        (2.60, 0.310 * scale_z, -0.015 * scale_z, camber),
        (3.90, 0.255 * scale_z, +0.095 * scale_z, camber * 0.5),
        (5.20, 0.125 * scale_z, +0.110 * scale_z, -camber * 0.4),
        (6.50, 0.025 * scale_z, +0.045 * scale_z, 0.0),
    )
    return [
        dict(
            x=round(x0 + cy * d, 3),
            y=round(y0 + sy * d, 3),
            z_top=round(zt, 4),
            pitch=round(pt, 4),
            roll=round(rl, 4),
            yaw=round(yaw, 4),
        )
        for d, zt, pt, rl in profile
    ]


SEC_A = '1 · Vision Core · Slalom, Low Bar & Pillar Detour (A1–A3)'
SEC_B = '2 · Vision Terrain · Stairs, Curved Hills & Step-Over Chutes (B1–B4)'
SEC_C = '3 · Vision Extreme · Rough Rocks, Knockdown & Double-Bar Roll (C1–C4)'
SEC_G = '4 · Vision Gauntlets · Non-Linear Multi-Turn & Wall-Mine Courses (G1–G3)'
SEC_P = '5 · Vision Pits & Maze · Bottomless Chasms, Sarlacc Tentacles & Wall Mines (P1–P3)'

VISION_SCENARIO_SPECS: dict[str, dict[str, Any]] = {
    'vis-01-waypoint-slalom': dict(
        slug='vis-01-waypoint-slalom',
        short_id='A1',
        section=SEC_A,
        title='[A1] Autonomous Vision · 4-Gate Waypoint Slalom',
        reason='Upstream FlyWire vision circuit S->L_pre->U fires binary triggers strictly from ego-centric waypoint bearing/distance to steer smoothly through 4 gates.',
        horizon_ticks=1400,
        pace_mode=1.0,
        waypoints=[(3.5, 0.0), (7.0, 2.6), (10.5, -1.8), (15.0, 0.0)],
        low_bars=[],
        pillars=[],
        walls=[],
        ramps=[],
        pulses=[],
    ),
    'vis-02-low-bar-duck': dict(
        slug='vis-02-low-bar-duck',
        short_id='A2',
        section=SEC_A,
        title='[A2] Autonomous Vision · Overhead Low-Bar Duck & Rise',
        reason='Approaching an overhead 1.56 m bar triggers smooth U_height crouch (-0.16 m) cleanly before rising back to normal gait and stopping at finish.',
        horizon_ticks=1400,
        pace_mode=1.0,
        waypoints=[(5.5, 0.0), (16.0, 0.0)],
        low_bars=[dict(x=4.5, y=0.0, height=0.76, bar_bottom_z=1.56, width_y=2.8, depth_x=0.22)],
        pillars=[],
        walls=[],
        ramps=[],
        pulses=[],
    ),
    'vis-03-obstacle-sidestep-hit': dict(
        slug='vis-03-obstacle-sidestep-hit',
        short_id='A3',
        section=SEC_A,
        title='[A3] Autonomous Vision · Curved Pillar Detour + 135 N Swatter Strike',
        reason='Plans a smooth curved arc around a 0.45 m pillar at 3.6 m (instead of tiny crab-steps) and survives a 135 N torso swatter strike at t=10 s.',
        horizon_ticks=1200,
        pace_mode=1.0,
        waypoints=[(15.0, 0.0)],
        low_bars=[],
        pillars=[dict(x=3.6, y=0.06, radius=0.45)],
        walls=[],
        ramps=[],
        pulses=[dict(start_tick=500, duration_ticks=8, body='thoracic1', force=[125.0, 50.0, 0.0])],
    ),
    'vis-05-stairs-up-down': dict(
        slug='vis-05-stairs-up-down',
        short_id='B1',
        section=SEC_B,
        title='[B1] Steeper Multi-Level Stairs Up & Down + Solid-Walled Curb',
        reason='Uses foveated look-down heightmap + matched step-over specialist to climb 4 steeper 10 cm risers up to 0.38 m, descend cleanly, clear a solid-walled curb, and climb a second staircase.',
        horizon_ticks=1900,
        pace_mode=0.95,
        waypoints=[(5.9, 0.0), (11.1, 0.0), (16.5, 0.0)],
        low_bars=[],
        pillars=[],
        walls=[
            *_wall_run(9.8, -1.35, 12.6, -1.35),
            *_wall_run(9.8, 1.35, 12.6, 1.35),
        ],
        ramps=[],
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
        debris=[dict(x=11.1, y=0.0, size_x=0.22, size_y=2.20, size_z=0.08, unavoidable=True)],
        banana_peels=[],
        rollers=[],
        landmines=[],
        pulses=[],
    ),
    'vis-11-curved-hills': dict(
        slug='vis-11-curved-hills',
        short_id='B2',
        section=SEC_B,
        title='[B2] Rolling Curved Hills & Cambered Slopes',
        reason='Traverses two continuous arched curved hills (smooth pitched/rolled ground slabs peaking +0.31 m with side camber) guided by live look-down elevation sensing.',
        horizon_ticks=1650,
        pace_mode=0.95,
        waypoints=[(6.5, 0.0), (12.5, 0.0), (18.0, 0.0)],
        low_bars=[],
        pillars=[],
        walls=[],
        ramps=[
            *_curved_hill(2.6, 0.0, yaw=0.0, scale_z=1.0, camber=0.06),
            *_curved_hill(10.2, 0.0, yaw=0.0, scale_z=0.95, camber=-0.08),
        ],
        steps=[],
        debris=[],
        banana_peels=[],
        rollers=[],
        landmines=[],
        pulses=[],
    ),
    'vis-06b-corridor-debris': dict(
        slug='vis-06b-corridor-debris',
        short_id='B3',
        section=SEC_B,
        title='[B3] Solid-Walled Unavoidable Hazard Chute (Must Step Over Rocks, Mines & Rollers)',
        reason='Continuous solid walls block all bypass routes, forcing deliberate high-clearance step-overs across curbs, unavoidable armed foot-blasting landmines, rocks, and a corridor roller.',
        horizon_ticks=1900,
        pace_mode=0.90,
        waypoints=[(5.5, 0.0), (10.5, 0.0), (15.5, 0.0)],
        low_bars=[],
        pillars=[],
        walls=[
            *_wall_run(1.8, -1.25, 14.4, -1.25),
            *_wall_run(1.8, 1.25, 14.4, 1.25),
        ],
        ramps=[],
        steps=[dict(x=13.4, y=0.0, z_top=0.08, size_x=1.10, size_y=2.20, size_z=0.08)],
        debris=[
            dict(x=2.8, y=0.0, size_x=0.22, size_y=2.30, size_z=0.075, unavoidable=True),
            dict(x=9.4, y=0.0, size_x=0.22, size_y=2.30, size_z=0.075, unavoidable=True),
        ],
        rocks=[
            dict(x=5.0, y=-0.45, z_top=0.068, roll=0.08, pitch=-0.06, yaw=0.2, unavoidable=True),
            dict(x=5.0, y=0.05, z_top=0.072, roll=-0.07, pitch=0.07, yaw=0.6, unavoidable=True),
            dict(x=5.0, y=0.55, z_top=0.065, roll=0.06, pitch=0.05, yaw=1.1, unavoidable=True),
        ],
        landmines=[
            dict(x=7.2, y=-0.52, radius=0.15, avoid=False, unavoidable=True),
            dict(x=7.2, y=0.00, radius=0.15, avoid=False, unavoidable=True),
            dict(x=7.2, y=0.52, radius=0.15, avoid=False, unavoidable=True),
        ],
        rollers=[
            dict(x=11.3, y=0.0, radius=0.055, length=0.84, avoid=False, unavoidable=True),
        ],
        banana_peels=[],
        pulses=[],
    ),
    'vis-06-debris-gauntlet': dict(
        slug='vis-06-debris-gauntlet',
        short_id='B4',
        section=SEC_B,
        title='[B4] Open Floor Debris Gauntlet (Curved Avoidance + Curbs)',
        reason='Plans smooth curved detours around slick banana peels, physics-coupled rollers, and armed landmines in open space while stepping cleanly over curbs and finish step.',
        horizon_ticks=1750,
        pace_mode=0.95,
        waypoints=[(6.0, 0.0), (11.5, 0.0), (15.5, 0.0)],
        low_bars=[],
        pillars=[],
        walls=[],
        ramps=[],
        steps=[dict(x=13.5, y=0.0, z_top=0.08, size_x=1.10, size_y=2.80, size_z=0.08)],
        debris=[
            dict(x=2.8, y=0.0, size_x=0.22, size_y=1.20, size_z=0.075),
            dict(x=10.4, y=0.15, size_x=0.22, size_y=1.20, size_z=0.075),
        ],
        banana_peels=[
            dict(x=4.6, y=0.04, radius=0.18, avoid=True),
            dict(x=11.9, y=-0.08, radius=0.18, avoid=True),
        ],
        rollers=[
            dict(x=6.4, y=0.0, radius=0.055, length=0.84, avoid=True),
            dict(x=9.0, y=-0.10, radius=0.055, length=0.84, avoid=True),
        ],
        landmines=[
            dict(x=7.7, y=0.06, radius=0.15, avoid=True),
            dict(x=5.6, y=0.0, radius=0.15, avoid=True),
        ],
        pulses=[],
    ),
    'vis-08-rough-rock-field': dict(
        slug='vis-08-rough-rock-field',
        short_id='C1',
        section=SEC_C,
        title='[C1] Solid-Walled Rough Rock Field + 3 Early Armed Landmines',
        reason='Continuous solid corridor walls enclose non-overlapping tilted rocks plus 3 armed foot-throwing landmines right near the entrance; requires active downward gaze & confident safe-foothold stepping.',
        horizon_ticks=2000,
        pace_mode=0.92,
        waypoints=[(7.0, 0.0), (14.5, 0.0)],
        low_bars=[],
        pillars=[],
        walls=[
            *_wall_run(2.0, -1.35, 13.4, -1.35),
            *_wall_run(2.0, 1.35, 13.4, 1.35),
        ],
        ramps=[],
        # Non-overlapping rock field (verified zero clipping with rocks & early landmines!)
        rocks=[
            dict(x=2.95 + 0.56 * i, y=((-0.62 + 0.31 * ((i * 2) % 5))), z_top=(0.055 + 0.014 * (i % 4)), roll=(0.12 if i % 2 == 0 else -0.10), pitch=(0.10 if i % 3 == 0 else -0.12), yaw=(0.35 * i))
            for i in range(16)
        ],
        landmines=[
            dict(x=2.40, y=0.05, radius=0.15, avoid=True),
            dict(x=3.55, y=-0.42, radius=0.15, avoid=True),
            dict(x=6.15, y=0.45, radius=0.15, avoid=True),
        ],
        rough_zones=[dict(x_lo=2.2, x_hi=12.2)],
        pulses=[],
    ),
    'vis-09-loose-rock-scree': dict(
        slug='vis-09-loose-rock-scree',
        short_id='C2',
        section=SEC_C,
        title='[C2] Solid-Walled Dynamic Loose-Rock Scree + 2 Early Landmines',
        reason='Continuous solid walls enclose non-overlapping fixed rocks, 8 shifting free-joint loose rocks, 2 early armed landmines, banana peel, and roller; demands vision-driven safe foot placement.',
        horizon_ticks=2000,
        pace_mode=0.90,
        waypoints=[(7.0, 0.0), (14.5, 0.0)],
        low_bars=[],
        pillars=[],
        walls=[
            *_wall_run(2.0, -1.35, 13.4, -1.35),
            *_wall_run(2.0, 1.35, 13.4, 1.35),
        ],
        ramps=[],
        # Strict non-overlapping spacing across rocks, loose rocks, landmines, banana peel, and roller!
        rocks=[
            dict(x=2.85 + 0.96 * i, y=(-0.72 if i % 2 == 0 else 0.72), z_top=(0.055 + 0.012 * (i % 3)), roll=(0.08 if i % 2 else -0.09), pitch=(-0.08 if i % 3 else 0.09), yaw=(0.4 * i))
            for i in range(10)
        ],
        loose_rocks=[
            dict(x=3.35 + 0.98 * i, y=(0.24 if i % 2 == 0 else -0.24), yaw=(0.45 * i))
            for i in range(8)
        ],
        landmines=[
            dict(x=2.35, y=-0.06, radius=0.15, avoid=True),
            dict(x=4.35, y=0.08, radius=0.15, avoid=True),
        ],
        banana_peels=[dict(x=5.35, y=-0.12, radius=0.18, avoid=True)],
        rollers=[dict(x=7.78, y=0.0, radius=0.055, length=0.84, avoid=True)],
        rough_zones=[dict(x_lo=2.2, x_hi=12.2)],
        pulses=[],
    ),
    'vis-07-knockdown-getup': dict(
        slug='vis-07-knockdown-getup',
        short_id='C3',
        section=SEC_C,
        title='[C3] Heavy Knockdown (-340 N) -> Strict 0.0 N Get-Up -> Continue',
        reason='Absorbs a heavy -340 N swatter knockdown at t=3.2 s, physically gets back up with zero assist within 6 s, and continues walking through a second strike.',
        horizon_ticks=1500,
        pace_mode=1.0,
        waypoints=[(7.0, 0.0), (15.0, 0.0)],
        low_bars=[],
        pillars=[],
        walls=[],
        ramps=[],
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
    'vis-10-corridor-double-bar-roll': dict(
        slug='vis-10-corridor-double-bar-roll',
        short_id='C4',
        section=SEC_C,
        title='[C4] Solid-Walled Double-Bar Dive/Roll & Smooth Walk',
        reason='Smooth continuous solid walls (zero snagging pillar gaps) + [0.32 m, 1.25 m] double bar force a tucked forward roll, clean recovery, and full walk to finish.',
        horizon_ticks=1600,
        pace_mode=1.15,
        roll_grace_s=6.0,
        waypoints=[(6.5, 0.0), (14.5, 0.0)],
        low_bars=[dict(x=4.8, y=0.0, height=0.45, bar_bottom_z=1.25, lower_bar_top_z=0.32, width_y=2.8, depth_x=0.22, is_roll_gate=True)],
        pillars=[],
        walls=[
            *_wall_run(2.2, -1.45, 8.2, -1.45),
            *_wall_run(2.2, 1.45, 8.2, 1.45),
        ],
        ramps=[],
        pulses=[],
    ),
    'vis-04-full-obstacle-course': dict(
        slug='vis-04-full-obstacle-course',
        short_id='G1',
        section=SEC_G,
        title='[G1] Full Straight Obstacle Course (Walled Curb -> Pillar -> Low Bar -> Roller -> Step)',
        reason='End-to-end S->L_pre->U->H->L_post->M: steps over a solid-walled curb, arcs smoothly around a pillar, ducks a 1.56 m bar, clears a dynamic roller, and climbs a walled step.',
        horizon_ticks=2000,
        pace_mode=1.05,
        waypoints=[(7.4, 0.0), (11.2, 0.0), (14.8, 0.0)],
        low_bars=[dict(x=9.6, y=0.0, height=0.76, bar_bottom_z=1.56, width_y=2.8, depth_x=0.22)],
        pillars=[dict(x=4.2, y=0.08, radius=0.42)],
        walls=[
            *_wall_run(1.5, -1.35, 3.2, -1.35, seg_len=2.8),
            *_wall_run(1.5, 1.35, 3.2, 1.35, seg_len=2.8),
            *_wall_run(11.6, -1.35, 13.6, -1.35, seg_len=2.8),
            *_wall_run(11.6, 1.35, 13.6, 1.35, seg_len=2.8),
        ],
        ramps=[],
        steps=[dict(x=12.4, y=0.0, z_top=0.08, size_x=1.10, size_y=2.20, size_z=0.08)],
        debris=[dict(x=2.3, y=0.0, size_x=0.22, size_y=2.30, size_z=0.075, unavoidable=True)],
        banana_peels=[dict(x=6.2, y=-0.38, radius=0.18, avoid=True)],
        rollers=[dict(x=11.0, y=-0.25, radius=0.055, length=0.84, avoid=True)],
        landmines=[],
        pulses=[],
    ),
    'vis-12-turn-gauntlet': dict(
        slug='vis-12-turn-gauntlet',
        short_id='G2',
        section=SEC_G,
        title='[G2] Non-Linear L-Turn & Curved Gauntlet (Curved Hill -> 90° Corner -> Unavoidable Chute -> Low Bar)',
        reason='Multi-turn non-linear gauntlet: climbs a curved hill, turns 90° left around solid corner walls into an unavoidable landmine + roller step-over chute, then curves right under a 1.56 m low bar.',
        horizon_ticks=2250,
        pace_mode=0.98,
        waypoints=[(6.5, 0.0), (9.8, 0.5), (10.8, 4.0), (10.8, 9.8), (13.8, 12.6), (18.0, 12.6)],
        low_bars=[dict(x=15.4, y=12.6, yaw=0.0, height=0.76, bar_bottom_z=1.56, width_y=2.8, depth_x=0.22)],
        pillars=[dict(x=13.2, y=12.5, radius=0.40)],
        walls=[
            # Outer & inner walls framing the 90° corner and north unavoidable chute (x=9.55..12.05, y=3.0..11.2)
            *_wall_run(8.6, -1.6, 12.2, -1.6),
            *_wall_run(12.2, -1.6, 12.2, 11.2),
            *_wall_run(9.4, 2.4, 9.4, 11.2),
        ],
        ramps=[
            *_curved_hill(2.2, 0.0, yaw=0.0, scale_z=0.92, camber=0.05),
        ],
        steps=[],
        debris=[
            dict(x=10.8, y=4.6, yaw=1.5708, size_x=0.22, size_y=2.30, size_z=0.075, unavoidable=True),
        ],
        landmines=[
            dict(x=10.35, y=6.8, radius=0.15, avoid=False, unavoidable=True),
            dict(x=10.80, y=6.8, radius=0.15, avoid=False, unavoidable=True),
            dict(x=11.25, y=6.8, radius=0.15, avoid=False, unavoidable=True),
            # Wall-mounted corner mines on the outer 90-degree corner wall (anti-wall-bouncing!)
            dict(x=12.04, y=0.45, z=0.92, wall_normal=[-1.0, 0.0, 0.0], radius=0.16, avoid=False),
            dict(x=12.04, y=2.10, z=0.92, wall_normal=[-1.0, 0.0, 0.0], radius=0.16, avoid=False),
        ],
        rollers=[
            dict(x=10.8, y=8.8, yaw=1.5708, radius=0.055, length=0.84, avoid=False, unavoidable=True),
        ],
        banana_peels=[dict(x=16.8, y=12.7, radius=0.18, avoid=True)],
        pulses=[],
    ),
    'vis-13-scurve-marathon': dict(
        slug='vis-13-scurve-marathon',
        short_id='G3',
        section=SEC_G,
        title='[G3] Non-Linear S-Curve Alpine & Hazard Marathon (Banked Hills -> Stairs -> Walled Chute -> Swatter)',
        reason='Long sweeping S-curve marathon combining banked curved hills on a turn, a staircase climb/descent, a solid-walled unavoidable rock/mine step-over chute, and a late swatter strike.',
        horizon_ticks=2500,
        pace_mode=0.96,
        waypoints=[(5.0, 0.0), (10.5, 3.2), (16.5, 3.2), (21.5, -1.2), (27.0, -1.2)],
        low_bars=[],
        pillars=[dict(x=19.2, y=0.8, radius=0.42)],
        walls=[
            # Solid side walls enclosing the staircase (x=11.2..16.8, y=3.2 +- 1.50) so Fly-Man CANNOT walk around the stairs!
            *_wall_run(11.1, 1.70, 16.9, 1.70),
            *_wall_run(11.1, 4.70, 16.9, 4.70),
            # Solid walls enclosing the unavoidable step-over chute on the final straight (x=21.8..26.0, y=-1.2 +- 1.28)
            *_wall_run(21.6, -2.50, 26.2, -2.50),
            *_wall_run(21.6, 0.10, 26.2, 0.10),
        ],
        ramps=[
            # Banked curved hill sweeping along the first ~30° left bend toward (10.5, 3.2)
            *_curved_hill(4.2, 0.1, yaw=0.52, scale_z=0.90, camber=0.08),
        ],
        steps=[
            dict(x=11.8, y=3.2, z_top=0.08, size_x=1.10, size_y=2.80, size_z=0.08),
            dict(x=12.9, y=3.2, z_top=0.18, size_x=1.10, size_y=2.80, size_z=0.18),
            dict(x=14.0, y=3.2, z_top=0.26, size_x=1.10, size_y=2.80, size_z=0.26),
            dict(x=15.1, y=3.2, z_top=0.16, size_x=1.10, size_y=2.80, size_z=0.16),
            dict(x=16.2, y=3.2, z_top=0.08, size_x=1.10, size_y=2.80, size_z=0.08),
        ],
        debris=[
            dict(x=22.4, y=-1.2, size_x=0.22, size_y=2.30, size_z=0.075, unavoidable=True),
        ],
        rocks=[
            dict(x=23.9, y=-1.65, z_top=0.068, roll=0.08, pitch=-0.05, yaw=0.2, unavoidable=True),
            dict(x=23.9, y=-1.20, z_top=0.072, roll=-0.07, pitch=0.06, yaw=0.6, unavoidable=True),
            dict(x=23.9, y=-0.75, z_top=0.065, roll=0.06, pitch=0.05, yaw=1.0, unavoidable=True),
        ],
        landmines=[
            # Wall-mounted anti-wall-hugging mines lining the staircase walls (3 wall mines + 3 chute floor mines = 6 <= MINE_COUNT)
            dict(x=12.4, y=1.86, z=0.92, wall_normal=[0.0, 1.0, 0.0], radius=0.16, avoid=False),
            dict(x=15.6, y=1.86, z=0.92, wall_normal=[0.0, 1.0, 0.0], radius=0.16, avoid=False),
            dict(x=14.0, y=4.54, z=0.92, wall_normal=[0.0, -1.0, 0.0], radius=0.16, avoid=False),
            dict(x=25.2, y=-1.65, radius=0.15, avoid=False, unavoidable=True),
            dict(x=25.2, y=-1.20, radius=0.15, avoid=False, unavoidable=True),
            dict(x=25.2, y=-0.75, radius=0.15, avoid=False, unavoidable=True),
        ],
        banana_peels=[dict(x=17.8, y=2.1, radius=0.18, avoid=True)],
        rollers=[],
        pulses=[
            dict(start_tick=1450, duration_ticks=8, body='thoracic1', force=[120.0, 55.0, 0.0]),
        ],
    ),
    'vis-14-bottomless-pit-ledge': dict(
        slug='vis-14-bottomless-pit-ledge',
        short_id='P1',
        section=SEC_P,
        pace_tier='careful',
        time_target_s=28.0,
        title='[P1] "300" Bottomless Well Pits Walkway (Fall In = Instant Death)',
        reason='Solid elevated deck panels frame two real bottomless Sparta-style stone wells (zero floor beneath); Fly-Man must curve cleanly around each stone rim without stepping off into the abyss.',
        horizon_ticks=1800,
        pace_mode=0.76,
        waypoints=[(4.2, 0.75), (8.2, -0.75), (12.6, 0.0), (16.5, 0.0)],
        low_bars=[],
        pillars=[],
        walls=[],
        # Solid deck slabs at z_top=0.0 (including start slab x=-0.50 so trailing foot never drops at tick 0!)
        ramps=[
            dict(x=-0.55, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=0.75, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=2.05, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=3.40, y=1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=4.80, y=1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=6.20, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=7.60, y=-0.4, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=9.00, y=-1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=10.40, y=-1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=11.80, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=13.20, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=14.60, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=16.00, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=17.40, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
        ],
        # Non-overlapping with ramps[3,4] (y >= -0.30) and ramps[7,8] (y <= +0.30)
        pits=[
            dict(x=4.1, y=-1.35, size_x=2.4, size_y=1.9, yaw=0.0, shape='well'),
            dict(x=9.7, y=1.35, size_x=2.4, size_y=1.9, yaw=0.0, shape='well'),
        ],
        steps=[],
        debris=[],
        rocks=[],
        landmines=[],
        banana_peels=[],
        rollers=[],
        pulses=[],
    ),
    'vis-15-sarlacc-pit-gauntlet': dict(
        slug='vis-15-sarlacc-pit-gauntlet',
        short_id='P2',
        section=SEC_P,
        pace_tier='casual',
        time_target_s=28.0,
        title='[P2] Sarlacc Pit Gauntlet (Sinuous Tentacles + Cobblestones + Swatter)',
        reason='Two tooth-lined Sarlacc pits with live whipping tentacles flank a cobblestone path; straying near the rim triggers a physical tentacle grab pulling Fly-Man toward the maw unless he fights free.',
        horizon_ticks=1900,
        pace_mode=0.98,
        waypoints=[(5.5, 0.8), (10.5, -0.7), (16.0, 0.0)],
        low_bars=[],
        pillars=[],
        walls=[],
        ramps=[],
        sarlaccs=[
            dict(x=5.0, y=-0.95, radius=1.35, maw_radius=0.50, grab_prob=0.72),
            dict(x=10.2, y=0.85, radius=1.35, maw_radius=0.50, grab_prob=0.72),
        ],
        rocks=[
            dict(x=2.8, y=0.1, z_top=0.048, roll=0.06, pitch=-0.05, yaw=0.3),
            dict(x=7.6, y=0.0, z_top=0.055, roll=-0.07, pitch=0.06, yaw=0.8),
            dict(x=12.8, y=-0.1, z_top=0.052, roll=0.05, pitch=0.07, yaw=1.2),
        ],
        steps=[],
        debris=[],
        landmines=[],
        banana_peels=[],
        rollers=[],
        pulses=[dict(start_tick=760, duration_ticks=8, body='thoracic1', force=[115.0, -45.0, 0.0])],
    ),
    'vis-16-wallmine-maze-sprint': dict(
        slug='vis-16-wallmine-maze-sprint',
        short_id='P3',
        section=SEC_P,
        pace_tier='reckless',
        time_target_s=24.0,
        title='[P3] Tight Wall-Mine S-Maze Sprint (100% Yaw-Invariant Cornering)',
        reason='Fast tight 90-degree left-then-right walled maze lined with 4 wall-mounted corner mines (anti-wall-bouncing) and rough cobblestones under a reckless time target.',
        horizon_ticks=2000,
        pace_mode=1.35,
        waypoints=[(5.4, 0.0), (5.8, 4.6), (11.2, 5.0), (15.5, 5.0)],
        low_bars=[],
        pillars=[],
        walls=[
            # Corridor 1 (x=1.4..7.2, y=+-1.45), Turn 1 north (x=4.3..7.2, y=0..6.45), Corridor 2 east (x=4.3..14.6, y=3.55..6.45)
            *_wall_run(1.4, -1.45, 7.2, -1.45),
            *_wall_run(1.4, 1.45, 4.3, 1.45),
            *_wall_run(7.2, -1.45, 7.2, 3.55),
            *_wall_run(4.3, 1.45, 4.3, 6.45),
            *_wall_run(4.3, 6.45, 14.6, 6.45),
            *_wall_run(7.2, 3.55, 14.6, 3.55),
        ],
        ramps=[],
        landmines=[
            dict(x=7.04, y=-0.25, z=0.92, wall_normal=[-1.0, 0.0, 0.0], radius=0.16, avoid=False),
            dict(x=7.04, y=1.35, z=0.92, wall_normal=[-1.0, 0.0, 0.0], radius=0.16, avoid=False),
            dict(x=5.45, y=6.29, z=0.92, wall_normal=[0.0, -1.0, 0.0], radius=0.16, avoid=False),
            dict(x=7.05, y=6.29, z=0.92, wall_normal=[0.0, -1.0, 0.0], radius=0.16, avoid=False),
        ],
        rocks=[
            dict(x=3.0, y=0.15, z_top=0.048, roll=0.05, pitch=-0.05, yaw=0.2),
            dict(x=10.5, y=5.05, z_top=0.052, roll=-0.06, pitch=0.06, yaw=0.9),
        ],
        steps=[],
        debris=[],
        banana_peels=[],
        rollers=[],
        pulses=[],
    ),
    'vis-17-ultimate-kitchen-sink-gauntlet': dict(
        slug='vis-17-ultimate-kitchen-sink-gauntlet',
        short_id='P4',
        section=SEC_P,
        pace_tier='casual',
        time_target_s=44.0,
        title='[P4] Ultimate All-Hazards Gauntlet (300 Pit -> Wall-Mined 90° -> Duck Bar -> Floor Mines -> Sarlacc -> Swatter)',
        reason='Everything in one non-linear gauntlet: bypasses a "300" bottomless well pit, rounds a solid 90° wall-mined corner, ducks a 1.56 m low barrier, steps over unavoidable floor mines & roller, survives a swatter strike, and fights past a Sarlacc pit to finish.',
        horizon_ticks=2500,
        pace_mode=0.98,
        waypoints=[(4.2, 0.75), (8.6, 0.0), (9.2, 5.2), (9.2, 10.6), (13.6, 10.6)],
        low_bars=[dict(x=9.2, y=3.6, yaw=1.5708, height=0.76, bar_bottom_z=1.56, width_y=2.6, depth_x=0.22)],
        pillars=[],
        walls=[
            *_wall_run(6.6, -1.55, 10.75, -1.55),
            *_wall_run(10.75, -1.55, 10.75, 9.2),
            *_wall_run(7.65, 1.55, 7.65, 9.2),
        ],
        # 20 solid deck slabs tiling the entire path (leaving a real open "300" chasm at (4.1, -1.35)!)
        ramps=[
            dict(x=-0.55, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=0.75, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=2.05, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=3.40, y=1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=4.80, y=1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=6.20, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=7.60, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=9.00, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=10.20, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            # North leg deck slabs (yaw=pi/2 so 3.30 m spans X around x=9.2, 1.44 m spans Y; 1.43 m pitch = zero gaps!)
            dict(x=9.2, y=1.90, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=9.2, y=3.33, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=9.2, y=4.76, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=9.2, y=6.20, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=9.2, y=7.63, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=9.2, y=9.06, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=9.2, y=10.50, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            # Final East straight deck slabs past Sarlacc pit (overlapping corner at x=9.2, y=10.6 with zero gaps!)
            dict(x=10.1, y=10.6, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=11.5, y=10.6, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=12.9, y=10.6, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=14.3, y=10.6, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
        ],
        pits=[
            dict(x=4.1, y=-1.35, size_x=2.4, size_y=1.9, yaw=0.0, shape='well'),
        ],
        sarlaccs=[
            dict(x=11.6, y=11.55, radius=1.30, maw_radius=0.48, grab_prob=0.72),
        ],
        steps=[
            dict(x=6.6, y=0.0, z_top=0.09, size_x=1.05, size_y=2.40, size_z=0.09),
        ],
        debris=[],
        rocks=[
            dict(x=1.6, y=-0.1, z_top=0.048, roll=0.06, pitch=-0.05, yaw=0.2),
        ],
        landmines=[
            # Wall-mounted corner mines on outer 90-deg corner wall
            dict(x=10.59, y=-0.15, z=0.92, wall_normal=[-1.0, 0.0, 0.0], radius=0.16, avoid=False),
            dict(x=10.59, y=1.30, z=0.92, wall_normal=[-1.0, 0.0, 0.0], radius=0.16, avoid=False),
            # Unavoidable floor mines across north chute
            dict(x=8.75, y=6.2, radius=0.15, avoid=False, unavoidable=True),
            dict(x=9.20, y=6.2, radius=0.15, avoid=False, unavoidable=True),
            dict(x=9.65, y=6.2, radius=0.15, avoid=False, unavoidable=True),
        ],
        rollers=[
            dict(x=9.2, y=8.0, yaw=1.5708, radius=0.055, length=0.84, avoid=False, unavoidable=True),
        ],
        banana_peels=[],
        pulses=[
            dict(start_tick=1100, duration_ticks=8, body='thoracic1', force=[0.0, -110.0, 0.0]),
        ],
    ),
    'vis-18-hazard-combos-gauntlet': dict(
        slug='vis-18-hazard-combos-gauntlet',
        short_id='P5',
        section=SEC_P,
        pace_tier='careful',
        time_target_s=38.0,
        title='[P5] Devious Hazard Combos (Pit+Mine Channel -> Roller+Double-Pit Trap -> Wall-Mine->Sarlacc)',
        reason='Three signature physics trap combos: (1) narrow channel between a "300" pit and lateral-blasting landmines, (2) roller bar beside a side pit and ahead of a front pit forcing a diagonal thread, and (3) wall-mounted landmines opposite a Sarlacc pit.',
        horizon_ticks=2200,
        pace_mode=0.84,
        waypoints=[(4.3, 0.12), (8.2, 0.85), (10.8, -0.75), (14.8, 0.15), (18.5, 0.15)],
        low_bars=[],
        pillars=[],
        walls=[
            # Outer north wall opposite the Sarlacc pit (x=12.6..17.6, y=+1.65) armed with wall-mines!
            *_wall_run(12.6, 1.65, 17.6, 1.65),
        ],
        # 18 solid deck slabs tiling the entire walkable channel (real open "300" pits at (4.3,-1.35), (8.3,-1.35), (10.8,1.35)!)
        ramps=[
            dict(x=-0.55, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=0.75, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=2.05, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            # Combo 1 deck (y=+1.35 spans y=-0.30..+3.00 -> pit sits at y=-1.35, mines at y=+0.88!)
            dict(x=3.45, y=1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=4.85, y=1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=6.25, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            # Combo 2 deck: side pit on right (8.3, -1.35), roller on left-mid (8.2, 0.55), front pit ahead-left (10.8, +1.35)!
            dict(x=7.65, y=1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=9.05, y=1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=9.55, y=-0.55, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=10.85, y=-1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=12.15, y=-0.85, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            # Combo 3 deck: full width past Wall-Mine -> Sarlacc trap to finish
            dict(x=13.50, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=14.90, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=16.30, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=17.70, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
            dict(x=19.10, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=0.0),
        ],
        pits=[
            # Pit 1: right side of Pit+Mine channel
            dict(x=4.25, y=-1.35, size_x=2.4, size_y=1.8, yaw=0.0, shape='well'),
            # Pit 2: side pit next to the roller bar
            dict(x=8.25, y=-1.35, size_x=2.1, size_y=1.7, yaw=0.0, shape='well'),
            # Pit 3: front-left pit right ahead of the roller bar!
            dict(x=10.85, y=1.35, size_x=2.2, size_y=1.7, yaw=0.0, shape='well'),
        ],
        sarlaccs=[
            # Positioned right across from the north wall-mines so bouncing off a wall mine launches Fly-Man into the Sarlacc!
            dict(x=15.0, y=-1.15, radius=1.35, maw_radius=0.50, grab_prob=0.76),
        ],
        landmines=[
            # Combo 1: left-edge mines with explicit sideways blast_dir toward the right-hand "300" pit!
            dict(x=3.70, y=0.92, radius=0.15, avoid=True, blast_dir=[0.10, -1.0]),
            dict(x=4.95, y=0.92, radius=0.15, avoid=True, blast_dir=[0.10, -1.0]),
            # Combo 3: wall-mounted mines on north wall aimed straight south toward the Sarlacc pit!
            dict(x=14.10, y=1.49, z=0.92, wall_normal=[0.0, -1.0, 0.0], radius=0.16, avoid=False),
            dict(x=15.60, y=1.49, z=0.92, wall_normal=[0.0, -1.0, 0.0], radius=0.16, avoid=False),
        ],
        rollers=[
            # Combo 2: roller right beside Pit 2 and directly in front of Pit 3 — step diagonally between them!
            dict(x=8.45, y=0.62, yaw=0.0, radius=0.055, length=0.84, avoid=True),
        ],
        steps=[],
        debris=[],
        rocks=[
            dict(x=6.45, y=0.25, z_top=0.048, roll=0.06, pitch=-0.05, yaw=0.3),
        ],
        banana_peels=[],
        pulses=[],
    ),
    'vis-19-multipath-labyrinth-60s': dict(
        slug='vis-19-multipath-labyrinth-60s',
        short_id='G4',
        section=SEC_G,
        pace_tier='casual',
        time_target_s=56.0,
        title='[G4] 60s Multi-Path Labyrinth Marathon (Dual Routes -> Stairs -> Duck Bar -> Trap Combos -> Sarlacc)',
        reason='Long ~1-minute branching walled labyrinth with alternate North (stairs + duck bar) and South (debris + mines) paths reconverging into a Pit+Mine channel, Roller+Double-Pit diagonal trap, and Wall-Mine->Sarlacc finale.',
        horizon_ticks=3000,
        pace_mode=0.96,
        # Active guided route takes the dramatic North branch (stairs -> duck bar -> reconverge -> trap combos -> Sarlacc finish);
        # South branch is fully built with solid walls, curbs, and mines as an open alternate lane!
        waypoints=[
            (3.4, 0.0), (5.5, 2.3), (13.8, 2.3), (15.4, 0.0),
            (19.2, 0.15), (23.2, 0.75), (25.8, -0.75), (29.8, 0.15), (33.5, 0.15),
        ],
        low_bars=[
            dict(x=11.6, y=2.3, yaw=0.0, height=0.76, bar_bottom_z=1.56, width_y=2.4, depth_x=0.22),
        ],
        pillars=[
            # Central splitting pillar at the maze fork (x=4.6, y=0.0)
            dict(x=4.6, y=0.0, radius=0.42),
        ],
        walls=[
            # Outer North wall (x=2.2..16.2, y=+3.85) & South wall (x=2.2..16.2, y=-3.85)
            *_wall_run(2.2, 3.85, 16.2, 3.85),
            *_wall_run(2.2, -3.85, 16.2, -3.85),
            # Central divider island creating two distinct branching routes between x=6.0..13.5!
            *_wall_run(6.0, 0.85, 13.5, 0.85),
            *_wall_run(6.0, -0.85, 13.5, -0.85),
            # Finale north wall opposite the Sarlacc pit (armed with wall mines!)
            *_wall_run(27.6, 1.65, 32.6, 1.65),
        ],
        # 24 solid deck slabs (yaw=pi/2 spans 3.30 m along X; zero deck gaps across BOTH branches + all 3 trap combos!)
        ramps=[
            # Start & fork plaza (x=-1.0..5.6, y=-2.8..+2.8)
            dict(x=0.5, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=3.5, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=3.5, y=1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=3.5, y=-1.35, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            # North route deck (x=4.95..14.65, y=+0.83..+3.67: full wall-to-wall coverage with zero side slit!)
            dict(x=6.6, y=1.55, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=9.8, y=1.55, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=13.0, y=1.55, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=6.6, y=2.95, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=9.8, y=2.95, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=13.0, y=2.95, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            # South alternate route deck (x=5.0..14.8, y=-2.3)
            dict(x=6.6, y=-2.3, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=9.8, y=-2.3, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=13.0, y=-2.3, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            # Reconvergence plaza (x=13.3..17.6, y=-3.2..+3.2)
            dict(x=15.0, y=1.40, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=15.0, y=-1.40, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=15.6, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            # Trap Combo 1: Pit+Mine channel (pit at (19.2,-1.35), walkway y=+0.55 spans y=-0.17..+1.27 + north buffer)
            dict(x=18.8, y=0.45, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=18.8, y=1.65, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            # Transition + Trap Combo 2: Roller+Double-Pit diagonal thread (side pit (23.2,-1.35), front pit (25.8,+1.35))
            dict(x=21.9, y=0.55, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=23.4, y=0.68, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=25.4, y=-0.68, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            # Finale: Wall-Mine -> Sarlacc pit -> Finish (x=26.8..34.8)
            dict(x=28.2, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=31.3, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
            dict(x=33.8, y=0.0, z_top=0.0, pitch=0.0, roll=0.0, yaw=1.5708),
        ],
        pits=[
            dict(x=19.1, y=-1.35, size_x=2.4, size_y=1.8, yaw=0.0, shape='well'),
            dict(x=23.2, y=-1.35, size_x=2.1, size_y=1.7, yaw=0.0, shape='well'),
            dict(x=25.8, y=1.35, size_x=2.2, size_y=1.7, yaw=0.0, shape='well'),
        ],
        sarlaccs=[
            dict(x=30.0, y=-1.15, radius=1.35, maw_radius=0.50, grab_prob=0.76),
        ],
        steps=[
            # North route mini-staircase (x=7.2..9.4, y=+2.3)
            dict(x=7.2, y=2.3, z_top=0.08, size_x=1.10, size_y=2.40, size_z=0.08),
            dict(x=8.3, y=2.3, z_top=0.16, size_x=1.10, size_y=2.40, size_z=0.16),
            dict(x=9.4, y=2.3, z_top=0.08, size_x=1.10, size_y=2.40, size_z=0.08),
        ],
        debris=[
            # South alternate route curbs
            dict(x=7.8, y=-2.3, size_x=0.22, size_y=2.20, size_z=0.075, unavoidable=True),
            dict(x=11.4, y=-2.3, size_x=0.22, size_y=2.20, size_z=0.075, unavoidable=True),
        ],
        rocks=[
            dict(x=15.8, y=0.35, z_top=0.052, roll=0.06, pitch=-0.05, yaw=0.4),
            dict(x=21.2, y=0.15, z_top=0.050, roll=-0.06, pitch=0.05, yaw=0.8),
        ],
        landmines=[
            # South route floor mine
            dict(x=9.6, y=-2.3, radius=0.15, avoid=True),
            # Trap Combo 1: Pit+Mine channel left-edge mines blasting sideways into the pit!
            dict(x=18.5, y=0.92, radius=0.15, avoid=True, blast_dir=[0.10, -1.0]),
            dict(x=19.8, y=0.92, radius=0.15, avoid=True, blast_dir=[0.10, -1.0]),
            # Finale Wall-Mines opposite the Sarlacc pit!
            dict(x=29.1, y=1.49, z=0.92, wall_normal=[0.0, -1.0, 0.0], radius=0.16, avoid=False),
            dict(x=30.7, y=1.49, z=0.92, wall_normal=[0.0, -1.0, 0.0], radius=0.16, avoid=False),
        ],
        rollers=[
            dict(x=23.4, y=0.58, yaw=0.0, radius=0.055, length=0.84, avoid=True),
        ],
        banana_peels=[
            dict(x=13.4, y=2.35, radius=0.18, avoid=True),
        ],
        pulses=[
            dict(start_tick=1350, duration_ticks=8, body='thoracic1', force=[115.0, -45.0, 0.0]),
        ],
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
    support_z_rel: float = 0.0,
    live_rollers_xy: list[tuple[float, float]] | None = None,
    sim_tick: int | None = None,
    is_fallen: bool = False,
    roll_state: dict[str, Any] | None = None,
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
    prev_wx, prev_wy = wps[wp_idx - 1] if wp_idx > 0 else (0.0, 0.0)
    seg_is_straight_x = (wx_loc > prev_wx + 0.5) and (abs(wy_loc - prev_wy) < 0.6)
    if (math.hypot(wx_loc - loc_x, wy_loc - loc_y) < 1.15 or (seg_is_straight_x and loc_x > wx_loc + 0.95 and abs(wy_loc - loc_y) <= 2.2)) and wp_idx < len(wps) - 1:
        wp_idx += 1
        wx_loc, wy_loc = wps[wp_idx]
        prev_wx, prev_wy = wps[wp_idx - 1]
        seg_is_straight_x = (wx_loc > prev_wx + 0.5) and (abs(wy_loc - prev_wy) < 0.6)

    # Transform episode-local point back to world XY, then into live pelvis ego frame
    def _loc_to_ego(lx: float, ly: float) -> tuple[float, float]:
        world_x = float(origin_xy[0]) + origin_ch * lx - origin_sh * ly
        world_y = float(origin_xy[1]) + origin_sh * lx + origin_ch * ly
        return world_to_ego(world_x, world_y, float(pelvis_xy[0]), float(pelvis_xy[1]), c_h, s_h)

    # Smooth solid-wall & wall-mine centering for straight AND non-linear turning corridors
    aim_x, aim_y = float(wx_loc), float(wy_loc)
    for wl in scenario.get('walls', ()):
        wyaw = float(wl.get('yaw', 0.0))
        cw, sw = math.cos(wyaw), math.sin(wyaw)
        dxw, dyw = loc_x - float(wl['x']), loc_y - float(wl['y'])
        lu = cw * dxw + sw * dyw
        lv = -sw * dxw + cw * dyw
        if abs(lu) <= 0.5 * float(wl.get('size_x', 3.0)) + 0.35 and 0.05 < abs(lv) < 1.05:
            push = (1.05 - abs(lv)) * 0.68 * (1.0 if lv >= 0.0 else -1.0)
            aim_x += -sw * push
            aim_y += cw * push
    for lm in scenario.get('landmines', ()):
        wn = lm.get('wall_normal')
        if wn is not None and len(wn) >= 2:
            dmx, dmy = loc_x - float(lm['x']), loc_y - float(lm['y'])
            dm = math.hypot(dmx, dmy)
            if dm < 1.45:
                push_m = (1.45 - dm) * 0.85
                aim_x += float(wn[0]) * push_m
                aim_y += float(wn[1]) * push_m
    has_corridor = any(bool(p.get('corridor_wall', False)) for p in scenario.get('pillars', ()))
    if has_corridor and abs(loc_y) > 0.45 and (wx_loc - loc_x) > 1.0:
        aim_y = float(np.clip(aim_y - 0.55 * loc_y, -0.55, 0.55))
    gdx, gdy = _loc_to_ego(aim_x, aim_y)

    # Nearest low bar / double-bar roll gate (with strict lateral |ey| guard & bounded roll_state!)
    bar_act, bdx, bdy, bh, bar_half_w = 0.0, 12.0, 0.0, 2.0, 1.2
    bar_roll_gate = False
    bar_bot_z, bar_low_z, bar_loc_x = 1.56, 0.0, 0.0
    in_committed_roll = False
    for bi_bar, bar in enumerate(scenario.get('low_bars', ())):
        is_rg = bool(bar.get('is_roll_gate', False) or bar.get('lower_bar_top_z', 0.0) > 0.0)
        byaw = float(bar.get('yaw', 0.0))
        prog_bar = math.cos(byaw) * (loc_x - float(bar['x'])) + math.sin(byaw) * (loc_y - float(bar['y']))
        ex, ey = _loc_to_ego(float(bar['x']), float(bar['y']))
        hw_b = 0.5 * float(bar.get('width_y', 2.4))
        # Lateral corridor guard prevents distant off-axis bars (e.g. [G2] East bar) from hijacking bar_act!
        if abs(ey) > (hw_b + 0.90):
            continue
        if is_rg:
            done_set = roll_state.setdefault('done', set()) if roll_state is not None else set()
            r_ticks = int(roll_state.get('active_ticks', 0)) if roll_state is not None else 0
            if bi_bar in done_set or prog_bar > 0.25 or r_ticks >= 58:
                if roll_state is not None:
                    done_set.add(bi_bar)
                    roll_state['active_ticks'] = 0
                continue
            # If fallen BEFORE dive commitment, release immediately so get-up runs instead of locking roll!
            if is_fallen and r_ticks == 0:
                continue
            if -0.15 < ex < 1.35:
                in_committed_roll = True
                if roll_state is not None:
                    roll_state['active_ticks'] = r_ticks + 1
        if -1.95 <= ex <= 6.0 and (not bar_act or abs(ex) < abs(bdx)):
            bar_act, bdx, bdy, bh = 1.0, ex, ey, float(bar['height'])
            bar_half_w = hw_b
            bar_roll_gate = is_rg
            bar_bot_z = float(bar.get('bar_bottom_z', 1.56))
            bar_low_z = float(bar.get('lower_bar_top_z', 0.0))
            bar_loc_x = float(bar['x'])

    # Estimate current step surface elevation ONLY after pelvis crosses 8 cm past front riser onto tread!
    cur_step_z = float(support_z_rel)
    for st in scenario.get('steps', ()):
        syaw = float(st.get('yaw', 0.0))
        cs, ss = math.cos(syaw), math.sin(syaw)
        dxs, dys = loc_x - float(st['x']), loc_y - float(st['y'])
        hx_s = max(0.15, 0.5 * float(st.get('size_x', 1.10)) - 0.08)
        hy_s = 0.5 * float(st.get('size_y', 2.20)) + 0.05
        if abs(cs * dxs + ss * dys) <= hx_s and abs(-ss * dxs + cs * dys) <= hy_s:
            cur_step_z = max(cur_step_z, float(st.get('z_top', 0.08)))

    if bar_act < 0.5:
        best_asc = None  # (abs_ex, ex_eff, ey, cand_h) — ascending steps ALWAYS take priority over tread-edge crouch!
        best_other = None
        for obj_key in ('steps', 'debris'):
            for it in scenario.get(obj_key, ()):
                ex, ey = _loc_to_ego(float(it['x']), float(it['y']))
                half_x = 0.5 * float(it.get('size_x', 0.30))
                ex_front = ex - half_x
                ex_back = ex + half_x
                wide_step = (obj_key == 'steps') and (float(it.get('size_y', 1.2)) >= 1.8)
                it_z = float(it.get('z_top', it.get('size_z', 0.08)))
                if wide_step:
                    is_asc = it_z > (cur_step_z + 0.025)
                    is_desc = it_z < (cur_step_z - 0.025)
                    if is_asc:
                        in_win = (-0.30 <= ex_front <= 1.55)
                        cand_h = 1.08
                        ex_eff = ex_front
                    elif is_desc:
                        in_win = (-0.35 <= ex_front <= 1.25)
                        cand_h = 0.93
                        ex_eff = ex_front
                    else:
                        in_win = False
                        cand_h = 0.93
                        ex_eff = ex_back
                else:
                    in_win = (ex_back >= -0.25 and ex_front <= 1.45)
                    cand_h = 1.08
                    ex_eff = max(0.25, ex_front) if ex_front > 0.0 else max(-0.20, ex_front)
                    is_asc = True
                if in_win and abs(ey) < 1.65:
                    cand = (abs(ex_eff), ex_eff, ey, cand_h)
                    if is_asc:
                        if best_asc is None or cand[0] < best_asc[0]:
                            best_asc = cand
                    else:
                        if best_other is None or cand[0] < best_other[0]:
                            best_other = cand
        chosen = best_asc if best_asc is not None else best_other
        if chosen is not None:
            bar_act, bdx, bdy, bh = 1.0, chosen[1], chosen[2], chosen[3]

        # Unavoidable floor hazards (landmines, rocks, rollers between solid walls): force high step-over clearance!
        for u_key in ('landmines', 'rollers', 'rocks'):
            for hi, hz in enumerate(scenario.get(u_key, ())):
                if not bool(hz.get('unavoidable', False)):
                    continue
                if u_key == 'rollers' and live_rollers_xy is not None and hi < len(live_rollers_xy):
                    rx_w, ry_w = float(live_rollers_xy[hi][0]), float(live_rollers_xy[hi][1])
                    ex, ey = world_to_ego(rx_w, ry_w, float(pelvis_xy[0]), float(pelvis_xy[1]), c_h, s_h)
                else:
                    ex, ey = _loc_to_ego(float(hz['x']), float(hz['y']))
                if -0.35 <= ex <= 1.65 and abs(ey) < 1.35:
                    if (not bar_act) or abs(ex) < abs(bdx):
                        bar_act, bdx, bdy, bh = 1.0, ex, ey, 1.08

    # Track nearby curved hills for foveated look-down gaze WITHOUT triggering slow -0.095 crouch shuffle
    ramp_near = False
    ramp_dx, ramp_dy = 12.0, 0.0
    for rp in scenario.get('ramps', ()):
        ex, ey = _loc_to_ego(float(rp['x']), float(rp['y']))
        if -0.80 <= ex <= 2.40 and abs(ey) < 1.85:
            if (not ramp_near) or abs(ex) < abs(ramp_dx):
                ramp_near, ramp_dx, ramp_dy = True, max(0.45, ex), ey

    if bar_act < 0.5:
        for rz in scenario.get('rough_zones', ()):
            x_lo = float(rz['x_lo'])
            x_hi = float(rz['x_hi'])
            if (x_lo - 1.50) <= loc_x <= (x_hi + 0.40):
                bdx_r = max(0.35, x_lo - loc_x) if loc_x < x_lo else 0.50
                # Stage 15: Use confident step-over (bh=1.08) in rough+mine fields instead of micro-step crouch shuffle!
                bar_act, bdx, bdy, bh = 1.0, bdx_r, 0.0, 1.08
                break

    # Nearest blocking mid-path pillar or avoidable floor hazard (corridor walls & unavoidable step-overs excluded!)
    obs_act, odx, ody, orad = 0.0, 12.0, 0.0, 0.0
    obs_blocking = False
    obs_is_floor_haz = False
    for pil in scenario.get('pillars', ()):
        if bool(pil.get('corridor_wall', False)):
            continue
        ex, ey = _loc_to_ego(float(pil['x']), float(pil['y']))
        prad = float(pil['radius'])
        if -0.8 <= ex <= 6.0:
            is_blk = abs(ey) < (prad + 0.44)
            better = (not obs_act) or (is_blk and not obs_blocking) or ((is_blk == obs_blocking) and (abs(ex), abs(ey)) < (abs(odx), abs(ody)))
            if better:
                obs_act, odx, ody, orad, obs_blocking, obs_is_floor_haz = 1.0, ex, ey, prad, is_blk, False
    for haz_key in ('banana_peels', 'landmines', 'rollers'):
        items = scenario.get(haz_key, ())
        for hi, hz in enumerate(items):
            if not hz.get('avoid', True) or bool(hz.get('unavoidable', False)) or hz.get('wall_normal') is not None:
                continue
            if haz_key == 'rollers' and live_rollers_xy is not None and hi < len(live_rollers_xy):
                rx_w, ry_w = float(live_rollers_xy[hi][0]), float(live_rollers_xy[hi][1])
                ex, ey = world_to_ego(rx_w, ry_w, float(pelvis_xy[0]), float(pelvis_xy[1]), c_h, s_h)
            else:
                ex, ey = _loc_to_ego(float(hz['x']), float(hz['y']))
            rad_base = 0.48 if haz_key == 'rollers' else max(0.44, float(hz.get('radius', 0.18)) + 0.26)
            if -0.5 <= ex <= 5.5:
                is_blk = abs(ey) < (rad_base + 0.72)
                better = (not obs_act) or (is_blk and not obs_blocking) or ((is_blk == obs_blocking) and (abs(ex), abs(ey)) < (abs(odx), abs(ody)))
                if better:
                    obs_act, odx, ody, orad, obs_blocking, obs_is_floor_haz = 1.0, ex, ey, rad_base, is_blk, True
    # Treat Bottomless Pits and Sarlacc Pits as high-priority wide floor hazards to arc smoothly around
    pit_or_sarlacc_near = False
    for pt in scenario.get('pits', ()):
        ex, ey = _loc_to_ego(float(pt['x']), float(pt['y']))
        rad_base = 0.5 * max(float(pt.get('size_x', 2.2)), float(pt.get('size_y', 2.2))) + 0.18
        if -0.8 <= ex <= 6.2:
            if abs(ey) < rad_base + 1.2:
                pit_or_sarlacc_near = True
            is_blk = abs(ey) < (rad_base + 0.55)
            better = (not obs_act) or (is_blk and not obs_blocking) or ((is_blk == obs_blocking) and (abs(ex), abs(ey)) < (abs(odx), abs(ody)))
            if better:
                obs_act, odx, ody, orad, obs_blocking, obs_is_floor_haz = 1.0, ex, ey, rad_base, is_blk, True
    for sl in scenario.get('sarlaccs', ()):
        ex, ey = _loc_to_ego(float(sl['x']), float(sl['y']))
        rad_base = float(sl.get('radius', 1.32)) + 0.12
        if -0.8 <= ex <= 6.2:
            if abs(ey) < rad_base + 1.2:
                pit_or_sarlacc_near = True
            is_blk = abs(ey) < (rad_base + 0.55)
            better = (not obs_act) or (is_blk and not obs_blocking) or ((is_blk == obs_blocking) and (abs(ex), abs(ey)) < (abs(odx), abs(ody)))
            if better:
                obs_act, odx, ody, orad, obs_blocking, obs_is_floor_haz = 1.0, ex, ey, rad_base, is_blk, True

    # Active hazard gaze target (swatter in front/side FOV during 0.36 s windup -> imminent obstacle -> waypoint)
    swatter_alert = 0.0
    gaze_dx, gaze_dy, gaze_z_rel, haz_alert = max(1.0, gdx), gdy, -0.05, 0.0
    if sim_tick is not None:
        for p_item in scenario.get('pulses', ()):
            st_tk = int(p_item.get('start_tick', -999))
            if (st_tk - 18) <= int(sim_tick) <= (st_tk + int(p_item.get('duration_ticks', 8))):
                frc = p_item.get('force', [0.0, 0.0, 0.0])
                # Swatter approaches from opposite of applied force vector
                ax_w, ay_w = -float(frc[0]), -float(frc[1])
                a_ego_x = c_h * ax_w + s_h * ay_w
                a_ego_y = -s_h * ax_w + c_h * ay_w
                # Only visible if approaching from front/side FOV (not surprise blindside from behind)
                if a_ego_x > -0.35 * math.hypot(a_ego_x, a_ego_y):
                    swatter_alert = 1.0
                    gaze_dx, gaze_dy, gaze_z_rel = max(0.6, a_ego_x / max(1.0, math.hypot(a_ego_x, a_ego_y))), a_ego_y / max(1.0, math.hypot(a_ego_x, a_ego_y)), 0.0
                    break
    if swatter_alert < 0.5:
        if bar_act > 0.5 and bh >= 0.90 and -0.3 <= bdx <= 3.5:
            # Elevated ground terrain (stairs, curbs, rough/loose rock field): matches GPU sample_gaze_cue_gpu
            haz_alert = 1.0
            gaze_dx, gaze_dy = max(0.45, bdx), bdy
            gaze_z_rel = -0.50
        elif ramp_near or pit_or_sarlacc_near:
            # Smooth undulating curved hills or pit/Sarlacc rim: look down with active heightmap while striding upright
            haz_alert = 1.0
            gaze_dx, gaze_dy = (ramp_dx, ramp_dy) if ramp_near else (max(0.50, odx), ody)
            gaze_z_rel = -0.45
        elif obs_act > 0.5 and obs_is_floor_haz and -0.2 <= odx <= 2.8:
            # Stage 15: Imminent floor hazard (landmine/roller/banana peel): actively pitch head DOWN (haz_alert=1.0)
            # so foveated heightmap clarity hits 1.0 and Fly-Man places feet cleanly on safe gaps!
            haz_alert = 1.0
            gaze_dx, gaze_dy = max(0.45, odx), ody
            gaze_z_rel = -0.45
        elif obs_act > 0.5 and -0.2 <= odx <= 3.5:
            # Solid vertical pillar: glance horizontally toward it, keep hazard_alert=0.0 (flat ground)
            haz_alert = 0.0
            gaze_dx, gaze_dy = max(0.60, odx), ody
            gaze_z_rel = -0.05

    real_goal_dist = math.hypot(wx_loc - loc_x, wy_loc - loc_y)
    at_finish = (wp_idx == len(wps) - 1) and (real_goal_dist < 0.85 or (seg_is_straight_x and loc_x >= wx_loc - 0.35 and abs(wy_loc - loc_y) <= 2.2))
    pace = 0.0 if at_finish else float(scenario.get('pace_mode', 1.0))
    vis_gdx, vis_gdy = (0.15, 0.0) if at_finish else (gdx, gdy)
    # Fallen get-up protection: when fallen and NOT actively inside a committed mid-air dive roll,
    # clear bar/obs triggers so S -> L_pre -> U emits neutral upright get-up drive (h_height=0, h_lat=0)!
    if is_fallen and not in_committed_roll:
        bar_act, bdx, bdy, bh = 0.0, 12.0, 0.0, 2.0
        obs_act, odx, ody, orad = 0.0, 12.0, 0.0, 0.0
        vis_gdx, vis_gdy, pace = 2.5, 0.0, 0.65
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
    gaze_cue = compute_hazard_gaze_cue(
        target_dx=gaze_dx,
        target_dy=gaze_dy,
        target_z_rel=gaze_z_rel,
        hazard_alert=haz_alert,
        swatter_alert=swatter_alert,
        is_roll_or_down=bool(is_fallen or (in_roll_zone and bar_act > 0.5 and -0.55 < bdx < 1.12)),
    )
    min_pil_clear = float(math.hypot(odx, ody) - orad) if obs_act > 0.5 else 9.9
    info = dict(
        loc_x=loc_x, loc_y=loc_y, wp_idx=wp_idx, goal_dist=real_goal_dist,
        at_finish=bool(at_finish),
        under_bar=under_bar_now, in_roll_zone=in_roll_zone,
        bar_bottom_z=bar_bot_z, lower_bar_top_z=bar_low_z, bar_loc_x=bar_loc_x,
        min_pil_clear=min_pil_clear,
        gaze_cue=gaze_cue,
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
