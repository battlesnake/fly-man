"""Stage 10 Terrain & Debris Arena builder, solid obstacle placement, rock physics & curriculum."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

try:
    import mujoco
except ImportError:  # pragma: no cover - pure-tensor helpers work without mujoco
    mujoco = None  # type: ignore[assignment]
import numpy as np

ARENA_BODY = Path('artifacts/verification/stage12-arena-20261230/model_arena_s12.mjb')
DEFAULT_MS_HUMAN_XML = Path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')

STEP_COUNT = 10
DEBRIS_COUNT = 6
NDEBRIS_COUNT = 2
PILLAR_COUNT = 12
WALL_COUNT = 28
RAMP_COUNT = 24
BAR_UP_COUNT = 2
BAR_LO_COUNT = 2
ROCK_COUNT = 20
LOOSE_COUNT = 8
BANANA_COUNT = 3
MINE_COUNT = 6
ROLLER_COUNT = 3

STEP_HALF = (0.55, 1.40, 0.22)     # 1.10m x 2.80m x 0.44m solid base down to floor
DEBRIS_HALF = (0.11, 1.15, 0.045)  # 0.22m x 2.30m x 0.09m corridor-width curb
NDEBRIS_HALF = (0.11, 0.60, 0.045) # 0.22m x 1.20m x 0.09m open-field curb
PILLAR_HALF = (0.42, 1.00)         # r=0.42m, height=2.00m solid vertical cylinder
WALL_HALF = (1.50, 0.13, 0.90)     # 3.00m x 0.26m x 1.80m smooth solid wall segment
RAMP_HALF = (0.72, 1.65, 0.20)     # 1.44m x 3.30m x 0.40m smooth curved/sloped ground slab
BAR_UP_HALF = (0.11, 1.40, 0.06)   # 0.22m x 2.80m x 0.12m solid upper bar
BAR_LO_HALF = (0.11, 1.40, 0.16)   # 0.22m x 2.80m x 0.32m solid lower bar
ROCK_HALF = (0.19, 0.18, 0.055)    # nominal rock half-extents (varied per slot)
LOOSE_HALF = (0.125, 0.105, 0.042) # nominal dynamic free-joint rock half-extents
BANANA_RADIUS, BANANA_HALF_H = 0.18, 0.006
MINE_RADIUS, MINE_HALF_H = 0.15, 0.012
ROLLER_RADIUS, ROLLER_HALF_LEN = 0.055, 0.42

# Stage 11 egocentric look-down local surface heightmap & active hazard gaze constants
TERRAIN_X_OFFSETS = (0.12, 0.32, 0.55, 0.80, 1.10, 1.45)
TERRAIN_Y_OFFSETS = (-0.36, -0.12, 0.12, 0.36)
TERRAIN_SCAN_DIM = len(TERRAIN_X_OFFSETS) * len(TERRAIN_Y_OFFSETS)  # 24
GAZE_DIM = 4  # [gaze_pitch_cmd, gaze_yaw_cmd, hazard_alert, swatter_alert]
EXTRA_SENSORY_DIM = TERRAIN_SCAN_DIM + GAZE_DIM  # 28 (Stage 11/12 backward-compatible)
TACTILE_DIM = 16  # 12-D ego foot contact forces (calcn/toes R/L) + 2-D hand loads + 2-D Golgi leg tensions
CX_MEM_DIM = 4    # 4-D short-term Central-Complex path-integrated hazard memory [ahead, drop_pit, left, right]
EXTRA_SENSORY_DIM_S13 = EXTRA_SENSORY_DIM + TACTILE_DIM + CX_MEM_DIM  # 48

_ROCK_SIZE_BANK = [
    (0.16 + 0.02 * (i % 4), 0.15 + 0.02 * ((i // 2) % 4), 0.044 + 0.006 * (i % 3))
    for i in range(ROCK_COUNT)
]
_LOOSE_SIZE_BANK = [
    (0.105 + 0.015 * (i % 3), 0.095 + 0.015 * ((i + 1) % 3), 0.036 + 0.006 * (i % 2))
    for i in range(LOOSE_COUNT)
]
_LOOSE_MASS_BANK = [2.2 + 0.32 * i for i in range(LOOSE_COUNT)]


def _add_getup_contacts(spec: mujoco.MjSpec) -> None:
    """Enable floor/obstacle contacts on hands, forearms, upper arms, and thorax without leg self-collision."""
    for b in spec.bodies:
        if b.name == 'hand_r':
            b.add_geom(
                name='getup_hand_r', type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[0.0, -0.025, 0.0], size=[0.048, 0.0, 0.0],
                contype=2, conaffinity=4, friction=[1.1, 0.01, 0.001],
                rgba=[0.8, 0.8, 0.8, 0.0],
            )
        elif b.name == 'hand_l':
            b.add_geom(
                name='getup_hand_l', type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[0.0, -0.025, 0.0], size=[0.048, 0.0, 0.0],
                contype=2, conaffinity=4, friction=[1.1, 0.01, 0.001],
                rgba=[0.8, 0.8, 0.8, 0.0],
            )
        elif b.name == 'ulna_r':
            b.add_geom(
                name='getup_ulna_r', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0.005, -0.03, 0.005, 0.015, -0.22, 0.005], size=[0.040, 0.0, 0.0],
                contype=2, conaffinity=4, friction=[0.9, 0.01, 0.001],
                rgba=[0.8, 0.8, 0.8, 0.0],
            )
        elif b.name == 'ulna_l':
            b.add_geom(
                name='getup_ulna_l', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0.005, -0.03, -0.005, 0.015, -0.22, -0.005], size=[0.040, 0.0, 0.0],
                contype=2, conaffinity=4, friction=[0.9, 0.01, 0.001],
                rgba=[0.8, 0.8, 0.8, 0.0],
            )
        elif b.name == 'humerus_r':
            b.add_geom(
                name='getup_humerus_r', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0.0, -0.04, 0.0, 0.005, -0.25, 0.0], size=[0.042, 0.0, 0.0],
                contype=2, conaffinity=4, friction=[0.85, 0.02, 0.005],
                rgba=[0.8, 0.8, 0.8, 0.0],
            )
        elif b.name == 'humerus_l':
            b.add_geom(
                name='getup_humerus_l', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0.0, -0.04, 0.0, 0.005, -0.25, 0.0], size=[0.042, 0.0, 0.0],
                contype=2, conaffinity=4, friction=[0.85, 0.02, 0.005],
                rgba=[0.8, 0.8, 0.8, 0.0],
            )
        elif b.name == 'thoracic6':
            b.add_geom(
                name='getup_thorax', type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[0.04, 0.0, 0.0], size=[0.125, 0.0, 0.0],
                contype=2, conaffinity=4, friction=[0.75, 0.01, 0.001],
                rgba=[0.8, 0.8, 0.8, 0.0],
            )


def build_or_load_arena_model(
    source_xml: Path = DEFAULT_MS_HUMAN_XML,
    out_mjb: Path = ARENA_BODY,
    force: bool = False,
) -> mujoco.MjModel:
    """Compile (or load cached) MS-Human-700 + Stage 10 physical arena bodies/contacts."""
    if not force and Path(out_mjb).exists():
        return mujoco.MjModel.from_binary_path(str(out_mjb))

    from human_fly.free_root import build
    spec, _ = build(Path(source_xml))
    for g in spec.worldbody.geoms:
        if g.name == 'floor':
            g.contype = 5
            g.conaffinity = 3
    _add_getup_contacts(spec)

    wb = spec.worldbody
    for i in range(STEP_COUNT):
        b = wb.add_body(name=f'arena_step_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        b.add_geom(
            name=f'arena_step_{i}_g', type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(STEP_HALF), contype=5, conaffinity=3,
            friction=[1.0, 0.02, 0.01], rgba=[0.35, 0.45, 0.55, 0.0],
        )
    for i in range(DEBRIS_COUNT):
        b = wb.add_body(name=f'arena_debris_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        b.add_geom(
            name=f'arena_debris_{i}_g', type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(DEBRIS_HALF), contype=5, conaffinity=3,
            friction=[1.0, 0.02, 0.01], rgba=[0.78, 0.48, 0.21, 0.0],
        )
    for i in range(NDEBRIS_COUNT):
        b = wb.add_body(name=f'arena_ndebris_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        b.add_geom(
            name=f'arena_ndebris_{i}_g', type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(NDEBRIS_HALF), contype=5, conaffinity=3,
            friction=[1.0, 0.02, 0.01], rgba=[0.78, 0.48, 0.21, 0.0],
        )
    for i in range(PILLAR_COUNT):
        b = wb.add_body(name=f'arena_pillar_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        b.add_geom(
            name=f'arena_pillar_{i}_g', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[PILLAR_HALF[0], PILLAR_HALF[1], 0.0], contype=5, conaffinity=3,
            friction=[1.0, 0.02, 0.01], rgba=[0.88, 0.35, 0.24, 0.0],
        )
    for i in range(WALL_COUNT):
        b = wb.add_body(name=f'arena_wall_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        b.add_geom(
            name=f'arena_wall_{i}_g', type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(WALL_HALF), contype=5, conaffinity=3,
            friction=[0.22, 0.005, 0.001], rgba=[0.42, 0.48, 0.56, 0.0],
        )
    for i in range(RAMP_COUNT):
        b = wb.add_body(name=f'arena_ramp_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        b.add_geom(
            name=f'arena_ramp_{i}_g', type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(RAMP_HALF), contype=5, conaffinity=3,
            friction=[1.0, 0.02, 0.01], rgba=[0.44, 0.56, 0.46, 0.0],
        )
    for i in range(BAR_UP_COUNT):
        b = wb.add_body(name=f'arena_bar_up_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        b.add_geom(
            name=f'arena_bar_up_{i}_g', type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(BAR_UP_HALF), contype=5, conaffinity=3,
            friction=[1.0, 0.02, 0.01], rgba=[0.95, 0.72, 0.22, 0.0],
        )
    for i in range(BAR_LO_COUNT):
        b = wb.add_body(name=f'arena_bar_lo_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        b.add_geom(
            name=f'arena_bar_lo_{i}_g', type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(BAR_LO_HALF), contype=5, conaffinity=3,
            friction=[1.0, 0.02, 0.01], rgba=[0.95, 0.48, 0.22, 0.0],
        )
    for i in range(ROCK_COUNT):
        b = wb.add_body(name=f'arena_rock_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        sz = list(_ROCK_SIZE_BANK[i])
        gtype = mujoco.mjtGeom.mjGEOM_ELLIPSOID if (i % 3 == 1) else mujoco.mjtGeom.mjGEOM_BOX
        b.add_geom(
            name=f'arena_rock_{i}_g', type=gtype,
            size=sz, contype=5, conaffinity=3,
            friction=[0.78, 0.02, 0.01], rgba=[0.48, 0.50, 0.52, 0.0],
        )
    for i in range(BANANA_COUNT):
        b = wb.add_body(name=f'arena_banana_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        b.add_geom(
            name=f'arena_banana_{i}_g', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[BANANA_RADIUS, BANANA_HALF_H, 0.0], contype=5, conaffinity=3,
            friction=[0.025, 0.0005, 0.0001], rgba=[0.97, 0.85, 0.23, 0.0],
        )
    for i in range(MINE_COUNT):
        b = wb.add_body(name=f'arena_mine_{i}', mocap=True, pos=[0.0, 0.0, -20.0])
        b.add_geom(
            name=f'arena_mine_{i}_g', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[MINE_RADIUS, MINE_HALF_H, 0.0], contype=5, conaffinity=3,
            friction=[0.80, 0.005, 0.0001], rgba=[0.85, 0.22, 0.18, 0.0],
        )
    for i in range(ROLLER_COUNT):
        b = wb.add_body(name=f'arena_roller_{i}', pos=[100.0 + 3.0 * i, 100.0, 0.06])
        b.add_freejoint(name=f'arena_roller_{i}_jnt')
        b.add_geom(
            name=f'arena_roller_{i}_g', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[ROLLER_RADIUS, ROLLER_HALF_LEN, 0.0],
            quat=[0.70710678, 0.70710678, 0.0, 0.0],
            mass=3.5, contype=5, conaffinity=3,
            friction=[0.35, 0.002, 0.0001], rgba=[0.56, 0.70, 0.79, 0.0],
        )
    for i in range(LOOSE_COUNT):
        b = wb.add_body(name=f'arena_loose_{i}', pos=[100.0 + 3.0 * i, 110.0, 0.05])
        b.add_freejoint(name=f'arena_loose_{i}_jnt')
        sz = list(_LOOSE_SIZE_BANK[i])
        gtype = mujoco.mjtGeom.mjGEOM_ELLIPSOID if (i % 2 == 1) else mujoco.mjtGeom.mjGEOM_BOX
        b.add_geom(
            name=f'arena_loose_{i}_g', type=gtype,
            size=sz, mass=float(_LOOSE_MASS_BANK[i]),
            contype=5, conaffinity=3, friction=[0.70, 0.03, 0.01],
            solref=[0.015, 1.0], rgba=[0.66, 0.56, 0.44, 0.0],
        )

    model = spec.compile()
    out_p = Path(out_mjb)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(model, str(out_p))
    return model


def _loc_to_world(lx: float, ly: float, origin_xy: np.ndarray, ch: float, sh: float) -> tuple[float, float]:
    return (
        float(origin_xy[0]) + ch * float(lx) - sh * float(ly),
        float(origin_xy[1]) + sh * float(lx) + ch * float(ly),
    )


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]


def _euler_zyx_quat(roll: float, pitch: float, yaw: float) -> list[float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def transform_layout_to_world(
    scenario: dict[str, Any],
    origin_xy: np.ndarray,
    origin_ch: float,
    origin_sh: float,
    floor_z: float = 0.0,
) -> dict[str, list[dict[str, Any]]]:
    """Convert episode-local Stage 10 obstacles to world coordinates."""
    yaw0 = math.atan2(origin_sh, origin_ch)
    out: dict[str, list[dict[str, Any]]] = {
        'waypoints': [],
        'pillars': [],
        'walls': [],
        'ramps': [],
        'low_bars': [],
        'steps': [],
        'debris': [],
        'rocks': [],
        'loose_rocks': [],
        'rough_zones': [],
        'banana_peels': [],
        'landmines': [],
        'rollers': [],
        'pits': [],
        'sarlaccs': [],
    }
    for wp in scenario.get('waypoints', ()):
        wx, wy = _loc_to_world(wp[0], wp[1], origin_xy, origin_ch, origin_sh)
        out['waypoints'].append({'x': round(wx, 3), 'y': round(wy, 3)})
    for p in scenario.get('pillars', ()):
        px, py = _loc_to_world(p['x'], p['y'], origin_xy, origin_ch, origin_sh)
        out['pillars'].append({
            'x': round(px, 3), 'y': round(py, 3),
            'radius': float(p.get('radius', 0.42)), 'height': 2.0,
        })
    for wl in scenario.get('walls', ()):
        wx, wy = _loc_to_world(wl['x'], wl['y'], origin_xy, origin_ch, origin_sh)
        out['walls'].append({
            'x': round(wx, 3), 'y': round(wy, 3),
            'size_x': float(wl.get('size_x', 2.0 * WALL_HALF[0])),
            'size_y': float(wl.get('size_y', 2.0 * WALL_HALF[1])),
            'size_z': float(wl.get('size_z', 2.0 * WALL_HALF[2])),
            'yaw': round(yaw0 + float(wl.get('yaw', 0.0)), 4),
        })
    for rp in scenario.get('ramps', ()):
        rx, ry = _loc_to_world(rp['x'], rp['y'], origin_xy, origin_ch, origin_sh)
        out['ramps'].append({
            'x': round(rx, 3), 'y': round(ry, 3),
            'z_top': round(float(floor_z) + float(rp.get('z_top', 0.10)), 4),
            'size_x': float(rp.get('size_x', 2.0 * RAMP_HALF[0])),
            'size_y': float(rp.get('size_y', 2.0 * RAMP_HALF[1])),
            'size_z': float(rp.get('size_z', 2.0 * RAMP_HALF[2])),
            'roll': float(rp.get('roll', 0.0)),
            'pitch': float(rp.get('pitch', 0.0)),
            'yaw': round(yaw0 + float(rp.get('yaw', 0.0)), 4),
        })
    for b in scenario.get('low_bars', ()):
        bx, by = _loc_to_world(b['x'], b['y'], origin_xy, origin_ch, origin_sh)
        bar_d = {
            'x': round(bx, 3), 'y': round(by, 3), 'yaw': round(yaw0 + float(b.get('yaw', 0.0)), 4),
            'bar_bottom_z': float(b.get('bar_bottom_z', 1.56)),
            'width_y': float(b.get('width_y', 2.8)),
            'depth_x': float(b.get('depth_x', 0.22)),
        }
        if b.get('lower_bar_top_z', 0.0) > 0.0:
            bar_d['lower_bar_top_z'] = float(b['lower_bar_top_z'])
        out['low_bars'].append(bar_d)
    for st in scenario.get('steps', ()):
        sx, sy = _loc_to_world(st['x'], st['y'], origin_xy, origin_ch, origin_sh)
        out['steps'].append({
            'x': round(sx, 3), 'y': round(sy, 3),
            'z_top': round(float(floor_z) + float(st.get('z_top', 0.08)), 4),
            'size_x': float(st.get('size_x', 2.0 * STEP_HALF[0])),
            'size_y': float(st.get('size_y', 2.0 * STEP_HALF[1])),
            'size_z': float(st.get('size_z', 2.0 * STEP_HALF[2])),
            'yaw': round(yaw0 + float(st.get('yaw', 0.0)), 4),
        })
    for db in scenario.get('debris', ()):
        dx, dy = _loc_to_world(db['x'], db['y'], origin_xy, origin_ch, origin_sh)
        out['debris'].append({
            'x': round(dx, 3), 'y': round(dy, 3),
            'size_x': float(db.get('size_x', 2.0 * DEBRIS_HALF[0])),
            'size_y': float(db.get('size_y', 2.0 * DEBRIS_HALF[1])),
            'size_z': float(db.get('size_z', 2.0 * DEBRIS_HALF[2])),
            'yaw': round(yaw0 + float(db.get('yaw', 0.0)), 4),
        })
    for ri, rk in enumerate(scenario.get('rocks', ())):
        rx, ry = _loc_to_world(rk['x'], rk['y'], origin_xy, origin_ch, origin_sh)
        sz = _ROCK_SIZE_BANK[ri % ROCK_COUNT]
        out['rocks'].append({
            'x': round(rx, 3), 'y': round(ry, 3),
            'z_top': round(float(floor_z) + float(rk.get('z_top', 0.07)), 4),
            'size_x': float(rk.get('size_x', 2.0 * sz[0])),
            'size_y': float(rk.get('size_y', 2.0 * sz[1])),
            'size_z': float(rk.get('size_z', 2.0 * sz[2])),
            'roll': float(rk.get('roll', 0.0)),
            'pitch': float(rk.get('pitch', 0.0)),
            'yaw': round(yaw0 + float(rk.get('yaw', 0.0)), 4),
            'ellipsoid': bool((ri % 3) == 1),
        })
    for li, lr in enumerate(scenario.get('loose_rocks', ())):
        lx, ly = _loc_to_world(lr['x'], lr['y'], origin_xy, origin_ch, origin_sh)
        sz = _LOOSE_SIZE_BANK[li % LOOSE_COUNT]
        out['loose_rocks'].append({
            'x': round(lx, 3), 'y': round(ly, 3),
            'z': round(float(floor_z) + sz[2] + 0.015, 4),
            'size_x': float(2.0 * sz[0]),
            'size_y': float(2.0 * sz[1]),
            'size_z': float(2.0 * sz[2]),
            'mass': float(_LOOSE_MASS_BANK[li % LOOSE_COUNT]),
            'yaw': round(yaw0 + float(lr.get('yaw', 0.0)), 4),
            'ellipsoid': bool((li % 2) == 1),
        })
    for rz in scenario.get('rough_zones', ()):
        out['rough_zones'].append({'x_lo': float(rz['x_lo']), 'x_hi': float(rz['x_hi'])})
    for bp in scenario.get('banana_peels', ()):
        bx, by = _loc_to_world(bp['x'], bp['y'], origin_xy, origin_ch, origin_sh)
        out['banana_peels'].append({
            'x': round(bx, 3), 'y': round(by, 3),
            'radius': float(bp.get('radius', BANANA_RADIUS)),
            'avoid': bool(bp.get('avoid', True)),
        })
    for lm in scenario.get('landmines', ()):
        lx, ly = _loc_to_world(lm['x'], lm['y'], origin_xy, origin_ch, origin_sh)
        lm_d: dict[str, Any] = {
            'x': round(lx, 3), 'y': round(ly, 3),
            'radius': float(lm.get('radius', MINE_RADIUS)),
            'avoid': bool(lm.get('avoid', True)),
            'triggered_time': None,
        }
        if 'z' in lm:
            lm_d['z'] = round(float(floor_z) + float(lm['z']), 4)
        if 'wall_normal' in lm and lm['wall_normal'] is not None:
            wnx, wny, wnz = (float(lm['wall_normal'][0]), float(lm['wall_normal'][1]), float(lm['wall_normal'][2]))
            # Rotate episode-local wall normal into world frame
            lm_d['wall_normal'] = [
                round(origin_ch * wnx - origin_sh * wny, 4),
                round(origin_sh * wnx + origin_ch * wny, 4),
                round(wnz, 4),
            ]
        if 'blast_dir' in lm and lm['blast_dir'] is not None:
            bdx, bdy = float(lm['blast_dir'][0]), float(lm['blast_dir'][1])
            lm_d['blast_dir'] = [
                round(origin_ch * bdx - origin_sh * bdy, 4),
                round(origin_sh * bdx + origin_ch * bdy, 4),
            ]
        out['landmines'].append(lm_d)
    for rl in scenario.get('rollers', ()):
        rx, ry = _loc_to_world(rl['x'], rl['y'], origin_xy, origin_ch, origin_sh)
        out['rollers'].append({
            'x': round(rx, 3), 'y': round(ry, 3),
            'z': round(float(floor_z) + ROLLER_RADIUS + 0.002, 4),
            'radius': float(rl.get('radius', ROLLER_RADIUS)),
            'length': float(rl.get('length', 2.0 * ROLLER_HALF_LEN)),
            'yaw': round(yaw0 + float(rl.get('yaw', 0.0)), 4),
        })
    for pt in scenario.get('pits', ()):
        px, py = _loc_to_world(pt['x'], pt['y'], origin_xy, origin_ch, origin_sh)
        out['pits'].append({
            'x': round(px, 3), 'y': round(py, 3),
            'z_top': round(float(floor_z) + float(pt.get('z_top', 0.0)), 4),
            'size_x': float(pt.get('size_x', 2.2)),
            'size_y': float(pt.get('size_y', 2.2)),
            'yaw': round(yaw0 + float(pt.get('yaw', 0.0)), 4),
            'shape': str(pt.get('shape', 'box')),
        })
    for sl in scenario.get('sarlaccs', ()):
        sx, sy = _loc_to_world(sl['x'], sl['y'], origin_xy, origin_ch, origin_sh)
        out['sarlaccs'].append({
            'x': round(sx, 3), 'y': round(sy, 3),
            'z_top': round(float(floor_z) + float(sl.get('z_top', 0.0)), 4),
            'radius': float(sl.get('radius', 1.32)),
            'maw_radius': float(sl.get('maw_radius', 0.50)),
            'grab_prob': float(sl.get('grab_prob', 0.65)),
            'grab_events': [],
        })
    out['surface_patches'] = []
    for sp in scenario.get('surface_patches', ()):
        px, py = _loc_to_world(sp['x'], sp['y'], origin_xy, origin_ch, origin_sh)
        out['surface_patches'].append({
            'x': round(px, 3), 'y': round(py, 3),
            'z_top': round(float(floor_z) + float(sp.get('z_top', 0.0)), 4),
            'kind': str(sp.get('kind', 'thick_ice')),  # thick_ice | thin_ice | sand | quicksand
            'size_x': float(sp.get('size_x', 2.4)),
            'size_y': float(sp.get('size_y', 2.0)),
            'yaw': round(yaw0 + float(sp.get('yaw', 0.0)), 4),
            'crack_threshold': float(sp.get('crack_threshold', 0.70)),
            'stress': 0.0,
            'broken_time': None,
            'sink_depth': 0.0,
        })
    return out


def get_loose_rock_body_ids(model: mujoco.MjModel, count: int) -> list[int]:
    """Return MuJoCo body IDs for the first `count` dynamic loose rocks."""
    bids: list[int] = []
    for i in range(min(int(count), LOOSE_COUNT)):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'arena_loose_{i}')
        if bid >= 0:
            bids.append(int(bid))
    return bids


def apply_arena_layout(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    layout_world: dict[str, list[dict[str, Any]]],
    floor_z: float = 0.0,
) -> list[int]:
    """Place ALL physical Stage 10 mocap & free-joint bodies; returns active roller body IDs."""
    def _set_mocap(prefix: str, count: int, items: list[dict[str, Any]], z_fn, quat_fn=None) -> None:
        for i in range(count):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{prefix}_{i}')
            if bid < 0:
                continue
            mid = int(model.body_mocapid[bid])
            if mid < 0:
                continue
            if i < len(items):
                it = items[i]
                data.mocap_pos[mid] = [float(it['x']), float(it['y']), float(z_fn(i, it))]
                data.mocap_quat[mid] = quat_fn(it) if quat_fn is not None else _yaw_quat(float(it.get('yaw', 0.0)))
            else:
                data.mocap_pos[mid] = [0.0, 0.0, float(floor_z) - 20.0]
                data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

    _set_mocap('arena_step', STEP_COUNT, layout_world.get('steps', []), lambda _i, it: float(it['z_top']) - STEP_HALF[2])

    debris_all = layout_world.get('debris', [])
    wide_debris, narrow_debris = [], []
    for d in debris_all:
        sy_d = float(d.get('size_y', 2.0 * DEBRIS_HALF[1]))
        (wide_debris if sy_d >= 1.60 else narrow_debris).append(d)
    if wide_debris or narrow_debris:
        _set_mocap('arena_debris', DEBRIS_COUNT, wide_debris, lambda _i, it: float(floor_z) + 0.5 * float(it.get('size_z', 2.0 * DEBRIS_HALF[2])))
        _set_mocap('arena_ndebris', NDEBRIS_COUNT, narrow_debris, lambda _i, it: float(floor_z) + 0.5 * float(it.get('size_z', 2.0 * NDEBRIS_HALF[2])))
    else:
        _set_mocap('arena_debris', DEBRIS_COUNT, [], lambda _i, it: float(floor_z))
        _set_mocap('arena_ndebris', NDEBRIS_COUNT, [], lambda _i, it: float(floor_z))

    _set_mocap('arena_pillar', PILLAR_COUNT, layout_world.get('pillars', []), lambda _i, _it: float(floor_z) + PILLAR_HALF[1])
    _set_mocap('arena_wall', WALL_COUNT, layout_world.get('walls', []), lambda _i, _it: float(floor_z) + WALL_HALF[2])
    _set_mocap(
        'arena_ramp',
        RAMP_COUNT,
        layout_world.get('ramps', []),
        lambda _i, it: float(it['z_top']) - RAMP_HALF[2] / max(0.5, math.cos(float(it.get('pitch', 0.0))) * math.cos(float(it.get('roll', 0.0)))),
        quat_fn=lambda it: _euler_zyx_quat(float(it.get('roll', 0.0)), float(it.get('pitch', 0.0)), float(it.get('yaw', 0.0))),
    )

    bars_up = layout_world.get('low_bars', [])
    bars_lo = [b for b in bars_up if float(b.get('lower_bar_top_z', 0.0)) > 0.0]
    _set_mocap('arena_bar_up', BAR_UP_COUNT, bars_up, lambda _i, it: float(floor_z) + float(it.get('bar_bottom_z', 1.56)) + BAR_UP_HALF[2])
    _set_mocap('arena_bar_lo', BAR_LO_COUNT, bars_lo, lambda _i, it: float(floor_z) + float(it.get('lower_bar_top_z', 0.32)) - BAR_LO_HALF[2])

    rocks = layout_world.get('rocks', [])
    _set_mocap(
        'arena_rock',
        ROCK_COUNT,
        rocks,
        lambda i, it: float(it['z_top']) - _ROCK_SIZE_BANK[i % ROCK_COUNT][2],
        quat_fn=lambda it: _euler_zyx_quat(float(it.get('roll', 0.0)), float(it.get('pitch', 0.0)), float(it.get('yaw', 0.0))),
    )
    _set_mocap('arena_banana', BANANA_COUNT, layout_world.get('banana_peels', []), lambda _i, _it: float(floor_z) + BANANA_HALF_H)
    def _mine_quat(it: dict[str, Any]) -> list[float]:
        wn = it.get('wall_normal')
        if wn is not None and len(wn) >= 3:
            nx, ny, nz = float(wn[0]), float(wn[1]), float(wn[2])
            nrm = max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
            nx, ny, nz = nx / nrm, ny / nrm, nz / nrm
            # Quaternion rotating +Z ([0,0,1]) to (nx, ny, nz)
            dot = max(-1.0, min(1.0, nz))
            if dot > 0.9999:
                return [1.0, 0.0, 0.0, 0.0]
            if dot < -0.9999:
                return [0.0, 1.0, 0.0, 0.0]
            cx, cy, cz = -ny, nx, 0.0
            w = 1.0 + dot
            qn = math.sqrt(w * w + cx * cx + cy * cy + cz * cz)
            return [w / qn, cx / qn, cy / qn, cz / qn]
        return [1.0, 0.0, 0.0, 0.0]

    _set_mocap(
        'arena_mine', MINE_COUNT, layout_world.get('landmines', []),
        lambda _i, it: float(it['z']) if 'z' in it else (float(floor_z) + MINE_HALF_H),
        quat_fn=_mine_quat,
    )
    # Physical bottomless pit cutouts: disable global floor collision cleanly via contype/conaffinity=0
    # WITHOUT mutating model.geom_pos[floor_gid, 2] and preserving original upper-body+foot collision bits (e.g. 5/3 or 7/7)!
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    if floor_gid >= 0:
        orig_ct = int(model.geom_contype[floor_gid])
        orig_ca = int(model.geom_conaffinity[floor_gid])
        cache = getattr(apply_arena_layout, '_floor_bits', None)
        if cache is None:
            cache = {}
            setattr(apply_arena_layout, '_floor_bits', cache)
        m_key = id(model)
        if m_key not in cache and (orig_ct != 0 or orig_ca != 0):
            cache[m_key] = (orig_ct, orig_ca)
        rest_ct, rest_ca = cache.get(m_key, (5, 3))
        if layout_world.get('pits'):
            model.geom_contype[floor_gid] = 0
            model.geom_conaffinity[floor_gid] = 0
        else:
            model.geom_contype[floor_gid] = rest_ct
            model.geom_conaffinity[floor_gid] = rest_ca
        model.geom_pos[floor_gid, 2] = float(floor_z)

    active_roller_bids: list[int] = []
    rollers = layout_world.get('rollers', [])
    for i in range(ROLLER_COUNT):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'arena_roller_{i}')
        if bid < 0:
            continue
        jid = int(model.body_jntadr[bid])
        qadr = int(model.jnt_qposadr[jid])
        dadr = int(model.jnt_dofadr[jid])
        if i < len(rollers):
            rl = rollers[i]
            data.qpos[qadr:qadr + 3] = [float(rl['x']), float(rl['y']), float(floor_z) + ROLLER_RADIUS + 0.002]
            data.qpos[qadr + 3:qadr + 7] = _yaw_quat(float(rl.get('yaw', 0.0)))
            data.qvel[dadr:dadr + 6] = 0.0
            active_roller_bids.append(bid)
        else:
            data.qpos[qadr:qadr + 3] = [100.0 + 3.0 * i, 100.0, float(floor_z) + ROLLER_RADIUS + 0.002]
            data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            data.qvel[dadr:dadr + 6] = 0.0

    loose_rocks = layout_world.get('loose_rocks', [])
    for i in range(LOOSE_COUNT):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'arena_loose_{i}')
        if bid < 0:
            continue
        jid = int(model.body_jntadr[bid])
        qadr = int(model.jnt_qposadr[jid])
        dadr = int(model.jnt_dofadr[jid])
        sz = _LOOSE_SIZE_BANK[i % LOOSE_COUNT]
        if i < len(loose_rocks):
            lr = loose_rocks[i]
            data.qpos[qadr:qadr + 3] = [float(lr['x']), float(lr['y']), float(lr.get('z', float(floor_z) + sz[2] + 0.01))]
            data.qpos[qadr + 3:qadr + 7] = _yaw_quat(float(lr.get('yaw', 0.0)))
            data.qvel[dadr:dadr + 6] = 0.0
        else:
            data.qpos[qadr:qadr + 3] = [100.0 + 3.0 * i, 110.0, float(floor_z) + sz[2] + 0.005]
            data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            data.qvel[dadr:dadr + 6] = 0.0

    mujoco.mj_forward(model, data)
    return active_roller_bids


def set_floor_collision_enabled(model: mujoco.MjModel, enabled: bool) -> None:
    """Safely toggle global `floor` geom collision bits while preserving original upper-body/foot masks."""
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    if floor_gid < 0:
        return
    orig_ct = int(model.geom_contype[floor_gid])
    orig_ca = int(model.geom_conaffinity[floor_gid])
    cache = getattr(apply_arena_layout, '_floor_bits', None)
    if cache is None:
        cache = {}
        setattr(apply_arena_layout, '_floor_bits', cache)
    m_key = id(model)
    if m_key not in cache and (orig_ct != 0 or orig_ca != 0):
        cache[m_key] = (orig_ct, orig_ca)
    rest_ct, rest_ca = cache.get(m_key, (5, 3))
    if enabled:
        model.geom_contype[floor_gid] = rest_ct
        model.geom_conaffinity[floor_gid] = rest_ca
    else:
        model.geom_contype[floor_gid] = 0
        model.geom_conaffinity[floor_gid] = 0


def validate_no_hazard_overlaps(scenario: dict[str, Any], *, min_clearance: float = 0.02) -> list[str]:
    """Check that floor rocks, loose rocks, debris, rollers, banana peels, and floor landmines do not clip each other."""
    items: list[tuple[str, float, float, float]] = []
    for i, rk in enumerate(scenario.get('rocks', ())):
        rx = 0.5 * float(rk.get('size_x', 2.0 * _ROCK_SIZE_BANK[i % ROCK_COUNT][0]))
        ry = 0.5 * float(rk.get('size_y', 2.0 * _ROCK_SIZE_BANK[i % ROCK_COUNT][1]))
        items.append((f'rock[{i}]', float(rk['x']), float(rk['y']), 0.85 * max(rx, ry)))
    for i, lr in enumerate(scenario.get('loose_rocks', ())):
        lx = 0.5 * float(lr.get('size_x', 2.0 * _LOOSE_SIZE_BANK[i % LOOSE_COUNT][0]))
        ly = 0.5 * float(lr.get('size_y', 2.0 * _LOOSE_SIZE_BANK[i % LOOSE_COUNT][1]))
        items.append((f'loose_rock[{i}]', float(lr['x']), float(lr['y']), max(lx, ly)))
    for i, lm in enumerate(scenario.get('landmines', ())):
        if lm.get('wall_normal') is not None:
            continue
        items.append((f'landmine[{i}]', float(lm['x']), float(lm['y']), float(lm.get('radius', MINE_RADIUS))))
    for i, bp in enumerate(scenario.get('banana_peels', ())):
        items.append((f'banana[{i}]', float(bp['x']), float(bp['y']), float(bp.get('radius', BANANA_RADIUS))))
    # Also check circular floor items against axis-oriented rollers and curbs
    overlaps: list[str] = []
    for a_i in range(len(items)):
        na, ax, ay, ra = items[a_i]
        for b_i in range(a_i + 1, len(items)):
            nb, bx, by, rb = items[b_i]
            d = math.hypot(ax - bx, ay - by)
            req = ra + rb + float(min_clearance)
            if d < req:
                overlaps.append(f'{na} ({ax:.2f},{ay:.2f}) clips {nb} ({bx:.2f},{by:.2f}): dist={d:.3f} < {req:.3f}')
    for ri, rl in enumerate(scenario.get('rollers', ())):
        rx, ry = float(rl['x']), float(rl['y'])
        ryaw = float(rl.get('yaw', 0.0))
        cr, sr = math.cos(ryaw), math.sin(ryaw)
        hr_x = float(rl.get('radius', ROLLER_RADIUS))
        hr_y = 0.5 * float(rl.get('length', 2.0 * ROLLER_HALF_LEN))
        for na, ax, ay, ra in items:
            dx, dy = ax - rx, ay - ry
            lx = abs(cr * dx + sr * dy)
            ly = abs(-sr * dx + cr * dy)
            if lx < (hr_x + ra + float(min_clearance)) and ly < (hr_y + ra + float(min_clearance)):
                overlaps.append(f'{na} ({ax:.2f},{ay:.2f}) clips roller[{ri}] ({rx:.2f},{ry:.2f})')
    for di, db in enumerate(scenario.get('debris', ())):
        dx0, dy0 = float(db['x']), float(db['y'])
        dyaw = float(db.get('yaw', 0.0))
        cd, sd = math.cos(dyaw), math.sin(dyaw)
        hd_x = 0.5 * float(db.get('size_x', 2.0 * DEBRIS_HALF[0]))
        hd_y = 0.5 * float(db.get('size_y', 2.0 * DEBRIS_HALF[1]))
        for na, ax, ay, ra in items:
            dx, dy = ax - dx0, ay - dy0
            lx = abs(cd * dx + sd * dy)
            ly = abs(-sd * dx + cd * dy)
            if lx < (hd_x + ra + float(min_clearance)) and ly < (hd_y + ra + float(min_clearance)):
                overlaps.append(f'{na} ({ax:.2f},{ay:.2f}) clips debris[{di}] ({dx0:.2f},{dy0:.2f})')
    return overlaps


def read_roller_poses(data: mujoco.MjData, roller_body_ids: list[int]) -> list[float]:
    """Flatten `[x, y, z, qw, qx, qy, qz]` for every active dynamic body on the current frame."""
    out: list[float] = []
    for bid in roller_body_ids:
        out.extend(float(v) for v in data.xpos[bid])
        out.extend(float(v) for v in data.xquat[bid])
    return out


read_loose_poses = read_roller_poses


def _ramp_surface_z(rp: dict[str, Any], x: float, y: float) -> float | None:
    """Exact world top-surface elevation of a pitched/rolled/yawed ground ramp slab at `(x, y)`."""
    yaw = float(rp.get('yaw', 0.0))
    pitch = float(rp.get('pitch', 0.0))
    roll = float(rp.get('roll', 0.0))
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx, dy = float(x) - float(rp['x']), float(y) - float(rp['y'])
    lx = cy * dx + sy * dy
    ly = -sy * dx + cy * dy
    hx = 0.5 * float(rp.get('size_x', 2.0 * RAMP_HALF[0])) + 0.04
    hy = 0.5 * float(rp.get('size_y', 2.0 * RAMP_HALF[1])) + 0.04
    if abs(lx) <= hx and abs(ly) <= hy:
        return float(rp['z_top']) - lx * math.tan(pitch) + ly * math.tan(roll)
    return None


def local_ground_z(layout_world: dict[str, list[dict[str, Any]]], x: float, y: float, floor_z: float = 0.0) -> float:
    """Return support surface elevation beneath `(x, y)` (floor, step, curved ramp, or fixed rock top)."""
    z_best = float(floor_z)
    for st in layout_world.get('steps', ()):
        yaw = float(st.get('yaw', 0.0))
        cy, sy = math.cos(yaw), math.sin(yaw)
        dx, dy = float(x) - float(st['x']), float(y) - float(st['y'])
        lx = cy * dx + sy * dy
        ly = -sy * dx + cy * dy
        hx = 0.5 * float(st.get('size_x', 2.0 * STEP_HALF[0])) + 0.04
        hy = 0.5 * float(st.get('size_y', 2.0 * STEP_HALF[1])) + 0.04
        if abs(lx) <= hx and abs(ly) <= hy:
            z_best = max(z_best, float(st['z_top']))
    for rp in layout_world.get('ramps', ()):
        zr = _ramp_surface_z(rp, x, y)
        if zr is not None:
            z_best = max(z_best, zr)
    for rk in layout_world.get('rocks', ()):
        yaw = float(rk.get('yaw', 0.0))
        cy, sy = math.cos(yaw), math.sin(yaw)
        dx, dy = float(x) - float(rk['x']), float(y) - float(rk['y'])
        lx = cy * dx + sy * dy
        ly = -sy * dx + cy * dy
        hx = 0.5 * float(rk.get('size_x', 0.36)) + 0.03
        hy = 0.5 * float(rk.get('size_y', 0.36)) + 0.03
        if abs(lx) <= hx and abs(ly) <= hy:
            z_best = max(z_best, float(rk['z_top']))
    return z_best


def lookdown_fovea_clarity(head_pitch_rad):
    """Foveated gaze clarity from `T1_head_neck_FE` (`< 0` looks down -> `1.0`, `0` level -> `0.26`)."""
    if hasattr(head_pitch_rad, 'clamp'):
        return ((0.10 - head_pitch_rad) / 0.38).clamp(0.25, 1.0)
    return float(np.clip((0.10 - float(head_pitch_rad)) / 0.38, 0.25, 1.0))


def sample_lookdown_heightmap_cpu(
    layout_world: dict[str, list[dict[str, Any]]],
    pelvis_xy: np.ndarray | tuple[float, float],
    c_h: float,
    s_h: float,
    support_z: float,
    head_pitch_rad: float = -0.05,
    *,
    floor_z: float = 0.0,
    live_rollers_xy: list[tuple[float, float, float]] | None = None,
    live_loose_xy: list[tuple[float, float, float]] | None = None,
) -> np.ndarray:
    """Sample 24-D egocentric look-down visible surface elevation `(z_surface - support_z)` ahead of feet."""
    px, py = float(pelvis_xy[0]), float(pelvis_xy[1])
    clarity = lookdown_fovea_clarity(head_pitch_rad)
    out = np.zeros((TERRAIN_SCAN_DIM,), dtype=np.float32)
    steps = layout_world.get('steps', ())
    ramps = layout_world.get('ramps', ())
    debris = layout_world.get('debris', ())
    rocks = layout_world.get('rocks', ())
    mines = layout_world.get('landmines', ())
    pits = layout_world.get('pits', ())
    sarlaccs = layout_world.get('sarlaccs', ())
    roller_yaws = [float(rl.get('yaw', 0.0)) for rl in layout_world.get('rollers', ())]
    rollers = live_rollers_xy if live_rollers_xy is not None else [
        (float(rl['x']), float(rl['y']), float(floor_z) + 2.0 * float(rl.get('radius', ROLLER_RADIUS)), float(rl.get('yaw', 0.0)))
        for rl in layout_world.get('rollers', ())
    ]
    loose = live_loose_xy if live_loose_xy is not None else [
        (float(lr['x']), float(lr['y']), float(lr.get('z', float(floor_z) + 0.06)) + 0.5 * float(lr.get('size_z', 0.08)))
        for lr in layout_world.get('loose_rocks', ())
    ]
    idx = 0
    for ox in TERRAIN_X_OFFSETS:
        for oy in TERRAIN_Y_OFFSETS:
            wx = px + c_h * ox - s_h * oy
            wy = py + s_h * ox + c_h * oy
            zb = float(floor_z)
            for st in steps:
                yaw = float(st.get('yaw', 0.0))
                cy, sy = math.cos(yaw), math.sin(yaw)
                dx, dy = wx - float(st['x']), wy - float(st['y'])
                if abs(cy * dx + sy * dy) <= 0.5 * float(st.get('size_x', 2.0 * STEP_HALF[0])) + 0.03 and abs(-sy * dx + cy * dy) <= 0.5 * float(st.get('size_y', 2.0 * STEP_HALF[1])) + 0.03:
                    zb = max(zb, float(st['z_top']))
            for rp in ramps:
                zr = _ramp_surface_z(rp, wx, wy)
                if zr is not None:
                    zb = max(zb, zr)
            for lm in mines:
                if lm.get('triggered_time') is None and lm.get('wall_normal') is None:
                    dx, dy = wx - float(lm['x']), wy - float(lm['y'])
                    if dx * dx + dy * dy <= (float(lm.get('radius', MINE_RADIUS)) + 0.08) ** 2:
                        # Mark armed floor mine as a distinct +0.18 m hazard spike in the foveated look-down heightmap
                        zb = max(zb, float(floor_z) + 0.18)
            in_pit = False
            for pt in pits:
                pyaw = float(pt.get('yaw', 0.0))
                cy, sy = math.cos(pyaw), math.sin(pyaw)
                dx, dy = wx - float(pt['x']), wy - float(pt['y'])
                if abs(cy * dx + sy * dy) <= 0.5 * float(pt.get('size_x', 2.2)) + 0.05 and abs(-sy * dx + cy * dy) <= 0.5 * float(pt.get('size_y', 2.2)) + 0.05:
                    in_pit = True
                    break
            if in_pit and zb <= float(floor_z) + 0.015:
                zb = float(floor_z) - 0.80
            for sl in sarlaccs:
                dx, dy = wx - float(sl['x']), wy - float(sl['y'])
                if dx * dx + dy * dy <= float(sl.get('radius', 1.32)) ** 2 and zb <= float(floor_z) + 0.015:
                    zb = min(zb, float(floor_z) - 0.45)
            for db in debris:
                yaw = float(db.get('yaw', 0.0))
                cy, sy = math.cos(yaw), math.sin(yaw)
                dx, dy = wx - float(db['x']), wy - float(db['y'])
                if abs(cy * dx + sy * dy) <= 0.5 * float(db.get('size_x', 2.0 * DEBRIS_HALF[0])) + 0.05 and abs(-sy * dx + cy * dy) <= 0.5 * float(db.get('size_y', 2.0 * DEBRIS_HALF[1])) + 0.04:
                    zb = max(zb, float(floor_z) + float(db.get('size_z', 2.0 * DEBRIS_HALF[2])))
            for rk in rocks:
                yaw = float(rk.get('yaw', 0.0))
                cy, sy = math.cos(yaw), math.sin(yaw)
                dx, dy = wx - float(rk['x']), wy - float(rk['y'])
                if abs(cy * dx + sy * dy) <= 0.5 * float(rk.get('size_x', 0.36)) + 0.04 and abs(-sy * dx + cy * dy) <= 0.5 * float(rk.get('size_y', 0.36)) + 0.04:
                    zb = max(zb, float(rk['z_top']))
            for ri_r, r_item in enumerate(rollers):
                rx, ry, rz = float(r_item[0]), float(r_item[1]), float(r_item[2])
                ryaw = float(r_item[3]) if len(r_item) >= 4 else (roller_yaws[ri_r] if ri_r < len(roller_yaws) else 0.0)
                cr, sr = math.cos(ryaw), math.sin(ryaw)
                drx, dry = wx - rx, wy - ry
                if abs(cr * drx + sr * dry) <= 0.16 and abs(-sr * drx + cr * dry) <= 0.46:
                    zb = max(zb, rz)
            for lx, ly, lz in loose:
                if (wx - lx) * (wx - lx) + (wy - ly) * (wy - ly) <= 0.16 * 0.16:
                    zb = max(zb, float(lz))
            dz = float(np.clip(zb - float(support_z), -0.80, 0.45))
            out[idx] = np.float32(dz * clarity)
            idx += 1
    return out


def sample_tactile_and_golgi_cpu(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    c_h: float,
    s_h: float,
    foot_bids: list[int],
    hand_bids: list[int] | None = None,
    leg_r_act_idx: np.ndarray | None = None,
    leg_l_act_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Compute 16-D ego-frame tactile foot/hand contact forces + Golgi leg tension summary on CPU."""
    out = np.zeros((TACTILE_DIM,), dtype=np.float32)
    body_f = {int(b): np.zeros(3, dtype=np.float64) for b in foot_bids}
    if hand_bids:
        for b in hand_bids:
            body_f[int(b)] = np.zeros(3, dtype=np.float64)
    c_buf = np.zeros(6, dtype=np.float64)
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        b1 = int(model.geom_bodyid[con.geom1])
        b2 = int(model.geom_bodyid[con.geom2])
        if b1 not in body_f and b2 not in body_f:
            continue
        mujoco.mj_contactForce(model, data, ci, c_buf)
        # Contact frame rows: con.frame[0:3]=normal (geom1->geom2), [3:6]=t1, [6:9]=t2
        fr = con.frame.reshape(3, 3)
        f_world = fr.T @ c_buf[:3]  # force exerted by geom1 on geom2
        if b2 in body_f:
            body_f[b2] += f_world
        if b1 in body_f:
            body_f[b1] -= f_world
    bw = 750.0
    for fi, bid in enumerate(foot_bids[:4]):
        fw = body_f[int(bid)]
        fx_e = (c_h * fw[0] + s_h * fw[1]) / bw
        fy_e = (-s_h * fw[0] + c_h * fw[1]) / bw
        fz_e = fw[2] / bw
        out[3 * fi + 0] = float(np.clip(fz_e, -2.0, 2.0))
        out[3 * fi + 1] = float(np.clip(fx_e, -2.0, 2.0))
        out[3 * fi + 2] = float(np.clip(fy_e, -2.0, 2.0))
    if hand_bids and len(hand_bids) >= 2:
        out[12] = float(np.clip(np.linalg.norm(body_f[int(hand_bids[0])]) / 400.0, 0.0, 2.0))
        out[13] = float(np.clip(np.linalg.norm(body_f[int(hand_bids[1])]) / 400.0, 0.0, 2.0))
    # Golgi tendon organ muscle tension summary (normalized |actuator_force| on right/left legs)
    af = np.abs(data.actuator_force) if hasattr(data, 'actuator_force') and len(data.actuator_force) > 0 else np.abs(data.act)
    if leg_r_act_idx is not None and len(leg_r_act_idx) > 0:
        out[14] = float(np.clip(np.mean(af[leg_r_act_idx]) / 350.0, 0.0, 2.5))
    else:
        out[14] = float(np.clip(np.mean(data.act[:350]), 0.0, 1.5))
    if leg_l_act_idx is not None and len(leg_l_act_idx) > 0:
        out[15] = float(np.clip(np.mean(af[leg_l_act_idx]) / 350.0, 0.0, 2.5))
    else:
        out[15] = float(np.clip(np.mean(data.act[350:]), 0.0, 1.5))
    return out


def get_leg_actuator_indices(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Identify ALL right/left lower-limb actuator indices (39/side) for bilateral Golgi leg tension readout."""
    leg_keys = (
        'hip', 'knee', 'ankle', 'subtalar', 'mtp',
        'glut', 'glmax', 'glmed', 'glmin',
        'vas', 'rect_fem', 'recfem', 'bifem', 'bflh', 'bfsh',
        'semimem', 'semiten', 'soleus', 'gas', 'tib', 'per',
        'edl', 'ehl', 'fdl', 'fhl',
        'add_', 'addbrev', 'addlong', 'addmag',
        'psoas', 'ps_l', 'iliacus', 'sart', 'tfl', 'grac', 'piri', 'pect', 'quad_fem', 'gem', 'obt',
    )
    r_idx, l_idx = [], []
    for i in range(int(model.nu)):
        nm = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or '').lower()
        if any(k in nm for k in leg_keys):
            if nm.endswith('_r') or '_r_' in nm:
                r_idx.append(i)
            elif nm.endswith('_l') or '_l_' in nm:
                l_idx.append(i)
    return np.asarray(r_idx, dtype=np.int64), np.asarray(l_idx, dtype=np.int64)


class CentralComplexHazardMemory:
    """Short-term (~2.5 s) Drosophila Central-Complex egocentric path-integrated hazard memory (4-D)."""

    def __init__(self, *, decay_s: float = 2.5, dt: float = 0.02):
        self.decay = float(math.exp(-dt / max(0.2, decay_s)))
        self._state = np.zeros((CX_MEM_DIM,), dtype=np.float32)

    def reset(self) -> None:
        self._state.fill(0.0)

    def step(
        self,
        terrain_24: np.ndarray,
        tactile_16: np.ndarray,
        *,
        dyaw: float = 0.0,
    ) -> np.ndarray:
        """Update and return 4-D `[mem_ahead_haz, mem_drop_pit, mem_left_haz, mem_right_haz]`."""
        self._state *= self.decay
        # Rotate remembered left/right hazard gently with body yaw turn (path integration)
        if abs(dyaw) > 1e-4:
            l_old, r_old = float(self._state[2]), float(self._state[3])
            shift = float(np.clip(dyaw * 0.65, -0.5, 0.5))
            if shift > 0.0:  # turning left moves ahead/left hazards toward right
                self._state[3] = min(1.0, r_old + shift * float(self._state[0]))
            else:
                self._state[2] = min(1.0, l_old + (-shift) * float(self._state[0]))
        grid = terrain_24.reshape(6, 4)
        ahead_pos = float(np.clip(np.max(grid[:4, 1:3]) / 0.16, 0.0, 1.0))
        # Threshold above normal flat-ground heel-strike braking GRF (~0.25-0.40) so empty floors stay quiet
        raw_bump = max(-float(tactile_16[4]), -float(tactile_16[10]), -float(tactile_16[1]), -float(tactile_16[7]))
        bump_x = float(np.clip((raw_bump - 0.48) / 0.45, 0.0, 1.0))
        drop_neg = float(np.clip(-np.min(grid[:5, :]) / 0.30, 0.0, 1.0))
        left_h = float(np.clip(max(float(np.max(grid[:4, 2:])), -float(np.min(grid[:4, 2:]))) / 0.18, 0.0, 1.0))
        right_h = float(np.clip(max(float(np.max(grid[:4, :2])), -float(np.min(grid[:4, :2]))) / 0.18, 0.0, 1.0))
        self._state[0] = max(float(self._state[0]), ahead_pos, bump_x)
        self._state[1] = max(float(self._state[1]), drop_neg)
        self._state[2] = max(float(self._state[2]), left_h)
        self._state[3] = max(float(self._state[3]), right_h)
        return self._state.copy()


def compute_hazard_gaze_cue(
    *,
    target_dx: float = 4.0,
    target_dy: float = 0.0,
    target_z_rel: float = 0.0,
    hazard_alert: float = 0.0,
    swatter_alert: float = 0.0,
    is_roll_or_down: bool = False,
) -> np.ndarray:
    """Compute 4-D active gaze target `[gaze_pitch_cmd, gaze_yaw_cmd, hazard_alert, swatter_alert]`.

    `T1_head_neck_FE < 0` pitches the head DOWN toward the ground/feet/obstacles;
    `T1_head_neck_AR > 0` rotates the head LEFT (`+Y`).
    """
    if is_roll_or_down:
        return np.array([-0.40, 0.0, float(hazard_alert), float(swatter_alert)], dtype=np.float32)
    dist_x = max(0.45, float(target_dx))
    yaw = float(np.clip(math.atan2(float(target_dy), dist_x), -0.28, 0.28))
    if swatter_alert > 0.5:
        pitch = float(np.clip(math.atan2(float(target_z_rel), dist_x), -0.35, 0.30))
    elif hazard_alert > 0.5 or float(target_z_rel) < -0.15:
        pitch = float(np.clip(math.atan2(float(target_z_rel), dist_x), -0.44, 0.28))
    else:
        pitch = -0.05
    return np.array([pitch, yaw, float(np.clip(hazard_alert, 0.0, 1.0)), float(np.clip(swatter_alert, 0.0, 1.0))], dtype=np.float32)


class LandmineController:
    """Checks foot & upper-body contacts with floor AND wall-mounted corner mines."""

    def __init__(self, mines_world: list[dict[str, Any]], *, floor_z: float = 0.0, blast_ticks: int = 5):
        self.mines = mines_world
        self.floor_z = float(floor_z)
        self.blast_ticks = max(1, int(blast_ticks))
        self._remaining = 0
        self._force_pelvis = np.zeros(3, dtype=np.float64)
        self._force_body = np.zeros(3, dtype=np.float64)
        self._hit_bid: int | None = None

    def step_multibody(
        self,
        *,
        sim_time: float,
        foot_positions: np.ndarray,
        pelvis_xy: np.ndarray,
        foot_body_ids: list[int] | None = None,
        extra_body_positions: np.ndarray | None = None,
        extra_body_ids: list[int] | None = None,
    ) -> tuple[np.ndarray | None, int | None, np.ndarray | None]:
        """Return `(pelvis_force, hit_body_id, body_force)` during an active floor or wall landmine blast."""
        if self._remaining <= 0:
            for lm in self.mines:
                if lm.get('triggered_time') is not None:
                    continue
                mx, my = float(lm['x']), float(lm['y'])
                wn = lm.get('wall_normal')
                if wn is not None and len(wn) >= 3:
                    # Wall-mounted corner mine: 3D proximity against feet, pelvis, torso, and hands
                    mz = float(lm.get('z', self.floor_z + 0.90))
                    rad = float(lm.get('radius', MINE_RADIUS)) + 0.16
                    cand_pos = list(foot_positions)
                    cand_ids = list(foot_body_ids) if foot_body_ids else [None] * len(foot_positions)
                    if extra_body_positions is not None:
                        cand_pos.extend(extra_body_positions)
                        if extra_body_ids:
                            cand_ids.extend(extra_body_ids)
                        else:
                            cand_ids.extend([None] * len(extra_body_positions))
                    for bi, bp in enumerate(cand_pos):
                        if math.sqrt((float(bp[0]) - mx) ** 2 + (float(bp[1]) - my) ** 2 + (float(bp[2]) - mz) ** 2) <= rad:
                            lm['triggered_time'] = round(float(sim_time), 4)
                            nx, ny, nz = float(wn[0]), float(wn[1]), float(wn[2])
                            nrm = max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
                            nx, ny, nz = nx / nrm, ny / nrm, nz / nrm
                            self._force_body = np.array([880.0 * nx, 880.0 * ny, 240.0 + 300.0 * nz], dtype=np.float64)
                            self._force_pelvis = np.array([520.0 * nx, 520.0 * ny, 280.0 + 200.0 * nz], dtype=np.float64)
                            self._hit_bid = int(cand_ids[bi]) if cand_ids[bi] is not None else None
                            self._remaining = self.blast_ticks
                            break
                else:
                    # Floor landmine: triggered by feet (dz < 0.095 m) OR ANY body part (pelvis, torso, hands, knees, head)
                    # falling/rolling/crawling onto the mine (dz < 0.19 m)!
                    rad = float(lm.get('radius', MINE_RADIUS)) + 0.06
                    mz_base = float(lm.get('z', self.floor_z))
                    cand_pos = list(foot_positions)
                    cand_ids = list(foot_body_ids) if foot_body_ids else [None] * len(foot_positions)
                    cand_dz_lim = [0.095] * len(foot_positions)
                    if extra_body_positions is not None:
                        cand_pos.extend(extra_body_positions)
                        if extra_body_ids:
                            cand_ids.extend(extra_body_ids)
                        else:
                            cand_ids.extend([None] * len(extra_body_positions))
                        cand_dz_lim.extend([0.19] * len(extra_body_positions))
                    for bi, bp in enumerate(cand_pos):
                        if (float(bp[2]) - mz_base) < cand_dz_lim[bi] and math.hypot(float(bp[0]) - mx, float(bp[1]) - my) <= rad:
                            lm['triggered_time'] = round(float(sim_time), 4)
                            bdir = lm.get('blast_dir')
                            if bdir is not None and len(bdir) >= 2:
                                bx, by = float(bdir[0]), float(bdir[1])
                                bnrm = max(1e-4, math.hypot(bx, by))
                                ux, uy = bx / bnrm, by / bnrm
                                self._force_body = np.array([540.0 * ux, 540.0 * uy, 920.0], dtype=np.float64)
                                self._force_pelvis = np.array([580.0 * ux, 580.0 * uy, 480.0], dtype=np.float64)
                            else:
                                dx = float(pelvis_xy[0]) - mx
                                dy = float(pelvis_xy[1]) - my
                                nrm = math.hypot(dx, dy)
                                if nrm < 1e-4:
                                    dx, dy, nrm = -1.0, 0.25, math.hypot(1.0, 0.25)
                                ux, uy = dx / nrm, dy / nrm
                                self._force_body = np.array([320.0 * ux, 320.0 * uy, 980.0], dtype=np.float64)
                                self._force_pelvis = np.array([340.0 * ux, 340.0 * uy, 560.0], dtype=np.float64)
                            self._hit_bid = int(cand_ids[bi]) if cand_ids[bi] is not None else None
                            self._remaining = self.blast_ticks
                            break
                if self._remaining > 0:
                    break
        if self._remaining > 0:
            self._remaining -= 1
            return self._force_pelvis.copy(), self._hit_bid, self._force_body.copy()
        return None, None, None


    def step(
        self,
        *,
        sim_time: float,
        foot_positions: np.ndarray,
        pelvis_xy: np.ndarray,
    ) -> np.ndarray | None:
        """Backward-compatible wrapper returning the 3D blast force on `pelvis`."""
        pf, _, _ = self.step_multibody(sim_time=sim_time, foot_positions=foot_positions, pelvis_xy=pelvis_xy)
        return pf


class SarlaccController:
    """Interactive Sarlacc pit: stepping too close risks a physical tentacle grab and 2.5 s cinematic swallow."""

    def __init__(
        self,
        sarlaccs_world: list[dict[str, Any]],
        *,
        floor_z: float = 0.0,
        seed: int = 20261231,
        swallow_duration_ticks: int = 125,
    ):
        self.sarlaccs = sarlaccs_world
        self.floor_z = float(floor_z)
        self.rng = np.random.default_rng(seed)
        self.swallow_duration_ticks = max(1, int(swallow_duration_ticks))
        self._active_idx = -1
        self._grab_bid: int | None = None
        self._grab_rem = 0
        self._cooldown = 0
        self.swallowed = False
        self.swallowing = False
        self.swallow_done = False
        self.swallow_ticks = 0
        self._swallow_idx = -1
        self.swallowed_time: float | None = None
        self.grab_count = 0
        self.escape_count = 0

    def step(
        self,
        *,
        sim_time: float,
        pelvis_xyz: np.ndarray,
        foot_positions: np.ndarray,
        foot_body_ids: list[int] | None = None,
    ) -> tuple[np.ndarray | None, int | None, np.ndarray | None]:
        """Return `(pelvis_pull_force, grabbed_body_id, limb_pull_force)` during tentacle grab or swallow."""
        if self._cooldown > 0:
            self._cooldown -= 1
        px, py, pz = float(pelvis_xyz[0]), float(pelvis_xyz[1]), float(pelvis_xyz[2])

        # Stage 15: Active 2.5 s cinematic "dragged in and eaten" phase
        if self.swallowing:
            self.swallow_ticks += 1
            sl = self.sarlaccs[self._swallow_idx] if 0 <= self._swallow_idx < len(self.sarlaccs) else None
            if sl is not None:
                ev_s = sl.get('swallow_event')
                if ev_s is not None:
                    ev_s['end_time'] = round(float(sim_time), 4)
                sx, sy = float(sl['x']), float(sl['y'])
                dx, dy = sx - px, sy - py
                nrm = max(1e-4, math.hypot(dx, dy))
                ux, uy = dx / nrm, dy / nrm
                # Pull strongly inward & straight down into the subterranean maw
                in_pull = min(320.0, 260.0 * nrm + 90.0)
                f_pel = np.array([in_pull * ux, in_pull * uy, -380.0], dtype=np.float64)
                f_limb = np.array([220.0 * ux, 220.0 * uy, -260.0], dtype=np.float64)
                if self.swallow_ticks >= self.swallow_duration_ticks or (pz - self.floor_z) < -1.75:
                    self.swallow_done = True
                return f_pel, self._grab_bid, f_limb
            self.swallow_done = True
            return None, None, None


        # Check swallowed trigger (dragged into inner maw -> begin 2.5 s cinematic swallow!)
        for si, sl in enumerate(self.sarlaccs):
            d_maw = math.hypot(px - float(sl['x']), py - float(sl['y']))
            if d_maw < float(sl.get('maw_radius', 0.50)) and (pz - self.floor_z) < 0.78:
                self.swallowed = True
                self.swallowing = True
                self._swallow_idx = si
                self.swallow_ticks = 1
                if self.swallowed_time is None:
                    self.swallowed_time = round(float(sim_time), 4)
                if self._grab_bid is None and foot_body_ids:
                    self._grab_bid = int(foot_body_ids[0])
                sl['swallow_event'] = {
                    'start_time': round(float(sim_time), 4),
                    'end_time': round(float(sim_time), 4),
                    'body_index': self._grab_bid,
                }
                if sl.get('grab_events'):
                    sl['grab_events'][-1]['end_time'] = round(float(sim_time), 4)
                    sl['grab_events'][-1]['escaped'] = False
                dx, dy = float(sl['x']) - px, float(sl['y']) - py
                nrm = max(1e-4, math.hypot(dx, dy))
                ux, uy = dx / nrm, dy / nrm
                return (
                    np.array([240.0 * ux, 240.0 * uy, -380.0], dtype=np.float64),
                    self._grab_bid,
                    np.array([220.0 * ux, 220.0 * uy, -260.0], dtype=np.float64),
                )
        # Update active grab or check for new tentacle latch
        if self._grab_rem > 0 and 0 <= self._active_idx < len(self.sarlaccs):
            sl = self.sarlaccs[self._active_idx]
            sx, sy = float(sl['x']), float(sl['y'])
            r_lim = float(sl.get('radius', 1.32)) + 0.22
            d_pel = math.hypot(px - sx, py - sy)
            ev = sl['grab_events'][-1] if sl.get('grab_events') else None
            if d_pel > r_lim:
                # Fly-Man fought free of the tentacle!
                if ev is not None:
                    ev['end_time'] = round(float(sim_time), 4)
                    ev['escaped'] = True
                self.escape_count += 1
                self._grab_rem = 0
                self._active_idx = -1
                self._cooldown = 45
                return None, None, None

            self._grab_rem -= 1
            if ev is not None:
                ev['end_time'] = round(float(sim_time), 4)
            # Compute limb pull vector from grabbed foot position (not pelvis!) and pelvis pull from pelvis
            fx_g, fy_g = px, py
            if self._grab_bid is not None and foot_body_ids:
                for fi, fbid in enumerate(foot_body_ids):
                    if int(fbid) == int(self._grab_bid) and fi < len(foot_positions):
                        fx_g, fy_g = float(foot_positions[fi][0]), float(foot_positions[fi][1])
                        break
            dlx, dly = sx - fx_g, sy - fy_g
            lnrm = max(1e-4, math.hypot(dlx, dly))
            ulx, uly = dlx / lnrm, dly / lnrm
            dx, dy = sx - px, sy - py
            nrm = max(1e-4, math.hypot(dx, dy))
            ux, uy = dx / nrm, dy / nrm
            # Calibrated 250 N total horizontal + -70 N down (matches training tug-of-war distribution cleanly)
            f_limb = np.array([185.0 * ulx, 185.0 * uly, -50.0], dtype=np.float64)
            f_pel = np.array([65.0 * ux, 65.0 * uy, -20.0], dtype=np.float64)
            if self._grab_rem == 0:
                standing_or_far = ((float(pelvis_xyz[2]) - self.floor_z) >= 0.65) or (d_pel >= 0.95)
                if ev is not None and not self.swallowed and standing_or_far:
                    ev['escaped'] = True
                    self.escape_count += 1
                self._active_idx = -1
                self._cooldown = 35
            return f_pel, self._grab_bid, f_limb

        if self._cooldown <= 0:
            for si, sl in enumerate(self.sarlaccs):
                sx, sy = float(sl['x']), float(sl['y'])
                r_zone = float(sl.get('radius', 1.32))
                # Always select closest foot body for tentacle latch (never None when foot_body_ids provided!)
                d_pel_c = math.hypot(px - sx, py - sy)
                best_d = d_pel_c
                best_bid = int(foot_body_ids[0]) if (foot_body_ids and len(foot_body_ids) > 0) else None
                best_foot_d = 1e9
                for fi, fp in enumerate(foot_positions):
                    df = math.hypot(float(fp[0]) - sx, float(fp[1]) - sy)
                    if df < best_foot_d:
                        best_foot_d = df
                        if foot_body_ids and fi < len(foot_body_ids):
                            best_bid = int(foot_body_ids[fi])
                    if df < best_d:
                        best_d = df
                if best_d < r_zone:
                    # Probabilistic grab per 20 ms tick (higher closer to the maw; certain inside 0.85 m)
                    p_tick = 1.0 if best_d < 0.85 else float(sl.get('grab_prob', 0.65)) * 0.04
                    if float(self.rng.random()) < p_tick:
                        self._active_idx = si
                        self._grab_bid = best_bid
                        self._grab_rem = int(self.rng.integers(60, 105))
                        self.grab_count += 1
                        sl.setdefault('grab_events', []).append({
                            'start_time': round(float(sim_time), 4),
                            'end_time': round(float(sim_time), 4),
                            'body_index': best_bid,
                            'escaped': False,
                        })
                        break
        return None, None, None


class SurfacePatchController:
    """Physics controller for Thick Ice, Thin Breakable Ice (with water plunge & climb-out), Soft Sand, and Quicksand."""

    def __init__(self, patches_world: list[dict[str, Any]], *, floor_z: float = 0.0, dt: float = 0.02):
        self.patches = patches_world
        self.floor_z = float(floor_z)
        self.dt = float(dt)
        self._prev_foot_xy: np.ndarray | None = None
        self.floor_cutout_active = False
        self.quicksand_swallowed = False
        self.active_patch_kind: str = ''

    @staticmethod
    def _in_patch(sp: dict[str, Any], x: float, y: float, margin: float = 0.0) -> tuple[bool, float, float]:
        yaw = float(sp.get('yaw', 0.0))
        cy, sy = math.cos(yaw), math.sin(yaw)
        dx, dy = float(x) - float(sp['x']), float(y) - float(sp['y'])
        lx = cy * dx + sy * dy
        ly = -sy * dx + cy * dy
        hx = 0.5 * float(sp.get('size_x', 2.4)) + margin
        hy = 0.5 * float(sp.get('size_y', 2.0)) + margin
        return (abs(lx) <= hx and abs(ly) <= hy), lx, ly

    def step(
        self,
        *,
        sim_time: float,
        pelvis_xyz: np.ndarray,
        pelvis_vel: np.ndarray,
        foot_positions: np.ndarray,
        foot_body_ids: list[int],
    ) -> tuple[np.ndarray | None, list[tuple[int, np.ndarray]], bool]:
        """Return `(pelvis_force, body_forces, want_floor_cutout)` for active ice/sand/quicksand patches."""
        if not self.patches:
            return None, [], False
        px, py, pz = float(pelvis_xyz[0]), float(pelvis_xyz[1]), float(pelvis_xyz[2])
        vx, vy, vz = float(pelvis_vel[0]), float(pelvis_vel[1]), float(pelvis_vel[2])
        f_xy = np.asarray(foot_positions[:, :2], dtype=np.float64)
        if self._prev_foot_xy is None or self._prev_foot_xy.shape != f_xy.shape:
            f_vxy = np.zeros_like(f_xy)
        else:
            f_vxy = (f_xy - self._prev_foot_xy) / max(1e-4, self.dt)
        self._prev_foot_xy = f_xy.copy()

        pel_f = np.zeros(3, dtype=np.float64)
        body_fs: list[tuple[int, np.ndarray]] = []
        want_cutout = False
        self.active_patch_kind = ''

        for sp in self.patches:
            kind = str(sp.get('kind', 'thick_ice'))
            pel_in, lx_p, ly_p = self._in_patch(sp, px, py)
            any_foot_in = False
            for fi, fp in enumerate(foot_positions):
                f_in, _, _ = self._in_patch(sp, float(fp[0]), float(fp[1]))
                if not f_in:
                    continue
                any_foot_in = True
                planted = (float(fp[2]) - self.floor_z) < 0.085
                if kind == 'thick_ice' and planted:
                    # Ultra-low friction glide: forward/lateral slip along pelvis/foot motion + mild lateral instability
                    spd = math.hypot(vx, vy)
                    if spd > 0.12:
                        ux, uy = vx / spd, vy / spd
                        # Counteracts floor friction so feet slide out on abrupt cuts/stops
                        slip_mag = min(140.0, 52.0 * spd)
                        sway = 22.0 * math.sin(sim_time * 5.2 + fi * 1.7)
                        body_fs.append((int(foot_body_ids[fi]), np.array([slip_mag * ux - sway * uy, slip_mag * uy + sway * ux, 0.0])))
                elif kind == 'thin_ice':
                    if sp.get('broken_time') is None and planted:
                        # Slippery like ice AND accumulates cracking stress (faster under hard impact / running!)
                        spd = math.hypot(vx, vy)
                        if spd > 0.12:
                            ux, uy = vx / spd, vy / spd
                            body_fs.append((int(foot_body_ids[fi]), np.array([42.0 * spd * ux, 42.0 * spd * uy, 0.0])))
                        impact = 1.0 + 0.85 * spd + max(0.0, -vz) * 1.4
                        sp['stress'] = min(1.0, float(sp.get('stress', 0.0)) + self.dt * 0.42 * impact)
                        if sp['stress'] >= float(sp.get('crack_threshold', 0.70)):
                            sp['broken_time'] = round(float(sim_time), 4)
                elif kind == 'sand' and planted:
                    # Soft loose sand: heavy viscous foot drag + slight sinking traction drag
                    fvx, fvy = float(f_vxy[fi, 0]), float(f_vxy[fi, 1])
                    body_fs.append((int(foot_body_ids[fi]), np.array([
                        float(np.clip(-165.0 * fvx, -180.0, 180.0)),
                        float(np.clip(-165.0 * fvy, -180.0, 180.0)),
                        -38.0,
                    ])))
                elif kind == 'quicksand':
                    fvx, fvy = float(f_vxy[fi, 0]), float(f_vxy[fi, 1])
                    body_fs.append((int(foot_body_ids[fi]), np.array([
                        float(np.clip(-260.0 * fvx, -240.0, 240.0)),
                        float(np.clip(-260.0 * fvy, -240.0, 240.0)),
                        -75.0,
                    ])))

            if pel_in or any_foot_in:
                self.active_patch_kind = kind

            if kind == 'thin_ice' and sp.get('broken_time') is not None and pel_in:
                # Shattered thin ice -> icy water hole! Cut floor while inside hole, apply water buoyancy + rim climb-out!
                want_cutout = True
                hx = 0.5 * float(sp.get('size_x', 2.4))
                hy = 0.5 * float(sp.get('size_y', 2.0))
                edge_dist = min(hx - abs(lx_p), hy - abs(ly_p))
                sub = (self.floor_z + 0.12) - pz  # positive once pelvis drops below chest/waist level into water
                # Buoyancy keeps Fly-Man bobbing in freezing chest-deep water (~ -0.55 m) instead of bottomless fall
                f_buoy = float(np.clip(820.0 * max(0.0, sub) - 180.0 * vz, -200.0, 920.0))
                f_drag_x = float(np.clip(-130.0 * vx, -220.0, 220.0))
                f_drag_y = float(np.clip(-130.0 * vy, -220.0, 220.0))
                # Rim climb-out assist when scrambling against the solid ice edge!
                if edge_dist < 0.35 and math.hypot(vx, vy) > 0.18:
                    f_buoy += 320.0
                pel_f += np.array([f_drag_x, f_drag_y, f_buoy])
            elif kind == 'sand' and pel_in:
                pel_f += np.array([
                    float(np.clip(-65.0 * vx, -120.0, 120.0)),
                    float(np.clip(-65.0 * vy, -120.0, 120.0)),
                    0.0,
                ])
            elif kind == 'quicksand' and pel_in:
                # Non-Newtonian quicksand: standing still or thrashing sinks progressively deeper into buoyant sludge!
                spd = math.hypot(vx, vy)
                sink_rate = 0.18 + 0.08 * max(0.0, 0.55 - spd) + 0.14 * max(0.0, spd - 1.15)
                sp['sink_depth'] = min(1.15, float(sp.get('sink_depth', 0.0)) + self.dt * sink_rate)
                sd = float(sp['sink_depth'])
                if sd > 0.14:
                    want_cutout = True
                # Viscous sludge holds pelvis gently around (floor_z + 0.85 - sd) so he visibly sinks down slowly!
                target_z = self.floor_z + 0.86 - sd
                fz_sludge = float(np.clip(760.0 * (target_z - pz) - 240.0 * vz, -360.0, 860.0))
                pel_f += np.array([
                    float(np.clip(-220.0 * vx, -260.0, 260.0)),
                    float(np.clip(-220.0 * vy, -260.0, 260.0)),
                    fz_sludge,
                ])
                if (pz - self.floor_z) < -0.35 and sd >= 1.05:
                    self.quicksand_swallowed = True
            elif kind == 'quicksand' and not pel_in:
                sp['sink_depth'] = max(0.0, float(sp.get('sink_depth', 0.0)) - self.dt * 0.25)

        self.floor_cutout_active = want_cutout
        has_pf = bool(np.linalg.norm(pel_f) > 1e-4)
        return (pel_f if has_pf else None), body_fs, want_cutout


class ArenaWarpCurriculum:
    """Vectorized GPU helper placing Stage 10 steps, curbs, rocks, loose scree & double bars in Warp."""

    def __init__(self, model: mujoco.MjModel, nworld: int, device, floor_z: float = 0.0):
        import torch

        self.device = device
        self.floor_z = float(floor_z)
        self.nworld = int(nworld)
        self.has_free_arena = int(model.nq) >= (86 + 7 * (ROLLER_COUNT + LOOSE_COUNT))
        self.world_kind = torch.zeros((nworld,), device=device, dtype=torch.int64)
        self.hazard_xy = torch.zeros((nworld, 8, 2), device=device, dtype=torch.float32)
        self.hazard_z = torch.zeros((nworld, 8), device=device, dtype=torch.float32)
        self.hazard_is_desc = torch.zeros((nworld, 8), device=device, dtype=torch.bool)
        self.hazard_count = torch.zeros((nworld,), device=device, dtype=torch.int64)
        # Stage 15: Armed floor landmines in GPU curriculum (Modes 2, 3, 4) for vision-driven foot placement!
        self.mine_xy = torch.zeros((nworld, 4, 2), device=device, dtype=torch.float32)
        self.mine_active = torch.zeros((nworld, 4), device=device, dtype=torch.bool)
        self.rough_span = torch.zeros((nworld, 4), device=device, dtype=torch.float32)  # origin_x, origin_y, c_h, s_h
        self.spawn_surface_z = torch.full((nworld,), self.floor_z, device=device, dtype=torch.float32)

        def _mids(prefix: str, count: int) -> list[int]:
            return [
                int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{prefix}_{i}')])
                for i in range(count)
            ]

        self.step_mids = _mids('arena_step', 7)
        self.debris_mids = _mids('arena_debris', 3)
        self.rock_mids = _mids('arena_rock', min(16, ROCK_COUNT))
        self.mine_mids = [
            int(model.body_mocapid[bid])
            for i in range(min(4, MINE_COUNT))
            if (bid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'arena_mine_{i}')) >= 0
        ]
        self.bar_up_mid = _mids('arena_bar_up', 1)[0]
        self.bar_lo_mid = _mids('arena_bar_lo', 1)[0]
        self.pillar_mids = _mids('arena_pillar', 4)
        self.wall_mids = [
            int(model.body_mocapid[bid])
            for i in range(4)
            if (bid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'arena_wall_{i}')) >= 0
        ]
        self.ramp_mids = [
            int(model.body_mocapid[bid])
            for i in range(8)
            if (bid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'arena_ramp_{i}')) >= 0
        ]
        ban_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'arena_banana_0')
        self.banana_mid = int(model.body_mocapid[ban_bid]) if ban_bid >= 0 else -1
        gx, gy = torch.meshgrid(
            torch.tensor(TERRAIN_X_OFFSETS, device=device, dtype=torch.float32),
            torch.tensor(TERRAIN_Y_OFFSETS, device=device, dtype=torch.float32),
            indexing='ij',
        )
        self.grid_ox = gx.reshape(1, TERRAIN_SCAN_DIM)
        self.grid_oy = gy.reshape(1, TERRAIN_SCAN_DIM)
        self.rock_half_x = torch.tensor([_ROCK_SIZE_BANK[i % ROCK_COUNT][0] + 0.04 for i in range(len(self.rock_mids))], device=device, dtype=torch.float32)
        self.rock_half_y = torch.tensor([_ROCK_SIZE_BANK[i % ROCK_COUNT][1] + 0.04 for i in range(len(self.rock_mids))], device=device, dtype=torch.float32)
        self.rock_half_z = torch.tensor([_ROCK_SIZE_BANK[i % ROCK_COUNT][2] for i in range(len(self.rock_mids))], device=device, dtype=torch.float32)
        self.loose_half_z = torch.tensor([_LOOSE_SIZE_BANK[i % LOOSE_COUNT][2] for i in range(LOOSE_COUNT)], device=device, dtype=torch.float32)

    def configure_worlds(self, wp, mjw, wm, wd, idx, kinds, rng: np.random.Generator) -> None:
        """Assign per-world Stage 10 obstacles (`1=steeper steps, 2=curbs, 3=rough rocks, 4=loose rocks`)."""
        import torch

        if len(idx) == 0:
            return
        mpos = wp.to_torch(wd.mocap_pos)
        mquat = wp.to_torch(wd.mocap_quat)
        if mpos.ndim < 3 or mpos.shape[1] == 0:
            return
        kinds_t = kinds.to(device=self.device, dtype=torch.int64)
        self.world_kind[idx] = kinds_t
        mpos[idx, :, 0] = 0.0
        mpos[idx, :, 1] = 0.0
        mpos[idx, :, 2] = self.floor_z - 20.0
        mquat[idx, :, 0] = 1.0
        mquat[idx, :, 1:] = 0.0
        self.hazard_xy[idx] = 0.0
        self.hazard_z[idx] = 0.0
        self.hazard_is_desc[idx] = False
        self.hazard_count[idx] = 0
        self.mine_xy[idx] = 0.0
        self.mine_active[idx] = False
        self.rough_span[idx] = 0.0
        self.spawn_surface_z[idx] = self.floor_z

        qpos = wp.to_torch(wd.qpos)
        qvel = wp.to_torch(wd.qvel)
        if self.has_free_arena:
            for i in range(ROLLER_COUNT):
                qa = 86 + 7 * i
                da = 85 + 6 * i
                qpos[idx, qa] = 100.0 + 3.0 * i
                qpos[idx, qa + 1] = 100.0
                qpos[idx, qa + 2] = self.floor_z + ROLLER_RADIUS + 0.002
                qpos[idx, qa + 3] = 1.0
                qpos[idx, qa + 4:qa + 7] = 0.0
                qvel[idx, da:da + 6] = 0.0
            for i in range(LOOSE_COUNT):
                qa = 86 + 7 * (ROLLER_COUNT + i)
                da = 85 + 6 * (ROLLER_COUNT + i)
                qpos[idx, qa] = 100.0 + 3.0 * i
                qpos[idx, qa + 1] = 110.0
                qpos[idx, qa + 2] = self.floor_z + _LOOSE_SIZE_BANK[i][2] + 0.005
                qpos[idx, qa + 3] = 1.0
                qpos[idx, qa + 4:qa + 7] = 0.0
                qvel[idx, da:da + 6] = 0.0

        act_local = torch.nonzero(kinds_t > 0, as_tuple=False).flatten()
        if len(act_local) > 0:
            act_idx = idx[act_local]
            act_kinds = kinds_t[act_local]
            px = qpos[act_idx, 0].float()
            py = qpos[act_idx, 1].float()
            qw = qpos[act_idx, 3].float()
            qx = qpos[act_idx, 4].float()
            qy = qpos[act_idx, 5].float()
            qz = qpos[act_idx, 6].float()
            c_h = 1.0 - 2.0 * (qy * qy + qz * qz)
            s_h = 2.0 * (qx * qy + qw * qz)
            nrm = torch.hypot(c_h, s_h).clamp_min(1e-6)
            c_h = c_h / nrm
            s_h = s_h / nrm
            half_yaw = 0.5 * torch.atan2(s_h, c_h)
            q_w = torch.cos(half_yaw)
            q_z = torch.sin(half_yaw)

            # Mode 1: Steeper multi-level steps (7 steps peaking up to 0.38 m matching vis-05)
            st_mask = act_kinds == 1
            if bool(st_mask.any()):
                w_st = act_idx[st_mask]
                cx, cy = c_h[st_mask], s_h[st_mask]
                px_s, py_s = px[st_mask], py[st_mask]
                qw_s, qz_s = q_w[st_mask], q_z[st_mask]
                st_scale = float(rng.uniform(0.82, 1.04))
                s_dists = (1.50, 2.55, 3.60, 4.65, 5.70, 6.75, 7.80)
                z_tops = tuple(round(st_scale * z, 3) for z in (0.08, 0.18, 0.28, 0.38, 0.28, 0.18, 0.08))
                for k_s, (dist_s, z_top) in enumerate(zip(s_dists, z_tops)):
                    mid = self.step_mids[k_s] if k_s < len(self.step_mids) else -1
                    if mid < 0:
                        continue
                    wx = px_s + cx * dist_s
                    wy = py_s + cy * dist_s
                    mpos[w_st, mid, 0] = wx
                    mpos[w_st, mid, 1] = wy
                    mpos[w_st, mid, 2] = self.floor_z + z_top - STEP_HALF[2]
                    mquat[w_st, mid, 0] = qw_s
                    mquat[w_st, mid, 3] = qz_s
                    self.hazard_xy[w_st, k_s, 0] = wx
                    self.hazard_xy[w_st, k_s, 1] = wy
                    self.hazard_z[w_st, k_s] = z_top
                    # Steps 4, 5, 6 descend (0.38 -> 0.28 -> 0.18 -> 0.08): mark descending so active_descent_mask routes -0.095!
                    self.hazard_is_desc[w_st, k_s] = (k_s >= 4)
                self.hazard_count[w_st] = 7

            # Mode 2: Corridor curbs + banana slick + dynamic roller
            db_mask = act_kinds == 2
            if bool(db_mask.any()):
                w_db = act_idx[db_mask]
                cx, cy = c_h[db_mask], s_h[db_mask]
                px_d, py_d = px[db_mask], py[db_mask]
                qw_d, qz_d = q_w[db_mask], q_z[db_mask]
                n_db = len(w_db)
                d1 = torch.from_numpy(rng.uniform(1.25, 1.75, size=n_db).astype(np.float32)).to(self.device)
                d2 = d1 + torch.from_numpy(rng.uniform(1.65, 2.25, size=n_db).astype(np.float32)).to(self.device)
                for k_d, dist_d in enumerate((d1, d2)):
                    mid = self.debris_mids[k_d] if k_d < len(self.debris_mids) else -1
                    if mid < 0:
                        continue
                    wx = px_d + cx * dist_d
                    wy = py_d + cy * dist_d
                    mpos[w_db, mid, 0] = wx
                    mpos[w_db, mid, 1] = wy
                    mpos[w_db, mid, 2] = self.floor_z + DEBRIS_HALF[2] - 0.008
                    mquat[w_db, mid, 0] = qw_d
                    mquat[w_db, mid, 3] = qz_d
                    self.hazard_xy[w_db, k_d, 0] = wx
                    self.hazard_xy[w_db, k_d, 1] = wy
                    self.hazard_z[w_db, k_d] = 2.0 * DEBRIS_HALF[2]
                self.hazard_count[w_db] = 2
                if self.banana_mid >= 0:
                    dban = d1 + 0.85
                    lat_b = torch.from_numpy((rng.choice([-1.0, 1.0], size=n_db) * rng.uniform(0.18, 0.36, size=n_db)).astype(np.float32)).to(self.device)
                    mpos[w_db, self.banana_mid, 0] = px_d + cx * dban - cy * lat_b
                    mpos[w_db, self.banana_mid, 1] = py_d + cy * dban + cx * lat_b
                    mpos[w_db, self.banana_mid, 2] = self.floor_z + BANANA_HALF_H
                if self.has_free_arena:
                    drl = d2 + 0.90
                    lat_r = torch.from_numpy(rng.uniform(-0.22, 0.22, size=n_db).astype(np.float32)).to(self.device)
                    rx_d = px_d + cx * drl - cy * lat_r
                    ry_d = py_d + cy * drl + cx * lat_r
                    qpos[w_db, 86] = rx_d
                    qpos[w_db, 87] = ry_d
                    qpos[w_db, 88] = self.floor_z + ROLLER_RADIUS + 0.002
                    qpos[w_db, 89] = qw_d
                    qpos[w_db, 92] = qz_d
                    # Register roller as hazard #2 so step_over stays active over dynamic rollers too
                    self.hazard_xy[w_db, 2, 0] = rx_d
                    self.hazard_xy[w_db, 2, 1] = ry_d
                    self.hazard_z[w_db, 2] = 2.0 * ROLLER_RADIUS
                    self.hazard_count[w_db] = 3
                # Stage 15: Place 2 non-overlapping floor landmines between curbs in Mode 2
                if len(self.mine_mids) >= 2:
                    for km, (md_off, mlat_s) in enumerate(((d1 + 0.52, -0.26), (d2 - 0.55, 0.24))):
                        mx_m = px_d + cx * md_off - cy * mlat_s
                        my_m = py_d + cy * md_off + cx * mlat_s
                        mpos[w_db, self.mine_mids[km], 0] = mx_m
                        mpos[w_db, self.mine_mids[km], 1] = my_m
                        mpos[w_db, self.mine_mids[km], 2] = self.floor_z + MINE_HALF_H
                        self.mine_xy[w_db, km, 0] = mx_m
                        self.mine_xy[w_db, km, 1] = my_m
                        self.mine_active[w_db, km] = True

            # Mode 3: Roughness-scaled irregular tilted rock field + 3 non-overlapping armed floor landmines
            rk_mask = act_kinds == 3
            if bool(rk_mask.any()):
                w_rk = act_idx[rk_mask]
                cx, cy = c_h[rk_mask], s_h[rk_mask]
                px_r, py_r = px[rk_mask], py[rk_mask]
                qw_r, qz_r = q_w[rk_mask], q_z[rk_mask]
                self.rough_span[w_rk] = torch.stack((px_r, py_r, cx, cy), dim=-1)
                r_scale = float(rng.uniform(0.45, 1.55))
                for k_r, mid in enumerate(self.rock_mids):
                    if mid < 0:
                        continue
                    dist_r = 1.45 + 0.44 * k_r + float(rng.uniform(-0.06, 0.06))
                    lat_r = (-0.54 + 0.27 * (k_r % 5)) + float(rng.uniform(-0.05, 0.05))
                    z_top = float(np.clip(rng.uniform(0.036, 0.082) * r_scale, 0.024, 0.135))
                    wx = px_r + cx * dist_r - cy * lat_r
                    wy = py_r + cy * dist_r + cx * lat_r
                    mpos[w_rk, mid, 0] = wx
                    mpos[w_rk, mid, 1] = wy
                    mpos[w_rk, mid, 2] = self.floor_z + z_top - _ROCK_SIZE_BANK[k_r % ROCK_COUNT][2]
                    # Roughness-scaled roll/pitch tilt + heading yaw
                    tilt_amp = float(np.clip(0.14 * r_scale, 0.06, 0.24))
                    tilt_q = _euler_zyx_quat(float(rng.uniform(-tilt_amp, tilt_amp)), float(rng.uniform(-tilt_amp, tilt_amp)), 0.0)
                    tq0, tqx, tqy, tqz = tilt_q
                    mquat[w_rk, mid, 0] = qw_r * tq0 - qz_r * tqz
                    mquat[w_rk, mid, 1] = qw_r * tqx - qz_r * tqy
                    mquat[w_rk, mid, 2] = qw_r * tqy + qz_r * tqx
                    mquat[w_rk, mid, 3] = qw_r * tqz + qz_r * tq0
                if len(self.mine_mids) >= 3:
                    for km, (md_r, mlat_r) in enumerate(((1.12, 0.16), (2.78, -0.18), (4.55, 0.20))):
                        mx_m = px_r + cx * md_r - cy * mlat_r
                        my_m = py_r + cy * md_r + cx * mlat_r
                        mpos[w_rk, self.mine_mids[km], 0] = mx_m
                        mpos[w_rk, self.mine_mids[km], 1] = my_m
                        mpos[w_rk, self.mine_mids[km], 2] = self.floor_z + MINE_HALF_H
                        self.mine_xy[w_rk, km, 0] = mx_m
                        self.mine_xy[w_rk, km, 1] = my_m
                        self.mine_active[w_rk, km] = True

            # Mode 4: Loose shifting dynamic free-joint rocks + sparse fixed rocks + 2 armed floor landmines
            ls_mask = act_kinds == 4
            if bool(ls_mask.any()):
                w_ls = act_idx[ls_mask]
                cx, cy = c_h[ls_mask], s_h[ls_mask]
                px_l, py_l = px[ls_mask], py[ls_mask]
                qw_l, qz_l = q_w[ls_mask], q_z[ls_mask]
                self.rough_span[w_ls] = torch.stack((px_l, py_l, cx, cy), dim=-1)
                for k_r in range(min(8, len(self.rock_mids))):
                    mid = self.rock_mids[k_r]
                    if mid < 0:
                        continue
                    dist_r = 1.75 + 0.72 * k_r
                    lat_r = (-0.42 if (k_r % 2 == 0) else 0.42) + float(rng.uniform(-0.10, 0.10))
                    z_top = float(rng.uniform(0.050, 0.095))
                    mpos[w_ls, mid, 0] = px_l + cx * dist_r - cy * lat_r
                    mpos[w_ls, mid, 1] = py_l + cy * dist_r + cx * lat_r
                    mpos[w_ls, mid, 2] = self.floor_z + z_top - _ROCK_SIZE_BANK[k_r % ROCK_COUNT][2]
                    mquat[w_ls, mid, 0] = qw_l
                    mquat[w_ls, mid, 3] = qz_l
                if self.has_free_arena:
                    for k_l in range(LOOSE_COUNT):
                        qa = 86 + 7 * (ROLLER_COUNT + k_l)
                        dist_l = 2.0 + 0.68 * k_l + float(rng.uniform(-0.08, 0.08))
                        lat_l = (-0.28 + 0.18 * (k_l % 4)) + float(rng.uniform(-0.06, 0.06))
                        qpos[w_ls, qa] = px_l + cx * dist_l - cy * lat_l
                        qpos[w_ls, qa + 1] = py_l + cy * dist_l + cx * lat_l
                        qpos[w_ls, qa + 2] = self.floor_z + _LOOSE_SIZE_BANK[k_l][2] + 0.008
                        qpos[w_ls, qa + 3] = qw_l
                        qpos[w_ls, qa + 6] = qz_l
                if len(self.mine_mids) >= 2:
                    for km, (md_l, mlat_l) in enumerate(((1.22, -0.12), (3.10, 0.16))):
                        mx_m = px_l + cx * md_l - cy * mlat_l
                        my_m = py_l + cy * md_l + cx * mlat_l
                        mpos[w_ls, self.mine_mids[km], 0] = mx_m
                        mpos[w_ls, self.mine_mids[km], 1] = my_m
                        mpos[w_ls, self.mine_mids[km], 2] = self.floor_z + MINE_HALF_H
                        self.mine_xy[w_ls, km, 0] = mx_m
                        self.mine_xy[w_ls, km, 1] = my_m
                        self.mine_active[w_ls, km] = True

            # Mode 5: Smooth curved hills & cambered/banked terrain using tilted arena_ramp slabs
            rm_mask = (act_kinds == 5)
            if bool(rm_mask.any()) and len(self.ramp_mids) >= 6:
                w_rm = act_idx[rm_mask]
                cx, cy = c_h[rm_mask], s_h[rm_mask]
                px_m, py_m = px[rm_mask], py[rm_mask]
                qw_m, qz_m = q_w[rm_mask], q_z[rm_mask]
                self.rough_span[w_rm] = torch.stack((px_m, py_m, cx, cy), dim=-1)
                camber = float(rng.uniform(-0.10, 0.10))
                # 6-slab smooth arched hill: up -> steeper up -> crest -> down -> steeper down -> transition
                ramp_cfg = (
                    (1.55, 0.08, -0.11, camber * 0.5),
                    (2.85, 0.24, -0.13, camber),
                    (4.15, 0.34, -0.02, camber),
                    (5.45, 0.28, +0.10, camber * 0.5),
                    (6.75, 0.14, +0.12, -camber * 0.5),
                    (8.05, 0.03, +0.05, 0.0),
                )
                for k_m, (dist_m, zt_m, pt_m, rl_m) in enumerate(ramp_cfg):
                    mid = self.ramp_mids[k_m]
                    if mid < 0:
                        continue
                    wx = px_m + cx * dist_m
                    wy = py_m + cy * dist_m
                    zc_m = self.floor_z + zt_m - RAMP_HALF[2] / max(0.5, math.cos(pt_m) * math.cos(rl_m))
                    mpos[w_rm, mid, 0] = wx
                    mpos[w_rm, mid, 1] = wy
                    mpos[w_rm, mid, 2] = zc_m
                    tq0, tqx, tqy, tqz = _euler_zyx_quat(rl_m, pt_m, 0.0)
                    mquat[w_rm, mid, 0] = qw_m * tq0 - qz_m * tqz
                    mquat[w_rm, mid, 1] = qw_m * tqx - qz_m * tqy
                    mquat[w_rm, mid, 2] = qw_m * tqy + qz_m * tqx
                    mquat[w_rm, mid, 3] = qw_m * tqz + qz_m * tq0
                    self.hazard_xy[w_rm, k_m, 0] = wx
                    self.hazard_xy[w_rm, k_m, 1] = wy
                    self.hazard_z[w_rm, k_m] = zt_m
                self.hazard_count[w_rm] = 6

            # Mode 6: Controlled Stair Descent (spawn on 0.36 m elevated platform descending 4 steps)
            dn_mask = act_kinds == 6
            if bool(dn_mask.any()) and len(self.step_mids) >= 5:
                w_dn = act_idx[dn_mask]
                cx, cy = c_h[dn_mask], s_h[dn_mask]
                px_n, py_n = px[dn_mask], py[dn_mask]
                qw_n, qz_n = q_w[dn_mask], q_z[dn_mask]
                dn_scale = float(rng.uniform(0.85, 1.05))
                # Step 0 & 1 form the elevated starting deck under Fly-Man; Steps 2..5 descend cleanly
                dn_cfg = (
                    (-0.10, round(0.36 * dn_scale, 3)),
                    (0.95, round(0.36 * dn_scale, 3)),
                    (2.00, round(0.26 * dn_scale, 3)),
                    (3.05, round(0.17 * dn_scale, 3)),
                    (4.10, round(0.08 * dn_scale, 3)),
                )
                for k_n, (dist_n, zt_n) in enumerate(dn_cfg):
                    mid = self.step_mids[k_n]
                    if mid < 0:
                        continue
                    wx = px_n + cx * dist_n
                    wy = py_n + cy * dist_n
                    mpos[w_dn, mid, 0] = wx
                    mpos[w_dn, mid, 1] = wy
                    mpos[w_dn, mid, 2] = self.floor_z + zt_n - STEP_HALF[2]
                    mquat[w_dn, mid, 0] = qw_n
                    mquat[w_dn, mid, 3] = qz_n
                    self.hazard_xy[w_dn, k_n, 0] = wx
                    self.hazard_xy[w_dn, k_n, 1] = wy
                    self.hazard_z[w_dn, k_n] = zt_n
                    self.hazard_is_desc[w_dn, k_n] = True
                self.hazard_count[w_dn] = 5
                # Lift body spawn height cleanly onto the elevated 0.36 m deck & record spawn elevation for StanceSupportTracker
                deck_h = float(0.36 * dn_scale)
                qpos[w_dn, 2] = qpos[w_dn, 2] + deck_h
                self.spawn_surface_z[w_dn] = self.floor_z + deck_h

        wp.synchronize()
        mjw.fwd_position(wm, wd)
        wp.synchronize()

    def configure_uneven_getup(self, wp, mjw, wm, wd, idx, rng: np.random.Generator):
        """Place 7 diverse get-up environments (flat, step, rocks, slope, tight wall, overhead low bar, loose scree).

        Returns `(len(idx),)` tensor of spawn surface elevations so `StanceSupportTracker` initializes without bias.
        """
        import torch

        if len(idx) == 0:
            return torch.empty((0,), device=self.device, dtype=torch.float32)
        mpos = wp.to_torch(wd.mocap_pos)
        mquat = wp.to_torch(wd.mocap_quat)
        spawn_z = torch.full((len(idx),), self.floor_z, device=self.device, dtype=torch.float32)
        if mpos.ndim < 3:
            return spawn_z
        qpos = wp.to_torch(wd.qpos)
        px = qpos[idx, 0].float()
        py = qpos[idx, 1].float()
        # 0=flat, 1=step ledge, 2=rough rocks, 3=sloped hill, 4=confined wall beside/front, 5=overhead low bar, 6=loose scree
        sub = rng.integers(0, 7, size=len(idx))
        mpos[idx, :, 0] = 0.0
        mpos[idx, :, 1] = 0.0
        mpos[idx, :, 2] = self.floor_z - 20.0
        mquat[idx, :, 0] = 1.0
        mquat[idx, :, 1:] = 0.0
        for loc_i, (wi, sk) in enumerate(zip(idx.tolist(), sub.tolist())):
            if sk == 1 and len(self.step_mids) >= 2:
                # Fallen half on a 10 cm step edge
                mpos[wi, self.step_mids[0], 0] = float(px[loc_i]) + 0.35
                mpos[wi, self.step_mids[0], 1] = float(py[loc_i])
                mpos[wi, self.step_mids[0], 2] = self.floor_z + 0.10 - STEP_HALF[2]
                qpos[wi, 2] = qpos[wi, 2] + 0.11
                spawn_z[loc_i] = self.floor_z + 0.10
            elif sk == 2 and len(self.rock_mids) >= 6:
                # Fallen directly on an uneven bed of tilted rocks
                for kr in range(6):
                    ox = float(rng.uniform(-0.75, 0.75))
                    oy = float(rng.uniform(-0.65, 0.65))
                    zt = float(rng.uniform(0.045, 0.085))
                    mpos[wi, self.rock_mids[kr], 0] = float(px[loc_i]) + ox
                    mpos[wi, self.rock_mids[kr], 1] = float(py[loc_i]) + oy
                    mpos[wi, self.rock_mids[kr], 2] = self.floor_z + zt - _ROCK_SIZE_BANK[kr % ROCK_COUNT][2]
                    tq = _euler_zyx_quat(float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-1.5, 1.5)))
                    mquat[wi, self.rock_mids[kr]] = torch.tensor(tq, device=self.device, dtype=mquat.dtype)
                qpos[wi, 2] = qpos[wi, 2] + 0.095
                spawn_z[loc_i] = self.floor_z + 0.065
            elif sk == 3 and len(self.ramp_mids) >= 1:
                # Fallen on a pitched/cambered hill slope
                pt = float(rng.uniform(-0.14, 0.14))
                rl = float(rng.uniform(-0.12, 0.12))
                zt = 0.18
                mpos[wi, self.ramp_mids[0], 0] = float(px[loc_i])
                mpos[wi, self.ramp_mids[0], 1] = float(py[loc_i])
                mpos[wi, self.ramp_mids[0], 2] = self.floor_z + zt - RAMP_HALF[2] / max(0.5, math.cos(pt) * math.cos(rl))
                tq = _euler_zyx_quat(rl, pt, float(rng.uniform(-math.pi, math.pi)))
                mquat[wi, self.ramp_mids[0]] = torch.tensor(tq, device=self.device, dtype=mquat.dtype)
                qpos[wi, 2] = qpos[wi, 2] + zt + 0.08
                spawn_z[loc_i] = self.floor_z + zt
            elif sk == 4 and len(self.wall_mids) >= 2:
                # Fallen right against a solid corridor wall (side or front-oblique, like [B3] & [G2]!)
                ang = float(rng.uniform(-math.pi, math.pi))
                wall_d = float(rng.uniform(0.42, 0.72))
                mpos[wi, self.wall_mids[0], 0] = float(px[loc_i]) + math.cos(ang) * wall_d
                mpos[wi, self.wall_mids[0], 1] = float(py[loc_i]) + math.sin(ang) * wall_d
                mpos[wi, self.wall_mids[0], 2] = self.floor_z + WALL_HALF[2]
                wq = _yaw_quat(ang + 0.5 * math.pi)
                mquat[wi, self.wall_mids[0]] = torch.tensor(wq, device=self.device, dtype=mquat.dtype)
                # Optional opposite wall forming a tight 1.6-2.0 m confined chute
                if float(rng.random()) < 0.5:
                    mpos[wi, self.wall_mids[1], 0] = float(px[loc_i]) - math.cos(ang) * 1.15
                    mpos[wi, self.wall_mids[1], 1] = float(py[loc_i]) - math.sin(ang) * 1.15
                    mpos[wi, self.wall_mids[1], 2] = self.floor_z + WALL_HALF[2]
                    mquat[wi, self.wall_mids[1]] = torch.tensor(wq, device=self.device, dtype=mquat.dtype)
            elif sk == 5 and self.bar_up_mid >= 0:
                # Fallen beneath/near an overhead low bar (0.90-1.22 m) + optional side curb
                ang = float(rng.uniform(-math.pi, math.pi))
                bar_z = float(rng.uniform(0.92, 1.24))
                mpos[wi, self.bar_up_mid, 0] = float(px[loc_i]) + float(rng.uniform(-0.25, 0.35))
                mpos[wi, self.bar_up_mid, 1] = float(py[loc_i]) + float(rng.uniform(-0.20, 0.20))
                mpos[wi, self.bar_up_mid, 2] = self.floor_z + bar_z + BAR_UP_HALF[2]
                bq = _yaw_quat(ang)
                mquat[wi, self.bar_up_mid] = torch.tensor(bq, device=self.device, dtype=mquat.dtype)
            elif sk == 6 and self.has_free_arena:
                # Fallen on dynamic loose shifting rocks (like [C2] loose scree!)
                for kl in range(min(6, LOOSE_COUNT)):
                    qa = 86 + 7 * (ROLLER_COUNT + kl)
                    ox = float(rng.uniform(-0.65, 0.65))
                    oy = float(rng.uniform(-0.55, 0.55))
                    qpos[wi, qa] = float(px[loc_i]) + ox
                    qpos[wi, qa + 1] = float(py[loc_i]) + oy
                    qpos[wi, qa + 2] = self.floor_z + _LOOSE_SIZE_BANK[kl][2] + 0.01
                qpos[wi, 2] = qpos[wi, 2] + 0.08
                spawn_z[loc_i] = self.floor_z + 0.05
        self.spawn_surface_z[idx] = spawn_z
        wp.synchronize()
        mjw.fwd_position(wm, wd)
        wp.synchronize()
        return spawn_z

    def configure_double_bar_roll(
        self,
        wp,
        mjw,
        wm,
        wd,
        idx,
        dist_ahead: float = 2.25,
        bar_bottom_z: float = 1.25,
        lower_bar_top_z: float = 0.32,
        with_corridor_walls: bool = True,
    ):
        """Place physical upper+lower roll gate ahead of `idx` worlds and return bar `(x, y, c_h, s_h)` tensor."""
        import torch

        if len(idx) == 0:
            return None
        mpos = wp.to_torch(wd.mocap_pos)
        mquat = wp.to_torch(wd.mocap_quat)
        if mpos.ndim < 3 or self.bar_up_mid < 0 or self.bar_lo_mid < 0:
            return None
        qpos = wp.to_torch(wd.qpos)
        px = qpos[idx, 0].float()
        py = qpos[idx, 1].float()
        qw = qpos[idx, 3].float()
        qx = qpos[idx, 4].float()
        qy = qpos[idx, 5].float()
        qz = qpos[idx, 6].float()
        c_h = 1.0 - 2.0 * (qy * qy + qz * qz)
        s_h = 2.0 * (qx * qy + qw * qz)
        nrm = torch.hypot(c_h, s_h).clamp_min(1e-6)
        c_h = c_h / nrm
        s_h = s_h / nrm
        half_yaw = 0.5 * torch.atan2(s_h, c_h)
        q_w = torch.cos(half_yaw)
        q_z = torch.sin(half_yaw)

        mpos[idx, :, 0] = 0.0
        mpos[idx, :, 1] = 0.0
        mpos[idx, :, 2] = self.floor_z - 20.0
        mquat[idx, :, 0] = 1.0
        mquat[idx, :, 1:] = 0.0

        bx = px + c_h * float(dist_ahead)
        by = py + s_h * float(dist_ahead)
        mpos[idx, self.bar_up_mid, 0] = bx
        mpos[idx, self.bar_up_mid, 1] = by
        mpos[idx, self.bar_up_mid, 2] = self.floor_z + float(bar_bottom_z) + BAR_UP_HALF[2]
        mquat[idx, self.bar_up_mid, 0] = q_w
        mquat[idx, self.bar_up_mid, 3] = q_z

        mpos[idx, self.bar_lo_mid, 0] = bx
        mpos[idx, self.bar_lo_mid, 1] = by
        mpos[idx, self.bar_lo_mid, 2] = self.floor_z + float(lower_bar_top_z) - BAR_LO_HALF[2]
        mquat[idx, self.bar_lo_mid, 0] = q_w
        mquat[idx, self.bar_lo_mid, 3] = q_z

        if with_corridor_walls and len(self.wall_mids) >= 4:
            for wi, (wdx, wdy) in enumerate(((dist_ahead + 0.5, -1.45), (dist_ahead + 0.5, 1.45), (dist_ahead + 3.4, -1.45), (dist_ahead + 3.4, 1.45))):
                wmid = self.wall_mids[wi]
                if wmid >= 0:
                    mpos[idx, wmid, 0] = px + c_h * wdx - s_h * wdy
                    mpos[idx, wmid, 1] = py + s_h * wdx + c_h * wdy
                    mpos[idx, wmid, 2] = self.floor_z + WALL_HALF[2]
                    mquat[idx, wmid, 0] = q_w
                    mquat[idx, wmid, 3] = q_z
        elif with_corridor_walls and len(self.pillar_mids) >= 4:
            for pi, (pdx, pdy) in enumerate(((dist_ahead, -1.35), (dist_ahead, 1.35), (dist_ahead + 2.2, -1.35), (dist_ahead + 2.2, 1.35))):
                pmid = self.pillar_mids[pi]
                if pmid >= 0:
                    mpos[idx, pmid, 0] = px + c_h * pdx - s_h * pdy
                    mpos[idx, pmid, 1] = py + s_h * pdx + c_h * pdy
                    mpos[idx, pmid, 2] = self.floor_z + PILLAR_HALF[1]

        wp.synchronize()
        mjw.fwd_position(wm, wd)
        wp.synchronize()
        return torch.stack((bx, by, c_h, s_h), dim=-1)

    def active_step_mask(self, qpos_live):
        """Return `(n,)` boolean mask when world pelvis is approaching/stepping onto an ASCENDING step, curb, or roller."""
        import torch

        active = (self.world_kind == 1) | (self.world_kind == 2)
        if not bool(active.any()):
            return torch.zeros((self.nworld,), device=self.device, dtype=torch.bool)
        px = qpos_live[:, 0:1].float()
        py = qpos_live[:, 1:2].float()
        qw = qpos_live[:, 3].float()
        qx = qpos_live[:, 4].float()
        qy = qpos_live[:, 5].float()
        qz = qpos_live[:, 6].float()
        c_h = (1.0 - 2.0 * (qy * qy + qz * qz)).unsqueeze(1)
        s_h = (2.0 * (qx * qy + qw * qz)).unsqueeze(1)
        nrm = torch.hypot(c_h, s_h).clamp_min(1e-6)
        c_h = c_h / nrm
        s_h = s_h / nrm
        dx = self.hazard_xy[:, :, 0] - px
        dy = self.hazard_xy[:, :, 1] - py
        ego_x = c_h * dx + s_h * dy
        ego_y = -s_h * dx + c_h * dy
        k_idx = torch.arange(self.hazard_xy.shape[1], device=self.device).unsqueeze(0)
        valid = (k_idx < self.hazard_count.unsqueeze(1)) & (~self.hazard_is_desc)
        near = valid & (ego_x > -0.45) & (ego_x < 1.35) & (ego_y.abs() < 1.35)
        return active & near.any(dim=1)

    def active_descent_mask(self, qpos_live):
        """Return `(n,)` boolean mask when world pelvis is descending stairs (Mode 6 + descending half of Mode 1)."""
        import torch

        active = (self.world_kind == 6) | (self.world_kind == 1)
        if not bool(active.any()):
            return torch.zeros((self.nworld,), device=self.device, dtype=torch.bool)
        px = qpos_live[:, 0:1].float()
        py = qpos_live[:, 1:2].float()
        qw = qpos_live[:, 3].float()
        qx = qpos_live[:, 4].float()
        qy = qpos_live[:, 5].float()
        qz = qpos_live[:, 6].float()
        c_h = (1.0 - 2.0 * (qy * qy + qz * qz)).unsqueeze(1)
        s_h = (2.0 * (qx * qy + qw * qz)).unsqueeze(1)
        nrm = torch.hypot(c_h, s_h).clamp_min(1e-6)
        c_h = c_h / nrm
        s_h = s_h / nrm
        dx = self.hazard_xy[:, :, 0] - px
        dy = self.hazard_xy[:, :, 1] - py
        ego_x = c_h * dx + s_h * dy
        ego_y = -s_h * dx + c_h * dy
        k_idx = torch.arange(self.hazard_xy.shape[1], device=self.device).unsqueeze(0)
        valid = (k_idx < self.hazard_count.unsqueeze(1)) & self.hazard_is_desc
        near = valid & (ego_x > -0.55) & (ego_x < 1.65) & (ego_y.abs() < 1.35)
        return (self.world_kind == 6) | (active & near.any(dim=1))

    def active_rough_mask(self, qpos_live):
        """Return `(n,)` boolean mask when world pelvis is traversing rough/loose rocks (Mode 5 curved hills stay upright!)."""
        import torch

        active = (self.world_kind == 3) | (self.world_kind == 4)
        if not bool(active.any()):
            return torch.zeros((self.nworld,), device=self.device, dtype=torch.bool)
        dx = qpos_live[:, 0].float() - self.rough_span[:, 0]
        dy = qpos_live[:, 1].float() - self.rough_span[:, 1]
        prog = self.rough_span[:, 2] * dx + self.rough_span[:, 3] * dy
        return active & (prog >= 0.80) & (prog <= 8.80)

    def sample_lookdown_heightmap_gpu(self, wp, wd, qpos_live, support_z, head_pitch_rad):
        """Vectorized GPU 24-D foveated look-down heightmap `(nworld, 24)` matching `sample_lookdown_heightmap_cpu`."""
        import torch

        n = qpos_live.shape[0]
        out = torch.zeros((n, TERRAIN_SCAN_DIM), device=self.device, dtype=torch.float32)
        active = self.world_kind > 0
        if not bool(active.any()):
            return out
        mpos = wp.to_torch(wd.mocap_pos)
        mquat = wp.to_torch(wd.mocap_quat)
        if mpos.ndim < 3 or mpos.shape[1] == 0:
            return out

        px = qpos_live[:, 0:1].float()
        py = qpos_live[:, 1:2].float()
        qw = qpos_live[:, 3:4].float()
        qx = qpos_live[:, 4:5].float()
        qy = qpos_live[:, 5:6].float()
        qz = qpos_live[:, 6:7].float()
        c_h = 1.0 - 2.0 * (qy * qy + qz * qz)
        s_h = 2.0 * (qx * qy + qw * qz)
        nrm = torch.hypot(c_h, s_h).clamp_min(1e-6)
        c_h = c_h / nrm
        s_h = s_h / nrm

        wx = px + c_h * self.grid_ox - s_h * self.grid_oy  # (N, 24)
        wy = py + s_h * self.grid_ox + c_h * self.grid_oy  # (N, 24)
        z_best = torch.full((n, TERRAIN_SCAN_DIM), self.floor_z, device=self.device, dtype=torch.float32)

        def _accum_boxes(mids: list[int], hx_t, hy_t, hz_t) -> None:
            valid_mids = [m for m in mids if m >= 0]
            if not valid_mids:
                return
            pos = mpos[:, valid_mids, :].float()
            quat = mquat[:, valid_mids, :].float()
            present = pos[:, :, 2] > (self.floor_z - 5.0)
            if not bool(present.any()):
                return
            q0, qx_b, qy_b, qz_b = quat[:, :, 0], quat[:, :, 1], quat[:, :, 2], quat[:, :, 3]
            cy_b = 1.0 - 2.0 * (qy_b * qy_b + qz_b * qz_b)
            sy_b = 2.0 * (qx_b * qy_b + q0 * qz_b)
            bn = torch.hypot(cy_b, sy_b).clamp_min(1e-6)
            cy_b = (cy_b / bn).unsqueeze(2)
            sy_b = (sy_b / bn).unsqueeze(2)
            dx = wx.unsqueeze(1) - pos[:, :, 0:1]
            dy = wy.unsqueeze(1) - pos[:, :, 1:2]
            lx = cy_b * dx + sy_b * dy
            ly = -sy_b * dx + cy_b * dy
            inside = present.unsqueeze(2) & (lx.abs() <= hx_t.view(1, -1, 1)) & (ly.abs() <= hy_t.view(1, -1, 1))
            r02 = (2.0 * (qx_b * qz_b + q0 * qy_b)).unsqueeze(2)
            r12 = (2.0 * (qy_b * qz_b - q0 * qx_b)).unsqueeze(2)
            r22 = (1.0 - 2.0 * (qx_b * qx_b + qy_b * qy_b)).clamp_min(0.5).unsqueeze(2)
            z_top = pos[:, :, 2:3] + (hz_t.view(1, -1, 1) - dx * r02 - dy * r12) / r22
            cand = torch.where(inside, z_top, torch.full_like(z_top, self.floor_z - 10.0)).max(dim=1).values
            z_best.copy_(torch.maximum(z_best, cand))

        _accum_boxes(
            self.step_mids,
            torch.full((len(self.step_mids),), STEP_HALF[0] + 0.03, device=self.device),
            torch.full((len(self.step_mids),), STEP_HALF[1] + 0.03, device=self.device),
            torch.full((len(self.step_mids),), STEP_HALF[2], device=self.device),
        )
        if self.ramp_mids:
            _accum_boxes(
                self.ramp_mids,
                torch.full((len(self.ramp_mids),), RAMP_HALF[0] + 0.04, device=self.device),
                torch.full((len(self.ramp_mids),), RAMP_HALF[1] + 0.04, device=self.device),
                torch.full((len(self.ramp_mids),), RAMP_HALF[2], device=self.device),
            )
        _accum_boxes(
            self.debris_mids,
            torch.full((len(self.debris_mids),), DEBRIS_HALF[0] + 0.05, device=self.device),
            torch.full((len(self.debris_mids),), DEBRIS_HALF[1] + 0.04, device=self.device),
            torch.full((len(self.debris_mids),), DEBRIS_HALF[2], device=self.device),
        )
        _accum_boxes(self.rock_mids, self.rock_half_x, self.rock_half_y, self.rock_half_z)

        # Stage 15: Inject distinct +0.18 m heightmap spikes for armed GPU floor landmines (matching CPU!)
        if bool(self.mine_active.any()):
            mx = self.mine_xy[:, :, 0:1]  # (N, 4, 1)
            my = self.mine_xy[:, :, 1:2]
            d2 = (wx.unsqueeze(1) - mx).square() + (wy.unsqueeze(1) - my).square()
            m_rad2 = (MINE_RADIUS + 0.08) ** 2
            m_hit = self.mine_active.unsqueeze(2) & (d2 <= m_rad2)
            m_z = torch.where(m_hit, torch.full_like(d2, self.floor_z + 0.18), torch.full_like(d2, self.floor_z - 10.0)).max(dim=1).values
            z_best = torch.maximum(z_best, m_z)

        if self.has_free_arena:
            for i in range(ROLLER_COUNT):
                qa = 86 + 7 * i
                rx = qpos_live[:, qa:qa + 1].float()
                ry = qpos_live[:, qa + 1:qa + 2].float()
                rz = qpos_live[:, qa + 2:qa + 3].float() + ROLLER_RADIUS
                rqw = qpos_live[:, qa + 3:qa + 4].float()
                rqx = qpos_live[:, qa + 4:qa + 5].float()
                rqy = qpos_live[:, qa + 5:qa + 6].float()
                rqz = qpos_live[:, qa + 6:qa + 7].float()
                cr = 1.0 - 2.0 * (rqy * rqy + rqz * rqz)
                sr = 2.0 * (rqx * rqy + rqw * rqz)
                rn = torch.hypot(cr, sr).clamp_min(1e-6)
                cr, sr = cr / rn, sr / rn
                drx, dry = wx - rx, wy - ry
                rlx = cr * drx + sr * dry
                rly = -sr * drx + cr * dry
                near = (rlx.abs() <= 0.16) & (rly.abs() <= 0.46) & (rx.abs() < 50.0)
                z_best = torch.where(near, torch.maximum(z_best, rz.expand_as(z_best)), z_best)
            for i in range(LOOSE_COUNT):
                qa = 86 + 7 * (ROLLER_COUNT + i)
                lx = qpos_live[:, qa:qa + 1].float()
                ly = qpos_live[:, qa + 1:qa + 2].float()
                lz = qpos_live[:, qa + 2:qa + 3].float() + self.loose_half_z[i]
                near = ((wx - lx).square() + (wy - ly).square() <= 0.16 * 0.16) & (lx.abs() < 50.0)
                z_best = torch.where(near, torch.maximum(z_best, lz.expand_as(z_best)), z_best)

        clarity = lookdown_fovea_clarity(head_pitch_rad).unsqueeze(-1)
        # Unified [-0.80, 0.45] clamp matching sample_lookdown_heightmap_cpu (including deep pit/stair drops)
        dz = (z_best - support_z.unsqueeze(-1)).clamp(-0.80, 0.45) * clarity
        return torch.where(active.unsqueeze(-1), dz, out)

    def active_mine_foot_penalty(self, xpos_live, foot_bids: list[int]):
        """Return `(nworld,)` non-negative penalty when any foot steps onto/within 0.22 m of an armed GPU mine."""
        import torch

        n = int(xpos_live.shape[0])
        pen = torch.zeros((n,), device=self.device, dtype=torch.float32)
        if not bool(self.mine_active.any()):
            return pen
        fpos = xpos_live[:, foot_bids[:4], :].float()  # (N, 4, 3)
        low_f = (fpos[:, :, 2] - self.floor_z) < 0.11  # (N, 4)
        # Pairwise XY distances between 4 foot parts and 4 mines -> (N, 4, 4)
        dx = fpos[:, :, 0:1] - self.mine_xy[:, :, 0].unsqueeze(1)
        dy = fpos[:, :, 1:2] - self.mine_xy[:, :, 1].unsqueeze(1)
        dist = torch.hypot(dx, dy)
        hit = low_f.unsqueeze(2) & self.mine_active.unsqueeze(1) & (dist < 0.23)
        prox = ((0.23 - dist) / 0.23).clamp(0.0, 1.0)
        return torch.where(hit, prox, torch.zeros_like(prox)).amax(dim=(1, 2))

    def sample_gaze_cue_gpu(self, qpos_live, support_z, terrain_24, *, is_roll_or_down=None, swatter_xy_alert=None):
        """Compute `(nworld, 4)` active hazard gaze cue on GPU matching `compute_hazard_gaze_cue`."""
        import torch

        n = qpos_live.shape[0]
        gaze = torch.zeros((n, GAZE_DIM), device=self.device, dtype=torch.float32)
        gaze[:, 0] = -0.05
        haz_max = terrain_24.abs().max(dim=-1).values
        active_terr = (self.world_kind > 0) & ((haz_max > 0.015) | self.active_rough_mask(qpos_live) | self.active_step_mask(qpos_live))
        score_grid = terrain_24.abs() / (0.35 + self.grid_ox)
        best_idx = score_grid.argmax(dim=-1)
        bx = self.grid_ox[0, best_idx].clamp_min(0.45)
        by = self.grid_oy[0, best_idx]
        haz_pitch = torch.atan2(torch.full_like(bx, -0.50), bx).clamp(-0.42, -0.18)
        haz_yaw = torch.atan2(by, bx).clamp(-0.28, 0.28)
        gaze[:, 0] = torch.where(active_terr, haz_pitch, gaze[:, 0])
        gaze[:, 1] = torch.where(active_terr, haz_yaw, gaze[:, 1])
        gaze[:, 2] = active_terr.float()
        if swatter_xy_alert is not None:
            sw_on = swatter_xy_alert[:, 0] > 0.5
            sw_dx = swatter_xy_alert[:, 1].clamp_min(0.45)
            sw_dy = swatter_xy_alert[:, 2]
            gaze[:, 0] = torch.where(sw_on, torch.full_like(sw_dx, -0.05), gaze[:, 0])
            gaze[:, 1] = torch.where(sw_on, torch.atan2(sw_dy, sw_dx).clamp(-0.28, 0.28), gaze[:, 1])
            gaze[:, 3] = sw_on.float()
        if is_roll_or_down is not None:
            gaze[:, 0] = torch.where(is_roll_or_down, torch.full_like(gaze[:, 0], -0.40), gaze[:, 0])
            gaze[:, 1] = torch.where(is_roll_or_down, torch.zeros_like(gaze[:, 1]), gaze[:, 1])
        return gaze


class StanceSupportTracker:
    """Causal stance-foot elevation tracker (exact zero shift on flat ground)."""

    def __init__(self, nworld: int = 1, floor_z: float = 0.0, device=None) -> None:
        self.nworld = int(nworld)
        self.floor_z = float(floor_z)
        self.device = device
        self.prev_foot_z = None
        if device is not None:
            import torch
            self.support_z = torch.full((self.nworld,), self.floor_z, device=device, dtype=torch.float32)
        else:
            self.support_z = self.floor_z

    def reset(self, idx=None, init_z=None) -> None:
        if self.device is not None:
            if idx is None:
                self.support_z.fill_(self.floor_z if init_z is None else float(init_z))
                if self.prev_foot_z is not None:
                    self.prev_foot_z.zero_()
            else:
                self.support_z[idx] = self.floor_z if init_z is None else init_z
                if self.prev_foot_z is not None:
                    self.prev_foot_z[idx] = 0.0
        else:
            self.support_z = self.floor_z if init_z is None else float(init_z)
            self.prev_foot_z = None

    def update(self, pelvis_z, foot_z4, foot_vz4=None, floor_z: float | None = None):
        """Update and return causal support elevation `(n,)` tensor or scalar float (never freezes when fallen!)."""
        fz = self.floor_z if floor_z is None else float(floor_z)
        if self.device is not None:
            import torch
            if foot_vz4 is None:
                if self.prev_foot_z is None:
                    self.prev_foot_z = foot_z4.clone()
                    foot_vz4 = torch.zeros_like(foot_z4)
                else:
                    foot_vz4 = (foot_z4 - self.prev_foot_z) * 50.0
                    self.prev_foot_z.copy_(foot_z4)
            planted = (
                (foot_vz4.abs() < 0.22)
                & ((pelvis_z.unsqueeze(-1) - foot_z4) > 0.54)
                & ((foot_z4 - fz) < 0.50)
                & (foot_z4 >= fz - 0.05)
            )
            any_p = planted.any(dim=-1)
            z_masked = torch.where(planted, foot_z4, torch.full_like(foot_z4, fz + 10.0))
            min_z = z_masked.min(dim=-1).values
            z_cand = (min_z - 0.020).clamp(fz, fz + 0.50)
            z_cand = torch.where(z_cand <= fz + 0.005, torch.full_like(z_cand, fz), z_cand)
            # Smooth EMA (no instant snap-down discontinuity when one foot dangles off a +0.38 m ledge)
            ema_upr = torch.where(z_cand < self.support_z, 0.60 * self.support_z + 0.40 * z_cand, 0.70 * self.support_z + 0.30 * z_cand)
            # When fallen/kneeling on elevated stairs/ramps/rocks, track surface gently instead of freezing!
            min_f4 = foot_z4.min(dim=-1).values
            fallen_low = (~any_p) & ((pelvis_z - min_f4) <= 0.48) & (pelvis_z >= fz - 0.10)
            z_fall = torch.minimum(pelvis_z - 0.12, min_f4 - 0.02).clamp(fz, fz + 0.50)
            ema_fall = 0.85 * self.support_z + 0.15 * z_fall
            nxt = torch.where(any_p, ema_upr, torch.where(fallen_low, ema_fall, self.support_z))
            self.support_z.copy_(nxt)
            return self.support_z
        z4 = np.asarray(foot_z4, dtype=np.float64).reshape(-1)
        if foot_vz4 is None:
            if self.prev_foot_z is None:
                self.prev_foot_z = z4.copy()
                vz4 = np.zeros_like(z4)
            else:
                vz4 = (z4 - self.prev_foot_z) * 50.0
                self.prev_foot_z = z4.copy()
        else:
            vz4 = np.asarray(foot_vz4, dtype=np.float64).reshape(-1)
        planted = (np.abs(vz4) < 0.22) & ((float(pelvis_z) - z4) > 0.54) & ((z4 - fz) < 0.50) & (z4 >= fz - 0.05)
        if np.any(planted):
            min_z = float(np.min(z4[planted]))
            z_cand = float(np.clip(min_z - 0.020, fz, fz + 0.50))
            if z_cand <= fz + 0.005:
                z_cand = fz
            w_old = 0.60 if z_cand < float(self.support_z) else 0.70
            self.support_z = w_old * float(self.support_z) + (1.0 - w_old) * z_cand
            if abs(self.support_z - fz) < 0.002 and z_cand <= fz + 0.002:
                self.support_z = fz
        elif (float(pelvis_z) - float(np.min(z4))) <= 0.48 and float(pelvis_z) >= fz - 0.10:
            z_fall = float(np.clip(min(float(pelvis_z) - 0.12, float(np.min(z4)) - 0.02), fz, fz + 0.50))
            self.support_z = 0.85 * float(self.support_z) + 0.15 * z_fall
        return float(self.support_z)


def sample_tactile_and_golgi_gpu(
    wp,
    wd,
    c_h,
    s_h,
    foot_bids: list[int],
    hand_bids: list[int],
    leg_r_idx_t,
    leg_l_idx_t,
    support_z,
    prev_foot_pos=None,
    prev_foot_vel=None,
):
    """Compute batched `(N, 16)` ego-frame tactile contact + Golgi tension tensor on GPU (Warp)."""
    import torch

    n = int(c_h.shape[0])
    dev = c_h.device
    out = torch.zeros((n, TACTILE_DIM), device=dev, dtype=torch.float32)
    xpos = wp.to_torch(wd.xpos).float()
    cfrc = wp.to_torch(wd.cfrc_ext).float() if hasattr(wd, 'cfrc_ext') else None
    use_cfrc = (cfrc is not None) and (cfrc.ndim == 3) and (cfrc.shape[-1] == 6) and (float(cfrc[:, foot_bids, 3:].abs().max()) > 1e-3)
    if use_cfrc:
        bw = 750.0
        for fi, bid in enumerate(foot_bids[:4]):
            fw = cfrc[:, bid, 3:6]  # linear force (x, y, z)
            out[:, 3 * fi + 0] = (fw[:, 2] / bw).clamp(-2.0, 2.0)
            out[:, 3 * fi + 1] = ((c_h * fw[:, 0] + s_h * fw[:, 1]) / bw).clamp(-2.0, 2.0)
            out[:, 3 * fi + 2] = ((-s_h * fw[:, 0] + c_h * fw[:, 1]) / bw).clamp(-2.0, 2.0)
        for hi, bid in enumerate(hand_bids[:2]):
            out[:, 12 + hi] = (torch.linalg.norm(cfrc[:, bid, 3:6], dim=-1) / 400.0).clamp(0.0, 2.0)
    else:
        # Calibrated kinematic contact-load + braking/riser-bump proxy matching CPU mj_contactForce / 750 scale
        fpos = xpos[:, foot_bids[:4], :]  # (N, 4, 3)
        hpos = xpos[:, hand_bids[:2], :]  # (N, 2, 3)
        if prev_foot_pos is not None:
            fvel = (fpos - prev_foot_pos) * 50.0
        else:
            fvel = torch.zeros_like(fpos)
        if prev_foot_vel is not None:
            facc = (fvel - prev_foot_vel) * 50.0
        else:
            facc = torch.zeros_like(fpos)
        # Detect planted foot even on elevated +10..18 cm stair risers via near-zero vertical velocity!
        clr = (fpos[:, :, 2] - support_z.unsqueeze(-1)).clamp_min(0.0)
        low_clr_load = ((0.068 - clr) / 0.050).clamp(0.0, 1.0)
        elev_stance = (fvel[:, :, 2].abs() < 0.14) & (fvel[:, :, :2].norm(dim=-1) < 0.45) & (clr <= 0.24)
        load = torch.maximum(low_clr_load, elev_stance.float() * 0.85)
        for fi in range(4):
            out[:, 3 * fi + 0] = (load[:, fi] * 1.05).clamp(0.0, 2.0)
            ax_e = c_h * facc[:, fi, 0] + s_h * facc[:, fi, 1]
            ay_e = -s_h * facc[:, fi, 0] + c_h * facc[:, fi, 1]
            out[:, 3 * fi + 1] = (load[:, fi] * (ax_e / 35.0)).clamp(-2.0, 2.0)
            out[:, 3 * fi + 2] = (load[:, fi] * (ay_e / 35.0)).clamp(-2.0, 2.0)
        hclr = (hpos[:, :, 2] - support_z.unsqueeze(-1)).clamp_min(0.0)
        out[:, 12] = ((0.10 - hclr[:, 0]) / 0.10).clamp(0.0, 1.0)
        out[:, 13] = ((0.10 - hclr[:, 1]) / 0.10).clamp(0.0, 1.0)
    if hasattr(wd, 'actuator_force'):
        af = wp.to_torch(wd.actuator_force).float().abs()
        out[:, 14] = (af[:, leg_r_idx_t].mean(dim=-1) / 350.0).clamp(0.0, 2.5) if len(leg_r_idx_t) else (af[:, :350].mean(dim=-1) / 350.0).clamp(0.0, 2.5)
        out[:, 15] = (af[:, leg_l_idx_t].mean(dim=-1) / 350.0).clamp(0.0, 2.5) if len(leg_l_idx_t) else (af[:, 350:].mean(dim=-1) / 350.0).clamp(0.0, 2.5)
    else:
        act = wp.to_torch(wd.act).float()
        out[:, 14] = act[:, leg_r_idx_t].mean(dim=-1).clamp(0.0, 1.5) if len(leg_r_idx_t) else act[:, :350].mean(dim=-1).clamp(0.0, 1.5)
        out[:, 15] = act[:, leg_l_idx_t].mean(dim=-1).clamp(0.0, 1.5) if len(leg_l_idx_t) else act[:, 350:].mean(dim=-1).clamp(0.0, 1.5)
    return out


class CentralComplexHazardMemoryGPU:
    """Batched GPU ~2.5 s Central-Complex path-integrated hazard memory `(N, 4)`."""

    def __init__(self, nworld: int, device, *, decay_s: float = 2.5, dt: float = 0.02):
        import torch

        self.decay = float(math.exp(-dt / max(0.2, decay_s)))
        self.state = torch.zeros((int(nworld), CX_MEM_DIM), device=device, dtype=torch.float32)

    def reset(self, idx=None) -> None:
        if idx is None:
            self.state.zero_()
        else:
            self.state[idx] = 0.0

    def step(self, terrain_24, tactile_16, *, dyaw=None):
        import torch

        self.state.mul_(self.decay)
        if dyaw is not None:
            shift = (dyaw * 0.65).clamp(-0.5, 0.5)
            pos_s = shift.clamp_min(0.0)
            neg_s = (-shift).clamp_min(0.0)
            self.state[:, 3] = (self.state[:, 3] + pos_s * self.state[:, 0]).clamp_max(1.0)
            self.state[:, 2] = (self.state[:, 2] + neg_s * self.state[:, 0]).clamp_max(1.0)
        grid = terrain_24.reshape(-1, 6, 4)
        ahead_pos = (grid[:, :4, 1:3].amax(dim=(1, 2)) / 0.16).clamp(0.0, 1.0)
        raw_bump = torch.stack((-tactile_16[:, 4], -tactile_16[:, 10], -tactile_16[:, 1], -tactile_16[:, 7]), dim=-1).amax(dim=-1)
        bump_x = ((raw_bump - 0.48) / 0.45).clamp(0.0, 1.0)
        drop_neg = (-grid[:, :5, :].amin(dim=(1, 2)) / 0.30).clamp(0.0, 1.0)
        left_h = (grid[:, :4, 2:].abs().amax(dim=(1, 2)) / 0.18).clamp(0.0, 1.0)
        right_h = (grid[:, :4, :2].abs().amax(dim=(1, 2)) / 0.18).clamp(0.0, 1.0)
        self.state[:, 0] = torch.maximum(self.state[:, 0], torch.maximum(ahead_pos, bump_x))
        self.state[:, 1] = torch.maximum(self.state[:, 1], drop_neg)
        self.state[:, 2] = torch.maximum(self.state[:, 2], left_h)
        self.state[:, 3] = torch.maximum(self.state[:, 3], right_h)
        return self.state.clone()
