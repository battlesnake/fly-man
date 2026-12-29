"""Stage 10 Terrain & Debris Arena builder, solid obstacle placement, rock physics & curriculum."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ARENA_BODY = Path('artifacts/verification/stage10-arena-20261222/model_arena_s10.mjb')
DEFAULT_MS_HUMAN_XML = Path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')

STEP_COUNT = 10
DEBRIS_COUNT = 4
NDEBRIS_COUNT = 2
PILLAR_COUNT = 12
BAR_UP_COUNT = 2
BAR_LO_COUNT = 2
ROCK_COUNT = 20
LOOSE_COUNT = 8
BANANA_COUNT = 2
MINE_COUNT = 2
ROLLER_COUNT = 2

STEP_HALF = (0.55, 1.40, 0.22)     # 1.10m x 2.80m x 0.44m solid base down to floor
DEBRIS_HALF = (0.11, 1.15, 0.045)  # 0.22m x 2.30m x 0.09m corridor-width curb
NDEBRIS_HALF = (0.11, 0.60, 0.045) # 0.22m x 1.20m x 0.09m open-field curb
PILLAR_HALF = (0.42, 1.00)         # r=0.42m, height=2.00m solid vertical cylinder
BAR_UP_HALF = (0.11, 1.40, 0.06)   # 0.22m x 2.80m x 0.12m solid upper bar
BAR_LO_HALF = (0.11, 1.40, 0.16)   # 0.22m x 2.80m x 0.32m solid lower bar
ROCK_HALF = (0.19, 0.18, 0.055)    # nominal rock half-extents (varied per slot)
LOOSE_HALF = (0.125, 0.105, 0.042) # nominal dynamic free-joint rock half-extents
BANANA_RADIUS, BANANA_HALF_H = 0.18, 0.006
MINE_RADIUS, MINE_HALF_H = 0.15, 0.012
ROLLER_RADIUS, ROLLER_HALF_LEN = 0.055, 0.42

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
        'low_bars': [],
        'steps': [],
        'debris': [],
        'rocks': [],
        'loose_rocks': [],
        'rough_zones': [],
        'banana_peels': [],
        'landmines': [],
        'rollers': [],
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
    for b in scenario.get('low_bars', ()):
        bx, by = _loc_to_world(b['x'], b['y'], origin_xy, origin_ch, origin_sh)
        bar_d = {
            'x': round(bx, 3), 'y': round(by, 3), 'yaw': round(yaw0, 4),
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
        out['landmines'].append({
            'x': round(lx, 3), 'y': round(ly, 3),
            'radius': float(lm.get('radius', MINE_RADIUS)),
            'avoid': bool(lm.get('avoid', True)),
            'triggered_time': None,
        })
    for rl in scenario.get('rollers', ()):
        rx, ry = _loc_to_world(rl['x'], rl['y'], origin_xy, origin_ch, origin_sh)
        out['rollers'].append({
            'x': round(rx, 3), 'y': round(ry, 3),
            'z': round(float(floor_z) + ROLLER_RADIUS + 0.002, 4),
            'radius': float(rl.get('radius', ROLLER_RADIUS)),
            'length': float(rl.get('length', 2.0 * ROLLER_HALF_LEN)),
            'yaw': round(yaw0 + float(rl.get('yaw', 0.0)), 4),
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
    _set_mocap('arena_mine', MINE_COUNT, layout_world.get('landmines', []), lambda _i, _it: float(floor_z) + MINE_HALF_H)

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

    mujoco.mj_fwdPosition(model, data)
    return active_roller_bids


def read_roller_poses(data: mujoco.MjData, roller_body_ids: list[int]) -> list[float]:
    """Flatten `[x, y, z, qw, qx, qy, qz]` for every active dynamic body on the current frame."""
    out: list[float] = []
    for bid in roller_body_ids:
        out.extend(float(v) for v in data.xpos[bid])
        out.extend(float(v) for v in data.xquat[bid])
    return out


read_loose_poses = read_roller_poses


def local_ground_z(layout_world: dict[str, list[dict[str, Any]]], x: float, y: float, floor_z: float = 0.0) -> float:
    """Return support surface elevation beneath `(x, y)` (floor, step, or fixed rock top)."""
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


class LandmineController:
    """Checks foot contacts with placed landmines and emits a real MuJoCo upward+lateral blast impulse."""

    def __init__(self, mines_world: list[dict[str, Any]], *, floor_z: float = 0.0, blast_ticks: int = 4):
        self.mines = mines_world
        self.floor_z = float(floor_z)
        self.blast_ticks = max(1, int(blast_ticks))
        self._remaining = 0
        self._force_pelvis = np.zeros(3, dtype=np.float64)

    def step(
        self,
        *,
        sim_time: float,
        foot_positions: np.ndarray,
        pelvis_xy: np.ndarray,
    ) -> np.ndarray | None:
        """Check armed mines against foot XYZ positions and return 3D blast force on `pelvis` if detonating."""
        if self._remaining <= 0:
            for lm in self.mines:
                if lm.get('triggered_time') is not None:
                    continue
                mx, my = float(lm['x']), float(lm['y'])
                rad = float(lm.get('radius', MINE_RADIUS)) + 0.06
                for fp in foot_positions:
                    if (fp[2] - self.floor_z) < 0.065 and math.hypot(float(fp[0]) - mx, float(fp[1]) - my) <= rad:
                        lm['triggered_time'] = round(float(sim_time), 4)
                        dx = float(pelvis_xy[0]) - mx
                        dy = float(pelvis_xy[1]) - my
                        nrm = math.hypot(dx, dy)
                        if nrm < 1e-4:
                            dx, dy, nrm = -1.0, 0.25, math.hypot(1.0, 0.25)
                        ux, uy = dx / nrm, dy / nrm
                        self._force_pelvis = np.array([260.0 * ux, 260.0 * uy, 780.0], dtype=np.float64)
                        self._remaining = self.blast_ticks
                        break
                if self._remaining > 0:
                    break
        if self._remaining > 0:
            self._remaining -= 1
            return self._force_pelvis.copy()
        return None


class ArenaWarpCurriculum:
    """Vectorized GPU helper placing Stage 10 steps, curbs, rocks, loose scree & double bars in Warp."""

    def __init__(self, model: mujoco.MjModel, nworld: int, device, floor_z: float = 0.0):
        import torch

        self.device = device
        self.floor_z = float(floor_z)
        self.nworld = int(nworld)
        self.has_free_arena = int(model.nq) >= (86 + 7 * (ROLLER_COUNT + LOOSE_COUNT))
        self.world_kind = torch.zeros((nworld,), device=device, dtype=torch.int64)
        self.hazard_xy = torch.zeros((nworld, 6, 2), device=device, dtype=torch.float32)
        self.hazard_count = torch.zeros((nworld,), device=device, dtype=torch.int64)
        self.rough_span = torch.zeros((nworld, 4), device=device, dtype=torch.float32)  # origin_x, origin_y, c_h, s_h

        def _mids(prefix: str, count: int) -> list[int]:
            return [
                int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{prefix}_{i}')])
                for i in range(count)
            ]

        self.step_mids = _mids('arena_step', 6)
        self.debris_mids = _mids('arena_debris', 3)
        self.rock_mids = _mids('arena_rock', min(16, ROCK_COUNT))
        self.bar_up_mid = _mids('arena_bar_up', 1)[0]
        self.bar_lo_mid = _mids('arena_bar_lo', 1)[0]
        self.pillar_mids = _mids('arena_pillar', 4)
        ban_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'arena_banana_0')
        self.banana_mid = int(model.body_mocapid[ban_bid]) if ban_bid >= 0 else -1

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
        self.hazard_count[idx] = 0
        self.rough_span[idx] = 0.0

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
                    qpos[w_db, 86] = px_d + cx * drl - cy * lat_r
                    qpos[w_db, 87] = py_d + cy * drl + cx * lat_r
                    qpos[w_db, 88] = self.floor_z + ROLLER_RADIUS + 0.002
                    qpos[w_db, 89] = qw_d
                    qpos[w_db, 92] = qz_d

            # Mode 3: Rough fixed irregular tilted rock field
            rk_mask = act_kinds == 3
            if bool(rk_mask.any()):
                w_rk = act_idx[rk_mask]
                cx, cy = c_h[rk_mask], s_h[rk_mask]
                px_r, py_r = px[rk_mask], py[rk_mask]
                qw_r, qz_r = q_w[rk_mask], q_z[rk_mask]
                self.rough_span[w_rk] = torch.stack((px_r, py_r, cx, cy), dim=-1)
                for k_r, mid in enumerate(self.rock_mids):
                    if mid < 0:
                        continue
                    dist_r = 1.65 + 0.42 * k_r + float(rng.uniform(-0.10, 0.10))
                    lat_r = (-0.52 + 0.26 * (k_r % 5)) + float(rng.uniform(-0.08, 0.08))
                    z_top = float(rng.uniform(0.050, 0.110))
                    wx = px_r + cx * dist_r - cy * lat_r
                    wy = py_r + cy * dist_r + cx * lat_r
                    mpos[w_rk, mid, 0] = wx
                    mpos[w_rk, mid, 1] = wy
                    mpos[w_rk, mid, 2] = self.floor_z + z_top - _ROCK_SIZE_BANK[k_r % ROCK_COUNT][2]
                    # Apply small roll/pitch tilt + heading yaw
                    tilt_q = _euler_zyx_quat(float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.18, 0.18)), 0.0)
                    tq0, tqx, tqy, tqz = tilt_q
                    mquat[w_rk, mid, 0] = qw_r * tq0 - qz_r * tqz
                    mquat[w_rk, mid, 1] = qw_r * tqx - qz_r * tqy
                    mquat[w_rk, mid, 2] = qw_r * tqy + qz_r * tqx
                    mquat[w_rk, mid, 3] = qw_r * tqz + qz_r * tq0

            # Mode 4: Loose shifting dynamic free-joint rocks + sparse fixed rocks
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
                    lat_r = (-0.42 if (k_r % 2 == 0) else 0.42) + float(rng.uniform(-0.12, 0.12))
                    z_top = float(rng.uniform(0.050, 0.095))
                    mpos[w_ls, mid, 0] = px_l + cx * dist_r - cy * lat_r
                    mpos[w_ls, mid, 1] = py_l + cy * dist_r + cx * lat_r
                    mpos[w_ls, mid, 2] = self.floor_z + z_top - _ROCK_SIZE_BANK[k_r % ROCK_COUNT][2]
                    mquat[w_ls, mid, 0] = qw_l
                    mquat[w_ls, mid, 3] = qz_l
                if self.has_free_arena:
                    for k_l in range(LOOSE_COUNT):
                        qa = 86 + 7 * (ROLLER_COUNT + k_l)
                        dist_l = 2.0 + 0.68 * k_l + float(rng.uniform(-0.10, 0.10))
                        lat_l = (-0.28 + 0.18 * (k_l % 4)) + float(rng.uniform(-0.08, 0.08))
                        qpos[w_ls, qa] = px_l + cx * dist_l - cy * lat_l
                        qpos[w_ls, qa + 1] = py_l + cy * dist_l + cx * lat_l
                        qpos[w_ls, qa + 2] = self.floor_z + _LOOSE_SIZE_BANK[k_l][2] + 0.008
                        qpos[w_ls, qa + 3] = qw_l
                        qpos[w_ls, qa + 6] = qz_l

        wp.synchronize()
        mjw.fwd_position(wm, wd)
        wp.synchronize()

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

        if with_corridor_walls and len(self.pillar_mids) >= 4:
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
        """Return `(n,)` boolean mask when world pelvis is approaching/stepping onto a placed step or curb."""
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
        valid = k_idx < self.hazard_count.unsqueeze(1)
        near = valid & (ego_x > -0.45) & (ego_x < 1.35) & (ego_y.abs() < 1.35)
        return active & near.any(dim=1)

    def active_rough_mask(self, qpos_live):
        """Return `(n,)` boolean mask when world pelvis is approaching/traversing rough or loose rocks."""
        import torch

        active = (self.world_kind == 3) | (self.world_kind == 4)
        if not bool(active.any()):
            return torch.zeros((self.nworld,), device=self.device, dtype=torch.bool)
        dx = qpos_live[:, 0].float() - self.rough_span[:, 0]
        dy = qpos_live[:, 1].float() - self.rough_span[:, 1]
        prog = self.rough_span[:, 2] * dx + self.rough_span[:, 3] * dy
        return active & (prog >= 0.80) & (prog <= 8.80)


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

    def reset(self, idx=None) -> None:
        if self.device is not None:
            if idx is None:
                self.support_z.fill_(self.floor_z)
                if self.prev_foot_z is not None:
                    self.prev_foot_z.zero_()
            else:
                self.support_z[idx] = self.floor_z
                if self.prev_foot_z is not None:
                    self.prev_foot_z[idx] = 0.0
        else:
            self.support_z = self.floor_z
            self.prev_foot_z = None

    def update(self, pelvis_z, foot_z4, foot_vz4=None, floor_z: float | None = None):
        """Update and return causal support elevation `(n,)` tensor or scalar float."""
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
            nxt = torch.where(
                any_p,
                torch.where(z_cand <= fz + 0.002, torch.full_like(self.support_z, fz), 0.70 * self.support_z + 0.30 * z_cand),
                self.support_z,
            )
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
                self.support_z = fz
            else:
                self.support_z = 0.70 * float(self.support_z) + 0.30 * z_cand
        return float(self.support_z)
