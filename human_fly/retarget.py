"""Bounded marker IK for the pinned scalar-joint musculoskeletal model.

This generates kinematic targets. It is never a muscle controller or evidence
that the target can be executed in dynamics.
"""
import mujoco
import numpy as np
from scipy.optimize import least_squares


LANDMARKS = {
    'pelvis': ('Hips', 'hip'),
    'sternum': ('Spine1', 'Chest', 'Spine2', 'thorax'),
    'head_neck': ('Head', 'head'),
    'femur_r': ('RightUpLeg', 'RightHip', 'rhipjoint'),
    'tibia_r': ('RightLeg', 'RightKnee', 'rfemur'),
    'talus_r': ('RightFoot', 'RightAnkle', 'rtibia'),
    'toes_r': ('RightToeBase', 'RightToe', 'rfoot'),
    'femur_l': ('LeftUpLeg', 'LeftHip', 'lhipjoint'),
    'tibia_l': ('LeftLeg', 'LeftKnee', 'lfemur'),
    'talus_l': ('LeftFoot', 'LeftAnkle', 'ltibia'),
    'toes_l': ('LeftToeBase', 'LeftToe', 'lfoot'),
    'humerus_r': ('RightArm', 'RightShoulder', 'rclavicle'),
    'ulna_r': ('RightForeArm', 'RightElbow', 'rhumerus'),
    'proximal_row_r': ('RightHand', 'RightWrist', 'rradius'),
    'humerus_l': ('LeftArm', 'LeftShoulder', 'lclavicle'),
    'ulna_l': ('LeftForeArm', 'LeftElbow', 'lhumerus'),
    'proximal_row_l': ('LeftHand', 'LeftWrist', 'lradius'),
}


def anatomical_targets(motion, model):
    """Morphology-adjusted Y-up BVH landmarks, initial facing aligned to +X.

    Bone directions are observed; target lengths come from this body's neutral
    kinematics. Unobserved twists are left to the IK temporal regularizer.
    """
    lookup = {n.lower(): i for i, n in enumerate(motion.names)}
    matched = {}
    for body, alternatives in LANDMARKS.items():
        found = next((name for name in alternatives if name.lower() in lookup), None)
        if found is None:
            raise ValueError('Missing anatomical landmark for ' + body)
        matched[body] = found
    raw, _ = motion.world()
    # Source right/left X, up Y, forward Z -> body forward X, left Y, up Z.
    transform = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    points = {body: raw[:, lookup[name.lower()]] @ transform.T for body, name in matched.items()}
    left = points['femur_l'][0] - points['femur_r'][0]
    if np.linalg.norm(left[:2]) < 1e-6:
        raise ValueError('Initial hip separation cannot determine heading')
    yaw = np.arctan2(left[1], left[0]) - np.pi / 2
    rotation = np.array([[np.cos(yaw), np.sin(yaw), 0.], [-np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
    points = {k: v @ rotation.T for k, v in points.items()}
    coordinates = JointCoordinates(model)
    neutral, _ = coordinates.expand(model.key_qpos[0, coordinates.independent] if model.nkey else model.qpos0[coordinates.independent])
    data = mujoco.MjData(model); data.qpos[:] = neutral; mujoco.mj_kinematics(model, data)
    native = {name: data.xpos[model.body(name).id].copy() for name in matched}
    source_leg = sum(np.linalg.norm(points[a] - points[b], axis=1).mean()
                     for a, b in [('femur_r', 'tibia_r'), ('tibia_r', 'talus_r'), ('femur_l', 'tibia_l'), ('tibia_l', 'talus_l')])
    target_leg = sum(np.linalg.norm(native[a] - native[b])
                     for a, b in [('femur_r', 'tibia_r'), ('tibia_r', 'talus_r'), ('femur_l', 'tibia_l'), ('tibia_l', 'talus_l')])
    if source_leg < 1e-6:
        raise ValueError('Degenerate source legs')
    scale = float(target_leg / source_leg)
    floor = float(np.percentile(np.concatenate([points['toes_r'][:, 2], points['toes_l'][:, 2]]), 2.))
    root = points['pelvis'].copy()
    root[:, :2] -= root[0, :2]
    root[:, 2] -= floor
    root *= scale
    root[:, 2] += min(native['toes_r'][2], native['toes_l'][2])
    targets = {'pelvis': root}
    edges = [('pelvis', 'sternum'), ('sternum', 'head_neck')]
    for side in ('r', 'l'):
        edges += [('pelvis', 'femur_' + side), ('femur_' + side, 'tibia_' + side),
                  ('tibia_' + side, 'talus_' + side), ('talus_' + side, 'toes_' + side),
                  ('sternum', 'humerus_' + side), ('humerus_' + side, 'ulna_' + side),
                  ('ulna_' + side, 'proximal_row_' + side)]
    for parent, child in edges:
        direction = points[child] - points[parent]
        length = np.linalg.norm(direction, axis=1)
        if np.min(length) < 1e-7:
            raise ValueError('Coincident source landmarks ' + parent + '/' + child)
        targets[child] = targets[parent] + direction / length[:, None] * np.linalg.norm(native[child] - native[parent])
    names = list(LANDMARKS)
    target = np.stack([targets[n] for n in names], axis=1)
    return names, target, {'mapping': matched, 'source_axis_transform': transform.tolist(),
                           'initial_heading_rotation_radians': float(yaw), 'root_scale': scale,
                           'source_floor_estimate': floor,
                           'scope': 'Morphology-adjusted position landmarks; floor estimated from clip toe heights. Not physical feasibility or observed twist/hand labels.'}


class JointCoordinates:
    """Eliminate polynomial equality slaves, including reference offsets."""
    def __init__(self, model):
        self.model = model
        if model.nq != model.nv or any(int(t) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)) for t in model.jnt_type):
            raise ValueError(f'This retargeter requires scalar joint coordinates: nq={model.nq}, nv={model.nv}, types={model.jnt_type.tolist()}')
        self.constraints = []
        for i, kind in enumerate(model.eq_type):
            if kind != mujoco.mjtEq.mjEQ_JOINT or not model.eq_active0[i]:
                continue
            first, second = int(model.eq_obj1id[i]), int(model.eq_obj2id[i])
            self.constraints.append((int(model.jnt_qposadr[first]), int(model.jnt_qposadr[second]) if second >= 0 else None, model.eq_data[i, :5].copy()))
        slaves = {a for a, _, _ in self.constraints}
        if len(slaves) != len(self.constraints):
            raise ValueError('Multiple constraints on the same dependent joint')
        self.independent = np.array([i for i in range(model.nq) if i not in slaves])
        self.low = np.full(len(self.independent), -np.inf)
        self.high = np.full(len(self.independent), np.inf)
        index = {a: i for i, a in enumerate(self.independent)}
        for joint, address in enumerate(model.jnt_qposadr):
            if model.jnt_limited[joint] and address in index:
                self.low[index[address]], self.high[index[address]] = model.jnt_range[joint]
        self.limited = [(int(a), *model.jnt_range[i]) for i, a in enumerate(model.jnt_qposadr) if model.jnt_limited[i]]

    def expand(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != self.independent.shape or not np.isfinite(values).all():
            raise ValueError('Invalid independent coordinates')
        q = self.model.qpos0.copy()
        q[self.independent] = values
        jac = np.zeros((self.model.nv, len(values)))
        jac[self.independent] = np.eye(len(values))
        known = set(self.independent)
        remaining = list(self.constraints)
        while remaining:
            progress = False
            for row in list(remaining):
                first, second, coef = row
                if second is not None and second not in known:
                    continue
                x = 0. if second is None else q[second] - self.model.qpos0[second]
                q[first] = self.model.qpos0[first] + np.polynomial.polynomial.polyval(x, coef)
                if second is not None:
                    derivative = np.polynomial.polynomial.polyval(x, np.arange(1, 5) * coef[1:])
                    jac[first] = derivative * jac[second]
                known.add(first); remaining.remove(row); progress = True
            if not progress:
                raise ValueError('Cyclic or unresolved joint equality dependency')
        return q, jac


class MarkerIK:
    def __init__(self, model, body_names, weights=None, floor_weight=12.):
        self.model = model
        self.data = mujoco.MjData(model)
        self.coordinates = JointCoordinates(model)
        self.names = list(body_names)
        self.ids = [model.body(n).id for n in body_names]
        self.weights = np.ones(len(self.ids)) if weights is None else np.asarray(weights, dtype=float)
        if self.weights.shape != (len(self.ids),) or np.any(self.weights <= 0):
            raise ValueError('Invalid marker weights')
        self.floor_weight = float(floor_weight)
        self.foot_geoms = [i for i in range(model.ngeom) if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE
                           and model.body(int(model.geom_bodyid[i])).name in ('calcn_r', 'calcn_l', 'toes_r', 'toes_l')
                           and model.geom_contype[i] != 0]

    def positions(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.data.xpos[self.ids].copy()

    def residual_jacobian(self, values, targets, prior, regularization=.015):
        q, chain = self.coordinates.expand(values)
        positions = self.positions(q)
        errors = [((positions - targets) * self.weights[:, None]).ravel(), regularization * (values - prior)]
        rows = []
        for body, weight in zip(self.ids, self.weights):
            jac = np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, self.data, jac, None, body)
            rows.append(weight * jac @ chain)
        rows.append(regularization * np.eye(len(values)))
        for geom in self.foot_geoms:
            rotation = self.data.geom_xmat[geom].reshape(3, 3)
            endpoint = self.data.geom_xpos[geom] - np.sign(rotation[2, 2]) * self.model.geom_size[geom, 1] * rotation[:, 2]
            z = endpoint[2] - self.model.geom_size[geom, 0]
            errors.append(np.array([self.floor_weight * min(0., z - .003)]))
            jac = np.zeros((3, self.model.nv))
            mujoco.mj_jac(self.model, self.data, jac, None, endpoint, int(self.model.geom_bodyid[geom]))
            rows.append(self.floor_weight * (jac[2:3] @ chain) if z < .003 else np.zeros((1, len(values))))
        # Independent limits are hard bounds; dependent polynomial limits also
        # appear as explicit residuals rather than being silently clipped.
        for address, low, high in self.coordinates.limited:
            error = min(0., q[address] - low) + max(0., q[address] - high)
            errors.append(np.array([error]))
            rows.append(chain[address:address + 1] if error != 0 else np.zeros((1, len(values))))
        return np.concatenate(errors), np.vstack(rows)

    def solve(self, targets, initial, max_evaluations=35):
        targets = np.asarray(targets, dtype=float)
        if targets.shape != (len(self.ids), 3) or not np.isfinite(targets).all():
            raise ValueError('Invalid retargeting markers')
        c = self.coordinates
        prior = np.clip(np.asarray(initial)[c.independent], c.low + 1e-9, c.high - 1e-9)
        cached = [None, None]
        def evaluate(values):
            if cached[0] is None or not np.array_equal(cached[0], values):
                cached[:] = [values.copy(), self.residual_jacobian(values, targets, prior)]
            return cached[1]
        result = least_squares(lambda x: evaluate(x)[0], prior, jac=lambda x: evaluate(x)[1],
                               bounds=(c.low, c.high), max_nfev=max_evaluations,
                               ftol=1e-5, xtol=1e-6, gtol=1e-5)
        q, _ = c.expand(result.x)
        errors = np.linalg.norm(self.positions(q) - targets, axis=1)
        return q, {'solver_success': bool(result.success), 'solver_status': int(result.status),
                   'evaluations': int(result.nfev), 'marker_rms_m': float(np.sqrt(np.mean(errors ** 2))),
                   'marker_max_m': float(errors.max()), 'cost': float(result.cost)}
