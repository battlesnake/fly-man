"""Mocap ingestion and time warping. Kinematic data is not a learned controller."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class Motion:
    names: list[str]
    parents: np.ndarray
    offsets: np.ndarray
    translations: np.ndarray
    rotations: np.ndarray  # Local xyzw quaternions, frame x joint x 4.
    dt: float

    def validate(self):
        frames, joints = self.translations.shape[:2]
        if frames < 2 or joints != len(self.names) or len(set(self.names)) != joints:
            raise ValueError('Expected unique joints and at least two frames')
        if self.translations.shape != (frames, joints, 3) or self.rotations.shape != (frames, joints, 4):
            raise ValueError('Invalid motion dimensions')
        if self.offsets.shape != (joints, 3) or self.parents.shape != (joints,) or self.parents[0] != -1:
            raise ValueError('Invalid skeleton dimensions/root')
        if any(parent < 0 or parent >= child for child, parent in enumerate(self.parents[1:], 1)):
            raise ValueError('Skeleton must have one root and topological order')
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('Frame duration must be positive')
        if not all(np.isfinite(v).all() for v in (self.offsets, self.translations, self.rotations)):
            raise ValueError('Nonfinite motion values')
        if not np.allclose(np.linalg.norm(self.rotations, axis=-1), 1., atol=1e-7):
            raise ValueError('Expected normalized quaternions')
        return self

    @property
    def duration(self):
        return (len(self.translations) - 1) * self.dt

    def world(self):
        self.validate()
        local = Rotation.from_quat(self.rotations.reshape(-1, 4)).as_matrix().reshape(*self.rotations.shape[:2], 3, 3)
        positions = np.zeros_like(self.translations)
        orientation = np.empty_like(local)
        for joint, parent in enumerate(self.parents):
            relative = self.offsets[joint] + self.translations[:, joint]
            if parent < 0:
                positions[:, joint] = relative
                orientation[:, joint] = local[:, joint]
            else:
                positions[:, joint] = positions[:, parent] + np.einsum('tij,tj->ti', orientation[:, parent], relative)
                orientation[:, joint] = orientation[:, parent] @ local[:, joint]
        return positions, orientation

    def sample(self, times):
        """Sample in source time; explicit rejection instead of silent extrapolation."""
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or times.min() < 0 or times.max() > self.duration + 1e-10:
            raise ValueError('Sampling times outside the source clip')
        times = np.minimum(times, self.duration)
        source = np.arange(len(self.translations)) * self.dt
        translation = np.stack([np.interp(times, source, self.translations[:, j, k])
                                for j in range(len(self.names)) for k in range(3)], axis=-1).reshape(len(times), len(self.names), 3)
        quaternion = np.stack([Slerp(source, Rotation.from_quat(self.rotations[:, j]))(times).as_quat()
                               for j in range(len(self.names))], axis=1)
        return translation, quaternion

    def resample(self, speed=1., dt=.02, start=0., stop=None):
        """Constant rate per segment: q(t)=q_source(start+speed*t)."""
        stop = self.duration if stop is None else float(stop)
        if not np.isfinite(speed) or speed <= 0 or not np.isfinite(dt) or dt <= 0 or not 0 <= start < stop <= self.duration + 1e-10:
            raise ValueError('Invalid clip interval/rate')
        count = int(np.floor((stop - start) / speed / dt + 1e-9)) + 1
        if count < 2:
            raise ValueError('Retimed segment is too short')
        source_times = start + np.arange(count) * dt * speed
        translation, rotations = self.sample(source_times)
        return Motion(self.names.copy(), self.parents.copy(), self.offsets.copy(), translation, rotations, dt).validate()


def read_bvh(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    split = re.split(r'\bMOTION\b', text)
    if len(split) != 2:
        raise ValueError('Expected one BVH MOTION section')
    tokens = re.findall(r'[^\s{}]+|[{}]', split[0])
    cursor = 0
    names, parents, offsets, channels = [], [], [], []

    def take(expected=None):
        nonlocal cursor
        if cursor >= len(tokens):
            raise ValueError('Truncated BVH hierarchy')
        value = tokens[cursor]
        cursor += 1
        if expected is not None and value != expected:
            raise ValueError(f'Expected {expected}, got {value}')
        return value

    def node(parent, end=False):
        if end:
            take('Site')
            name = names[parent] + '__end'
        else:
            name = take()
        index = len(names)
        names.append(name); parents.append(parent); offsets.append(None); channels.append([])
        take('{')
        take('OFFSET')
        offsets[index] = [float(take()) for _ in range(3)]
        if not end:
            take('CHANNELS')
            channels[index] = [take() for _ in range(int(take()))]
            if len(set(channels[index])) != len(channels[index]):
                raise ValueError('Duplicate joint channels')
        while tokens[cursor] != '}':
            kind = take()
            if kind not in ('JOINT', 'End'):
                raise ValueError('Unsupported BVH hierarchy token ' + kind)
            node(index, kind == 'End')
        take('}')

    take('HIERARCHY'); take('ROOT'); node(-1)
    if cursor != len(tokens):
        raise ValueError('Trailing hierarchy tokens')
    match = re.match(r'\s*Frames:\s*(\d+)\s*Frame\s+Time:\s*([\d.eE+-]+)\s*(.*)', split[1], re.S)
    if match is None:
        raise ValueError('Malformed BVH motion header')
    frames = int(match[1]); dt = float(match[2]); count = sum(map(len, channels))
    data = np.fromstring(match[3], sep=' ')
    if data.size != frames * count or not np.isfinite(data).all():
        raise ValueError('Frame count, channel count or finite-data mismatch')
    data = data.reshape(frames, count)
    translations = np.zeros((frames, len(names), 3))
    rotations = np.zeros((frames, len(names), 4)); rotations[:, :, 3] = 1
    cursor = 0
    for joint, channel in enumerate(channels):
        order, values = [], []
        seen_rotation = False
        for name in channel:
            axis = 'XYZ'.find(name[0])
            if axis < 0 or name[1:] not in ('position', 'rotation'):
                raise ValueError('Unknown channel ' + name)
            if name.endswith('position'):
                if seen_rotation:
                    raise ValueError('Interleaved translation after rotation is unsupported')
                translations[:, joint, axis] = data[:, cursor]
            else:
                seen_rotation = True
                order.append(name[0]); values.append(data[:, cursor])
            cursor += 1
        if values:
            # BVH lists intrinsic local rotations in channel order.
            angles = np.stack(values, axis=-1)
            rotations[:, joint] = Rotation.from_euler(''.join(order), angles, degrees=True).as_quat()
    return Motion(names, np.asarray(parents), np.asarray(offsets), translations, rotations, dt).validate()
