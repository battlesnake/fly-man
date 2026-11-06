"""Bounded host replay of actual task transitions, with explicit episode boundaries."""
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np

VERSION = 'task-host-replay-v1'
LAYOUT = {
    'observation': (np.dtype('<f4'), (2304,)),
    'next_observation': (np.dtype('<f4'), (2304,)),
    'executed_group': (np.dtype('<f4'), (138,)),
    'reward': (np.dtype('<f4'), (1,)),
    'terminated': (np.dtype('?'), (1,)),
    'truncated': (np.dtype('?'), (1,)),
    'row_id': (np.dtype('<i8'), ()),
    'episode_id': (np.dtype('<i8'), ()),
    'tick': (np.dtype('<i8'), ()),
}
BYTES_PER_ROW = sum(dtype.itemsize * int(np.prod(shape)) for dtype, shape in LAYOUT.values())


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer')
    if not minimum <= value < np.iinfo(np.int64).max:
        raise ValueError(f'{name} outside bounded integer range')
    return int(value)


def flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a boolean')
    return bool(value)


def vector(value, name, shape):
    value = np.asarray(value)
    if value.shape != shape or value.dtype.kind not in 'fiu' or not np.isfinite(value).all():
        raise ValueError(f'Invalid {name} shape, dtype or finite values')
    with np.errstate(over='ignore'):
        converted = value.astype('<f4', copy=True)
    if not np.isfinite(converted).all():
        raise ValueError(f'{name} cannot be represented as finite float32')
    return converted


class TaskReplay:
    """Single-writer ring. Float32 is the learner input format, not a physics state."""
    def __init__(self, capacity, *, max_bytes, seed):
        self.capacity = integer(capacity, 'capacity', 1)
        self.max_bytes = integer(max_bytes, 'max_bytes', 1)
        self.seed = integer(seed, 'seed')
        if self.capacity * BYTES_PER_ROW > self.max_bytes:
            raise ValueError('Replay allocation exceeds declared array byte budget')
        self.arrays = {name: np.zeros((capacity, *shape), dtype=dtype)
                       for name, (dtype, shape) in LAYOUT.items()}
        self.rng = np.random.Generator(np.random.PCG64(self.seed))
        self.total = 0

    @property
    def size(self):
        return min(self.capacity, self.total)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.arrays.values())

    def append(self, row, *, episode_id):
        """Validate everything before mutation; IDs start at episode 0, tick 1."""
        episode_id = integer(episode_id, 'episode_id')
        tick = integer(row['tick'], 'tick', 1)
        terminated = flag(row['terminated'], 'terminated')
        truncated = flag(row['truncated'], 'truncated')
        bootstrap = flag(row['bootstrap'], 'bootstrap')
        if (terminated and truncated) or bootstrap != (not terminated):
            raise ValueError('Contradictory physical termination/truncation/bootstrap')
        observation = vector(row['observation'], 'observation', (2304,))
        following = vector(row['next_observation'], 'next_observation', (2304,))
        sampled = np.asarray(row['sampled_group'])
        executed = np.asarray(row['executed_group'])
        if not np.array_equal(sampled, executed):
            raise ValueError('Sampled and executed groups differ; no off-policy relabeling')
        group = vector(executed, 'executed_group', (138,))
        if np.max(np.abs(executed)) > 1:
            raise ValueError('Executed group outside [-1, 1]')
        reward = vector(row['reward'], 'reward', ()).reshape(1)
        if self.total:
            last = (self.total - 1) % self.capacity
            ended = bool(self.arrays['terminated'][last, 0] or self.arrays['truncated'][last, 0])
            expected_episode = int(self.arrays['episode_id'][last]) + int(ended)
            expected_tick = 1 if ended else int(self.arrays['tick'][last]) + 1
            if episode_id != expected_episode or tick != expected_tick:
                raise ValueError('Duplicate, missing, out-of-order or post-boundary transition')
            if not ended and not np.array_equal(observation, self.arrays['next_observation'][last]):
                raise ValueError('Current input differs from previous actual next input')
        elif episode_id != 0 or tick != 1:
            raise ValueError('New replay must begin at episode 0, tick 1')
        integer(self.total + 1, 'total')
        packet = dict(observation=observation, next_observation=following,
                      executed_group=group, reward=reward, terminated=[terminated],
                      truncated=[truncated], row_id=self.total, episode_id=episode_id, tick=tick)
        slot = self.total % self.capacity
        for name, value in packet.items():
            self.arrays[name][slot] = value
        self.total += 1

    def sample(self, count):
        count = integer(count, 'sample count', 1)
        if not self.size or count > self.capacity:
            raise ValueError('Sample requires data and count <= bounded capacity')
        slots = self.rng.integers(0, self.size, size=count)
        # Advanced indexing copies; callers cannot mutate replay via a batch.
        return {name: value[slots] for name, value in self.arrays.items()}

    def save(self, prefix):
        """Publish once. Caller binds returned metadata hash in its own checkpoint."""
        prefix = Path(prefix)
        data, meta = prefix.with_suffix('.npz'), prefix.with_suffix('.json')
        pending_data, pending_meta = Path(str(data) + '.pending'), Path(str(meta) + '.pending')
        if any(p.exists() for p in (data, meta, pending_data, pending_meta)):
            raise ValueError('Replay snapshot exists or is incomplete; never overwrite')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        # Uncompressed array streaming avoids constructing another full ring.
        with open(pending_data, 'xb') as stream:
            np.savez(stream, **self.arrays)
            stream.flush()
            os.fsync(stream.fileno())
        packet = dict(version=VERSION, capacity=self.capacity, seed=self.seed, total=self.total,
                      bytes_per_row=BYTES_PER_ROW, arrays_sha256=digest(pending_data),
                      source_sha256=digest(__file__), rng=copy.deepcopy(self.rng.bit_generator.state))
        with open(pending_meta, 'x') as stream:
            json.dump(packet, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        pending_data.rename(data)
        pending_meta.rename(meta)
        return digest(meta)

    @classmethod
    def restore(cls, prefix, *, max_bytes, expected_metadata_sha256):
        prefix = Path(prefix)
        data, meta = prefix.with_suffix('.npz'), prefix.with_suffix('.json')
        if any(Path(str(p) + '.pending').exists() for p in (data, meta)):
            raise ValueError('Incomplete replay snapshot')
        if digest(meta) != expected_metadata_sha256:
            raise ValueError('Replay metadata changed')
        packet = json.loads(meta.read_text())
        if (packet['version'] != VERSION or packet['bytes_per_row'] != BYTES_PER_ROW
                or packet['source_sha256'] != digest(__file__) or digest(data) != packet['arrays_sha256']):
            raise ValueError('Changed replay method, layout or arrays')
        result = cls(packet['capacity'], max_bytes=max_bytes, seed=packet['seed'])
        result.total = integer(packet['total'], 'total')
        with np.load(data, allow_pickle=False) as saved:
            if set(saved.files) != set(LAYOUT):
                raise ValueError('Replay fields differ')
            for name, destination in result.arrays.items():
                value = saved[name]
                if value.shape != destination.shape or value.dtype != destination.dtype:
                    raise ValueError(f'Replay shape/dtype differs: {name}')
                destination[:] = value
        result.rng.bit_generator.state = packet['rng']
        # Identity order is deterministic even after wraparound.
        for row_id in range(result.total - result.size, result.total):
            if result.arrays['row_id'][row_id % result.capacity] != row_id:
                raise ValueError('Replay row identity broken')
        return result
