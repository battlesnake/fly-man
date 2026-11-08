"""Prospective source-family split and train-only normalization for fresh fits."""
import hashlib
import numpy as np

SALT = 'human-fly-imitation-validation-20261108-v1'


def split_episodes(episodes, validation_families=6):
    """Group by archived trace bytes, not seed aliases or adjacent frame indices."""
    families = sorted({r['source_sha256'] for r in episodes})
    if not 0 < validation_families < len(families):
        raise ValueError('Both partitions need source families')
    ranked = sorted(families, key=lambda h: hashlib.sha256((SALT + ':' + h).encode()).digest())
    held = set(ranked[:validation_families])
    seen = set()
    result = {'train': [], 'validation': []}
    for row in episodes:
        if row['episode'] in seen or row['rows'] <= 0:
            raise ValueError('Duplicate episode or empty range')
        seen.add(row['episode'])
        result['validation' if row['source_sha256'] in held else 'train'].append(row)
    ranges = sorted((r['offset'], r['offset'] + r['rows']) for r in episodes)
    if ranges[0][0] != 0 or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError('Packed episode ranges must tile without gaps or overlaps')
    return result


def training_moments(raw, train, width=2289):
    """Stable bounded block combination; never reads validation rows."""
    count = 0
    mean = np.zeros(width, dtype=np.float64)
    m2 = np.zeros(width, dtype=np.float64)
    for row in train:
        block = np.asarray(raw[row['offset']:row['offset'] + row['rows'], :width], dtype=np.float64)
        if len(block) != row['rows'] or not np.isfinite(block).all():
            raise ValueError('Missing or nonfinite training rows')
        n = len(block)
        center = block.mean(axis=0)
        delta = center - mean
        total = count + n
        m2 += np.square(block - center).sum(axis=0) + delta * delta * (count * n / total)
        mean += delta * (n / total)
        count = total
    if count == 0:
        raise ValueError('No training rows')
    return mean.astype(np.float32), (m2 / count).astype(np.float32), count
