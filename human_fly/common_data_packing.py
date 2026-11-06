"""Select nested expert sequences, refusing unaudited failures."""
import hashlib
import json
from pathlib import Path


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            result.update(block)
    return result.hexdigest()


def write_numpy_header(stream, shape):
    import numpy as np
    np.lib.format.write_array_header_1_0(stream, dict(descr='<f4', fortran_order=False, shape=shape))


def write_verified_block(stream, value):
    """Append and read back one bounded block, leaving the cursor at its end."""
    position = stream.tell()
    payload = value.tobytes(order='C')
    if stream.write(payload) != len(payload):
        raise OSError('Incomplete data block write')
    stream.seek(position)
    if stream.read(len(payload)) != payload:
        raise OSError('Data block roundtrip mismatch')


def audited_exclusions(bank, audit_paths):
    """Accept only unchanged, completed, explicitly excluded chart failures."""
    bank = Path(bank)
    approved = {}
    for path in audit_paths:
        report = json.loads(Path(path).read_text())
        if not report.get('completed'):
            raise ValueError('Incomplete exclusion audit')
        for row in report.get('chart_exclusions', report.get('chart_errors', [])):
            episode = row['episode']
            folder = bank / 'episodes' / f'{episode:05d}'
            metrics = json.loads((folder / 'metrics.json').read_text())
            if (not row.get('all_fit_mask_false') or metrics['admitted']
                    or metrics['admitted_rows'] != 0 or metrics['invalid'] is not None
                    or not metrics['completed'] or metrics['teacher_chart_error'] is None):
                raise ValueError('Exclusion cannot admit failed or invalid labels')
            if (digest(folder / 'metrics.json') != row['metrics_sha256']
                    or digest(folder / 'sequence.npz') != row['sequence_sha256']):
                raise ValueError('Changed audited failure evidence')
            approved[episode] = dict(metrics_sha256=row['metrics_sha256'],
                                     sequence_sha256=row['sequence_sha256'],
                                     audit=str(path), audit_sha256=digest(path))
    return approved


def select_episodes(bank, rows, exclusions, *, strata=('calm', 'wind', 'jab', 'double'), horizon=250):
    """Same earliest admitted per-stratum rule as the sealed smaller packs."""
    if rows <= 0 or rows % (len(strata) * horizon):
        raise ValueError('Require equal whole-episode strata')
    bank = Path(bank)
    count = rows // (len(strata) * horizon)
    selected = {name: [] for name in strata}
    skipped = []
    episode = 0
    while not all(len(value) == count for value in selected.values()):
        folder = bank / 'episodes' / f'{episode:05d}'
        path = folder / 'metrics.json'
        if not path.exists() or (folder / 'failure.json').exists():
            raise ValueError(f'Dose unavailable or incomplete at episode {episode}')
        row = json.loads(path.read_text())
        if not row['completed'] or row['episode'] != episode or row['invalid'] is not None:
            raise ValueError('Incomplete or numerically invalid collection')
        if row['teacher_chart_error'] is not None:
            approval = exclusions.get(episode)
            if (approval is None or digest(path) != approval['metrics_sha256']
                    or row['sequence_sha256'] != approval['sequence_sha256']
                    or row['admitted'] or row['admitted_rows']):
                raise ValueError(f'Chart failure {episode} requires a valid exclusion audit')
            skipped.append(dict(episode=episode, **approval))
        elif row['admitted']:
            if row['admitted_rows'] != horizon:
                raise ValueError('Admitted episode has an unexpected row count')
            target = selected[row['spec']['stratum']]
            if len(target) < count:
                target.append(row)
        elif row['admitted_rows']:
            raise ValueError('Failed episode cannot contain fitting rows')
        episode += 1
    flat = sorted((row for values in selected.values() for row in values), key=lambda row: row['episode'])
    return flat, skipped, episode
