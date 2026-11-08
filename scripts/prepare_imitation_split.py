"""Audit saved packed data, partition source families, freeze train-only moments.

No model loading, fitting, inference, physics, or CUDA. A new fit must consume
this manifest and its normalizer; this is not held-out evidence for old models.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback
import numpy as np
from human_fly.common_data_packing import digest
from human_fly.imitation_split import SALT, split_episodes, training_moments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(completed=False, created=datetime.now(timezone.utc).isoformat(),
                  physics_decisions=0, inference_calls=0, optimizer_updates=0, gpu_used=False)
    try:
        root = Path('artifacts/repertoire/common-students-20261106')
        data = root / 'data/rows-1600000'
        bank = Path('artifacts/teaching/common-sequences-20261106')
        pack = json.loads((data / 'report.json').read_text())
        if not pack['completed'] or digest(bank / 'manifest.json') != pack['bank_manifest_sha256']:
            raise ValueError('Pack incomplete or bank identity changed')
        for name, expected in pack['files'].items():
            if digest(data / name) != expected:
                raise ValueError(f'Packed bytes changed: {name}')
        episodes, sources = [], {}
        for row in pack['source_episodes']:
            folder = bank / 'episodes' / f"{row['episode']:05d}"
            metrics_path = folder / 'metrics.json'
            metrics = json.loads(metrics_path.read_text())
            if ((folder / 'failure.json').exists() or not metrics['completed'] or not metrics['admitted']
                or metrics['invalid'] is not None or metrics['teacher_chart_error'] is not None
                or metrics['episode'] != row['episode'] or metrics['admitted_rows'] != row['rows']
                or metrics['sequence_sha256'] != row['sha256'] or metrics['spec']['stratum'] != row['stratum']
                or metrics['source']['seed'] != metrics['spec']['source_seed']):
                raise ValueError(f'Inconsistent packed episode {row["episode"]}')
            source = metrics['source']
            if source['path'] in sources and sources[source['path']] != source['sha256']:
                raise ValueError('Source identity conflict')
            sources[source['path']] = source['sha256']
            episodes.append(dict(**row, source_sha256=source['sha256'], source_seed=source['seed'],
                                 metrics_sha256=digest(metrics_path)))
        for path, expected in sources.items():
            if digest(path) != expected:
                raise ValueError(f'Changed archived source {path}')
        parts = split_episodes(episodes)
        if len({r['source_sha256'] for r in episodes}) != 30:
            raise ValueError('Expected thirty archived source families')
        raw = np.load(data / 'raw_x.npy', mmap_mode='r', allow_pickle=False)
        targets = np.load(data / 'teacher_group.npy', mmap_mode='r', allow_pickle=False)
        if raw.shape != (pack['rows'], 2304) or targets.shape != (pack['rows'], 138):
            raise ValueError('Unexpected packed shapes')
        if sum(r['rows'] for r in episodes) != len(raw):
            raise ValueError('Episode coverage mismatch')
        mean, variance, count = training_moments(raw, parts['train'])
        np.savez(args.output / 'normalization.npz', mean=mean, variance=variance)
        old = json.loads((root / 'prepared/report.json').read_text())
        held = {r['source_sha256'] for r in parts['validation']}
        by_id = {r['episode']: r for r in episodes}
        overlap = [r['episode'] for r in old['sources'] if by_id[r['episode']]['source_sha256'] in held]
        summary = {}
        for name, rows in parts.items():
            strata = Counter()
            for row in rows:
                strata[row['stratum']] += row['rows']
            if set(strata) != {'calm', 'wind', 'jab', 'double'}:
                raise ValueError('Missing partition stratum')
            summary[name] = dict(rows=sum(r['rows'] for r in rows), episodes=len(rows),
                                 source_seeds=sorted({r['source_seed'] for r in rows}), rows_per_stratum=dict(strata))
        report.update(completed=True, split_salt=SALT, validation_family_count=6, partitions=parts,
                      summary=summary, normalization_rows=count,
                      normalization_sha256=digest(args.output / 'normalization.npz'),
                      normalization_physical_fields=2289, unnormalized_command_fields=15,
                      old_normalizer_validation_episodes=overlap, old_normalizer_usable=False,
                      packed_report=str(data / 'report.json'), packed_report_sha256=digest(data / 'report.json'),
                      packed_files=pack['files'], archived_sources=sources,
                      input_verification='Full packed-array and archived-source hashes; matching per-episode metadata. Original compressed shards not reread.',
                      source_sha256={p: digest(p) for p in ('human_fly/imitation_split.py', __file__)},
                      scope='Prospective fresh-fit source-family validation within one expert/reference domain; not independent motion styles or physical recovery. All rows were used by historical models; no retrospective held-out claim. No final-test access.',
                      next='Declare fresh fit and train/validation metrics and budget; wire split-aware sampling. No fitting admission from this audit alone.')
    except BaseException as error:
        report.update(error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        (args.output / ('report.json' if report['completed'] else 'failure.json')).write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k: v for k, v in report.items() if k not in ('partitions', 'archived_sources', 'packed_files')}), flush=True)


if __name__ == '__main__':
    main()
