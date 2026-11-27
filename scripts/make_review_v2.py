"""Declare the common native review matrix v2 (base-recovery plan of 27 Nov, track C).

The v1 recipe (human_fly/common_evaluation.py cases()) with its seeds as parameters.
With the v1 parameters it must reproduce the v1 cases.json byte for byte; v2 keeps the
conditions, sources 40-49, 10 starts per source, pair numbering and the selection rule
(pair % 10 < 2), and changes only:
  - the start rng seed (61127200) and the per-case pulse/wind seed base (61127300),
  - the start pool of each source: 50..300 minus that source's v1 indices.
Run: python -m scripts.make_review_v2 [--check-only]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from human_fly import common_evaluation as ce

V1 = Path('artifacts/verification/common-native-review-20261106/cases.json')
V2 = Path('artifacts/verification/common-native-review-v2-20261127')
V1_PARAMS = dict(start_seed=61106200, case_seed_base=61106300)
V2_PARAMS = dict(start_seed=61127200, case_seed_base=61127300)
SOURCES = range(40, 50)
POOL = np.arange(50, 301)
STARTS_PER_SOURCE = 10


def recipe_cases(start_seed, case_seed_base, exclude=None):
    """common_evaluation.cases() with its two seeds as parameters; exclude: {source: indices}
    removed from that source's start pool (None: the v1 pool 50..300 for every source)."""
    rng = np.random.default_rng(start_seed)
    starts = []
    for source in SOURCES:
        pool = POOL if exclude is None else np.setdiff1d(POOL, sorted(exclude.get(source, ())))
        starts += [(source, int(index)) for index in rng.choice(pool, STARTS_PER_SOURCE, replace=False)]
    result = []
    for condition_index, condition in enumerate(ce.CONDITIONS):
        for case_id, (source, index) in enumerate(starts):
            seed = case_seed_base + 1000*condition_index + case_id
            noise = np.random.default_rng(seed)
            case = dict(id=f'{condition}-{case_id:03d}', pair=case_id, condition=condition,
                        source_seed=source, source_index=index, rng_seed=seed, pulses=[])
            if condition in ('lateral', 'back', 'mixed'):
                start = int(noise.integers(100, 151))
                for _ in range(5 if condition == 'mixed' else 1):
                    if condition == 'lateral':
                        duration = int(noise.integers(5, 11))
                        force = [0., (-1. if case_id % 2 else 1.)*float(noise.uniform(20, 140)), 0.]
                    elif condition == 'back':
                        duration = int(noise.integers(30, 61))
                        force = [float(noise.uniform(30, 90)), 0., 0.]
                    else:
                        duration = int(noise.integers(5, 41))
                        angle, strength = float(noise.uniform(-np.pi, np.pi)), float(noise.uniform(30, 180))
                        force = [strength*np.cos(angle), strength*np.sin(angle), 0.]
                    body = 'thoracic1' if condition == 'back' else str(noise.choice(('humerus_r', 'humerus_l', 'thoracic1')))
                    case['pulses'].append(dict(start_tick=start, duration_ticks=duration, body=body, force=force))
                    start += duration + int(noise.integers(100, 201))
            result.append(case)
    return result


def dump(value):
    """The bytes sequence_bank.write_json publishes (json.dump indent=2 plus a newline)."""
    return json.dumps(value, indent=2) + '\n'


def v1_document(matrix):
    return dict(version=ce.VERSION, horizon_seconds=30., cases=matrix, declared_before_endpoint_physics=True)


def starts_of(matrix):
    return {(c['source_seed'], c['source_index']) for c in matrix}


def check_v1():
    v1 = recipe_cases(**V1_PARAMS)
    assert v1 == ce.cases(), 'parameterised recipe differs from common_evaluation.cases()'
    assert dump(v1_document(v1)) == V1.read_text(), 'v1 recipe does not reproduce the v1 cases.json bytes'
    return v1


def build_v2(v1):
    exclude = {}
    for source, index in starts_of(v1):
        exclude.setdefault(source, set()).add(index)
    v2 = recipe_cases(**V2_PARAMS, exclude=exclude)
    assert len(v2) == 500 and len({c['id'] for c in v2}) == 500
    for condition in ce.CONDITIONS:
        rows = [c for c in v2 if c['condition'] == condition]
        assert [c['pair'] for c in rows] == list(range(100))
        assert sorted({c['source_seed'] for c in rows}) == list(SOURCES)
        assert all(sum(c['source_seed'] == s for c in rows) == STARTS_PER_SOURCE for s in SOURCES)
    v2_starts = starts_of(v2)
    assert len(v2_starts) == 100, 'v2 starts must be 100 distinct (source, index)'
    assert not v2_starts & starts_of(v1), 'v2 start indices overlap v1 on the same source'
    assert all(50 <= i <= 300 for _, i in v2_starts)
    assert not {c['rng_seed'] for c in v2} & {c['rng_seed'] for c in v1}
    for c in v2:
        ce.schedule(c)  # raises on an overlapping or out-of-horizon pulse
    return v2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=V2)
    p.add_argument('--check-only', action='store_true', help='verify v1 reproduction and v2 rules; write nothing')
    a = p.parse_args()
    v1 = check_v1()
    v2 = build_v2(v1)
    selection = [c for c in v2 if c['pair'] % 10 < 2]
    summary = dict(v1_reproduced_bytes=True, v2_cases=len(v2), v2_selection=len(selection),
                   v2_heldout=len(v2)-len(selection), v2_unique_starts=len(starts_of(v2)), overlap_with_v1=0)
    if a.check_only:
        print(json.dumps(summary, indent=1))
        return
    document = dict(version='common-native-evaluation-v2', horizon_seconds=30., cases=v2,
                    declared_before_endpoint_physics=True,
                    declared=dict(date='2026-11-27',
                                  note='declared before any trained policy was run on it; held-out (pair % 10 >= 2) '
                                       'stays unopened until finalists, one look each, counted in docs/progress.md',
                                  recipe='human_fly/common_evaluation.py cases() v1 recipe, scripts/make_review_v2.py',
                                  start_seed=V2_PARAMS['start_seed'],
                                  case_seed='61127300 + 1000*condition_index + case_id',
                                  start_pool='50..300 per source minus that source\'s v1 indices',
                                  selection_rule='pair % 10 < 2', heldout_rule='pair % 10 >= 2'))
    a.out.mkdir(parents=True, exist_ok=True)
    target, readme_path = a.out/'cases.json', a.out/'README.json'
    text = dump(document)
    sha = hashlib.sha256(text.encode()).hexdigest()
    # Write-once: an existing declaration is verified, never rewritten (not even with identical
    # bytes, so the files keep their declaration mtime and README keeps the declaring generator's sha).
    if target.exists():
        if target.read_text() != text:
            raise SystemExit(f'{target} exists with different content: a declared matrix is never rewritten')
        if not readme_path.exists() or json.loads(readme_path.read_text()).get('cases_json_sha256') != sha:
            raise SystemExit(f'{readme_path} is missing or does not record cases sha256 {sha}')
        print(json.dumps(dict(summary, sha256=sha, already_declared=True), indent=1))
        return
    target.write_text(text)
    readme = dict(what='common native review matrix v2 (base-recovery plan 27 Nov, track C)',
                  cases_json_sha256=sha,
                  generator='scripts/make_review_v2.py',
                  generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  v1_cases_json_sha256=hashlib.sha256(V1.read_bytes()).hexdigest(),
                  declared=document['declared'], checks=summary,
                  splits=dict(selection='pair % 10 < 2: 20 cases per condition, 100 in all',
                              heldout='pair % 10 >= 2: 80 per condition, 400 in all; unopened'))
    readme_path.write_text(json.dumps(readme, indent=2) + '\n')
    print(json.dumps(dict(summary, sha256=sha), indent=1))


if __name__ == '__main__':
    main()
