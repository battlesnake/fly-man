"""Pinned full-body contact audit, matched push trials and separate teacher data."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import load_components, record_episode, source_manifest, sha256


def descendant(model, body, ancestor):
    while body:
        if body == ancestor:
            return True
        body = int(model.body_parentid[body])
    return body == ancestor


def main(args):
    torch.set_num_threads(2)
    env, norm, teacher, config = load_components('teacher', False, args.cycles, 'full')
    base = env.unwrapped
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = source_manifest('full')
    manifest.update(created_at=datetime.now(ZONE).isoformat(), config=config, torch_threads=2,
                    cycles=args.cycles, max_steps=args.max_steps,
                    script_sha256=sha256(Path(__file__)),scenarios_sha256=sha256(args.scenarios),
                    scope='Full-body teacher development baselines; no fly-policy or recovery claim')
    shutil.copy2(__file__,args.output/Path(__file__).name)
    shutil.copy2(args.scenarios,args.output/'scenarios.json')
    audit = {}
    for region in ('humerus_r','humerus_l','hand_r','hand_l','thoracic1'):
        ancestor = base.model.body(region).id
        geoms = [g for g in range(base.model.ngeom) if descendant(base.model, int(base.model.geom_bodyid[g]), ancestor)]
        audit[region] = {'geoms':len(geoms), 'collision_enabled_geoms':[
            {'name':base.model.geom(g).name, 'contype':int(base.model.geom_contype[g]),
             'conaffinity':int(base.model.geom_conaffinity[g])}
            for g in geoms if base.model.geom_contype[g] or base.model.geom_conaffinity[g]]}
    (args.output/'contact-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    results = []
    scenarios = json.loads(args.scenarios.read_text())
    if args.only:
        if set(args.only)-{s['name'] for s in scenarios}:
            raise ValueError('Unknown teacher diagnostic')
        scenarios = [s for s in scenarios if s['name'] in args.only]
    if 'calm' not in {s['name'] for s in scenarios}:
        raise ValueError('Matched teacher diagnostics require calm baseline')
    try:
        for scenario in scenarios:
            out = args.output/scenario['name']
            out.mkdir()
            (out/'manifest.json').write_text(json.dumps({**manifest, 'disturbances':scenario['config']},indent=2)+'\n')
            for seed in args.seeds:
                result = record_episode(env, norm, teacher, 'teacher', seed, out/f'seed-{seed}',
                                        args.max_steps, 0, False, cycle_frame=1,
                                        disturbance_config=scenario['config'], continue_after_failure=True)
                result['scenario'] = scenario['name']
                results.append(result)
                (args.output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                print(json.dumps({k:result[k] for k in ('scenario','seed','simulation_seconds','first_tracking_failure_seconds','physical_fall','termination_reason')}),flush=True)
        # Compare exactly identical prefixes; this also verifies no pre-force leakage.
        checks = []
        for scenario in scenarios:
            if 'push' not in scenario['config'] or 'wind' in scenario['config']:
                continue
            for seed in args.seeds:
                with np.load(args.output/f'calm/seed-{seed}/traces.npz') as calm, np.load(args.output/scenario['name']/f'seed-{seed}/traces.npz') as pushed:
                    active = np.flatnonzero(np.linalg.norm(pushed['external_force'][:,1],axis=1))
                    if not len(active):
                        raise AssertionError('Diagnostic ended before the push')
                    end = int(active[0])+1
                    for key in ('qpos','qvel','act','policy_action'):
                        np.testing.assert_array_equal(calm[key][:end], pushed[key][:end])
                    checks.append({'scenario':scenario['name'],'seed':seed,'prefix_bit_identical':True})
        (args.output/'prefix-check.json').write_text(json.dumps(checks,indent=2)+'\n')
        if args.collect:
            for name, seeds in (('train',range(10,50)),('validation',range(100,110))):
                out = ROOT/f'artifacts/imitation/fullbody-teacher-{name}'
                out.mkdir(parents=True, exist_ok=False)
                (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
                batch = []
                for seed in seeds:
                    result = record_episode(env, norm, teacher, 'teacher', seed, out/f'seed-{seed}',
                                            400, 0, False, cycle_frame=1)
                    batch.append(result)
                    (out/'metrics.json').write_text(json.dumps(batch,indent=2)+'\n')
                    print(json.dumps({'data':name,'seed':seed,'steps':result['steps']}),flush=True)
    finally:
        norm.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/fullbody/teacher-diagnostics-20261030')
    p.add_argument('--seeds',type=int,nargs='+',default=[100,101,102,103])
    p.add_argument('--collect',action='store_true')
    p.add_argument('--cycles',type=int,default=10)
    p.add_argument('--max-steps',type=int,default=600)
    p.add_argument('--scenarios',type=Path,default=ROOT/'configs/fullbody-diagnostics.json')
    p.add_argument('--only',nargs='+')
    main(p.parse_args())
