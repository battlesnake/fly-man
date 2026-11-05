"""Verify that longer diagnostics reproduce the shorter run's complete prefix."""
import argparse
import json
from pathlib import Path
import numpy as np
from human_fly.stage0 import sha256


def main(args):
    checks=[]
    for path in sorted(args.long.glob('*/seed-*/traces.npz')):
        short=args.short/path.relative_to(args.long)
        counts={}
        with np.load(path) as longer,np.load(short) as earlier:
            for key in ('state_time','qpos','qvel','act','policy_action','applied_action',
                        'policy_observation','reference_target','external_force','external_wrench'):
                x,y=longer[key],earlier[key]
                assert len(x)>=len(y),(str(path),key,len(x),len(y))
                np.testing.assert_array_equal(x[:len(y)],y,err_msg=f'{path}: {key}')
                counts[key]=len(y)
        checks.append({'long':str(path),'short':str(short),
                       'long_sha256':sha256(path),'short_sha256':sha256(short),
                       'prefix_bit_identical':True,'verified_rows':counts})
    if not checks:
        raise ValueError('No continuation traces')
    output=args.long/'continuation-prefix-check.json'
    with output.open('x') as stream:
        json.dump({'episodes':len(checks),'checks':checks},stream,indent=2)
        stream.write('\n')
    print(json.dumps({'output':str(output),'episodes':len(checks),'bit_identical':True}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--short',type=Path,required=True)
    p.add_argument('--long',type=Path,required=True)
    main(p.parse_args())
