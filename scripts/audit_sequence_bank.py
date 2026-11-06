"""Validate completed pilot shards without new model inference or simulation."""
import argparse
import json
from pathlib import Path

import numpy as np

from human_fly.sequence_bank import (STRATA, HORIZON, FALL_TAIL, PILOT_EPISODES,
    case_spec, force_schedule, digest, write_json)
from scripts.collect_sequence_bank import ROOT, verified_episodes, summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--if-complete',action='store_true')
    args=parser.parse_args()
    output=args.root/'pilot-data-audit.json'
    if output.exists():
        raise ValueError('Completed audit exists; inspect it rather than repeating')
    pilot_path=args.root/'pilot.json'
    pilot=json.loads(pilot_path.read_text())
    if args.if_complete and not pilot['complete']:
        print(json.dumps(dict(audit_deferred=True, reason='Pilot segment has not completed all declared episodes')))
        return
    assert pilot['complete'] and pilot['declared_episodes']==PILOT_EPISODES
    # Import the established physical command schema; no actor or teacher call.
    from human_fly.mocap_learning import rate_command
    command=rate_command('walk_forward',(1.,0.),1.)
    manifest=json.loads((args.root/'manifest.json').read_text())
    for source,expected in manifest['source_sha256'].items():
        assert digest(source)==expected,source
    records=verified_episodes(args.root)
    assert set(records)==set(range(PILOT_EPISODES))
    report=dict(passed=False,new_physical_decisions=0,model_inferences=0,
                optimizer_updates=0,checked_rows=0,checked_episodes=0,
                original_pilot_sha256=digest(pilot_path),manifest_sha256=digest(args.root/'manifest.json'))
    try:
        for episode,row in sorted(records.items()):
            spec=case_spec(episode)
            assert row['spec']==spec and 10<=row['source']['seed']<40
            folder=args.root/'episodes'/f'{episode:05d}'
            with np.load(folder/'sequence.npz') as arrays:
                n=len(arrays['raw_x'])
                assert arrays['raw_x'].shape==(n,2304)
                assert arrays['teacher_group'].shape==arrays['executed_group'].shape==arrays['control_group'].shape==(n,138)
                assert arrays['qpos'].shape==(n+1,86) and len(arrays['model_markers'])==n+1
                for name in arrays.files:
                    if arrays[name].dtype.kind in 'fc':assert np.isfinite(arrays[name]).all(),(episode,name)
                np.testing.assert_array_equal(arrays['raw_x'][:,-15:],np.broadcast_to(command,(n,15)))
                np.testing.assert_array_equal(arrays['teacher_group'],arrays['executed_group'])
                assert np.abs(arrays['executed_group']).max()<=1.
                expected_control=1/(1+np.exp(-5*(arrays['executed_group']-.5)))
                np.testing.assert_allclose(arrays['control_group'],expected_control,rtol=1e-6,atol=1e-8)
                np.testing.assert_allclose(arrays['time'],np.arange(n+1)*.02,rtol=0,atol=1e-8)
                np.testing.assert_allclose(arrays['force_time'],arrays['time'][:-1],rtol=0,atol=1e-8)
                np.testing.assert_allclose(arrays['foot_load_time'],arrays['time'][1:]-.002,rtol=0,atol=1e-8)
                assert (arrays['foot_load']>=0).all()
                expected_force,_=force_schedule(spec)
                expected_force=expected_force[:n].copy()
                if row['first_failure_time'] is not None:
                    first=round(row['first_failure_time']/.02)
                    expected_force[first:]=0
                    if row['invalid'] is None:
                        assert n>=first+FALL_TAIL,(episode,n,first)
                np.testing.assert_array_equal(arrays['force'],expected_force)
                np.testing.assert_allclose(arrays['force'].sum(0)*.02,row['applied_impulse_Ns'],atol=1e-12)
                markers=arrays['model_markers'];within=arrays['time']<=5.+1e-8
                delta=markers[within][-1,0]-markers[0,0]
                minimum=markers[within,0,2].min()
                np.testing.assert_allclose(arrays['raw_x'][:,0],markers[:-1,0,2],rtol=1e-6,atol=1e-6)
                admitted=bool(row['invalid'] is None and row['teacher_chart_error'] is None
                    and row['first_failure_time'] is None and n==HORIZON and not arrays['held'].any()
                    and minimum>=.65 and delta[0]>=3.5 and abs(delta[1])<=.75)
                assert row['admitted']==admitted
                np.testing.assert_array_equal(arrays['fit_mask'],np.full(n,admitted,dtype=bool))
                assert row['admitted_rows']==int(arrays['fit_mask'].sum())
                assert row['actor_calls']==row['optimizer_updates']==row['root_assistance']==row['step_pose_writes']==0
                report['checked_rows']+=n;report['checked_episodes']+=1
        summary=summarize(records,PILOT_EPISODES)
        for key in ('strata','admitted_rows','physical_decisions','numerical_invalids','teacher_chart_errors'):
            assert summary[key]==pilot[key],key
        report.update(passed=True,strata=summary['strata'],admitted_rows=summary['admitted_rows'])
        write_json(output,report)
        # Add admission only after both physical competence and saved-data checks.
        pilot['saved_data_audit_sha256']=digest(output)
        pilot['collection_admitted']=bool(pilot['physical_competence_pass'])
        write_json(pilot_path,pilot)
    except BaseException as error:
        report['error']=repr(error);write_json(output,report);raise
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
