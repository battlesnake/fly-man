"""Admit independently verified teaching winners and preserve training-only priors."""
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from human_fly.behavior_anchor import load_behavior_anchor
from human_fly.imitation import Student
from human_fly.stage0 import sha256
from human_fly.local_plan import PlannedStudent
from scripts.local_recovery_search import inputs

OUTPUT=Path('artifacts/imitation/planner-corrections-20261103-data')


def main():
    root=OUTPUT;root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    search=Path('artifacts/teaching/local-search-20261103')
    reviewed=json.loads((search/'review-complete.json').read_text());assert reviewed['completed']
    student,basis,pin=inputs()
    winners=[r for r in reviewed['rows'] if r['branch']=='searched' and r['useful_recovery_example']]
    controls={r['case']:r for r in reviewed['rows'] if r['branch']=='unchanged'}
    nonzero=[r for r in winners if r['offset_max']>0.]
    improved=[r for r in winners if not controls[r['case']]['useful_recovery_example']]
    gates={'two_nonzero_plans':len(nonzero)>=2,'two_distinct_starts':len({r['seed'] for r in nonzero})>=2,
        'two_improved_cases':len(improved)>=2,'both_force_signs':{r['sign'] for r in winners}=={-1,1}}
    admission={'passed':all(gates.values()),'gates':gates,'qualified_winner_cases':[r['case'] for r in winners],
        'improved_cases':[r['case'] for r in improved],
        'scope':'Teaching data admission only; no motor learning or generalization claim.'}
    (root/'admission.json').write_text(json.dumps(admission,indent=2)+'\n')
    if not admission['passed']:print(json.dumps(admission),flush=True);return
    sources={str(search/'review-complete.json'):sha256(search/'review-complete.json')};families={}
    for family in ('intervention','coast'):families[family]={'observations':[],'commands':[],'case':[]}
    for row in winners:
        path=Path(row['path']);m=json.loads((path/'metrics.json').read_text())
        assert row['commands_reproduced_exactly'] and row['recorded_score_exact']
        assert row['trace_sha256']==sha256(path/'traces.npz') and m['seed'] in (761,762)
        assert m['physical_fall'] is None and m['invalid_transition'] is None and m['steps']==800
        plan=np.asarray(m['planner_teaching']['plan']);clone=PlannedStudent(student,plan,basis)
        with np.load(path/'traces.npz') as trace,np.load(path/'teaching-commands.npz') as commands:
            obs=trace['policy_observation'].copy();actions=trace['policy_action'].copy();times=trace['observation_time'].copy()
            raw=commands['raw'].copy();mean=commands['mean'].copy();offset=commands['offset'].copy()
        assert obs.shape==(800,3602) and raw.shape==(800,138)
        np.testing.assert_array_equal(raw,mean+offset)
        np.testing.assert_array_equal(offset[180:],np.zeros_like(offset[180:]))
        bounded=np.clip(raw,-1.,1.)
        np.testing.assert_array_equal(student.policy.expand_actions(torch.from_numpy(bounded)).numpy(),actions)
        for observation,expected in zip(obs,actions):np.testing.assert_array_equal(clone.predict(observation)[0],expected)
        for family,mask in (('intervention',(times>=1.4-1e-9)&(times<3.6-1e-9)),('coast',(times>=3.6-1e-9)&(times<16.-1e-9))):
            assert int(mask.sum())==(110 if family=='intervention' else 620)
            families[family]['observations'].append(obs[mask]);families[family]['commands'].append(bounded[mask])
            families[family]['case'].append(np.full(mask.sum(),row['case'],dtype=np.int64))
        for name in ('traces.npz','teaching-commands.npz','metrics.json','teaching-review.json'):sources[str(path/name)]=sha256(path/name)
    arrays={family+'_'+key:np.concatenate(parts) for family,columns in families.items() for key,parts in columns.items()}
    parent=json.loads(Path('configs/retained-controller.json').read_text())
    anchor=Path(parent['behavior_anchor']['path']);assert sha256(anchor)==parent['behavior_anchor']['sha256']
    bx,_,_=load_behavior_anchor(anchor,3601,700);calm=np.concatenate([bx.numpy(),np.zeros((len(bx),1),dtype=np.float32)],axis=1)
    assert len(calm)==3606;sources[str(anchor)]=sha256(anchor)
    old=Path('artifacts/imitation/impact-corrections-v2-20261102-data/dataset.npz')
    metadata=json.loads(old.with_name('manifest.json').read_text());assert sha256(old)==metadata['dataset_sha256']
    with np.load(old) as archive:
        prior=np.concatenate([np.concatenate([archive[family+'_observations'][:,:3601],archive[family+'_impact_gate'].astype(np.float32)[:,None]],axis=1)
            for family in ('train_correction','train_impulse')])
    assert prior.shape==(1126,3602);sources[str(old)]=sha256(old)
    with torch.no_grad():
        for family,x in (('calm',calm),('prior',prior)):
            arrays[family+'_observations']=x
            arrays[family+'_commands']=torch.cat([student.policy.latent_actions(torch.from_numpy(x[i:i+64])) for i in range(0,len(x),64)]).numpy()
            arrays[family+'_case']=np.full(len(x),-1,dtype=np.int64)
    for family in ('intervention','coast','calm','prior'):
        assert arrays[family+'_observations'].dtype==arrays[family+'_commands'].dtype==np.float32
        assert np.isfinite(arrays[family+'_observations']).all() and np.isfinite(arrays[family+'_commands']).all()
    dataset=root/'dataset.npz';np.savez_compressed(dataset,**arrays)
    manifest={'passed':True,'admission':admission,'counts':{family:len(arrays[family+'_commands']) for family in ('intervention','coast','calm','prior')},
        'dataset_sha256':sha256(dataset),'sources':sources,'initializer_parent':pin,
        'spec_sha256':sha256(Path('ops/planner-distillation-20261103.md')),
        'scope':'Offline planner teaching labels plus frozen-controller preservation on training observations only. No future plan or force enters actor observations.'}
    source=root/'source';source.mkdir()
    for path in (Path(__file__),Path('human_fly/local_plan.py'),Path('ops/planner-distillation-20261103.md')):shutil.copy2(path,source/path.name)
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest['counts']),flush=True)


if __name__=='__main__':main()
