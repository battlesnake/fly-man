"""Curate force-cued observations from immutable, qualified training recordings."""
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from human_fly.biomechanics import critic_features
from human_fly.impact import ImpactTrace,IMPACT_CUE_VERSION
from human_fly.ppo import command_anchor_targets
from human_fly.sensory import BALANCE_ACTOR_VERSION,IMPACT_ACTOR_VERSION
from human_fly.stage0 import sha256

OUTPUT=Path('artifacts/imitation/impact-corrections-v2-20261102-data')
SOURCES={
    'correction':Path('artifacts/fullbody/early-correction-20261102/qualified/manifest.json'),
    'impulse':Path('artifacts/fullbody/impulse-teacher-20261101/qualified/manifest.json')}


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True,exist_ok=False)
    groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    parts={};ledger=[]
    for family,manifest in SOURCES.items():
        for entry in json.loads(manifest.read_text())['episodes']:
            if family=='impulse' and entry['scenario']=='calm':continue
            folder=Path(entry['path']);meta=json.loads((folder/'metrics.json').read_text())
            assert sha256(folder/'traces.npz')==entry['sha256']
            source=Path(meta['source_episode']);metrics=json.loads((source/'metrics.json').read_text())
            assert sha256(source/'traces.npz')==meta['source_trace_sha256' if family=='correction' else 'source_sha256']
            assert metrics['aligned_measurement_version']=='aligned-centroidal-v1'
            assert metrics['physical_fall'] is None and metrics['invalid_transition'] is None
            assert metrics['simulation_seconds']>=16.-1e-8
            seed=entry['seed']
            if family=='correction':
                assert seed in (640,641,643)
                assert metrics['actor_balance_feature_version']==BALANCE_ACTOR_VERSION
                assert metrics['correction']['physical_qualification'] and metrics['correction']['useful_correction']
                assert sha256(source/'teacher-queries.npz')==metrics['correction']['query_sha256']
                split='validation' if seed==643 else 'train'
            else:
                assert seed in (440,441,442,443) and metrics['qualification']['qualified']
                split='train' if seed in (440,441) else 'validation'
            rows=json.loads((source/'telemetry.json').read_text())
            with np.load(source/'traces.npz') as raw,np.load(folder/'traces.npz') as qualified:
                # NPZ indexing decompresses the complete requested array. Cache
                # once per episode, never inside the per-frame cue recursion.
                raw={k:raw[k] for k in ('policy_action','policy_observation','observation_time','state_time','external_wrench')}
                n=len(raw['policy_action']);assert n==800
                np.testing.assert_array_equal(qualified['policy_observation'],raw['policy_observation'])
                times=raw['observation_time'];np.testing.assert_allclose(times,raw['state_time'][:-1],atol=1e-10,rtol=0)
                if family=='correction':
                    y=qualified['expert_action'].astype(np.float32)
                    with np.load(source/'teacher-queries.npz') as queries:
                        np.testing.assert_array_equal(y,queries['expert_action'][:n].astype(np.float32))
                        np.testing.assert_allclose(times,queries['query_times'][:n],atol=1e-10,rtol=0)
                    window=qualified['correction_window'].copy()
                    expected=(times>=1.3-1e-9)&(times<=metrics['correction']['takeover_time']+2.+1e-9)
                    np.testing.assert_array_equal(window,expected)
                else:
                    y=raw['policy_action'].astype(np.float32)
                    np.testing.assert_array_equal(y,qualified['policy_action'])
                    window=(times>=1.3-1e-9)&(times<=3.4+1e-9)
                cue=ImpactTrace();gates=[];features=[]
                for i in range(n):
                    assert abs(rows[i]['time']-times[i])<1e-10
                    b=critic_features(rows[i]['aligned_balance'])
                    if family=='correction':np.testing.assert_array_equal(b,raw['policy_observation'][i,3601:])
                    gates.append(cue.value);features.append(b*np.float32(cue.value))
                    dt=raw['state_time'][i+1]-raw['state_time'][i]
                    assert abs(dt-.02)<1e-10
                    cue.advance(raw['external_wrench'][i,:,:3],.02)
                gates=np.asarray(gates);mask=window&(gates>0)
                first=np.flatnonzero(gates>0)[0]
                assert abs(times[first]-1.42)<1e-9
                x=np.concatenate([raw['policy_observation'][:,:3601],np.asarray(features)],axis=1).astype(np.float32)
                target=command_anchor_targets(torch.from_numpy(y),groups).numpy()
                assert np.isfinite(x).all() and np.isfinite(target).all() and mask.sum()>0
                key=f'{split}_{family}';index=len(ledger)
                parts.setdefault(key,[]).append((x[mask],target[mask],np.full(mask.sum(),index),np.flatnonzero(mask),gates[mask]))
                ledger.append({**entry,'family':family,'split':split,'selected_rows':int(mask.sum()),
                    'source_episode':str(source),'source_trace_sha256':sha256(source/'traces.npz'),
                    'source_metrics_sha256':sha256(source/'metrics.json'),'source_telemetry_sha256':sha256(source/'telemetry.json')})
                print(json.dumps({'family':family,'seed':seed,'scenario':entry['scenario'],'split':split,'rows':int(mask.sum())}),flush=True)
    assert len(ledger)==19
    assert {r['seed'] for r in ledger if r['split']=='train'}=={440,441,640,641}
    assert {r['seed'] for r in ledger if r['split']=='validation'}=={442,443,643}
    assert set(parts)=={'train_correction','train_impulse','validation_correction','validation_impulse'}
    arrays={}
    for key,values in parts.items():
        for i,name in enumerate(('observations','commands','episode_index','frame_index','impact_gate')):
            arrays[f'{key}_{name}']=np.concatenate([row[i] for row in values])
    counts={key:len(arrays[f'{key}_observations']) for key in parts}
    assert sum(v for k,v in counts.items() if k.startswith('train_'))>=400
    archive=OUTPUT/'dataset.npz';np.savez_compressed(archive,**arrays)
    report={'passed':True,'episodes':ledger,'counts':counts,'dataset':str(archive),'dataset_sha256':sha256(archive),
        'source_manifests':{str(p):sha256(p) for p in SOURCES.values()},'actor_version':IMPACT_ACTOR_VERSION,
        'external_force_cue_version':IMPACT_CUE_VERSION,
        'scope':'Qualified teacher labels, causal actual-load inputs, training-only disjoint splits. No newly learned recovery.'}
    (OUTPUT/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.copy2(__file__,OUTPUT/Path(__file__).name)
    shutil.copy2('ops/impact-supervised-20261102.md',OUTPUT/'specification.md')
    print(json.dumps({k:v for k,v in report.items() if k!='episodes'}),flush=True)


if __name__=='__main__':main()
