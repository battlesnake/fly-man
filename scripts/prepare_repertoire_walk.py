"""Build physical-state walking initialization data from saved teacher states."""
import copy
from datetime import datetime
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from scipy import sparse
import torch
from human_fly.connectome import PROCESSED
from human_fly.imitation import checkpoint_policy
from human_fly.repertoire import VERSION, SKILLS, physical_columns, physical_state, normalize, command, initialize
from human_fly.stage0 import load_components,sha256 as file_sha256
from human_fly.runtime import ZONE


def sha256(path):return file_sha256(Path(path))


def main():
    root=Path('artifacts/verification/repertoire-walk-v2-20261104');root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(411);started=time.monotonic()
    pin=json.loads(Path('configs/retained-controller.json').read_text());assert sha256(pin['checkpoint'])==pin['checkpoint_sha256']
    assert json.loads(Path('artifacts/verification/reference-free-inputs-v2-20261104/report.json').read_text())['passed']
    env,norm,_,_=load_components('zero',False,20,'full');base=env.unwrapped;env.reset(seed=411)
    columns=physical_columns();mean=norm.obs_rms.mean[columns].copy();var=norm.obs_rms.var[columns].copy()
    metadata={'version':VERSION,'created_at':datetime.now(ZONE).isoformat(),'parent':pin,
              'skills':list(SKILLS),'trained_skill':'walk_forward','velocity':[1.,0.],
              'normalizer_source_sha256':sha256('/home/mark/tmp/human-fly/sources/checkpoints/LocomotionFull/checkpoint/best_env.zip'),
              'normalizer_clip':float(norm.clip_obs),'normalizer_epsilon':float(norm.epsilon),
              'key_body_ids':list(map(int,base.key_body_ids)),'source_sha256':{p:sha256(p) for p in
              ('human_fly/repertoire.py','scripts/prepare_repertoire_walk.py','scripts/train_repertoire_walk.py','human_fly/graph_policy.py')},'splits':{}}
    try:
        for split,seeds in [('train',range(10,50)),('validation',range(100,110))]:
            inputs=[];actions=[];original=[];sources=[]
            for seed in seeds:
                path=Path(f'artifacts/imitation/fullbody-teacher-{split}/seed-{seed}/traces.npz')
                metric=json.loads((path.parent/'metrics.json').read_text())
                assert metric['mode']=='teacher' and not metric['kinematic_play']
                with np.load(path) as archive:
                    trace={k:archive[k] for k in ('integration_state','policy_action','policy_observation')}
                    assert len(trace['integration_state'])==len(trace['policy_action'])+1
                    for index in range(0,len(trace['policy_action']),4):
                        mujoco.mj_setState(base.model,base.data,trace['integration_state'][index],mujoco.mjtState.mjSTATE_INTEGRATION)
                        mujoco.mj_fwdPosition(base.model,base.data);mujoco.mj_fwdVelocity(base.model,base.data)
                        raw=physical_state(base.model,base.data,base.key_body_ids)
                        normalized=normalize(raw,mean,var,norm.clip_obs,norm.epsilon)
                        if seed in (10,100) and index in (0,100,200):
                            full,_=base._get_obs();np.testing.assert_array_equal(raw,full[columns])
                            np.testing.assert_array_equal(normalized,norm.normalize_obs(full)[columns])
                            old_time=base.data.time;base.data.time+=100
                            for name in ('qpos_ref','qpos_ref_future','xpos_ref'):
                                saved=getattr(base,name);setattr(base,name,np.full_like(saved,np.nan))
                                np.testing.assert_array_equal(raw,physical_state(base.model,base.data,base.key_body_ids));setattr(base,name,saved)
                            base.data.time=old_time
                        inputs.append(np.r_[normalized,command()]);actions.append(trace['policy_action'][index].copy());original.append(trace['policy_observation'][index].copy())
                    sources.append({'path':str(path),'sha256':sha256(path),'seed':seed})
            archive=root/(split+'.npz');np.savez_compressed(archive,x=np.asarray(inputs,np.float32),y=np.asarray(actions,np.float32),original=np.asarray(original,np.float32))
            metadata['splits'][split]={'rows':len(inputs),'path':str(archive),'sha256':sha256(archive),'sources':sources}
            print(json.dumps({'split':split,'rows':len(inputs)}),flush=True)
        np.savez(root/'normalization.npz',mean=mean,var=var)
    finally:norm.close()
    # Release the native model before constructing graph and optimizer states.
    del env,norm,base,inputs,actions,original
    parent_saved=torch.load(pin['checkpoint'],map_location='cpu',weights_only=True)
    parent=checkpoint_policy(parent_saved,backend='compiled')
    matrix=sparse.load_npz(PROCESSED/'incoming_l2.npz')
    actor=initialize(parent,matrix)
    initializer={'kind':'graph','config':actor.config,'state_dict':actor.state_dict(),'graph_sha256':parent_saved['graph_sha256'],
                 'algorithm':VERSION,'step':0,'parent_sha256':pin['checkpoint_sha256'],'skills':list(SKILLS)}
    torch.save(initializer,root/'initializer.pt')
    # Offline encoded sensory targets are generated only from the training split.
    with np.load(root/'train.npz') as data:
        with torch.no_grad():encoded=torch.tanh(parent.encoder(torch.from_numpy(data['original']))).numpy()
    np.save(root/'encoded-training-targets.npy',encoded)
    with np.load(root/'train.npz') as data:
        x=torch.from_numpy(data['x'][:32]);y=torch.from_numpy(data['y'][:32])
    from scripts.train_repertoire_walk import fit_step
    targets=torch.from_numpy(encoded[:32]);generator=torch.Generator().manual_seed(412)
    optimizer=torch.optim.Adam([p for p in actor.parameters() if p.requires_grad],lr=3e-5)
    initial=copy.deepcopy(actor.state_dict())
    for i in range(8):fit_step(actor,optimizer,generator,x,y,targets)
    midpoint={'state':copy.deepcopy(actor.state_dict()),'optimizer':copy.deepcopy(optimizer.state_dict()),'rng':generator.get_state().clone()}
    for i in range(4):fit_step(actor,optimizer,generator,x,y,targets)
    expected=copy.deepcopy(actor.state_dict());expected_opt=copy.deepcopy(optimizer.state_dict());expected_rng=generator.get_state().clone()
    actor.load_state_dict(midpoint['state']);optimizer.load_state_dict(midpoint['optimizer']);generator.set_state(midpoint['rng'])
    for i in range(4):fit_step(actor,optimizer,generator,x,y,targets)
    for k,v in expected.items():torch.testing.assert_close(v,actor.state_dict()[k],rtol=0,atol=0)
    for key,values in expected_opt['state'].items():
        for name,v in values.items():torch.testing.assert_close(v,optimizer.state_dict()['state'][key][name],rtol=0,atol=0)
    assert torch.equal(expected_rng,generator.get_state())
    assert not torch.equal(initial['encoder.weight'],actor.encoder.weight)
    with torch.no_grad():
        silence=actor(x,silence_readout=True);assert torch.equal(silence,silence[0].expand_as(silence))
        assert not torch.equal(actor(x),silence)
    metadata.update(passed=True,initializer_sha256=sha256(root/'initializer.pt'),normalizer_sha256=sha256(root/'normalization.npz'),
        optimizer_rng_continuation_exact=True,engineering_updates=12,physical_steps=0,
        elapsed_seconds=time.monotonic()-started,scope='Physical-input/data/optimizer qualification only; engineering weights discarded. No walking claim.')
    (root/'report.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps({k:v for k,v in metadata.items() if k not in ('parent','splits')}),flush=True)


if __name__=='__main__':main()
