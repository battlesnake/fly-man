"""Training-start reset bank and CPU batch-interface audit; no GPU allocation."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.stage0 import load_components,source_manifest,sha256
from human_fly.warp_bridge import FIELDS,observation,mirror
from human_fly.observations import CycleFrame
from human_fly.warp_batch import world_arrays,scenario,HostBatch
from scripts.mjwarp_tools import load_warp,put_pinned_model,array_bytes


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed-start',type=int,default=660);parser.add_argument('--count',type=int,default=20)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    assert args.count>=20 and not set(range(args.seed_start,args.seed_start+args.count))&set(range(1000,1020))
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    assert sha256(Path(selected['checkpoint']))==selected['checkpoint_sha256']
    wp,mjw,versions=load_warp('cpu')
    env,norm,_,config=load_components('zero',False,20,'full');base=env.unwrapped
    actor=Student(Path(selected['checkpoint']),backend='compiled');frame=CycleFrame(base,1)
    templates={};records=[];initial=[];native_actions=[]
    wm,conversion=put_pinned_model(base.model,mjw,wp)
    try:
        # Sixteen independent starts plus four new starts reserved for reset tests.
        for index,seed in enumerate(range(args.seed_start,args.seed_start+args.count)):
            env.reset(seed=seed);record={'seed':seed,'initial_reference_time':float(base.init_time),
                'trajectory_index':int(base.current_traj_index),'disturbance':scenario(index)}
            _,native_obs=observation(base,norm,frame);native_actions.append(actor.predict(native_obs)[0])
            wd=mjw.put_data(base.model,base.data,nworld=1,nconmax=128,njmax=512)
            for name,value in world_arrays(wd,wp):templates.setdefault(name,[]).append(value.numpy()[0].copy())
            mirror(base,wd);_,obs=observation(base,norm,frame);initial.append(obs);records.append(record)
        templates={key:np.asarray(values) for key,values in templates.items()}
        np.savez_compressed(args.output/'reset-bank.npz',**templates)
        np.savez_compressed(args.output/'initial-observations.npz',normalized=initial,native_actions=native_actions)
        checks=[]
        for n in (4,16):
            values={key:templates[key][:n] for key in FIELDS}
            batch=HostBatch(base,norm,records[:n]);raw,obs=batch.observations(values)
            np.testing.assert_array_equal(obs,np.asarray(initial[:n]))
            batched=actor.predict(obs)[0];singles=np.asarray([actor.predict(x)[0] for x in obs])
            difference=float(np.max(np.abs(batched-singles)));assert difference<1e-5
            native_difference=float(np.max(np.abs(batched-np.asarray(native_actions[:n]))));assert native_difference<.001
            forces,points,wrenches=batch.forces(values)
            np.testing.assert_array_equal(forces,0.)
            # Independent reset bookkeeping and force RNG, before a physical reset.
            batch.tick();old_steps=batch.steps.copy();old_elapsed=batch.elapsed.copy()
            batch.reset(0,records[16]);assert batch.steps[0]==0 and batch.episodes[0]==1
            np.testing.assert_array_equal(batch.steps[1:],old_steps[1:]);np.testing.assert_array_equal(batch.elapsed[1:],old_elapsed[1:])
            sized=mjw.put_data(base.model,base.data,nworld=n,nconmax=128,njmax=512)
            model_data=array_bytes(wm,wp)+array_bytes(sized,wp)
            assert model_data<100_000_000
            checks.append({'worlds':n,'observations_exact':True,'action_batch_max_difference':difference,
                'native_initial_action_max_difference':native_difference,'model_data_bytes':model_data})
        report={**source_manifest('full'),'passed':True,'config':config,'versions_warp':versions,
            'conversion':conversion,'checkpoint':selected['checkpoint'],'checkpoint_sha256':selected['checkpoint_sha256'],
            'records':records,'fields':list(templates),'bank_sha256':sha256(args.output/'reset-bank.npz'),
            'bank_uncompressed_bytes':sum(x.nbytes for x in templates.values()),'checks':checks,
            'scope':'CPU reset templates and batch interface checks only. Real GPU reset/step isolation remains to verify.'}
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        for name in (__file__,'human_fly/warp_batch.py','human_fly/warp_bridge.py','ops/mjwarp-daytime-20261102.md'):
            shutil.copy2(name,args.output/Path(name).name)
        print(json.dumps({k:report[k] for k in ('passed','bank_uncompressed_bytes','checks')}),flush=True)
    finally:norm.close()


if __name__=='__main__':main()
