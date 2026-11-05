"""Native qualification of a zero graph-coordinate actor; no learning/selection."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from human_fly.behavior_anchor import actor_parameters,load_behavior_anchor
from human_fly.imitation import Student,checkpoint_policy,make_policy
from human_fly.stage0 import load_components,record_episode,source_manifest,sha256
from human_fly.sensory import COORDINATE_READOUT_VERSION


def main():
    root=Path('artifacts/verification/coordinate-actor-20261104');root.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();torch.set_num_threads(2)
    source=root/'source';source.mkdir()
    for path in [*Path('human_fly').glob('*.py'),Path(__file__),Path('ops/coordinate-recovery-learning-20261104.md')]:shutil.copy2(path,source/path.name)
    try:
        with (root/'tests.log').open('x') as log:
            subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
        pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text());parent=Path(pin['checkpoint'])
        assert sha256(parent)==pin['checkpoint_sha256']
        basis_path=Path('artifacts/verification/command-exploration-20261102/covariance.pt')
        assert sha256(basis_path)=='cb688218b04dd8fc2c0248771ff7e8ac1e0d42ad8e7d279b3c9bbcd46cf2a8e8'
        basis=torch.load(basis_path,map_location='cpu',weights_only=True)['basis'][:,:8].contiguous()
        assert basis.shape==(138,8) and torch.linalg.matrix_rank(basis).item()==8
        saved=torch.load(parent,map_location='cpu',weights_only=True);old=checkpoint_policy(saved,backend='compiled')
        policy=make_policy('graph',{**old.config,'balance_feature_version':COORDINATE_READOUT_VERSION,
            'coordination_basis':basis.tolist(),'input_nodes':old.input_nodes.numpy(),'output_nodes':old.output_nodes.numpy()},backend='compiled')
        result=policy.load_state_dict(old.state_dict(),strict=False)
        assert set(result.missing_keys)=={'coordinate_decoder.weight','coordination_basis'} and not result.unexpected_keys
        assert torch.count_nonzero(policy.coordinate_decoder.weight)==0
        for k,v in old.state_dict().items():assert torch.equal(v,policy.state_dict()[k]),k
        count=sum(p.numel() for p in actor_parameters(policy,'coordinate_decoder'));assert count==4096
        initializer=root/'initializer.pt'
        torch.save({'kind':'graph','config':policy.config,'state_dict':policy.state_dict(),'graph_sha256':saved['graph_sha256'],
            'step':saved['step'],'algorithm':'zero-coordinate-readout-initializer','parent_checkpoint':str(parent),
            'parent_sha256':sha256(parent),'basis_source_sha256':sha256(basis_path),'scope':'Native engineering only; no recovery improvement.'},initializer)
        pin0=json.loads(Path('configs/retained-controller.json').read_text())
        x,_,_=load_behavior_anchor(Path(pin0['behavior_anchor']['path']),3601,700)
        generator=torch.Generator().manual_seed(3711);x=torch.cat([x,torch.rand(len(x),1,generator=generator)],1)
        with torch.no_grad():
            for n in (1,2,3,4,16,64,128,512):torch.testing.assert_close(policy(x[:n]),old(x[:n]),rtol=0,atol=0)
            policy.coordinate_decoder.weight.normal_(0,.002,generator=generator);x[:,-1]=0.
            assert not torch.equal(policy(x[:16]),old(x[:16]))
            torch.testing.assert_close(policy(x[:16],True),old(x[:16],True),rtol=0,atol=0)
        manifest={**source_manifest('full'),'parent':pin,'initializer':str(initializer),'initializer_sha256':sha256(initializer),
            'basis_source':str(basis_path),'basis_source_sha256':sha256(basis_path),'basis_columns':8,'basis_renormalized':False,
            'basis_rank':8,'projected_std_range':[(.02*basis.norm(dim=1)).min().item(),(.02*basis.norm(dim=1)).max().item()],
            'actor_version':COORDINATE_READOUT_VERSION,'trainable_parameters':count,'native_only':True}
        (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        del old,policy,saved,x
        student=Student(initializer,backend='compiled')
        env,norm,_,configuration=load_components('zero',False,20,'full');comparisons=[]
        reference=Path('artifacts/verification/stability-actor-20261103/parent')
        try:
            for scenario,seed in [('calm',780),('calm',781),('jab',790),('back',791)]:
                folder=root/'zero'/scenario;folder.mkdir(parents=True,exist_ok=True)
                ref_manifest=json.loads((reference/scenario/'manifest.json').read_text())
                assert ref_manifest['checkpoint_sha256']==pin['checkpoint_sha256']
                for key in ('files','msgym_commit','body_commit','versions'):assert ref_manifest[key]==manifest[key],key
                assert ref_manifest['config']==configuration
                forces=ref_manifest['disturbances']
                (folder/'manifest.json').write_text(json.dumps({**manifest,'config':configuration,'disturbances':forces},indent=2)+'\n')
                m=record_episode(env,norm,student,'student',seed,folder/f'seed-{seed}',800,0,False,
                    cycle_frame=1,disturbance_config=forces,continue_after_failure=True,aligned_balance=True)
                assert m['invalid_transition'] is None
                with np.load(reference/scenario/f'seed-{seed}/traces.npz') as a,np.load(folder/f'seed-{seed}/traces.npz') as b:
                    for key in ('qpos','qvel','act','policy_action','state_time','external_wrench','impact_gate','policy_observation'):
                        np.testing.assert_array_equal(a[key],b[key],err_msg=f'{scenario} {seed} {key}')
                    comparisons.append({'scenario':scenario,'seed':seed,'decisions':len(b['policy_action']),'exact':True})
                print(json.dumps(comparisons[-1]),flush=True)
        finally:norm.close()
        report={'passed':True,**manifest,'parent_sha256':sha256(parent),'comparisons':comparisons,
            'zero_conversion_actions_exact':True,'graph_silencing_removes_corrections':True,'elapsed_seconds':time.monotonic()-started}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    except BaseException as error:
        (root/'failure.json').write_text(json.dumps({'error':repr(error)},indent=2)+'\n');raise


if __name__=='__main__':main()
