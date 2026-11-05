"""Native qualification of the separate mechanical graph pass; no learned recovery."""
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
from human_fly.sensory import MECHANICAL_READOUT_VERSION
from human_fly.foot_feedback import fixed_projection
from human_fly.recovery import RecoveryEnv


def main():
    root=Path('artifacts/verification/mechanical-actor-20261104');root.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();torch.set_num_threads(2)
    assert json.loads(Path('artifacts/verification/mechanical-feedback-interface-20261104/report.json').read_text())['passed']
    projection_path=Path('artifacts/verification/dedicated-feedback-transmission-20261104/fixed-projection.npy')
    assert sha256(projection_path)=='7cd9eacd4318b2c673b67cde79166747c6386a8d2a39d6a748f5d085b425a8b2'
    np.testing.assert_array_equal(fixed_projection(),np.load(projection_path))
    source=root/'source';source.mkdir()
    for path in [*Path('human_fly').glob('*.py'),Path(__file__),Path('ops/mechanical-feedback-actor-20261104.md')]:shutil.copy2(path,source/path.name)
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
        policy=make_policy('graph',{**old.config,'balance_feature_version':MECHANICAL_READOUT_VERSION,'observation_dim':3645,'mechanical_projection':fixed_projection().tolist(),
            'coordination_basis':basis.tolist(),'input_nodes':old.input_nodes.numpy(),'output_nodes':old.output_nodes.numpy()},backend='compiled')
        result=policy.load_state_dict(old.state_dict(),strict=False)
        assert set(result.missing_keys)=={'coordinate_decoder.weight','coordination_basis','mechanical_projection'} and not result.unexpected_keys
        assert torch.count_nonzero(policy.coordinate_decoder.weight)==0
        for k,v in old.state_dict().items():assert torch.equal(v,policy.state_dict()[k]),k
        count=sum(p.numel() for p in actor_parameters(policy,'coordinate_decoder'));assert count==4096
        initializer=root/'initializer.pt'
        torch.save({'kind':'graph','config':policy.config,'state_dict':policy.state_dict(),'graph_sha256':saved['graph_sha256'],
            'step':saved['step'],'algorithm':'zero-mechanical-coordinate-initializer','parent_checkpoint':str(parent),
            'parent_sha256':sha256(parent),'basis_source_sha256':sha256(basis_path),'scope':'Native engineering only; no recovery improvement.'},initializer)
        pin0=json.loads(Path('configs/retained-controller.json').read_text())
        x,_,_=load_behavior_anchor(Path(pin0['behavior_anchor']['path']),3601,700)
        generator=torch.Generator().manual_seed(3711);base_x=torch.cat([x,torch.rand(len(x),1,generator=generator)],1)
        x=torch.cat([base_x,torch.randn(len(x),43,generator=generator).clamp(-5,5)],1)
        with torch.no_grad():
            for n in (1,2,3,4,16,64,128,512):torch.testing.assert_close(policy(x[:n]),old(base_x[:n]),rtol=0,atol=0)
            policy.coordinate_decoder.weight.normal_(0,.002,generator=generator);x[:,3601]=0.;base_x[:,3601]=0.
            assert not torch.equal(policy(x[:16]),old(base_x[:16]))
            torch.testing.assert_close(policy(x[:16],True),old(base_x[:16],True),rtol=0,atol=0)
        manifest={**source_manifest('full'),'parent':pin,'initializer':str(initializer),'initializer_sha256':sha256(initializer),
            'basis_source':str(basis_path),'basis_source_sha256':sha256(basis_path),'basis_columns':8,'basis_renormalized':False,
            'basis_rank':8,'projected_std_range':[(.02*basis.norm(dim=1)).min().item(),(.02*basis.norm(dim=1)).max().item()],
            'actor_version':MECHANICAL_READOUT_VERSION,'mechanical_feature_count':43,
            'projection_sha256':sha256(Path('artifacts/verification/dedicated-feedback-transmission-20261104/fixed-projection.npy')),'trainable_parameters':count,'native_only':True}
        (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        del old,policy,saved,x,base_x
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
                    for key in ('qpos','qvel','act','policy_action','state_time','external_wrench','impact_gate'):
                        np.testing.assert_array_equal(a[key],b[key],err_msg=f'{scenario} {seed} {key}')
                    np.testing.assert_array_equal(a['policy_observation'],b['policy_observation'][:,:3602])
                    np.testing.assert_array_equal(b['policy_observation'][:,3602:],b['mechanical_feedback'])
                    assert b['mechanical_feedback'].shape==(len(b['policy_action']),43)
                    native=RecoveryEnv(forces,horizon=16.,biomechanical=True,actor_balance_version=MECHANICAL_READOUT_VERSION)
                    try:
                        obs=native.reset(seed)
                        for i in range(10):
                            np.testing.assert_array_equal(obs,b['policy_observation'][i])
                            obs,_,ended,truncated,_=native.step(b['policy_action'][i])
                            assert not ended and not truncated
                    finally:native.close()
                    comparisons.append({'scenario':scenario,'seed':seed,'decisions':len(b['policy_action']),'exact':True,'native_recorder_first_ten_observations_exact':True})
                print(json.dumps(comparisons[-1]),flush=True)
        finally:norm.close()
        report={'passed':True,**manifest,'parent_sha256':sha256(parent),'comparisons':comparisons,
            'zero_conversion_actions_exact':True,'graph_silencing_removes_corrections':True,'learning_interfaces_qualified':False,'elapsed_seconds':time.monotonic()-started}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    except BaseException as error:
        (root/'failure.json').write_text(json.dumps({'error':repr(error)},indent=2)+'\n');raise


if __name__=='__main__':main()
