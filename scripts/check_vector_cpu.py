"""CPU regression, saved-GPU measurement parity and preservation-rollback checks."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from human_fly.biomechanics import critic_features,centroidal_reward
from human_fly.imitation import checkpoint_policy
from human_fly.behavior_anchor import load_behavior_anchor,actor_parameters
from human_fly.ppo import command_anchor_targets
from human_fly.vector_ppo import preservation
from human_fly.stage0 import load_components,sha256
from human_fly.measurements import AlignedBalanceSampler
from human_fly.warp_recovery import measured_world


def main():
    root=Path('artifacts/verification/vector-cpu-20261102');root.mkdir(parents=True,exist_ok=False)
    with (root/'tests.log').open('x') as log:subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    torch.set_num_threads(2)
    source=Path('artifacts/verification/warp-batch-sixteen-20261102')
    old=json.loads(Path('artifacts/verification/warp-batch-mechanics-v2-20261102/measurements.json').read_text())
    old={r['world']:r['measurement'] for r in old if r['batch']=='sixteen'}
    env,norm,_,_=load_components('zero',False,20,'full');base=env.unwrapped;sampler=AlignedBalanceSampler(base)
    try:
        with np.load(source/'traces.npz') as a:
            values={k:a[k][-1] for k in ('qpos','qvel','act','xpos','xipos','ximat','cvel','subtree_com','time')}
            start,end=a['contact_offsets'][-2:]
            sample={k:a['contact_'+k][start:end] for k in ('worldid','geom','position','world_force_torque','local_force_torque')}
            controls=a['applied_action'][-1];previous=a['applied_action'][-2]
        errors=[]
        for i in range(16):
            state=measured_world(base,sampler,values,i,sample)
            difference=float(np.max(np.abs(critic_features(state)-critic_features(old[i]))));assert difference<1e-5,difference
            r,_=centroidal_reward(state,controls[i],previous[i],.15,False)
            r_old,_=centroidal_reward(old[i],controls[i],previous[i],.15,False)
            assert abs(r-r_old)<1e-9;errors.append(difference)
            reset=measured_world(base,sampler,values,i,None)
            assert not reset['contact_solver']['available'] and np.isfinite(critic_features(reset)).all()
        selected=json.loads(Path('configs/retained-controller.json').read_text())
        assert sha256(Path(selected['checkpoint']))==selected['checkpoint_sha256']
        saved=torch.load(selected['checkpoint'],map_location='cpu',weights_only=True)
        actor=checkpoint_policy(saved,backend='compiled');params=actor_parameters(actor,'decoder')
        bx,by,_=load_behavior_anchor(Path(selected['behavior_anchor']['path']),3601,700);by=command_anchor_targets(by,actor.config['muscle_groups'])
        original=preservation(actor,bx,by);assert original['passed']
        optimizer=torch.optim.Adam(params,lr=1e-6)
        loss=(actor.latent_actions(bx[:16])-by[:16]-.01).square().mean();loss.backward();optimizer.step()
        before=copy.deepcopy(actor.decoder.state_dict());before_opt=copy.deepcopy(optimizer.state_dict())
        with torch.no_grad():actor.decoder.bias.add_(1.)
        rejected=preservation(actor,bx,by);assert not rejected['passed']
        actor.decoder.load_state_dict(before);optimizer.load_state_dict(before_opt)
        for k,v in before.items():assert torch.equal(actor.decoder.state_dict()[k],v)
        for k,state in before_opt['state'].items():
            for name,v in state.items():assert torch.equal(optimizer.state_dict()['state'][k][name],v)
        (root/'report.json').write_text(json.dumps({'passed':True,'saved_gpu_worlds_checked':16,
            'max_critic_feature_difference':max(errors),'native_reward_parity':True,'unsolved_reset_contacts_explicit':True,
            'initial_preservation':original,'deliberate_bad_update_rejected':rejected,
            'actor_and_optimizer_restore_exact':True},indent=2)+'\n')
        print('Vector CPU prerequisites passed',flush=True)
    finally:norm.close()


if __name__=='__main__':main()
