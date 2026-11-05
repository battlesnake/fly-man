"""Qualify actual-force sensory inputs on paced GPU worlds before learning."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mujoco
from human_fly.imitation import checkpoint_policy
from human_fly.measurements import AlignedBalanceSampler
from human_fly.sensory import IMPACT_ACTOR_VERSION,IMPACT_READOUT_VERSION,actor_feature_size,append_balance_observation
from human_fly.stage0 import sha256
from human_fly.warp_recovery import WarpRecovery


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--readout',action='store_true')
    args=parser.parse_args()
    version=IMPACT_READOUT_VERSION if args.readout else IMPACT_ACTOR_VERSION
    extra=actor_feature_size(version);scope='impact_decoder' if args.readout else 'balance_encoder'
    root=Path('artifacts/verification/impact-readout-gpu-20261102' if args.readout else 'artifacts/verification/impact-gpu-v2-20261102')
    root.mkdir(parents=True,exist_ok=False)
    import subprocess,sys
    with (root/'tests.log').open('x') as log:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    cpu_path=Path('artifacts/verification/impact-readout-actor-20261102/report.json' if args.readout else 'artifacts/verification/impact-actor-20261102/report.json')
    cpu=json.loads(cpu_path.read_text());assert cpu['passed']
    initializer=Path(cpu['initializer']);assert sha256(initializer)==cpu['initializer_sha256']
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    assert sha256(Path(selected['checkpoint']))==selected['checkpoint_sha256']==cpu['parent_sha256']
    torch.set_num_threads(2)
    actor=checkpoint_policy(torch.load(initializer,map_location='cpu',weights_only=True),backend='compiled')
    parent=checkpoint_policy(torch.load(selected['checkpoint'],map_location='cpu',weights_only=True),backend='compiled')
    from human_fly.behavior_anchor import load_behavior_anchor
    anchor,_,_=load_behavior_anchor(Path(selected['behavior_anchor']['path']),3601,700)
    for batch in (1,2,3,4,16,64):
        body=anchor[:batch];x=torch.cat([body,torch.zeros(batch,extra)],dim=1)
        with torch.no_grad():
            getattr(actor,scope).weight.normal_(0,.05)
            torch.testing.assert_close(actor(x),parent(body),rtol=0,atol=0)
            getattr(actor,scope).weight.zero_()
        if batch==1:assert x[:,:3601].contiguous().data_ptr()==x.data_ptr()
    env=WarpRecovery('artifacts/verification/warp-vector-bank-20261102',4,4.8,2792,root/'faults')
    errors=[];reset_count=0;changed_cue=0;reached_pulse=False
    try:
        for step in range(304):
            gates=np.asarray([g.value for g in env.impacts])
            x=env.actor_observations(version)
            assert x.shape==(4,3601+extra) and env.critic_input(version).shape==(4,3637)
            with torch.no_grad():
                action=actor(torch.from_numpy(x));original=parent(torch.from_numpy(env.obs))
                torch.testing.assert_close(action,original,rtol=0,atol=0)
                mask=gates==0
                if mask.any() and step%32==0:
                    getattr(actor,scope).weight.normal_(0,.05)
                    torch.testing.assert_close(actor(torch.from_numpy(x[mask])),parent(torch.from_numpy(env.obs[mask])),rtol=0,atol=0)
                    getattr(actor,scope).weight.zero_();changed_cue+=int(mask.sum())
            if step in (0,90,180):
                for i in range(4):
                    with env.pacer.block():
                        d=mujoco.MjData(env.base.model);env.mjw.get_data_into(d,env.base.model,env.wd,world_id=i)
                    native=AlignedBalanceSampler(SimpleNamespace(model=env.base.model,data=d,pelvis_id=env.base.pelvis_id)).sample()
                    # At reset the GPU has no freshly solved contacts; collector explicitly marks this.
                    if step==0:continue
                    expected=append_balance_observation(env.obs[i],native,version,impact_gate=gates[i])
                    error=float(np.max(np.abs(expected-x[i])));assert error<1e-5,error;errors.append(error)
            _,_,terminal,truncated,info=env.step(action.numpy())
            with env.pacer.block():wrenches=env.wd.xfrc_applied.numpy()
            for i in range(4):
                force=float(np.linalg.norm(wrenches[i,:,:3].astype(float),axis=1).max())
                expected=max(gates[i]*np.exp(-.02/.5),min(1.,force/50.))
                if expected<1e-6:expected=0.
                assert abs(env.impacts[i].value-expected)<1e-12
                if not env.host.records[i]['disturbance']:assert env.impacts[i].value==0.
            reached_pulse=reached_pulse or any(row['applied_pulses'] for row in info)
            mask=terminal|truncated;old=np.asarray([g.value for g in env.impacts]);reset_count+=int(mask.sum())
            env.reset_done()
            np.testing.assert_array_equal([g.value for g in env.impacts],np.where(mask,0.,old))
        assert reached_pulse and reset_count and changed_cue
        report={'passed':True,'initializer_sha256':sha256(initializer),'physical_decisions':304*4,
            'zero_initializer_actions_exact':True,'arbitrary_adapter_zero_cue_actions_checked':changed_cue,
            'max_native_feature_difference':max(errors),'actual_gpu_force_cue_verified':True,
            'resets_checked':reset_count,'pacing':env.pacer.report(),'gpu_step_ms_max':max(env.timing['milliseconds']),
            'native_single_row_layout_unchanged':True,'body_encoder_batch_layout_exact':True,'actor_version':version,
            'scope':'GPU input/reset qualification only; no learned recovery.'}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    finally:env.close()


if __name__=='__main__':main()
