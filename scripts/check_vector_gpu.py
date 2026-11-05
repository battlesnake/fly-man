"""Short actual GPU collector check, followed by one bounded learning smoke."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mujoco
from human_fly.imitation import checkpoint_policy
from human_fly.measurements import AlignedBalanceSampler
from human_fly.biomechanics import critic_features
from human_fly.warp_recovery import WarpRecovery


def main():
    root=Path('artifacts/verification/vector-gpu-20261102');root.mkdir(parents=True,exist_ok=False)
    assert json.loads(Path('artifacts/verification/vector-cpu-20261102/report.json').read_text())['passed']
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    torch.set_num_threads(2);actor=checkpoint_policy(torch.load(selected['checkpoint'],map_location='cpu',weights_only=True),backend='compiled')
    env=WarpRecovery('artifacts/verification/warp-vector-bank-20261102',4,.4,2700,root/'faults')
    reset_count=0;errors=[]
    try:
        for step in range(64):
            with torch.no_grad():action=actor(torch.from_numpy(env.obs)).numpy()
            obs,reward,terminated,truncated,info=env.step(action)
            np.testing.assert_allclose(reward,[sum(r['reward_terms'].values()) for r in info],rtol=1e-6)
            if step in (3,18,31):
                for i in range(4):
                    d=mujoco.MjData(env.base.model)
                    with env.pacer.block():env.mjw.get_data_into(d,env.base.model,env.wd,world_id=i)
                    proxy=SimpleNamespace(model=env.base.model,data=d,pelvis_id=env.base.pelvis_id)
                    native=AlignedBalanceSampler(proxy).sample()
                    error=float(np.max(np.abs(critic_features(native)-critic_features(env.states[i]))))
                    assert error<1e-5,error;errors.append(error)
            saved=obs.copy();mask=terminated|truncated
            if step==5:mask[1]=True  # Explicit asynchronous reset, others untouched.
            reset_count+=int(mask.sum());env.reset_done(mask)
            np.testing.assert_array_equal(obs,saved)
            for i in np.flatnonzero(mask):
                assert env.host.elapsed[i]==0 and not env.states[i]['contact_solver']['available']
            if step%16==15:print(json.dumps({'step':step+1,'resets':reset_count,'episodes':len(env.completed)}),flush=True)
        assert reset_count>=12 and len(env.completed)>=10
        env.horizon=4.8;env.reset_done(np.ones(4,dtype=bool))
        pulse_seen=False;natural_falls=0
        for step in range(240):
            with torch.no_grad():action=actor(torch.from_numpy(env.obs)).numpy()
            _,reward,terminal,truncated,info=env.step(action)
            pulse_seen=pulse_seen or any(r['applied_pulses'] for r in info)
            natural_falls+=int(terminal.sum());env.reset_done()
        assert pulse_seen,'No actual scheduled force reached in the longer collector check'
        report={'passed':True,'physical_decisions':304*4,'repeated_and_simultaneous_resets':reset_count,
            'completed_episodes':len(env.completed),'max_live_feature_decoder_error':max(errors),
            'scheduled_pulses_reached':pulse_seen,'natural_falls_reset':natural_falls,
            'terminal_observations_preserved':True,'pacing':env.pacer.report(),
            'gpu_step_ms_max':max(env.timing['milliseconds']),
            'scope':'Short collector engineering check, not a recovery candidate.'}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    finally:env.close()


if __name__=='__main__':main()
