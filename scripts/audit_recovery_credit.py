"""Read-only frozen endpoint credit diagnostic; never runs an optimizer."""
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from torch import nn
from human_fly.credit_audit import terminal_samples
from human_fly.exploration import CommandGaussian
from human_fly.imitation import checkpoint_policy
from human_fly.ppo import advantages
from human_fly.prefix_recovery import PrefixRecovery
from human_fly.stage0 import sha256


def main():
    pilot = Path('artifacts/recovery/prefix-stability-20261103')
    assert json.loads((pilot/'pipeline-complete.json').read_text())['completed']
    decision = json.loads((pilot/'initializer-review.json').read_text())
    assert not decision['qualified'] and not decision.get('endurance_gate_pending',False)
    result = json.loads((pilot/'training-resume-1/result.json').read_text())
    assert result['completed_endpoint'] and result['steps'] == 262144
    assert result['checkpoint_sha256'] == 'e5bd9861b001a4f24bd8db0e3c888f54466e5a6415c33b2f48a60ad3f43b8d59'
    checkpoint = Path(result['checkpoint'])
    assert sha256(checkpoint) == result['checkpoint_sha256']
    assert os.environ.get('HUMAN_FLY_DEVICE') == 'cpu' and torch.version.cuda is None
    root = Path('artifacts/verification/recovery-credit-20261103')
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__,root/'source.py')
    shutil.copy2('human_fly/credit_audit.py',root/'analysis-source.py')
    shutil.copy2('ops/recovery-credit-audit-20261103.md',root/'spec.md')
    torch.set_num_threads(2)
    torch.manual_seed(3721)
    saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
    policy = checkpoint_policy(saved,backend='compiled').eval()
    critic = nn.Sequential(nn.Linear(3637,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))
    critic.load_state_dict(saved['critic']);critic.eval()
    path = pilot/'training-resume-1/exploration-covariance.pt'
    assert sha256(path) == saved['training_configuration']['exploration_covariance_sha256']
    gaussian = CommandGaussian(torch.load(path,map_location='cpu',weights_only=True)['covariance'])
    generator = torch.Generator().manual_seed(3722)
    started = time.monotonic()
    deadline = min(time.time()+900,float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH'])-30)
    env = None
    buffer = {key:[] for key in ('reward','value','next_value','terminal','ended','time','episode_seed','recovery_prefix')}
    episodes = []
    try:
        env = PrefixRecovery('artifacts/verification/warp-vector-bank-20261102',worlds=4,horizon=16.,
            seed=3721,output=root/'faults',invalid_dynamics='abort',max_invalid_episodes=3,
            early_collapse=True,workers=2,actor_version=policy.config['balance_feature_version'],
            prefix_bank='artifacts/verification/recovery-prefixes-20261103')
        with torch.no_grad(), (root/'episodes.jsonl').open('x') as log:
            for step in range(2048):
                if time.time()>=deadline:
                    raise TimeoutError('Incomplete fixed diagnostic; do not extend collection')
                obs = torch.from_numpy(env.actor_observations(policy.config['balance_feature_version']))
                cx = torch.from_numpy(env.critic_input(policy.config['balance_feature_version']))
                value = critic(cx).flatten().numpy().copy()
                mean = policy.latent_actions(obs)
                raw = gaussian.sample(mean,generator)
                physical = policy.expand_actions(raw).numpy()
                seeds = np.array([r['seed'] for r in env.records])
                prefix = np.array([r.get('initialization_kind')=='planned-recovery-prefix' for r in env.records])
                _, reward, terminal, truncated, info = env.step(physical)
                next_value = critic(torch.from_numpy(env.critic_input(policy.config['balance_feature_version']))).flatten().numpy()
                for key, data in (('reward',reward*.02),('value',value),('next_value',next_value),
                                  ('terminal',terminal),('ended',terminal|truncated),
                                  ('time',np.array([r['time'] for r in info])),('episode_seed',seeds),('recovery_prefix',prefix)):
                    buffer[key].append(data.copy())
                for index in np.flatnonzero(terminal|truncated):
                    episodes.append(info[index]);log.write(json.dumps(info[index])+'\n')
                log.flush();env.reset_done()
                if (step+1)%256 == 0:
                    print(json.dumps({'learner_decisions':(step+1)*4,'completed_episodes':len(episodes),'elapsed_seconds':time.monotonic()-started}),flush=True)
        arrays = {k:np.asarray(v) for k,v in buffer.items()}
        _, one = advantages(arrays['reward'],arrays['value'],arrays['next_value'],arrays['terminal'],arrays['ended'],.995,1.)
        _, gae = advantages(arrays['reward'],arrays['value'],arrays['next_value'],arrays['terminal'],arrays['ended'],.995,.98)
        analysis, samples = terminal_samples(arrays,one,gae)
        counters = env.counters()
        assert counters['returned_decisions'] == counters['valid_physical_transitions'] == 8192
        assert counters['numerical_terminals'] == 0
        for key,value in policy.state_dict().items():
            assert torch.equal(value,saved['state_dict'][key]),key
        for key,value in critic.state_dict().items():
            assert torch.equal(value,saved['critic'][key]),key
        np.savez_compressed(root/'transitions.npz',**arrays,lambda_one_returns=one,gae_returns=gae)
        (root/'terminal-samples.json').write_text(json.dumps(samples)+'\n')
        report = {'completed':True,'checkpoint_sha256':result['checkpoint_sha256'],'actor_and_critic_unchanged':True,
            'collector_seed':3721,'action_seed':3722,'learner_decisions':8192,'collector_counters':counters,
            'elapsed_seconds':time.monotonic()-started,**analysis}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
    except BaseException as error:
        np.savez_compressed(root/'incomplete-transitions.npz',**{k:np.asarray(v) for k,v in buffer.items()})
        (root/'failure.json').write_text(json.dumps({'error':repr(error),'learner_decisions':len(buffer['reward'])*4,
            'scope':'Incomplete read-only diagnostic, no optimization or model selection.'},indent=2)+'\n')
        raise
    finally:
        if env:
            env.close()


if __name__ == '__main__':
    main()
