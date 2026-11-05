"""Compare frozen value/GAE estimates to observed true-terminal sample returns."""
import numpy as np


def terminal_samples(arrays, returns_one, returns_gae, gamma=.995, dt=.02):
    rewards, values = arrays['reward'], arrays['value']
    terminal, ended = arrays['terminal'], arrays['ended']
    if any(np.shape(a) != rewards.shape for a in (values, terminal, ended, returns_one, returns_gae)):
        raise ValueError('Credit arrays must have matching time/world axes')
    if np.any(terminal & ~ended):
        raise ValueError('A true terminal must end its episode')
    records = []
    terminal_episodes = horizon_episodes = 0
    for world in range(rewards.shape[1]):
        start = 0
        for end in np.flatnonzero(ended[:,world]):
            if terminal[end,world]:
                terminal_episodes += 1
                sample = np.zeros(end-start+1, dtype=np.float64)
                carry = 0.
                for index in range(end, start-1, -1):
                    carry = float(rewards[index,world])+gamma*carry
                    sample[index-start] = carry
                np.testing.assert_allclose(returns_one[start:end+1,world], sample, rtol=1e-5, atol=1e-4)
                for offset, target in enumerate(sample):
                    index = start+offset
                    records.append({'world':int(world), 'index':int(index),
                        'episode_seed':int(arrays['episode_seed'][index,world]),
                        'recovery_prefix':bool(arrays['recovery_prefix'][index,world]),
                        # Value belongs to the pre-action state; terminal time
                        # is after the final physical transition.
                        'seconds_before_terminal':float((end-index+1)*dt),
                        'value':float(values[index,world]), 'terminal_sample_return':float(target),
                        'gae_target':float(returns_gae[index,world])})
            else:
                horizon_episodes += 1
            start = end+1
    bins = ((0.,.5),(.5,1.),(1.,2.),(2.,4.),(4.,8.),(8.,float('inf')))
    groups = {}
    for label, predicate in (('all',lambda r:True),('recovery-prefix',lambda r:r['recovery_prefix']),
                             ('nominal',lambda r:not r['recovery_prefix'])):
        groups[label] = []
        for low, high in bins:
            rows = [r for r in records if predicate(r) and low <= r['seconds_before_terminal'] < high]
            if not rows:
                continue
            error = np.asarray([r['value']-r['terminal_sample_return'] for r in rows])
            target_error = np.asarray([r['gae_target']-r['terminal_sample_return'] for r in rows])
            adv_gae = np.asarray([r['gae_target']-r['value'] for r in rows])
            adv_one = -error
            meaningful = (np.abs(adv_gae)>.01) & (np.abs(adv_one)>.01)
            groups[label].append({'lower_seconds':low, 'upper_seconds':high if np.isfinite(high) else None,
                'frames':len(rows), 'episodes':len({r['episode_seed'] for r in rows}),
                'mean_value_minus_sample':float(error.mean()),
                'value_sample_rmse':float(np.sqrt(np.mean(error**2))),
                'mean_gae_target_minus_sample':float(target_error.mean()),
                'gae_target_sample_rmse':float(np.sqrt(np.mean(target_error**2))),
                'meaningful_advantage_pairs':int(meaningful.sum()),
                'advantage_sign_disagreements':int(np.sum(meaningful & (np.sign(adv_gae)!=np.sign(adv_one))))})
    return {'terminal_episodes':terminal_episodes, 'horizon_truncated_episodes':horizon_episodes,
            'terminal_frames':len(records), 'groups':groups,
            'lambda_one_matches_independent_terminal_sums':True if records else None,
            'scope':'Frozen stochastic-policy sample returns for observed terminals only. Sample error includes return variance; sign differences do not identify good actions. Horizon/unfinished episodes excluded.'}, records
