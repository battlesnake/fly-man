"""Saved engineering reward and analytic discount/entropy sensitivity, no learner."""
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from human_fly.sequence_bank import digest,write_json
from human_fly.task_objective import reward

ROOT=Path('artifacts/verification/task-reward-scale-20261107')
RECORDER=Path('artifacts/verification/native-task-recorder-20261107')
INTERFACE=Path('artifacts/verification/task-graph-interface-20261107')
SOURCES=['scripts/audit_task_reward_scale.py','human_fly/task_objective.py','ops/task-reward-scale-20261107.md']


def stats(values):
    return dict(minimum=float(np.min(values)),median=float(np.median(values)),maximum=float(np.max(values)))


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,physical_decisions=0,model_inferences=0,optimizer_updates=0,episodes=[])
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        report['source_sha256']={p:digest(p) for p in SOURCES}
        prior=json.loads((RECORDER/'report.json').read_text());verified=json.loads((RECORDER/'verified.json').read_text())
        assert prior['passed'] and verified['passed'] and digest(RECORDER/'report.json')==verified['report_sha256']
        interface=json.loads((INTERFACE/'report.json').read_text())
        iv=json.loads((INTERFACE/'verified.json').read_text())
        assert interface['passed'] and iv['passed'] and digest(INTERFACE/'report.json')==iv['report_sha256']
        report['inputs_sha256']={str(RECORDER/'report.json'):digest(RECORDER/'report.json'),
                                 str(INTERFACE/'report.json'):digest(INTERFACE/'report.json')}
        episodes=[];terminal=[];components={}
        for folder in ('case-26-271','case-27-283','physical-terminal'):
            path=RECORDER/folder/'transitions.npz'
            assert digest(path)==prior['artifacts_sha256'][f'{folder}/transitions.npz']
            report['inputs_sha256'][str(path)]=digest(path)
            with np.load(path,allow_pickle=False) as a:
                term_names=[k.removeprefix('reward_terms__') for k in a.files if k.startswith('reward_terms__')]
                for i in range(len(a['reward'])):
                    measurements={k.removeprefix('mechanics_after__'):a[k][i] for k in a.files if k.startswith('mechanics_after__')}
                    total,terms=reward(measurements,a['controls'][i],a['command'][i,12:14],bool(a['terminated'][i]))
                    np.testing.assert_equal(total,a['reward'][i])
                    for name in term_names:np.testing.assert_equal(terms[name],a['reward_terms__'+name][i])
                report['episodes'].append(dict(folder=folder,rows=len(a['reward']),reward=stats(a['reward']),
                    physical_terminal_rows=int(a['terminated'].sum()),external_truncation_rows=int(a['truncated'].sum()),
                    terms={name:stats(a['reward_terms__'+name]) for name in term_names}))
                episodes.append((folder,a['time'].copy(),a['reward'].copy()))
                terminal.extend(a['reward'][a['terminated']].tolist())
                for name in term_names:components.setdefault(name,[]).extend(a['reward_terms__'+name].tolist())
        assert sum(r['rows'] for r in report['episodes'])==52 and len(terminal)==1
        report['reward_reconstruction_exact']=True
        report['term_statistics']={k:stats(v) for k,v in components.items()}
        report['observed_terminal_reward']=terminal[0]
        report['discounts']=[]
        for gamma in (.99,.995,.999):
            report['discounts'].append(dict(gamma=gamma,effective_horizon_seconds=.02/(1-gamma),
                half_life_seconds=.02*np.log(.5)/np.log(gamma),
                time_to_one_percent_seconds=.02*np.log(.01)/np.log(gamma),
                weights={str(seconds):gamma**(seconds/.02) for seconds in (1,3,10,30)}))
        controls=np.full(700,.1)
        steady={}
        for speed in (0.,1.):
            m=dict(com_velocity=np.array([speed,0.,0.]),angular_momentum=np.zeros(3),upright=1.,pelvis_height=.9)
            steady[str(speed)]=reward(m,controls,(1.,0.),False)[0]
        report['analytic_steady_rewards']=steady
        initial=float(np.mean(interface['log_probability']))
        report['four_sample_initial_mean_log_probability']=initial
        report['entropy_sensitivity']=[]
        for label,logp in (('four_initial_samples',initial),('target_entropy_surrogate',138.)):
            for alpha in (0.,.001,.01):
                report['entropy_sensitivity'].append(dict(source=label,alpha=alpha,log_probability=logp,
                    entropy_reward_offset=-alpha*logp,
                    steady_soft_reward={k:v-alpha*logp for k,v in steady.items()},
                    stationary_infinite_soft_value_by_gamma={str(g):(steady['0.0']-alpha*logp)/(1-g) for g in (.99,.995,.999)}))
        report['limitations']=['Only52 fitting engineering transitions, not broad reward calibration.',
            'Stationary/upright surrogate is not an achieved physical equilibrium.',
            'Constant entropy illustration is not an SAC trajectory or a prediction of learned behavior.',
            'An external recording limit bootstraps; infinite steady values assume continued physical survival.',
            'No coefficient, temperature, discount or production configuration changed.']

        fig,axes=plt.subplots(1,3,figsize=(16,4.8),layout='constrained')
        for name,t,values in episodes:axes[0].plot(t,values,marker='.',label=name)
        axes[0].set(title='Saved engineering rewards (52 rows)',xlabel='Seconds from reset',ylabel='Physical reward per 20 ms')
        axes[0].legend(fontsize=8);axes[0].grid(alpha=.25)
        times=np.linspace(0,30,301)
        for g in (.99,.995,.999):axes[1].semilogy(times,g**(times/.02),label=f'gamma={g}')
        axes[1].set(title='Discount weight by physical delay',xlabel='Delay (seconds)',ylabel='Weight',ylim=(1e-7,1.1))
        axes[1].legend();axes[1].grid(alpha=.25)
        alphas=np.linspace(0,.012,100)
        for speed,label in (('0.0','Upright stationary surrogate'),('1.0','Upright 1 m/s surrogate')):
            axes[2].plot(alphas,steady[speed]-138*alphas,label=label)
        axes[2].axhline(0,color='black',lw=.8);axes[2].axvline(.01,color='gray',linestyle='--',label='Engineering alpha=.01')
        axes[2].set(title='Sensitivity at target entropy -138',xlabel='Temperature alpha',ylabel='Physical reward + entropy offset')
        axes[2].legend(fontsize=8);axes[2].grid(alpha=.25)
        fig.suptitle('Interface evidence only — no learned walking, equilibrium or recovery claim',fontsize=12)
        fig.savefig(ROOT/'reward-scale.png',dpi=160);plt.close(fig)
        report.update(completed=True,plot_sha256=digest(ROOT/'reward-scale.png'))
        for p,h in report['source_sha256'].items():assert digest(p)==h,p
    except BaseException as exc:
        report['error']=repr(exc);write_json(ROOT/'failure.json',dict(error=repr(exc)))
        raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started
        write_json(ROOT/'report.json',report)
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
