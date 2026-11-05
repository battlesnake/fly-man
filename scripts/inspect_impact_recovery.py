"""Selected graph recovery mechanics and matched upper-body interventions."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from human_fly.stage0 import sha256
from scripts.plot_impulse_mechanics import load


def main():
    root=Path('artifacts/biomechanics/impact-recovery-20261102');root.mkdir(parents=True,exist_ok=False)
    pilot=Path('artifacts/recovery/impact-supervised-20261102')
    base=pilot/'expanded-development/candidate'
    candidate=json.loads(Path('configs/recovery-candidate.json').read_text())
    checkpoint=Path(candidate['checkpoint']);assert sha256(checkpoint)==candidate['checkpoint_sha256']
    assert json.loads((pilot/'impact-review.json').read_text())['qualified']
    seeds=[113,119,110];scenario='back-shove'
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    for region in ('arms','upper'):
        run(region,[sys.executable,'-u','-B','-m','scripts.ablate_upper_feedback',
            '--checkpoint',str(checkpoint),'--baseline',str(base),'--region',region,
            '--output',str(root/(region+'-replay')),'--scenarios',str(pilot/'expanded-development/scenarios.json'),
            '--seeds',*map(str,seeds),'--only',scenario,'--cycles','20','--max-steps','800'])
    evidence=[]
    for seed in seeds:
        calm=base/'calm'/f'seed-{seed}'
        sources={'Full graph feedback':base/scenario/f'seed-{seed}',
            'Arms replayed':root/'arms-replay'/scenario/f'seed-{seed}',
            'Torso/arms replayed':root/'upper-replay'/scenario/f'seed-{seed}'}
        contacts={}
        for index,(label,path) in enumerate(sources.items()):
            target=root/'contacts'/f'{seed}-{index}.json'
            run(f'contact-{seed}-{index}',[sys.executable,'-u','-B','-m','scripts.inspect_recovery_steps',
                '--calm',str(calm),'--pushed',str(path),'--output',str(target),'--zoom','.8','4.'])
            contacts[label]=json.loads(target.read_text())
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(6,1,figsize=(12,16),sharex=True,layout='constrained')
        traces={'Matched calm':load(calm),**{label:load(path) for label,path in sources.items()}}
        source=traces['Full graph feedback'];pulse=source['metrics']['disturbances']['config']['push']
        start=pulse['start_seconds'];end=start+pulse['duration_seconds']
        axes[0].step(source['time'][:-1],source['force'][:,0],where='post',color='#a85d20')
        axes[0].set_ylabel('Applied forward force (N)')
        for label,item in traces.items():
            mass=item['bodyweight']/9.81
            axes[1].plot(item['time'],mass*(item['velocity'][:,0]-1),label=label)
            axes[2].plot(item['time'],item['angular'][:,1],label=label)
            axes[5].plot(item['time'],item['height'],label=label+' height')
            if item['metrics']['physical_fall']:
                for ax in axes:ax.axvline(item['metrics']['physical_fall']['time'],ls=':',alpha=.3)
        axes[1].set_ylabel('Forward momentum error (kg m/s)');axes[1].legend(fontsize=8)
        axes[2].set_ylabel('Whole-body Ly (kg m²/s)')
        regions=source['regions'];np.testing.assert_allclose(sum(regions.values()),source['angular'],atol=1e-10)
        for label,values in [('Arms',regions['right-arm']+regions['left-arm']),
            ('Trunk/head/pelvis',regions['trunk-head-pelvis']),('Legs',regions['right-leg']+regions['left-leg'])]:
            axes[3].plot(source['time'],values[:,1],label=label)
        axes[3].set_ylabel('Candidate regional Ly');axes[3].legend(fontsize=8)
        for side,label in enumerate(('Right','Left')):axes[4].plot(source['contact_time'],source['loads'][:,side],label=label)
        axes[4].set_ylabel('Candidate foot loads (N)');axes[4].legend(fontsize=8)
        axes[5].plot(source['time'],source['upright'],ls='--',color='black',label='Full-feedback upright cosine')
        axes[5].set(ylabel='Height / upright',xlabel='Simulation time (s)');axes[5].legend(fontsize=8,ncol=2)
        for ax in axes:ax.axvspan(start,end,color='#d9954d',alpha=.15);ax.grid(alpha=.2)
        fig.suptitle(f'Force-cued graph candidate · selected back-shove start {seed}\n'
            'Calm-command replay is a closed-loop intervention, not isolated arm causality. Dotted lines: falls.\n'
            'Current momenta; foot loads sampled 2 ms earlier. No extra-step claim.',fontsize=12)
        for suffix,limits in [('',(0.,max(v['time'][-1] for v in traces.values()))),('-push-zoom',(.8,4.))]:
            for ax in axes:ax.set_xlim(*limits)
            for ext in ('png','svg'):fig.savefig(root/f'back-{seed}{suffix}.{ext}',dpi=140)
        plt.close(fig)
        evidence.append({'seed':seed,'calm':str(calm),'cases':{label:{'path':str(path),
            'trace_sha256':sha256(path/'traces.npz'),'fall':traces[label]['metrics']['physical_fall'],
            'recovery':traces[label]['metrics']['recovery'],
            'post_push_qualified_alignment':[row for row in contacts[label]['qualified_alignment'] if row['actual']['time']>=start]}
            for label,path in sources.items()}})
    shutil.copy2(__file__,root/Path(__file__).name)
    shutil.copy2('ops/impact-mechanics-20261102.md',root/'specification.md')
    (root/'report.json').write_text(json.dumps({'passed':True,'candidate':candidate,'cases':evidence,
        'scope':'Selected descriptive native counterfactuals, not new generalization scores or training data.'},indent=2)+'\n')


if __name__=='__main__':main()
