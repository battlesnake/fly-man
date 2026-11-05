"""Plot every completed training proposal and retain all acceptance decisions."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts/recovery/readout-search-20261101'))
    args=p.parse_args();training=args.root/'training'
    result=json.loads((training/'report.json').read_text())
    from human_fly.parameter_search import summarize
    batches=[];steps=0;episodes=0
    for file in sorted((training/'trials').glob('*/results.json'),key=lambda f:f.stat().st_mtime):
        rows=json.loads(file.read_text());steps+=sum(r['valid_control_steps'] for r in rows);episodes+=len(rows)
        batches.append({'label':file.parent.name,'episodes':len(rows),'summary':summarize(rows),
            'path':str(file),'invalid_cases':[{'scenario':r['scenario'],'seed':r['seed'],'detail':r['invalid_transition']} for r in rows if r['invalid']]})
    assert steps==result['physical_steps'], 'Every counted physical interval must appear in a saved episode'
    reused=json.loads((training/'reused-baselines.json').read_text()) if (training/'reused-baselines.json').exists() else None
    report={'training_report':result,'completed_physical_episodes':episodes,'valid_control_steps':steps,
        'measured_control_steps_per_second':steps/result['elapsed_seconds'],
        'batches':batches,'reused_parent_measurements':reused,'acceptance_history':json.loads((training/'history.json').read_text()),
        'development':json.loads((args.root/'report.json').read_text()),
        'scope':'Complete training/guard search history. Acceptance starts were reused training data, not an unbiased holdout. Development and final-test claims remain separate.'}
    (args.root/'search-review.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plotted=[b for b in batches if b['label'] not in ('deterministic-reset-check','guard-reset-check')]
    if reused:plotted=[{'label':'initial-training (cached)','summary':reused['training']},
                      {'label':'initial-guard (cached)','summary':reused['guard']},*plotted]
    fig,axes=plt.subplots(2,3,figsize=(17,9),sharex=True)
    for col,scenario in enumerate(('calm','sequence-0.1','sequence-1.0')):
        for i,b in enumerate(plotted):
            row=b['summary'][scenario];guard='guard' in b['label']
            color='#bb6938' if guard else '#197d9a';marker='s' if guard else 'o'
            axes[0,col].scatter(i,row['mean_return'],color=color,marker=marker,s=24)
            axes[1,col].scatter(i,row['survived']/row['trials'],color=color,marker=marker,s=24)
        axes[0,col].set_title(scenario)
        axes[0,col].set_ylabel('Mean physical return (soft pose included)')
        axes[1,col].set_ylabel('Valid 16-second survivors / trials')
        axes[1,col].set_ylim(-.06,1.06)
        axes[1,col].set_xticks(range(len(plotted)),[b['label'].replace('initial-','parent-') for b in plotted],rotation=90,fontsize=7)
        for ax in axes[:,col]:ax.grid(axis='y',alpha=.2)
    fig.suptitle('Every search batch · blue circles: training 520–523 · orange squares: acceptance 524–527\nNo final-test observations; individual lost survivors remain in the JSON gate decisions')
    fig.tight_layout();fig.savefig(args.root/'search-history.png',dpi=150);plt.close(fig)
    print(json.dumps({k:report[k] for k in ('completed_physical_episodes','valid_control_steps','measured_control_steps_per_second')}))


if __name__=='__main__':main()
