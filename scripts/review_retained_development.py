"""Apply the existing expanded-development criteria against a reused retained parent."""
import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--label',required=True)
    args=p.parse_args()
    source=args.pilot/'expanded-development/comparison.json'
    data=json.loads(source.read_text());comparisons=data['comparisons']
    for scenario in comparisons:
        manifests=[json.loads((folder/scenario/'manifest.json').read_text()) for folder in
            (Path(data['baseline_reused']),args.pilot/'expanded-development/candidate')]
        assert manifests[0]['files']==manifests[1]['files'], 'Physical asset hashes changed'
        assert manifests[0]['checkpoint_sha256']==data['baseline_checkpoint_sha256']
        assert manifests[1]['checkpoint_sha256']==data['checkpoint_sha256']
    motion={who:{s:{key:mean(row[f'{who}_motion'][key] for row in d['pairs'])
        for key in ('mean_forward_speed','stable_fraction')} for s,d in comparisons.items()}
        for who in ('baseline','candidate')}
    calm=comparisons['calm'];gentle=comparisons['sequence-1.0']
    gates={'valid':all(not d['candidate_invalid'] for d in comparisons.values()),
        'calm_preserved':calm['candidate_survivors']>=calm['baseline_survivors']
            and calm['mean_paired_prefall_gain_seconds']>=-.25,
        'gentle_sequences_improved':gentle['candidate_survivors']>gentle['baseline_survivors']
            and gentle['mean_paired_prefall_gain_seconds']>0,
        'motion_preserved':all(.75<=motion['candidate'][s]['mean_forward_speed']<=1.25
            and motion['candidate'][s]['stable_fraction']>=motion['baseline'][s]['stable_fraction']-.05
            for s in comparisons)}
    report={**data,'asset_hashes_rechecked':True,'motion':motion,'engineering_review':gates,
        'development_candidate_qualified':all(gates.values()),'candidate_label':args.label,
        'retained_unchanged':True,
        'scope':'Existing engineering gates on reused development starts; all regressions retained. No final test or automatic promotion.'}
    (args.pilot/'review.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,len(comparisons),figsize=(16,4.6),sharey=True,layout='constrained')
    titles=['Calm','Four tiny pulses + wind','Four gentle pulses + wind','100 N shoulder jab','20 N back shove']
    for ax,(scenario,d),title in zip(axes,comparisons.items(),titles):
        for i,who in enumerate(('baseline','candidate')):
            for j,row in enumerate(d['pairs']):
                alive=row[f'{who}_valid_survivor'];invalid=row[f'{who}_invalid']
                ax.scatter(row[f'{who}_prefall_seconds'],i+(j-4.5)*.05,
                    marker='x' if invalid else '>' if alive else 'o',
                    color='#127858' if alive else '#c34e36',s=25)
            average=mean(r[f'{who}_prefall_seconds'] for r in d['pairs'])
            ax.plot([average,average],[i-.3,i+.3],c='#293645')
            ax.text(16.3,i,f"{d[f'{who}_survivors']}/10",va='center',fontsize=8)
        ax.set(title=title,xlim=(0,19),xlabel='Pre-fall / pre-invalid time (s)',ylim=(1.5,-.6))
        ax.set_yticks([0,1],['Retained 300k',args.label]);ax.set_xticks([0,4,8,12,16]);ax.grid(axis='x',alpha=.2)
    fig.suptitle('All ten paired development starts · dots: falls; arrows: observed through 16 s\nCached parent reused after identity, asset, state and force checks')
    for ext in ('png','svg'):fig.savefig(args.pilot/f'development-comparison.{ext}',dpi=150)
    plt.close(fig)
    print(json.dumps({'gates':gates,'qualified':all(gates.values()),
        'survivors':{s:[d['baseline_survivors'],d['candidate_survivors']] for s,d in comparisons.items()}}))


if __name__=='__main__':main()
