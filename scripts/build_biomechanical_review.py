"""Selected matched candidate gains/regressions plus clearly labelled teacher limits."""
import argparse
import html
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilots',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();selection=[]
    def add(path,label,group,reason):
        if any(r['path']==str(path) for r in selection):return
        m=json.loads((path/'metrics.json').read_text())
        if m['physical_fall']:
            tail=m['simulation_seconds']-m['physical_fall']['time']
            outcome=f"Fall at {m['physical_fall']['time']:.2f} s; {tail:.2f} s recorded after the fall."
        else:outcome=f"Observed through {m['simulation_seconds']:.2f} s without a detected fall."
        if m['invalid_transition']:outcome+=' Numerical failure ends the trace.'
        selection.append({'path':str(path),'label':label,'group':group,'reason':reason+' '+outcome})
    def duration(m):
        end=m['simulation_seconds']
        for key in ('physical_fall','invalid_transition'):
            if m.get(key):end=min(end,m[key].get('time',end))
        return end
    baseline=Path('artifacts/recovery/qualified-imitation-20261031/300k/development')
    for pilot in args.pilots:
        report=json.loads((pilot/'report.json').read_text())
        label='Centroidal PPO' if 'centroidal' in pilot.name else 'Impulse-data 310k'
        broad=(pilot/'review.json').exists()
        reference=(Path('artifacts/recovery/qualified-imitation-20261031/300k/expanded-development/candidate') if broad else baseline)
        candidate=pilot/('expanded-development/candidate' if broad else 'development')
        status=(('passed' if json.loads((pilot/'review.json').read_text())['development_candidate_qualified'] else 'failed')
                if broad else ('passed' if report['screening_passed'] else 'failed'))
        stage='Expanded review' if broad else 'Initial screen'
        rows=json.loads((candidate/'results.json').read_text());pairs=[]
        for m in rows:
            path=Path(m['scenario'])/f'seed-{m["seed"]}'
            old=json.loads((reference/path/'metrics.json').read_text())
            pairs.append((duration(m)-duration(old),str(path),m))
        chosen=[('best duration comparison',max(pairs)),('worst duration comparison',min(pairs))]
        if broad:
            gentle=[p for p in pairs if p[2]['scenario']=='sequence-1.0']
            chosen.append(('worst gentle-sequence comparison',min(gentle)))
        for descriptor,pair in chosen:
            delta,relative,m=pair
            reason=f'Selected {descriptor} from the {len(rows)}-trial comparison. Candidate-minus-parent duration change: {delta:+.2f} s. The candidate {stage.lower()} {status}. No extra-step claim.'
            for root,name in [(reference,'Retained 300k'),(candidate,label)]:
                identity='This recording is the retained parent.' if root==reference else 'This recording is an experimental candidate, not a promoted controller.'
                add(root/relative,f'{name} · {m["scenario"]} · {m["seed"]}',label+' matched development',reason+' '+identity)
    teacher=Path('artifacts/fullbody/impulse-teacher-20261101/episodes')
    for seed,scenario in [(440,'calm'),(440,'right-jab-10Ns'),(440,'right-sustained-10Ns'),
                          (440,'back-jab-10Ns'),(442,'calm'),(442,'back-sustained-20Ns')]:
        add(teacher/scenario/f'seed-{seed}',f'Human teacher · {scenario} · {seed}',
            'Conventional teacher: examples and limits',
            'Training-start teacher demonstration or failure; not fly control. Matched nominal impulse pair is 100 N × 0.1 s versus 20 N × 0.5 s; the longer back shove is 20 N × 1 s.')
    config=Path('configs/viewer-biomechanical-20261101.json')
    config.write_text(json.dumps(selection,indent=2)+'\n')
    review=Path('artifacts/biomechanical-review-20261101/index.html')
    review.parent.mkdir(parents=True,exist_ok=True)
    def link(path):return html.escape(os.path.relpath(path,review.parent),quote=True)
    comparisons=json.loads((args.pilots[-1]/'review.json').read_text())['comparisons']
    table=''.join(f'<tr><td>{html.escape(s)}</td><td>{v["baseline_survivors"]}/10</td><td>{v["candidate_survivors"]}/10</td><td>{v["mean_paired_prefall_gain_seconds"]:+.2f} s</td><td>{v["candidate_invalid"]}</td></tr>' for s,v in comparisons.items())
    review.write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Human Fly — biomechanics training review</title><style>body{{font:17px/1.6 system-ui;max-width:1100px;margin:3rem auto;padding:0 1rem;background:#10191f;color:#e0edf4}}a{{color:#74ddce}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:.6rem;border-bottom:1px solid #354650}}img{{max-width:100%;background:white}}small{{color:#b6c8d0}}</style>
<h1>Biomechanics training review</h1><p>Two completed learning experiments; the retained 300k fly controller remains selected. Neither candidate passed all physical gates.</p>
<p><a href="{link(args.output/'index.html')}">Open the {len(selection)}-run interactive viewer</a> · <a href="{link(Path('docs/progress.md').resolve())}">Progress log</a></p>
<p>The centroidal PPO candidate reduced calm survival from 5/6 to 2/6. The impulse-data continuation passed its initial screen, then regressed on repeated gentle pushes in the wider comparison below. These are reused development starts, not final-test scores. Survival through 16 seconds alone is not established recovery.</p>
<h2>All ten matched starts per scenario</h2><table><thead><tr><th>Scenario</th><th>Retained 300k</th><th>Impulse-data 310k</th><th>Mean time gain before fall/invalid</th><th>Candidate invalid</th></tr></thead><tbody>{table}</tbody></table>
<p><a href="{link(args.pilots[-1]/'review.json')}">Complete paired results and gates</a> · <a href="{link(args.pilots[0]/'report.json')}">PPO screen</a>. The viewer includes both gains and regressions, with conventional-teacher examples separately labelled. Recorded falls retain their aftermath unless invalid physics ends the recording.</p>
<h2>Measured force and momentum</h2><p>These plots show conventional human-teacher trials, not learned fly recovery. Contact loads retain their earlier solver timestamp; regional momentum does not establish causal arm benefit.</p>
<figure><img src="{link(Path('artifacts/biomechanics/impulse-mechanics-20261101/lateral-equal-impulse.png'))}" alt="Matched 100 N short and 20 N longer lateral pushes, with momentum growth and falls"><figcaption>Equal 10 N·s lateral impulses: both selected teacher trials fall.</figcaption></figure>
<figure><img src="{link(Path('artifacts/biomechanics/impulse-mechanics-20261101/back-short-and-sustained.png'))}" alt="Short and sustained back pushes, recorded COM velocity, angular momentum and foot loads"><figcaption>Back jab and sustained back shove: selected qualified teacher examples.</figcaption></figure>
<p><small>Native 700-muscle physics. No kinematic playback used for evaluation. Legacy final-test seeds were not used for selection. All selected motion is replayed from saved physical states.</small></p></html>''')
    subprocess.run([sys.executable,'-B','-m','human_fly.three_export','--runs',str(config),'--output',str(args.output),
        '--body','full','--hide-tendons','--review',str(review)],check=True)
    subprocess.run(['node','scripts/check_fullbody_viewer.mjs',str(args.output)],check=True)
    print(json.dumps({'viewer':str(args.output/'index.html'),'runs':len(selection),
        'scope':'Selected actual physical traces, with explicit teacher/candidate/baseline labels. Complete evaluation tables remain in each pilot report.'}),flush=True)


if __name__=='__main__':main()
