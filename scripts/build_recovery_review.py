"""Review complete candidate tables and selected matched physical recordings."""
import argparse
import html
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(Path(path).read_text())


def admission_table(evidence):
    screen=evidence['physical_screen'];rows=[]
    for name in ('calm','sequence-0.1'):
        old,new=screen['baseline'][name],screen['candidate'][name]
        alive=lambda row:row['trials']-row['falls']-row['invalid']
        cells=(name,f'{alive(old)}/{old["trials"]}',f'{alive(new)}/{new["trials"]}',
            f'{old["mean_pre_fall_seconds"]:.2f} → {new["mean_pre_fall_seconds"]:.2f} s',
            f'{screen["motion"][name]["baseline"]["mean_episode_stable_fraction"]:.3f} → {screen["motion"][name]["candidate"]["mean_episode_stable_fraction"]:.3f}')
        rows.append('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in cells)+'</tr>')
    return '<p>Initial physical screen against the qualified supervised initializer:</p><table><tr><th>Scenario</th><th>Initializer survivors</th><th>RL survivors</th><th>Mean pre-fall duration</th><th>Stable fraction</th></tr>'+''.join(rows)+'</table>'


def duration(metrics):
    end = metrics['simulation_seconds']
    for key in ('physical_fall', 'invalid_transition'):
        detail = metrics.get(key)
        if detail:
            end = min(end, detail.get('time', detail.get('last_valid_time', end)))
    return end


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilots', type=Path, nargs='+', required=True)
    p.add_argument('--labels', nargs='+', required=True)
    p.add_argument('--corrections', type=Path)
    p.add_argument('--mechanics', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--review', type=Path, required=True)
    p.add_argument('--candidate-first',action='store_true',help='Open each matched pair on its candidate, keeping the parent alongside it')
    p.add_argument('--initializer-review',type=Path,help='Additional fixed-endpoint comparison with its supervised initializer')
    args = p.parse_args()
    if len(args.pilots) != len(args.labels):
        p.error('One explicit label per pilot is required')
    args.review.parent.mkdir(parents=True, exist_ok=False)
    selection, sections = [], []
    initializer_review = read(args.initializer_review) if args.initializer_review else None

    def link(path):
        return html.escape(os.path.relpath(path, args.review.parent), quote=True)

    def add(path, label, group, reason):
        if any(r['path'] == str(path) for r in selection):
            return
        m = read(path/'metrics.json')
        if m['physical_fall']:
            reason += f" Fall at {m['physical_fall']['time']:.2f} s; {m['simulation_seconds']-m['physical_fall']['time']:.2f} s of aftermath recorded."
        else:
            reason += f" No detected fall through {m['simulation_seconds']:.2f} s."
        if m['invalid_transition']:
            reason += ' Invalid physics censors the remainder.'
        selection.append({'path': str(path), 'label': label, 'group': group, 'reason': reason})

    for pilot, label in zip(args.pilots, args.labels):
        screen = read(pilot/'report.json')
        expanded = (pilot/'review.json').exists()
        report = read(pilot/'review.json') if expanded else screen
        baseline = Path(report['baseline_reused'])
        candidate = pilot/('expanded-development/candidate' if expanded else 'development')
        passed = report['development_candidate_qualified'] if expanded else report['screening_passed']
        stage = 'Expanded development review' if expanded else 'Initial development screen'
        status = f'{stage}: {"passed" if passed else "failed"}'
        impact_report = pilot/('impact-review.json' if expanded else 'impact-admission.json')
        if impact_report.exists():
            impact = read(impact_report)
            impact_passed = impact['qualified'] if expanded else impact['admitted']
            status += f'; separate force-cued {"review" if expanded else "admission"}: {"passed" if impact_passed else "failed"}'
        stability_report=pilot/'stability-admission.json'
        if stability_report.exists():
            stability=read(stability_report)
            status+='; physical stability admission: '+('passed' if stability['admitted'] else 'failed')
        if initializer_review and initializer_review['checkpoint_sha256']==screen['checkpoint_sha256']:
            status += '; recovery gain over supervised initializer: '+('passed' if initializer_review['qualified'] else 'not established')
        pairs = []
        for m in read(candidate/'results.json'):
            relative = Path(m['scenario'])/f'seed-{m["seed"]}'
            old = read(baseline/relative/'metrics.json')
            pairs.append((duration(m)-duration(old), str(relative), m))
        chosen = [('largest duration gain', max(pairs)), ('largest duration loss', min(pairs))]
        calm = [row for row in pairs if row[2]['scenario'] == 'calm']
        gentle = [row for row in pairs if row[2]['scenario'] == 'sequence-1.0']
        if calm:
            chosen.append(('least-preserved calm start', min(calm)))
            calm_survivors=[row for row in calm if row[2]['physical_fall'] is None and row[2]['invalid_transition'] is None]
            if calm_survivors:
                chosen.append(('longest calm survivor, lower pose error breaks ties',max(calm_survivors,
                    key=lambda row:(duration(row[2]),-row[2]['mean_pose_mae']))))
                chosen.append(('largest pose deviation among calm survivors',max(calm_survivors,
                    key=lambda row:row[2]['mean_pose_mae'])))
        if gentle:
            chosen.append(('least-preserved gentle sequence', min(gentle)))
        if expanded:
            for scenario in ('shoulder-right-jab','back-shove'):
                strong=[row for row in pairs if row[2]['scenario']==scenario]
                if strong:
                    # Always expose short/long strong-pulse evidence, even when
                    # the largest duration gain belongs to an easier sequence.
                    chosen.append(('best observed '+scenario,max(strong,key=lambda row:(
                        row[2]['physical_fall'] is None and row[2]['invalid_transition'] is None,
                        row[2]['recovery']['classification']=='recovered_through_observation_horizon',row[0]))))
        for reason, (gain, relative, m) in chosen:
            description = f'Selected {reason} among {len(pairs)} complete comparison trials. Candidate-minus-parent pre-fall/invalid duration: {gain:+.2f} s. {status}. No extra-step claim.'
            ordered=((candidate,label),(baseline,'Retained parent')) if args.candidate_first else ((baseline,'Retained parent'),(candidate,label))
            for root, name in ordered:
                add(root/relative, f'{name} · {m["scenario"]} · {m["seed"]}', label+' matched comparison', description)
        table = []
        if expanded:
            for scenario, row in report['comparisons'].items():
                n = len(row['pairs'])
                table.append((scenario, row['baseline_survivors'], row['candidate_survivors'], n,
                              row['mean_paired_prefall_gain_seconds'], row['candidate_invalid']))
        else:
            for scenario, row in report['candidate'].items():
                old = report['baseline'][scenario]
                current=[r[2] for r in pairs if r[2]['scenario']==scenario]
                previous=[read(baseline/scenario/f'seed-{r["seed"]}'/'metrics.json') for r in current]
                survives=lambda r:r['physical_fall'] is None and r['invalid_transition'] is None
                table.append((scenario, sum(map(survives,previous)), sum(map(survives,current)),
                    row['trials'], row['mean_pre_fall_seconds']-old['mean_pre_fall_seconds'], row['invalid']))
        cells = ''.join(f'<tr><td>{html.escape(s)}</td><td>{a}/{n}</td><td>{b}/{n}</td><td>{delta:+.3f} s</td><td>{invalid}</td></tr>'
                        for s, a, b, n, delta, invalid in table)
        sections.append(f'<h2>{html.escape(label)}</h2><p><strong>{status}</strong>. '
            f'<a href="{link(pilot/("review.json" if expanded else "report.json"))}">All paired results and decision gates</a>.</p>'
            '<table><thead><tr><th>Scenario</th><th>Retained parent</th><th>Candidate</th><th>Mean pre-fall time change</th><th>Invalid trials</th></tr></thead>'
            f'<tbody>{cells}</tbody></table>')
        if impact_report.exists():
            readout = pairs[0][2].get('actor_balance_feature_version') == 'graph-impact-readout-v1'
            route = 'an adjustment driven by the fly graph\'s output features' if readout else 'extra balance input through the fly graph'
            sections.append(f'<p>This branch uses measured external load to activate {route}. '
                'Original gait weights are frozen; this is additional load sensing, not vision-only recovery. '
                f'<a href="{link(impact_report)}">Separately predeclared force-cued gates and exact calm comparisons</a>. '
                'Neither this page nor a gate pass automatically promotes a checkpoint.</p>')
        if stability_report.exists():
            sections.append('<p>This candidate adds an always-active correction from fly-graph output activity. '
                'It can alter calm movement to improve balance; the earlier force-cued branch remains frozen. '
                'Physical walking and recovery determine acceptance. '
                f'<a href="{link(stability_report)}">Predeclared physical stability admission</a>.</p>')
        diagnostics=pilot/'training-diagnostics.png'
        if diagnostics.exists():
            sections.append('<p><a href="'+link(diagnostics)+'">Training progress plots</a> · '
                '<a href="'+link(pilot/'training-diagnostics.svg')+'">Download vector plots</a>. '
                'These show noisy training episodes and optimizer diagnostics; matched physical tests above determine improvement.</p>')
        exposure=pilot/'training-exposure.json'
        teaching=pilot/'teaching-fit.png'
        if teaching.exists():
            sections.append('<p>This candidate fits independently replayed offline recovery teaching examples through the graph. '
                f'<a href="{link(teaching)}">Fit diagnostics</a> · <a href="{link(pilot/"teaching-fit.svg")}">Vector plots</a>. '
                'The original gait and load-triggered branch stay frozen. Lower fitting error is not evidence of recovery.</p>')
        if exposure.exists():
            evidence=read(exposure);pulse_groups=evidence['pulse_groups']['index']
            counts=', '.join(f'pulse {int(index)+1}: {row["full"]}/{row["planned"]} fully applied' for index,row in pulse_groups.items())
            sections.append('<p>Recorded training exposure: '+html.escape(counts)+'. '
                'A fall can prevent later pulses from being reached. '
                f'<a href="{link(exposure)}">Complete exposure counts and measured impulses</a>.</p>')

    if initializer_review:
        relative=initializer_review
        sections.append('<h2>Did RL improve on its supervised initializer?</h2>'
            '<p>The RL candidate must preserve and improve the fit it started from. Its initializer already improves on original 300k; inheriting that gain is not evidence of additional RL learning. '
            f'<strong>{"Passed" if relative["qualified"] else "Further recovery gain not established"}</strong>. '
            f'<a href="{link(args.initializer_review)}">Paired results and criteria</a>.</p>')
        if relative.get('comparisons'):
            cells=''.join('<tr>'+''.join(f'<td>{html.escape(str(value))}</td>' for value in (
                name,f'{row["baseline_survivors"]}/{len(row["pairs"])}',f'{row["candidate_survivors"]}/{len(row["pairs"])}',
                f'{row["mean_paired_prefall_gain_seconds"]:+.3f} s',', '.join(map(str,row['lost_survivor_seeds'])) or 'none'))+'</tr>'
                for name,row in relative['comparisons'].items())
            sections.append('<table><tr><th>Scenario</th><th>Supervised initializer</th><th>RL candidate</th><th>Mean pre-fall time change</th><th>Lost initializer survivors</th></tr>'+cells+'</table>')
        elif relative.get('reason'):sections.append('<p>'+html.escape(relative['reason'])+'</p>')
        initial=args.initializer_review.parent/'stability-admission.json'
        if not relative.get('comparisons') and initial.exists():sections.append(admission_table(read(initial)))

    if args.corrections:
        root = args.corrections
        summary, results = read(root/'summary.json'), read(root/'results.json')
        by_key = {(r['scenario'], r['seed'], r['branch']): r for r in results}
        comparisons = []
        for row in results:
            if row['branch'] == 'baseline':
                continue
            old = by_key[row['scenario'], row['seed'], 'baseline']
            end = lambda r: min(r['seconds'], (r['fall'] or {}).get('time', r['seconds']), (r['invalid'] or {}).get('time', r['seconds']))
            comparisons.append((bool(row['useful_correction']), end(row)-end(old), row['scenario'], row['seed']))
        selected=[('best qualified/duration correction', max(comparisons)), ('unsuccessful or least-helpful correction', min(comparisons))]
        lateral=[row for row in comparisons if row[0] and row[2].startswith('right-')]
        if lateral:selected.append(('qualified lateral correction',max(lateral)))
        for description, item in selected:
            _, _, scenario, seed = item
            for branch, name in [('baseline', 'Pure retained fly'), ('early', 'Fly → teacher at 40 ms'), ('late', 'Fly → teacher at 200 ms')]:
                row = by_key[scenario, seed, branch]
                reason = f'Selected {description}. Training-only diagnostic. Full survival and final stability: {row["physical_qualification"]}.'
                if branch != 'baseline':
                    reason += ' Teacher takes all muscle commands after the marked intervention; this is not learned fly recovery.'
                add(root/branch/scenario/f'seed-{seed}', f'{name} · {scenario} · {seed}', 'Early correction feasibility', reason)
        sections.append(f'<h2>Teacher correction from fly-reached states</h2><p>{summary["trials"]} recorded training trials; '
            f'{summary["qualified_corrections"]} useful correction episodes across {len(summary["qualified_starts"])} starts. '
            'A useful example requires full 16-second survival, two final stable seconds, and a matched fly baseline that fails those criteria. '
            f'<a href="{link(root/"summary.json")}">Complete diagnostic counts</a> · <a href="{link(root/"results.json")}">Every outcome</a>.</p>'
            '<p>The teacher takes over 40 or 200 ms after a scheduled push. The viewer marks the intervention and shows who controls the body. '
            'These episodes are potential training data, not successful fly-controller evaluations.</p>')

    if args.mechanics:
        mechanics=read(args.mechanics/'report.json')
        for row in mechanics['cases']:
            add(Path(row['calm']),f'Calm {row["branch"]} control · {row["seed"]}',
                'Matched calm intervention controls',
                'Same controller takeover schedule as its selected pushed counterpart. Matched initial state and pre-push prefix verified; training-only diagnostic.')
        sections.append('<h2>Measured correction mechanics</h2>'
            '<p>Two selected teacher rescues have matched calm controls with the same takeover timing. '
            'The plots show momentum, signed arm/trunk/leg contributions, foot loads and strictly qualified landing positions. '
            'These measurements describe teacher intervention, not a new fly skill.</p>'
            f'<p><a href="{link(args.mechanics/"mechanics-push-zoom.png")}">Push and correction close-up</a> · '
            f'<a href="{link(args.mechanics/"mechanics.png")}">Complete traces</a> · '
            f'<a href="{link(args.mechanics/"report.json")}">All six matched contact comparisons</a></p>')

    config = args.review.parent/'selected-runs.json'
    config.write_text(json.dumps(selection, indent=2)+'\n')
    retained = read('configs/retained-controller.json')
    args.review.write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Human Fly — recovery experiments</title><style>body{{font:17px/1.6 system-ui;max-width:1100px;margin:3rem auto;padding:0 1rem;background:#10191f;color:#e0edf4}}a{{color:#74ddce}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:.6rem;border-bottom:1px solid #354650}}small{{color:#b6c8d0}}</style>
<h1>Recovery experiments</h1><p><a href="{link(args.output/'index.html')}">Open the {len(selection)}-run interactive viewer</a> · <a href="{link(Path('docs/progress.md'))}">Progress log</a></p>
<p>Selected gains and failures are paired with the retained controller. The tables include every completed development trial in each comparison. These reused development starts are separate from final testing.</p>
{''.join(sections)}
<h2>Inspect the mechanics</h2><p>Use fixed, chase or orbit cameras, scrub through the force markers, and inspect foot loads, horizontal momentum error and angular momentum. For runs with aligned measurements, the arm/trunk/leg charts show signed contributions about the whole-body centre of mass. Their sum is the whole-body total; arm motion alone does not establish successful recovery.</p>
<p>Falls include their recorded aftermath unless invalid physics ends the trace. Survival through 16 seconds does not by itself establish regained balance or an extra recovery step.</p>
<p><small>Retained checkpoint at export: {html.escape(retained['checkpoint'])}. Motor commands in pure-fly trials traverse the fixed fly graph. Teacher interventions are labelled separately. Replays use saved physical states.</small></p></html>''')
    subprocess.run([sys.executable, '-B', '-m', 'human_fly.three_export', '--runs', str(config), '--output', str(args.output),
        '--body', 'full', '--hide-tendons', '--review', str(args.review)], check=True)
    subprocess.run(['node', 'scripts/check_fullbody_viewer.mjs', str(args.output)], check=True)
    print(json.dumps({'viewer': str(args.output/'index.html'), 'review': str(args.review), 'runs': len(selection)}), flush=True)


if __name__ == '__main__':
    main()
