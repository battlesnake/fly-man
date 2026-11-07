"""Saved privileged-teacher feasibility baseline beside the first declared students."""
import argparse
import json
from pathlib import Path
import subprocess

from scripts import build_common_student_review as common
from scripts.continue_common_teacher_review import verify, RECEIPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pause-sha256')
    parser.add_argument('--hold-sha256')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Preserve existing postprocessing')
    folder = verify()
    report = json.loads((folder/'report.json').read_text())
    identity = json.loads((folder/'identity.json').read_text())
    qualification = Path('artifacts/verification/common-teacher-review-20261106/report.json')
    q = json.loads(qualification.read_text())
    assert q['passed'] and q['physical_decisions'] == 24
    checked = json.loads((qualification.parent/'completion-verified.json').read_text())
    assert checked['passed'] and checked['normal_scope_exit']
    assert checked['qualification_sha256'] == common.digest(qualification)
    # Saved case identities retain their historical operational markers. Current
    # markers gate this read-only rendering job, not a new teacher simulation.
    assert identity['pause_sha256'] == q['pause_sha256']
    if (args.pause_sha256 is None) != (args.hold_sha256 is None):
        raise ValueError('Supply both current operational marker hashes or neither')
    current_markers = (q['pause_sha256'] if args.pause_sha256 is None else
        {'ops/work-paused.md': args.pause_sha256, 'ops/gpu-hold.md': args.hold_sha256})
    for path, expected in current_markers.items():
        assert common.digest(path) == expected, path
    for key in ('source_sha256', 'prior_source_sha256'):
        for path, expected in q[key].items():
            assert common.digest(path) == expected, path
    assert not (folder/'failure.json').exists()
    assert report['complete'] and report['completed_cases'] == 500
    assert report['identity'] == identity and identity['privileged_teacher']
    assert identity['qualification_sha256'] == common.digest(qualification)
    assert identity['cases_sha256'] == common.digest(common.MATRIX)
    assert report['optimizer_updates'] == report['fitting_rows'] == 0
    cases = json.loads(common.MATRIX.read_text())['cases']
    rows = [common.completed_case(folder/'cases'/c['id'], c, identity) for c in cases]
    assert len(rows) == 500
    assert sum(r['teacher_calls'] for r in rows) == report['all_teacher_calls']
    assert sum(r['teacher_chart_error'] is not None for r in rows) == report['teacher_chart_cases']
    reviews = {'teacher-privileged': dict(folder=folder, report=report, rows=rows,
        by_id={r['case']['id']: r for r in rows})}
    # Fixed first declared seed/dose, selected before this baseline completes.
    for kind in ('graph', 'mlp', 'gru'):
        run = f'{kind}-160000-61106111'
        reviews[run] = common.read_review(common.ROOT/'runs'/run/'training')
    common.LABELS['teacher'] = 'Privileged teacher'
    common.COLORS['teacher'] = '#e3c65d'
    selected = common.select_cases(reviews)
    chart = sorted(r['case']['id'] for r in rows if r['teacher_chart_error'] is not None)
    if chart:
        selected.setdefault(chart[0], []).append('first teacher chart failure, including post-fall events')
    before_fall = sorted(r['case']['id'] for r in rows if r['outcome']['reason'] == 'teacher_chart')
    if before_fall:
        selected.setdefault(before_fall[0], []).append('first teacher chart adverse outcome before a physical fall')
    clips = []
    for cid in selected:
        for run, review in reviews.items():
            clip = common.clip_for(run, review, cid, args.output)
            if run.startswith('teacher-'):
                row = review['by_id'][cid]
                clip['controlLabel'] = ('Privileged teacher: reference timing and poses; no pose writes or root assistance. '
                    f"Post-fall held-command ticks: {row['post_fall_held_ticks']}; teacher chart event: "
                    f"{row['teacher_chart_error']}. Forward progress {row['forward_progress_m']:.2f} m.")
            assert (args.output/clip['report']).resolve().is_file()
            clips.append(clip)
    args.output.mkdir(parents=True, exist_ok=False)
    common.figures(reviews, args.output)
    subprocess.run(['web/viewer/node_modules/.bin/esbuild', 'web/viewer/mocap.js', '--bundle',
        '--format=iife', '--target=chrome110', '--minify', '--outfile='+str(args.output/'viewer.js')], check=True)
    columns = ''.join(f'<th>{common.LABELS[r.split("-")[0]]}</th>' for r in reviews)
    table = ''
    outcomes = {}
    for condition in common.CONDITIONS:
        cells = []
        for run, review in reviews.items():
            s = review['report']['conditions'][condition]
            cr = [r for r in review['rows'] if r['case']['condition'] == condition]
            chart_count = sum(r.get('teacher_chart_error') is not None for r in cr)
            invalid_count = sum(r['invalid'] is not None for r in cr)
            m = s['estimates']['restricted_mean_seconds']
            cells.append(f'<td>{s["survivors"]}/100 at 30 s; {invalid_count} invalid; {chart_count} chart events'
                f'<br>mean {m["mean"]:.2f} s [{m["cluster_percentile_95"][0]:.2f}, {m["cluster_percentile_95"][1]:.2f}]</td>')
            outcomes.setdefault(run, {})[condition] = dict(survivors=s['survivors'],
                invalids=invalid_count, chart_events=chart_count, failure_free_seconds=m)
        table += f'<tr><th>{condition}</th>'+''.join(cells)+'</tr>'
    charts = ''.join('<svg'+(args.output/name).read_text().split('<svg', 1)[1].split('</svg>')[0]+'</svg>'
        for name in ('survival.svg', 'outcomes.svg'))
    page = Path('web/viewer/common-review.html').read_text()
    old = 'Same teaching data, training exposure, physical starts and disturbances. These are unassisted muscle-driven endpoint runs. The MLP and recurrent models are diagnostic controls. No teacher clock, reference poses or online teacher is used.'
    assert old in page
    page = page.replace(old, 'Same physical starts and disturbances. The PRIVILEGED TEACHER receives reference timing and poses; students do not. This is a feasibility baseline, not a fair architecture comparison. Students are the first declared 160k-row seed (61106111), not selected best models. All runs use muscle forces without pose writes or root assistance.')
    page = page.replace('with numerical-invalid examples if present.', 'with numerical-invalid and teacher-chart examples if present. Chart events before a fall are adverse outcomes; held commands after a fall only preserve its tail.')
    page = page.replace('<a href="paired-differences.json">Paired source-cluster differences</a>',
        '<a href="outcome-summary.json">Outcomes and separate chart-event counts</a>')
    page = page.replace('Human Fly · Matched students', 'Human Fly · Privileged teacher baseline')
    replacements = dict(TITLE='Privileged teacher and phase-free students',
        TABLE=f'<table><thead><tr><th>Condition</th>{columns}</tr></thead><tbody>{table}</tbody></table>',
        CHARTS=charts, DATA=json.dumps(dict(kind='physical', clips=clips), separators=(',', ':')).replace('</', '<\\/'),
        BUNDLE=(args.output/'viewer.js').read_text())
    for key, value in replacements.items():
        page = page.replace('__'+key+'__', value)
    (args.output/'index.html').write_text(page)
    (args.output/'outcome-summary.json').write_text(json.dumps(outcomes, indent=2)+'\n')
    receipt = dict(completed=True, clips=len(clips), selection=selected,
        new_physical_decisions=0, actor_inference=0, teacher_calls=0, optimizer_updates=0,
        privileged_teacher=True, selected_student_seed=61106111, selected_student_dose=160000,
        source_reports={str(r['folder']/'report.json'): common.digest(r['folder']/'report.json') for r in reviews.values()},
        source_sha256={p: common.digest(p) for p in [__file__, 'scripts/build_common_student_review.py',
            'web/viewer/common-review.html', 'web/viewer/mocap.js', 'web/viewer/mechanics.js', str(RECEIPT)]},
        clip_cases=[dict(run=c['run'], case=c['caseId'], survived=c['passed'], fall_time=c['fallTime']) for c in clips],
        historical_markers=q['pause_sha256'], current_markers=current_markers,
        scope='Saved development feasibility baseline; privileged reference access, no fair architecture or recovery attribution.')
    for path, expected in current_markers.items():
        assert common.digest(path) == expected, path
    (args.output/'build.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(dict(completed=True, clips=len(clips), visual_inspection_pending=True)), flush=True)


if __name__ == '__main__':
    main()
