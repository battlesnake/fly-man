"""Plot and render only the complete saved task review; never load actor tensors."""
import argparse
import html
import json
import os
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from human_fly.common_evaluation import CONDITIONS, clustered_summary
from human_fly.sequence_bank import write_json
from human_fly.task_evaluation import QUAL as EVALUATION_QUAL, ROOT, completed_task_case, require_complete
from human_fly.task_replay import digest
from human_fly.task_run import load_spec
from scripts.build_common_student_review import clip_for

QUAL = Path('artifacts/verification/task-review-viewer-20261107')
SOURCES = ('scripts/build_native_task_review.py', 'scripts/qualify_task_review_viewer.py',
           'tests/test_task_review_viewer.py', 'web/viewer/task-review.html',
           'web/viewer/mechanics.js', 'web/viewer/mocap.js', 'web/viewer/task-commands.test.mjs',
           'scripts/check_mocap_preview.mjs', 'scripts/build_common_student_review.py',
           'ops/task-review-viewer-20261107.md')
STRATA = tuple(('walk', c) for c in CONDITIONS) + (('stop', 'calm'), ('slow', 'calm'))


def require_review(report, identity, endpoint, *, spec_sha, matrix_sha, qualification_sha):
    if (not report.get('complete') or report.get('completed_cases') != 700
            or report.get('target_cases') != 700 or report.get('teacher_queries') != 0):
        raise ValueError('Require the complete700-case task review without teacher queries')
    if (report.get('identity') != identity or identity.get('spec_sha256') != spec_sha
            or identity.get('cases_sha256') != matrix_sha
            or identity.get('qualification_sha256') != qualification_sha
            or identity.get('checkpoint_sha256') != endpoint['checkpoint_artifacts']['learner.pt']):
        raise ValueError('Task review identity or checkpoint differs')


def read_review():
    folder = ROOT / 'development'
    if (folder / 'failure.json').exists(): raise ValueError('Preserve failed review')
    load_spec(ROOT / 'spec.json')
    qualified = json.loads((EVALUATION_QUAL / 'report.json').read_text())
    verified = json.loads((EVALUATION_QUAL / 'verified.json').read_text())
    if not qualified['passed'] or not verified['passed'] or digest(EVALUATION_QUAL / 'report.json') != verified['report_sha256']:
        raise ValueError('Task evaluation qualification differs')
    for p, sha in qualified['source_sha256'].items():
        if digest(p) != sha: raise ValueError(f'Evaluation source changed: {p}')
    if digest(EVALUATION_QUAL / 'cases.json') != qualified['cases_sha256']:
        raise ValueError('Sealed cases changed')
    report = json.loads((folder / 'report.json').read_text())
    identity = json.loads((folder / 'identity.json').read_text())
    training = Path(identity['training'])
    if training.parent.resolve() != (ROOT / 'segments').resolve() or (training / 'failure.json').exists():
        raise ValueError('Wrong or failed training segment')
    endpoint = json.loads((training / 'result.json').read_text())
    require_complete(endpoint, json.loads((training / 'verified.json').read_text()),
                     spec_sha=digest(ROOT / 'spec.json'), result_sha=digest(training / 'result.json'))
    if digest(training / 'learner.pt') != endpoint['checkpoint_artifacts']['learner.pt']:
        raise ValueError('Completed checkpoint changed')
    require_review(report, identity, endpoint, spec_sha=digest(ROOT / 'spec.json'),
                   matrix_sha=qualified['cases_sha256'], qualification_sha=digest(EVALUATION_QUAL / 'report.json'))
    if identity['source_sha256'] != qualified['source_sha256']:
        raise ValueError('Reviewer source identity differs')
    cases = json.loads((EVALUATION_QUAL / 'cases.json').read_text())['cases']
    if len(cases) != 700: raise ValueError('Wrong case count')
    rows = [completed_task_case(folder / 'cases' / c['id'], c, identity) for c in cases]
    summaries = summarize(rows)
    for (group, condition), summary in summaries.items():
        saved = report['walk_conditions'][condition] if group == 'walk' else report['calm_commands'][group]
        if summary != saved: raise ValueError('Saved task summary differs from checksummed cases')
    return dict(folder=folder, report=report, rows=rows, summaries=summaries,
                by_id={r['case']['id']: r for r in rows}, identity=identity)


def summarize(rows):
    result = {}
    if len(rows) != 700 or len({r['case']['id'] for r in rows}) != 700:
        raise ValueError('Require700 unique task cases')
    for group, condition in STRATA:
        subset = [r for r in rows if (r['case']['task_group'], r['case']['condition']) == (group, condition)]
        if len(subset) != 100: raise ValueError('Require100 cases per command/condition stratum')
        result[group, condition] = clustered_summary(subset)
    return result


def select_cases(rows):
    """Descriptive examples; any calm selection includes all three matched commands."""
    selected = {}
    for group, condition in STRATA:
        subset = [r for r in rows if (r['case']['task_group'], r['case']['condition']) == (group, condition)]
        survivors = sorted(r['case']['id'] for r in subset if not r['outcome']['event'])
        falls = sorted((-r['outcome']['time'], r['case']['id']) for r in subset if r['outcome']['reason'] == 'physical_fall')
        invalids = sorted(r['case']['id'] for r in subset if r['invalid'] is not None)
        for items, reason in ((survivors, 'first survivor'), ([x[1] for x in falls], 'longest physical fall'),
                              (invalids, 'first invalid')):
            if items: selected.setdefault(items[0], []).append(f'{group}/{condition}: {reason}')
    by_id = {r['case']['id']: r for r in rows}
    originals = {by_id[c]['case']['original_case_id'] for c in selected if by_id[c]['case']['condition'] == 'calm'}
    for row in rows:
        c = row['case']
        if c['condition'] == 'calm' and c['original_case_id'] in originals:
            selected.setdefault(c['id'], []).append('matched calm start across stop/slow/walk commands')
    return dict(sorted(selected.items()))


def task_clip(review, case_id, output):
    row = review['by_id'][case_id]
    clip = clip_for('graph-task', review, case_id, output)
    group, condition = row['case']['task_group'], row['case']['condition']
    goal = row['case']['task_velocity']
    clip.update(category=f'{group} · {condition}', commandedVelocity=[*goal, 0.],
                report=os.path.relpath(review['folder'] / 'cases' / case_id / 'task-metrics.json', output),
                controlLabel=f'Fly graph; command {goal} m/s. No teacher/reference/assistance. '
                             f'Commanded COM velocity error {row["mean_com_velocity_error_m_s"]:.3f} m/s.')
    return clip


def figures(summaries, output, *, engineering=False):
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout='constrained')
    labels = [f'{g}\n{c}' for g, c in STRATA]
    for axis, key in zip(axes.flat, STRATA):
        curve = summaries[key]['survival']['curve']
        axis.step([0] + [r['time'] for r in curve] + [30],
                  [1] + [r['survival'] for r in curve] + [curve[-1]['survival']], where='post')
        axis.set(title='/'.join(key), xlabel='Seconds', ylabel='Failure-free survival', xlim=(0,30), ylim=(0,1.03))
        axis.grid(alpha=.2)
    axes.flat[-1].axis('off')
    prefix = 'ENGINEERING DISPLAY FIXTURE · synthetic counts\n' if engineering else ''
    fig.suptitle(prefix + '100 cases per stratum · physical falls and invalids are adverse outcomes')
    for ext in ('png', 'svg'): fig.savefig(output / f'survival.{ext}', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout='constrained')
    for axis, (key, label) in zip(axes, [('restricted_mean_seconds', 'Mean failure-free time (s)'),
            ('mean_com_velocity_error_m_s', 'Error against actual COM velocity command (m/s)'),
            ('forward_progress_m', 'Pelvis forward displacement (m; not a task score)')]):
        estimates = [summaries[s]['estimates'][key] for s in STRATA]
        x = np.arange(len(STRATA)); bounds = np.asarray([e['cluster_percentile_95'] for e in estimates])
        axis.vlines(x, bounds[:,0], bounds[:,1], color='#287e70')
        axis.scatter(x, [e['mean'] for e in estimates], color='#287e70')
        axis.set(xticks=x, xticklabels=labels, ylabel=label); axis.grid(axis='y', alpha=.2)
    fig.suptitle(prefix + 'Pointwise95% source-cluster intervals · ten families · one fixed endpoint; no recovery claim')
    for ext in ('png', 'svg'): fig.savefig(output / f'outcomes.{ext}', dpi=150)
    plt.close(fig)


def render_page(output, clips, *, title, explanation, table='', charts=''):
    subprocess.run(['web/viewer/node_modules/.bin/esbuild', 'web/viewer/mocap.js', '--bundle', '--format=iife',
                    '--target=chrome110', '--minify', '--outfile=' + str(output / 'viewer.js')], check=True, timeout=60)
    page = Path('web/viewer/task-review.html').read_text()
    replacements = dict(TITLE=html.escape(title), EXPLANATION=html.escape(explanation), TABLE=table, CHARTS=charts,
                        DATA=json.dumps(dict(kind='physical', taskCommands=True, clips=clips), separators=(',', ':')).replace('</', '<\\/'),
                        BUNDLE=(output / 'viewer.js').read_text())
    for key, value in replacements.items(): page = page.replace('__' + key + '__', value)
    (output / 'index.html').write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'development' / 'viewer')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / 'development').resolve()):
        raise ValueError('Task viewer output must stay within its development root')
    if args.output.exists(): raise ValueError('Preserve completed or partial output; no automatic repeat')
    qualified = json.loads((QUAL / 'report.json').read_text())
    verified = json.loads((QUAL / 'verified.json').read_text())
    if not qualified['passed'] or not verified['passed'] or digest(QUAL / 'report.json') != verified['report_sha256']:
        raise ValueError('Viewer qualification unverified')
    for p, sha in qualified['source_sha256'].items():
        if digest(p) != sha: raise ValueError(f'Viewer source changed: {p}')
    review = read_review()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        figures(review['summaries'], args.output)
        selected = select_cases(review['rows'])
        clips = [task_clip(review, case, args.output) for case in selected]
        cells = ''
        for key in STRATA:
            s = review['summaries'][key]; m = s['estimates']['restricted_mean_seconds']
            cells += f'<tr><th>{" / ".join(key)}</th><td>{s["survivors"]}/100</td><td>{s["invalid_trials"]}</td><td>{m["mean"]:.3f} s</td></tr>'
        table = '<table><tr><th>Command / condition</th><th>30s survivors</th><th>Invalids</th><th>Failure-free mean</th></tr>' + cells + '</table>'
        charts = ''.join('<svg' + (args.output / name).read_text().split('<svg',1)[1].split('</svg>')[0] + '</svg>' for name in ('survival.svg', 'outcomes.svg'))
        render_page(args.output, clips, title='Fly graph task endpoint · stop, slow and walk',
                    explanation='One complete fresh100k-transition task learner. All700 cases determine outcomes; selected clips are descriptive examples, not a random sample. No intermediate selection or motor promotion.', table=table, charts=charts)
        write_json(args.output / 'build.json', dict(completed=True, clips=len(clips), selection=selected,
            new_physical_decisions=0, actor_inference=0, optimizer_updates=0, visual_inspection_pending=True,
            source_sha256={p: digest(p) for p in SOURCES}, identity=review['identity'],
            review_sha256=digest(review['folder'] / 'report.json'),
            case_receipt_sha256={r['case']['id']: digest(review['folder'] / 'cases' / r['case']['id'] / 'receipt.json') for r in review['rows']}))
        print(json.dumps(dict(completed=True, clips=len(clips), output=str(args.output))))
    except BaseException as exc:
        write_json(args.output / 'failure.json', dict(error=repr(exc), automatic_retry=False))
        raise


if __name__ == '__main__': main()
