"""Build the local articulated-body viewer and a small synchronized video review."""
import argparse
import html
import json
import os
from pathlib import Path
import subprocess
import sys

from human_fly.runtime import ROOT
from hashlib import sha256


def run(module,*args):
    subprocess.run([sys.executable,'-u','-B','-m',module,*map(str,args)],check=True)


def main(args):
    if os.environ.get('HUMAN_FLY_DEVICE')!='cpu':
        raise ValueError('Build this presentation under the CPU supervisor')
    selection = []
    def add(episode,label,group,reason):
        episode = Path(episode)
        existing = next((row for row in selection if Path(row['path'])==episode),None)
        if existing:
            return existing
        metrics = json.loads((episode/'metrics.json').read_text())
        fall = metrics['physical_fall']
        if metrics.get('invalid_transition'):
            result = (f"Fall at {fall['time']:.2f} s. " if fall else '') + f"Invalid dynamics; valid prefix ends at {metrics['simulation_seconds']:.2f} s."
        elif fall:
            result = f"Fall at {fall['time']:.2f} s; aftermath included."
        else:
            result = f"No fall detected through {metrics['simulation_seconds']:.2f} s."
        selection.append({'path':str(episode),'label':label,'group':group,'reason':reason+' '+result})
        return selection[-1]
    teacher = Path('artifacts/fullbody/teacher-diagnostics-20261030')
    for scenario,seed in (('calm',100),('shoulder-right-jab',100),('shoulder-right-shove',100),
                          ('shoulder-left-jab',100),('back-shove',100),('back-long-shove',100),('wind',100)):
        add(teacher/scenario/f'seed-{seed}',f'Teacher · {scenario} · {seed}','Articulated teacher',
            'Released full-body teacher; matched development start, not the fly actor.')
    for scenario in ('shoulder-left-jab','back-shove'):
        add(Path('artifacts/fullbody/teacher-upper-replay')/scenario/'seed-100',
            f'Upper feedback removed · {scenario} · 100','Upper-body feedback comparison',
            'Calm upper-body muscle commands replayed; the same leg feedback law remains active. Compare the matching teacher run.')
    best_calm = []
    best_pushes = []
    for candidate in args.candidates:
        rows = json.loads((candidate/'results.json').read_text())
        candidate_pushes = []
        for scenario in args.scenarios:
            choices = [r for r in rows if r['scenario']==scenario]
            if not choices:
                continue
            def rank(row):
                return (row['physical_fall'] is None and row['invalid_transition'] is None,
                        row['physical_fall']['time'] if row['physical_fall'] else row['simulation_seconds'])
            chosen = max(choices,key=rank)
            short = candidate.name.removesuffix('-dev').removeprefix('fullbody-')
            item = add(candidate/scenario/f'seed-{chosen["seed"]}',f'{short} · {scenario} · {chosen["seed"]}',
                       'Fly graph candidates',
                       f'Preferred valid no-fall run, otherwise longest pre-fall duration among {len(choices)} development starts in this scenario; selection is for inspection, not a held-out success rate.')
            if scenario=='calm':
                best_calm.append(item)
            else:
                candidate_pushes.append(item)
        if candidate_pushes:
            best_pushes = candidate_pushes
    if args.extra_runs:
        for item in json.loads(args.extra_runs.read_text()):
            add(item['path'],item['label'],item['group'],item['reason'])
    config = ROOT/'configs/viewer-fullbody-runs.json'
    ordered = selection
    if args.initial_episode:
        first = next((row for row in selection if Path(row['path'])==args.initial_episode),None)
        if first is None:
            raise ValueError('Initial episode must be included in the viewer selection')
        ordered = [first,*[row for row in selection if row is not first]]
    config.write_text(json.dumps(ordered,indent=2)+'\n')
    subprocess.run(['npm','run','build'],cwd=ROOT/'web/viewer',check=True)
    run('human_fly.three_export','--runs',config,'--output',args.viewer,'--body','full','--hide-tendons')
    subprocess.run(['node','scripts/check_fullbody_viewer.mjs',str(args.viewer)],check=True)

    # Explicit fly comparisons, followed by two matched teacher interventions.
    # Every clip replays its complete trace, including falls.
    if args.video_episodes:
        picked = []
        for path in args.video_episodes:
            item = next((row for row in selection if Path(row['path'])==path),None)
            if item is None:
                raise ValueError(f'Video episode is not in the selected viewer runs: {path}')
            picked.append(item)
        clips = [*picked,selection[4],selection[8]]
    else:
        clips = [selection[4],selection[8],best_calm[-1],*best_pushes[:2]]
    video_rows = []
    for index,item in enumerate(clips):
        episode = Path(item['path'])
        digest = sha256((episode/'traces.npz').read_bytes()).hexdigest()
        output = ROOT/f'artifacts/replays/fullbody-{episode.parent.parent.name}-{episode.parent.name}-{episode.name}-{digest[:10]}'
        if not (output/'manifest.json').exists():
            run('human_fly.replay','--episode',episode,'--output',output,
                '--camera','oblique','--quality','fast','--annotate','--hide-tendons')
        report = json.loads((output/'manifest.json').read_text())
        assert report['source_trace_sha256']==digest and report['source_episode']==str(episode.resolve())
        metrics = json.loads((episode/'metrics.json').read_text())
        assert abs(report['frame_times'][-1]-metrics['simulation_seconds'])<1e-9
        if metrics['physical_fall'] and not metrics['invalid_transition']:
            assert report['frame_times'][-1]-metrics['physical_fall']['time']>=1.5-1e-9
        video_rows.append({**item,'render':str(output.relative_to(ROOT))})
    args.review.parent.mkdir(parents=True,exist_ok=True)
    def link(path):
        return html.escape(os.path.relpath(ROOT/path,args.review.parent),quote=True)
    cards = []
    for index,item in enumerate(video_rows):
        checked = ' checked' if index < 3 else ''
        cards.append(f'<article><h2>{html.escape(item["label"])}</h2><label><input class="compare" type="checkbox"{checked}> Compare from start</label><video controls preload="metadata" poster="{link(Path(item["render"])/"thumbnail.png")}" src="{link(Path(item["render"])/"audience.mp4")}"></video><p>{html.escape(item["reason"])}</p></article>')
    rows = ''.join(f'<tr><td>{html.escape(r["label"])}</td><td>{html.escape(r["reason"])}</td><td><a href="{link(Path(r["path"])/"metrics.json")}">metrics</a></td></tr>' for r in selection)
    plot = ''
    if args.progress_plot:
        if not args.progress_plot.is_file():
            raise ValueError('Progress plot is missing')
        plot = f'<h2>Matched development comparisons</h2><a href="{link(args.progress_plot)}"><img style="width:100%;background:white" src="{link(args.progress_plot)}" alt="Observed survival by controller and disturbance, with individual development trials and finite observation limits"></a>'
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Whole-body review</title><style>
:root{{color-scheme:dark;font:15px/1.5 system-ui;background:#10171c;color:#e0e9eb}}body{{max-width:1440px;margin:auto;padding:28px}}a{{color:#91d7d4}}h1{{font-size:32px}}h2{{font-size:18px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:20px}}article{{background:#18232b;border:1px solid #31434e;border-radius:10px;padding:16px}}video{{width:100%;display:block;margin-top:12px}}button,select{{background:#23353e;color:inherit;border:1px solid #44606b;padding:9px;border-radius:6px}}.toolbar{{display:flex;gap:12px;margin:22px 0}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #31434e}}.muted{{color:#9eafb5}}
</style><h1>Torso, arms and recovery</h1><p><a href="{html.escape(os.path.relpath(args.viewer/'index.html',args.review.parent),quote=True)}">Open the interactive 3D run viewer</a> · fixed wide, chase and mouse-orbit cameras.</p>
<p>Recorded muscle-driven physics. Teacher and fly-controller runs are labelled separately. Arms and torso are articulated; this model has no enabled arm/hand floor collisions. Tendon graphics are hidden for clarity.</p>
<p class="muted">Compare matching seeds and disturbances. The replay interventions replace torso/arm or shoulder/arm commands with their matched calm sequence; other muscles retain the same feedback law. Their responses can diverge as the body state changes. These comparisons test the net benefit of feedback, not an isolated arm mechanism. Long recordings include eventual falls even when their earlier 11.7-second prefix met the recovery band.</p>
<div class="toolbar"><button id="play">Play checked from start</button><button id="pause">Pause all</button><label>Speed <select id="rate"><option value="1">1×</option><option value="0.5">½×</option><option value="0.25">¼×</option></select></label></div>
<div class="grid">{''.join(cards)}</div>{plot}<h2>Selected recordings</h2><p class="muted">Selection favors informative comparisons. No-fall duration, changed feedback and successful recovery are separate measurements; use the full development summaries in the repository to assess a candidate.</p><table><thead><tr><th>Run</th><th>Selection and outcome</th><th>Evidence</th></tr></thead><tbody>{rows}</tbody></table>
<script>const videos=[...document.querySelectorAll('video')];document.querySelector('#pause').onclick=()=>videos.forEach(v=>v.pause());document.querySelector('#play').onclick=()=>{{videos.forEach(v=>{{v.pause();if(v.closest('article').querySelector('.compare').checked){{v.currentTime=0;v.play().catch(()=>{{}})}}}})}};document.querySelector('#rate').onchange=e=>videos.forEach(v=>v.playbackRate=Number(e.target.value));</script></html>'''
    args.review.write_text(page)
    (args.review.parent/'selection.json').write_text(json.dumps({'runs':ordered,'videos':video_rows,
        'initial_episode':str(args.initial_episode) if args.initial_episode else None},indent=2)+'\n')
    print(json.dumps({'viewer':str(args.viewer),'review':str(args.review),'runs':len(selection),'videos':len(video_rows)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates',type=Path,nargs='+',required=True)
    p.add_argument('--scenarios',nargs='+',default=['calm','shoulder-right-jab','back-shove',
                   'gentle-right-jab','gentle-left-jab','gentle-left-long-shove','gentle-back-long-shove'])
    p.add_argument('--extra-runs',type=Path,help='Additional explicit path/label/group/reason records')
    p.add_argument('--video-episodes',type=Path,nargs='+',help='Explicit selected episodes before the two teacher comparison clips')
    p.add_argument('--initial-episode',type=Path,help='Open this selected episode first in the 3D viewer')
    p.add_argument('--progress-plot',type=Path)
    p.add_argument('--viewer',type=Path,default=ROOT/'artifacts/three-viewer-fullbody')
    p.add_argument('--review',type=Path,default=ROOT/'artifacts/fullbody-review/index.html')
    main(p.parse_args())
