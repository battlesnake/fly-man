"""Render a configured set of full-body recordings, reusing verified existing clips."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    args=p.parse_args();config=json.loads(args.config.read_text());root=Path.cwd()
    review=Path(config['review']);viewer=Path(config['viewer']);selection=config['runs']
    review.mkdir(parents=True,exist_ok=False)
    (review/'configuration.json').write_text(json.dumps(config,indent=2)+'\n')
    (review/'runs.json').write_text(json.dumps(selection,indent=2)+'\n')
    def sha(path):
        with Path(path).open('rb') as source:return hashlib.file_digest(source,'sha256').hexdigest()
    replay_source=sha(Path('human_fly/replay.py'));cache=[]
    for file in Path('artifacts/replays').glob('*/manifest.json'):
        try:m=json.loads(file.read_text())
        except json.JSONDecodeError:continue
        if (m.get('camera')=='oblique' and m.get('quality')=='fast' and m.get('annotated')
            and m.get('tendons_hidden') and m.get('source_sha256')==replay_source
            and m.get('includes_final_state') and m.get('state_max_abs_error')
            and all(value==0 for value in m['state_max_abs_error'].values())
            and (file.parent/'audience.mp4').is_file() and (file.parent/'thumbnail.png').is_file()):cache.append((file.parent,m))
    videos=[]
    for index in config['video_indices']:
        item=selection[index];episode=Path(item['path']);digest=sha(episode/'traces.npz')
        metrics=json.loads((episode/'metrics.json').read_text())
        # Selected videos promise complete falls; reject incomplete numerical tails.
        assert metrics['invalid_transition'] is None
        found=next(((path,m) for path,m in cache if m['source_trace_sha256']==digest
            and Path(m['source_episode']).resolve()==episode.resolve()),None)
        if found:render,manifest=found
        else:
            render=Path('artifacts/replays')/f'{review.name}-{index}-{digest[:10]}'
            subprocess.run([sys.executable,'-B','-m','human_fly.replay','--episode',str(episode),
                '--output',str(render),'--camera','oblique','--quality','fast','--annotate','--hide-tendons'],check=True)
            manifest=json.loads((render/'manifest.json').read_text())
        assert manifest['source_trace_sha256']==digest and manifest['includes_final_state']
        assert all(value==0 for value in manifest['state_max_abs_error'].values())
        assert abs(manifest['frame_times'][-1]-metrics['simulation_seconds'])<1e-9
        if metrics['physical_fall']:assert manifest['frame_times'][-1]-metrics['physical_fall']['time']>=1.5-1e-9
        videos.append({**item,'render':str(render),'reused_render':found is not None,
                       'initially_checked':index in config.get('checked_indices',config['video_indices'][:2])})
    def link(path):return html.escape(os.path.relpath(root/path,root/review),quote=True)
    cards=[]
    for item in videos:
        checked=' checked' if item['initially_checked'] else ''
        cards.append(f'<article><h2>{html.escape(item["label"])}</h2><label><input class="compare" type="checkbox"{checked}> Compare from start</label>'
            f'<video controls preload="metadata" poster="{link(Path(item["render"])/"thumbnail.png")}" src="{link(Path(item["render"])/"audience.mp4")}"></video><p>{html.escape(item["reason"])}</p></article>')
    plots=''.join(f'<p>{html.escape(item["caption"])}</p><a href="{link(Path(item["path"]))}"><img src="{link(Path(item["path"]))}" alt="{html.escape(item["caption"],quote=True)}"></a>' for item in config.get('plots',[]))
    intro=''.join(f'<p>{html.escape(text)}</p>' for text in config['paragraphs'])
    evidence=' · '.join(f'<a href="{link(Path(item["path"]))}">{html.escape(item["label"])}</a>' for item in config.get('evidence',[]))
    (review/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(config['title'])}</title>
<style>:root{{color-scheme:dark;font:15px/1.5 system-ui;background:#10171c;color:#e0e9eb}}body{{max-width:1500px;margin:auto;padding:28px}}a{{color:#91d7d4}}h1{{font-size:30px}}h2{{font-size:17px;min-height:3em}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,500px),1fr));gap:16px}}article{{background:#18232b;border:1px solid #31434e;border-radius:10px;padding:16px}}video,img{{width:100%;display:block;margin-top:14px}}button,select{{background:#23353e;color:inherit;border:1px solid #44606b;padding:9px;border-radius:6px}}.toolbar{{display:flex;gap:12px;margin:22px 0}}</style>
<h1>{html.escape(config['title'])}</h1><p><a href="{link(viewer/'index.html')}">Interactive 3D viewer: fixed, chase and mouse-controlled cameras</a></p>{intro}<p>{evidence}</p>
<div class="toolbar"><button id="play">Play checked from start</button><button id="pause">Pause all</button><label>Speed <select id="rate"><option value="1">1×</option><option value="0.5">½×</option><option value="0.25">¼×</option></select></label></div><div class="grid">{''.join(cards)}</div>{plots}
<p>Recorded muscle-driven physics; no policy runs during playback. Torso and arms are articulated, with no enabled hand/arm floor collisions. These are selected examples; inspect the full paired results before judging a controller.</p>
<script>const videos=[...document.querySelectorAll('video')];document.querySelector('#pause').onclick=()=>videos.forEach(v=>v.pause());document.querySelector('#play').onclick=()=>videos.forEach(v=>{{v.pause();if(v.closest('article').querySelector('.compare').checked){{v.currentTime=0;v.play().catch(()=>{{}})}}}});document.querySelector('#rate').onchange=e=>videos.forEach(v=>v.playbackRate=Number(e.target.value));</script></html>''')
    (review/'selection.json').write_text(json.dumps({'runs':selection,'videos':videos},indent=2)+'\n')
    for command in [
        ['npm','run','build','--prefix','web/viewer'],
        [sys.executable,'-B','-m','human_fly.three_export','--runs',str(review/'runs.json'),
         '--output',str(viewer),'--body','full','--hide-tendons','--review',str(review/'index.html')],
        ['node','scripts/check_fullbody_viewer.mjs',str(viewer)],
        ['node','scripts/check_fullbody_review.mjs',str(review)],
    ]:subprocess.run(command,check=True)
    print(json.dumps({'viewer':str(viewer/'index.html'),'review':str(review/'index.html'),
        'runs':len(selection),'videos':len(videos),'reused_videos':sum(v['reused_render'] for v in videos)}),flush=True)


if __name__=='__main__':main()
