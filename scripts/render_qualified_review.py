"""Full-trace videos of the new controller, feedback comparison and strong-shove falls."""
import html
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys

def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()

for module in ('scripts.review_qualified_development','scripts.check_retained_initializer'):
    subprocess.run([sys.executable,'-B','-m',module],check=True)
root=Path.cwd()
selection=json.loads(Path('configs/viewer-qualified-20261031.json').read_text())
output=root/'artifacts/qualified-review-20261031';output.mkdir(exist_ok=False)
expanded=Path('artifacts/recovery/qualified-imitation-20261031/300k/expanded-development/candidate')
diagnostics=Path('artifacts/fullbody/qualified-diagnostics-20261031')
paths=[expanded/'sequence-1.0/seed-111',diagnostics/'upper-replay/sequence-1.0/seed-111',
       diagnostics/'arms-replay/sequence-1.0/seed-111',Path(selection[0]['path']),
       Path(next(r['path'] for r in selection if r['group']=='Longer repeated-push trial')),
       diagnostics/'stress/sequence-varied/seed-110',diagnostics/'stress/sequence-very-strong/seed-111']
videos=[]
for path in paths:
    item=next(r for r in selection if r['path']==str(path))
    digest=sha256(path/'traces.npz')
    render=Path('artifacts/replays')/f'qualified-20261031-{path.parent.parent.name}-{path.parent.name}-{path.name}-{digest[:10]}'
    subprocess.run([sys.executable,'-B','-m','human_fly.replay','--episode',str(path),
        '--output',str(render),'--camera','oblique','--quality','fast','--annotate','--hide-tendons'],check=True)
    manifest=json.loads((render/'manifest.json').read_text());metrics=json.loads((path/'metrics.json').read_text())
    assert manifest['source_trace_sha256']==digest and manifest['includes_final_state']
    assert all(v==0 for v in manifest['state_max_abs_error'].values())
    assert abs(manifest['frame_times'][-1]-metrics['simulation_seconds'])<1e-9
    if metrics['physical_fall'] and not metrics['invalid_transition']:
        assert manifest['frame_times'][-1]-metrics['physical_fall']['time']>=1.5-1e-9
    videos.append({**item,'render':str(render)})


def link(path): return html.escape(os.path.relpath(root/path,output),quote=True)


cards=[]
for i,item in enumerate(videos):
    checked=' checked' if i<3 else ''
    cards.append(f'<article><h2>{html.escape(item["label"])}</h2><label><input class="compare" type="checkbox"{checked}> Compare from start</label><video controls preload="metadata" poster="{link(Path(item["render"])/"thumbnail.png")}" src="{link(Path(item["render"])/"audience.mp4")}"></video><p>{html.escape(item["reason"])}</p></article>')
plots=''.join(f'<a href="{link(Path("artifacts/recovery/qualified-imitation-20261031/300k")/name)}"><img src="{link(Path("artifacts/recovery/qualified-imitation-20261031/300k")/name)}" alt="{alt}"></a>' for name,alt in [('development-comparison.png','All matched development trials'),('matched-recovery-111.png','Matched calm and pushed balance and foot-contact timing')])
(output/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Human Fly · 31 October review</title>
<style>:root{{color-scheme:dark;font:15px/1.5 system-ui;background:#10171c;color:#e0e9eb}}body{{max-width:1500px;margin:auto;padding:28px}}a{{color:#91d7d4}}h1{{font-size:30px}}h2{{font-size:17px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:16px}}article{{background:#18232b;border:1px solid #31434e;border-radius:10px;padding:16px}}video,img{{width:100%;display:block;margin-top:14px}}button,select{{background:#23353e;color:inherit;border:1px solid #44606b;padding:9px;border-radius:6px}}.toolbar{{display:flex;gap:12px;margin:22px 0}}</style>
<h1>Whole-body walking and repeated pushes</h1><p><a href="{link(Path('artifacts/three-viewer-qualified-20261031/index.html'))}">Interactive 3D viewer: fixed, chase and mouse-controlled cameras</a></p>
<p>The new 300k fly graph learned from qualified whole-body teacher examples. These clips run the fly controller without teacher takeover. The first three compare full feedback with matched calm commands replayed in selected upper-body muscles; remaining muscles keep the same feedback law.</p>
<p>Improved development survival does not establish general robustness. Strong shoves still cause falls. Contact timing differs from calm motion, but an extra recovery step has not been established. Every video includes its full saved trajectory and recorded fall aftermath.</p>
<div class="toolbar"><button id="play">Play checked from start</button><button id="pause">Pause all</button><label>Speed <select id="rate"><option value="1">1×</option><option value="0.5">½×</option><option value="0.25">¼×</option></select></label></div>
<div class="grid">{''.join(cards)}</div>{plots}
<script>const videos=[...document.querySelectorAll('video')];document.querySelector('#pause').onclick=()=>videos.forEach(v=>v.pause());document.querySelector('#play').onclick=()=>videos.forEach(v=>{{v.pause();if(v.closest('article').querySelector('.compare').checked){{v.currentTime=0;v.play().catch(()=>{{}})}}}});document.querySelector('#rate').onchange=e=>videos.forEach(v=>v.playbackRate=Number(e.target.value));</script></html>''')
(output/'selection.json').write_text(json.dumps({'runs':selection,'videos':videos},indent=2)+'\n')
subprocess.run(['node','scripts/check_fullbody_review.mjs',str(output)],check=True)
print(json.dumps({'review':str(output/'index.html'),'videos':len(videos)}),flush=True)
