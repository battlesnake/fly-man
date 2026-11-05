"""Generate a portable local review page from recorded Stage 0 episodes."""

import argparse
import html
import json
import os
from pathlib import Path
import statistics


LABELS = {"teacher": "Released human teacher", "zero": "Passive muscles",
          "reference": "Kinematic reference", "student": "Student"}


def build(root: Path, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    episodes = []
    for path in sorted(root.glob("*/seed-*/metrics.json")):
        metrics = json.loads(path.read_text())
        episodes.append((path.parent, metrics))
    if not episodes:
        raise ValueError(f"No episodes found under {root}")
    replays = {}
    for report in sorted((Path(__file__).resolve().parents[1] / "artifacts/replays").glob("*/manifest.json")):
        metadata = json.loads(report.read_text())
        if (report.parent / "audience.mp4").exists():
            replays.setdefault(metadata["source_episode"], []).append((report.parent, metadata))

    def variants(directory, metrics):
        result = []
        if (directory / "audience.mp4").exists():
            result.append((directory, "Recorded audience camera", metrics["control_dt"] * metrics["video_stride"], metrics.get("video_frame_times")))
        for replay, metadata in replays.get(str(directory.resolve()), []):
            result.append((replay, f"State replay · {metadata['camera']}", metadata["frame_period"], metadata["frame_times"]))
        return result

    def priority(item):
        directory, m = item
        if not variants(directory, m):
            return (4, directory.parent.name, m["seed"])
        rank = {"reference": 2, "zero": 3}.get(m["mode"], 0 if m["termination_reason"] == "horizon" else 1)
        return (rank, directory.parent.name, m["seed"])
    episodes.sort(key=priority)

    def link(path):
        return html.escape(os.path.relpath(path, output.parent), quote=True)

    rows, cards, traces = [], [], {}
    grouped = {}
    for directory, metrics in episodes:
        grouped.setdefault(directory.parent, []).append(metrics)
    summaries = []
    for directory, batch in sorted(grouped.items()):
        if len(batch) < 3:
            continue
        manifest = json.loads((directory / "manifest.json").read_text())
        student = manifest.get("student", {})
        changes = manifest.get("task_changes", {})
        cycles = manifest.get("config", {}).get("single_env_kwargs", {}).get("gait_cycles", 3)
        task = f"{cycles} cycles"
        if changes.get("push_y_newtons"):
            task += f" · push {changes['push_y_newtons']:+g} N"
        if changes.get("cycle_frame") is not None:
            task += f" · observation cycle {changes['cycle_frame']}"
        steps = student.get("training_steps")
        checkpoint = f'{steps:,} updates' if steps is not None else 'released / baseline'
        seeds = ", ".join(str(m["seed"]) for m in sorted(batch, key=lambda m: m["seed"]))
        completed = sum(m["termination_reason"] == "horizon" for m in batch)
        duration = statistics.median(m["simulation_seconds"] for m in batch)
        summaries.append(f'<tr><td>{html.escape(directory.name)}</td><td>{checkpoint}</td><td>{html.escape(task)}</td>'
                         f'<td>{completed}/{len(batch)}</td><td>{duration:.2f}s</td>'
                         f'<td>{seeds}</td><td><a href="{link(directory / "manifest.json")}">manifest</a></td></tr>')
    for i, (directory, m) in enumerate(episodes):
        name = f"{directory.parent.name} / seed {m['seed']}"
        label = LABELS[m["mode"]]
        if m["mode"] == "student":
            label = "Fly-graph student" if m["controller_type"] == "graph" else "MLP student"
            if m.get("readout_silenced"):
                label += " · readout silenced"
        rows.append(f"""<tr><td>{html.escape(name)}</td><td>{label}</td>
<td>{m['simulation_seconds']:.2f}s</td><td>{m['termination_reason']}</td>
<td>{m['pelvis_displacement'][0]:.2f}m</td><td>{m['mean_pose_mae']:.4f}</td>
<td>{m['environment_steps_per_second']:.0f}</td>
<td><a href="{link(directory / 'metrics.json')}">metrics</a> ·
<a href="{link(directory / 'traces.npz')}">traces</a></td></tr>""")
        cameras = variants(directory, m)
        if not cameras:
            continue
        selected, _, period, times = cameras[0]
        camera_options = "".join(f'<option value="{link(path / "audience.mp4")}" data-period="{stride}" data-times="{html.escape(json.dumps(stamps), quote=True)}">{html.escape(label)}</option>'
                                 for path, label, stride, stamps in cameras)
        camera_links = " · ".join(f'<a href="{link(path / "manifest.json")}">{html.escape(label)}</a>'
                                  for path, label, _, _ in cameras if path != directory)
        identifier = f"episode-{i}"
        traces[identifier] = json.loads((directory / "telemetry.json").read_text())
        cards.append(f"""<article id="{identifier}" data-frame-period="{period}" data-frame-times="{html.escape(json.dumps(times), quote=True)}">
<div class="card-heading"><div><p class="eyebrow">{label}</p><h2>{html.escape(name)}</h2></div>
<label><input type="checkbox" class="compare"> Compare</label></div>
<video controls preload="metadata" poster="{link(selected / 'thumbnail.png')}" src="{link(selected / 'audience.mp4')}"></video>
<label>View <select class="camera">{camera_options}</select></label>
<div class="toolbar"><button class="previous-frame">Previous frame</button><button class="next-frame">Next frame</button></div>
<div class="readout" aria-live="off"></div><canvas width="640" height="120"></canvas>
<p class="hint">Plot: joint tracking error against the target used for the action.
Contacts are sampled at control steps.</p>
<p>{m['termination_reason']} after {m['simulation_seconds']:.2f}s ·
{m['steps']} control steps · original rollout {m['real_time_factor']:.2f}× real time including capture</p>
<p class="hint">{camera_links}</p>
<p><a href="{link(directory.parent / 'manifest.json')}">Configuration & versions</a> ·
<a href="{link(directory / 'events.jsonl')}">Events</a> ·
<a href="{link(directory / 'traces.npz')}">Exact observations, actions & states</a></p></article>""")

    data = json.dumps(traces).replace("<", "\\u003c")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Human Fly · Stage 0 review</title><style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#10171c;color:#e0e9eb}
body{max-width:1440px;margin:auto;padding:28px}h1{font-size:36px;margin:8px 0}h2{font-size:18px;margin:4px 0}
a{color:#91d7d4}p{line-height:1.5}.eyebrow{color:#7ed6c8;text-transform:uppercase;letter-spacing:.1em;font-size:12px;margin:0}
.hint{color:#9eafb5;font-size:13px}header{max-width:850px;margin-bottom:24px}.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:20px 0}
button,select{background:#23353e;color:inherit;border:1px solid #44606b;border-radius:6px;padding:9px;cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:20px}article{background:#18232b;padding:16px;border:1px solid #31434e;border-radius:10px}
.card-heading{display:flex;gap:12px;justify-content:space-between;margin-bottom:12px}video,canvas{width:100%;display:block;background:#10171c}
.readout{font:13px ui-monospace,monospace;min-height:40px;padding:10px 0;line-height:1.6}table{border-collapse:collapse;width:100%;font-size:13px;margin:24px 0}
th,td{text-align:left;padding:10px;border-bottom:1px solid #31434e}th{color:#9eafb5}.table-wrap{overflow:auto}
</style><header><p class="eyebrow">Human Fly / Stage 0</p><h1>First, establish the walker.</h1>
<p>Reproduction of the released human controller, with passive and kinematic comparisons.
<strong>There is no fly controller in these runs yet.</strong> The teacher receives body state and motion references, not camera images.</p>
<p class="hint">Kinematic reference playback directly sets poses with gravity off. Teacher episodes use muscle commands and gravity.
Videos are recorded playback; their smooth playback does not imply live simulation speed.
Compare matching seeds and configurations. Different controllers can immediately diverge.</p></header>
<div class="toolbar"><button id="play">Play checked from start</button><button id="pause">Pause all</button>
<label>Playback <select id="rate"><option value="1">1×</option><option value="0.5">½×</option><option value="0.25">¼×</option><option value="0.1">¹⁄₁₀×</option></select></label>
<span class="hint">Check videos to compare by elapsed simulation time.</span></div><div class="grid">"""
    if any(m["mode"] == "student" for _, m in episodes):
        page = page.replace("Human Fly · Stage 0 review", "Human Fly · Control review")
        page = page.replace("Human Fly / Stage 0", "Human Fly / Teacher and student experiments")
        page = page.replace("First, establish the walker.", "Walking, under inspection.")
        page = page.replace("Reproduction of the released human controller, with passive and kinematic comparisons.\n<strong>There is no fly controller in these runs yet.</strong> The teacher receives body state and motion references, not camera images.",
                            "Released human teacher and learned student controllers, with passive and kinematic comparisons. The fly-graph student uses fixed FlyWire wiring and learned interfaces; it is not a spiking emulation. All policies currently receive body state and motion references, not camera images.")
    artifact_root = Path(__file__).resolve().parents[1] / "artifacts"
    diagnostic = any(m.get("diagnostic_continuation") for _, m in episodes)
    three = artifact_root / ("three-viewer-balance/index.html" if diagnostic else "three-viewer/index.html")
    if three.exists():
        page = page.replace("</header>", f'<p><a href="{link(three)}"><strong>Open the 3D run viewer</strong>: detailed model, fixed wide / chase / orbit cameras, long failures and pushed walks</a></p></header>')
    if diagnostic:
        page = page.replace("Walking, under inspection.", "Pushes, recovery and full falls.")
        page = page.replace("</header>", '<p>These diagnostics continue past the original pose-error limit. Selected fall clips include 1.5 seconds after physical ground contact. Yellow arrows show applied pushes; cyan arrows show wind. The upper body is rigid. These results are separate from original benchmark completion rates.</p></header>')
    elif (artifact_root / "three-viewer-balance/index.html").exists():
        page = page.replace("</header>", f'<p><a href="{link(artifact_root / "three-viewer-balance/index.html")}"><strong>New: shoulder/back pushes, gentle wind and complete falls</strong></a></p></header>')
    inspectors = list(root.parent.glob("inspector*/index.html"))
    if inspectors:
        latest = max(inspectors, key=lambda path: path.stat().st_mtime)
        page = page.replace("</header>", f'<p><a href="{link(latest)}">Open interactive skeleton replay: scrub, rotate and compare the motion target</a></p></header>')
    vision = root.parent / "vision/room-calibration/index.html"
    if vision.exists():
        page = page.replace("</header>", f'<p><a href="{link(vision)}">Inspect the room RGB calibration fixture</a> · separate from locomotion training</p></header>')
    candidate = root.parent / "evaluation/walking-candidate-100k/results.json"
    if candidate.exists():
        results = [r for r in json.loads(candidate.read_text()) if r["condition"] == "test-long"]
        description = "; ".join(f'{r["controller"]}: {r["completed"]}/{r["episodes"]}' for r in results)
        page = page.replace("</header>", f'<p><strong>Fresh-seed 11.70 s test:</strong> {description}. Same motion/body; no teacher actions in student runs. <a href="{link(candidate)}">Results</a></p></header>')
    plot = output.parent / "learning-progress.png"
    if plot.exists():
        page = page.replace("</header>", f'<p><a href="{link(output.parent / "learning-progress.json")}">Matched development results</a></p><img style="width:100%;border-radius:8px" src="{link(plot)}" alt="Completion counts and mean episode lengths on the same ten validation seeds"></header>')
    page += "\n".join(cards) + "</div><h2>Evaluation batches</h2><p class=\"hint\">Completion means the configured tracking horizon (3.52 seconds for the original task). Compare matching seed sets and task settings; these small batches are development evaluations.</p><div class=\"table-wrap\"><table><thead><tr><th>Run</th><th>Training</th><th>Task</th><th>Completed</th><th>Median duration</th><th>Seeds</th><th>Versions</th></tr></thead><tbody>"
    page += "\n".join(summaries) + "</tbody></table></div><h2>All recorded evaluations</h2><div class=\"table-wrap\"><table><thead><tr><th>Episode</th><th>Controller</th><th>Simulated</th><th>End</th><th>Forward</th><th>Mean error</th><th>Env steps/s</th><th>Data</th></tr></thead><tbody>"
    page += "\n".join(rows) + "</tbody></table></div><p class=\"hint\">Env steps/s measures the complete environment step without policy inference, recording, or rendering. These are short single-environment CPU measurements.</p>"
    page += "<script>const traces=" + data + ";\n" + """
const videos=[...document.querySelectorAll('video')];
document.querySelector('#play').onclick=()=>{for(const video of videos){if(video.closest('article').querySelector('.compare').checked){video.currentTime=0;video.play().catch(()=>{});}}};
document.querySelector('#pause').onclick=()=>videos.forEach(v=>v.pause());
document.querySelector('#rate').onchange=e=>videos.forEach(v=>v.playbackRate=Number(e.target.value));
for(const video of videos){
 const card=video.closest('article'), rows=traces[card.id], canvas=card.querySelector('canvas'), ctx=canvas.getContext('2d');
 card.querySelector('.camera').onchange=e=>{
  const time=video.currentTime, playing=!video.paused, selected=e.target.selectedOptions[0];
  video.pause();card.dataset.framePeriod=selected.dataset.period;card.dataset.frameTimes=selected.dataset.times;video.removeAttribute('poster');
  video.src=selected.value;video.load();video.addEventListener('loadedmetadata',()=>{
   video.currentTime=Math.min(time,video.duration);if(playing)video.play().catch(()=>{});
  },{once:true});
 };
 for(const [selector,direction] of [['.previous-frame',-1],['.next-frame',1]])card.querySelector(selector).onclick=()=>{
  video.pause();video.currentTime=Math.max(0,Math.min(video.duration||0,video.currentTime+direction*Number(card.dataset.framePeriod)));
 };
 function update(){
  const period=Number(card.dataset.framePeriod), index=Math.floor((video.currentTime+1e-8)/period), times=JSON.parse(card.dataset.frameTimes||'null');
  const t=times?times[Math.min(index,times.length-1)]:index*period;
  let row=rows[0];for(const candidate of rows){if(candidate.time<=t+1e-8)row=candidate;else break;}
  if(!row)return;
  card.querySelector('.readout').textContent=`t=${t.toFixed(2)}s  height=${row.height.toFixed(3)}m  forward=${row.distance_x.toFixed(2)}m | pose error=${row.pose_mae.toFixed(4)}  contacts=${row.contacts}  mean activation=${row.activation_mean.toFixed(3)}`;
  ctx.clearRect(0,0,640,120);const xmax=rows.at(-1).time||1,ymax=Math.max(.06,...rows.map(r=>r.pose_mae));
  ctx.strokeStyle='#7ed6c8';ctx.lineWidth=2;ctx.beginPath();rows.forEach((r,i)=>{const x=10+620*r.time/xmax,y=105-90*r.pose_mae/ymax;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke();
  ctx.strokeStyle='#e6b57a';ctx.beginPath();const x=10+620*Math.min(t,xmax)/xmax;ctx.moveTo(x,5);ctx.lineTo(x,110);ctx.stroke();
  ctx.fillStyle='#9eafb5';ctx.font='11px system-ui';ctx.fillText(`error scale 0–${ymax.toFixed(3)}`,12,14);
 }
 video.addEventListener('timeupdate',update);video.addEventListener('seeked',update);update();
}
</script></html>"""
    output.write_text(page)
    print(f"Review: {output} ({len(episodes)} episodes, {len(cards)} videos)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/stage0"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/review/index.html"))
    args = parser.parse_args()
    build(args.root, args.output)
