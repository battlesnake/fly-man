import {mechanicsOverlay as staticOverlay} from './mechanics.js';
import {commandAt, horizontalError, timelineEnd} from './mobility-commands.mjs';

// Reuse the historical scene/force/foot drawing, without its constant-command chart.
export function mechanicsOverlay(scene) {
  const chart = document.querySelector('#mechanics-chart');
  if (chart) chart.id = 'mobility-chart';
  let base;
  try { base = staticOverlay(scene); }
  finally { if (chart) chart.id = 'mechanics-chart'; }
  let previous;
  function timeline(clip) {
    if (!chart) return;
    const end=timelineEnd(clip), x=t=>25+t/end*475;
    const panels=[
      {label:'Horizontal commands and actual motion (m/s)', lines:[
        ['command x','#ab9bff',clip.time.map((_,i)=>commandAt(clip,i)?.[0]??null)],
        ['command y','#e7aaff',clip.time.map((_,i)=>commandAt(clip,i)?.[1]??null)],
        ['actual x','#ffda78',clip.mechanics.velocity.map(v=>v[0])],
        ['actual y','#77dcb8',clip.mechanics.velocity.map(v=>v[1])]]},
      {label:'Horizontal velocity error (m/s)',lines:[['error','#ffda78',clip.time.map((_,i)=>horizontalError(clip,i))]]},
      {label:'Solver foot load (N), sampled 2 ms earlier',lines:[
        ['right','#77dcb8',clip.mechanics.load.map(v=>v[0])],['left','#9ad6ff',clip.mechanics.load.map(v=>v[1])]]},
    ];
    chart.innerHTML=panels.map(p=>{
      const values=p.lines.flatMap(l=>l[2]).filter(Number.isFinite),lo=Math.min(0,...values),hi=Math.max(.001,...values);
      const y=v=>135-(v-lo)/(hi-lo)*88;
      const lines=p.lines.map(([label,color,vs],j)=>{
        let path='',open=false;
        vs.forEach((v,i)=>{if(v===null){open=false;return}path+=`${open?'L':'M'}${x(clip.time[i])},${y(v)} `;open=true});
        return `<text x="${25+j*117}" y="34" fill="${color}">${label}</text><path d="${path}" fill="none" stroke="${color}" stroke-width="1.8"/>`;
      }).join('');
      const fall=clip.fallTime===null?'':`<line x1="${x(clip.fallTime)}" x2="${x(clip.fallTime)}" y1="42" y2="140" stroke="#fff" stroke-dasharray="4 3"/>`;
      return `<svg viewBox="0 0 520 180" role="img" aria-label="${p.label}"><text x="25" y="17" fill="#e1ecf2">${p.label}</text>${lines}${fall}<line class="time-cursor" y1="42" y2="140" stroke="#fff"/><text x="25" y="157" fill="#b7cbd6">range ${lo.toFixed(2)} to ${hi.toFixed(2)}</text><text x="25" y="175" fill="#b7cbd6">0 s</text><text x="500" y="175" text-anchor="end" fill="#b7cbd6">${clip.time.at(-1).toFixed(2)} s</text></svg>`;
    }).join('');
    for (const svg of chart.querySelectorAll('svg')) svg.onclick=e=>{
      const r=svg.getBoundingClientRect(),t=Math.max(0,Math.min(clip.time.at(-1),((e.clientX-r.left)/r.width*520-25)/475*end));
      const s=document.querySelector('#frame');s.value=Math.round(t/clip.dt);s.dispatchEvent(new Event('input'));
    };
  }
  return (clip,frame)=>{
    const goal=commandAt(clip,frame),error=horizontalError(clip,frame);
    if(previous!==clip){timeline(clip);previous=clip;}
    const state=base({...clip,commandedVelocity:goal??[0,0,0]},frame);
    const panel=document.querySelector('#mechanics-values');
    const loads=clip.mechanics.load[frame].map(v=>v===null?'unavailable':`${v.toFixed(1)} N`).join(' / ');
    const heading=clip.heading[frame];
    if(panel)panel.textContent=`${clip.commandEvidence} · ${goal===null?'Initial state: no executed command or tracking error':`Preceding interval command [${goal.slice(0,2).map(v=>v.toFixed(3)).join(', ')}] m/s · horizontal error ${error.toFixed(3)} m/s`} · hip-axis heading ${heading===null?'unavailable':(heading*180/Math.PI).toFixed(1)+'°'} · R/L load ${loads} · force ${state.forceMagnitude.toFixed(1)} N · |angular momentum| ${Math.hypot(...clip.mechanics.angular[frame]).toFixed(2)} kg m²/s`;
    if(chart)for(const c of chart.querySelectorAll('.time-cursor')){const x=25+clip.time[frame]/timelineEnd(clip)*475;c.setAttribute('x1',x);c.setAttribute('x2',x);}
    return {...state,commandedVelocity:goal,commandedVelocityError:error,commandEvidence:clip.commandEvidence,
      desiredVisible:goal!==null&&Math.hypot(...goal)>1e-6,heading};
  };
}
