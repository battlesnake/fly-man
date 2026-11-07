import * as THREE from 'three';

// Older walking galleries omit the command and retain their original 1 m/s goal.
export function commandedVelocity(clip) {
  const value = clip.commandedVelocity ?? [1, 0, 0];
  if (!Array.isArray(value) || value.length !== 3 || !value.every(Number.isFinite))
    throw new Error('Expected a finite three-component recorded velocity command');
  return value;
}

export function commandedVelocityError(clip, velocity) {
  const goal = commandedVelocity(clip);
  return Math.hypot(...velocity.map((value, axis) => value - goal[axis]));
}

// Optional saved measurements. This module never advances the simulation.
export function mechanicsOverlay(scene) {
  const group = new THREE.Group(); scene.add(group); group.visible = false;
  const sphere = (radius, color) => {
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 12, 8), new THREE.MeshBasicMaterial({color}));
    group.add(mesh); return mesh;
  };
  const com = sphere(.035, 0xffda78), projection = sphere(.027, 0xffda78);
  const feet = [sphere(.033, 0x77dcb8), sphere(.033, 0x77dcb8)];
  const arrow = color => {
    const value = new THREE.ArrowHelper(new THREE.Vector3(1,0,0), new THREE.Vector3(), 1, color);
    group.add(value); return value;
  };
  const force = arrow(0xff796e), velocity = arrow(0xffda78), desired = arrow(0xab9bff);
  function setArrow(item, origin, vector, scale) {
    const direction = new THREE.Vector3(...vector), magnitude = direction.length();
    item.visible = magnitude > 1e-6;
    if (!item.visible) return;
    item.position.set(...origin); item.setDirection(direction.normalize());
    const length = magnitude * scale;
    item.setLength(length, Math.min(.16, length * .3), Math.min(.08, length * .2));
  }
  let previous;
  const chart = document.querySelector('#mechanics-chart');
  function timeline(clip) {
    if (!chart) return;
    const m = clip.mechanics, width = 520, height = 170, left = 20, right = 10;
    const end = clip.time.at(-1), x = t => left + t/end*(width-left-right);
    const panels = [
      {label:'Applied force (N)', values:m.force.map(v=>Math.hypot(...v)), color:'#ff796e'},
      {label:'Commanded COM velocity error (m/s)', values:m.velocity.map(v=>commandedVelocityError(clip,v)), color:'#ffda78'},
      {label:'|Angular momentum| (kg m²/s)', values:m.angular.map(v=>Math.hypot(...v)), color:'#9ad6ff'},
    ];
    chart.innerHTML = panels.map((p,index)=>{
      const maximum = Math.max(.001,...p.values), y = value => 140-value/maximum*105;
      const line = p.values.map((v,i)=>`${x(clip.time[i]).toFixed(2)},${y(v).toFixed(2)}`).join(' ');
      const fall = clip.fallTime === null ? '' : `<line x1="${x(clip.fallTime)}" x2="${x(clip.fallTime)}" y1="25" y2="140" stroke="#fff" stroke-dasharray="5 4"/>`;
      return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${p.label} over time"><text x="${left}" y="17" fill="${p.color}">${p.label} · scale 0–${maximum.toFixed(2)}</text><path d="M${left} 25V140H${width-right}" stroke="#597989" fill="none"/><polyline points="${line}" fill="none" stroke="${p.color}" stroke-width="1.8"/>${fall}<line class="time-cursor" y1="25" y2="140" stroke="#e1ecf2"/><text x="${left}" y="160" fill="#b7cbd6">0 s</text><text x="${width-right}" y="160" fill="#b7cbd6" text-anchor="end">${end.toFixed(2)} s</text></svg>`;
    }).join('');
    // Clicking any timeline scrubs the recorded clip, including its fall tail.
    for (const svg of chart.querySelectorAll('svg')) svg.onclick = event => {
      const bounds = svg.getBoundingClientRect(), local = (event.clientX-bounds.left)/bounds.width*width;
      const time = Math.max(0, Math.min(end, (local-left)/(width-left-right)*end));
      const slider = document.querySelector('#frame');
      slider.value = Math.round(time/clip.dt); slider.dispatchEvent(new Event('input'));
    };
  }
  return function update(clip, frame) {
    const m = clip.mechanics;
    group.visible = Boolean(m);
    if (!m) return {};
    if (previous !== clip) { timeline(clip); previous = clip; }
    const center = m.com[frame], applied = m.force[frame];
    com.position.set(...center); projection.position.set(center[0],center[1],.012);
    for (let side=0;side<2;side++) {
      const foot = m.feet[frame][side];
      feet[side].position.set(foot[0],foot[1],.012);
      const load = m.load[frame][side];
      feet[side].material.color.set(load === null ? 0x6d7781 : load > 30 ? 0x77dcb8 : 0x435a69);
    }
    setArrow(force, m.forceOrigin[frame], applied, .006);
    setArrow(velocity, center, m.velocity[frame], .45);
    const goal = commandedVelocity(clip);
    setArrow(desired, [center[0],center[1],center[2]+.09], goal, .45);
    const panel = document.querySelector('#mechanics-values');
    const load = m.load[frame].map(v=>v === null ? 'unavailable' : `${v.toFixed(0)} N`).join(' / ');
    const clear = m.clearance[frame].flat().map(v=>(v*100).toFixed(1)).join(' / ');
    const error = commandedVelocityError(clip, m.velocity[frame]);
    if (panel) panel.textContent = `Command [${goal.map(v=>v.toFixed(2)).join(', ')}] m/s · Force ${Math.hypot(...applied).toFixed(1)} N · COM velocity error ${error.toFixed(2)} m/s · |angular momentum| ${Math.hypot(...m.angular[frame]).toFixed(2)} kg m²/s · right/left solver load ${load} · toe/heel clearance R then L ${clear} cm`;
    if (chart) for (const cursor of chart.querySelectorAll('.time-cursor')) {
      const x = 20 + clip.time[frame]/clip.time.at(-1)*490;
      cursor.setAttribute('x1', x); cursor.setAttribute('x2', x);
    }
    return {forceMagnitude:Math.hypot(...applied), comVisible:com.visible, mechanics:true,
            commandedVelocity:goal, commandedVelocityError:error, desiredVisible:desired.visible};
  };
}
