// Kinematic integration fixture. No learned policy, muscle physics, or recovery.
export const DT = .02;
export const CONTROLLER = 'manual-kinematic-stand-in-v1';
// North openings match human_fly/room_fixture.py. One geometry list drives drawing/collision.
export const ROOM = [
  {name:'west wall', x:-4.1,y:0,h:1.5,w:.1,d:4.1,z:1.5,kind:'wall'},
  {name:'east wall', x:4.1,y:0,h:1.5,w:.1,d:4.1,z:1.5,kind:'wall'},
  {name:'south wall',x:0,y:-4.1,h:1.5,w:4.2,d:.1,z:1.5,kind:'wall'},
  ...[[-4,-2.75],[-1.45,-.65],[.65,1.5],[2.7,4]].map(([a,b],i)=>
    ({name:`north pier ${i}`,x:(a+b)/2,y:4.1,h:1.5,w:(b-a)/2,d:.1,z:1.5,kind:'wall'})),
  {name:'lintel',x:0,y:4.1,h:.35,w:4,d:.1,z:2.65,kind:'wall'},
  {name:'window sill',x:2.1,y:4.1,h:.45,w:.6,d:.1,z:.45,kind:'wall'},
  {name:'glass door',x:0,y:4.05,h:1.15,w:.65,d:.025,z:1.15,kind:'glass'},
  {name:'glass window',x:2.1,y:4.05,h:.7,w:.6,d:.025,z:1.6,kind:'glass'},
  ...[-2.75,-1.45,-.65,.65,1.5,2.7].map((x,i)=>
    ({name:`frame ${i}`,x,y:3.97,h:1.15,w:.035,d:.04,z:1.15,kind:'frame'})),
];
export function random(seed) {
  let x = seed >>> 0;
  return () => {x = (Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296;};
}
export function create(seed=1) {
  const r=random(seed);
  return {seed:seed>>>0,tick:0,x:-2.1+(r()-.5)*.35,y:-2.8,heading:0,
    speed:0,status:'playing',fallAge:0,contacts:[],glassContacts:0,swatterContacts:0,
    swatter:{x:2.5,y:0,active:false},controller:CONTROLLER};
}
export function contactAt(x,y,radius=.18) {
  return ROOM.find(b=>b.z-b.h<1.65 && b.z+b.h>0 &&
    Math.hypot(x-Math.max(b.x-b.w,Math.min(x,b.x+b.w)),
               y-Math.max(b.y-b.d,Math.min(y,b.y+b.d)))<radius)?.name || null;
}
const bounded=v=>Math.max(-1,Math.min(1,Number.isFinite(v)?v:0));
export function step(previous,input={}) {
  const s=structuredClone(previous);s.tick++;s.contacts=[];
  s.swatter={x:Math.max(-4,Math.min(4,Number.isFinite(input.swatter?.x)?input.swatter.x:s.swatter.x)),
    y:Math.max(-4,Math.min(4,Number.isFinite(input.swatter?.y)?input.swatter.y:s.swatter.y)),
    active:!!input.swatter?.active};
  if(s.status==='fallen'){s.fallAge+=DT;return s;}
  if(s.status!=='playing')return s;
  s.heading+=bounded(input.turn)*2.1*DT;
  s.speed=bounded(input.forward)*1.5;
  const dx=Math.sin(s.heading)*s.speed*DT,dy=Math.cos(s.heading)*s.speed*DT;
  // Separate-axis swept motion in increments smaller than the thinnest barrier.
  const parts=Math.max(1,Math.ceil(Math.hypot(dx,dy)/.01));
  for(let i=0;i<parts;i++) {
    for(const [axis,delta] of [['x',dx/parts],['y',dy/parts]]) {
      const x=axis==='x'?s.x+delta:s.x,y=axis==='y'?s.y+delta:s.y;
      const hit=contactAt(x,y);
      if(hit){if(!s.contacts.includes(hit))s.contacts.push(hit);}else s[axis]+=delta;
    }
  }
  if(s.contacts.includes('glass door'))s.glassContacts++;
  if(s.swatter.active && Math.hypot(s.x-s.swatter.x,s.y-s.swatter.y)<.43){
    s.status='fallen';s.speed=0;s.swatterContacts++;s.contacts.push('swatter placeholder hit');
  } else if(s.y>4.4 && s.x>-2.75+.18 && s.x<-1.45-.18)s.status='exited';
  else if(s.tick>=3000)s.status='timeout';
  return s;
}
export function replay(record) {
  if(record.version!==1 || record.controller!==CONTROLLER || !Array.isArray(record.inputs) || record.inputs.length>3000)
    throw new Error('Unsupported replay/controller');
  let s=create(record.seed);const states=[s];
  for(const input of record.inputs){s=step(s,input);states.push(s);}
  return states;
}
export function sensorNoise(pixels,seed,tick) {
  const r=random((seed^Math.imul(tick+1,2654435761))>>>0);
  const out=new Uint8ClampedArray(pixels);
  for(let i=0;i<out.length;i+=4)for(let j=0;j<3;j++)out[i+j]+=Math.floor(r()*7)-3;
  return out;
}
