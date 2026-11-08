import * as THREE from 'three';
import {ROOM,DT,CONTROLLER,create,step,replay,sensorNoise} from './simulation.mjs';
const $=s=>document.querySelector(s), canvas=$('#world');
const renderer=new THREE.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(1);
const scene=new THREE.Scene();scene.background=new THREE.Color('#a9cbd2');
scene.add(new THREE.HemisphereLight(0xe7f4ff,0x515241,2.4));
const light=new THREE.DirectionalLight(0xffffff,2);light.position.set(-3,8,4);scene.add(light);
const camera=new THREE.PerspectiveCamera(55,1,.05,70), eyes=new THREE.PerspectiveCamera(70,1,.05,30);
const target=new THREE.WebGLRenderTarget(64,64,{minFilter:THREE.LinearFilter,magFilter:THREE.LinearFilter});
const sensor=$('#sensor').getContext('2d'), pixels=new Uint8Array(64*64*4);
const colour={wall:0x979ea3,frame:0x59616a,glass:0xb5d6e0};
function box(w,h,d,c,x,y,z,opacity=1){const o=new THREE.Mesh(new THREE.BoxGeometry(w,h,d),new THREE.MeshStandardMaterial({color:c,transparent:opacity<1,opacity,roughness:.85}));o.position.set(x,y,z);scene.add(o);return o;}
box(10,.2,11,0x5c645f,0,-.1,-.4);
const cutaway=[];
for(const b of ROOM){const mesh=box(b.w*2,b.h*2,b.d*2,colour[b.kind],b.x,b.z,-b.y,b.kind==='glass'?.25:1);
  if(['west wall','east wall','south wall'].includes(b.name)){mesh.material.transparent=true;cutaway.push(mesh);}}
box(2.5,.02,2.5,0xc4ddb3,-2.1,.015,-5.1);
for(const z of [.6,1.05,1.55,2.15])for(const b of ROOM.filter(b=>b.kind==='wall'&&b.name.startsWith('north')))
  box(b.w*2,.025,.006,0x8c9499,b.x,z,-3.99);
const actor=new THREE.Group();scene.add(actor);
function limb(w,h,d,x,y,z,c=0xc5a05b){const o=new THREE.Mesh(new THREE.BoxGeometry(w,h,d),new THREE.MeshStandardMaterial({color:c}));o.position.set(x,y,z);actor.add(o);return o;}
limb(.35,.6,.24,0,1.05,0);limb(.25,.26,.25,0,1.52,0);limb(.12,.5,.12,-.27,1.05,0);limb(.12,.5,.12,.27,1.05,0);
const legs=[limb(.14,.65,.14,-.12,.42,0,0x4a6677),limb(.14,.65,.14,.12,.42,0,0x4a6677)];
const swatter=box(.65,.08,.65,0xc3425a,2.5,1.3,0);
let state=create(1),states=[state],record={version:1,controller:CONTROLLER,seed:1,inputs:[],forces:'not simulated',sensor:'RGB64 seeded noise'},playing=true,replaying=false,frame=0,accumulator=0,last=performance.now();
const keys=new Set(), mouse={x:2.5,y:0,active:false}, ray=new THREE.Raycaster(), plane=new THREE.Plane(new THREE.Vector3(0,1,0),0);
const latency=[];let changedAt=null,view='wide';
canvas.addEventListener('keydown',e=>{if(['KeyW','KeyS','KeyA','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.code)){keys.add(e.code);e.preventDefault();changedAt=performance.now();}});
canvas.addEventListener('keyup',e=>keys.delete(e.code));canvas.addEventListener('blur',()=>{keys.clear();mouse.active=false;});
function pointer(e){const r=canvas.getBoundingClientRect();ray.setFromCamera(new THREE.Vector2((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1),camera);const p=new THREE.Vector3();if(ray.ray.intersectPlane(plane,p)){mouse.x=p.x;mouse.y=-p.z;}}
canvas.addEventListener('pointerdown',e=>{canvas.focus();canvas.setPointerCapture(e.pointerId);mouse.active=true;pointer(e);changedAt=performance.now();});
canvas.addEventListener('pointermove',pointer);canvas.addEventListener('pointerup',()=>mouse.active=false);canvas.addEventListener('pointercancel',()=>mouse.active=false);
const down=(...ks)=>ks.some(k=>keys.has(k))?1:0;
function advance(inputOverride=null){
  if(replaying){if(frame<states.length-1){frame++;state=states[frame];}else playing=false;return;}
  if(state.status!=='playing' && !(state.status==='fallen'&&state.fallAge<1.2)){playing=false;return;}
  const input=inputOverride??{forward:down('KeyW','ArrowUp')-down('KeyS','ArrowDown'),turn:down('KeyD','ArrowRight')-down('KeyA','ArrowLeft'),swatter:{...mouse}};
  record.inputs.push(input);state=step(state,input);states.push(state);frame=states.length-1;
  if(changedAt!==null){latency.push(performance.now()-changedAt);changedAt=null;}
}
function draw(){
  const width=canvas.clientWidth,height=canvas.clientHeight;
  if(canvas.width!==width||canvas.height!==height){renderer.setSize(width,height,false);camera.aspect=width/height;camera.updateProjectionMatrix();}
  const fallAngle=state.status==='fallen'?Math.min(1,state.fallAge/.7)*Math.PI/2:0;
  actor.position.set(state.x,.13*Math.sin(fallAngle),-state.y);actor.rotation.set(-fallAngle,-state.heading,0);
  legs.forEach((l,i)=>l.rotation.x=state.status==='playing'?Math.sin(state.tick*.24+i*Math.PI)*Math.abs(state.speed)*.22:0);
  swatter.position.set(state.swatter.x,state.swatter.active?1.1:2.5,-state.swatter.y);swatter.material.emissive.setHex(state.swatter.active?0x55202a:0);
  if(view==='wide'){camera.position.set(8,9,11);camera.lookAt(0,.5,0);}
  if(view==='chase'){camera.position.set(state.x-Math.sin(state.heading)*3,2.6,-state.y+Math.cos(state.heading)*3);camera.lookAt(state.x,1,-state.y);}
  if(view==='orbit'){const a=state.tick*.004;camera.position.set(Math.sin(a)*10,8,Math.cos(a)*10);camera.lookAt(0,.5,0);}
  for(const mesh of cutaway)mesh.material.opacity=1;
  actor.visible=false;eyes.position.set(state.x,state.status==='fallen'?.3:1.58,-state.y);
  eyes.lookAt(state.x+Math.sin(state.heading),eyes.position.y,-state.y-Math.cos(state.heading));
  renderer.setRenderTarget(target);renderer.render(scene,eyes);renderer.readRenderTargetPixels(target,0,0,64,64,pixels);renderer.setRenderTarget(null);
  const noisy=sensorNoise(pixels,state.seed,state.tick), flipped=new Uint8ClampedArray(noisy.length);
  for(let y=0;y<64;y++)flipped.set(noisy.subarray(y*256,(y+1)*256),(63-y)*256);
  sensor.putImageData(new ImageData(flipped,64,64),0,0);
  for(const mesh of cutaway)mesh.material.opacity=.12;
  actor.visible=true;renderer.render(scene,camera);
  const sorted=[...latency].sort((a,b)=>a-b),quantile=p=>sorted.length?sorted[Math.floor((sorted.length-1)*p)].toFixed(1)+' ms':'not sampled';
  $('#state').textContent=`${replaying?'REPLAY':'LIVE'} · ${state.status}\nTime ${(state.tick*DT).toFixed(2)} s\nCommand ${state.speed.toFixed(2)} m/s\nGlass contact ticks ${state.glassContacts}\nSwatter hits ${state.swatterContacts}\n${state.contacts.join('\n')}\nInput → command p50/p95\n${quantile(.5)} / ${quantile(.95)}`;
  $('#play').textContent=playing?'Pause':'Play';$('#timeline').max=states.length-1;$('#timeline').value=frame;
}
$('#play').onclick=()=>{playing=!playing;keys.clear();};$('#step').onclick=()=>{playing=false;advance();draw();};
$('#reset').onclick=()=>{const seed=Number($('#seed').value)>>>0;state=create(seed);states=[state];record={version:1,controller:CONTROLLER,seed,inputs:[],forces:'not simulated',sensor:'RGB64 seeded noise'};frame=0;replaying=false;playing=true;keys.clear();latency.length=0;};
$('#replay').onclick=()=>{states=replay(record);state=states[0];frame=0;replaying=true;playing=true;keys.clear();};
$('#timeline').oninput=()=>{playing=false;replaying=true;frame=Number($('#timeline').value);state=states[frame];draw();};
$('#camera').onchange=e=>view=e.target.value;
$('#export').onclick=()=>{const blob=new Blob([JSON.stringify({...record,states},null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`human-fly-stand-in-${record.seed}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
window.__game={ready:true,state:()=>structuredClone(state),record:()=>structuredClone(record),step:advance,draw,
  seek:i=>{playing=false;replaying=true;frame=i;state=states[i];draw();},reset:()=>$('#reset').click(),
  sensor:()=>Array.from(sensor.getImageData(0,0,64,64).data)};
function loop(now){accumulator+=Math.min(.1,(now-last)/1000);last=now;while(accumulator>=DT){if(playing)advance();accumulator-=DT;}draw();requestAnimationFrame(loop);}requestAnimationFrame(loop);
