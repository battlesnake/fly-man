import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {mechanicsOverlay} from './mechanics.js';

const payload=JSON.parse(document.querySelector('#motion-data').textContent);
const clips=payload.clips, select=document.querySelector('#clip'), slider=document.querySelector('#frame');
const canvas=document.querySelector('canvas'), renderer=new THREE.WebGLRenderer({canvas,antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
const scene=new THREE.Scene(); scene.background=new THREE.Color('#101c26');
const updateMechanics=mechanicsOverlay(scene);
const camera=new THREE.PerspectiveCamera(40,1,.02,100); camera.up.set(0,0,1);
const controls=new OrbitControls(camera,canvas); controls.target.set(0,0,.9);
scene.add(new THREE.AmbientLight(0xffffff,2));
const grid=new THREE.GridHelper(8,32,0x4a6677,0x283c48); grid.rotation.x=Math.PI/2; scene.add(grid);
const edges=[['pelvis','sternum'],['sternum','head_neck']];
for(const s of ['r','l']) edges.push(['pelvis',`femur_${s}`],[`femur_${s}`,`tibia_${s}`],[`tibia_${s}`,`talus_${s}`],[`talus_${s}`,`toes_${s}`],['sternum',`humerus_${s}`],[`humerus_${s}`,`ulna_${s}`],[`ulna_${s}`,`proximal_row_${s}`]);
function skeleton(color){
 const dots=Array.from({length:17},()=>{const x=new THREE.Mesh(new THREE.SphereGeometry(.023,10,8),new THREE.MeshBasicMaterial({color}));scene.add(x);return x});
 const positions=new Float32Array(edges.length*6),geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(positions,3));
 const lines=new THREE.LineSegments(geometry,new THREE.LineBasicMaterial({color}));lines.frustumCulled=false;scene.add(lines);return {dots,lines,positions};
}
const target=skeleton(0xf2bf78),body=skeleton(0x7be1ca);
if(payload.kind==='physical'){target.lines.visible=false;for(const dot of target.dots)dot.visible=false}
let chosen=0,frame=0,playing=false,last=0,accumulator=0,mode=payload.kind==='physical'?'chase':'wide';
controls.enabled=mode==='orbit';
for(const [i,c] of clips.entries()){const o=document.createElement('option');o.value=i;o.textContent=`${c.category} · ${c.source_name}`;select.append(o)}
function updateSkeleton(s,points,names,offset){
 for(let i=0;i<17;i++)s.dots[i].position.set(points[i][0]+offset,points[i][1],points[i][2]);
 for(let e=0;e<edges.length;e++)for(let k=0;k<2;k++){const p=points[names.indexOf(edges[e][k])];s.positions.set([p[0]+offset,p[1],p[2]],6*e+3*k)}
 s.lines.geometry.attributes.position.needsUpdate=true;
}
function resetCamera(){
 const c=clips[chosen],p=c.model[frame][0];let x=p[0],y=p[1],distance=4.5;
 if(mode==='wide'){const xs=c.model.map(f=>f[0][0]),ys=c.model.map(f=>f[0][1]);x=(Math.min(...xs)+Math.max(...xs))/2;y=(Math.min(...ys)+Math.max(...ys))/2;distance=Math.max(4.5,Math.max(...xs)-Math.min(...xs)+2,Math.max(...ys)-Math.min(...ys)+2)}
 camera.position.set(x+distance*.7,y-distance,distance*.5+.5);controls.target.set(x,y,.9);controls.update();
}
function draw(){
 const c=clips[chosen];slider.max=c.time.length-1;slider.value=frame;
 const separate=payload.kind!=='physical'&&document.querySelector('#separate').checked;
 updateSkeleton(target,c.target[frame],c.names,separate?-1:0);updateSkeleton(body,c.model[frame],c.names,separate?1:0);
 const p=c.model[frame][0];
 grid.position.set(Math.round(p[0]*4)/4,Math.round(p[1]*4)/4,0);
 if(mode==='chase'){camera.position.set(p[0]+3.5,p[1]-4.5,2.7);controls.target.set(p[0],p[1],.9);controls.update()}
 document.querySelector('#time').textContent=`${c.time[frame].toFixed(2)} / ${c.time.at(-1).toFixed(2)} s · frame ${frame}`;
 document.querySelector('#stats').textContent=payload.kind==='physical'?`${c.passed?(c.successLabel||'Survived 16 s'):(c.failureLabel||'Failed physical gate')} · ${c.fallTime===null?'no recorded fall':`failure at ${c.fallTime.toFixed(2)} s`} · ${c.controlLabel||'muscle-driven, no actor reference queries'}${c.rms===undefined?'':` · relative marker RMS ${(c.rms*100).toFixed(1)} cm`}`:`${c.passed?'Passed':'Failed'} kinematic screen · coordinate RMS ${(c.rms*100).toFixed(1)} cm · worst marker ${(c.maximum*100).toFixed(1)} cm · no physical qualification`;
 document.querySelector('#source').href=c.report;
 const mechanics=updateMechanics(c,frame);
 const width=canvas.clientWidth,height=canvas.clientHeight;
 renderer.setSize(width,height,false);camera.aspect=width/height;camera.updateProjectionMatrix();renderer.render(scene,camera);
 const visibleMarkers=body.dots.filter(d=>{const p=d.position.clone().project(camera);return Math.abs(p.x)<1&&Math.abs(p.y)<1&&Math.abs(p.z)<1}).length;
 window.mocapView={clip:chosen,frame,mode,clips:clips.length,playing,kinematicOnly:payload.kind!=='physical',visibleMarkers,...mechanics};
}
select.onchange=()=>{chosen=Number(select.value);frame=0;accumulator=0;resetCamera();draw()};
slider.oninput=()=>{frame=Number(slider.value);draw()};
document.querySelector('#play').onclick=()=>{playing=!playing;document.querySelector('#play').textContent=playing?'Pause':'Play';draw()};
document.querySelector('#separate').onchange=draw;
for(const b of document.querySelectorAll('[data-camera]'))b.onclick=()=>{mode=b.dataset.camera;controls.enabled=mode==='orbit';resetCamera();draw()};
controls.addEventListener('change',()=>{if(mode==='orbit')draw()});
function animate(t){requestAnimationFrame(animate);if(document.hidden){last=t;return}if(t-last<33)return;const dt=Math.min((t-last)/1000,.15);last=t;
 if(playing){const c=clips[chosen];accumulator+=dt*Number(document.querySelector('#speed').value);while(accumulator>=c.dt){accumulator-=c.dt;frame=(frame+1)%c.time.length}}
 draw();
}
resetCamera();draw();requestAnimationFrame(animate);
