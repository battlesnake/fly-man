// Exercise the exported articulated viewer in software WebGL.
import {spawn} from 'node:child_process';
import {mkdtemp,writeFile,rm} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';

const output=resolve(process.argv[2]);
const scratch='/home/mark/tmp/human-fly/tmp';
const profile=await mkdtemp(join(scratch,'fullbody-browser-'));
const browser=spawn('/opt/google/chrome/chrome',[
 '--headless','--disable-gpu','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader',
 '--disable-vulkan','--no-first-run','--no-default-browser-check','--disable-background-networking',
 '--disable-sync','--disable-extensions','--disable-component-update','--remote-debugging-pipe',
 `--user-data-dir=${profile}`,'--window-size=1440,1000','about:blank',
],{stdio:['ignore','ignore','pipe','pipe','pipe'],env:{...process.env,DBUS_SESSION_BUS_ADDRESS:`unix:path=${scratch}/no-dbus`}});
let next=0,buffer='',stderr='';const pending=new Map(),errors=[],network=[];
browser.stderr.on('data',chunk=>{stderr=(stderr+chunk).slice(-6000)});
browser.stdio[4].on('data',chunk=>{buffer+=chunk;let end;while((end=buffer.indexOf('\0'))>=0){const m=JSON.parse(buffer.slice(0,end));buffer=buffer.slice(end+1);if(m.id){const p=pending.get(m.id);if(p){clearTimeout(p.timer);pending.delete(m.id);m.error?p.reject(new Error(JSON.stringify(m.error))):p.resolve(m.result)}}if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails);if(m.method==='Network.requestWillBeSent')network.push(m.params.request.url)}});
function send(method,params={},sessionId){return new Promise((resolve,reject)=>{const id=++next,timer=setTimeout(()=>{pending.delete(id);reject(new Error(`CDP timeout ${method}`))},20000);pending.set(id,{resolve,reject,timer});browser.stdio[3].write(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})})+'\0')})}
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function evaluate(sessionId,expression){const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},sessionId);if(r.exceptionDetails)throw new Error(JSON.stringify(r.exceptionDetails));return r.result.value}
async function screenshot(sessionId,name){await delay(250);const {data}=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},sessionId);await writeFile(join(output,name),Buffer.from(data,'base64'))}
const distance=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
try{
 const {targetId}=await send('Target.createTarget',{url:'about:blank'});
 const {sessionId:s}=await send('Target.attachToTarget',{targetId,flatten:true});
 for(const name of ['Runtime','Page','Network'])await send(name+'.enable',{},s);
 await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1000,deviceScaleFactor:1,mobile:false},s);
 await send('Page.navigate',{url:pathToFileURL(join(output,'index.html')).href},s);
 await send('Target.activateTarget',{targetId});
 for(let i=0;i<240;i++){if(await evaluate(s,'window.__viewer?.ready||window.__viewerError'))break;await delay(100)}
 assert.equal(await evaluate(s,'window.__viewer?.ready'),true,await evaluate(s,'window.__viewerError'));
 const renderer=await evaluate(s,"(()=>{const gl=document.querySelector('#viewport').getContext('webgl2'),ext=gl.getExtension('WEBGL_debug_renderer_info');return ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):'unknown'})()");
 assert.match(renderer,/SwiftShader/i);
 const metadata=await evaluate(s,"(()=>{const d=JSON.parse(document.querySelector('#run-data').textContent);return {body:d.body_variant,hidden:d.tendons_hidden,geoms:d.geometry.geoms.length,runs:d.runs.map(r=>({label:r.label,metrics:r.metrics,frames:r.times.length}))}})()");
 assert.equal(metadata.body,'full');assert.equal(metadata.hidden,true);
 const initial=await evaluate(s,'__viewer.state()');assert.equal(initial.geometryCount,metadata.geoms);assert.equal(initial.muscleCount,0);
 assert.equal(await evaluate(s,"document.querySelector('#muscles').disabled"),true);
 const stepped=await evaluate(s,"document.querySelector('#next').click();__viewer.state()");assert.equal(stepped.frame,1);assert(Math.abs(stepped.time-.02)<1e-8);
 await evaluate(s,"document.querySelector('#previous').click()");assert.equal((await evaluate(s,'__viewer.state()')).frame,0);
 const scrub=await evaluate(s,"document.querySelector('#timeline').value=50;document.querySelector('#timeline').dispatchEvent(new Event('input'));__viewer.state()");assert(Math.abs(scrub.time-1)<1e-8);
 const measurementChecks=await evaluate(s,`(()=>{
  const r=JSON.parse(document.querySelector('#run-data').textContent).runs[0].telemetry[50],b=r.balance;
  if(!b)return {available:false};
  const expected={
   load:'Right: '+b.feet.r.normal_force_newtons.toFixed(0)+' N · Left: '+b.feet.l.normal_force_newtons.toFixed(0)+' N',
   velocity:'Forward X: '+b.com_velocity_world[0].toFixed(2)+' m/s · Sideways Y: '+b.com_velocity_world[1].toFixed(2)+' m/s',
   tilt:'Trunk tilt: '+(Math.acos(Math.min(1,Math.max(-1,b.upright_cosine)))*180/Math.PI).toFixed(2)+' °',
   pose:'Joint error: '+r.pose_mae.toFixed(4)+' rad'};
  const checks=[];
  for(const [mode,wanted] of Object.entries(expected)){
   const select=document.querySelector('#chart-mode');select.value=mode;select.dispatchEvent(new Event('change'));
   checks.push({mode,expected:wanted,actual:document.querySelector('#chart-values').textContent,frame:__viewer.state().frame});
  }
  document.querySelector('#chart-mode').value='load';document.querySelector('#chart-mode').dispatchEvent(new Event('change'));
  return {available:true,checks};
 })()`);
 for(const check of measurementChecks.checks||[]){assert.equal(check.actual,check.expected);assert.equal(check.frame,50)}
 const chartWindow=await evaluate(s,`(()=>{
  const selector=document.querySelector('#chart-window');selector.value='near';selector.dispatchEvent(new Event('change'));
  __viewer.seek(100);const moved={...document.querySelector('#chart').dataset,frame:__viewer.state().frame,time:__viewer.state().time};
  __viewer.seek(50);return {moved,returned:{...document.querySelector('#chart').dataset,frame:__viewer.state().frame}};
 })()`);
 const duration=Number(metadata.runs[0].metrics.simulation_seconds),span=Math.min(3,duration);
 assert(Math.abs(Number(chartWindow.moved.start)-Math.max(0,Math.min(chartWindow.moved.time-span/2,duration-span)))<1e-8);
 assert(Math.abs(Number(chartWindow.moved.end)-Number(chartWindow.moved.start)-span)<1e-8);
 assert.equal(chartWindow.returned.frame,50);
 await screenshot(s,'preview-chase.png');
 await evaluate(s,"document.querySelector('.chart-wrap').scrollIntoView({block:'end'})");
 await screenshot(s,'preview-measurements.png');
 await evaluate(s,'window.scrollTo(0,0)');
 const checks=[];let capturedFall=false,capturedPush=false,capturedCentroidal=false,capturedTakeover=false,capturedSupport=false,capturedInvalid=false;
 for(let run=0;run<metadata.runs.length;run++){
  await evaluate(s,`__viewer.selectRun(${run})`);
  const probes=await evaluate(s,'__viewer.probes().flatMap(frame=>__viewer.verifyFrame(frame))');
  const maximum=Math.max(...probes.map(p=>distance(p.expected,p.actual)));assert(maximum<1e-5);
  const m=metadata.runs[run].metrics,config=m.disturbances?.config,pulses=config?.pushes||(config?.push?[config.push]:[]);
  const controllerText=await evaluate(s,"document.querySelector('#run-subtitle').textContent");
  if(m.actor_balance_feature_version==='graph-impact-readout-v1'){
   assert.match(controllerText,/load-triggered graph output adjustment/);
   if(m.training_algorithm==='supervised_impact_readout'&&m.controller_type==='graph')assert.match(controllerText,/readout fit updates/);
   assert.doesNotMatch(controllerText,/force-activated balance input/);
  }
  const support=await evaluate(s,`(()=>{
   const panel=document.querySelector('#support-details');if(!panel)return {implemented:false};
   panel.open=true;__viewer.seek(50);
   const state=__viewer.state(),source=JSON.parse(document.querySelector('#run-data').textContent).runs[${run}].telemetry[state.frame].aligned_balance;
   return {implemented:true,map:__viewer.supportMap(),source,text:document.querySelector('#support-values').textContent};
  })()`);
  if(support.implemented){
   assert.equal(support.map.available,!!support.source);
   if(support.map.available){
    assert.deepEqual(support.map.com,support.source.com_world.slice(0,2));
    assert.deepEqual(support.map.hull,support.source.contact_solver.support_hull_xy_m);
    assert.deepEqual(support.map.cop,support.source.contact_solver.centre_of_pressure_world_m?.slice(0,2)||null);
    assert.deepEqual(support.map.braking,support.source.targets.pendulum_approximation_valid?support.source.targets.braking_cmp_world_xy_m:null);
    for(const side of ['r','l']){
     assert.deepEqual(support.map.feet[side].point,support.source.feet[side].position_world.slice(0,2));
     const [px,py]=support.map.projected.feet[side],scale=support.map.metresPerPixel;
     assert(Math.abs((px-support.map.centre[0])*scale-(support.map.feet[side].point[0]-support.map.com[0]))<1e-10);
     assert(Math.abs((support.map.centre[1]-py)*scale-(support.map.feet[side].point[1]-support.map.com[1]))<1e-10);
    }
    assert.match(support.text,support.map.braking?/not a reachable foot-landing target/:/Braking approximation unavailable/);
    if(!capturedSupport){await evaluate(s,"document.querySelector('#support-details').scrollIntoView({block:'center'})");await screenshot(s,'preview-support.png');capturedSupport=true}
   }
   if(m.physics_backend==='mujoco_warp-float32'&&support.map.available){
    const reset=await evaluate(s,'__viewer.seek(0);__viewer.supportMap()');
    assert.equal(reset.contactAvailable,false);assert.deepEqual(reset.hull,[]);assert.equal(reset.cop,null);
    assert.equal(reset.feet.r.load,null);assert.equal(reset.feet.l.load,null);
   }
   await evaluate(s,"document.querySelector('#support-details').open=false;__viewer.seek(50);window.scrollTo(0,0)");
  }
  const centroidalChecks=await evaluate(s,`(()=>{
   __viewer.seek(50);
   const state=__viewer.state(),rows=JSON.parse(document.querySelector('#run-data').textContent).runs[${run}].telemetry;
   const select=document.querySelector('#chart-mode'),b=rows[state.frame].aligned_balance;
   const modes=['momentum','angular','regions-x','regions-y','regions-z'];
   if(!b)return {available:false,disabled:modes.every(mode=>[...select.options].find(o=>o.value===mode).disabled)};
   const unit='kg·m²/s',checks=[],sums=[];
   const expected={momentum:['X','Y'].map((axis,i)=>'Momentum error '+axis+': '+b.targets.horizontal_momentum_error_kg_m_s[i].toFixed(2)+' kg·m/s').join(' · '),
    angular:['X','Y','Z'].map((axis,i)=>'Net L'+axis+': '+b.whole_body_angular_momentum[i].toFixed(2)+' '+unit).join(' · ')};
   for(const [i,axis] of ['x','y','z'].entries()){
    const r=b.angular_by_region_kg_m2_s,values=[b.whole_body_angular_momentum[i],r['right-arm'][i]+r['left-arm'][i],r['trunk-head-pelvis'][i],r['right-leg'][i]+r['left-leg'][i]];
    expected['regions-'+axis]=['Whole body','Arms','Trunk','Legs'].map((name,j)=>name+': '+values[j].toFixed(2)+' '+unit).join(' · ');
    sums.push(Math.abs(values[0]-values[1]-values[2]-values[3]));
   }
   for(const mode of modes){if([...select.options].find(o=>o.value===mode).disabled)throw new Error('Available measurement chart disabled: '+mode);select.value=mode;select.dispatchEvent(new Event('change'));checks.push({mode,expected:expected[mode],actual:document.querySelector('#chart-values').textContent})}
   select.value='load';select.dispatchEvent(new Event('change'));
   return {available:true,checks,sums};
  })()`);
  if(!centroidalChecks.available)assert.equal(centroidalChecks.disabled,true);
  for(const check of centroidalChecks.checks||[])assert.equal(check.actual,check.expected);
  for(const error of centroidalChecks.sums||[])assert(error<1e-6);
  if(m.physics_backend==='mujoco_warp-float32'&&centroidalChecks.available){
   await evaluate(s,"__viewer.seek(0);document.querySelector('#chart-mode').value='load';document.querySelector('#chart-mode').dispatchEvent(new Event('change'))");
   assert.equal(await evaluate(s,"document.querySelector('#chart-values').textContent"),'Right: unavailable · Left: unavailable');
   await evaluate(s,'__viewer.seek(50)');
   assert.doesNotMatch(await evaluate(s,"document.querySelector('#chart-values').textContent"),/unavailable|NaN/);
  }
  if(centroidalChecks.available&&!capturedCentroidal){
   await evaluate(s,"document.querySelector('#chart-mode').value='regions-x';document.querySelector('#chart-mode').dispatchEvent(new Event('change'));document.querySelector('.chart-wrap').scrollIntoView({block:'end'})");
   await screenshot(s,'preview-centroidal.png');capturedCentroidal=true;
   await evaluate(s,"document.querySelector('#chart-mode').value='load';document.querySelector('#chart-mode').dispatchEvent(new Event('change'));window.scrollTo(0,0)");
  }
  const subtitle=await evaluate(s,"document.querySelector('#run-subtitle').textContent");
  if(m.controller_type.startsWith('graph'))assert.match(subtitle,/fly graph/i);
  if(m.controller_type==='graph_planner_teaching'){
    assert.match(subtitle,/Frozen fly graph/);
    assert.match(subtitle,m.planner_teaching.branch==='unchanged'?/unchanged search control/:/offline searched correction/);
    assert.match(await evaluate(s,"document.querySelector('#footnote').textContent"),/not a learned recovery controller/);
  }
  if(m.physics_backend==='mujoco_warp-float32')assert.match(subtitle,/Warp GPU physics/);
  if(m.controller_type==='graph_noise_probe'){
    assert.match(subtitle,/frozen/);assert.match(subtitle,/no learning/);
    assert.ok(subtitle.includes(`σ=${m.raw_coordinate_std??m.exploration_std}`));
    if(m.raw_coordinate_std!=null){
      assert.match(subtitle,/8-coordinate noise/);
      assert.match(subtitle,/bounded muscle corrections/);
      assert.doesNotMatch(subtitle,/unclipped|undefined/);
    }
  }
  if(m.controller_type==='graph'&&m.training_algorithm==='episodic_readout_search'){
    assert.match(subtitle,/search simulation steps/);assert.doesNotMatch(subtitle,/imitation updates/);
  }
  if(m.controller_type.endsWith('_replay'))assert.match(subtitle,/commands replayed/);
  if(/^graph_teacher_(?:(legs|upper|arms)_)?rescue$/.test(m.controller_type)||m.controller_type==='graph_teacher_timed_correction'){
   assert.match(subtitle,/teacher .*takeover/);
   const takeover=m.correction||m.rescue;
   if(m.controller_type==='graph_teacher_timed_correction')assert.match(subtitle,/training-only timed correction/);
   if(takeover?.takeover_time!=null){
    await evaluate(s,"[...document.querySelectorAll('#events button')].find(b=>b.textContent.startsWith('Teacher takeover')).click()");
    assert(Math.abs((await evaluate(s,'__viewer.state()')).time-takeover.takeover_time)<1e-8);
    assert.match(await evaluate(s,"document.querySelector('#frame-hud').textContent"),/Teacher:/);
    if(m.controller_type==='graph_teacher_timed_correction'&&!capturedTakeover){await screenshot(s,'preview-teacher-takeover.png');capturedTakeover=true}
    await evaluate(s,`__viewer.seek(${Math.round(takeover.takeover_time/m.control_dt)-1})`);
    assert.match(await evaluate(s,"document.querySelector('#frame-hud').textContent"),/Fly: all muscles/);
   }
  }
  for(const pulse of pulses.filter(p=>m.simulation_seconds>p.start_seconds&&!(m.disturbances.pushes_cancelled_at_seconds!=null&&m.disturbances.pushes_cancelled_at_seconds<=p.start_seconds))){
   await evaluate(s,`__viewer.seek(${Math.round(pulse.start_seconds/m.control_dt)})`);
   const state=await evaluate(s,'__viewer.state()'),sample=await evaluate(s,'__viewer.forceSample()');
   assert.equal(state.pushVisible,true);assert(distance(sample.forces.slice(3),pulse.force_world_newtons)<1e-4);
   const f=sample.forces.slice(3),magnitude=Math.hypot(...f),length=Math.min(1.1,.25+magnitude*.008);
   assert(distance(state.pushOrigin,sample.points.slice(3).map((x,i)=>x-f[i]/magnitude*length))<1e-6);
   if(!capturedPush){await screenshot(s,'preview-push.png');capturedPush=true}
   if(pulse.start_seconds+pulse.duration_seconds<=m.simulation_seconds+1e-9){
    await evaluate(s,`__viewer.seek(${Math.round((pulse.start_seconds+pulse.duration_seconds)/m.control_dt)})`);
    assert.equal((await evaluate(s,'__viewer.state()')).pushVisible,false);
   }
  }
  if(m.physical_fall){
   const firstFall=Math.round(m.physical_fall.time/m.control_dt);
   const lastFallFrame=m.invalid_transition?Math.round(m.invalid_transition.time/m.control_dt)-1:metadata.runs[run].frames-1;
   const afterFall=Math.min(firstFall+25,lastFallFrame);assert(afterFall>=firstFall);
   await evaluate(s,`__viewer.seek(${afterFall})`);
   assert.match(await evaluate(s,"document.querySelector('#event').textContent"),/Physical fall/);
   if(!capturedFall){await screenshot(s,'preview-fall.png');capturedFall=true}
  }
  if(m.invalid_transition){
   await evaluate(s,`__viewer.seek(${metadata.runs[run].frames-1})`);
   assert.match(await evaluate(s,"document.querySelector('#event').textContent"),/Simulator stopped/);
   if(!capturedInvalid){await screenshot(s,'preview-invalid.png');capturedInvalid=true}
  }
  checks.push({run,label:metadata.runs[run].label,vertices:probes.length,maxWorldVertexError:maximum,fall:m.physical_fall?.time||null,centroidalChecks});
 }
 await evaluate(s,'__viewer.selectRun(0)');
 const wideStart=await evaluate(s,"document.querySelector('[data-camera=wide]').click();__viewer.seek(0);__viewer.state()");
 const wideEnd=await evaluate(s,'__viewer.seek(100);__viewer.state()');assert.equal(distance(wideStart.camera,wideEnd.camera),0);assert.equal(distance(wideStart.target,wideEnd.target),0);
 const wideVisibility=[];
 for(const frame of [0,100,Math.floor(metadata.runs[0].frames/2),metadata.runs[0].frames-1]){
  const visible=await evaluate(s,`__viewer.seek(${frame});__viewer.visibility()`);
  assert(visible.ndc.every(v=>Math.abs(v)<1),'Long-run subject must remain in the wide-camera frustum');
  assert.equal(visible.fogFraction,0,'Long-run subject must not disappear into fixed-distance fog');
  wideVisibility.push({frame,...visible});
 }
 await evaluate(s,'__viewer.seek(100)');
 await screenshot(s,'preview-wide.png');
 const chaseStart=await evaluate(s,"document.querySelector('[data-camera=chase]').click();__viewer.seek(0);__viewer.state()");
 const chaseEnd=await evaluate(s,'__viewer.seek(100);__viewer.state()');assert(distance(chaseStart.camera,chaseEnd.camera)>.5);
 assert(distance(chaseStart.camera.map((v,i)=>v-chaseStart.target[i]),chaseEnd.camera.map((v,i)=>v-chaseEnd.target[i]))<1e-6);
 const orbitStart=await evaluate(s,"document.querySelector('[data-camera=orbit]').click();__viewer.state()");
 const rect=await evaluate(s,"(()=>{const r=document.querySelector('#viewport').getBoundingClientRect();return {x:r.x+r.width*.5,y:r.y+r.height*.5}})()");
 await send('Input.dispatchMouseEvent',{type:'mousePressed',x:rect.x,y:rect.y,button:'left',clickCount:1},s);
 await send('Input.dispatchMouseEvent',{type:'mouseMoved',x:rect.x+100,y:rect.y+20,button:'left',buttons:1},s);
 await send('Input.dispatchMouseEvent',{type:'mouseReleased',x:rect.x+100,y:rect.y+20,button:'left',clickCount:1},s);
 const orbitEnd=await evaluate(s,'__viewer.state()');assert(distance(orbitStart.camera,orbitEnd.camera)>.1);
 await send('Input.dispatchMouseEvent',{type:'mouseWheel',x:rect.x,y:rect.y,deltaX:0,deltaY:-100},s);
 const zoom=await evaluate(s,'__viewer.state()');assert(distance(zoom.camera,zoom.target)<distance(orbitEnd.camera,orbitEnd.target));
 const fixed=await evaluate(s,"document.querySelector('#follow').click();__viewer.state()");
 const after=await evaluate(s,'__viewer.seek(200);__viewer.state()');assert.equal(distance(fixed.camera,after.camera),0);
 await evaluate(s,"document.querySelector('#follow').click();document.querySelector('#reference').click()");
 const followed=await evaluate(s,'__viewer.state()');assert(followed.reference);assert(distance(followed.target,followed.bodyTarget)<1e-6);
 await evaluate(s,"__viewer.seek(0);document.querySelector('#play').click()");await delay(800);
 const played=await evaluate(s,"document.querySelector('#play').click();__viewer.state()");assert(played.frame>0);assert.equal(played.playing,false);
 const external=network.filter(url=>/^https?:/.test(url));assert.deepEqual(external,[]);assert.deepEqual(errors,[]);
 const report={passed:true,renderer,body:metadata.body,runs:checks,initial,stepped,scrub,measurementChecks,chartWindow,wideFixed:true,wideVisibility,chaseFollows:true,mouseOrbit:true,mouseZoom:true,orbitHold:true,referenceToggle:true,played,capturedInvalid,externalRequests:external,javascriptExceptions:errors};
 await writeFile(join(output,'browser-check.json'),JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));
}catch(error){console.error(stderr);throw error}
finally{try{await send('Browser.close')}catch{}if(browser.exitCode===null)await Promise.race([new Promise(resolve=>browser.once('exit',resolve)),delay(3000)]);if(browser.exitCode===null)browser.kill('SIGTERM');await rm(profile,{recursive:true,force:true})}
