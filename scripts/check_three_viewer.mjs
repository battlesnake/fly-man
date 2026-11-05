// Verify the real standalone viewer in software WebGL, with no local GPU usage.
import {spawn} from 'node:child_process';
import {mkdtemp,writeFile,rm} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';

const output=resolve(process.argv[2]||'artifacts/three-viewer');
const balance=process.argv.includes('--balance');
const scratch='/home/mark/tmp/human-fly/tmp';
const profile=await mkdtemp(join(scratch,'three-browser-check-'));
const browser=spawn('/opt/google/chrome/chrome',[
 '--headless','--disable-gpu','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader',
 '--disable-vulkan','--no-first-run','--no-default-browser-check','--disable-background-networking',
 '--disable-sync','--disable-extensions','--disable-component-update','--remote-debugging-pipe',
 `--user-data-dir=${profile}`,'--window-size=1440,1000','about:blank',
],{stdio:['ignore','ignore','pipe','pipe','pipe'],env:{...process.env,DBUS_SESSION_BUS_ADDRESS:`unix:path=${scratch}/no-dbus`}});
let next=0,buffer='',stderr='',errors=[],network=[];const pending=new Map();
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
 for(let i=0;i<240;i++){const ready=await evaluate(s,'window.__viewer?.ready||window.__viewerError');if(ready)break;await delay(100)}
 assert.equal(await evaluate(s,'window.__viewer?.ready'),true,await evaluate(s,'window.__viewerError'));
 const gpu=await evaluate(s,"(()=>{const gl=document.querySelector('#viewport').getContext('webgl2'),ext=gl.getExtension('WEBGL_debug_renderer_info');return ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):'unknown'})()");
 assert.match(gpu,/SwiftShader/i,'Software renderer required');
 const initial=await evaluate(s,'__viewer.state()');assert.equal(initial.geometryCount,146);assert(initial.muscleCount>100);
 const stepped=await evaluate(s,"document.querySelector('#next').click();__viewer.state()");assert.equal(stepped.frame,1);assert(Math.abs(stepped.time-.02)<1e-8);
 await evaluate(s,"document.querySelector('#previous').click()");assert.equal((await evaluate(s,'__viewer.state()')).frame,0);
 const scrub=await evaluate(s,"document.querySelector('#timeline').value=125;document.querySelector('#timeline').dispatchEvent(new Event('input'));__viewer.state()");assert(Math.abs(scrub.time-2.5)<1e-8);
 await screenshot(s,'preview-chase.png');
 const geometry=[];
 const runCount=await evaluate(s,'__viewer.runs().length');
 for(let run=0;run<runCount;run++){
  await evaluate(s,`__viewer.selectRun(${run})`);
  const checks=await evaluate(s,'__viewer.probes().flatMap(frame=>__viewer.verifyFrame(frame))');
  const maximum=Math.max(...checks.map(p=>distance(p.expected,p.actual)));assert(maximum<1e-5,`World-space mesh error ${maximum}`);
  geometry.push({run,vertices:checks.length,maxWorldVertexError:maximum});
 }
 await evaluate(s,`__viewer.selectRun(${balance?18:2})`);
 const wideStart=await evaluate(s,"document.querySelector('[data-camera=wide]').click();__viewer.seek(0);__viewer.state()");
 const wideEnd=await evaluate(s,"__viewer.seek(1000);__viewer.state()");assert.equal(distance(wideStart.camera,wideEnd.camera),0);assert.equal(distance(wideStart.target,wideEnd.target),0);
 await screenshot(s,'preview-wide.png');
 const chaseStart=await evaluate(s,"document.querySelector('[data-camera=chase]').click();__viewer.seek(0);__viewer.state()");
 const chaseEnd=await evaluate(s,"__viewer.seek(1000);__viewer.state()");assert(distance(chaseStart.camera,chaseEnd.camera)>10);
 assert(distance(chaseStart.camera.map((v,i)=>v-chaseStart.target[i]),chaseEnd.camera.map((v,i)=>v-chaseEnd.target[i]))<1e-6);
 const orbitStart=await evaluate(s,"document.querySelector('[data-camera=orbit]').click();__viewer.state()");
 const rect=await evaluate(s,"(()=>{const r=document.querySelector('#viewport').getBoundingClientRect();return {x:r.x+r.width*.5,y:r.y+r.height*.5}})()");
 await send('Input.dispatchMouseEvent',{type:'mousePressed',x:rect.x,y:rect.y,button:'left',clickCount:1},s);
 await send('Input.dispatchMouseEvent',{type:'mouseMoved',x:rect.x+100,y:rect.y+20,button:'left',buttons:1},s);
 await send('Input.dispatchMouseEvent',{type:'mouseReleased',x:rect.x+100,y:rect.y+20,button:'left',clickCount:1},s);
 const orbitEnd=await evaluate(s,'__viewer.state()');assert(distance(orbitStart.camera,orbitEnd.camera)>.1);
 await send('Input.dispatchMouseEvent',{type:'mouseWheel',x:rect.x,y:rect.y,deltaX:0,deltaY:-100},s);
 const zoom=await evaluate(s,'__viewer.state()');assert(distance(zoom.camera,zoom.target)<distance(orbitEnd.camera,orbitEnd.target));
 const fixedOrbit=await evaluate(s,"document.querySelector('#follow').click();__viewer.state()");
 const fixedAfter=await evaluate(s,'__viewer.seek(400);__viewer.state()');assert.equal(distance(fixedOrbit.camera,fixedAfter.camera),0);
 await evaluate(s,"document.querySelector('#follow').click();document.querySelector('#reference').click();document.querySelector('#events button').click()");
 const failure=await evaluate(s,"({state:__viewer.state(),event:document.querySelector('#event').textContent})");assert.equal(failure.state.frame,1217);assert.match(failure.event,/limit crossed/);assert.equal(failure.state.reference,true);
 assert(distance(failure.state.target,failure.state.bodyTarget)<1e-6,'Re-enabling follow must recenter on the human');
 await screenshot(s,'preview-tracking-failure.png');
 await evaluate(s,'__viewer.selectRun(4)');
 const push=await evaluate(s,"document.querySelector('[data-camera=chase]').click();document.querySelector('#events button').click();({state:__viewer.state(),event:document.querySelector('#event').textContent})");assert.equal(push.state.pushVisible,true);assert.match(push.event,balance?/100 N/:/20 N/);
 await screenshot(s,'preview-push.png');
 await evaluate(s,'__viewer.seek(55)');assert.equal((await evaluate(s,'__viewer.state()')).pushVisible,false);
 await evaluate(s,"__viewer.seek(0);document.querySelector('#play').click()");await delay(800);
 const played=await evaluate(s,"document.querySelector('#play').click();__viewer.state()");assert(played.frame>0);assert.equal(played.playing,false);
 const forceChecks=[];
 if(balance){
  for(let run=0;run<runCount;run++){
   await evaluate(s,`__viewer.selectRun(${run})`);
   const m=await evaluate(s,`JSON.parse(document.querySelector('#run-data').textContent).runs[${run}].metrics`);
   const pulse=m.disturbances.config.push;
   if(pulse){
    await evaluate(s,`__viewer.seek(${Math.round(pulse.start_seconds/m.control_dt)})`);
    const state=await evaluate(s,'__viewer.state()'),sample=await evaluate(s,'__viewer.forceSample()');
    assert.equal(state.pushVisible,true);assert.deepEqual(sample.forces.slice(3),pulse.force_world_newtons);
    const f=sample.forces.slice(3),magnitude=Math.hypot(...f),length=Math.min(1.1,.25+magnitude*.008);
    const expected=sample.points.slice(3).map((x,i)=>x-f[i]/magnitude*length);
    assert(distance(state.pushOrigin,expected)<1e-6,'Arrow tip must touch the applied anatomical point');
    await evaluate(s,`__viewer.seek(${Math.round((pulse.start_seconds+pulse.duration_seconds)/m.control_dt)})`);
    assert.equal((await evaluate(s,'__viewer.state()')).pushVisible,false);
   }
   if(m.physical_fall){
    await evaluate(s,`__viewer.seek(${Math.round(m.physical_fall.time/m.control_dt)+25})`);
    assert.match(await evaluate(s,"document.querySelector('#event').textContent"),/Physical fall/);
    if(run===18)await screenshot(s,'preview-full-fall.png');
   }
   forceChecks.push({run,point:pulse?.location||null,fall:m.physical_fall?.time||null});
  }
  await evaluate(s,'__viewer.selectRun(16)');
  await evaluate(s,'__viewer.seek(100)');
  assert.equal((await evaluate(s,'__viewer.state()')).windVisible,true);
 }
 const external=network.filter(url=>/^https?:/.test(url));assert.deepEqual(external,[]);assert.deepEqual(errors,[]);
 const report={passed:true,renderer:gpu,initial,stepped,scrub,geometry,forceChecks,wideCameraFixed:true,chaseFollows:true,mouseOrbitChanged:true,mouseZoomChanged:true,orbitTargetCanBeFixed:true,failure,push,played,externalRequests:external,javascriptExceptions:errors};
 await writeFile(join(output,'browser-check.json'),JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));
}catch(error){console.error(stderr);throw error}
finally{try{await send('Browser.close')}catch{}if(browser.exitCode===null)await Promise.race([new Promise(resolve=>browser.once('exit',resolve)),delay(3000)]);if(browser.exitCode===null)browser.kill('SIGTERM');await rm(profile,{recursive:true,force:true})}
