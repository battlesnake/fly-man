// Inspect a selected recorded fall without repeating physics or the full viewer test.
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
 const run=Number(process.argv[3]);
 assert(Number.isInteger(run) && run>=0 && run<metadata.runs.length);
 const m=metadata.runs[run].metrics;assert(m.physical_fall,'Selected run must have a recorded fall');
 await evaluate(s,`__viewer.selectRun(${run})`);
 await evaluate(s,"document.querySelector('[data-camera=chase]').click()");
 const first=Math.round(m.physical_fall.time/m.control_dt),last=metadata.runs[run].frames-1;
 const samples=[];
 for(const [name,frame] of [['approach',Math.max(0,first-10)],['aftermath',Math.min(last,first+25)]]){
  const state=await evaluate(s,`__viewer.seek(${frame});__viewer.state()`);
  assert.equal(state.selected,run);assert.equal(state.frame,frame);
  const filename=`selected-fall-${run}-${name}.png`;
  await screenshot(s,filename);samples.push({filename,state});
 }
 const external=network.filter(url=>/^https?:/.test(url));assert.deepEqual(external,[]);assert.deepEqual(errors,[]);
 const report={passed:true,run,label:metadata.runs[run].label,renderer,fall:m.physical_fall,invalid:m.invalid_transition,samples,externalRequests:external,javascriptExceptions:errors,scope:'Saved replay inspection only; no physics or controller evaluation.'};
 await writeFile(join(output,`selected-fall-${run}.json`),JSON.stringify(report,null,2)+'\n');
 console.log(JSON.stringify({passed:true,run,label:report.label,fall:report.fall}));
}catch(error){console.error(stderr);throw error}
finally{try{await send('Browser.close')}catch{}if(browser.exitCode===null)await Promise.race([new Promise(resolve=>browser.once('exit',resolve)),delay(3000)]);if(browser.exitCode===null)browser.kill('SIGTERM');await rm(profile,{recursive:true,force:true})}
