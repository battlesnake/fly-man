// Verify the local matched-video review using software Chrome.
import {spawn} from 'node:child_process';
import {mkdtemp,readFile,writeFile,rm} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';

const output=resolve(process.argv[2] || 'artifacts/fullbody-review');
const selection=JSON.parse(await readFile(join(output,'selection.json'),'utf8'));
const manifests=await Promise.all(selection.videos.map(async item=>JSON.parse(await readFile(join(item.render,'manifest.json'),'utf8'))));
const scratch='/home/mark/tmp/human-fly/tmp';
const profile=await mkdtemp(join(scratch,'fullbody-review-'));
const browser=spawn('/opt/google/chrome/chrome',[
 '--headless','--disable-gpu','--disable-vulkan','--no-first-run','--no-default-browser-check',
 '--disable-background-networking','--disable-sync','--disable-extensions',
 '--disable-component-update','--remote-debugging-pipe',`--user-data-dir=${profile}`,
 '--window-size=1440,1200','about:blank',
],{stdio:['ignore','ignore','pipe','pipe','pipe'],env:{...process.env,DBUS_SESSION_BUS_ADDRESS:`unix:path=${scratch}/no-dbus`}});
let next=0,buffer='',stderr='';const pending=new Map(),errors=[],network=[];
browser.stderr.on('data',chunk=>{stderr=(stderr+chunk).slice(-6000)});
browser.stdio[4].on('data',chunk=>{buffer+=chunk;let end;while((end=buffer.indexOf('\0'))>=0){const m=JSON.parse(buffer.slice(0,end));buffer=buffer.slice(end+1);if(m.id){const p=pending.get(m.id);if(p){clearTimeout(p.timer);pending.delete(m.id);m.error?p.reject(new Error(JSON.stringify(m.error))):p.resolve(m.result)}}if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails);if(m.method==='Network.requestWillBeSent')network.push(m.params.request.url)}});
function send(method,params={},sessionId){return new Promise((resolve,reject)=>{const id=++next,timer=setTimeout(()=>{pending.delete(id);reject(new Error(`CDP timeout ${method}`))},20000);pending.set(id,{resolve,reject,timer});browser.stdio[3].write(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})})+'\0')})}
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function evaluate(s,expression){const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},s);if(r.exceptionDetails)throw new Error(JSON.stringify(r.exceptionDetails));return r.result.value}
try{
 const {targetId}=await send('Target.createTarget',{url:'about:blank'});
 const {sessionId:s}=await send('Target.attachToTarget',{targetId,flatten:true});
 for(const domain of ['Runtime','Page','Network'])await send(`${domain}.enable`,{},s);
 await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1200,deviceScaleFactor:1,mobile:false},s);
 await send('Page.navigate',{url:pathToFileURL(join(output,'index.html')).href},s);
 await send('Target.activateTarget',{targetId});
 let ready=false;
 for(let i=0;i<100;i++){
  ready=await evaluate(s,`document.readyState==='complete'&&document.querySelectorAll('video').length===${manifests.length}&&[...document.querySelectorAll('video')].every(v=>v.readyState>=1)&&[...document.images].every(i=>i.complete&&i.naturalWidth>0)`);
  if(ready)break;await delay(100);
 }
 assert(ready,'Local media and progress plot must load');
 const media=await evaluate(s,"[...document.querySelectorAll('video')].map(v=>({duration:v.duration,error:v.error?.code||null,source:v.currentSrc}))");
 for(let i=0;i<media.length;i++){
  assert.equal(media[i].error,null);
  assert(Math.abs(media[i].duration-manifests[i].frames*manifests[i].frame_period)<.05);
  assert(manifests[i].includes_final_state);
  assert(Object.values(manifests[i].state_max_abs_error).every(x=>x===0));
 }
 await evaluate(s,"document.querySelector('#rate').value='0.5';document.querySelector('#rate').dispatchEvent(new Event('change'))");
 const play=await evaluate(s,"(()=>{const r=document.querySelector('#play').getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()");
 await send('Input.dispatchMouseEvent',{type:'mousePressed',...play,button:'left',clickCount:1},s);
 await send('Input.dispatchMouseEvent',{type:'mouseReleased',...play,button:'left',clickCount:1},s);
 await delay(1200);
 const played=await evaluate(s,"document.querySelector('#pause').click();[...document.querySelectorAll('video')].map(v=>({time:v.currentTime,paused:v.paused,rate:v.playbackRate,checked:v.closest('article').querySelector('.compare').checked}))");
 for(const v of played){assert(v.paused);assert.equal(v.rate,.5);assert(v.checked?v.time>0:v.time===0,JSON.stringify(played))}
 const selectedTimes=played.filter(v=>v.checked).map(v=>v.time);
 assert(Math.max(...selectedTimes)-Math.min(...selectedTimes)<.2);
 await evaluate(s,`Promise.all([...document.querySelectorAll('video')].slice(0,3).map(v=>new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(new Error('Seek timeout')),5000);v.addEventListener('seeked',()=>{clearTimeout(timer);resolve()},{once:true});v.currentTime=1.72})))`);
 const {data}=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},s);
 await writeFile(join(output,'preview.png'),Buffer.from(data,'base64'));
 const external=network.filter(url=>/^https?:/.test(url));assert.deepEqual(external,[]);assert.deepEqual(errors,[]);
 const report={passed:true,media,played,matchedPlaybackSkewSeconds:Math.max(...selectedTimes)-Math.min(...selectedTimes),externalRequests:external,javascriptExceptions:errors,scope:'Local software Chrome: media loading/durations, matched play/pause, half speed, seek, progress plot; native replay error verified from manifests'};
 await writeFile(join(output,'browser-check.json'),JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));
}catch(error){console.error(stderr);throw error}
finally{try{await send('Browser.close')}catch{}if(browser.exitCode===null)await Promise.race([new Promise(resolve=>browser.once('exit',resolve)),delay(3000)]);if(browser.exitCode===null)browser.kill('SIGTERM');await rm(profile,{recursive:true,force:true})}
