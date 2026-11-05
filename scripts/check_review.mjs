// Exercise actual local playback controls through Chrome's DevTools pipe.
import {spawn} from 'node:child_process';
import {access, mkdtemp, writeFile, rm} from 'node:fs/promises';
import {resolve, join} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';

const inspector=resolve(process.argv[2] || 'artifacts/inspector-graph-dagger-1');
const reviewPath=process.argv[3] || 'artifacts/review/index.html';
const balanceReview=reviewPath.includes('balance-review');
const scratch='/home/mark/tmp/human-fly/tmp';
const profile=await mkdtemp(join(scratch,'browser-check-'));
const browser=spawn('/opt/google/chrome/chrome',[
 '--headless','--disable-gpu','--no-first-run','--no-default-browser-check',
 '--disable-background-networking','--disable-sync','--disable-extensions',
 '--disable-component-update','--remote-debugging-pipe',`--user-data-dir=${profile}`,
 '--window-size=1440,1200','about:blank',
],{stdio:['ignore','ignore','pipe','pipe','pipe'],env:{...process.env,DBUS_SESSION_BUS_ADDRESS:`unix:path=${scratch}/no-dbus`}});
let next=0,buffer='',errors=[],stderr='';
const pending=new Map();
browser.stderr.on('data',chunk=>{stderr=(stderr+chunk).slice(-6000)});
browser.stdio[4].on('data',chunk=>{
 buffer+=chunk.toString();let end;
 while((end=buffer.indexOf('\0'))>=0){
  const message=JSON.parse(buffer.slice(0,end));buffer=buffer.slice(end+1);
  if(message.id){const p=pending.get(message.id);if(p){clearTimeout(p.timer);pending.delete(message.id);message.error?p.reject(new Error(JSON.stringify(message.error))):p.resolve(message.result)}}
  if(message.method==='Runtime.exceptionThrown')errors.push(message.params.exceptionDetails);
 }
});
function send(method,params={},sessionId){return new Promise((resolve,reject)=>{
 const id=++next,timer=setTimeout(()=>{pending.delete(id);reject(new Error(`CDP timeout: ${method}`))},10000);
 pending.set(id,{resolve,reject,timer});browser.stdio[3].write(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})})+'\0');
})}
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function evaluate(sessionId,expression){
 const result=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},sessionId);
 if(result.exceptionDetails)throw new Error(JSON.stringify(result.exceptionDetails));
 return result.result.value;
}
async function page(path){
 const {targetId}=await send('Target.createTarget',{url:'about:blank'});
 const {sessionId}=await send('Target.attachToTarget',{targetId,flatten:true});
 await send('Runtime.enable',{},sessionId);await send('Page.enable',{},sessionId);
 await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1200,deviceScaleFactor:1,mobile:false},sessionId);
 const url=pathToFileURL(resolve(path)).href;
 await send('Page.navigate',{url},sessionId);
 await send('Target.activateTarget',{targetId});
 for(let i=0;i<100;i++){if(await evaluate(sessionId,`document.readyState==='complete'&&location.href===${JSON.stringify(url)}`))break;await delay(50)}
 return sessionId;
}
async function screenshot(sessionId,path){
 const {data}=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},sessionId);
 await writeFile(path,Buffer.from(data,'base64'));
}
try{
 const session=await page(join(inspector,'index.html'));
 const initial=await evaluate(session,'({episodes:data.runs.length,frame,vertices:points.length,width:canvas.width,height:canvas.height})');
 assert(initial.episodes>1&&initial.vertices>10&&initial.width>0);
 const stepped=await evaluate(session,"$('#next').click();({frame,time,text:$('#readout').textContent})");
 assert.equal(stepped.frame,1);assert(Math.abs(stepped.time-.02)<1e-8);
 const scrub=await evaluate(session,"$('#timeline').value=20;$('#timeline').dispatchEvent(new Event('input'));frame");
 assert.equal(scrub,20);
 const front=await evaluate(session,"document.querySelector('[data-view=front]').click();yaw");
 assert.equal(front,0);
 const changed=await evaluate(session,"$('#episode').value=1;$('#episode').dispatchEvent(new Event('change'));({selected,frame})");
 assert.equal(changed.selected,1);assert.equal(changed.frame,0);
 await evaluate(session,"$('#play').click()");await delay(250);
 const played=await evaluate(session,"$('#play').click();({frame,playing})");
 assert(played.frame>0);assert.equal(played.playing,false);
 await evaluate(session,"$('#episode').value=Math.min(3,data.runs.length-1);$('#episode').dispatchEvent(new Event('change'));seek(Math.min(30,run().times.length-1));document.querySelector('[data-view=oblique]').click()");
 await screenshot(session,join(inspector,'preview.png'));
 const review=await page(reviewPath);
 const summary=await evaluate(review,"({videos:document.querySelectorAll('video').length,inspectorLink:[...document.querySelectorAll('a')].some(a=>a.textContent.includes('interactive skeleton'))})");
 assert(summary.videos>0&&(balanceReview||summary.inspectorLink));
 await evaluate(review,"document.querySelector('.next-frame').click()");await delay(100);
 const videoTime=await evaluate(review,"document.querySelector('video').currentTime");
 assert(videoTime>0);
 const finalAlignment=await evaluate(review,`(async()=>{
  const card=[...document.querySelectorAll('article[data-frame-times]')].find(c=>{
   const t=JSON.parse(c.dataset.frameTimes||'null'),period=Number(c.dataset.framePeriod);
   return t&&t.length>1&&t.at(-1)-t.at(-2)<period-1e-5;
  });
  if(!card)return null;
  const times=JSON.parse(card.dataset.frameTimes),video=card.querySelector('video');
  video.pause();
  await new Promise((resolve,reject)=>{const timeout=setTimeout(()=>reject(new Error('Final-frame seek timed out')),5000);video.addEventListener('seeked',()=>{clearTimeout(timeout);resolve()},{once:true});video.currentTime=(times.length-1)*Number(card.dataset.framePeriod)});
  return {expected:times.at(-1).toFixed(2),readout:card.querySelector('.readout').textContent};
 })()`);
 if(finalAlignment)assert(finalAlignment.readout.includes('t='+finalAlignment.expected+'s'));
 await screenshot(review,resolve(reviewPath,'../preview.png'));
 let vision=null;
 const visionPath='artifacts/vision/room-calibration/index.html';
 if(await access(visionPath).then(()=>true,()=>false)){
  const visual=await page(visionPath);
  for(let i=0;i<60;i++){
   if(await evaluate(visual,"[...document.images].every(x=>x.complete&&x.naturalWidth>0)"))break;
   await delay(50);
  }
  const dimensions=await evaluate(visual,"[...document.images].map(x=>[x.naturalWidth,x.naturalHeight])");
  assert.deepEqual(dimensions,[[256,256],[256,256],[64,64]]);
  const changed=await evaluate(visual,"document.querySelector('#scene').value='swatter-6m';document.querySelector('#scene').dispatchEvent(new Event('change'));document.querySelector('#small').getAttribute('src')");
  assert.equal(changed,'swatter-6m/actor-noisy.png');
  const clean=await evaluate(visual,"document.querySelector('#noise').click();document.querySelector('#small').getAttribute('src')");
  assert.equal(clean,'swatter-6m/actor-clean.png');
  const smoothing=await evaluate(visual,"document.querySelector('#pixels').click();document.body.classList.contains('pixel')");
  assert.equal(smoothing,false);
  await evaluate(visual,"document.querySelector('#scene').value='room';document.querySelector('#scene').dispatchEvent(new Event('change'));document.querySelector('#noise').click();document.querySelector('#pixels').click()");
  await delay(150);await screenshot(visual,'artifacts/vision/room-calibration/preview.png');
  vision={dimensions,changed,clean,smoothing};
 }
 assert.equal(errors.length,0,JSON.stringify(errors));
 const report={passed:true,initial,stepped,scrub,front,changed,played,review:summary,videoTime,finalAlignment,vision,javascriptExceptions:errors,
  scope:'Headless software Chrome; actual playback controls exercised through CDP'};
 await writeFile(resolve(reviewPath,'../browser-check.json'),JSON.stringify(report,null,2)+'\n');
 console.log(JSON.stringify(report));
}catch(error){console.error(stderr);throw error}
finally{
 try{await send('Browser.close')}catch{}
 if(browser.exitCode===null)await Promise.race([new Promise(resolve=>browser.once('exit',resolve)),delay(3000)]);
 if(browser.exitCode===null)browser.kill('SIGTERM');
 await rm(profile,{recursive:true,force:true});
}
