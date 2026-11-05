// Check saved feedback diagnostic page in a real software browser.
import {spawn} from 'node:child_process';
import {mkdtemp,writeFile,rm} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createServer} from 'node:http';
import {createReadStream,statSync} from 'node:fs';
import assert from 'node:assert/strict';

const output=resolve(process.argv[2]);
const httpMode=process.env.HUMAN_FLY_BROWSER_HTTP==='1';
const startupTrace=process.env.HUMAN_FLY_BROWSER_TRACE==='1';
let localServer,localOrigin;
if(httpMode){
 localServer=createServer((request,response)=>{
  if(request.url!=='/index.html'){response.writeHead(404);response.end();return}
  const file=join(output,'index.html');response.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Content-Length':statSync(file).size});
  createReadStream(file).pipe(response);
 });
 await new Promise((resolve,reject)=>{localServer.once('error',reject);localServer.listen(0,'127.0.0.1',resolve)});
 localOrigin=`http://127.0.0.1:${localServer.address().port}`;
}
const cdpTimeout=Number(process.env.HUMAN_FLY_CDP_TIMEOUT_MS||20000);
assert(Number.isFinite(cdpTimeout)&&cdpTimeout>=1000&&cdpTimeout<=60000,'Bound CDP timeout to1–60s');
const scratch='/home/mark/tmp/human-fly/tmp';
const profile=await mkdtemp(join(scratch,'fullbody-browser-'));
const browser=spawn('/opt/google/chrome/chrome',[
 '--headless','--disable-gpu','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader',
 '--disable-vulkan','--no-first-run','--no-default-browser-check','--disable-background-networking',
 '--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows','--disable-background-timer-throttling',
 '--disable-features=RenderDocument',
 '--disable-sync','--disable-extensions','--disable-component-update','--remote-debugging-pipe',
 `--user-data-dir=${profile}`,'--window-size=1440,1000','about:blank',
],{stdio:['ignore','ignore','pipe','pipe','pipe'],env:{...process.env,DBUS_SESSION_BUS_ADDRESS:`unix:path=${scratch}/no-dbus`}});
let next=0,buffer='',stderr='';const pending=new Map(),errors=[],network=[],loadedDocuments=new Set(),events=[],startup=[];
browser.stderr.on('data',chunk=>{stderr=(stderr+chunk).slice(-6000)});
browser.stdio[4].on('data',chunk=>{buffer+=chunk;let end;while((end=buffer.indexOf('\0'))>=0){const m=JSON.parse(buffer.slice(0,end));buffer=buffer.slice(end+1);if(m.id){const p=pending.get(m.id);if(p){clearTimeout(p.timer);pending.delete(m.id);m.error?p.reject(new Error(JSON.stringify(m.error))):p.resolve(m.result)}}if(m.method==='Runtime.consoleAPICalled'&&startupTrace){startup.push(m.params.args.map(a=>a.value??a.description));if(startup.length>40)startup.shift()}if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails);if(m.method==='Network.requestWillBeSent')network.push(m.params.request.url);if(m.method&&(/^(Page\.|Inspector\.|Target\.)/.test(m.method)||/^Network.loading/.test(m.method))){events.push(m);if(events.length>100)events.shift()}if(m.method==='Page.lifecycleEvent'&&m.params.name==='load')loadedDocuments.add(m.sessionId+':'+m.params.loaderId)}});
function send(method,params={},sessionId){return new Promise((resolve,reject)=>{const id=++next,timer=setTimeout(()=>{pending.delete(id);reject(new Error(`CDP timeout ${method} after ${cdpTimeout}ms: ${(params.expression||'').slice(0,180)}`))},cdpTimeout);pending.set(id,{resolve,reject,timer});browser.stdio[3].write(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})})+'\0')})}
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function evaluate(sessionId,expression){const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},sessionId);if(r.exceptionDetails)throw new Error(JSON.stringify(r.exceptionDetails));return r.result.value}
async function screenshot(sessionId,name){await delay(250);const {data}=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},sessionId);await writeFile(join(output,name),Buffer.from(data,'base64'))}
try {
 const browserVersion=await send('Browser.getVersion');
 // Use the initial foreground page instead of racing a second tab against
 // headless startup. Retain failure events to assess intermittent load stalls.
 let initialPage;
 for(let i=0;i<100&&!initialPage;i++){
  initialPage=(await send('Target.getTargets')).targetInfos.find(t=>t.type==='page'&&t.url==='about:blank');
  if(!initialPage)await delay(100);
 }
 assert(initialPage,'Initial browser page must become available');
 const {targetId}=initialPage;
 const {sessionId:s}=await send('Target.attachToTarget',{targetId,flatten:true});
 for(const name of ['Runtime','Page','Network'])await send(name+'.enable',{},s);
 await send('Page.setLifecycleEventsEnabled',{enabled:true},s);
 if(startupTrace)await send('Page.addScriptToEvaluateOnNewDocument',{source:`
  console.log('HF document-start');
  const parse=JSON.parse;JSON.parse=function(...args){const big=typeof args[0]==='string'&&args[0].length>1e6;if(big)console.log('HF JSON-start',args[0].length);const result=parse.apply(this,args);if(big)console.log('HF JSON-end');return result};
  const getContext=HTMLCanvasElement.prototype.getContext;HTMLCanvasElement.prototype.getContext=function(...args){console.log('HF context-start',args[0]);const result=getContext.apply(this,args);console.log('HF context-end',Boolean(result));return result};
  document.addEventListener('DOMContentLoaded',()=>console.log('HF DOM-ready'));
  window.addEventListener('load',()=>console.log('HF window-load'));
 `},s);
 await send('Page.bringToFront',{},s);
 await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1000,deviceScaleFactor:1,mobile:false},s);
 const pages=[];
 const navigation=await send('Page.navigate',{url:httpMode?localOrigin+'/index.html':pathToFileURL(join(output,'index.html')).href},s);
 assert(!navigation.errorText,navigation.errorText);
 assert(navigation.loaderId,'New local document must have a navigation loader');
 const loadKey=s+':'+navigation.loaderId,loadDeadline=Date.now()+cdpTimeout;
 while(!loadedDocuments.has(loadKey)&&Date.now()<loadDeadline)await delay(100);
 assert(loadedDocuments.has(loadKey),'Local viewer document did not finish loading');
 for(let i=0;i<100;i++){if(await evaluate(s,'Boolean(window.mocapView)'))break;await delay(100)}
 const expected=Number(process.argv[3]||4),kinematic=process.argv[4]!=='physical';
 const endFrames=process.argv[6]==='end';assert(!process.argv[6]||endFrames);
 assert.equal((await evaluate(s,'window.mocapView')).clips,expected);
 const selected=process.argv[5]?process.argv[5].split(',').map(Number):Array.from({length:expected},(_,i)=>i);
 assert(selected.length>0&&selected.every(i=>Number.isInteger(i)&&i>=0&&i<expected));
 for(const clip of selected){
  await evaluate(s,`document.querySelector('#clip').value=${clip};document.querySelector('#clip').dispatchEvent(new Event('change'));document.querySelector('#frame').value=30;document.querySelector('#frame').dispatchEvent(new Event('input'));`);
  if(!kinematic)await evaluate(s,"(()=>{const p=JSON.parse(document.querySelector('#motion-data').textContent),c=p.clips[Number(document.querySelector('#clip').value)];document.querySelector('#frame').value=Math.min(c.time.length-1,Math.round(((c.fallTime||0)+.5)/c.dt));document.querySelector('#frame').dispatchEvent(new Event('input'))})()");
  if(endFrames)await evaluate(s,"document.querySelector('#frame').value=document.querySelector('#frame').max;document.querySelector('#frame').dispatchEvent(new Event('input'))");
  if(!kinematic)await evaluate(s,"document.querySelector('[data-camera=chase]').click()");
  const state=await evaluate(s,'window.mocapView');assert.equal(state.clip,clip);if(kinematic&&!endFrames)assert.equal(state.frame,30);if(endFrames)assert.equal(state.frame,Number(await evaluate(s,"document.querySelector('#frame').max")));assert.equal(state.kinematicOnly,kinematic);assert(state.visibleMarkers>=6,'Body should be visible');
  await screenshot(s,`browser-${endFrames?'end-':''}clip-${clip}.png`);pages.push(state);
 }
 for(const mode of ['wide','chase','orbit']){
  await evaluate(s,`document.querySelector('[data-camera="${mode}"]').click()`);
  assert.equal((await evaluate(s,'window.mocapView')).mode,mode);
 }
 await evaluate(s,"document.querySelector('#separate').click();document.querySelector('#play').click()");
 await delay(250);assert.equal((await evaluate(s,'window.mocapView')).playing,true);
 await evaluate(s,"document.querySelector('#play').click()");
 assert.equal(await evaluate(s,'document.documentElement.scrollWidth>innerWidth'),false);
 assert.deepEqual(errors,[]);assert.deepEqual(network.filter(u=>/^https?:/.test(u)&&(!localOrigin||new URL(u).origin!==localOrigin)),[]);
 const result={passed:true,pages,browserVersion,startupTrace:startup,javascriptExceptions:errors,externalRequests:[],transport:httpMode?'loopback-http':'local-file',availableClips:expected,testedClips:selected,endFrames,scope:`Actual software-browser inspection of ${selected.length} of ${expected} saved ${kinematic?'kinematic reference':'physical rollout'} clips, playback and camera controls; no new physics.`};
 await writeFile(join(output,endFrames?'browser-end-check.json':'browser-check.json'),JSON.stringify(result,null,2)+'\n');
 console.log(JSON.stringify(result));
}catch(error){await writeFile(join(output,`browser-failure-${Date.now()}.json`),JSON.stringify({error:String(error),startup,events,loadedDocuments:[...loadedDocuments],errors,network,stderr},null,2)+'\n');console.error(stderr);throw error}
finally{try{await send('Browser.close')}catch{}if(browser.exitCode===null)await Promise.race([new Promise(resolve=>browser.once('exit',resolve)),delay(3000)]);if(browser.exitCode===null)browser.kill('SIGTERM');await rm(profile,{recursive:true,force:true});if(localServer){localServer.closeAllConnections();await new Promise(resolve=>localServer.close(resolve))}}
