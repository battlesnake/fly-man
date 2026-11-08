// Real software-rendered UI check. The simulated body remains a labeled stand-in.
import {spawn} from 'node:child_process';
import {mkdir,writeFile,mkdtemp} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
const root=resolve(process.argv[2]||'artifacts/verification/game-slice-20261108');
await mkdir(root,{recursive:false});
if(process.env.HUMAN_FLY_BROWSER_DEADLINE && Number(process.env.HUMAN_FLY_BROWSER_DEADLINE)-Date.now()/1000<100){
 await writeFile(join(root,'admission-refused.json'),JSON.stringify({reason:'Less than 100 seconds remain before absolute deadline',browser_started:false})+'\n');
 process.exit(2);
}
const profile=await mkdtemp('/home/mark/tmp/human-fly/gpu-baseline-20261108/room-browser-');
// Match the existing saved-clip checker's software-renderer/background settings.
const browser=spawn('/opt/google/chrome/chrome',['--headless','--disable-gpu','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-vulkan','--no-first-run','--no-default-browser-check','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows','--disable-background-timer-throttling','--disable-features=RenderDocument','--disable-background-networking','--disable-sync','--disable-extensions','--disable-component-update','--remote-debugging-pipe',`--user-data-dir=${profile}`,'--window-size=1360,1000','about:blank'],{stdio:['ignore','ignore','pipe','pipe','pipe'],env:{...process.env,DBUS_SESSION_BUS_ADDRESS:`unix:path=${profile}/no-dbus`}});
let next=0,buffer='',stderr='';const pending=new Map(),errors=[],startup=[],requests=[];
browser.stderr.on('data',b=>stderr=(stderr+b).slice(-12000));
browser.stdio[4].on('data',b=>{buffer+=b;let end;while((end=buffer.indexOf('\0'))>=0){const m=JSON.parse(buffer.slice(0,end));buffer=buffer.slice(end+1);if(m.id){const p=pending.get(m.id);if(p){p.trace.finished=Date.now();clearTimeout(p.timer);pending.delete(m.id);m.error?p.reject(new Error(JSON.stringify(m.error))):p.resolve(m.result);}}if(m.method==='Runtime.consoleAPICalled'){startup.push({at:Date.now(),args:m.params.args.map(a=>a.value??a.description)});if(startup.length>100)startup.shift();}if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails);}});
function send(method,params={},sessionId){return new Promise((resolve,reject)=>{const trace={method,started:Date.now(),expression:params.expression};requests.push(trace);if(requests.length>100)requests.shift();const id=++next,timer=setTimeout(()=>{pending.delete(id);reject(new Error(`CDP timeout ${method}`));},60000);pending.set(id,{resolve,reject,timer,trace});browser.stdio[3].write(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})})+'\0');});}
const delay=ms=>new Promise(r=>setTimeout(r,ms));
let s;
async function evaluate(expression){const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},s);if(r.exceptionDetails)throw new Error(JSON.stringify(r.exceptionDetails));return r.result.value;}
async function screenshot(name){const r=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false},s);await writeFile(join(root,name),Buffer.from(r.data,'base64'));}
try{
 const {targetId}=await send('Target.createTarget',{url:'about:blank'});
 s=(await send('Target.attachToTarget',{targetId,flatten:true})).sessionId;
 for(const method of ['Page.enable','Runtime.enable'])await send(method,{},s);
 await send('Page.addScriptToEvaluateOnNewDocument',{source:`
 console.log('HF document-start');
 const original=HTMLCanvasElement.prototype.getContext;
 HTMLCanvasElement.prototype.getContext=function(...args){
   console.log('HF context-start',args[0]);
   const result=original.apply(this,args);
   console.log('HF context-end',args[0],Boolean(result));return result;
 };
 document.addEventListener('DOMContentLoaded',()=>console.log('HF DOM-ready'));
 window.addEventListener('load',()=>console.log('HF load'));
 `},s);
 await send('Emulation.setDeviceMetricsOverride',{width:1360,height:1000,deviceScaleFactor:1,mobile:false},s);
 await send('Page.navigate',{url:pathToFileURL(resolve('web/game/index.html')).href},s);
 for(let i=0;i<120;i++){if(await evaluate('!!window.__game?.ready'))break;await delay(500);}
 assert.equal(await evaluate('!!window.__game?.ready'),true);
 await evaluate("document.querySelector('#play').click();__game.draw()");
 const renderer=await evaluate("(()=>{const g=document.querySelector('#world').getContext('webgl2'),e=g.getExtension('WEBGL_debug_renderer_info');return g.getParameter(e.UNMASKED_RENDERER_WEBGL)})()");
 assert.match(renderer,/SwiftShader/);
 const sensor=await evaluate('__game.sensor()');assert.equal(sensor.length,64*64*4);assert(new Set(sensor).size>20);
 await screenshot('room-wide.png');
 await evaluate("for(let i=0;i<300;i++)__game.step({forward:1});__game.draw()");
 const exit=await evaluate('__game.state()');assert.equal(exit.status,'exited');
 await screenshot('room-exit.png');
 await evaluate("document.querySelector('#replay').click();document.querySelector('#play').click();__game.seek(__game.record().inputs.length)");
 assert.deepEqual(await evaluate('__game.state()'),exit);
 await evaluate("__game.reset();document.querySelector('#play').click();for(let i=0;i<37;i++)__game.step({turn:1});for(let i=0;i<70;i++)__game.step({forward:1});for(let i=0;i<37;i++)__game.step({turn:-1});for(let i=0;i<300;i++)__game.step({forward:1});__game.draw()");
 const glass=await evaluate('__game.state()');assert(glass.glassContacts>0);assert(glass.y<4);
 await screenshot('room-glass.png');
 await evaluate("__game.reset();document.querySelector('#play').click();const a=__game.state();__game.step({swatter:{x:a.x,y:a.y,active:true}});for(let i=0;i<61;i++)__game.step({});__game.draw()");
 const fall=await evaluate('__game.state()');assert.equal(fall.status,'fallen');assert(fall.fallAge>=1.2);
 await screenshot('room-full-placeholder-fall.png');
 const sensorBefore=await evaluate('__game.sensor()');await evaluate('__game.draw()');assert.deepEqual(await evaluate('__game.sensor()'),sensorBefore);
 assert.equal(errors.length,0,JSON.stringify(errors));
 await writeFile(join(root,'report.json'),JSON.stringify({passed:true,renderer,exit,glass,fall,checks:['RGB64 nonblank','open exit','solid glass','exact replay','complete labeled placeholder fall','same-tick sensor repeat'],scope:'UI integration only, no native muscle physics, learned controller or recovery claim',visual_inspection:'pending'},null,2)+'\n');
}catch(error){await writeFile(join(root,'failure.json'),JSON.stringify({error:String(error),startup,requests,errors,stderr},null,2)+'\n');throw error;}
finally{browser.kill('SIGTERM');await new Promise(resolve=>{const timer=setTimeout(()=>{browser.kill('SIGKILL');resolve();},5000);browser.once('exit',()=>{clearTimeout(timer);resolve();});});await writeFile(join(root,'startup-trace.json'),JSON.stringify({startup,requests},null,2)+'\n');await writeFile(join(root,'browser-stderr.txt'),stderr);}
