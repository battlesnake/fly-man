// Verify Live 50 Hz Interactive Browser Fly-Man Player in headless Chrome + SwiftShader.
import {spawn} from 'node:child_process';
import {mkdtemp,rm} from 'node:fs/promises';
import {join} from 'node:path';

const url = process.argv[2] || 'http://localhost:8766/';
const scratch = '/home/mark/tmp/human-fly/tmp';
const profile = await mkdtemp(join(scratch, 'live-play-browser-'));

const browser = spawn('/opt/google/chrome/chrome', [
  '--headless', '--disable-gpu', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--disable-vulkan', '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
  '--disable-sync', '--disable-extensions', '--disable-component-update', '--remote-debugging-pipe',
  `--user-data-dir=${profile}`, '--window-size=1280,800', 'about:blank',
], {
  stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'],
  env: {...process.env, DBUS_SESSION_BUS_ADDRESS: `unix:path=${scratch}/no-dbus`},
});

let next = 0, buffer = '';
const pending = new Map();
const pageErrors = [];
browser.stdio[4].on('data', (chunk) => {
  buffer += chunk;
  let end;
  while ((end = buffer.indexOf('\0')) >= 0) {
    const m = JSON.parse(buffer.slice(0, end));
    buffer = buffer.slice(end + 1);
    if (m.id) {
      const p = pending.get(m.id);
      if (p) { clearTimeout(p.timer); pending.delete(m.id); m.error ? p.reject(new Error(JSON.stringify(m.error))) : p.resolve(m.result); }
    }
    if (m.method === 'Runtime.exceptionThrown') pageErrors.push(JSON.stringify(m.params.exceptionDetails));
    if (m.method === 'Log.entryAdded' && m.params?.entry?.level === 'error') pageErrors.push(m.params.entry.text);
  }
});

function send(method, params = {}, sessionId) {
  return new Promise((res, rej) => {
    const id = ++next;
    const timer = setTimeout(() => { pending.delete(id); rej(new Error(`CDP timeout ${method}`)); }, 25000);
    pending.set(id, {resolve: res, reject: rej, timer});
    browser.stdio[3].write(JSON.stringify({id, method, params, ...(sessionId ? {sessionId} : {})}) + '\0');
  });
}
const delay = (ms) => new Promise((r) => setTimeout(r, ms));
async function evaluate(s, expr) {
  const r = await send('Runtime.evaluate', {expression: expr, returnByValue: true, awaitPromise: true}, s);
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
}

try {
  const {targetId} = await send('Target.createTarget', {url: 'about:blank'});
  const {sessionId: s} = await send('Target.attachToTarget', {targetId, flatten: true});
  await send('Page.enable', {}, s);
  await send('Runtime.enable', {}, s);
  await send('Log.enable', {}, s);
  await send('Page.navigate', {url}, s);

  let st = null;
  for (let i = 0; i < 40; i++) {
    await delay(250);
    st = await evaluate(s, `({
      connected: !document.querySelector('#conn-dot')?.classList.contains('off'),
      t: parseFloat(document.querySelector('#st-time')?.textContent || '0'),
      arenas: document.querySelectorAll('#arena-select option').length,
      spd: document.querySelector('#st-spd')?.textContent,
      z: document.querySelector('#st-z')?.textContent,
      ms: document.querySelector('#st-ms')?.textContent,
      cmd: document.querySelector('#st-cmd')?.textContent,
    })`);
    if (st.connected && st.t >= 0.4 && st.arenas === 9) break;
  }

  // Simulate W key walk + F swat + switch to [P5] Auto Vision
  await evaluate(s, `window.dispatchEvent(new KeyboardEvent('keydown', {code: 'KeyW', bubbles: true}))`);
  await delay(700);
  await evaluate(s, `window.dispatchEvent(new KeyboardEvent('keydown', {code: 'KeyF', bubbles: true}))`);
  await delay(400);
  await evaluate(s, `window.dispatchEvent(new KeyboardEvent('keyup', {code: 'KeyW', bubbles: true}))`);
  const humanStats = await evaluate(s, `({
    t: document.querySelector('#st-time')?.textContent,
    spd: document.querySelector('#st-spd')?.textContent,
    z: document.querySelector('#st-z')?.textContent,
    ms: document.querySelector('#st-ms')?.textContent,
    cmd: document.querySelector('#st-cmd')?.textContent,
    ledsOn: document.querySelectorAll('.led.on').length,
    arenas: document.querySelectorAll('#arena-select option').length,
  })`);

  await evaluate(s, `(() => {
    const sel = document.querySelector('#arena-select');
    sel.value = 'vis-18-hazard-combos-gauntlet';
    sel.dispatchEvent(new Event('change'));
    document.querySelector('#mode-vision').click();
  })()`);
  await delay(2000);
  const visionStats = await evaluate(s, `({
    t: document.querySelector('#st-time')?.textContent,
    spd: document.querySelector('#st-spd')?.textContent,
    ms: document.querySelector('#st-ms')?.textContent,
    visionActive: document.querySelector('#mode-vision')?.classList.contains('active'),
    arenaVal: document.querySelector('#arena-select')?.value,
  })`);

  // Reset back to clean Flat Sandbox Human mode so Mark enters a fresh session!
  await evaluate(s, `(() => {
    const sel = document.querySelector('#arena-select');
    sel.value = 'flat';
    sel.dispatchEvent(new Event('change'));
    document.querySelector('#mode-human').click();
  })()`);
  await delay(300);

  const ok = pageErrors.length === 0 && st.connected && humanStats.arenas === 9 && humanStats.ledsOn > 0 && visionStats.visionActive && visionStats.arenaVal === 'vis-18-hazard-combos-gauntlet';
  console.log(JSON.stringify({ok, pageErrors, humanStats, visionStats}, null, 2));
  if (!ok) process.exit(1);
} finally {
  browser.kill();
  await rm(profile, {recursive: true, force: true}).catch(() => {});
}
