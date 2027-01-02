// Verify Stage 10 lazy gzipped viewer & review page over localhost HTTP in headless Chromium + SwiftShader.
import {spawn} from 'node:child_process';
import {mkdtemp,readFile,rm} from 'node:fs/promises';
import {createServer} from 'node:http';
import {extname,join,resolve} from 'node:path';
import {gunzipSync} from 'node:zlib';
import assert from 'node:assert/strict';

const viewerArg = process.argv[2] || 'three-viewer-flywire-s10-v1-20261225';
const reviewArg = process.argv[3] || 'flywire-s10-v1-review-20261225/index.html';
const artifactsRoot = resolve('artifacts');
const viewerDir = viewerArg.replace(/^artifacts\//, '').replace(/\/+$/, '');
const reviewRel = reviewArg.replace(/^artifacts\//, '').replace(/^\/+/, '');
const scratch = '/home/mark/tmp/human-fly/tmp';
const profile = await mkdtemp(join(scratch, 'lazy-dac-browser-'));

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.gz': 'application/gzip',
  '.css': 'text/css; charset=utf-8',
  '.png': 'image/png',
};

const server = createServer(async (req, res) => {
  const cleanUrl = (req.url || '/').split('?')[0].split('#')[0];
  if (cleanUrl === '/favicon.ico') {
    res.writeHead(204); res.end(); return;
  }
  try {
    const rel = cleanUrl === '/' ? `${viewerDir}/index.html` : cleanUrl.replace(/^\/+/, '');
    const filePath = resolve(artifactsRoot, rel);
    if (!filePath.startsWith(artifactsRoot)) {
      res.writeHead(403); res.end('Forbidden'); return;
    }
    const data = await readFile(filePath);
    const ext = extname(filePath);
    res.writeHead(200, {'Content-Type': MIME[ext] || 'application/octet-stream'});
    res.end(data);
  } catch {
    console.error(`HTTP 404: ${cleanUrl}`);
    res.writeHead(404); res.end('Not found');
  }
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const baseUrl = `http://127.0.0.1:${port}`;

const browser = spawn('/opt/google/chrome/chrome', [
  '--headless', '--disable-gpu', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--disable-vulkan', '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
  '--disable-sync', '--disable-extensions', '--disable-component-update', '--remote-debugging-pipe',
  `--user-data-dir=${profile}`, '--window-size=1440,1000', 'about:blank',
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
  return new Promise((resolveP, rejectP) => {
    const id = ++next;
    const timer = setTimeout(() => { pending.delete(id); rejectP(new Error(`CDP timeout ${method}`)); }, 25000);
    pending.set(id, {resolve: resolveP, reject: rejectP, timer});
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
  // 1. Validate manifest + every gzipped episode payload on disk is finite JSON.
  const manifest = JSON.parse(await readFile(join(artifactsRoot, viewerDir, 'manifest.json'), 'utf8'));
  const epList = Array.isArray(manifest.runs) ? manifest.runs : manifest.episodes;
  const epSlugs = epList.map((e) => e.slug);
  assert(epSlugs.length >= 22, `Expected >=22 viewer episodes, got ${epSlugs.length}`);
  for (const ep of epList) {
    const dataUrl = ep.data_url || `episodes/${ep.slug}/run.json.gz`;
    const gzBuf = await readFile(join(artifactsRoot, viewerDir, dataUrl));
    const epJson = JSON.parse(gunzipSync(gzBuf).toString('utf8'));
    assert(Array.isArray(epJson.times) && epJson.times.length > 0, `Empty times in ${ep.slug}`);
    const framePayload = epJson.packed || epJson.bodies;
    assert(framePayload && (Array.isArray(framePayload) ? framePayload.length === epJson.times.length : Object.keys(framePayload).length > 0), `Frame payload missing/mismatch in ${ep.slug}`);
  }

  // 2. Verify main viewer index + lazy episodes in headless Chromium + SwiftShader.
  const {targetId} = await send('Target.createTarget', {url: 'about:blank'});
  const {sessionId: s} = await send('Target.attachToTarget', {targetId, flatten: true});
  for (const d of ['Runtime', 'Page', 'Log']) await send(`${d}.enable`, {}, s);
  await send('Emulation.setDeviceMetricsOverride', {width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false}, s);

  for (const epQuery of [
    '',
    '?ep=vis-07-knockdown-getup',
    '?ep=vis-10-corridor-double-bar-roll',
    '?ep=vis-14-bottomless-pit-ledge',
    '?ep=vis-15-sarlacc-pit-gauntlet',
    '?ep=vis-16-wallmine-maze-sprint',
    '?ep=vis-17-ultimate-kitchen-sink-gauntlet',
    '?ep=dac-09-double-bar-roll',
  ]) {
    if (epQuery && !epSlugs.includes(epQuery.slice(4))) continue;
    await send('Page.navigate', {url: `${baseUrl}/${viewerDir}/index.html${epQuery}`}, s);
    let ready = false;
    for (let i = 0; i < 240; i++) {
      const st = await evaluate(s, '({ready: Boolean(window.__viewer?.ready), err: window.__viewerError || null})');
      if (st.err) throw new Error(`Viewer error on ${epQuery}: ${st.err}`);
      if (st.ready) { ready = true; break; }
      await delay(100);
    }
    assert.equal(ready, true, `Timed out waiting for __viewer.ready on ${epQuery}`);
    const check = await evaluate(s, `(() => ({
      canvases: document.querySelectorAll('canvas').length,
      loadingHidden: getComputedStyle(document.querySelector('#loading')).display === 'none' || document.querySelector('#loading').hidden,
      title: document.querySelector('#run-title')?.textContent || '',
      hasNavUi: Boolean(document.querySelector('#prev-run') && document.querySelector('#next-run') && document.querySelector('#open-run-grid') && document.querySelector('#run-grid-modal')),
      state: window.__viewer.state(),
    }))()`);
    assert(check.canvases >= 3, `Expected >=3 canvases, got ${check.canvases}`);
    assert.equal(check.loadingHidden, true, `#loading still visible on ${epQuery}`);
    assert.equal(check.hasNavUi, true, `Missing Prev/Next/Grid navigation controls on ${epQuery}`);
    assert(check.state.geometryCount > 0, 'Missing geometry in WebGL scene');
    if (epQuery === '') {
      // Verify Stage 14 UX: slightly-behind angled course-visible Close Chase camera, wheel & drag chase->orbit, Ctrl+/- zoom non-hijack, button-focus non-trap!
      const ux = await evaluate(s, `(() => {
        const cvs = document.querySelector('#stage canvas') || document.querySelector('canvas');
        const activeCam = () => document.querySelector('[data-camera][aria-pressed="true"]')?.dataset?.camera || '';
        const activeSpeed = () => parseFloat((document.querySelector('#speed-pills button[aria-pressed="true"]')?.textContent || '1').replace('×', '').replace('x', ''));
        document.querySelector('[data-camera="chase"]')?.click();
        const stChase = window.__viewer.state();
        const [hx, hy] = stChase.chaseHeading || [1, 0];
        const camRelDot = (stChase.camera[0] - stChase.bodyTarget[0]) * hx + (stChase.camera[1] - stChase.bodyTarget[1]) * hy;
        const tgtRelDot = (stChase.target[0] - stChase.bodyTarget[0]) * hx + (stChase.target[1] - stChase.bodyTarget[1]) * hy;
        const beforeCam = activeCam();
        // Wheel in chase auto-switches to orbit
        if (cvs) {
          cvs.dispatchEvent(new WheelEvent('wheel', {bubbles: true, deltaY: -100}));
        }
        const afterWheelCam = activeCam();
        // Re-enter chase and test pointerdown -> orbit
        document.querySelector('[data-camera="chase"]')?.click();
        if (cvs) {
          cvs.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0, clientX: 400, clientY: 300, pointerId: 1}));
          cvs.dispatchEvent(new PointerEvent('pointerup', {bubbles: true, button: 0, clientX: 400, clientY: 300, pointerId: 1}));
        }
        const afterCam = activeCam();
        // Ctrl+ must NOT hijack browser zoom / change playback speed
        const s0 = activeSpeed();
        document.dispatchEvent(new KeyboardEvent('keydown', {key: '+', code: 'Equal', ctrlKey: true, bubbles: true}));
        const sCtrl = activeSpeed();
        // Button focus must NOT trap +/- speed hotkeys
        const playBtn = document.querySelector('#play');
        if (playBtn) playBtn.focus();
        (playBtn || document).dispatchEvent(new KeyboardEvent('keydown', {key: '+', code: 'Equal', bubbles: true}));
        const sUp = activeSpeed();
        (playBtn || document).dispatchEvent(new KeyboardEvent('keydown', {key: '-', code: 'Minus', bubbles: true}));
        const sBack = activeSpeed();
        return {beforeCam, afterWheelCam, afterCam, camRelDot, tgtRelDot, s0, sCtrl, sUp, sBack};
      })()`);
      assert.equal(ux.beforeCam, 'chase', `Expected chase camera before drag, got ${ux.beforeCam}`);
      assert(ux.camRelDot < -1.5, `Expected Close Chase camera behind pelvis along heading, got camRelDot=${ux.camRelDot}`);
      assert(ux.tgtRelDot > 0.8, `Expected Close Chase look-target ahead down course, got tgtRelDot=${ux.tgtRelDot}`);
      assert.equal(ux.afterWheelCam, 'orbit', `Close Chase wheel did not auto-switch to orbit: ${JSON.stringify(ux)}`);
      assert.equal(ux.afterCam, 'orbit', `Close Chase pointerdown did not auto-switch to orbit: ${JSON.stringify(ux)}`);
      assert.equal(ux.sCtrl, ux.s0, `Ctrl+ hijacked playback speed instead of leaving browser zoom alone: ${JSON.stringify(ux)}`);
      assert(ux.sUp > ux.s0, `+ hotkey did not increase speed while button focused: ${JSON.stringify(ux)}`);
      assert(Math.abs(ux.sBack - ux.s0) < 1e-6, `- hotkey did not step speed back: ${JSON.stringify(ux)}`);
    }
  }

  // 3. Verify review HTML renders all slugs.
  await send('Page.navigate', {url: `${baseUrl}/${reviewRel}`}, s);
  let reviewText = '';
  for (let i = 0; i < 60; i++) {
    const res = await evaluate(s, '({state: document.readyState, text: document.body ? document.body.innerText : ""})');
    reviewText = res.text || '';
    if (res.state === 'complete' && reviewText.includes(epSlugs[0])) break;
    await delay(100);
  }
  for (const slug of epSlugs) {
    assert(reviewText.includes(slug), `Review page missing slug: ${slug}`);
  }
  assert.equal(pageErrors.length, 0, `Page/console errors: ${pageErrors.join(' | ')}`);
  console.log(JSON.stringify({ok: true, episodes: epSlugs.length, page_errors: 0, viewer: viewerDir, review: reviewRel}));
} finally {
  browser.kill('SIGKILL');
  server.close();
  await rm(profile, {recursive: true, force: true}).catch(() => {});
}
