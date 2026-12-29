// Whether Chrome computes what the build stored (src/stored.rs), bit for bit; exits 1 where not:
//   node web/stored.mjs <site> <its url> [scene ...]      the scenes of <site>/pkg/catalog.json, or those named
// The page loads each scene as while a build records: it computes every result and hands it over, which must be in
// <site>/pkg/scenes/<scene>.fields under the same name. Of a page that hands over too few it prints how far it got. Needs a GPU. CHROME: the browser; CDP: the debugging port of
// one that already runs.
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { inflateRawSync } from 'node:zlib';

const [site, url, ...names] = process.argv.slice(2);
const scenes = names.length ? names : JSON.parse(readFileSync(join(site, 'pkg/catalog.json'))).scenes.map(s => s[0]);
const port = process.env.CDP ?? 9333;
const chrome = process.env.CDP ? null : spawn(process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), 'rcstored-'))}`, '--enable-unsafe-webgpu', 'about:blank'], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));

/// the results in a scene's fields file: {path: bytes}
function stored(scene) {
  const b = readFileSync(join(site, `pkg/scenes/${scene}.fields`)), n = b.readUInt32LE(0), out = new Map();
  let at = 4 + n;
  for (const [p, len] of Object.entries(JSON.parse(b.subarray(4, 4 + n)))) {
    if (p.endsWith('.start')) out.set(p, inflateRawSync(b.subarray(at, at + len)));
    at += len;
  }
  return out;
}

const WAIT = 120e3, ANSWER = 5e3;   // ms: for a scene's results; for an answer of its page, whose thread may be busy or stuck
/// Runs in the page before its own scripts: keeps the results, and what the GPU gave it.
function watch() {
  window.rcGot = {};
  window.rcStore = (p, b) => { let s = ''; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192)); rcGot[p] = btoa(s); };
  const gpu = window.rcGpu = { adapter: 'not asked for', device: 'not asked for' };
  const note = (of, m, what) => {
    const ask = of?.prototype[m];
    if (ask) of.prototype[m] = function (...a) {
      gpu[what] = 'asked for, no answer';
      const p = ask.apply(this, a);
      p.then(x => { gpu[what] = x ? 'given' : 'none'; x?.lost?.then(l => { gpu[what] = `lost (${l.reason}: ${l.message})`; }); }, e => { gpu[what] = `refused (${e.message})`; });
      return p;
    };
  };
  note(window.GPU, 'requestAdapter', 'adapter');
  note(window.GPUAdapter, 'requestDevice', 'device');
}
/// How far a page got: what to print of one that handed over too few results.
const STATE = `(() => { const v = document.visibilityState, s = document.getElementById('status');
  return [location.href + ', ' + document.readyState + ', ' + v, 'loading screen: ' + (s ? JSON.stringify(s.textContent) : 'none'),
    navigator.gpu ? 'GPU adapter ' + rcGpu.adapter + ', device ' + rcGpu.device : 'no navigator.gpu']; })()`;

/// A scene's results that the page hands over: {path: bytes}, and if they are fewer than `count`, lines on why.
async function computed(scene, count) {
  const t = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
  const ws = new WebSocket(t.webSocketDebuggerUrl), waits = new Map(), said = [], loading = new Map();
  await new Promise(r => ws.addEventListener('open', r));
  const line = x => said.push(x.replace(/\s+/g, ' ').slice(0, 400));
  const on = {
    'Runtime.consoleAPICalled': p => line(`console ${p.type}: ${p.args.map(a => a.value ?? a.description ?? '').join(' ')}`),
    'Runtime.exceptionThrown': ({ exceptionDetails: d }) => line(`exception: ${d.exception?.description ?? d.text}`),
    'Log.entryAdded': ({ entry: e }) => line(`browser ${e.level}: ${e.text} ${e.url ?? ''}`),
    'Inspector.targetCrashed': () => line('the page crashed'),
    'Network.requestWillBeSent': p => loading.set(p.requestId, p.request.url),
    'Network.loadingFinished': p => loading.delete(p.requestId),
    'Network.loadingFailed': p => { line(`request failed: ${loading.get(p.requestId)}: ${p.errorText}`); loading.delete(p.requestId); },
  };
  ws.addEventListener('message', e => { const m = JSON.parse(e.data); if (m.id) { waits.get(m.id)?.(m); waits.delete(m.id); } else on[m.method]?.(m.params); });
  let id = 0;
  // (undefined: no answer in time)
  const cmd = (method, params = {}) => new Promise(r => { waits.set(++id, r); setTimeout(r, ANSWER); ws.send(JSON.stringify({ id, method, params })); });
  const value = async expression => (await cmd('Runtime.evaluate', { expression, returnByValue: true }))?.result?.result?.value;
  for (const d of ['Page', 'Runtime', 'Log', 'Network', 'Inspector']) await cmd(`${d}.enable`);
  await cmd('Page.addScriptToEvaluateOnNewDocument', { source: `(${watch})()` });
  const t0 = Date.now(), nav = await cmd('Page.navigate', { url: `${url}/?scene=${scene}` });
  let got = {};
  while (Date.now() - t0 < WAIT && Object.keys(got).length < count) {
    await sleep(500);
    got = JSON.parse(await value('JSON.stringify(window.rcGot ?? {})') ?? 'null') ?? got;
  }
  const why = [];
  if (Object.keys(got).length < count) {
    const failed = nav ? nav.result?.errorText ?? nav.error?.message : 'no answer';
    if (failed) why.push(`opening the page: ${failed}`);
    why.push(...await value(STATE) ?? ["the page's thread doesn't answer"]);
    if (loading.size) why.push(`still loading ${loading.size}: ${[...loading.values()].slice(0, 6).join(', ')}`);
    why.push(...said.slice(-30));
  }
  await cmd('Page.close');
  ws.close();
  return [new Map(Object.entries(got).map(([p, s]) => [p, Buffer.from(s, 'base64')])), why];
}

for (let i = 0; chrome && i < 50; i++) {
  if (await fetch(`http://127.0.0.1:${port}/json/version`).catch(() => null)) break;
  await sleep(200);
}
let bad = 0;
for (const scene of scenes) {
  const want = stored(scene), [got, why] = await computed(scene, want.size);
  const same = want.size > 0 && got.size === want.size && [...want].every(([p, b]) => got.get(p)?.equals(b));
  if (!same) bad++;
  console.log(`${scene}: ${same ? 'same' : 'DIFFERENT'}: stored ${[...want].map(([p, b]) => `${p.slice(-38, -30)} ${b.length} B`)}, computed ${[...got].map(([p, b]) => `${p.slice(-38, -30)} ${b.length} B`)}`);
  for (const l of why) console.log(`  ${l}`);
}
chrome?.kill();
process.exit(bad ? 1 : 0);
