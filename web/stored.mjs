// Whether Chrome computes what the build stored (src/stored.rs), bit for bit; exits 1 where not:
//   node web/stored.mjs <site> <its url> [scene ...]      the scenes of <site>/pkg/catalog.json, or those named
// The page loads each scene as while a build records: it computes every result and hands it over, which must be in
// <site>/pkg/scenes/<scene>.fields under the same name. Needs a GPU. CHROME: the browser; CDP: the debugging port of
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

async function computed(scene, count) {
  const t = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
  const ws = new WebSocket(t.webSocketDebuggerUrl), waits = new Map();
  await new Promise(r => ws.addEventListener('open', r));
  ws.addEventListener('message', e => { const m = JSON.parse(e.data); waits.get(m.id)?.(m); });
  let id = 0;
  const cmd = (method, params = {}) => new Promise(r => { waits.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  await cmd('Page.enable');
  await cmd('Page.addScriptToEvaluateOnNewDocument', { source: `window.rcGot = {}; window.rcStore = (p, b) => { let s = ''; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192)); rcGot[p] = btoa(s); };` });
  await cmd('Page.navigate', { url: `${url}/?scene=${scene}` });
  let got = {};
  for (let i = 0; i < 240 && Object.keys(got).length < count; i++) {
    await sleep(500);
    got = JSON.parse((await cmd('Runtime.evaluate', { expression: 'JSON.stringify(window.rcGot ?? {})', returnByValue: true })).result?.result?.value ?? '{}');
  }
  await cmd('Page.close');
  return new Map(Object.entries(got).map(([p, s]) => [p, Buffer.from(s, 'base64')]));
}

for (let i = 0; chrome && i < 50; i++) {
  if (await fetch(`http://127.0.0.1:${port}/json/version`).catch(() => null)) break;
  await sleep(200);
}
let bad = 0;
for (const scene of scenes) {
  const want = stored(scene), got = await computed(scene, want.size);
  const same = want.size > 0 && got.size === want.size && [...want].every(([p, b]) => got.get(p)?.equals(b));
  if (!same) bad++;
  console.log(`${scene}: ${same ? 'same' : 'DIFFERENT'}: stored ${[...want].map(([p, b]) => `${p.slice(-38, -30)} ${b.length} B`)}, computed ${[...got].map(([p, b]) => `${p.slice(-38, -30)} ${b.length} B`)}`);
}
chrome?.kill();
process.exit(bad ? 1 : 0);
