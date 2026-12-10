// Headless Chrome (WebGPU) screenshot of the web build, via the DevTools protocol. No dependencies.
//   node web/shot.mjs '<query>' out.png [seconds=20] [port=8080]
// e.g. node web/shot.mjs 'scene=sponza&debug=irr' shots/web_sponza.png
// Needs the page served (web/build.sh). Prints the page's console and the status line.
import { spawn } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const [query = 'scene=cornell', out = 'shot.png', secs = '20', port = '8080'] = process.argv.slice(2);
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const dbg = 9300 + Math.floor(Math.random() * 500);
const proc = spawn(chrome, [
  '--headless=new', `--remote-debugging-port=${dbg}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), 'rcshot-'))}`,
  '--enable-unsafe-webgpu', '--enable-features=WebGPU', '--window-size=1400,900', '--hide-scrollbars', 'about:blank',
], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ws;
for (let i = 0; i < 50 && !ws; i++) {
  await sleep(200);
  try {
    const t = await (await fetch(`http://127.0.0.1:${dbg}/json/list`)).json();
    const p = t.find((x) => x.type === 'page');
    if (p) ws = new WebSocket(p.webSocketDebuggerUrl);
  } catch {}
}
await new Promise((r) => ws.addEventListener('open', r));
let id = 0;
const pending = new Map();
ws.addEventListener('message', (e) => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  else if (m.method === 'Runtime.consoleAPICalled') {
    const s = m.params.args.map((a) => a.value ?? a.description ?? '').join(' ').replace(/%c/g, '');
    if (!/CommandQueue has un-applied/.test(s)) console.log(`[${m.params.type}]`, s.slice(0, 400));
  } else if (m.method === 'Runtime.exceptionThrown') console.log('[exception]', m.params.exceptionDetails.exception?.description?.slice(0, 400));
});
const cmd = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
await cmd('Runtime.enable');
await cmd('Page.enable');
await cmd('Page.navigate', { url: `http://localhost:${port}/bevy-port/web/?${query}` });
if (process.env.EVAL) {
  // EVAL: JS run in the page halfway through (the wasm exports are on window.rc, see app.js)
  await sleep(+secs * 500);
  const r = await cmd('Runtime.evaluate', { expression: process.env.EVAL, awaitPromise: true, returnByValue: true });
  console.log('eval:', JSON.stringify(r.result?.result?.value ?? r.result?.exceptionDetails?.text));
  await sleep(+secs * 500);
} else await sleep(+secs * 1000);
const st = await cmd('Runtime.evaluate', { expression: `document.getElementById('status')?.textContent + ' | hud: ' + (document.getElementById('hud')?.innerText||'').split('\\n').slice(0,3).join(' / ')`, returnByValue: true });
console.log('status:', st.result?.result?.value);
const shot = await cmd('Page.captureScreenshot', { format: 'png' });
writeFileSync(out, Buffer.from(shot.result.data, 'base64'));
console.log('saved', out);
ws.close();
proc.kill();
process.exit(0);
