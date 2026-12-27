// node look.mjs CHROME PROFILE PAGE PICTURE WIDTH HEIGHT [UNTIL]: opens the page as a phone would, writes its picture, prints {"words", "height"} and, when its own code threw, {"broke"}. UNTIL: the picture ends where this part of the page begins
import { spawn } from 'child_process';
import fs from 'fs';
import { pathToFileURL } from 'url';
const [, , chrome, profile, page, picture, width, height, until] = process.argv;
const wait = ms => new Promise(r => setTimeout(r, ms));
const c = spawn(chrome, ['--headless=new', '--remote-debugging-port=0', '--user-data-dir=' + profile, '--no-first-run', '--disable-gpu', 'about:blank'], { stdio: 'ignore' });
const late = setTimeout(() => { c.kill('SIGKILL'); process.exit(3); }, 40000);
try {
  let port, tab;
  for (let i = 0; i < 100 && !tab; i++) {
    await wait(100);
    try { port = fs.readFileSync(profile + '/DevToolsActivePort', 'utf8').split('\n')[0]; tab = (await (await fetch('http://127.0.0.1:' + port + '/json')).json()).find(t => t.type === 'page'); } catch { /* not up yet */ }
  }
  const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise(r => { ws.onopen = r; });
  let id = 0, broke; const open = {}, loaded = new Promise(r => { open.load = r; });
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id) open[d.id](d.result); else if (d.method === 'Page.loadEventFired') open.load(); else if (d.method === 'Runtime.exceptionThrown') { const x = d.params.exceptionDetails; broke ??= (x.exception?.description || x.text).split('\n')[0]; } };
  const go = (method, params = {}) => new Promise(r => { open[++id] = r; ws.send(JSON.stringify({ id, method, params })); });
  await go('Page.enable'); await go('Runtime.enable');
  await go('Emulation.setDeviceMetricsOverride', { width: +width, height: +height, deviceScaleFactor: 2, mobile: true });
  await go('Page.navigate', { url: pathToFileURL(page).href });
  await loaded; await wait(600);
  // what a reader sees before a tap: the text of the page; of a choice box only its chosen line
  const seen = '(() => { const n = s => (s.trim().match(/\\S+/g) || []).length; let w = n(document.body.innerText); for (const s of document.querySelectorAll("select")) w += n(s.selectedOptions[0]?.textContent || "") - [...s.options].reduce((a, o) => a + n(o.textContent), 0); return JSON.stringify({ words: w, height: document.documentElement.scrollHeight }); })()';
  const got = JSON.parse((await go('Runtime.evaluate', { expression: seen, returnByValue: true })).result.value);
  const end = until ? (await go('Runtime.evaluate', { expression: 'Math.floor(document.querySelector(' + JSON.stringify(until) + ').getBoundingClientRect().top + scrollY)', returnByValue: true })).result.value : got.height;
  const shot = await go('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true, clip: { x: 0, y: 0, width: +width, height: Math.min(end, 8000), scale: 1 } });
  fs.writeFileSync(picture, Buffer.from(shot.data, 'base64'));
  console.log(JSON.stringify({ ...got, broke }));
  ws.close();
} finally { clearTimeout(late); const gone = new Promise(r => c.on('exit', r)); c.kill(); await gone; }
