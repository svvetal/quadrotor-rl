// Film scene.html for each flight file:  node render.mjs <three.module.js> <flights dir> <out dir> [scene...]
// Needs Node, Playwright with Chromium, and ffmpeg. Add --still 3.0 to save one PNG-sized JPEG instead of a video.
import {createRequire} from 'module';
import http from 'http'; import fs from 'fs'; import path from 'path'; import {spawn, execSync} from 'child_process'; import {fileURLToPath} from 'url';
const require = createRequire(import.meta.url);
let pw; try { pw = require('playwright'); } catch { pw = require(path.join(execSync('npm root -g').toString().trim(), 'playwright')); }
const av = process.argv.slice(2), si = av.indexOf('--still'), still = si >= 0 ? av.splice(si, 2)[1].split(',').map(Number) : null;
const [three, dir, out, ...names] = av, here = path.dirname(fileURLToPath(import.meta.url));
fs.mkdirSync(out, {recursive: true});
for (const n of names.length ? names : fs.readdirSync(dir).map(f => f.replace('.json', ''))) {
  const files = {'/': [path.join(here, 'scene.html'), 'text/html'], '/three.module.js': [three, 'text/javascript'], '/flight.json': [path.join(dir, n + '.json'), 'application/json']};
  const srv = http.createServer((q, s) => { const f = files[q.url]; if (!f) { s.writeHead(404); return s.end(); } s.writeHead(200, {'content-type': f[1]}); fs.createReadStream(f[0]).pipe(s); });
  await new Promise(r => srv.listen(0, r));
  const b = await pw.chromium.launch({args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']});
  const p = await b.newPage({viewport: {width: 1280, height: 720}}); p.on('pageerror', e => console.error(n, e.message)); p.on('console', m => m.type() === 'error' && console.error(n, m.text()));
  await p.goto(`http://localhost:${srv.address().port}/`); await p.waitForFunction('window.ready', null, {timeout: 60000});
  const N = await p.evaluate('window.ready'), grab = async k => Buffer.from((await p.evaluate(k => window.frame(k), k)).split(',')[1], 'base64');
  if (still) for (const t of still) fs.writeFileSync(path.join(out, `${n}_${t}.jpg`), await grab(Math.min(N - 1, Math.round(t * 25))));
  else {
    const ff = spawn('ffmpeg', ['-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', '25', '-c:v', 'mjpeg', '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path.join(out, n + '.mp4')], {stdio: ['pipe', 'inherit', 'inherit']});
    for (let k = 0; k < N; k++) if (!ff.stdin.write(await grab(k))) await new Promise(r => ff.stdin.once('drain', r));
    ff.stdin.end(); await new Promise(r => ff.on('close', r));
  }
  console.log(n, N, 'frames'); await b.close(); srv.close();
}
