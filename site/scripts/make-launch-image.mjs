// The launch picture for posts: the film's lion beside what Crater is and why to use it.
//
//   CHROMIUM_PATH=… ASSETS=… node scripts/make-launch-image.mjs http://127.0.0.1:5180 out.png 4
//
// The last number is the second of the lion shot, which decides where the cut is.
//
// Needs what make-film.mjs needs, without ffmpeg.
import { chromium } from 'playwright-core';
import { join } from 'node:path';

const [base = 'http://127.0.0.1:5180', out = 'launch.png', time = '4'] = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ['--use-angle=metal'] });
try {
  const page = await browser.newPage({ viewport: { width: 1920, height: 1440 } });
  page.on('pageerror', (e) => console.log('ERROR', e.message));
  await page.route('**/film-assets/**', (route) => route.fulfill({ path: join(process.env.ASSETS, new URL(route.request().url()).pathname.replace('/film-assets/', '')) }));
  await page.goto(`${base}/scripts/film/`);
  await page.waitForFunction(() => window.film && window.shots);
  await page.evaluate(async (time) => {
    await document.fonts.load('500 40px "Geologica Variable"');
    await window.shots.lion.init();
    await window.shots.lion.frame(time, 64, 0.5 / 30);
    const logo = document.querySelector('.logo svg').outerHTML;
    document.querySelector('canvas').style.cssText = 'opacity:1;transform:translate(26.5vw,6.8vh) scale(.88);-webkit-mask:linear-gradient(90deg,#0000 12%,#000 30%)';
    for (const el of document.querySelectorAll('.intro,.race,.count,.more,.words')) el.remove();
    document.body.insertAdjacentHTML('beforeend', `<style>
      .card{position:fixed;inset:0;padding:84px 96px 76px;box-sizing:border-box;display:flex;flex-direction:column;color:#000;font-family:'Geologica Variable',sans-serif}
      .card p,.card h1,.card ul{margin:0;padding:0}.card .top{display:flex;justify-content:space-between;align-items:center}
      .card .top svg{height:84px;width:auto;display:block}.card .tag{background:#000;color:#fff;font-size:38px;font-weight:600;padding:16px 30px 18px}
      .card h1{margin-top:70px;font-size:156px;font-weight:600;letter-spacing:-.045em;line-height:1.08}
      .card .what{margin-top:30px;font-size:44px;font-weight:500;line-height:1.25;letter-spacing:-.01em}
      .card ul{list-style:none;margin-top:50px;display:grid;gap:26px;width:900px}
      .card li{font-size:37px;line-height:1.25;color:#444}.card li b{display:block;color:#000;font-size:46px;font-weight:600;letter-spacing:-.02em}
      .card .foot{margin-top:auto;display:flex;justify-content:space-between;align-items:end}
      .card .foot b{font-size:54px;font-weight:600;letter-spacing:-.02em;line-height:1.2}.card .foot span{display:block;font-size:38px;font-weight:500}
      .card small{display:block;margin-top:4px;font-size:23px;line-height:1.35;color:#5e5e5e}
    </style><div class="card"><div class="top">${logo}<p class="tag">Free and open source, MIT</p></div>
      <h1>Fast mesh<br>geometry.</h1>
      <p class="what">A Rust library that cuts, repairs,<br>simplifies and slices 3D models.</p>
      <ul>
        <li><b>4.4× faster cuts</b>12.8 ms, the next best took 56.3 ms<small>Same cut repeated, 2.68M triangles, RTX 4090. Crater 0.9, MeshLib 3.2.0.</small></li>
        <li><b>Exact Booleans</b>No tolerance to tune</li>
        <li><b>Runs everywhere</b>CPU, GPU without CUDA, or your browser</li>
      </ul>
      <div class="foot"><p><b>crater.uverse.dev</b><span>github.com/UverseLabs/crater</span></p></div></div>`);
  }, +time);
  await page.screenshot({ path: out });
} finally {
  await browser.close();
}
