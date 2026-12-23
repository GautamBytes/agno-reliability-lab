import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

const { chromium } = createRequire(import.meta.url)('../frontend/node_modules/playwright-core');
const source = process.argv[2] ? pathToFileURL(path.resolve(process.argv[2])).href :
  (process.env.LAB_URL || 'http://127.0.0.1:8741') + '/api/slack/blind-review';
const out = 'demo-proof/blind-review';
fs.mkdirSync(out, {recursive:true});
const browser = await chromium.launch({
  executablePath:process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless:true
});
try {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
  await page.goto(source);
  assert.equal(await page.locator('#count').textContent(), '0 / 50 reviewed');
  for (const [width,height] of [[1280,720],[390,844]]) {
    await page.setViewportSize({width,height});
    const measured = await page.evaluate(() => ({
      overflow:document.body.scrollWidth-window.innerWidth,
      height:document.querySelector('#current').clientHeight,
      overlap:document.querySelector('#current').getBoundingClientRect().bottom-document.querySelector('footer').getBoundingClientRect().top
    }));
    assert(measured.overflow <= 0 && measured.height > 80 && measured.overlap <= 0,JSON.stringify(measured));
    await page.screenshot({path:out+'/'+width+'.png'});
  }

  // All simulated decisions are confined to a synthetic packet in an isolated browser profile.
  const template = await page.content();
  const packet = {packet:'synthetic-only',cases:Array.from({length:50}, (_,i) => ({
    prior:[], current:{speaker:'example',text:'Sample '+i}
  }))};
  const html = template.replace(/(<script type="application\/json" id="data">).*?(<\/script>)/s,
      (_,open,close) => open + JSON.stringify(packet) + close);
  const synthetic = 'http://127.0.0.1:8789/synthetic';
  await page.route(synthetic, route => route.fulfill({body:html,contentType:'text/html'}));
  await page.goto(synthetic);
  assert.match(await page.locator('#current').textContent(), /Sample 0/);
  await page.keyboard.press('1');
  await page.reload();
  assert.equal(await page.locator('#count').textContent(), '1 / 50 reviewed');
  assert.equal(await page.locator('#jump').inputValue(), '1');
  for(let i=1;i<50;i++) await page.keyboard.press(String(i%3+1));
  assert.equal(await page.locator('#count').textContent(), '50 / 50 reviewed');
  assert(await page.locator('#save').isDisabled());
  await page.locator('#confirm').check();
  const [dl] = await Promise.all([page.waitForEvent('download'),page.locator('#save').click()]);
  const saved = JSON.parse(fs.readFileSync(await dl.path(),'utf8'));
  assert.equal(saved.packet,packet.packet);
  assert(saved.self_attested);
  assert.deepEqual(saved.answers,Array.from({length:50}, (_,i)=>['needs_reply','no_reply','ambiguous'][i%3]));
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  assert.equal(await page.locator('#count').textContent(), '0 / 50 reviewed');
  await page.locator('#file').setInputFiles(await dl.path());
  await page.getByText('50 / 50 reviewed').waitFor();
  assert(await page.locator('#save').isDisabled());
  assert.deepEqual(errors,[]);
  console.log('Blind review verified at two widths. Synthetic decisions survived reload, export and restore.');
} finally {
  await browser.close();
}
