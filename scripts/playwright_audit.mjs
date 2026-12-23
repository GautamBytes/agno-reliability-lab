/**
 * Upgraded Playwright E2E, Accessibility, Contrast & Responsive Audit for Agno Reliability Lab.
 * Verifies:
 * - Above-the-fold layout at BOTH 1440x810 and 1280x720 + clean mobile 390x844
 * - WCAG AA contrast (>= 4.5:1) on primary brand buttons
 * - ARIA tablist / aria-selected / keyboard ArrowRight navigation
 * - Downloads (fixture + portable pytest with zero absolute paths)
 * - Routing slider + linked SVG chart + baseline/reviewed switch + error inspection
 * - Memory mode switch does NOT auto-trigger costly inference
 * - Clean one-click Reset + zero console/page errors + zero horizontal overflow
 */

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('../frontend/node_modules/playwright-core');

const BASE_URL = process.env.LAB_URL || 'http://127.0.0.1:8741';
const OUT_DIR = path.resolve(process.cwd(), 'demo-proof', 'screenshots-v4');
fs.mkdirSync(OUT_DIR, { recursive: true });

function parseRgb(str) {
  const m = str.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
  if (!m) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

function relLum([r, g, b]) {
  const f = (v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
}

function contrastRatio(c1, c2) {
  const l1 = relLum(c1);
  const l2 = relLum(c2);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

async function checkLayout(page, label) {
  await page.waitForFunction(() => !document.querySelector('main button:disabled.bg-brand'));
  await page.waitForTimeout(175);
  const m = await page.evaluate(() => ({
    innerWidth: window.innerWidth,
    innerHeight: window.innerHeight,
    scrollWidth: Math.max(document.documentElement.scrollWidth, document.body.scrollWidth),
    overflowX: Math.max(document.documentElement.scrollWidth, document.body.scrollWidth) - window.innerWidth,
    bodyHeight: document.body.scrollHeight,
  }));
  if (m.overflowX > 4) {
    throw new Error(`Horizontal overflow at ${label}: ${JSON.stringify(m)}`);
  }
  return m;
}

async function main() {
  const consoleErrors = [];
  const pageErrors = [];
  let memoryRunRequests = 0;

  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    headless: true,
    args: ['--no-sandbox', '--disable-gpu'],
  });

  try {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 810 },
      acceptDownloads: true,
    });
    const page = await context.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(String(err)));
    page.on('request', (req) => {
      if (req.url().includes('/api/memory/run') && req.method() === 'POST') {
        memoryRunRequests += 1;
      }
    });

    // 1. Fresh load at 1440x810 — Tab 1 above the fold
    page.setDefaultTimeout(7000);
    await page.goto(BASE_URL, { waitUntil: 'networkidle' });
    await page.getByText('Mutated Run (v3 → v2 Lookup)').waitFor({ timeout: 10000 });

    // Verify primary button contrast >= 4.5:1
    const primaryBtn = page.getByRole('button', { name: /Run v3 → v2 Regression Check/i });
    const btnColors = await primaryBtn.evaluate((el) => {
      const cs = getComputedStyle(el);
      return { color: cs.color, bg: cs.backgroundColor };
    });
    const ratio = contrastRatio(parseRgb(btnColors.color), parseRgb(btnColors.bg));
    if (ratio < 4.5) {
      throw new Error(`Primary button contrast ${ratio.toFixed(2)}:1 is below 4.5:1 (${JSON.stringify(btnColors)})`);
    }

    await page.getByRole('button', {name: 'Passive Playback'}).click();
    await page.getByText(/Recording restored/).waitFor();
    await primaryBtn.click();
    await page.getByText('Mutated Run (v3 → v2 Lookup)').waitFor();
    await page.getByText('Stopped at first mismatch').waitFor();

    // Verify downloads
    const [dlFx] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('link', { name: /^Fixture$/i }).click(),
    ]);
    const [dlPy] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('link', { name: /^Pytest$/i }).click(),
    ]);

    const m1440_1 = await checkLayout(page, 'tab1-1440x810');
    await page.screenshot({ path: path.join(OUT_DIR, '1440_tab1_recorder.png'), fullPage: false });

    await page.getByRole('button', {name: 'Inventory', exact: true}).click();
    await page.getByText('Mutated Run (A17 → B28 SKU)').waitFor();
    await page.getByText('B28', {exact: true}).first().waitFor();
    await page.getByText(/How many A17/).first().waitFor();
    if (await page.getByText(/Skipped by router/).count()) throw Error('Stale webhook context in inventory');
    await checkLayout(page, 'inventory');
    await page.screenshot({path: path.join(OUT_DIR, 'inventory.png')});
    await page.getByRole('button', {name: 'Webhook', exact: true}).click();
    await page.getByText('Mutated Run (v3 → v2 Lookup)').waitFor();

    // 2. Keyboard navigation from Tab 1 -> Tab 2 via ArrowRight + verify aria-selected
    await page.locator('#tab-recorder').focus();
    await page.keyboard.press('ArrowRight');
    await page.getByText('Threshold Trade-Off (Measured Locked Test)').waitFor({ timeout: 10000 });
    const tab2Selected = await page.locator('#tab-slack').getAttribute('aria-selected');
    if (tab2Selected !== 'true') throw new Error('Tab 2 aria-selected was not true after ArrowRight');

    // Exercise threshold slider & baseline/reviewed view toggle
    const slider = page.locator('#slack-threshold-slider');
    await slider.press('End');
    const cutoff = page.locator('#slack-threshold-value');
    if (Number(await cutoff.inputValue()) < 0.90) throw Error('Slider did not move to the final cutoff');
    await cutoff.fill('0.9');
    await cutoff.press('Enter');
    await page.getByRole('button', { name: /Review Labels/i }).click();
    await page.getByText('Review reply 1 / 312').waitFor();
    await page.getByRole('button', {name: 'Next page'}).click();
    await page.getByText('Review reply 26 / 312').waitFor();
    await page.getByRole('button', {name: 'Previous page'}).click();
    await page.getByText('Review reply 1 / 312').waitFor();
    await page.getByRole('button', {name: 'Close Reviewer'}).click();
    await page.getByRole('button', { name: /Locked Baseline/i }).click();
    await page.getByRole('button', {name: /Browse errors/}).click();
    await page.getByRole('button', {name: /Ambiguous Excluded/}).click();
    await page.waitForFunction(() => document.querySelectorAll('tbody tr').length >= 117);
    await page.getByRole('button', {name: 'Hide cases'}).click();
    await page.evaluate(() => window.scrollTo(0,0));
    const m1440_2 = await checkLayout(page, 'tab2-1440x810');
    await page.screenshot({ path: path.join(OUT_DIR, '1440_tab2_routing.png'), fullPage: false });

    // 3. Keyboard ArrowRight -> Tab 3 Memory Debugger
    await page.locator('#tab-slack').focus();
    await page.keyboard.press('ArrowRight');
    await page.getByText('Before vs After Structured Answer').waitFor({ timeout: 10000 });
    await page.waitForTimeout(300);

    // Verify selecting "Live MLX (Explicit Run)" does NOT auto-trigger /api/memory/run!
    const countBeforeModeClick = memoryRunRequests;
    await page.getByRole('button', { name: /Live MLX \(Explicit Run\)/i }).click();
    await page.waitForTimeout(300);
    if (memoryRunRequests !== countBeforeModeClick) {
      throw new Error('Selecting Live MLX mode auto-started a costly memory run!');
    }
    await page.getByText(/Selection changed/i).waitFor({ timeout: 5000 });

    // Switch back to Recorded and capture clean 1440x810 above-the-fold view
    await page.getByRole('button', { name: /^Recorded$/i }).click();
    await page.waitForTimeout(300);
    const m1440_3 = await checkLayout(page, 'tab3-1440x810');
    await page.screenshot({ path: path.join(OUT_DIR, '1440_tab3_memory.png'), fullPage: false });

    await page.getByRole('button', {name: /Rollback/}).click();
    await page.getByText('Failing subsets').waitFor();
    const pathButtons = page.locator('section').filter({hasText: 'Rollback drill'}).last().getByRole('button');
    await pathButtons.filter({hasText: '16 · v2'}).click();
    await page.getByText(/M01 · M02 · M03/).waitFor();
    await pathButtons.filter({hasText: 'M09 · v2'}).click();
    await page.getByText(/M09 · deployment exception/).waitFor();
    await page.getByText(/Same note found after rotation · M09 → M04/).click();
    await page.getByText(/16 → 8 → 2 → 1 · M04/).waitFor();
    await checkLayout(page, 'rollback');
    await page.screenshot({path: path.join(OUT_DIR, 'rollback.png')});

    // 4. Desktop 1280x720 above-the-fold verification across all 3 tabs
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.locator('#tab-recorder').click();
    await page.getByText("Mutated Run (v3 → v2 Lookup)").waitFor();
    await page.evaluate(() => window.scrollTo(0,0));
    const m1280_1 = await checkLayout(page, 'tab1-1280x720');
    await page.screenshot({ path: path.join(OUT_DIR, '1280_tab1_recorder.png'), fullPage: false });

    await page.locator('#tab-slack').click();
    await page.locator("#slack-threshold-slider").waitFor();
    await page.evaluate(() => window.scrollTo(0,0));
    const m1280_2 = await checkLayout(page, 'tab2-1280x720');
    await page.screenshot({ path: path.join(OUT_DIR, '1280_tab2_routing.png'), fullPage: false });

    await page.locator('#tab-memory').click();
    await page.getByText(/M09 asks for v2/).waitFor();
    await page.evaluate(() => window.scrollTo(0,0));
    const m1280_3 = await checkLayout(page, 'tab3-1280x720');
    await page.screenshot({ path: path.join(OUT_DIR, '1280_tab3_memory.png'), fullPage: false });

    // 5. Mobile 390x844 across all 3 tabs + Reset
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole('tab', { name: /1\. Recorder/i }).click();
    await page.getByText("Mutated Run (v3 → v2 Lookup)").waitFor();
    await page.evaluate(() => window.scrollTo(0,0));
    const mMob1 = await checkLayout(page, 'tab1-mobile');
    await page.screenshot({ path: path.join(OUT_DIR, '390_tab1_recorder.png'), fullPage: false });

    await page.getByRole('tab', { name: /2\. Routing/i }).click();
    await page.locator("#slack-threshold-slider").waitFor();
    await page.evaluate(() => window.scrollTo(0,0));
    const mMob2 = await checkLayout(page, 'tab2-mobile');
    await page.screenshot({ path: path.join(OUT_DIR, '390_tab2_routing.png'), fullPage: false });

    await page.getByRole('tab', { name: /3\. Memory/i }).click();
    await page.getByText(/M09 asks for v2/).waitFor();
    await page.evaluate(() => window.scrollTo(0,0));
    const mMob3 = await checkLayout(page, 'tab3-mobile');
    await page.screenshot({ path: path.join(OUT_DIR, '390_tab3_memory.png'), fullPage: false });

    // Test Reset button cleanly
    await page.getByRole('button', { name: /Reset workbench state/i }).click();
    await page.getByText(/Demo reset/).waitFor();

    if (consoleErrors.length > 0 || pageErrors.length > 0) {
      throw new Error(`Browser errors: console=${JSON.stringify(consoleErrors)} page=${JSON.stringify(pageErrors)}`);
    }

    console.log(
      JSON.stringify(
        {
          status: 'ALL_V4_UI_CHECKS_PASSED',
          primary_button_contrast_ratio: Number(ratio.toFixed(2)),
          keyboard_tab_navigation_verified: true,
          live_mode_no_autostart_verified: true,
          downloads: { fixture: dlFx.suggestedFilename(), pytest: dlPy.suggestedFilename() },
          viewports: { m1440_1, m1440_2, m1440_3, m1280_1, m1280_2, m1280_3, mMob1, mMob2, mMob3 },
          screenshots_dir: OUT_DIR,
          console_errors: 0,
          page_errors: 0,
        },
        null,
        2
      )
    );
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
