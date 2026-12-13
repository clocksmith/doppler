// Browser check of the one page. A first visit shows the prompt, the Model chip,
// a recorded answer with its pictures already drawn, and the install line;
// sentences wait for Details. Without a GPU it opens the recorded answer's
// activity, walks every view, keeps one selection across them, saves a run and
// opens it again, and compares two runs. With a GPU (on by default when the
// browser gets an adapter) it also answers a question, stops an answer
// part-way, forks from a recorded alternative, compares the fork, and tries
// another word in plain words.
//
//   node scripts/check-workspace.js [page url] [--no-gpu] [--model <id>]
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { startServer } from './dev.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, '.build', 'workspace');
const given = process.argv.slice(2).find((arg) => /^https?:/.test(arg));
const useGpu = !process.argv.includes('--no-gpu');
const model = process.argv.includes('--model') ? process.argv[process.argv.indexOf('--model') + 1] : 'gemma-3-270m-it-q4k-ehf16-af32';
const gpuArgs = process.platform === 'darwin' ? ['--enable-unsafe-webgpu', '--use-angle=metal'] : ['--enable-unsafe-webgpu', '--enable-features=Vulkan'];
await fs.mkdir(out, { recursive: true });
const local = given ? null : await startServer();
const url = given ?? local.url;
const problems = [];
const context = await chromium.launchPersistentContext(path.join(root, '.build', 'chromium-profile'), { channel: process.env.OBSERVATORY_CHROMIUM_CHANNEL, headless: true, args: useGpu ? gpuArgs : [], viewport: { width: 1440, height: 1000 } });
const ws = (page) => page.evaluate(() => { const s = globalThis.__DOPPLER_WORKSPACE__; return { busy: s.busy, runs: s.runs.map((run) => ({ id: run.id, kind: run.kind, tokens: run.tokens.length, parent: run.parent?.runId ?? null, layers: Boolean(run.layerOutputs) })), status: document.getElementById('ws-status').textContent }; });
try {
  const page = context.pages()[0] ?? await context.newPage();
  page.on('pageerror', (error) => problems.push(`pageerror: ${error.message.slice(0, 300)}`));
  page.on('console', (message) => { if (message.type() === 'error') problems.push(`error: ${message.text().slice(0, 300)}`); });
  const ready = () => page.waitForFunction(() => globalThis.__DOPPLER_WORKSPACE__ && /^Model: /.test(document.getElementById('ws-model-chip').textContent) && !/checking/.test(document.getElementById('ws-model-chip').textContent), null, { timeout: 60_000 });
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  await ready();
  // A first visit: forget what earlier runs of this check left in the browser profile.
  await page.evaluate(() => { localStorage.removeItem('doppler.page.technical'); sessionStorage.clear(); });
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  await ready();

  // One page: the first view is the prompt, Send, the Model chip, a recorded answer and the install line.
  assert.equal(await page.locator('nav.app-links a[data-site-page], a[href*="/doppler/demo/"]').count(), 0, 'No second site to go to');
  assert.equal(await page.locator('#ws-timing, #ws-layers, #ws-more-views, #ws-summary, #ws-view-time, #ws-menu').count(), 0, 'Removed controls stay removed');
  await page.waitForFunction(() => document.querySelectorAll('#ws-tokens .token-chip:not(.ws-cont)').length > 0, null, { timeout: 60_000 });
  assert.equal(await page.evaluate(() => globalThis.__DOPPLER_WORKSPACE__.runs[0].kind), 'recorded-example', 'A first visit shows the recorded answer');
  assert.equal(await page.isVisible('#ws-example'), false, 'The recorded answer is not offered while it is the one shown');
  // Show, don't tell (owner, 2026-12-13): the pictures are there before any download or click.
  assert.equal(await page.isVisible('#activity canvas.ws-act-overview'), true, 'The activity map is drawn on arrival');
  assert.equal(await page.locator('#ws-tokens .token-chip[aria-pressed="true"]').count(), 1, 'One token is already picked');
  // Words on screen: not the numbers on an axis, screen-reader labels, or the notice a browser without a GPU gets.
  const prose = await page.evaluate(() => { const read = (q) => [...document.querySelectorAll(q)].filter((el) => el.checkVisibility()).map((el) => el.innerText).join(' ').split(/\s+/).filter((word) => /\p{L}/u.test(word)).length; return read('body') - read('#ws-tokens, #ws-prompt-echo, #fork-ribbon, #ws-needs, .ws-page .sr-only'); });
  console.log(`  words around the example: ${prose}`);
  assert.ok(prose <= 60, `At most 60 words around the example, not ${prose}`);
  assert.match(await page.locator('.ws-install').innerText(), /npm install dopplerx/, 'Developers get the install line');
  assert.equal(await page.isVisible('#ws-model-panel'), false, 'The Model panel starts closed');
  await page.screenshot({ path: path.join(out, 'first-visit.png'), fullPage: true });
  // The model choice, saved models, precision and Benchmark are behind the chip.
  await page.click('#ws-model-chip');
  assert.equal(await page.isVisible('#ws-model-panel'), true);
  assert.equal(await page.getAttribute('#ws-benchmark', 'href'), './benchmark.html');
  await page.keyboard.press('Escape');
  assert.equal(await page.isVisible('#ws-model-panel'), false, 'Escape closes the Model panel');
  await page.click('#ws-look');
  assert.equal(await page.isVisible('#ws-more'), false, 'Hide leaves the answer alone');
  await page.click('#ws-look');
  assert.equal(await page.isVisible('#ws-more'), true, 'Look inside opens the views again');

  // Pictures, numbers and real terms: one plot of surprise, entropy and perplexity, the closest call and the ribbon; no methods, IDs or runs.
  const columns = await page.locator('#ws-tokens .token-chip:not(.ws-cont)').count();
  assert.equal(await page.isChecked('#ws-technical'), false, 'Details start off');
  assert.equal(await page.locator('.ws-bar').count(), 0, 'The separate rows wait for Details');
  assert.equal(await page.locator('.ws-col .ws-col-bar').count(), columns, 'Every token has its surprise bar');
  assert.equal(await page.locator('.ws-col .ws-col-mark').count(), columns, 'Every token has its entropy mark');
  const whole = await page.locator('.ws-plot-whole').textContent();
  assert.match(whole, /^\d+\.\d\d$/, 'The whole answer has one perplexity');
  assert.ok((await page.locator('.ws-col').last().getAttribute('aria-label')).endsWith(`perplexity ${whole} up to here`), 'The line ends at the whole answer');
  await page.locator('.ws-col').nth(3).click();
  assert.equal(await page.locator('#ws-tokens .token-chip:not(.ws-cont)').nth(3).getAttribute('aria-pressed'), 'true', 'A column of the plot picks its token');
  await page.click('#ws-tie button');
  assert.equal(await page.locator('#ws-tokens .token-chip[aria-pressed="true"]').count(), 1, 'The closest call picks its word');
  for (const hidden of ['.ws-runs', '.ws-compare', '#candidates', '#ws-selection', '#ws-inside-model']) assert.equal(await page.isVisible(hidden), false, `${hidden} waits for Technical details`);
  assert.ok(await page.locator('#fork-ribbon .site-band').count() >= 2, 'What else it almost said is a ribbon');
  assert.doesNotMatch(await page.locator('#ws-more').innerText(), /Measured|Not run|[0-9a-f]{6} · /, 'No provenance marks or run IDs without Details');
  await page.click('#ws-tab-attention');
  assert.ok(await page.locator('#attention .ws-looks li').count() >= 2, 'Attention is drawn before the recording is open');
  const early = await page.locator('#attention .ws-looks').innerText();
  await page.click('#ws-tab-activity');
  await page.screenshot({ path: path.join(out, 'plain-inside.png'), fullPage: true });

  // The same once the recording is open: the full values replace the preview and agree with it.
  await page.click('.ws-load-activity button');
  await page.waitForFunction(() => globalThis.__DOPPLER_WORKSPACE__.runs.some((run) => run.layerOutputs) && !globalThis.__DOPPLER_WORKSPACE__.busy, null, { timeout: 120_000 });
  assert.deepEqual(await page.locator('[role=tab]').evaluateAll((tabs) => tabs.map((tab) => tab.id)), ['ws-tab-activity', 'ws-tab-attention']);
  assert.ok(await page.locator('#activity canvas.ws-act-tile').count() > 0, 'Activity is drawn');
  await page.click('#ws-tab-attention');
  assert.equal(await page.locator('#attention [data-nearest]').count(), 0, 'The word first picked has look-back data');
  assert.equal(await page.locator('#attention .ws-looks').innerText(), early, 'The recording gives the attention the preview showed');
  for (const id of ['attention', 'activity']) {
    await page.click(`#ws-tab-${id}`);
    assert.doesNotMatch(await page.locator('.ws-inside').innerText(), /softmax|percentile|Derived|Reconstructed|Measured/, `No method notes in ${id}`);
    await page.locator('.ws-inside').screenshot({ path: path.join(out, `plain-${id}.png`) });
  }
  // The steps below start from the recorded answer before its activity is open.
  await page.evaluate(() => sessionStorage.clear());
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  await ready();
  await page.waitForFunction(() => document.querySelectorAll('#ws-tokens .token-chip:not(.ws-cont)').length > 0, null, { timeout: 60_000 });
  await page.evaluate(() => { if (document.getElementById('ws-more').hidden) document.getElementById('ws-look').click(); });

  // Technical details: the recorded answer, its signals and one shared selection.
  await page.check('#ws-technical');
  assert.equal(await page.isVisible('.ws-runs'), true, 'Technical details show the runs');
  assert.equal(await page.locator('.ws-bar').count(), columns * 4, 'Four signal rows, one column per token');
  assert.match(await page.textContent('#ws-perplexity'), /\d/, 'Perplexity states its value and coverage');
  await page.locator('.ws-bar').nth(3).click();
  assert.match(await page.textContent('#ws-selection'), /^Token 4:/, 'A signal column selects its word everywhere');
  assert.equal(await page.locator('#ws-tokens .token-chip:not(.ws-cont)').nth(3).getAttribute('aria-pressed'), 'true');

  // The recorded activity and every inside-the-model view. Before the activity file
  // opens, only the views it can draw are offered, and one line names the rest.
  assert.equal(await page.locator('#ws-tab-journey').count(), 0, 'Views the run cannot draw are not offered');
  assert.notEqual((await page.textContent('#ws-views-missing')).trim(), '', 'The views not offered are named');
  await page.click('#ws-tab-activity');
  await page.locator('#ws-tab-activity').press('ArrowRight');
  assert.equal(await page.locator('[role=tab][aria-selected=true]').getAttribute('id'), 'ws-tab-atlas');
  await page.locator('#ws-tab-atlas').press('Home');
  await page.click('.ws-load-activity button');
  await page.waitForFunction(() => !document.querySelector('.ws-load-activity') && globalThis.__DOPPLER_WORKSPACE__.runs.some((run) => run.layerOutputs), null, { timeout: 120_000 });
  assert.match(await page.textContent('#ws-selection'), /^Token 4:/, 'Opening the activity keeps the selected word');
  await page.selectOption('#ws-layer', '7');
  for (const id of ['activity', 'journey', 'attention', 'memory', 'gearbox', 'atlas']) {
    await page.click(`#ws-tab-${id}`);
    const text = (await page.locator(`#ws-view-${id}`).innerText()).trim();
    console.log(`  view ${id}: ${text.slice(0, 90).replace(/\s+/g, ' ')}`);
    assert.ok(text.length > 0, `${id} shows something, if only what was not recorded`);
    if (id === 'atlas') assert.equal(await page.locator('#atlas button[aria-pressed="true"]').first().evaluate(el => el.style.background), '', 'Selected candidate keeps its contrasting selected fill');
    await page.locator('.ws-inside').screenshot({ path: path.join(out, `desktop-${id}.png`) });
    assert.doesNotMatch(text, /different model files/, `${id} accepts the activity recorded with this answer`);
  }
  // A sparse capture offers the nearest recorded token, and following it shows the view.
  for (const [id, drawn] of [['attention', '#attention svg path'], ['gearbox', '#gearbox svg rect']]) {
    await page.selectOption('#ws-layer', '');
    await page.locator('.ws-bar').nth(3).click();
    await page.click(`#ws-tab-${id}`);
    const offer = page.locator(`#ws-view-${id} button`, { hasText: 'Go to the nearest recorded token' });
    if (await offer.count()) {
      console.log(`  ${id}: ${(await offer.textContent()).trim()}`);
      await offer.click();
    }
    await page.waitForFunction((selector) => document.querySelectorAll(selector).length > 0, drawn, { timeout: 30_000 });
    console.log(`  ${id}: drawn at ${await page.textContent('#ws-selection')}`);
  }
  await page.screenshot({ path: path.join(out, 'recorded.png'), fullPage: true });

  // Save a run and open it again: the saved-file format is unchanged.
  const download = page.waitForEvent('download');
  await page.locator('#ws-runs li.is-current button', { hasText: 'Save' }).click();
  const saved = path.join(out, 'saved-run.json');
  await (await download).saveAs(saved);
  const savedId = JSON.parse(await fs.readFile(saved, 'utf8')).id;
  await page.setInputFiles('#ws-open', [saved, path.join(root, 'package.json')]);
  await page.waitForFunction(() => !globalThis.__DOPPLER_WORKSPACE__.importing && /package\.json/.test(document.getElementById('ws-status').textContent));
  assert.match(await page.textContent('#ws-status'), /package\.json: .*not a run this page can open/);
  assert.ok((await ws(page)).runs.some((run) => run.id === savedId), 'The saved run opens again');

  if (useGpu && await page.evaluate(async () => Boolean(await navigator.gpu?.requestAdapter()))) {
    await page.waitForFunction(() => !document.getElementById('ws-model').disabled, null, { timeout: 120_000 });
    // Model and recording settings live behind the Model chip.
    await page.click('#ws-model-chip');
    await page.selectOption('#ws-model', model);
    await page.keyboard.press('Escape');
    // A real answer, streamed.
    await page.fill('#ws-prompt', 'Explain in one short paragraph why the sky is blue.');
    await page.click('#ws-send');
    await page.waitForFunction(() => globalThis.__DOPPLER_WORKSPACE__.runs.some((run) => run.kind === 'answer'), null, { timeout: 900_000 });
    const answer = (await ws(page)).runs.find((run) => run.kind === 'answer');
    console.log(`  answer: ${JSON.stringify(answer)}`);
    assert.ok(answer.tokens > 0 && answer.layers, 'A live answer with layer outputs');
    // The pixel grids are drawn for this very answer: a map and one tile per layer.
    await page.click('#ws-tab-activity');
    const grids = await page.evaluate(() => ({ map: Boolean(document.querySelector('#activity canvas.ws-act-overview')), tiles: document.querySelectorAll('#activity canvas.ws-act-tile').length, layers: globalThis.__DOPPLER_WORKSPACE__.runs.find((run) => run.kind === 'answer').layerOutputs.layers }));
    console.log(`  activity grids: ${JSON.stringify(grids)}`);
    assert.ok(grids.map && grids.tiles === grids.layers, 'A live answer gets its own activity map and a tile per layer');
    const labels = await page.locator('.ws-row-label > span:first-child').allTextContents();
    const entropy = await page.evaluate(() => globalThis.__DOPPLER_WORKSPACE__.runs.find((run) => run.kind === 'answer').tokens.slice(0, 3).map((token) => token.entropy));
    console.log(`  signals: ${labels.join(', ')} · first entropies ${JSON.stringify(entropy)}`);
    // Runtimes from Doppler eacf6d79 record each token's full-distribution entropy.
    if (entropy.some((value) => value !== null && value !== undefined)) assert.ok(labels.includes('Entropy'), 'Recorded entropy is shown');
    assert.equal(await page.isDisabled('#ws-example'), false, 'The recorded answer is offered again after the answer');

    // Stop part-way: Send becomes Stop, and what streamed stays without becoming a run.
    const before = (await ws(page)).runs.length;
    await page.click('#ws-model-chip');
    // Asking again later must use the first answer's length, or it is a different question.
    const usualLength = await page.inputValue('#ws-length');
    await page.fill('#ws-length', '200');
    await page.keyboard.press('Escape');
    await page.fill('#ws-prompt', 'Write a long story about a lighthouse keeper.');
    await page.click('#ws-send');
    await page.waitForFunction(() => document.querySelectorAll('#ws-tokens .token-chip:not(.ws-cont)').length >= 3, null, { timeout: 300_000 });
    assert.equal(await page.textContent('#ws-send'), 'Stop');
    await page.click('#ws-send');
    await page.waitForFunction(() => !globalThis.__DOPPLER_WORKSPACE__.busy, null, { timeout: 120_000 });
    const stopped = await ws(page);
    console.log(`  stop: ${stopped.status}`);
    assert.match(stopped.status, /^Stopped after \d+ tokens/);
    assert.equal(stopped.runs.length, before, 'A stopped answer is not kept as a run');
    assert.equal(await page.textContent('#ws-send'), 'Send');
    await page.click('#ws-model-chip');
    await page.fill('#ws-length', usualLength);
    await page.keyboard.press('Escape');

    // Fork from a recorded alternative of the live answer.
    page.once('dialog', dialog => dialog.accept());
    await page.locator('#ws-runs li button.ws-run').filter({ hasText: 'why the sky is blue' }).first().click();
    const answerRun = (await ws(page)).runs.find((run) => run.kind === 'answer');
    await page.locator('#ws-runs li', { hasText: answerRun.id.slice(4, 10) }).locator('button.ws-run').click();
    await page.locator('#ws-tokens .token-chip:not(.ws-cont)').nth(1).click();
    await page.locator('#candidates button', { hasText: 'Branch here' }).first().click();
    await page.waitForFunction((id) => globalThis.__DOPPLER_WORKSPACE__.runs.some((run) => run.parent?.runId === id), answerRun.id, { timeout: 300_000 });
    const fork = (await page.evaluate((id) => globalThis.__DOPPLER_WORKSPACE__.runs.find((run) => run.parent?.runId === id)?.id ?? null, answerRun.id));
    console.log(`  fork: ${fork} · ${(await ws(page)).status}`);
    assert.ok(fork, 'The fork became a run');
    // A branch reads as one answer: inherited words with their underlines, the swapped-in word outlined, then its own.
    await page.locator('#ws-runs li', { hasText: fork.slice(4, 10) }).locator('button.ws-run').click();
    const shape = await page.evaluate(() => ({ chips: document.querySelectorAll('#ws-tokens .token-chip:not(.ws-cont)').length, inherited: document.querySelectorAll('#ws-tokens .ws-inherited').length, forked: document.querySelectorAll('#ws-tokens .ws-forked').length, note: document.getElementById('ws-answer-note').textContent }));
    console.log(`  branch display: ${JSON.stringify(shape)}`);
    assert.equal(shape.forked, 1, 'The swapped-in word is marked');
    assert.equal(shape.inherited, 1, 'The fork was at word 2, so one word is inherited');
    await page.locator('#ws-tokens .ws-inherited').first().click();
    assert.equal(await page.isVisible('#token-panel'), true, 'An inherited word opens its candidates');
    await page.locator('#ws-tokens .ws-forked').click();
    assert.ok(await page.locator('#candidates button', { hasText: 'Show this branch' }).count() >= 1, 'The fork word lists this branch among its choices');
    // The selected word's panel never covers the sections below it.
    const overlap = await page.evaluate(() => { window.scrollTo(0, document.querySelector('.ws-runs').offsetTop - 200); const a = document.querySelector('.ws-token').getBoundingClientRect(), b = document.querySelector('.ws-runs').getBoundingClientRect(); return a.bottom - b.top; });
    assert.ok(overlap <= 0, `The word panel ends above Runs (overlap ${overlap}px)`);
    // A fork asked a different question (its input carries the replaced token), so it is not comparable.
    // The fork is shown now; compare it with the run it branched from.
    await page.selectOption('#ws-compare-with', answerRun.id);
    await page.waitForFunction(() => !document.getElementById('compare-view').hidden);
    assert.match(await page.textContent('#compare-verdict'), /not the same question/);

    // The same question asked again is: tokens, then layer outputs, side by side.
    await page.waitForFunction(() => !globalThis.__DOPPLER_WORKSPACE__.busy);
    await page.fill('#ws-prompt', 'Explain in one short paragraph why the sky is blue.');
    await page.click('#ws-send');
    await page.waitForFunction(() => globalThis.__DOPPLER_WORKSPACE__.runs.filter((run) => run.kind === 'answer').length >= 2 || !globalThis.__DOPPLER_WORKSPACE__.busy, null, { timeout: 600_000 });
    const answers = (await ws(page)).runs.filter((run) => run.kind === 'answer' && run.parent === null);
    // Deterministic settings: the same prompt gives the same run, which is then not added twice.
    const again = answers.find((run) => run.id !== answerRun.id) ?? null;
    console.log(`  asked again: ${again ? again.id : 'identical run (same id), so it was not added twice'}`);
    if (again) {
      // The new answer is the one shown; compare it with the first.
      await page.selectOption('#ws-compare-with', answerRun.id);
      await page.waitForFunction(() => !document.getElementById('compare-view').hidden);
      console.log(`  compare: ${(await page.textContent('#compare-verdict')).trim()} · ${(await page.textContent('#compare-first')).trim().slice(0, 140)}`);
      assert.equal(await page.locator('#compare-blockers li').count(), 0, 'Two answers to one question are comparable');
    }
    await page.screenshot({ path: path.join(out, 'live.png'), fullPage: true });

    // In plain words, trying another word shows where the answer goes from it.
    await page.locator('#ws-runs li', { hasText: answerRun.id.slice(4, 10) }).locator('button.ws-run').click();
    await page.uncheck('#ws-technical');
    await page.locator('#ws-tokens .token-chip:not(.ws-cont)').nth(2).click();
    const known = (await ws(page)).runs.length;
    await page.locator('#fork-ribbon button[data-state="not-run"]').first().click();
    await page.waitForFunction((count) => globalThis.__DOPPLER_WORKSPACE__.runs.length > count && !globalThis.__DOPPLER_WORKSPACE__.busy, known, { timeout: 300_000 });
    assert.equal(await page.locator('#ws-tokens .ws-forked').count(), 1, 'The tried word is shown in its answer');
    assert.equal(await page.locator('#ws-tokens .ws-forked').getAttribute('aria-pressed'), 'true', 'The tried word stays picked');
    await page.screenshot({ path: path.join(out, 'plain-branch.png'), fullPage: true });
    await page.check('#ws-technical');
  } else {
    console.log('  live: skipped (no GPU adapter or --no-gpu)');
  }

  // Phone width: no sideways scroll.
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.setViewportSize({ width: 390, height: 844 });
  // A first visit: forget the place this tab remembered from the steps above.
  await page.evaluate(() => sessionStorage.clear());
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => !/checking/.test(document.getElementById('ws-model-chip').textContent), null, { timeout: 60_000 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'No sideways scroll at phone width');
  assert.match(await page.textContent('#ws-model-chip'), /^Model: /);
  await page.waitForFunction(() => document.querySelectorAll('#ws-tokens .token-chip:not(.ws-cont)').length > 0, null, { timeout: 60_000 });
  await page.screenshot({ path: path.join(out, 'mobile-first-visit.png'), fullPage: true });
  await page.locator('#ws-tokens .token-chip:not(.ws-cont)').nth(3).click();
  assert.equal(await page.isVisible('#ws-more'), true, 'Picking a token keeps the inside view open');
  assert.equal(await page.isChecked('#ws-technical'), true, 'Technical details are remembered in this browser');
  assert.equal(await page.locator('#ws-tabs').isVisible(), false, 'Mobile uses one compact view selector');
  const recordedModel = await page.evaluate(() => globalThis.__DOPPLER_WORKSPACE__.runs.find(r => r.kind === 'recorded-example').model.modelId);
  assert.ok((await page.textContent('#ws-inside-model')).includes(recordedModel));
  // Word selection is available inside the inspector, without scrolling to the answer.
  assert.equal(await page.locator('#ws-word option').count(), (await page.locator('#ws-tokens .token-chip:not(.ws-cont)').count()) + 1);
  await page.selectOption('#ws-view-picker', 'activity');
  // Not loaded is not "not recorded": the offer stands in place of the gap.
  assert.equal(await page.locator('#ws-view-activity .ws-load-activity').count(), 1);
  assert.equal(await page.locator('#ws-view-activity [data-provenance="missing"]').count(), 0);
  assert.equal(await page.locator('#activity canvas.ws-act-overview').count(), 1, 'The map is drawn beside the offer');
  await page.click('.ws-load-activity button');
  await page.waitForFunction(() => !document.querySelector('.ws-load-activity') && globalThis.__DOPPLER_WORKSPACE__.runs.some((run) => run.layerOutputs), null, { timeout: 120_000 });
  await page.selectOption('#ws-view-picker', 'gearbox');
  await page.selectOption('#ws-word', '');
  assert.notEqual((await page.textContent('#ws-view-gearbox')).trim(), '', 'A view with no word picked still says something');
  await page.locator('.ws-inside').screenshot({ path: path.join(out, 'mobile-choose-word.png') });
  const wordValue = await page.locator('#ws-word option').nth(4).getAttribute('value');
  await page.selectOption('#ws-word', wordValue);
  assert.match(await page.textContent('#ws-selection'), /^Token 4:/);
  assert.equal(await page.locator('#ws-tokens .token-chip:not(.ws-cont)').nth(3).getAttribute('aria-pressed'), 'true');
  // Leaving for Benchmark and coming back keeps the token, view and loaded activity.
  await page.selectOption('#ws-view-picker', 'journey');
  await page.click('#ws-model-chip');
  await page.click('#ws-benchmark');
  await page.waitForURL(/benchmark/);
  await page.click('nav.app-links a[data-site-page="explore"]');
  await page.waitForFunction((value) => document.getElementById('ws-word')?.value === value, wordValue, { timeout: 60_000 });
  await page.waitForFunction(() => globalThis.__DOPPLER_WORKSPACE__.runs.some((run) => run.layerOutputs) && !globalThis.__DOPPLER_WORKSPACE__.busy, null, { timeout: 120_000 });
  assert.equal(await page.locator('#ws-view-picker').inputValue(), 'journey', 'The view is restored');
  assert.doesNotMatch(await page.textContent('#token-title'), /null/, 'No null child is rendered in the token heading');
  console.log(`  return visit: ${await page.textContent('#ws-selection')}`);
  for (const id of ['activity', 'journey', 'attention', 'memory', 'gearbox', 'atlas']) {
    await page.selectOption('#ws-view-picker', id);
    const text = (await page.locator(`#ws-view-${id}`).innerText()).trim();
    assert.ok(text.length > 0, `${id} has a mobile result or an explicit recording gap`);
    assert.equal(await page.locator('#ws-word').inputValue(), wordValue, `${id} preserves word selection`);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, `${id} avoids sideways page scroll`);
    await page.locator('.ws-inside').screenshot({ path: path.join(out, `mobile-${id}-selected.png`) });
  }
  await page.selectOption('#ws-view-picker', 'memory');
  // A recording too large to draw whole offers one layer at a time.
  const oneLayer = page.locator('#memory button', { hasText: 'Show layer' });
  if (await oneLayer.count()) await oneLayer.click();
  assert.ok(await page.locator('#memory svg, #memory canvas, #memory table, #memory button').count() > 0, 'Memory is drawn');
  assert.doesNotMatch(await page.textContent('#memory'), /exceeds the view budget|too large/);
  await page.selectOption('#ws-view-picker', 'activity');
  assert.equal(await page.locator('#ws-word').inputValue(), wordValue, 'Tabs keep the shared word selection');
  await page.selectOption('#ws-word', '');
  assert.doesNotMatch(await page.textContent('#activity'), /null/, 'No null child is rendered in Activity');
  await page.locator('.ws-inside').screenshot({ path: path.join(out, 'mobile-activity.png') });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await page.setViewportSize({ width: 320, height: 740 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'No horizontal overflow at 320px');
  // The fixture holds the loader open until the test releases its cancellation cleanup.
  if (local) {
    await page.evaluate(() => {
      const entry = { modelId: 'fixture-model', sizeBytes: 420000000 };
      globalThis.__loaderStarted = false;
      const load = (_model, { signal }) => new Promise((_resolve, reject) => {
        globalThis.__loaderStarted = true;
        signal.addEventListener('abort', () => { globalThis.__releaseLoader = () => reject(signal.reason); }, { once: true });
      });
      // Without a GPU the page marks itself unavailable; the fixture stands in for one.
      globalThis.__DOPPLER_WORKSPACE__.unavailable = null;
      globalThis.__DOPPLER_WORKSPACE__.runtime = {
        dr: { load }, details: [entry], stored: new Set(), policies: [{ id: 'demo/activation-grid' }],
      };
      const model = document.getElementById('ws-model');
      model.replaceChildren(new Option('Fixture', entry.modelId));
      model.dispatchEvent(new Event('change'));
    });
    await page.click('#ws-model-chip');
    assert.equal(await page.textContent('#ws-send'), 'Download 420 MB & answer');
    await page.fill('#ws-prompt', 'Keep my draft.');
    await page.setChecked('#ws-witnesses', true);
    await page.click('#ws-send');
    assert.match(await page.textContent('#ws-status'), /cannot record attention, memory and weights/);
    assert.equal(await page.evaluate(() => globalThis.__loaderStarted), false, 'Incompatible capture never starts a download');
    await page.setChecked('#ws-witnesses', false);
    await page.click('#ws-send');
    await page.waitForFunction(() => globalThis.__loaderStarted);
    await page.click('#ws-send');
    assert.ok(await page.isDisabled('#ws-send'));
    assert.equal(await page.textContent('#ws-send'), 'Stopping…');
    await page.evaluate(() => globalThis.__releaseLoader());
    await page.waitForFunction(() => !globalThis.__DOPPLER_WORKSPACE__.busy);
    assert.match(await page.textContent('#ws-status'), /Stopped after 0 tokens/);
    assert.equal(await page.inputValue('#ws-prompt'), 'Keep my draft.');
    assert.equal(await page.textContent('#ws-send'), 'Download 420 MB & answer');
    console.log('  loader fixture: preflight, cancellation, cleanup and draft preservation passed');
  }
  // Old addresses still lead here, keeping the visitor's query.
  for (const [from, to] of [['explore.html?preview=views.experimental', /\/\?preview=views\.experimental$/], ['workspace.html', /\/$/], ['index-preview.html', /\/\?preview=runtime\.preview&runtime=preview$/], ['compare.html', /benchmark\.html#compare$/]]) {
    await page.goto(new URL(from, url).href);
    await page.waitForURL(to, { timeout: 10_000 });
  }
} finally {
  await context.close();
  local?.server.close();
}
console.log(`problems: ${problems.length}`);
for (const problem of problems) console.log(`  ${problem}`);
assert.deepEqual(problems, [], 'No browser errors');
console.log('workspace: passed');
