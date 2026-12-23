// Installs both libraries from npm into an empty folder and measures them in one Chrome, taking turns.
// node compare.js --dir <empty folder> --out <results.json> [--doppler dopplerx@0.2.15] [--rounds 7] [--local-model <folder>]
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { pipeline } from 'node:stream/promises';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';

const { values: args } = parseArgs({ options: {
  dir: { type: 'string' }, out: { type: 'string' }, doppler: { type: 'string', default: 'dopplerx@0.2.15' },
  transformers: { type: 'string', default: '@huggingface/transformers@4.3.2' },
  rounds: { type: 'string', default: '7' }, 'local-model': { type: 'string' },
} });
if (!args.dir || !args.out) throw new Error('--dir and --out are required');
const project = path.resolve(args.dir);
fs.mkdirSync(project, { recursive: true });
if (fs.readdirSync(project).length) throw new Error(`${project} is not empty`);
fs.writeFileSync(path.join(project, 'package.json'), '{"private":true}\n');
execFileSync('npm', ['install', '--save-exact', '--no-audit', '--no-fund', args.doppler, args.transformers], { cwd: project, stdio: 'inherit' });
const lock = JSON.parse(fs.readFileSync(path.join(project, 'package-lock.json'), 'utf8')).packages;
const installed = Object.fromEntries(['dopplerx', '@huggingface/transformers', 'onnxruntime-web'].map((name) => {
  const { version, resolved, integrity } = lock[`node_modules/${name}`];
  return [name, { version, resolved: resolved.startsWith('https:') ? resolved : 'local file', integrity }];
}));

const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.wasm': 'application/wasm' };
const roots = { 'node_modules/': path.join(project, 'node_modules'), 'local-model/': args['local-model'] && path.resolve(args['local-model']) };
const headers = { 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'credentialless' };
const server = http.createServer(async (request, response) => {
  const relative = decodeURIComponent(new URL(request.url, 'http://localhost').pathname).slice(1);
  const prefix = Object.keys(roots).find((key) => roots[key] && relative.startsWith(key));
  const root = prefix ? roots[prefix] : import.meta.dirname;
  const file = path.resolve(root, prefix ? relative.slice(prefix.length) : relative);
  const stat = file.startsWith(root + path.sep) && fs.statSync(file, { throwIfNoEntry: false });
  if (!stat || !stat.isFile()) { response.writeHead(404, headers).end(); return; }
  const range = /bytes=(\d+)-(\d*)/.exec(request.headers.range ?? '');
  const start = range ? Number(range[1]) : 0;
  const end = range?.[2] ? Math.min(Number(range[2]), stat.size - 1) : stat.size - 1;
  response.writeHead(range ? 206 : 200, { ...headers, 'content-type': types[path.extname(file)] ?? 'application/octet-stream',
    'content-length': end - start + 1, ...(range ? { 'content-range': `bytes ${start}-${end}/${stat.size}` } : {}) });
  if (request.method === 'HEAD') response.end();
  else await pipeline(fs.createReadStream(file, { start, end }), response).catch(() => {});
});
await new Promise((resolve) => { server.listen(0, '127.0.0.1', resolve); });

const models = { doppler: 'qwen3-0.8b-text', transformers: 'onnx-community/Qwen3.5-0.8B-ONNX-OPT' };
const engines = Object.keys(models);
const browser = await chromium.launch({ channel: 'chrome', headless: true });
const pages = {};
for (const engine of engines) {
  const page = await browser.newPage();
  page.on('pageerror', (error) => console.error(engine, error.message));
  const search = new URLSearchParams({ engine, model: models[engine], ...(args['local-model'] ? { local: '1' } : {}) });
  await page.goto(`http://127.0.0.1:${server.address().port}/page.html?${search}`);
  await page.waitForFunction('window.ready');
  await page.evaluate(() => window.load());
  pages[engine] = page;
}

const median = (list) => [...list].sort((a, b) => a - b)[Math.floor(list.length / 2)];
const workloads = [];
for (const paragraphs of [0, 2, 6]) {
  const samples = { doppler: [], transformers: [] };
  for (const engine of engines) await pages[engine].evaluate((n) => window.measure(n, 4), paragraphs);
  for (let round = 0; round < Number(args.rounds); round += 1) {
    for (const engine of round % 2 ? engines.toReversed() : engines) {
      samples[engine].push(await pages[engine].evaluate((n) => window.measure(n, 48), paragraphs));
    }
  }
  const [doppler, transformers] = engines.map((engine) => samples[engine][0].ids);
  const row = { inputTokens: doppler.length, sameInputIds: JSON.stringify(doppler) === JSON.stringify(transformers), engines: {} };
  for (const engine of engines) {
    const runs = samples[engine].map(({ ids, text, ...rest }) => rest);
    const pick = (key) => median(runs.map((run) => run[key]));
    row.engines[engine] = { median: { firstTokenMs: pick('firstTokenMs'), decodeTokensPerSecond: pick('decodeTokensPerSecond'), totalMs: pick('totalMs') },
      text: samples[engine][0].text, runs };
    console.log(row.inputTokens, 'tokens in', engine, JSON.stringify(row.engines[engine].median), row.sameInputIds);
  }
  workloads.push(row);
}
const result = { measuredAt: new Date().toISOString(), device: os.cpus()[0].model, browser: browser.version(), installed, models,
  dopplerModelSource: args['local-model'] ? 'local folder' : 'Hugging Face, by name', outputTokens: 48, rounds: Number(args.rounds), workloads };
fs.writeFileSync(args.out, `${JSON.stringify(result, null, 2)}\n`);
await browser.close();
server.close();
