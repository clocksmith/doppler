// Records the answer the page opens with: one run of the default model, saved
// as the recorded answer (demo/data/sample-inspection.js) and, separately, what
// happened inside the model (demo/assets/activity-example.json.gz).
//
// The activity budget goes to what the page draws, attention first, so every
// word of the answer has its look-back data. Needs a GPU; the first run
// downloads the model into .build/chromium-profile.
//
//   node scripts/record-example.js [--write]
//
// Without --write it records and reports, and changes nothing.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync, gzipSync } from 'node:zlib';
import { chromium } from 'playwright';
import { decodeRecording } from '../../demo/ui/activation-grid/recording-codec.js';
import { attentionShares } from '../public/views/witness-data.js';
import { FIRST_MODEL as MODEL } from '../public/runtimes.js';
import { startServer } from './dev.js';
import { writePreview } from './example-preview.js';

const PROMPT = 'Explain why the sky is blue in one sentence.';
const MB = 2 ** 20;
// The kinds the page's views read. Feed-forward inputs and recurrent state are
// large, so they get a share each and stop early; attention is never crowded out.
const CAPTURE = {
  roles: ['attention-query', 'kv-key', 'kv-value', 'ffn-down-input', 'recurrent-memory', 'convolution-history'],
  roleMaxBytes: { 'ffn-down-input': 8 * MB, 'recurrent-memory': 3 * MB, 'convolution-history': 3 * MB },
};

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const demo = path.resolve(root, '../demo');
const gpuArgs = process.platform === 'darwin' ? ['--enable-unsafe-webgpu', '--use-angle=metal'] : ['--enable-unsafe-webgpu', '--enable-features=Vulkan'];
const local = await startServer();
const context = await chromium.launchPersistentContext(path.join(root, '.build', 'chromium-profile'), { headless: true, args: gpuArgs });
let receipt, recording;
try {
  const page = context.pages()[0] ?? await context.newPage();
  await page.goto(local.url, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => globalThis.__DOPPLER_WORKSPACE__?.runtime, null, { timeout: 120_000 });
  page.setDefaultTimeout(0);
  const result = await page.evaluate(async ({ prompt, model, capture }) => {
    const { encodeRecording } = await import('/doppler/demo/ui/activation-grid/recording-codec.js');
    const handle = await globalThis.__DOPPLER_WORKSPACE__.runtime.dr.load(model, { cache: 'opfs' });
    const { activationTrace, ...answer } = await handle.inspect.generate(prompt, {
      policyId: 'demo/model-activity', capture, topKSize: 8,
      generation: { temperature: 0, topK: 1, topP: 1, repetitionPenalty: 1, presencePenalty: 0, maxTokens: 256, useChatTemplate: true },
    });
    await handle.unload?.();
    const { fingerprint, inputTokenIds, generatedTokenIds, outputText } = answer;
    return JSON.stringify({ receipt: { ...answer, prompt }, recording: encodeRecording({ prompt, fingerprint, inputTokenIds, generatedTokenIds, outputText, trace: activationTrace }) });
  }, { prompt: PROMPT, model: MODEL, capture: CAPTURE });
  ({ receipt, recording } = JSON.parse(result));
} finally {
  await context.close();
  local.server.close();
}

console.log(`answer (${receipt.generatedTokenIds.length} tokens): ${receipt.outputText}`);
const decoded = Buffer.from(JSON.stringify(recording));
const compressed = gzipSync(decoded, { level: 9 });
const { trace } = decodeRecording(JSON.parse(gunzipSync(compressed).toString('utf8')));
for (const [role, seen] of Object.entries(trace.activity.coverage)) console.log(`  ${role}: ${seen.captured} captured, ${(seen.capturedBytes / MB).toFixed(1)} MiB, ${seen.dropped} over budget`);
const prompt = receipt.inputTokenIds.length;
// The last token ends the answer; the model never reads it back.
const words = receipt.generatedTokenIds.slice(0, -1).map((_, i) => attentionShares(trace.activity, prompt + i)?.layers ?? 0);
console.log(`look-back layers per word: ${words.join(' ')}`);
console.log(`activity: ${(compressed.length / 1e6).toFixed(1)} MB compressed, ${(decoded.length / 1e6).toFixed(1)} MB expanded`);
assert.ok(words.every((layers) => layers === words[0] && layers > 0), 'Every word has look-back data from the same layers');

if (process.argv.includes('--write')) {
  const today = new Date().toISOString().slice(0, 10);
  const receiptSha256 = createHash('sha256').update(JSON.stringify(receipt)).digest('hex');
  receipt.recording = { recordedAt: today, publishedAt: today, receiptSha256, modelId: MODEL };
  const packed = gzipSync(Buffer.from(JSON.stringify(receipt)), { level: 9 }).toString('base64');
  const file = path.join(demo, 'data/sample-inspection.js');
  const before = await fs.readFile(file, 'utf8');
  const after = before.replace(/atob\('[^']+'\)/, () => `atob('${packed}')`);
  assert.notEqual(after, before, 'The recorded answer is replaced');
  await fs.writeFile(file, after);
  await fs.writeFile(path.join(demo, 'assets/activity-example.json.gz'), compressed);
  await fs.writeFile(path.join(demo, 'assets/activity-example.json'), `${JSON.stringify({
    schema: 'doppler.activity-example/v1', sha256: createHash('sha256').update(compressed).digest('hex'),
    compressedBytes: compressed.length, decodedBytes: decoded.length, model: trace.identity, prompt: PROMPT, outputText: receipt.outputText,
  }, null, 2)}\n`);
  await writePreview();
  console.log('written: demo/data/sample-inspection.js, demo/assets/activity-example.json and .json.gz, public/example-preview.js');
}
