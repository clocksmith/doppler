import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { writeTinyWindowedModel } from '../helpers/tiny-windowed-model.js';
import { KERNEL_REF_CONTENT_DIGESTS } from '../../src/config/kernels/kernel-ref-digests.js';
import { destroyDevice, getKernelCapabilities } from '../../src/gpu/device.js';

// Gemma 4 E2B's file asks for flash prefill and its graph names no kernel for it: it answered in a
// plain load and failed at the first question with any runtimeConfig. Needs no model from outside.
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready || !getKernelCapabilities().hasF16) {
  console.log(`flash-prefill-load: skipped (${probe.ready ? 'no shader-f16' : probe.reason})`);
  process.exit(0);
}
const { load } = await import('../../src/index.js');
const ids = Array.from({ length: 40 }, (_, i) => 3 + ((i * 17 + (i >> 2)) % 60));
const furthest = (a, b) => a.reduce((max, value, i) => Math.max(max, Math.abs(value - b[i])), 0);

async function writeModel(namesKernel) {
  const files = await writeTinyWindowedModel({ slidingWindow: 128 });
  const file = path.join(files.directory, 'manifest.json');
  const manifest = JSON.parse(await fs.readFile(file, 'utf8'));
  manifest.inference.session.useFlashPrefillAttention = true;
  if (namesKernel) {
    const kernel = 'attention_prefill_flash_head256_f16kv.wgsl';
    Object.assign(manifest.inference.execution.kernels.attn_head256, {
      kernel, digest: `sha256:${KERNEL_REF_CONTENT_DIGESTS[`${kernel}#main`]}`,
    });
  }
  await fs.writeFile(file, JSON.stringify(manifest));
  return files;
}

async function logitsOf(files, options) {
  const model = await load({ url: pathToFileURL(files.directory).href }, { cache: false, ...options });
  try {
    const result = await model.advanced.prefillWithLogits('', { inputIds: ids, useChatTemplate: false });
    result.cache?.destroy?.();
    return Float32Array.from(result.logits);
  } finally {
    await model.unload();
  }
}

const asked = { runtimeConfig: { inference: { session: { useFlashPrefillAttention: true } } } };
const [without, withKernel] = [await writeModel(false), await writeModel(true)];
try {
  const plain = await logitsOf(without, {});
  assert.ok(plain.every(Number.isFinite));
  assert.deepEqual(await logitsOf(without, { runtimeConfig: {} }), plain);
  // Refused by the load itself: no question is asked here.
  await assert.rejects(load({ url: pathToFileURL(without.directory).href }, { cache: false, ...asked }), /flash prefill kernel for 0 of its 5/);
  for (const options of [{ runtimeConfig: {} }, asked]) {
    // The shader's executor refuses a true setting on any other shader, so this ran flash prefill.
    const flash = await logitsOf(withKernel, options);
    const distance = furthest(flash, plain);
    assert.ok(distance > 0 && distance < 1e-2, `flash prefill and the ordinary shader differ by ${distance}`);
  }
  console.log('flash-prefill-load: ok');
} finally {
  await without.remove();
  await withKernel.remove();
  destroyDevice();
}
