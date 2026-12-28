import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { destroyDevice, getDevice } from '../../src/gpu/device.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { runAttention } from '../../src/gpu/kernels/attention.js';
import { createKernelRegistry, enterKernelRegistry, getDefaultKernelRegistry } from '../../src/gpu/kernels/kernel-configs.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { f32ToF16Array, f16ToF32Bits } from '../../src/inference/kv-cache/types.js';

const rootDir = join(dirname(fileURLToPath(import.meta.url)), '../..');
const registry = JSON.parse(readFileSync(join(rootDir, 'src/config/kernels/registry.json'), 'utf8'));
const head512 = registry.operations.attention.variants.prefill_head512_f16kv;

assert.equal(head512.variantMetadata.queryBlockSize, 16);
assert.match(
  readFileSync(join(rootDir, 'src/gpu/kernels/attention_head512_f16kv.wgsl'), 'utf8'),
  /const BLOCK_SIZE:\s*u32\s*=\s*16u;/
);

const gpu = await probeNodeGPU();
if (!gpu.ready) {
  console.log(`attention-head512-workgroups.test: skipped (${gpu.reason})`);
  process.exit(0);
}

// 19 values of at most 0.2, added in 32 bits, are off by about 2.5e-7 if every rounding goes the same way.
// 8e-9 was seen on an Apple GPU, the only one measured.
const MAX_ABS_ERROR = 1e-6;
const seqLen = 19;
const kvLen = 19;
const numHeads = 32;
const numKVHeads = 4;
const headDim = 512;
const qValues = new Float32Array(seqLen * numHeads * headDim);
const kValues = new Float32Array(kvLen * numKVHeads * headDim);
const vValues = new Float32Array(kvLen * numKVHeads * headDim);

for (let pos = 0; pos < kvLen; pos += 1) {
  for (let kvHead = 0; kvHead < numKVHeads; kvHead += 1) {
    for (let dim = 0; dim < headDim; dim += 1) {
      vValues[(pos * numKVHeads + kvHead) * headDim + dim] = (pos + 1) * 0.01 + kvHead * 0.001 + dim * 0.000001;
    }
  }
}

const vF16 = f32ToF16Array(vValues);
const kF16 = f32ToF16Array(kValues);
const device = getDevice();

assert.ok(device, 'WebGPU device should be initialized by probeNodeGPU');

function makeBuffer(data, label) {
  const buffer = device.createBuffer({
    label,
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

// Queries and keys are zero, so each token's answer is the plain average of the values up to it. That shows
// that every block of queries, head and value is reached; attention-reference-gpu.test.js checks the scores.
const expected = new Float64Array(seqLen * numHeads * headDim);
for (let head = 0; head < numHeads; head += 1) {
  const kvHead = Math.floor(head / (numHeads / numKVHeads));
  for (let dim = 0; dim < headDim; dim += 1) {
    let sum = 0;
    for (let token = 0; token < seqLen; token += 1) {
      sum += f16ToF32Bits(vF16[(token * numKVHeads + kvHead) * headDim + dim]);
      expected[(token * numHeads + head) * headDim + dim] = sum / (token + 1);
    }
  }
}

const qBuffer = makeBuffer(qValues, 'attention_head512_q');
const kBuffer = makeBuffer(kF16, 'attention_head512_k');
const vBuffer = makeBuffer(vF16, 'attention_head512_v');
const outputBuffer = makeBuffer(new Float32Array(seqLen * numHeads * headDim), 'attention_head512_output');

try {
  const kernelPath = {
    id: 'attention-head512-workgroups-test',
    name: 'attention-head512-workgroups-test',
    activationDtype: 'f32',
    prefill: {
      steps: [
        { op: 'attention', kernel: 'attention_head512_f16kv.wgsl', entry: 'main' },
      ],
    },
    decode: { steps: [] },
  };
  const attentionArgs = [
    createTensor(qBuffer, 'f32', [seqLen, numHeads, headDim], 'attention_head512_q'),
    createTensor(kBuffer, 'f16', [kvLen, numKVHeads * headDim], 'attention_head512_k'),
    createTensor(vBuffer, 'f16', [kvLen, numKVHeads * headDim], 'attention_head512_v'),
    null, numHeads, headDim,
    {
      seqLen,
      kvLen,
      numKVHeads,
      causal: true,
      scale: 1,
      layerIdx: 5,
      kernelPath,
      outputBuffer,
    },
  ];
  const output = await runAttention(...attentionArgs);
  const actual = new Float32Array(await readBuffer(output.buffer, seqLen * numHeads * headDim * 4));
  let worst = 0;
  for (let i = 0; i < expected.length; i += 1) {
    const error = Math.abs(actual[i] - expected[i]);
    if (!(error <= worst)) worst = error;
    assert.ok(error <= MAX_ABS_ERROR,
      `token ${Math.floor(i / headDim / numHeads)} head ${Math.floor(i / headDim) % numHeads} dim ${i % headDim}: ` +
      `got ${actual[i]}, expected ${expected[i]}`);
  }
  console.log(`attention-head512-workgroups: ${expected.length} values, largest error ${worst.toExponential(2)}, limit ${MAX_ABS_ERROR}`);
  const defaultValidator = getDefaultKernelRegistry().getKernelValidator('attention', 'prefill');
  assert.throws(() => defaultValidator({
    operation: 'attention', variant: 'prefill', bindings: [], workgroups: 1,
    constants: null, extraBindings: null,
    uniforms: { seqLen: device.limits.maxComputeWorkgroupsPerDimension + 1, numHeads: 1, headDim: 64 },
  }), /Attention parameters exceed device limits/);
  let validations = 0;
  const scopedRegistry = createKernelRegistry({ validators: { attention: { prefill_head512_f16kv: {
    id: 'test.attention.head512/v1', validate: ({ uniforms }) => {
      validations++;
      assert.equal(uniforms.seqLen, seqLen);
      assert.equal(uniforms.headDim, headDim);
      throw new Error('scoped attention rejected');
    },
  } } } });
  const restore = enterKernelRegistry(scopedRegistry);
  try { await assert.rejects(runAttention(...attentionArgs), /scoped attention rejected/); }
  finally { restore(); }
  assert.equal(validations, 1);
  assert.deepEqual(new Float32Array(await readBuffer(outputBuffer, actual.byteLength)), actual);
} finally {
  qBuffer.destroy();
  kBuffer.destroy();
  vBuffer.destroy();
  outputBuffer.destroy();
  destroyDevice();
}

console.log('attention-head512-workgroups.test: ok');
