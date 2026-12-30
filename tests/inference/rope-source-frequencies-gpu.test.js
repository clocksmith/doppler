import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createShaderSourceScope, runWithShaderSourceScope } from '../../src/gpu/kernels/shader-source-scope.js';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { destroyDevice } from '../../src/gpu/device.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { runRoPEPrecompute } from '../../src/gpu/kernels/rope-precompute.js';
import { readBuffer, releaseBuffer } from '../../src/memory/buffer-pool.js';

const FREQUENCY_TOLERANCE = 0.00001;
// Pre-refined legacy fixture calls WGSL built-in cos/sin; WGSL's 2^-11 bound covers
// only [-pi, pi] and gives no bound at angles up to 110 rad. 1e-4 is our own limit,
// about 3x the largest error measured (3.35e-5 on Intel Arc 140V, D3D12 32.0.101.8331).
const LEGACY_FREQUENCY_TOLERANCE = 0.0001;
const SEQUENCE_LENGTH = 111;
const source = [1, 0.464111328125, 0.2154541015625, 0.0999755859375,
  0.046417236328125, 0.02154541015625, 0.01000213623046875, 0.004642486572265625,
  0.002155303955078125, 0.0010004043579101562, 0.0004642009735107422, 0.00021541118621826172];
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  console.log(`rope-source-frequencies-gpu.test: skipped (${probe.reason})`);
} else {
  try {
    const legacySource = await readFile(new URL('../fixtures/rope-precompute-before-source-frequencies.wgsl', import.meta.url), 'utf8');
    const legacyScope = createShaderSourceScope(new Map([['rope_precompute.wgsl', legacySource]]));
    for (const { label, inverseFrequencies, scope, tolerance } of [
      { label: 'generated', inverseFrequencies: null, scope: null, tolerance: FREQUENCY_TOLERANCE },
      { label: 'source', inverseFrequencies: source, scope: null, tolerance: FREQUENCY_TOLERANCE },
      { label: 'legacy', inverseFrequencies: null, scope: legacyScope, tolerance: LEGACY_FREQUENCY_TOLERANCE },
    ]) {
      const options = { theta: 10000, rotaryDim: 24, frequencyBaseDim: 24,
        maxSeqLen: SEQUENCE_LENGTH, ropeScale: 1, scalingType: null, scaling: null, inverseFrequencies };
      const tables = await runWithShaderSourceScope(scope, () => runRoPEPrecompute(options));
      try {
        for (const name of ['cos', 'sin']) {
          const values = new Float32Array(await readBuffer(tables[name], SEQUENCE_LENGTH * source.length * 4));
          for (let index = 0; index < values.length; index++) {
            const dimension = index % source.length;
            const position = Math.floor(index / source.length);
            const frequency = inverseFrequencies?.[dimension] ?? 1 / 10000 ** (2 * dimension / 24);
            const expected = Math[name](Math.fround(position * frequency));
            assert(Math.abs(values[index] - expected) < tolerance,
              `${name}/${label}/${position}/${dimension}: ${values[index]} != ${expected}`);
          }
        }
      } finally { releaseBuffer(tables.cos); releaseBuffer(tables.sin); }
    }
    console.log('rope-source-frequencies-gpu.test: ok (generated, source-preserved and legacy signed shader frequencies)');
  } finally { destroyDevice(); releaseNodeWebGPU(); }
}
