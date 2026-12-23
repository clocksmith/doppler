// The packed word lookup must give the values the reference Q4_K decoder gives.
import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { destroyDevice, getDevice } from '../../src/gpu/device.js';
import { resolveGatherPipeline, runGather } from '../../src/gpu/kernels/gather.js';
import { acquireBuffer, readBuffer, releaseBuffer, uploadData } from '../../src/memory/buffer-pool.js';
import { dequantizeQ4KM } from '../../src/formats/q4k-dequant.js';
import { float16ToFloat32 } from '../../src/formats/float16.js';

const options = { embeddingDtype: 'q4k', outputDtype: 'f32', hiddenSize: 512, inputHiddenSize: 512, hiddenOffset: 0 };
assert.equal(resolveGatherPipeline(options).variant, 'q4k_vec4');
assert.throws(() => resolveGatherPipeline({ ...options, outputDtype: 'f16' }), /outputDtype=f32/);
assert.throws(() => resolveGatherPipeline({ ...options, inputHiddenSize: 1024 }), /whole rows/);

const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!process.argv.includes('--require-gpu'), probe.reason);
  console.log(`gather-q4k: GPU part skipped (${probe.reason})`);
} else {
  const errors = [], rows = 37, columns = 512, blocks = rows * columns / 256;
  getDevice().addEventListener('uncapturederror', (event) => errors.push(event.error.message));
  // Every header and value byte is arbitrary, so all 6-bit scales, mins and 4-bit values occur.
  let state = 7;
  const table = Uint8Array.from({ length: blocks * 144 }, () => (state = (state * 1103515245 + 12345) >>> 0) >>> 16);
  const header = new DataView(table.buffer);
  for (let block = 0; block < blocks; block++) {
    header.setUint16(block * 144, 0x1400 + block * 13, true);
    header.setUint16(block * 144 + 2, 0x1800 + block * 7, true);
    assert(Number.isFinite(float16ToFloat32(header.getUint16(block * 144, true))));
  }
  const expected = dequantizeQ4KM(table, blocks, [rows, columns]);
  const tokens = [36, 0, 5, 5, 99, 17], weights = acquireBuffer(table.byteLength), ids = acquireBuffer(256);
  uploadData(weights, table);
  uploadData(ids, Uint32Array.of(3, 3, ...tokens));
  try {
    const result = await runGather(ids, weights, tokens.length, columns, rows, { embeddingDtype: 'q4k', outputDtype: 'f32', indexOffset: 2 });
    const got = new Float32Array(await readBuffer(result.buffer, tokens.length * columns * 4));
    releaseBuffer(result.buffer);
    let worst = 0;
    tokens.forEach((token, row) => {
      for (let column = 0; column < columns; column++) {
        const want = token < rows ? expected[token * columns + column] : 0;
        worst = Math.max(worst, Math.abs(got[row * columns + column] - want));
      }
    });
    const largest = expected.reduce((most, value) => Math.max(most, Math.abs(value)), 0);
    assert(worst <= largest * 2 ** -22, `worst difference ${worst} against values up to ${largest}`);
    await assert.rejects(runGather(ids, weights, 1, 260, rows, { embeddingDtype: 'q4k', outputDtype: 'f32' }), /256-value blocks/);
    assert.deepEqual(errors, []);
    console.log(`gather-q4k: ok, worst difference ${worst.toExponential(1)}`);
  } finally {
    releaseBuffer(weights);
    releaseBuffer(ids);
    destroyDevice();
  }
}
