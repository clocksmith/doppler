import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';

// The decode kernel for GPUs without subgroups, against the same attention in 64-bit floats on the
// CPU, below, at and past the tiles of 1,024 keys that it reads at a time.
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready || !getKernelCapabilities().hasF16) {
  console.log(`attention-decode-chunked: skipped (${probe.ready ? 'no shader-f16' : probe.reason})`);
  process.exit(0);
}
const device = getDevice();
const errors = [];
device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));

const kernels = await Promise.all(['f16kv', 'f16'].map(async (suffix) => {
  const code = await fs.readFile(new URL(`../../src/gpu/kernels/attention_decode_chunked_${suffix}.wgsl`, import.meta.url), 'utf8');
  const module = device.createShaderModule({ code });
  return { half: suffix === 'f16', pipeline: await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }) };
}));

const LAYOUT = { ring: 1, paged: 2 };
const shapes = [
  { keys: 1 }, { keys: 255 }, { keys: 1024 }, { keys: 1025 }, { keys: 2048 }, { keys: 2049, H: 8, KV: 2 }, { keys: 8192 },
  { keys: 3000, sharp: 40 }, { keys: 3000, sharp: 40, rising: true }, { keys: 2100, softcap: 0.5 }, { keys: 2100, D: 128, H: 8, KV: 8 },
  { keys: 1500, window: 1500, start: 4000, first: 2501, layout: 'ring' },
  { keys: 2600, window: 512 }, { keys: 2560, layout: 'paged', page: 256 }, { keys: 2300, fromBuffer: true },
  // One key far above all before it, at the edges of the tiles, and scores near both ends.
  { keys: 3000, scores: { 0: 200 } }, { keys: 3000, scores: { 1024: 60 } }, { keys: 3000, scores: { 2999: 200 } },
  { keys: 4096, scores: { 5: 12, 1023: 24, 1024: 40, 2047: 90, 2048: 91, 4095: 91.5 } },
  { keys: 4096, scores: { 5: 91.5, 1023: 91, 1024: 90, 2048: 40, 4095: 12 } },
  { keys: 2049, base: -300, scores: { 2048: -299 } }, { keys: 2049, base: 300, scores: { 1024: 301 } },
  // One key far ahead of thousands of equal ones. In a single running sum each small weight rounds the
  // same way, and what is lost grows with the number of keys. The leading key's value is -1, the others'
  // are around 1, so that the loss does not cancel.
  { keys: 2048, ahead: 16.7 }, { keys: 8192, ahead: 16.7 }, { keys: 32768, ahead: 16.7 }, { keys: 32768, ahead: 15.3 },
  // The heads of Qwen 3.5 0.8B, with values up to the largest and down to the smallest 16-bit ones.
  { keys: 2048, H: 8, KV: 2, sharp: 40, most: 65504 }, { keys: 2600, H: 8, KV: 2, sharp: 40, rising: true, most: 65504 },
  { keys: 2600, H: 8, KV: 2, sharp: 40, most: 6e-5 }, { keys: 4096, H: 8, KV: 2, scores: { 2047: 60, 2048: 61 }, most: 65504 },
];
let seed = 7;
const noise = () => { seed = (seed * 48271) % 2147483647; return (seed / 2147483647) * 2 - 1; };
const half = (length, value) => Uint16Array.from({ length }, (_, i) => float32ToFloat16(value(i)));

const report = [];
try {
  for (const shape of shapes) {
    const { keys, H = 4, KV = 1, D = 256, sharp = 1, softcap = 0, window = 0, first = 0, layout = '', page = 0, base = 0, ahead = 0, most = 1 } = shape;
    const start = shape.start ?? keys - 1;
    const scores = ahead ? { 0: ahead } : shape.scores;
    const row = KV * D;
    const pages = page ? Uint32Array.from({ length: Math.ceil(keys / page) }, (_, i, n = Math.ceil(keys / page)) => n - 1 - i) : new Uint32Array(4);
    const place = (key) => {
      const absolute = first + key;
      if (layout === 'ring') return absolute % window;
      return page ? pages[Math.floor(absolute / page)] * page + (absolute % page) : absolute;
    };
    const query = half(H * D, noise);
    // rising: the best key so far keeps moving, so the running softmax has to rescale.
    const k = half(keys * row, (i) => ahead ? 0 : noise() * 0.1 * (shape.rising ? Math.floor(i / row) / keys : 1));
    const v = half(keys * row, (i) => ahead ? (i < row ? -1 : 1 + noise()) : noise() * most);
    if (scores) {
      // A key along the query has the score that is asked for.
      const q = Float32Array.from(query, float16ToFloat32);
      for (let key = 0; key < keys; key += 1) {
        const score = scores[key] ?? base;
        if (!score) continue;
        for (let source = 0; source < KV; source += 1) {
          const along = q.subarray(source * (H / KV) * D, source * (H / KV) * D + D);
          const length = along.reduce((sum, value) => sum + value * value, 0);
          along.forEach((value, d) => { k[place(key) * row + source * D + d] = float32ToFloat16((value * score * 16) / (sharp * length)); });
        }
      }
    }
    const owned = [];
    const upload = (data, usage = GPUBufferUsage.STORAGE) => {
      const buffer = device.createBuffer({ size: Math.max(16, Math.ceil(data.byteLength / 4) * 4), usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      device.queue.writeBuffer(buffer, 0, data);
      owned.push(buffer);
      return buffer;
    };
    try {
      const uniforms = new DataView(new ArrayBuffer(64));
      [H, KV, D, shape.fromBuffer ? 1 : keys, 1, 0, 1, start, 0, window, shape.fromBuffer ? 1 : 0, first, page, LAYOUT[layout] ?? 0]
        .forEach((value, i) => uniforms.setUint32(i * 4, value, true));
      uniforms.setFloat32(20, sharp / 16, true);
      uniforms.setFloat32(32, softcap, true);
      const shared = [upload(k), upload(v)];
      const [length, table] = [upload(new Uint32Array([keys, 0, 0, 0])), upload(pages)];
      const block = upload(uniforms.buffer, GPUBufferUsage.UNIFORM);

      const wanted = new Float64Array(H * D);
      let highest = 0;
      for (let head = 0; head < H; head += 1) {
        const source = Math.floor(head / (H / KV)) * D;
        const all = Array.from({ length: keys }, (_, key) => {
          const absolute = first + key;
          if (absolute > start || (window && start >= window && absolute < start - window + 1)) return -Infinity;
          let dot = 0;
          for (let d = 0; d < D; d += 1) dot += float16ToFloat32(query[head * D + d]) * float16ToFloat32(k[place(key) * row + source + d]);
          const score = dot * Math.fround(sharp / 16);
          return softcap ? Math.tanh(score / softcap) * softcap : score;
        });
        const largest = all.reduce((a, b) => Math.max(a, b), -Infinity);
        highest = Math.max(highest, Math.abs(largest));
        const weights = all.map((score) => Math.exp(score - largest));
        const sum = weights.reduce((a, b) => a + b, 0);
        for (let key = 0; key < keys; key += 1) {
          if (!weights[key]) continue;
          for (let d = 0; d < D; d += 1) wanted[head * D + d] += (weights[key] / sum) * float16ToFloat32(v[place(key) * row + source + d]);
        }
      }

      for (const { half: halfQuery, pipeline } of kernels) {
        const q = upload(halfQuery ? query : Float32Array.from(query, float16ToFloat32));
        const out = upload(new Uint8Array(H * D * (halfQuery ? 2 : 4)));
        const read = device.createBuffer({ size: out.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        owned.push(read);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
          entries: [block, q, ...shared, out, length, table].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
        pass.dispatchWorkgroups(H);
        pass.end();
        encoder.copyBufferToBuffer(out, 0, read, 0, out.size);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const bytes = read.getMappedRange().slice(0);
        const got = halfQuery ? Float32Array.from(new Uint16Array(bytes), float16ToFloat32) : new Float32Array(bytes);
        let [distance, scale] = [0, 0];
        wanted.forEach((value, i) => { distance = Math.max(distance, Math.abs(value - got[i])); scale = Math.max(scale, Math.abs(value)); });
        // A 32-bit result collects the rounding of the sums, and a large score is itself rounded
        // before it becomes a weight. Equal small weights round the same way within one tile of 1,024.
        // A 16-bit result may also be off by one unit in its last place: some drivers cut it off.
        const unit = 2 ** (Math.max(Math.floor(Math.log2(scale)), -14) - 10);
        const limit = (2e-6 + highest * 1e-6 + (ahead ? Math.min(keys, 1024) * 2 ** -24 : 0)) * most + (halfQuery ? unit : 0);
        report.push({ ...shape, half: halfQuery, distance, scale });
        assert.ok(distance <= limit, `${JSON.stringify(shape)} ${halfQuery ? 'f16' : 'f16kv'}: ${distance} of ${scale}`);
      }
    } finally {
      for (const buffer of owned) buffer.destroy();
    }
  }
  await device.queue.onSubmittedWorkDone();
  assert.deepEqual(errors, []);
  for (const row of report) console.log(JSON.stringify(row));
  console.log(`attention-decode-chunked: ok (${report.length} cases)`);
} finally {
  destroyDevice();
}
