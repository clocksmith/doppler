import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { KERNEL_CONFIGS } from '../../src/gpu/kernels/kernel-configs.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';

// Every attention kernel with the common seven bindings, against the same attention in 64-bit floats
// on the CPU, by number of keys. A sum in 16 bits passes at 256 keys and fails at the lengths above.
//   node tests/gpu/attention-reference-gpu.test.js [variant ...]
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  console.log(`attention-reference: skipped (${probe.reason})`);
  process.exit(0);
}
const device = getDevice();
const errors = [];
device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));
const capabilities = getKernelCapabilities();
const available = { 'shader-f16': capabilities.hasF16, subgroups: capabilities.hasSubgroups };
const chosen = process.argv.slice(2);

const BINDINGS = [/@binding\(1\).*?Q: array<(?:vec\d<)?(f16|f32)/, /@binding\(2\).*?K(?:_cache)?: array<(?:vec\d<)?(f16|f32)/, /@binding\(4\).*?output: array<(?:vec\d<)?(f16|f32)/];
const LENGTHS = [256, 1000, 4000, 8192];
// `sharp`: scores up to about 20, as in real models; in 16 bits these are off by up to 1/128.
// `ahead`: the first key leads all the others, which are equal, by this much. Its value is -1 and
// theirs are around 1, so that what a sum loses does not cancel.
// `first`: the cache holds the keys from this position on. In a `ring` of `keys` rows a key stands at
// its position modulo the length. With `pages` the cache is cut into pages of so many rows, stored in
// reverse order; the paged kernels read nothing else, and a cache is never a ring and paged at once.
// `window`: a query sees that many keys. The rows that no query sees hold `unseen`. Where that is infinite, a
// kernel has to leave them out: with the weight 0 the answer is no number, because 0 times infinity is none.
// `broken`: one key that half of the queries see is infinite. Their answer has to be no number, because a broken
// score that ends as a plain value goes unnoticed. With 'value' the key is sound and its value infinite, and its
// score lies 200 below the others, so that its weight is 0 in 32 bits.
// 0.2.18 left such a key out in prefill_head512_f16 and gave no number in prefill_small_f16; now neither gives one.
const CASES = [...LENGTHS.flatMap((keys) => [{ keys }, { keys, sharp: 16 }, { keys, ahead: 8 }]),
  { keys: 1000, ahead: 8, first: 300 }, { keys: 1000, ahead: 8, first: 300, ring: true }, { keys: 1000, ahead: 8, first: 300, pages: 64 },
  { keys: 1000, window: 290, unseen: 50 }, { keys: 1000, window: 290, unseen: Infinity }, { keys: 1000, broken: 'key' }, { keys: 1000, ahead: 8, broken: 'value' }];
// What some kernels still get wrong with values that are not finite, as an Apple GPU ran them. WGSL lets a GPU
// assume that there are none. A kernel that is put right has to leave its list.
// These give an unseen row the weight 0, so an infinite one spoils their answer. No finite value does it.
const WEIGHTS_UNSEEN_ROWS = /^decode_(online|paged|subgroup)|^prefill_query_tile/;
// These answer with a plain 0 where a key that the query sees is infinite.
const HIDES_BROKEN_KEY = /^decode_(lanes64|chunked)_|^prefill_(lanes\d+|query_tile(16)?)_/;
// The first five leave out a key whose weight is 0, and so an infinite value of it. The last two let it spoil
// the answers of queries that do not see it.
const LOSES_WEIGHT_0 = /^prefill_(small|head\d+|partitioned_head256)_f16kv$|^prefill_query_tile16_/;
const knownWrong = (variant, { unseen, broken }) => (unseen === Infinity && WEIGHTS_UNSEEN_ROWS.test(variant))
  || (broken === 'key' && HIDES_BROKEN_KEY.test(variant)) || (broken === 'value' && LOSES_WEIGHT_0.test(variant));
const KV = 1;
const H = 2;

let seed;
const noise = () => { seed = (seed * 48271) % 2147483647; return (seed / 2147483647) * 2 - 1; };
const half = (length, value) => Uint16Array.from({ length }, (_, i) => float32ToFloat16(value(i)));
const full = (values) => Float32Array.from(values, float16ToFloat32);

function attention({ query, k, v, D, queries, keys, scale, start, first, window }) {
  const wanted = new Float64Array(queries * H * D);
  const scores = new Float64Array(keys);
  for (let row = 0; row < queries * H; row += 1) {
    const position = start + Math.floor(row / H);
    const visible = Math.min(keys, position - first + 1);
    const oldest = window ? Math.max(0, position - window + 1 - first) : 0;
    let largest = -Infinity;
    for (let key = oldest; key < visible; key += 1) {
      let dot = 0;
      for (let d = 0; d < D; d += 1) dot += query[row * D + d] * k[key * D + d];
      scores[key] = dot * scale;
      largest = Math.max(largest, scores[key]);
    }
    let sum = 0;
    for (let key = oldest; key < visible; key += 1) {
      const weight = Math.exp(scores[key] - largest);
      sum += weight;
      for (let d = 0; d < D; d += 1) wanted[row * D + d] += weight * v[key * D + d];
    }
    for (let d = 0; d < D; d += 1) wanted[row * D + d] /= sum;
  }
  return wanted;
}

const inputs = new Map();
function makeInputs(D, queries, { keys, sharp = 1, ahead = 0, first = 0, ring = false, pages = 0, window: narrow = 0, unseen = 0, broken = false }) {
  const id = [D, queries, keys, sharp, ahead, first, ring, pages, narrow, unseen, broken].join();
  if (!inputs.has(id)) {
    seed = 7;
    const query = half(queries * H * D, ahead ? () => 1 : noise);
    // The score of the leading key is `ahead`: D products of 1 and ahead / sqrt(D).
    const k = half(keys * D, (i) => ahead ? (i < D ? ahead / Math.sqrt(D) : 0) : noise() * sharp);
    const v = half(keys * D, (i) => ahead ? (i < D ? -1 : 1 + noise() / 4) : noise());
    const start = first + keys - queries;
    const window = ring ? keys : narrow;
    if (narrow) for (const values of [k, v]) values.fill(float32ToFloat16(unseen), 0, (start - narrow + 1) * D);
    const at = [(start + Math.floor(queries / 2)) * D, (start + Math.floor(queries / 2) + 1) * D];
    if (broken) (broken === 'key' ? k : v).fill(float32ToFloat16(Infinity), ...at);
    if (broken === 'value') k.fill(float32ToFloat16(-200 / Math.sqrt(D)), ...at);
    const scale = Math.fround(1 / Math.sqrt(D));
    const [wideQuery, wideK, wideV] = [query, k, v].map(full);
    const wanted = attention({ query: wideQuery, k: wideK, v: wideV, D, queries, keys, scale, start, first, window });
    // The rows as the cache holds them.
    const table = Uint32Array.from({ length: pages ? Math.ceil((first + keys) / pages) : 4 }, (_, i) => pages ? Math.ceil((first + keys) / pages) - 1 - i : 0);
    const rowOf = (position) => {
      if (ring) return position % keys;
      return pages ? table[Math.floor(position / pages)] * pages + (position % pages) : position;
    };
    const place = (values) => {
      if (!first) return values;
      const placed = new values.constructor((ring ? keys : pages ? table.length * pages : first + keys) * D);
      for (let key = 0; key < keys; key += 1) placed.set(values.subarray(key * D, (key + 1) * D), rowOf(first + key) * D);
      return placed;
    };
    inputs.set(id, { half: [query, place(k), place(v)], full: [wideQuery, place(wideK), place(wideV)], start, scale, wanted, first, window, table });
  }
  return inputs.get(id);
}

async function run(config, wide, D, queries, shape) {
  const { half: narrow, full: broad, start, scale, wanted, first, window, table } = makeInputs(D, queries, shape);
  const owned = [];
  const upload = (data, usage = GPUBufferUsage.STORAGE) => {
    const buffer = device.createBuffer({ size: Math.max(16, Math.ceil(data.byteLength / 4) * 4), usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(buffer, 0, data);
    owned.push(buffer);
    return buffer;
  };
  try {
    const uniforms = new DataView(new ArrayBuffer(80));
    [H, KV, D, shape.keys, queries, 0, 1, start, 0, window, 0, first, shape.pages ?? 0, shape.pages ? 2 : shape.ring ? 1 : 0].forEach((value, i) => uniforms.setUint32(i * 4, value, true));
    uniforms.setFloat32(20, scale, true);
    const out = upload(new Uint8Array(queries * H * D * (wide.output ? 4 : 2)));
    const buffers = [upload(uniforms.buffer, GPUBufferUsage.UNIFORM), upload((wide.query ? broad : narrow)[0]),
      upload((wide.cache ? broad : narrow)[1]), upload((wide.cache ? broad : narrow)[2]), out,
      upload(new Uint32Array([shape.keys, 0, 0, 0])), upload(table)];
    const read = device.createBuffer({ size: out.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    owned.push(read);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(config.pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: config.layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) }));
    pass.dispatchWorkgroups(H * Math.ceil(queries / config.block));
    pass.end();
    encoder.copyBufferToBuffer(out, 0, read, 0, out.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const bytes = read.getMappedRange().slice(0);
    const got = wide.output ? new Float32Array(bytes) : full(new Uint16Array(bytes));
    let [distance, largest] = [0, 0];
    wanted.forEach((value, i) => {
      if (!Number.isFinite(value)) {
        if (Number.isFinite(got[i])) distance = Infinity;
        return;
      }
      distance = Math.max(distance, Number.isFinite(got[i]) ? Math.abs(value - got[i]) : Infinity);
      largest = Math.max(largest, Math.abs(value));
    });
    return distance / (largest || 1);
  } finally {
    for (const buffer of owned) buffer.destroy();
  }
}

const layout = device.createBindGroupLayout({ entries: Array.from({ length: 7 }, (_, binding) => ({
  binding, visibility: GPUShaderStage.COMPUTE,
  buffer: { type: binding === 0 ? 'uniform' : binding === 4 ? 'storage' : 'read-only-storage' },
})) });
const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });

const failures = [];
const skipped = [];
const seen = new Set();
let tested = 0;
try {
  for (const [variant, config] of Object.entries(KERNEL_CONFIGS.attention)) {
    if (chosen.length && !chosen.includes(variant)) continue;
    const { shaderFile, entryPoint, requires = [], wgslOverrides = {}, variantMetadata: metadata } = config;
    const code = await fs.readFile(new URL(`../../src/gpu/kernels/${shaderFile}`, import.meta.url), 'utf8');
    const [query, cache, output] = BINDINGS.map((pattern) => code.match(pattern)?.[1]);
    const same = JSON.stringify([shaderFile, entryPoint, wgslOverrides]);
    if (seen.has(same)) continue;
    seen.add(same);
    // Kernels that split their work over two passes or take other buffers do not fit this test. The split decode
    // pair has attention-decode-splitk-gpu.test.js, the split query pair attention-query-splitk-gpu.test.js, the
    // flash pair tests/inference/attention-flash-prefill-gpu-regression.test.js. The kernel with the output gate
    // and the two paired ones are not compared with exact attention anywhere.
    if (!query || !cache || !output || /@binding\((7|8)\)/.test(code) || !/@binding\(6\)/.test(code)) { skipped.push(`${variant} (other buffers)`); continue; }
    const missing = requires.filter((feature) => !available[feature]);
    if (missing.length) { skipped.push(`${variant} (no ${missing.join(', ')})`); continue; }
    if (metadata?.exactSubgroupSize && capabilities.subgroupMinSize !== undefined
      && !(capabilities.subgroupMinSize <= metadata.exactSubgroupSize && metadata.exactSubgroupSize <= capabilities.subgroupMaxSize)) {
      skipped.push(`${variant} (no subgroups of ${metadata.exactSubgroupSize})`);
      continue;
    }
    const module = device.createShaderModule({ code });
    const pipeline = await device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint, constants: wgslOverrides } });
    const most = Number(/^const MAX_HEAD_DIM: u32 = (\d+)u/m.exec(code)?.[1] ?? 256);
    const D = metadata?.exactHeadDim ?? Math.min(256, most, metadata?.maxHeadDim ?? 256);
    const block = metadata?.queryBlockSize ?? Number(/^const BLOCK_SIZE: u32 = (\d+)u/m.exec(code)?.[1] ?? 1);
    const queries = variant.startsWith('decode') ? 1 : 16;
    const wide = { query: query === 'f32', cache: cache === 'f32', output: output === 'f32' };
    // An output in 16 bits is off by up to 2^-11 of itself, 2^-10 where a driver cuts it off. One running
    // sum in 32 bits rounds thousands of equal small weights the same way, by up to 2^-24 a key.
    const allowed = (keys) => 2e-5 + keys * 2 ** -24 + (wide.output ? 0 : 2 ** -10);
    const row = [];
    for (const shape of CASES) {
      if (metadata?.maxKVLen && shape.keys > metadata.maxKVLen) continue;
      if (shape.ring && variant.startsWith('decode_paged')) continue;
      const error = await run({ pipeline, layout, block }, wide, D, queries, shape);
      row.push(`${shape.keys}${shape.ring ? ' ring' : shape.pages ? ' paged' : shape.first ? ' moved' : shape.window ? ` unseen ${shape.unseen}` : shape.broken ? ` broken ${shape.broken}` : shape.ahead ? '+' : shape.sharp ? '*' : ''} ${error.toExponential(1)}`);
      const known = knownWrong(variant, shape);
      if (known && error <= allowed(shape.keys)) failures.push(`${variant}: ${JSON.stringify(shape)} is right now; take it off its list`);
      if (!known && !(error <= allowed(shape.keys))) failures.push(`${variant}: ${JSON.stringify(shape, (_, value) => value === Infinity ? 'Infinity' : value)} is off by ${error.toExponential(2)} of the largest output, more than ${allowed(shape.keys).toExponential(2)}`);
    }
    tested += 1;
    console.log(`${variant} D=${D} ${query}/${cache}/${output}: ${row.join(' | ')}`);
  }
  await device.queue.onSubmittedWorkDone();
  assert.deepEqual(errors, []);
  if (skipped.length) console.log(`not run here: ${skipped.join('; ')}`);
  assert.deepEqual(failures, []);
  assert.ok(tested > 0);
  console.log(`attention-reference: ok (${tested} kernels, up to ${CASES.length} cases each)`);
} finally {
  destroyDevice();
}
