// The GPU must draw the CPU sampler's token, also for draws beside the boundary between two tokens.
// Weights are F32 on the GPU and F64 on the CPU, so a draw may give another token only when that
// token's share of the distribution begins or ends within BOUNDARY_TOLERANCE of the draw.
import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { runGPUSample } from '../../src/gpu/kernels/sample.js';
import { sample } from '../../src/inference/token-sampling.js';
import { float32ToFloat16 } from '../../src/formats/float16.js';

const BOUNDARY_TOLERANCE = 2 ** -22;
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) throw new Error(`Physical sampling test requires WebGPU: ${probe.reason}`);
const device = getDevice(), caps = getKernelCapabilities();
const large = process.argv.includes('--large');

let state = 7;
const uniform = () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return (state + 0.5) / 2 ** 32; };
const normal = () => 3 * Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
const shapes = {
  usual: (i) => (i % 9973 === 5 ? 12 + 6 * uniform() : normal()),
  flat: () => 1.5,
  peaked: (i) => (i === 77 ? 60 : normal()),
  ties: () => Math.round(normal() * 2) / 2,
  masked: (i) => (i % 50 === 3 ? normal() : [-Infinity, NaN, Infinity][i % 3]),
  negative: () => -1000 + normal(),
};
const drawOf = (seed) => { const x = Math.sin(seed) * 10000; return x - Math.floor(x); };
const draws = Array.from({ length: 200000 }, (_, i) => ({ seed: i + 1, r: Math.fround(drawOf(i + 1)) }))
  .filter(({ r }) => r < 1).sort((a, b) => a.r - b.r);

// The CPU sampler's candidates as cumulative probabilities.
function reference(values, options) {
  let candidates;
  const token = sample(values.slice(), { ...options, seed: 11, onCandidates: (list) => { candidates = list; } });
  if (!candidates) return { tokens: [token], ends: [1] };
  let sum = 0;
  const ends = candidates.map((candidate) => (sum += candidate.prob));
  return { tokens: candidates.map((candidate) => candidate.token), ends };
}
function firstAbove(sorted, value) {
  let low = 0, high = sorted.length - 1;
  while (low < high) { const middle = (low + high) >> 1; if (value < sorted[middle]) high = middle; else low = middle + 1; }
  return low;
}
// Six ordinary seeds and one whose draw rounds to 1 in F32, then the seeds whose draws lie closest to a boundary, on both sides.
function chooseSeeds(ends) {
  const near = [];
  for (const { seed, r } of draws) {
    const at = firstAbove(ends, r);
    near.push({ seed, distance: Math.min(Math.abs(ends[at] - r), at ? Math.abs(r - ends[at - 1]) : 1, 1) });
  }
  near.sort((a, b) => a.distance - b.distance);
  return [1, 2, 3, 5, 8, 13, 573204, ...near.slice(0, 10).map(({ seed }) => seed)];
}

const result = { cases: 0, equal: 0, across: [] };
try {
  for (const vocabSize of large ? [32768, 151936, 262144] : [4096, 5000]) {
    for (const [shape, value] of Object.entries(shapes)) {
      for (const logitsDtype of shape === 'ties' && caps.hasF16 ? ['f32', 'f16'] : ['f32']) {
        const values = Float32Array.from({ length: vocabSize }, (_, i) => value(i));
        const bytes = logitsDtype === 'f16' ? Uint16Array.from(values, float32ToFloat16) : values;
        const logits = device.createBuffer({ size: Math.ceil(bytes.byteLength / 4) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(logits, 0, bytes);
        try {
          for (const [topK, topP, temperature] of [[0, 1, 1], [0, 0.9, 0.7], [1, 1, 1], [40, 1, 0.8], [40, 0.5, 2], [1000, 0.95, 1], [1000, 1, 0.1]]) {
            const padTokenId = shape === 'peaked' && topP < 1 ? 77 : 9;
            const { tokens, ends } = reference(values, { temperature, topK, topP, padTokenId });
            for (const seed of chooseSeeds(ends)) {
              const actual = await runGPUSample(logits, vocabSize, { temperature, topK, topP, randomSeed: seed, logitsDtype,
                padTokenId, logitSoftcap: null, outputIndex: 0, greedyThreshold: 0.01 });
              const r = drawOf(seed), at = firstAbove(ends, r);
              result.cases++;
              if (actual === tokens[at]) { result.equal++; continue; }
              const detail = { vocabSize, shape, logitsDtype, topK, topP, temperature, seed, draw: r, expected: tokens[at], actual };
              const got = tokens.indexOf(actual);
              detail.distance = got < 0 ? NaN : got > at ? ends[got - 1] - r : r - ends[got];
              result.across.push(detail);
            }
          }
        } finally { logits.destroy(); }
      }
    }
  }
  const { cases, equal, across } = result;
  console.log(JSON.stringify({ test: 'sampling-boundary-physical', adapter: caps.adapterInfo, cases, equal,
    acrossBoundary: across.length, widest: across.sort((a, b) => b.distance - a.distance).slice(0, 5) }));
  assert.deepEqual(across.filter(({ distance }) => !(distance <= BOUNDARY_TOLERANCE)), [], 'every token is the CPU token');
} finally { destroyDevice(); }
