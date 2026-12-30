import assert from 'node:assert/strict';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { float32ToFloat16 } from '../../src/formats/float16.js';

const rtzScratchF32 = new Float32Array(1);
const rtzScratchU32 = new Uint32Array(rtzScratchF32.buffer);

export function float32ToFloat16RTZ(value) {
  rtzScratchF32[0] = value;
  const f = rtzScratchU32[0];
  const sign = (f >>> 31) & 0x1;
  let exp = (f >>> 23) & 0xff;
  const frac = f & 0x7fffff;

  if (exp === 0xff) {
    return (sign << 15) | 0x7c00 | (frac ? 0x200 : 0);
  }
  if (exp === 0) {
    return sign << 15;
  }
  exp = exp - 127 + 15;
  if (exp >= 31) {
    return (sign << 15) | 0x7bff;
  }
  if (exp <= 0) {
    if (exp < -10) {
      return sign << 15;
    }
    const significand = frac | 0x800000;
    const shift = 14 - exp;
    return (sign << 15) | (significand >>> shift);
  }
  return (sign << 15) | (exp << 10) | (frac >>> 13);
}

// Positive and negative test values (above midpoint, below midpoint, even-LSB midpoint, odd-LSB midpoint)
// that uniquely separate IEEE RNE from RTZ and reject RU, RD, RNA, and RA.
export const F16_ROUNDING_PROBE_INPUTS = new Float32Array([
  1.0 + 2 ** -11 + 2 ** -12,
  -(1.0 + 2 ** -11 + 2 ** -12),
  1.0 + 2 ** -12,
  -(1.0 + 2 ** -12),
  1.0 + 2 ** -11,
  1.0 + 2 ** -10 + 2 ** -11,
  -(1.0 + 2 ** -11),
  -(1.0 + 2 ** -10 + 2 ** -11),
]);
export const F16_ROUNDING_EXPECTED_RNE = Uint16Array.from([0x3c01, 0xbc01, 0x3c00, 0xbc00, 0x3c00, 0x3c02, 0xbc00, 0xbc02]);
export const F16_ROUNDING_EXPECTED_RTZ = Uint16Array.from([0x3c00, 0xbc00, 0x3c00, 0xbc00, 0x3c00, 0x3c01, 0xbc00, 0xbc01]);

assert.deepEqual(Uint16Array.from(F16_ROUNDING_PROBE_INPUTS, float32ToFloat16), F16_ROUNDING_EXPECTED_RNE);
assert.deepEqual(Uint16Array.from(F16_ROUNDING_PROBE_INPUTS, float32ToFloat16RTZ), F16_ROUNDING_EXPECTED_RTZ);

const F16_ROUNDING_PROBE_WGSL = `
enable f16;
@group(0) @binding(0) var<storage, read> input_f32: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> output_f16: array<vec4<f16>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < arrayLength(&input_f32)) {
    output_f16[idx] = vec4<f16>(input_f32[idx]);
  }
}
`;

export function resolveFloat32ToFloat16(mode) {
  if (mode === 'rne') return float32ToFloat16;
  if (mode === 'rtz') return float32ToFloat16RTZ;
  throw new Error(`Unsupported GPU f32->f16 rounding mode: ${String(mode)}`);
}

function makeProbeBuffer(device, data, owned) {
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const byteLen = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size: byteLen, usage });
  const padded = new Uint8Array(byteLen);
  padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buf, 0, padded);
  owned.push(buf);
  return buf;
}

export async function detectGpuF16RoundingMode(device) {
  const owned = [];
  try {
    const pipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: F16_ROUNDING_PROBE_WGSL }), entryPoint: 'main' },
    });
    const inBuf = makeProbeBuffer(device, F16_ROUNDING_PROBE_INPUTS, owned);
    const outBuf = makeProbeBuffer(device, new Uint16Array(F16_ROUNDING_PROBE_INPUTS.length).fill(0x7e00), owned);
    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(F16_ROUNDING_PROBE_INPUTS.length / 4, 1, 1);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();

    const raw = await readBuffer(outBuf, F16_ROUNDING_PROBE_INPUTS.length * 2);
    const observed = new Uint16Array(raw, 0, F16_ROUNDING_PROBE_INPUTS.length);
    const matches = (expected) => expected.every((bits, i) => observed[i] === bits);
    if (matches(F16_ROUNDING_EXPECTED_RNE)) return 'rne';
    if (matches(F16_ROUNDING_EXPECTED_RTZ)) return 'rtz';
    const hex = Array.from(observed, (v) => `0x${v.toString(16).padStart(4, '0')}`).join(', ');
    throw new Error(`Unrecognized GPU f32->f16 rounding mode: observed [${hex}]`);
  } finally {
    owned.forEach((b) => b.destroy());
  }
}
