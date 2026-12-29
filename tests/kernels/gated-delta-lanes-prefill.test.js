// The virtual-32-lane recurrent prefill kernel must give the same rows and final state as the
// register kernel it replaces for both HF and GGUF layouts across Wave32 and Wave64+ GPUs.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { supportsSubgroupPartitions } from '../../src/gpu/kernels/kernel-geometry.js';
import { getKernelConfig } from '../../src/gpu/kernels/kernel-configs.js';
import { selectRuleValue } from '../../src/rules/rule-registry.js';

const hfContext = { inputDtype: 'f32', normGateActivation: 'silu', sourceLayout: undefined, useRegisterPrefill: true };
assert.equal(selectRuleValue('kernels', 'gatedDeltaRecurrent', 'scalarVariant', { ...hfContext, useSubgroupLanes: true }), 'lanes_prefill');
assert.equal(selectRuleValue('kernels', 'gatedDeltaRecurrent', 'scalarVariant', { ...hfContext, useSubgroupLanes: false }), 'register_prefill');
const ggufContext = { inputDtype: 'f32', normGateActivation: 'silu', sourceLayout: 'gguf-v1', useRegisterPrefill: true };
assert.equal(selectRuleValue('kernels', 'gatedDeltaRecurrent', 'scalarVariant', { ...ggufContext, useSubgroupLanes: true }), 'gguf_lanes_prefill');
assert.equal(selectRuleValue('kernels', 'gatedDeltaRecurrent', 'scalarVariant', { ...ggufContext, useSubgroupLanes: false }), 'gguf_register_prefill');

const probe = await probeNodeGPU();
const reason = !probe.ready ? probe.reason
  : !supportsSubgroupPartitions(getKernelCapabilities(), 32) ? 'needs 32-lane subgroup partitions and subgroup_id' : null;
if (reason) {
  assert(!process.argv.includes('--require-gpu'), reason);
  console.log(`gated-delta-lanes-prefill: GPU part skipped (${reason})`);
} else {
  const device = getDevice(), errors = [], rows = [], D = 128;
  device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));
  const layout = device.createBindGroupLayout({ entries: Array.from({ length: 10 }, (_, binding) => ({
    binding, visibility: GPUShaderStage.COMPUTE,
    buffer: { type: binding === 0 ? 'uniform' : binding > 7 ? 'storage' : 'read-only-storage' },
  })) });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const buildPipeline = async (variant) => {
    const config = getKernelConfig('gated_delta_recurrent', variant);
    const code = await readFile(new URL(`../../src/gpu/kernels/${config.shaderFile}`, import.meta.url), 'utf8');
    return {
      variant,
      slice: config.variantMetadata?.valueSliceWidth ?? null,
      pipeline: await device.createComputePipelineAsync({
        layout: pipelineLayout,
        compute: { module: device.createShaderModule({ code }), entryPoint: config.entryPoint, constants: { WORKGROUP_SIZE: config.workgroupSize[0] } },
      }),
    };
  };
  const [hfRegister, hfLanes, ggufRegister, ggufLanes, normGate] = await Promise.all([
    'register_prefill', 'lanes_prefill', 'gguf_register_prefill', 'gguf_lanes_prefill', 'register_prefill_norm_gate',
  ].map(buildPipeline));
  const wave = (length, step, scale) => Float32Array.from({ length }, (_, i) => Math.sin(i * step + i * i * 1e-5) * scale);
  const cases = [
    { tokens: 1, valueHeads: 16, keyHeads: 16 },
    { tokens: 31, valueHeads: 4, keyHeads: 4 },
    { tokens: 32, valueHeads: 16, keyHeads: 8 },
    { tokens: 33, valueHeads: 16, keyHeads: 8 },
    { tokens: 130, valueHeads: 16, keyHeads: 16 },
  ];
  const assertSliceParity = (ref, got, label, meta, tolerance) => {
    let magnitude = 0;
    let maxAbsError = 0;
    for (let i = 0; i < ref.length; i++) {
      assert(Number.isFinite(ref[i]) && Number.isFinite(got[i]), `non-finite ${label} at ${i}: ${JSON.stringify(meta)}`);
      magnitude = Math.max(magnitude, Math.abs(ref[i]));
      maxAbsError = Math.max(maxAbsError, Math.abs(ref[i] - got[i]));
    }
    assert(magnitude > 0.01, `${label} must not be trivially zero: ${JSON.stringify(meta)}`);
    assert(maxAbsError <= tolerance * Math.max(1, magnitude), JSON.stringify({ ...meta, label, maxAbsError, magnitude }));
    return { magnitude, maxAbsError };
  };
  try {
    for (const { sourceLayout, reference, candidate, applyNormGate, outputTolerance, stateTolerance } of [
      { sourceLayout: 'hf', reference: hfRegister, candidate: hfLanes, applyNormGate: false, outputTolerance: 2e-6, stateTolerance: 2e-6 },
      { sourceLayout: 'gguf-v1', reference: ggufRegister, candidate: ggufLanes, applyNormGate: true, outputTolerance: 2e-5, stateTolerance: 2e-6 },
    ]) {
      for (const { tokens, valueHeads, keyHeads } of cases) {
        const owned = [], qSize = keyHeads * D, valueSize = valueHeads * D, convSize = 2 * qSize + valueSize;
        const bOffset = 17;
        const packedFlags = 1;
        const make = (data, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) => {
          const buffer = device.createBuffer({ size: data.byteLength, usage });
          device.queue.writeBuffer(buffer, 0, data);
          owned.push(buffer);
          return buffer;
        };
        try {
          const params = new ArrayBuffer(64), view = new DataView(params);
          [tokens, convSize, 4, valueHeads, keyHeads, D, D, qSize, qSize, valueSize, valueHeads / keyHeads, 0]
            .forEach((value, i) => view.setUint32(i * 4, value, true));
          view.setFloat32(48, 1e-6, true);
          view.setFloat32(52, 1e-6, true);
          view.setUint32(56, packedFlags, true);
          view.setUint32(60, bOffset, true);
          const uniform = make(params, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
          const bData = new Float32Array(bOffset + tokens * valueHeads);
          bData.fill(9.0, 0, bOffset);
          bData.set(wave(tokens * valueHeads, 0.7, 2), bOffset);
          const aLogData = sourceLayout === 'gguf-v1'
            ? Float32Array.from({ length: valueHeads }, (_, i) => -0.25 - Math.abs(Math.sin(i * 0.9 + 0.3)))
            : wave(valueHeads, 0.3, 1);
          const inputs = [
            wave(tokens * convSize, 0.37, 1.3),
            wave(tokens * valueSize, 0.21, 1),
            wave(tokens * valueHeads, 0.5, 2),
            bData,
            wave(valueHeads, 0.9, 1),
            aLogData,
            Float32Array.from({ length: D }, (_, i) => 0.75 + Math.sin(i * 0.1) * 0.5),
          ].map((data) => make(data));
          const initialState = wave(valueHeads * D * D, 0.13, 0.05);
          const outputLen = tokens * valueSize;
          const runOne = async (kernel, withNormGate) => {
            const state = make(initialState), output = make(new Float32Array(outputLen));
            const bindGroup = device.createBindGroup({ layout,
              entries: [uniform, ...inputs, state, output].map((buffer, binding) => ({ binding, resource: { buffer } })) });
            const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
            pass.setPipeline(kernel.pipeline);
            pass.setBindGroup(0, bindGroup);
            pass.dispatchWorkgroups(valueHeads, kernel.slice ? D / kernel.slice : 1);
            if (withNormGate) {
              pass.setPipeline(normGate.pipeline);
              pass.setBindGroup(0, bindGroup);
              pass.dispatchWorkgroups(valueHeads, tokens);
            }
            pass.end();
            const staging = device.createBuffer({ size: output.size + state.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
            owned.push(staging);
            encoder.copyBufferToBuffer(output, 0, staging, 0, output.size);
            encoder.copyBufferToBuffer(state, 0, staging, output.size, state.size);
            device.queue.submit([encoder.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            const raw = new Float32Array(staging.getMappedRange().slice(0));
            staging.unmap();
            return { output: raw.subarray(0, outputLen), state: raw.subarray(outputLen) };
          };
          const ref = await runOne(reference, false);
          const got = await runOne(candidate, applyNormGate);
          const meta = { sourceLayout, tokens, valueHeads, keyHeads };
          const outCheck = assertSliceParity(ref.output, got.output, 'output', meta, outputTolerance);
          const stateCheck = assertSliceParity(ref.state, got.state, 'state', meta, stateTolerance);
          rows.push({
            ...meta,
            outputMagnitude: outCheck.magnitude,
            outputMaxAbsError: outCheck.maxAbsError,
            stateMagnitude: stateCheck.magnitude,
            stateMaxAbsError: stateCheck.maxAbsError,
          });
        } finally {
          for (const buffer of owned) buffer.destroy();
        }
      }
    }
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ passed: true, scope: 'HF + GGUF recurrent lane prefill parity', rows }));
  } finally {
    destroyDevice();
  }
}
