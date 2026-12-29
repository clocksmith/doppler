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

for (const variant of ['lanes_prefill', 'gguf_lanes_prefill']) {
  const cfg = getKernelConfig('gated_delta_recurrent', variant);
  assert.equal(cfg.workgroupSize[0], 128, `${variant} workgroupSize[0]`);
  assert.equal(cfg.sharedMemory, 8192, `${variant} sharedMemory`);
  assert.equal(cfg.variantMetadata?.valueSliceWidth, 32, `${variant} valueSliceWidth`);
  assert.equal(cfg.variantMetadata?.requiredShared, 8192, `${variant} requiredShared`);
}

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
  const TAIL_CANARY = -98765.25;
  const makePoisonedOutput = (liveLen, tail = 4) => {
    const out = new Float32Array(liveLen + tail);
    out.fill(Number.NaN, 0, liveLen);
    out.fill(TAIL_CANARY, liveLen);
    return out;
  };
  const cases = [
    { tokens: 1, valueHeads: 16, keyHeads: 16, packedFlags: 1, bOffset: 17 },
    { tokens: 7, valueHeads: 16, keyHeads: 4, packedFlags: 0, bOffset: 0 },
    { tokens: 8, valueHeads: 16, keyHeads: 4, packedFlags: 1, bOffset: 17 },
    { tokens: 9, valueHeads: 16, keyHeads: 4, packedFlags: 0, bOffset: 0 },
    { tokens: 15, valueHeads: 8, keyHeads: 4, packedFlags: 1, bOffset: 17 },
    { tokens: 16, valueHeads: 8, keyHeads: 4, packedFlags: 0, bOffset: 0 },
    { tokens: 17, valueHeads: 8, keyHeads: 4, packedFlags: 1, bOffset: 17 },
    { tokens: 31, valueHeads: 4, keyHeads: 4, packedFlags: 1, bOffset: 17 },
    { tokens: 32, valueHeads: 16, keyHeads: 8, packedFlags: 0, bOffset: 0 },
    { tokens: 33, valueHeads: 16, keyHeads: 8, packedFlags: 1, bOffset: 17 },
    { tokens: 63, valueHeads: 16, keyHeads: 4, packedFlags: 1, bOffset: 17 },
    { tokens: 64, valueHeads: 16, keyHeads: 4, packedFlags: 0, bOffset: 0 },
    { tokens: 65, valueHeads: 16, keyHeads: 4, packedFlags: 1, bOffset: 17 },
    { tokens: 130, valueHeads: 16, keyHeads: 16, packedFlags: 1, bOffset: 17 },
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
      for (const { tokens, valueHeads, keyHeads, packedFlags, bOffset } of cases) {
        const owned = [], qSize = keyHeads * D, valueSize = valueHeads * D, convSize = 2 * qSize + valueSize;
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
          if (bOffset > 0) bData.fill(9.0, 0, bOffset);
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
            const state = make(initialState), output = make(makePoisonedOutput(outputLen));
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
            for (let i = outputLen; i < outputLen + 4; i++) {
              assert.equal(raw[i], TAIL_CANARY, `tail canary overwritten at ${i}`);
            }
            return { output: raw.subarray(0, outputLen), state: raw.subarray(outputLen + 4) };
          };
          const ref = await runOne(reference, false);
          const got = await runOne(candidate, applyNormGate);
          const meta = { sourceLayout, tokens, valueHeads, keyHeads, packedFlags };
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
      // Segmented 7 + 26 + 32 vs single 65: raw pre-norm output and final state must be bit-identical (u32 words).
      {
        const totalTokens = 65, segments = [7, 26, 32], valueHeads = 16, keyHeads = 4;
        const qSize = keyHeads * D, valueSize = valueHeads * D, convSize = 2 * qSize + valueSize;
        const bOffset = 17, packedFlags = 1;
        const fullConv = wave(totalTokens * convSize, 0.37, 1.3);
        const fullZ = wave(totalTokens * valueSize, 0.21, 1);
        const fullA = wave(totalTokens * valueHeads, 0.5, 2);
        const fullBPayload = wave(totalTokens * valueHeads, 0.7, 2);
        const dtBias = wave(valueHeads, 0.9, 1);
        const aLogData = sourceLayout === 'gguf-v1'
          ? Float32Array.from({ length: valueHeads }, (_, i) => -0.25 - Math.abs(Math.sin(i * 0.9 + 0.3)))
          : wave(valueHeads, 0.3, 1);
        const normWeight = Float32Array.from({ length: D }, (_, i) => 0.75 + Math.sin(i * 0.1) * 0.5);
        const initialState = wave(valueHeads * D * D, 0.13, 0.05);
        const runSegment = async (tokOffset, tokCount, stateIn) => {
          const owned = [];
          const make = (data, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) => {
            const buffer = device.createBuffer({ size: data.byteLength, usage });
            device.queue.writeBuffer(buffer, 0, data);
            owned.push(buffer);
            return buffer;
          };
          try {
            const params = new ArrayBuffer(64), view = new DataView(params);
            [tokCount, convSize, 4, valueHeads, keyHeads, D, D, qSize, qSize, valueSize, valueHeads / keyHeads, 0]
              .forEach((value, i) => view.setUint32(i * 4, value, true));
            view.setFloat32(48, 1e-6, true);
            view.setFloat32(52, 1e-6, true);
            view.setUint32(56, packedFlags, true);
            view.setUint32(60, bOffset, true);
            const uniform = make(params, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
            const bData = new Float32Array(bOffset + tokCount * valueHeads);
            bData.fill(9.0, 0, bOffset);
            bData.set(fullBPayload.subarray(tokOffset * valueHeads, (tokOffset + tokCount) * valueHeads), bOffset);
            const inputs = [
              fullConv.subarray(tokOffset * convSize, (tokOffset + tokCount) * convSize),
              fullZ.subarray(tokOffset * valueSize, (tokOffset + tokCount) * valueSize),
              fullA.subarray(tokOffset * valueHeads, (tokOffset + tokCount) * valueHeads),
              bData, dtBias, aLogData, normWeight,
            ].map((data) => make(data));
            const outLen = tokCount * valueSize;
            const state = make(stateIn), output = make(makePoisonedOutput(outLen));
            const bindGroup = device.createBindGroup({ layout,
              entries: [uniform, ...inputs, state, output].map((buffer, binding) => ({ binding, resource: { buffer } })) });
            const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
            pass.setPipeline(candidate.pipeline);
            pass.setBindGroup(0, bindGroup);
            pass.dispatchWorkgroups(valueHeads, candidate.slice ? D / candidate.slice : 1);
            pass.end();
            const staging = device.createBuffer({ size: output.size + state.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
            owned.push(staging);
            encoder.copyBufferToBuffer(output, 0, staging, 0, output.size);
            encoder.copyBufferToBuffer(state, 0, staging, output.size, state.size);
            device.queue.submit([encoder.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            const raw = new Float32Array(staging.getMappedRange().slice(0));
            staging.unmap();
            for (let i = outLen; i < outLen + 4; i++) assert.equal(raw[i], TAIL_CANARY);
            return { output: new Float32Array(raw.subarray(0, outLen)), state: new Float32Array(raw.subarray(outLen + 4)) };
          } finally {
            for (const buffer of owned) buffer.destroy();
          }
        };
        const whole = await runSegment(0, totalTokens, initialState);
        const segOut = new Float32Array(totalTokens * valueSize);
        let curState = initialState, offset = 0;
        for (const segLen of segments) {
          const part = await runSegment(offset, segLen, curState);
          segOut.set(part.output, offset * valueSize);
          curState = part.state;
          offset += segLen;
        }
        const wholeOutU32 = new Uint32Array(whole.output.buffer, whole.output.byteOffset, whole.output.length);
        const segOutU32 = new Uint32Array(segOut.buffer, segOut.byteOffset, segOut.length);
        for (let i = 0; i < wholeOutU32.length; i++) {
          assert.equal(segOutU32[i], wholeOutU32[i], `${sourceLayout} segmented 7+26+32 vs 65 raw output word mismatch at ${i}`);
        }
        const wholeStateU32 = new Uint32Array(whole.state.buffer, whole.state.byteOffset, whole.state.length);
        const segStateU32 = new Uint32Array(curState.buffer, curState.byteOffset, curState.length);
        for (let i = 0; i < wholeStateU32.length; i++) {
          assert.equal(segStateU32[i], wholeStateU32[i], `${sourceLayout} segmented 7+26+32 vs 65 state word mismatch at ${i}`);
        }
        rows.push({ sourceLayout, segmented: '7+26+32 vs 65', rawOutputBitExact: true, stateBitExact: true });
      }
    }
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ passed: true, scope: 'HF + GGUF recurrent lane prefill parity', rows }));
  } finally {
    destroyDevice();
  }
}
