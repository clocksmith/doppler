// The 32-lane recurrent prefill kernel must give the same rows and final state as the
// register kernel it replaces. Needs a GPU whose subgroup size is exactly 32.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { fixedSubgroupSize } from '../../src/gpu/kernels/kernel-geometry.js';
import { getKernelConfig } from '../../src/gpu/kernels/kernel-configs.js';
import { selectRuleValue } from '../../src/rules/rule-registry.js';

const context = { inputDtype: 'f32', normGateActivation: 'silu', sourceLayout: undefined, useRegisterPrefill: true };
assert.equal(selectRuleValue('kernels', 'gatedDeltaRecurrent', 'scalarVariant', { ...context, useSubgroupLanes: true }), 'lanes_prefill');
assert.equal(selectRuleValue('kernels', 'gatedDeltaRecurrent', 'scalarVariant', { ...context, useSubgroupLanes: false }), 'register_prefill');

const probe = await probeNodeGPU();
const reason = !probe.ready ? probe.reason
  : fixedSubgroupSize(getKernelCapabilities().adapterInfo) !== 32 ? 'needs a fixed subgroup size of 32' : null;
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
  const kernels = await Promise.all(['register_prefill', 'lanes_prefill'].map(async (variant) => {
    const config = getKernelConfig('gated_delta_recurrent', variant);
    const code = await readFile(new URL(`../../src/gpu/kernels/${config.shaderFile}`, import.meta.url), 'utf8');
    return { slice: config.variantMetadata.valueSliceWidth, pipeline: await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: device.createShaderModule({ code }), entryPoint: 'main', constants: { WORKGROUP_SIZE: config.workgroupSize[0] } },
    }) };
  }));
  const wave = (length, step, scale) => Float32Array.from({ length }, (_, i) => Math.sin(i * step + i * i * 1e-5) * scale);
  try {
    for (const { tokens, valueHeads, keyHeads } of [
      { tokens: 1, valueHeads: 16, keyHeads: 16 }, { tokens: 31, valueHeads: 4, keyHeads: 4 },
      { tokens: 33, valueHeads: 16, keyHeads: 8 }, { tokens: 130, valueHeads: 16, keyHeads: 16 },
    ]) {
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
        const uniform = make(params, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        const inputs = [wave(tokens * convSize, 0.37, 1.3), wave(tokens * valueSize, 0.21, 1), wave(tokens * valueHeads, 0.5, 2),
          wave(tokens * valueHeads, 0.7, 2), wave(valueHeads, 0.9, 1), wave(valueHeads, 0.3, 1), wave(D, 0.1, 1)].map((data) => make(data));
        const results = [];
        for (const { pipeline, slice } of kernels) {
          const state = make(wave(valueHeads * D * D, 0.13, 0.01)), output = make(new Float32Array(tokens * valueSize));
          const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, device.createBindGroup({ layout,
            entries: [uniform, ...inputs, state, output].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
          pass.dispatchWorkgroups(valueHeads, D / slice);
          pass.end();
          const staging = device.createBuffer({ size: output.size + state.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          owned.push(staging);
          encoder.copyBufferToBuffer(output, 0, staging, 0, output.size);
          encoder.copyBufferToBuffer(state, 0, staging, output.size, state.size);
          device.queue.submit([encoder.finish()]);
          await staging.mapAsync(GPUMapMode.READ);
          results.push(new Float32Array(staging.getMappedRange().slice(0)));
          staging.unmap();
        }
        const magnitude = results[0].reduce((largest, value) => Math.max(largest, Math.abs(value)), 0);
        assert(magnitude > 0.01, 'the compared rows must not be trivially zero');
        let maxAbsError = 0;
        results[0].forEach((value, i) => { maxAbsError = Math.max(maxAbsError, Math.abs(value - results[1][i])); });
        assert(maxAbsError <= 2e-6 * Math.max(1, magnitude), JSON.stringify({ tokens, valueHeads, keyHeads, maxAbsError, magnitude }));
        rows.push({ tokens, valueHeads, keyHeads, magnitude, maxAbsError });
      } finally {
        for (const buffer of owned) buffer.destroy();
      }
    }
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ passed: true, scope: 'Recurrent operator only', rows }));
  } finally {
    destroyDevice();
  }
}
