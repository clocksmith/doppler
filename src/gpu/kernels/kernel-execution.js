import { getKernelRegistry } from './kernel-configs.js';
import { getCachedPipeline, getPipelineFast, getPipelineBindGroupLayout } from './pipeline-cache.js';
import { getDevice } from '../device.js';
import { dispatchKernel, dispatchIndirect, recordDispatchIndirect } from './dispatch.js';
import { getCompletedUniformCache, releaseUniformBuffer } from '../uniform-cache.js';
import { createKernelUniformBuffer, getUniformByteLength, writeUniformsFromObject } from './uniform-utils.js';
import { acquireBuffer, releaseBuffer } from '../../memory/buffer-pool.js';

const dataBindingsByConfig = new WeakMap();

function getDataBindings(config) {
  let cached = dataBindingsByConfig.get(config);
  if (cached) {
    return cached;
  }
  cached = config.bindings
    .filter(b => b.type !== 'uniform')
    .slice()
    .sort((a, b) => a.index - b.index);
  dataBindingsByConfig.set(config, cached);
  return cached;
}

export async function unifiedKernelWrapper(
  opName,
  target,
  variant,
  bindings,
  uniforms,
  workgroups,
  constants = null,
  extraBindings = null,
  dispatchLabel = null,
  signal = null
) {
  signal?.throwIfAborted();
  const device = target?.device ?? (target?.createCommandEncoder ? target : getDevice());
  const recorder = target && typeof target.beginComputePass === 'function' ? target : null;
  const registry = getKernelRegistry();
  const config = registry.getKernelConfig(opName, variant);
  const validate = registry.getKernelValidator(opName, variant);
  const pipeline = getCachedPipeline(opName, variant, constants, device)
    ?? await getPipelineFast(opName, variant, null, constants, device);

  signal?.throwIfAborted();
  const bindGroupEntries = [];

  const dataBindings = getDataBindings(config);

  if (bindings.length !== dataBindings.length) {
    throw new Error(
      `Kernel "${opName}/${variant}" expected ${dataBindings.length} bindings ` +
      `(excluding uniforms) but got ${bindings.length}`
    );
  }

  validate?.({ operation: opName, variant, bindings, uniforms, workgroups, constants, extraBindings });

  const workspace = recorder?.decodeWorkspace;
  const outputs = workspace ? [] : null;
  for (let i = 0; i < bindings.length; i++) {
    const binding = bindings[i];
    const bindingConfig = dataBindings[i];
    let index = bindingConfig.index;

    // Some variants change output binding index (e.g. gather f16 output uses binding 4).
    if (bindingConfig.name === 'output' && config.variantMetadata?.outputBinding != null) {
      index = config.variantMetadata.outputBinding;
    }

    const buffer = binding?.buffer || binding;
    const isGpuBuffer = buffer && (
      typeof GPUBuffer === 'undefined'
        ? true
        : buffer instanceof GPUBuffer
    );
    if (!isGpuBuffer) {
      const bindingLabel = binding?.label ?? buffer?.label ?? 'unknown';
      const bufferType = buffer === null ? 'null' : buffer === undefined ? 'undefined' : buffer.constructor?.name || typeof buffer;
      throw new Error(
        `Kernel "${opName}/${variant}" binding "${bindingConfig.name}" (index ${index}) requires a GPUBuffer ` +
        `(label=${bindingLabel}, type=${bufferType}).`
      );
    }

    if (outputs && bindingConfig.type === 'storage') {
      outputs.push(buffer);
    }
    bindGroupEntries.push({
      binding: index,
      resource: { buffer }
    });
  }

  // Append extra bindings not tracked in registry (e.g. OUTPUT_PRENORM residual_sum_output)
  if (extraBindings) {
    for (const extra of extraBindings) {
      const buf = extra.buffer?.buffer || extra.buffer;
      bindGroupEntries.push({
        binding: extra.binding,
        resource: { buffer: buf },
      });
    }
  }

  let uniformBuffer = null;
  let dispatchAttempted = false;
  try {
    if (config.uniforms !== null) {
      if (recorder) uniformBuffer = createKernelUniformBuffer(`${opName}_uniforms`, config, uniforms, recorder, device);
      else {
        const data = new ArrayBuffer(getUniformByteLength(config));
        writeUniformsFromObject(new DataView(data), config, uniforms);
        uniformBuffer = getCompletedUniformCache(device).getOrCreate(data, `${opName}_uniforms`);
      }
      const uniformBinding = config.bindings.find(binding => binding.type === 'uniform');
      if (!uniformBinding) throw new Error(`Kernel ${opName}/${variant} declares uniforms without a binding.`);
      bindGroupEntries.unshift({ binding: uniformBinding.index, resource: { buffer: uniformBuffer } });
    }
    const descriptor = {
      label: `${opName}_bind_group`,
      layout: getPipelineBindGroupLayout(pipeline, 0),
      entries: bindGroupEntries,
    };
    const bindGroup = workspace
      ? workspace.getBindGroupForOutputs(`${opName}:${variant}`, outputs, descriptor)
      : device.createBindGroup(descriptor);

    signal?.throwIfAborted();
    const label = typeof dispatchLabel === 'string' && dispatchLabel.length > 0
      ? dispatchLabel
      : opName;
    dispatchAttempted = true;
    if (workgroups && typeof workgroups === 'object' && workgroups.indirectBuffer) {
      const indirectOffset = workgroups.indirectOffset ?? 0;
      if (recorder) {
        recordDispatchIndirect(recorder, pipeline, bindGroup, workgroups.indirectBuffer, indirectOffset, label);
      } else {
        dispatchIndirect(device, pipeline, bindGroup, workgroups.indirectBuffer, indirectOffset, label);
      }
    } else {
      dispatchKernel(recorder ?? device, pipeline, bindGroup, workgroups, label);
    }
  } catch (error) {
    if (!recorder && uniformBuffer) {
      const leased = uniformBuffer;
      if (dispatchAttempted) device.queue.onSubmittedWorkDone().then(
        () => releaseUniformBuffer(leased), () => releaseUniformBuffer(leased));
      else releaseUniformBuffer(leased);
    }
    throw error;
  }

  if (!recorder && config.immediateCompletion === 'settled') {
    // Expensive immediate kernels must not accumulate into an unbounded queue.
    // This boundary preserves arithmetic and keeps uniforms alive until settlement.
    try {
      await device.queue.onSubmittedWorkDone();
    } finally {
      if (uniformBuffer) releaseUniformBuffer(uniformBuffer);
    }
    signal?.throwIfAborted();
  } else if (!recorder && uniformBuffer) {
    device.queue.onSubmittedWorkDone()
      .then(() => {
        releaseUniformBuffer(uniformBuffer);
      })
      .catch(() => {
        releaseUniformBuffer(uniformBuffer);
      });
  }

  return true;
}

// Failed outputs on a recorder stay alive as temporaries until the recorder
// cleans up, because recorded commands may still reference them; immediate
// targets release them now.
function rollbackAcquiredOutputs(target, buffers) {
  const recorder = target && typeof target.beginComputePass === 'function' ? target : null;
  for (const buffer of buffers) {
    if (recorder) recorder.trackTemporaryBuffer(buffer);
    else releaseBuffer(buffer);
  }
}

// Named outputs are one transaction: they are acquired in declaration order,
// and if any acquisition or the executor fails every buffer acquired here is
// rolled back. On success ownership transfers to whatever the executor
// returned; nothing is released. Supplied buffers are never acquired or
// released. The wrapper retains shape semantics; this owns only output rollback.
export async function withKernelOutputs(target, specs, execute) {
  const outputs = {};
  const acquired = [];
  try {
    for (const [name, spec] of Object.entries(specs)) {
      if (spec?.supplied) {
        outputs[name] = spec.supplied;
        continue;
      }
      const buffer = acquireBuffer(spec.bytes, spec.usage, spec.label ?? name);
      acquired.push(buffer);
      outputs[name] = buffer;
    }
    return await execute(outputs);
  } catch (error) {
    rollbackAcquiredOutputs(target, acquired);
    throw error;
  }
}

export async function withKernelOutput(target, supplied, bytes, label, execute) {
  return withKernelOutputs(target, { output: { supplied, bytes, label } }, ({ output }) => execute(output));
}

export function resolveExecution(recorder) {
  return { recorder: recorder || null, device: recorder?.device || getDevice() };
}

export function destroyImmediateUniformBuffer(execution, uniformBuffer) {
  if (!execution.recorder) uniformBuffer.destroy();
}

export function releaseRunResources(uniformBuffer, ownedBuffers) {
  uniformBuffer?.destroy();
  for (const buffer of ownedBuffers) if (buffer) releaseBuffer(buffer);
}

export function retireOrReleaseBuffer(recorder, buffer) {
  if (!buffer) return;
  if (recorder) recorder.retireBuffer(buffer);
  else releaseBuffer(buffer);
}

export function destroyAfterSubmit(device, buffer) {
  if (!buffer) return;
  const destroy = () => buffer.destroy();
  device.queue.onSubmittedWorkDone().then(destroy).catch(destroy);
}
