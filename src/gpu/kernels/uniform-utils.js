import { canonicalizeJson } from '../../formats/canonical-hash.js';


import { UNIFORM_WRITERS } from './generated/uniform-writers.js';
import { KERNEL_CONFIGS } from '../../config/kernel-registry-contract.js';
import { getDevice } from '../device.js';
import { getUniformCache, toUniformArrayBuffer } from '../uniform-cache.js';

// ============================================================================
// Uniform Buffer Creation
// ============================================================================

// Kernels encode a uniform on every dispatch, so a verified lookup allocates nothing.
// The config that first presented a layout is found directly: it is frozen and cannot change.
// Dispatch geometry wrappers share their registry's deeply frozen layout, so they are
// found through it and each layout/variant pair is validated once, independent of wrapper lifetime.
const verifiedConfigs = new WeakMap();
const verifiedLayouts = new WeakMap();

function getUniformWriter(config) {
  const direct = verifiedConfigs.get(config);
  if (direct) return direct;
  const layout = config?.uniforms;
  const known = layout && Object.isFrozen(config) ? verifiedLayouts.get(layout)?.get(config.variant) : undefined;
  if (known && known.operation === config.operation) return known;
  const kernel = `${config?.operation}/${config?.variant}`;
  const writer = UNIFORM_WRITERS[kernel];
  if (!writer) throw new Error(`Kernel "${kernel}" has no generated uniform layout.`);
  const canonical = KERNEL_CONFIGS[config.operation]?.[config.variant];
  if (!Object.isFrozen(config)
    || !layout || !Object.isFrozen(layout) || !Array.isArray(layout.fields) || !Object.isFrozen(layout.fields)
    || !layout.fields.every(Object.isFrozen)
    || canonicalizeJson(layout) !== canonicalizeJson(canonical?.uniforms)) {
    throw new Error(`Kernel "${kernel}" must use its immutable registry uniform layout; generate layouts before packaging.`);
  }
  const resolved = { operation: config.operation, kernel, writer };
  const variants = verifiedLayouts.get(layout) ?? new Map();
  variants.set(config.variant, resolved);
  verifiedLayouts.set(layout, variants);
  verifiedConfigs.set(config, resolved);
  return resolved;
}

export function writeUniformsFromObject(view, config, values) {
  const { kernel, writer } = getUniformWriter(config);
  if (!(view instanceof DataView) || view.byteLength < writer.size) {
    throw new Error(`Kernel "${kernel}" requires a ${writer.size}-byte uniform view.`);
  }
  if (!values || typeof values !== 'object') throw new Error(`Kernel "${kernel}" requires uniform values.`);
  writer.write(view, values, kernel);
}

export function getUniformByteLength(config) {
  if (config?.uniforms === null) return 0;
  return getUniformWriter(config).writer.size;
}

export function createKernelUniformBuffer(label, config, values, recorder, deviceOverride, byteLength) {
  const data = new ArrayBuffer(byteLength ?? getUniformByteLength(config));
  writeUniformsFromObject(new DataView(data), config, values);
  return createUniformBufferFromData(label, data, recorder, deviceOverride);
}


export function createUniformBufferFromData(
  label,
  data,
  recorder,
  deviceOverride,
  options
) {
  if (recorder) {
    return recorder.createUniformBuffer(data, label);
  }

  const arrayBuffer = toUniformArrayBuffer(data);

  // Use cache by default for non-recorder paths
  const useCache = options?.useCache ?? true;
  if (useCache && !deviceOverride) {
    return getUniformCache().getOrCreate(arrayBuffer, label);
  }

  // Fallback to direct creation (for custom device or explicit no-cache)
  const device = deviceOverride ?? getDevice();
  if (!device) {
    throw new Error('GPU device not initialized');
  }

  const byteLength = arrayBuffer.byteLength;
  const buffer = device.createBuffer({
    label,
    size: byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  try {
    device.queue.writeBuffer(buffer, 0, arrayBuffer);
    return buffer;
  } catch (error) {
    buffer.destroy();
    throw error;
  }
}


export function createUniformBufferWithView(
  label,
  byteLength,
  writer,
  recorder,
  deviceOverride
) {
  const data = new ArrayBuffer(byteLength);
  const view = new DataView(data);
  writer(view);
  return createUniformBufferFromData(label, data, recorder, deviceOverride);
}

export function createExecutionUniformBuffer(execution, label, size, writeUniforms) {
  return createUniformBufferWithView(label, size, writeUniforms, execution.recorder, execution.device);
}
