

import { getDevice, getDeviceEpoch } from '../device.js';
import { isDeviceLost, observeDeviceLoss } from '../../memory/device-residency.js';
import { getKernelRegistry } from './kernel-configs.js';
import { getShaderModule, getShaderSourceIdentity, getShaderModuleIdentity } from './shader-cache.js';
import { canonicalizeJson } from '../../formats/canonical-hash.js';
import { hasRequiredFeatures, getKernelWgslRequirements } from './feature-check.js';
import { trace } from '../../debug/index.js';

// ============================================================================
// Caches
// ============================================================================


let deviceCaches = new WeakMap();

let pipelineBindGroupLayoutCache = new WeakMap();
const pipelineProvenance = new WeakMap();
const normalizedConstantPlans = new WeakMap();
const constantKeys = new WeakMap();
const staticConstantMaps = new WeakMap();

// Observation only. Pipelines created outside this owner have unknown provenance.
export function getPipelineProvenance(pipeline) {
  const identity = pipelineProvenance.get(pipeline);
  return identity ? structuredClone(identity) : null;
}

let cacheGeneration = 0;
const deviceIds = new WeakMap();
let nextDeviceId = 1;
const layoutIds = new WeakMap();
let nextLayoutId = 1;

function getLayoutId(layout) {
  if (!layoutIds.has(layout)) layoutIds.set(layout, nextLayoutId++);
  return layoutIds.get(layout);
}

function normalizeLayoutEntry(entry) {
  const normalized = { ...entry };
  // These are WebGPU descriptor defaults, not model or execution policy.
  if (entry.buffer) normalized.buffer = { type: 'uniform', hasDynamicOffset: false, minBindingSize: 0, ...entry.buffer };
  if (entry.sampler) normalized.sampler = { type: 'filtering', ...entry.sampler };
  if (entry.texture) normalized.texture = { sampleType: 'float', viewDimension: '2d', multisampled: false, ...entry.texture };
  if (entry.storageTexture) normalized.storageTexture = { access: 'write-only', viewDimension: '2d', ...entry.storageTexture };
  return normalized;
}

function assertDeviceValid(device, epoch, requireCurrentDevice) {
  if (isDeviceLost(device) || (requireCurrentDevice && (getDevice() !== device || getDeviceEpoch() !== epoch))) {
    throw new Error('Pipeline preparation invalidated: GPU device lost or changed.');
  }
}

function getDeviceId(device) {
  let id = deviceIds.get(device);
  if (id == null) {
    id = nextDeviceId++;
    deviceIds.set(device, id);
  }
  return id;
}

function getDeviceCaches(device) {
  observeDeviceLoss(device);
  if (!device || isDeviceLost(device)) throw new Error('Pipeline cache requires a live GPU device.');
  let caches = deviceCaches.get(device);
  if (!caches) {
    caches = { pipelines: new Map(), tasks: new Map(), bindGroupLayouts: new Map(), pipelineLayouts: new Map() };
    deviceCaches.set(device, caches);
    device.lost?.then(() => deviceCaches.delete(device), () => deviceCaches.delete(device));
  }
  return caches;
}

// ============================================================================
// Bind Group Layout
// ============================================================================


export function getOrCreateBindGroupLayout(
  label,
  entries,
  deviceOverride = null
) {
  const device = deviceOverride || getDevice();
  if (!device) {
    throw new Error('Device not initialized');
  }
  if (isDeviceLost(device)) throw new Error('Cannot create a layout on a lost GPU device.');
  const descriptor = entries.map(normalizeLayoutEntry).sort((a, b) => a.binding - b.binding);
  const scopedLabel = `${getDeviceId(device)}:${canonicalizeJson(descriptor)}`;
  const bindGroupLayoutCache = getDeviceCaches(device).bindGroupLayouts;
  const cached = bindGroupLayoutCache.get(scopedLabel);
  if (cached) {
    return cached;
  }

  const layout = device.createBindGroupLayout({ label, entries });
  bindGroupLayoutCache.set(scopedLabel, layout);
  return layout;
}

// ============================================================================
// Pipeline Layout
// ============================================================================


export function getOrCreatePipelineLayout(
  label,
  bindGroupLayouts,
  deviceOverride = null
) {
  const device = deviceOverride || getDevice();
  if (!device) {
    throw new Error('Device not initialized');
  }
  if (isDeviceLost(device)) throw new Error('Cannot create a layout on a lost GPU device.');
  const scopedLabel = `${getDeviceId(device)}:${JSON.stringify(bindGroupLayouts.map(getLayoutId))}`;
  const pipelineLayoutCache = getDeviceCaches(device).pipelineLayouts;
  const cached = pipelineLayoutCache.get(scopedLabel);
  if (cached) {
    return cached;
  }

  const layout = device.createPipelineLayout({
    label,
    bindGroupLayouts,
  });

  pipelineLayoutCache.set(scopedLabel, layout);
  return layout;
}

export function getPipelineBindGroupLayout(pipeline, index = 0) {
  if (!pipeline || typeof pipeline.getBindGroupLayout !== 'function') {
    throw new Error('getPipelineBindGroupLayout requires a GPUComputePipeline');
  }
  const normalizedIndex = Number.isInteger(index) && index >= 0 ? index : 0;
  let layoutsByIndex = pipelineBindGroupLayoutCache.get(pipeline);
  if (!layoutsByIndex) {
    layoutsByIndex = new Map();
    pipelineBindGroupLayoutCache.set(pipeline, layoutsByIndex);
  }
  const cached = layoutsByIndex.get(normalizedIndex);
  if (cached) {
    return cached;
  }
  const layout = pipeline.getBindGroupLayout(normalizedIndex);
  layoutsByIndex.set(normalizedIndex, layout);
  return layout;
}

// ============================================================================
// Pipeline Creation
// ============================================================================


function compareConstantKeys(a, b) {
  return a < b ? -1 : (a > b ? 1 : 0);
}

// Cache keys are private in-memory Map keys and never leave process memory.
function buildPipelineCacheKey(config, registryIdentity, constants, bindGroupLayout, device, sourceIdentity) {
  const source = sourceIdentity ?? getShaderSourceIdentity(config.shaderFile);
  if (source === null) return null;
  let constantsKey = '[]';
  if (constants != null) {
    constantsKey = Object.isFrozen(constants) ? constantKeys.get(constants) : null;
    if (constantsKey == null) {
      constantsKey = JSON.stringify(Object.entries(constants).sort(([a], [b]) => compareConstantKeys(a, b)));
      if (Object.isFrozen(constants)) constantKeys.set(constants, constantsKey);
    }
  }
  return `${getDeviceId(device)}\0${registryIdentity}\0${source}\0${config.entryPoint}\0${constantsKey}\0${bindGroupLayout ? getLayoutId(bindGroupLayout) : 'auto'}`;
}

function resolveConstants(config, constants) {
  const overrides = config.wgslOverrides;
  if (!overrides || Object.keys(overrides).length === 0) {
    return constants;
  }
  if (!constants || Object.keys(constants).length === 0) {
    return { ...overrides };
  }
  return { ...constants, ...overrides };
}

function normalizePipelineConstants(constants) {
  if (!constants) return null;
  const normalized = {};
  for (const [key, value] of Object.entries(constants)) {
    if (typeof value === 'boolean') {
      normalized[key] = value ? 1 : 0;
      continue;
    }
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error(
        `Kernel pipeline constant "${key}" must be a finite number or boolean, got ${typeof value}.`
      );
    }
    normalized[key] = value;
  }
  return normalized;
}

function resolveNormalizedConstants(config, constants) {
  let cacheable = constants == null;
  if (constants && Object.isFrozen(constants)) {
    let staticValues = staticConstantMaps.get(constants);
    if (staticValues === undefined) {
      staticValues = Object.values(Object.getOwnPropertyDescriptors(constants)).every(descriptor => 'value' in descriptor);
      staticConstantMaps.set(constants, staticValues);
    }
    cacheable = staticValues;
  }
  let plans = cacheable ? normalizedConstantPlans.get(config) : null;
  if (!plans && cacheable) {
    plans = { empty: undefined, values: new WeakMap() };
    normalizedConstantPlans.set(config, plans);
  }
  const prepared = constants == null ? plans?.empty : plans?.values.get(constants);
  if (prepared !== undefined) return prepared;
  const resolved = normalizePipelineConstants(resolveConstants(config, constants));
  if (plans) {
    if (resolved) Object.freeze(resolved);
    if (constants == null) plans.empty = resolved;
    else plans.values.set(constants, resolved);
  }
  return resolved;
}

function isPowerOfTwo(value) {
  return Number.isInteger(value) && value > 0 && (value & (value - 1)) === 0;
}

function assertWorkgroupDimensions(operation, variant, workgroupSize, constants, powerOfTwoPolicy) {
  if (powerOfTwoPolicy !== undefined && typeof powerOfTwoPolicy !== 'boolean') {
    throw new Error(`Kernel ${operation}/${variant} workgroupPowerOfTwo must be boolean when declared.`);
  }
  const requirePowerOfTwo = powerOfTwoPolicy !== false;
  const valid = requirePowerOfTwo ? isPowerOfTwo : value => Number.isSafeInteger(value) && value > 0;
  const requirement = requirePowerOfTwo ? 'power-of-two' : 'positive integer';
  if (Array.isArray(workgroupSize) && workgroupSize.some(dim => !valid(dim))) {
    throw new Error(
      `Kernel ${operation}/${variant} requires ${requirement} workgroup size, got [${workgroupSize.join(', ')}]`
    );
  }
  if (!constants) return;
  for (const [key, value] of Object.entries(constants)) {
    if (!key.includes('WORKGROUP_SIZE')) continue;
    if (!valid(value)) {
      throw new Error(`Kernel ${operation}/${variant} requires ${requirement} ${key}, got ${value}`);
    }
  }
}

// The compiled program a request selects: registry overrides and boolean
// constants resolve exactly as createPipeline resolves them.
export function resolvePipelineIdentity(request) {
  const { operation, variant, constants } = request;
  const config = getKernelRegistry().getKernelConfig(operation, variant);
  const constantsPlan = resolveNormalizedConstants(config, constants);
  return {
    operation, variant, shaderFile: config.shaderFile, entryPoint: config.entryPoint,
    constants: constantsPlan === null ? null : { ...constantsPlan },
  };
}

export function getCachedPipeline(
  operation,
  variant,
  constants = null,
  device = getDevice()
) {
  if (!device) {
    return null;
  }
  const registry = getKernelRegistry();
  const config = registry.getKernelConfig(operation, variant);
  const resolvedConstants = resolveNormalizedConstants(config, constants);
  const cacheKey = buildPipelineCacheKey(config, registry.identity, resolvedConstants, null, device);
  const pipelineCache = getDeviceCaches(device).pipelines;
  return pipelineCache.get(cacheKey) || null;
}


export async function getPipelineFast(
  operation,
  variant,
  bindGroupLayout = null,
  constants = null,
  device = getDevice()
) {
  if (!device) {
    throw new Error('Device not initialized');
  }
  const registry = getKernelRegistry();
  const config = registry.getKernelConfig(operation, variant);
  const resolvedConstants = resolveNormalizedConstants(config, constants);
  const pipelineCache = getDeviceCaches(device).pipelines;
  if (bindGroupLayout) {
    const layoutKey = buildPipelineCacheKey(config, registry.identity, resolvedConstants, bindGroupLayout, device);
    const cached = pipelineCache.get(layoutKey);
    if (cached) return cached;
    return createPipeline(operation, variant, bindGroupLayout, constants, device, arguments.length < 5);
  }
  const cacheKey = buildPipelineCacheKey(config, registry.identity, resolvedConstants, null, device);
  const cached = pipelineCache.get(cacheKey);
  if (cached) return cached;
  return createPipeline(operation, variant, null, constants, device, arguments.length < 5);
}


export async function createPipeline(
  operation,
  variant,
  bindGroupLayout = null,
  constants = null,
  device = getDevice(),
  requireCurrentDevice = arguments.length < 5
) {
  if (!device) {
    throw new Error('Device not initialized');
  }

  const registry = getKernelRegistry();
  const config = registry.getKernelConfig(operation, variant);
  const pipelineCache = getDeviceCaches(device).pipelines;
  const pipelineTasks = getDeviceCaches(device).tasks;
  const epoch = getDeviceEpoch();
  const generation = cacheGeneration;
  assertDeviceValid(device, epoch, requireCurrentDevice);
  const resolvedConstants = resolveNormalizedConstants(config, constants);
  const constantsKey = resolvedConstants
    ? Object.entries(resolvedConstants).sort().map(([k, v]) => `${k}=${v}`).join('|')
    : '';
  let cacheKey = buildPipelineCacheKey(config, registry.identity, resolvedConstants, bindGroupLayout, device);

  // Return cached pipeline if available
  if (pipelineCache.has(cacheKey)) {
    return pipelineCache.get(cacheKey);
  }
  const capabilities = {
    hasF16: device.features.has('shader-f16'),
    hasSubgroups: device.features.has('subgroups'),
    // WGSL extensions belong to the GPU provider, not the ambient device.
    wgslLanguageFeatures: [...(globalThis.navigator?.gpu?.wgslLanguageFeatures ?? [])],
  };

  // Verify requirements
  if (!hasRequiredFeatures(config.requires, capabilities, getKernelWgslRequirements(config))) {
    throw new Error(
      `Kernel ${operation}/${variant} requires features: ${[...config.requires, ...getKernelWgslRequirements(config)].join(', ')}`
    );
  }

  assertWorkgroupDimensions(
    operation, variant, config.workgroupSize, resolvedConstants,
    config.variantMetadata?.workgroupPowerOfTwo
  );

  trace.kernels(
    `KernelLayout: ${operation}/${variant} file=${config.shaderFile} entry=${config.entryPoint} ` +
    `workgroup=[${config.workgroupSize.join(',')}] requires=` +
    `${config.requires.length > 0 ? config.requires.join('|') : 'none'}` +
    `${resolvedConstants ? ' constants=' + constantsKey : ''}`
  );

  // Compile or reuse shader module
  let shaderModule;
  try {
    shaderModule = await getShaderModule(device, config.shaderFile, `${operation}_${variant}`);
  } catch (error) {
    // Name the kernel the module was being compiled for; the cause keeps the compiler's report.
    throw new Error(`${error.message} Kernel ${operation}/${variant}, file ${config.shaderFile}, entry point ${config.entryPoint}.`, { cause: error });
  }
  assertDeviceValid(device, epoch, requireCurrentDevice);
  if (generation !== cacheGeneration) throw new Error('Pipeline preparation invalidated by cache reset.');
  cacheKey = buildPipelineCacheKey(config, registry.identity, resolvedConstants, bindGroupLayout, device, getShaderModuleIdentity(shaderModule));
  if (pipelineCache.has(cacheKey)) return pipelineCache.get(cacheKey);
  if (pipelineTasks.has(cacheKey)) return pipelineTasks.get(cacheKey);

  // Create pipeline
  const layoutLabel = bindGroupLayout?.label || `${operation}_${variant}_layout`;

  const pipelineDescriptor = {
    label: `${operation}_${variant}_pipeline${constants ? '_' + constantsKey : ''}`,
    layout: bindGroupLayout
      ? getOrCreatePipelineLayout(layoutLabel, [bindGroupLayout], device)
      : 'auto',
    compute: {
      module: shaderModule,
      entryPoint: config.entryPoint,
      constants: resolvedConstants || undefined,
    },
  };

  const provenance = {
    operation, variant, shaderFile: config.shaderFile,
    shaderHash: getShaderModuleIdentity(shaderModule), entryPoint: config.entryPoint,
    constants: structuredClone(resolvedConstants ?? {}), registryIdentity: registry.identity,
  };
  const task = Promise.resolve().then(async () => {
    assertDeviceValid(device, epoch, requireCurrentDevice);
    let pipeline;
    try {
      pipeline = await device.createComputePipelineAsync(pipelineDescriptor);
    } catch (cause) {
      throw new Error(
        `GPU pipeline creation failed for ${operation}/${variant}: file ${config.shaderFile}, ` +
        `entry point ${config.entryPoint}, source ${provenance.shaderHash}, ` +
        `constants ${JSON.stringify(provenance.constants)}. ${cause?.message ?? String(cause)}`,
        { cause }
      );
    }
    assertDeviceValid(device, epoch, requireCurrentDevice);
    pipelineProvenance.set(pipeline, provenance);
    if (generation === cacheGeneration && pipelineTasks.get(cacheKey) === task) pipelineCache.set(cacheKey, pipeline);
    return pipeline;
  });
  pipelineTasks.set(cacheKey, task);
  try {
    return await task;
  } finally {
    if (pipelineTasks.get(cacheKey) === task) pipelineTasks.delete(cacheKey);
  }
}

// ============================================================================
// Cache Management
// ============================================================================


export function clearPipelineCaches() {
  deviceCaches = new WeakMap();
  cacheGeneration++;
  pipelineBindGroupLayoutCache = new WeakMap();
}


export function getPipelineCacheStats(device = getDevice()) {
  const caches = device ? deviceCaches.get(device) : null;
  return {
    pipelines: caches?.pipelines.size ?? 0,
    bindGroupLayouts: caches?.bindGroupLayouts.size ?? 0,
    pipelineLayouts: caches?.pipelineLayouts.size ?? 0,
  };
}
