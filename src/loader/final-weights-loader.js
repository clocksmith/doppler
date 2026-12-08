import { isNativeGpuBuffer as isGpuBufferInstance } from '../gpu/buffer-identity.js';
import { createRangeBackedWeightBuffer } from './tensors/range-backed-weights.js';
import { getDevice, getKernelCapabilities } from '../gpu/device.js';
import { getRuntimeConfig } from '../config/runtime.js';
import { registerBufferDevice } from '../memory/device-residency.js';
import { QK_K, Q4K_BLOCK_BYTES } from '../config/schema/manifest/quantization.schema.js';
import { loadTensorRange } from './tensors/tensor-reader.js';
import { convertF16ToF32CPU } from './tensors/load-executor.js';
import { getLargeWeightMaxBytes } from './manifest-config.js';


import {
  createWeightBuffer,
  createCpuWeightBuffer,
  createSplitWeightBuffer,
  isWeightBuffer,
  isCpuWeightBuffer,
  isSplitWeightBuffer,
  getWeightDtype,
} from '../gpu/weight-buffer.js';
import { maybeDowncastToF16 } from './weight-downcast.js';
import { getTensorNamesByRole } from './tensors/tensor-role.js';
import { log, trace as debugTrace } from '../debug/index.js';
import { selectRuleValue } from '../rules/rule-registry.js';
import { loadHyperConnectionMixerWeights } from './hyper-connection-loader.js';

// ============================================================================
// Constants
// ============================================================================

const HEAD_GROUP = 'head';
const FINAL_NORM_ROLE = 'norm';
const LM_HEAD_ROLE = 'lm_head';
const EMBEDDING_MODEL_TYPE = 'embedding';
const DENSE_TIED_LM_HEAD_DTYPES = new Set(['F16', 'F32']);
const DIFFUSION_GEMMA_SELF_CONDITIONING_PREFIXES = [
  'model.decoder.self_conditioning',
  'decoder.self_conditioning',
  'self_conditioning',
];

function normalizeLocationDtype(location) {
  return typeof location?.dtype === 'string'
    ? location.dtype.trim().toUpperCase()
    : '';
}

function isDenseTiedLmHeadLocation(location) {
  if (!location || !DENSE_TIED_LM_HEAD_DTYPES.has(normalizeLocationDtype(location))) {
    return false;
  }
  if (location.sourceTransform || location.storage) {
    return false;
  }
  return true;
}

// The source may contain a separately quantized output head even when its
// original model tied endpoint weights. Such a head cannot reuse embeddings.
export function requiresTiedEmbeddingLoad(tensorLocations, tieWordEmbeddings) {
  if (tieWordEmbeddings !== true) return false;
  const heads = getTensorNamesByRole(tensorLocations, LM_HEAD_ROLE, HEAD_GROUP);
  return heads.length === 0 || heads.some(name => isDenseTiedLmHeadLocation(tensorLocations.get(name)));
}

function getLoadedWeightShape(weight) {
  if (isWeightBuffer(weight) || isCpuWeightBuffer(weight) || isSplitWeightBuffer(weight)) {
    return weight.shape;
  }
  return null;
}

function getLoadedWeightLayout(weight) {
  if (isWeightBuffer(weight) || isCpuWeightBuffer(weight) || isSplitWeightBuffer(weight)) {
    return weight.layout;
  }
  return null;
}

function shapesEqual(left, right) {
  if (!Array.isArray(left) || !Array.isArray(right) || left.length !== right.length) {
    return false;
  }
  for (let i = 0; i < left.length; i++) {
    if (left[i] !== right[i]) {
      return false;
    }
  }
  return true;
}

function shouldUseTiedEmbeddingsForLmHead(ctx, loc) {
  if (ctx.tieWordEmbeddings !== true || !ctx.embeddings) {
    return false;
  }
  if (ctx.embeddings instanceof Float32Array || isCpuWeightBuffer(ctx.embeddings)) {
    return false;
  }
  if (!isDenseTiedLmHeadLocation(loc)) {
    return false;
  }

  const embeddingShape = getLoadedWeightShape(ctx.embeddings);
  if (!shapesEqual(loc.shape, embeddingShape)) {
    return false;
  }

  const lmHeadDtype = selectRuleValue('loader', 'weights', 'floatLocationDtype', {
    locationDtype: loc.dtype,
  });
  const embeddingDtype = getWeightDtype(ctx.embeddings);
  if (embeddingDtype !== lmHeadDtype) {
    return false;
  }

  const lmHeadLayout = ctx.resolveWeightLayout(loc);
  const embeddingLayout = getLoadedWeightLayout(ctx.embeddings);
  return embeddingLayout === lmHeadLayout;
}

function isLikelyFinalNormName(name) {
  const lower = String(name || '').toLowerCase();
  if (!lower) return false;
  if (/layers?[._]\d+/.test(lower)) return false;
  if (lower.includes('input_layernorm')) return false;
  if (lower.includes('post_attention_layernorm')) return false;
  if (lower.includes('pre_feedforward_layernorm')) return false;
  if (lower.includes('post_feedforward_layernorm')) return false;

  return (
    lower === 'norm.weight' ||
    lower === 'model.decoder.norm.weight' ||
    lower === 'model.encoder.language_model.norm.weight' ||
    lower.includes('model.norm.weight') ||
    lower.includes('language_model.norm.weight') ||
    lower.includes('model.language_model.norm.weight') ||
    lower.includes('embedding_norm.weight') ||
    lower.includes('model.embedding_norm.weight') ||
    lower.includes('final_layernorm.weight') ||
    lower.includes('final_layer_norm.weight') ||
    lower.includes('norm_f.weight')
  );
}

async function loadFirstExistingTensor(ctx, prefixes, suffixes, options = {}) {
  for (const prefix of prefixes) {
    for (const suffix of suffixes) {
      const tensor = await ctx.loadTensor(`${prefix}.${suffix}`, options.toGPU !== false, true);
      if (tensor) return tensor;
    }
  }
  return null;
}

function wrapFinalNormTensor(ctx, tensor, name, location) {
  if (!isGpuBufferInstance(tensor) || !location?.shape) {
    return tensor;
  }
  const dtype = selectRuleValue('loader', 'weights', 'floatLocationDtype', {
    locationDtype: location.dtype,
  });
  return createWeightBuffer(tensor, dtype, 'row', location.shape, name);
}

async function loadDiffusionGemmaSelfConditioning(ctx) {
  const preNorm = await loadFirstExistingTensor(
    ctx,
    DIFFUSION_GEMMA_SELF_CONDITIONING_PREFIXES,
    ['pre_norm.weight']
  );
  const gateProj = await loadFirstExistingTensor(
    ctx,
    DIFFUSION_GEMMA_SELF_CONDITIONING_PREFIXES,
    ['gate_proj.weight']
  );
  const upProj = await loadFirstExistingTensor(
    ctx,
    DIFFUSION_GEMMA_SELF_CONDITIONING_PREFIXES,
    ['up_proj.weight']
  );
  const downProj = await loadFirstExistingTensor(
    ctx,
    DIFFUSION_GEMMA_SELF_CONDITIONING_PREFIXES,
    ['down_proj.weight']
  );
  const postNorm = await loadFirstExistingTensor(
    ctx,
    DIFFUSION_GEMMA_SELF_CONDITIONING_PREFIXES,
    ['post_norm.weight']
  );

  const anyPresent = preNorm || gateProj || upProj || downProj || postNorm;
  if (!anyPresent) {
    return null;
  }
  const missing = [];
  if (!preNorm) missing.push('pre_norm.weight');
  if (!gateProj) missing.push('gate_proj.weight');
  if (!upProj) missing.push('up_proj.weight');
  if (!downProj) missing.push('down_proj.weight');
  if (missing.length > 0) {
    throw new Error(
      `[Loader] DiffusionGemma self-conditioning weights are incomplete. Missing: ${missing.join(', ')}.`
    );
  }

  return {
    preNorm,
    postNorm,
    gateProj,
    upProj,
    downProj,
  };
}

function shouldLoadDiffusionGemmaSelfConditioning(ctx) {
  return ctx.diffusionGemmaSelfConditioning === true;
}

// ============================================================================
// Main Function
// ============================================================================

export async function loadFinalWeights(ctx) {
  let normOffsetDebugLogged = ctx.normOffsetDebugLogged;

  // Load final norm
  const hyperConnectionMixer = await loadHyperConnectionMixerWeights(ctx);
  const { finalNorm, debugLogged: normDebugLogged } = hyperConnectionMixer
    ? { finalNorm: null, debugLogged: false }
    : await loadFinalNorm(ctx);
  if (normDebugLogged) {
    normOffsetDebugLogged = true;
  }
  const finalNormBias = await loadFinalNormBias(ctx);

  // Load LM head
  const lmHead = await loadLmHead(ctx);
  const lmHeadBias = await loadLmHeadBias(ctx);
  const embeddingPostprocessor = await loadEmbeddingPostprocessor(ctx);
  const diffusionGemmaSelfConditioning = shouldLoadDiffusionGemmaSelfConditioning(ctx)
    ? await loadDiffusionGemmaSelfConditioning(ctx)
    : null;

  return {
    finalNorm,
    hyperConnectionMixer,
    finalNormBias,
    lmHead,
    lmHeadBias,
    embeddingPostprocessor,
    diffusionGemmaSelfConditioning,
    normOffsetDebugLogged,
  };
}

async function loadFinalNormBias(ctx) {
  const tensorName = typeof ctx.finalNormBiasTensor === 'string'
    ? ctx.finalNormBiasTensor.trim()
    : '';
  if (!tensorName) {
    return null;
  }
  const location = ctx.tensorLocations.get(tensorName);
  if (!location) {
    throw new Error(`[Loader] Final norm bias tensor "${tensorName}" is missing from the manifest.`);
  }
  if (!Array.isArray(location.shape) || location.shape.length !== 1) {
    throw new Error(
      `[Loader] Final norm bias tensor "${tensorName}" must be rank 1, got ${JSON.stringify(location.shape)}.`
    );
  }
  return loadCpuFloatTensor(ctx, tensorName, `final norm bias "${tensorName}"`);
}

// ============================================================================
// Final Norm Loading
// ============================================================================

async function loadFinalNorm(ctx) {
  
  let finalNorm = null;
  let debugLogged = false;

  let finalNormNames = getTensorNamesByRole(ctx.tensorLocations, FINAL_NORM_ROLE, HEAD_GROUP);
  if (finalNormNames.length === 0) {
    const legacyCandidates = getTensorNamesByRole(ctx.tensorLocations, FINAL_NORM_ROLE).filter(
      (name) => isLikelyFinalNormName(name)
    );
    if (legacyCandidates.length > 0) {
      finalNormNames = legacyCandidates;
      log.info(
        'Loader',
        '[FinalNorm] Falling back to role-only final norm selection because tensor groups are missing in manifest.'
      );
    }
  }
  if (finalNormNames.length === 0) {
    throw new Error(
      `[Loader] Final norm not found. Expected tensor with role="${FINAL_NORM_ROLE}" and group="${HEAD_GROUP}".`
    );
  }

  for (const name of finalNormNames) {
    const location = ctx.tensorLocations.get(name);
    if (location) {
      const tensor = await ctx.loadTensor(name, true, true);
      finalNorm = wrapFinalNormTensor(ctx, tensor, name, location);
      break;
    }
  }

  if (finalNorm && ctx.needsNormWeightOffset() && !ctx.normOffsetDebugLogged) {
    debugTrace.loader('Final norm uses RMSNorm weight offset (applied at runtime)');
    debugLogged = true;
  }

  if (!finalNorm) {
    throw new Error(
      `[Loader] Final norm not found. Tried: ${finalNormNames.join(', ')}`
    );
  }

  return { finalNorm, debugLogged };
}

// ============================================================================
// LM Head Loading
// ============================================================================

async function loadSplitPackedLmHead(ctx, name, loc) {
  // Use the same signed bytes and the same packed matmul encoding as the
  // single-buffer head. This path cannot replace a dense consumer's weights.
  const plan = ctx.weightRepresentationPlan?.[name];
  if (!plan?.complete || plan.mode !== 'packed-only' || !plan.dtypes.includes('q4k')
    || !['Q4_K', 'Q4_K_M'].includes(loc.dtype) || loc.layout !== 'row'
    || loc.sourceTransform || loc.storage || loc.shape?.length !== 2
    || !ctx.loadShardRange) return null;
  const device = getDevice();
  if (!device) return null;
  const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
  const [rows, columns] = loc.shape;
  if (loc.size <= limit || !Number.isSafeInteger(rows) || rows <= 0
    || !Number.isSafeInteger(columns) || columns <= 0 || columns % QK_K !== 0) return null;
  const rowBytes = columns / QK_K * Q4K_BLOCK_BYTES;
  if (rows * rowBytes !== loc.size) return null;
  const maxBytes = getLargeWeightMaxBytes();
  const rowsPerSection = maxBytes ? Math.floor(maxBytes / rowBytes) : 0;
  if (rowsPerSection < 1) return null;
  // Bound temporary CPU memory independently of the GPU section size.
  const configuredReadBytes = getRuntimeConfig().loading.storage.backend.streaming.readChunkBytes;
  if (!Number.isSafeInteger(configuredReadBytes) || configuredReadBytes < 4) return null;
  const uploadBytes = Math.floor(configuredReadBytes / 4) * 4;
  const sections = [];
  try {
    for (let rowStart = 0; rowStart < rows; rowStart += rowsPerSection) {
      const rowCount = Math.min(rowsPerSection, rows - rowStart);
      const size = rowCount * rowBytes;
      const buffer = device.createBuffer({
        label: `${name}:split:${sections.length}`, size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      sections.push({ buffer, rowStart, rowCount });
      registerBufferDevice(buffer, device);
      for (let offset = 0; offset < size; offset += uploadBytes) {
        const bytes = await loadTensorRange(
          loc, name, rowStart * rowBytes + offset, Math.min(uploadBytes, size - offset), ctx.loadShardRange
        );
        device.queue.writeBuffer(buffer, offset, bytes, 0, bytes.byteLength);
      }
    }
    const result = createSplitWeightBuffer(sections, 'q4k', 'row', loc.shape, name);
    for (const { buffer } of sections) ctx.gpuBuffers.add(buffer);
    return result;
  } catch (error) {
    for (const { buffer } of sections) {
      try { buffer.destroy(); } catch {}
    }
    throw error;
  }
}

async function loadSplitDenseLmHead(ctx, name, loc) {
  const device = getDevice();
  if (!device || !ctx.loadShardRange) return null;
  const sourceDtype = normalizeLocationDtype(loc);
  if (sourceDtype !== 'F16' && sourceDtype !== 'F32') return null;
  if (loc.sourceTransform || loc.storage || loc.shape?.length !== 2) return null;
  if (ctx.resolveWeightLayout(loc) !== 'row') return null;

  const plan = ctx.weightRepresentationPlan?.[name];
  const caps = ctx.gpuCapabilities ?? getKernelCapabilities();
  const targetDtype = plan?.complete
    ? (plan.primaryDtype ?? plan.dtypes?.[0] ?? null)
    : selectRuleValue('loader', 'weights', 'matmulWeightDtype', {
      locationDtype: loc.dtype,
      hasF16: caps?.hasF16 === true,
      isMatmulWeight: true,
      keepF32Weights: Boolean(ctx.keepF32Weights),
    });
  if (targetDtype !== 'f32') return null;

  const [rows, columns] = loc.shape;
  if (!Number.isSafeInteger(rows) || rows <= 0 || !Number.isSafeInteger(columns) || columns <= 0) {
    return null;
  }
  const sourceBytesPerElem = sourceDtype === 'F16' ? 2 : 4;
  const sourceRowBytes = columns * sourceBytesPerElem;
  if (rows * sourceRowBytes !== loc.size) return null;

  const targetRowBytes = columns * 4;
  const materializedBytes = rows * targetRowBytes;
  const maxBytes = getLargeWeightMaxBytes();
  if (!maxBytes || materializedBytes <= maxBytes) return null;

  const maxRowsPerSection = Math.floor(maxBytes / targetRowBytes);
  if (maxRowsPerSection < 1) return null;

  const sectionCount = Math.ceil(rows / maxRowsPerSection);
  const rowsPerSection = Math.ceil(rows / sectionCount);
  const configuredReadBytes = getRuntimeConfig().loading.storage.backend.streaming.readChunkBytes;
  if (!Number.isSafeInteger(configuredReadBytes) || configuredReadBytes < sourceRowBytes) return null;
  const readRowsPerChunk = Math.max(1, Math.floor(configuredReadBytes / sourceRowBytes));

  const sections = [];
  try {
    for (let rowStart = 0; rowStart < rows; rowStart += rowsPerSection) {
      const rowCount = Math.min(rowsPerSection, rows - rowStart);
      const buffer = device.createBuffer({
        label: `${name}:split_f32:${sections.length}`,
        size: rowCount * targetRowBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      sections.push({ buffer, rowStart, rowCount });
      registerBufferDevice(buffer, device);

      for (let localRow = 0; localRow < rowCount; localRow += readRowsPerChunk) {
        const chunkRows = Math.min(readRowsPerChunk, rowCount - localRow);
        const rawBytes = await loadTensorRange(
          loc,
          name,
          (rowStart + localRow) * sourceRowBytes,
          chunkRows * sourceRowBytes,
          ctx.loadShardRange
        );
        if (sourceDtype === 'F16') {
          const aligned = rawBytes.byteOffset % 2 === 0 ? rawBytes : rawBytes.slice();
          const f32Values = convertF16ToF32CPU(
            new Uint16Array(aligned.buffer, aligned.byteOffset, aligned.byteLength / 2)
          );
          device.queue.writeBuffer(
            buffer,
            localRow * targetRowBytes,
            f32Values.buffer,
            f32Values.byteOffset,
            f32Values.byteLength
          );
        } else {
          device.queue.writeBuffer(
            buffer,
            localRow * targetRowBytes,
            rawBytes.buffer,
            rawBytes.byteOffset,
            rawBytes.byteLength
          );
        }
      }
    }
    const result = createSplitWeightBuffer(sections, 'f32', 'row', loc.shape, name);
    for (const { buffer } of sections) ctx.gpuBuffers.add(buffer);
    log.info(
      'Loader',
      `LM head "${name}" stored as split GPU f32 sections ` +
      `(${sections.length} sections, ${rowsPerSection} rows/section, layout=row).`
    );
    return result;
  } catch (error) {
    for (const { buffer } of sections) {
      try { buffer.destroy(); } catch {}
    }
    throw error;
  }
}

async function loadLmHead(ctx) {
  
  let lmHead = null;
  
  let lmHeadName = null;
  
  let lmHeadLoc;
  const modelType = typeof ctx.modelType === 'string'
    ? ctx.modelType.trim().toLowerCase()
    : '';
  const allowMissingLmHead = modelType === EMBEDDING_MODEL_TYPE;

  const lmHeadNames = getTensorNamesByRole(ctx.tensorLocations, LM_HEAD_ROLE, HEAD_GROUP);
  if (lmHeadNames.length === 0 && allowMissingLmHead) {
    debugTrace.loader('Embedding model has no LM head tensor; skipping LM head load.');
    return null;
  }
  if (lmHeadNames.length === 0 && !ctx.tieWordEmbeddings) {
    throw new Error(
      `[Loader] LM head not found. Expected tensor with role="${LM_HEAD_ROLE}" and group="${HEAD_GROUP}".`
    );
  }

  for (const name of lmHeadNames) {
    const loc = ctx.tensorLocations.get(name);
    if (!loc) continue;

    if (shouldUseTiedEmbeddingsForLmHead(ctx, loc)) {
      debugTrace.loader(`Using tied embeddings as dense LM head "${name}" (manifest.tieWordEmbeddings=true)`);
      lmHeadName = name;
      lmHeadLoc = loc;
      lmHead = ctx.embeddings;
      break;
    }

    const splitHead = (await loadSplitPackedLmHead(ctx, name, loc))
      ?? (await loadSplitDenseLmHead(ctx, name, loc));
    if (splitHead) {
      lmHeadName = name;
      lmHeadLoc = loc;
      lmHead = splitHead;
      break;
    }

    const shouldStream = ctx.shouldStreamLargeWeight(name, loc, 'LM head');
    const tensor = shouldStream
      ? (
        createRangeBackedWeightBuffer(ctx, name, loc)
        ?? await ctx.loadTensor(name, false, true)
      )
      : await ctx.loadTensor(name, true, true);
    const tensorShouldStream = shouldStream;

    if (tensorShouldStream && tensor && !(tensor instanceof Float32Array) && !isCpuWeightBuffer(tensor)) {
      throw new Error(
        `[Loader] LM head "${name}" too large for GPU and cannot be loaded on CPU (dtype=${loc.dtype}).`
      );
    }

    if (tensor && (isGpuBufferInstance(tensor) || isWeightBuffer(tensor) || isCpuWeightBuffer(tensor) || isSplitWeightBuffer(tensor) || tensor instanceof Float32Array)) {
      lmHeadName = name;
      lmHeadLoc = loc;
      lmHead = processLmHeadTensor(ctx, tensor, name, loc, tensorShouldStream);
      break;
    }
  }

  // Use tied embeddings as fallback
  if (!lmHead && ctx.embeddings && ctx.tieWordEmbeddings) {
    debugTrace.loader('Using tied embeddings as LM head (manifest.tieWordEmbeddings=true)');
    lmHead = ctx.embeddings;
  } else if (!lmHead && allowMissingLmHead) {
    debugTrace.loader('Embedding model completed without LM head tensor.');
    return null;
  } else if (!lmHead) {
    throw new Error(
      `[Loader] LM head not found. Tried: ${lmHeadNames.join(', ')}`
    );
  }

  // Downcast LM head to F16 if applicable
  if (lmHead && !isCpuWeightBuffer(lmHead)) {
    lmHead = await maybeDowncastLmHead(ctx, lmHead, lmHeadName, lmHeadLoc);
  }

  return lmHead;
}

async function loadLmHeadBias(ctx) {
  const tensorName = typeof ctx.lmHeadBiasTensor === 'string'
    ? ctx.lmHeadBiasTensor.trim()
    : '';
  if (!tensorName) {
    return null;
  }
  const location = ctx.tensorLocations.get(tensorName);
  if (!location) {
    throw new Error(`[Loader] LM head bias tensor "${tensorName}" is missing from the manifest.`);
  }
  if (!Array.isArray(location.shape) || location.shape.length !== 1) {
    throw new Error(
      `[Loader] LM head bias tensor "${tensorName}" must be rank 1, got ${JSON.stringify(location.shape)}.`
    );
  }
  return loadCpuFloatTensor(ctx, tensorName, `LM head bias "${tensorName}"`);
}

async function loadEmbeddingPostprocessor(ctx) {
  const config = ctx.embeddingPostprocessor;
  if (config == null) {
    return null;
  }

  const projections = [];
  for (const projection of config.projections) {
    const weightTensor = String(projection?.weightTensor || '').trim();
    if (!weightTensor) {
      throw new Error('[Loader] Embedding postprocessor projection is missing weightTensor.');
    }
    const weight = await loadCpuFloatTensor(
      ctx,
      weightTensor,
      `embedding postprocessor weight "${weightTensor}"`
    );
    const biasTensor = projection?.biasTensor == null
      ? null
      : String(projection.biasTensor).trim();
    const bias = biasTensor
      ? await loadCpuFloatTensor(
        ctx,
        biasTensor,
        `embedding postprocessor bias "${biasTensor}"`
      )
      : null;
    projections.push({
      weightTensor,
      biasTensor: biasTensor || null,
      inputSize: projection.inputSize,
      outputSize: projection.outputSize,
      activation: projection.activation,
      weight,
      bias,
    });
  }

  return {
    poolingMode: config.poolingMode,
    includePrompt: config.includePrompt,
    projections,
    normalize: config.normalize,
  };
}

async function loadCpuFloatTensor(ctx, tensorName, label) {
  const tensor = await ctx.loadTensor(tensorName, false, true);
  if (tensor == null) {
    throw new Error(`[Loader] Missing ${label}.`);
  }
  if (tensor instanceof Float32Array) {
    return tensor;
  }
  throw new Error(`[Loader] ${label} must decode to Float32Array on CPU.`);
}

function processLmHeadTensor(ctx, tensor, name, loc, shouldStream) {
  if (isSplitWeightBuffer(tensor)) {
    return tensor;
  }

  if (isCpuWeightBuffer(tensor)) {
    log.warn('Loader', `LM head stored on CPU via range-backed source (layout=${tensor.layout})`);
    return tensor;
  }

  // Float32Array streaming path
  if (tensor instanceof Float32Array && shouldStream) {
    const layout = ctx.resolveWeightLayout(loc);
    
    const dtype = selectRuleValue('loader', 'weights', 'floatLocationDtype', {
      locationDtype: loc.dtype,
    });
    const result = createCpuWeightBuffer(tensor, dtype, layout, loc.shape, name);
    log.warn('Loader', `LM head stored on CPU for chunked matmul (layout=${layout})`);
    return result;
  }

  // Raw GPUBuffer - wrap with dtype/layout metadata
  if (isGpuBufferInstance(tensor) && loc.shape && loc.shape.length === 2) {
    const layout = ctx.resolveWeightLayout(loc);
    
    const dtype = selectRuleValue('loader', 'weights', 'floatLocationDtype', {
      locationDtype: loc.dtype,
    });
    const wrapped = createWeightBuffer(tensor, dtype, layout, loc.shape, name);
    log.info('Loader', `Wrapped lm_head as WeightBuffer (layout=${layout}, dtype=${dtype})`);
    return wrapped;
  }

  return tensor;
}

async function maybeDowncastLmHead(ctx, lmHead, lmHeadName, lmHeadLoc) {
  if (ctx.weightRepresentationPlan?.[lmHeadName]?.complete) return lmHead;
  // Check if tied to embeddings (skip downcast to avoid double-processing)
  const tiedToEmbeddings =
    lmHead === ctx.embeddings ||
    (isWeightBuffer(lmHead) && isWeightBuffer(ctx.embeddings) && lmHead.buffer === ctx.embeddings.buffer) ||
    (isGpuBufferInstance(lmHead) && isWeightBuffer(ctx.embeddings) && lmHead === ctx.embeddings.buffer);

  if (tiedToEmbeddings) {
    return lmHead;
  }

  // Can't downcast Float32Array or CpuWeightBuffer
  if (lmHead instanceof Float32Array || isCpuWeightBuffer(lmHead) || isSplitWeightBuffer(lmHead)) {
    return lmHead;
  }

  // Get current dtype
  const dtype = isWeightBuffer(lmHead)
    ? lmHead.dtype
    : selectRuleValue('loader', 'weights', 'floatLocationDtype', {
      locationDtype: lmHeadLoc?.dtype,
    });

  // Skip if not F32
  if (dtype !== 'f32') {
    return lmHead;
  }

  // Get buffer for downcast
  const buffer = isWeightBuffer(lmHead) ? lmHead.buffer : lmHead;
  if (!isGpuBufferInstance(buffer)) {
    return lmHead;
  }

  const elems = buffer.size / 4;

  // Attempt downcast
  const result = await maybeDowncastToF16(lmHead, {
    label: lmHeadName ?? 'lm_head',
    keepF32: ctx.keepF32Weights,
    dtype,
    shape: isWeightBuffer(lmHead)
      ? Array.from(lmHead.shape)
      : (lmHeadLoc?.shape ?? [elems]),
    layout: isWeightBuffer(lmHead)
      ? lmHead.layout
      : (lmHeadLoc ? ctx.resolveWeightLayout(lmHeadLoc) : 'row'),
  });

  if (result?.wasDowncast && result.newBuffer) {
    ctx.gpuBuffers.add(result.newBuffer);
    return  (result.buffer);
  }

  return lmHead;
}
