import { isPlainObject } from "../../../../formats/plain-object.js";
import { getDevice, getDeviceLimits, getKernelCapabilities } from "../../../../gpu/device.js";
import { scopeKVCacheLayerRange, scopeKVCacheLayerIndices, resolveKVCacheLayerCount } from "../../../kv-cache/layer-range.js";
import { KVCache } from "../../../kv-cache/base.js";
import { SlidingWindowKVCache } from "../../../kv-cache/sliding-window.js";
import { TieredKVCache } from "../../../kv-cache/tiered.js";
import { BasisDecomposedPagedCache } from "../../../kv-cache/basis-decomposed-paged.js";
import { QuantizedKVCache } from "../../../kv-cache/quantized.js";
import { MixedGeometryKVCache } from "../../../kv-cache/mixed-geometry.js";
import { retainTurboQuantSharedBuffers } from "../../../../gpu/kernels/turboquant-codebook.js";
import { getKernelConfig } from "../../../../gpu/kernels/kernel-configs.js";
import { selectRuleValue as selectKernelRuleValue } from "../../../../gpu/kernels/rule-registry.js";
import { log } from "../../../../debug/index.js";
import { getRuntimeConfig } from "../../../../config/runtime.js";
import { PAGED_LAYOUT_SEQ_LEN_THRESHOLD } from "../../../../config/schema/index.js";
import { requireDeclaredKVMaxSeqLen } from "../../../../config/schema/execution/kvcache.schema.js";
import { selectRuleValue } from "../../../../rules/rule-registry.js";
import { hasLinearAttentionLayers } from "../linear-attention/linear-attention.js";
import { assertScheduleSlotGeometry, isConvLayerType, isSlidingLayerType } from "../../../../config/schema/execution/execution-schedule.schema.js";
import { requirePositiveInteger, requireText } from '../../../../formats/require-value.js';

function isRuntimeInferenceConfigInput(value) {
  if (!isPlainObject(value)) {
    return false;
  }
  return Object.prototype.hasOwnProperty.call(value, 'session')
    || Object.prototype.hasOwnProperty.call(value, 'kvcache')
    || Object.prototype.hasOwnProperty.call(value, 'compute')
    || Object.prototype.hasOwnProperty.call(value, 'batching')
    || Object.prototype.hasOwnProperty.call(value, 'generation')
    || Object.prototype.hasOwnProperty.call(value, 'kernelPath')
    || Object.prototype.hasOwnProperty.call(value, 'pipeline');
}

function resolveRuntimeKVConfig(runtimeInput) {
  if (runtimeInput != null && !isRuntimeInferenceConfigInput(runtimeInput)) {
    return runtimeInput;
  }
  const runtimeInference = runtimeInput ?? getRuntimeConfig().inference;
  if (runtimeInference?.session?.kvcache) {
    return runtimeInference.session.kvcache;
  }
  throw new Error(
    'runtime.inference.session.kvcache is required for live KV cache creation. ' +
    'Top-level runtime.inference.kvcache is not supported on the live path.'
  );
}

function assertSupportedTurboQuantProdFlag(prodMode, label) {
  if (prodMode !== true) {
    return;
  }
  throw new Error(
    `${label}=true is disabled until TurboQuant prodMode first-token divergence is fixed on both headDim=64 and headDim=256. ` +
    'Use ordinary f16 decode (default) or experimental "turboquant" (prodMode=false).'
  );
}

function assertSupportedTurboQuantMode(mode, label) {
  const normalized = String(mode ?? '').trim().toLowerCase();
  if (normalized === 'turboquant-prod') {
    throw new Error(
      `${label}="turboquant-prod" is disabled until first-token divergence is fixed on both headDim=64 and headDim=256. ` +
      'Use ordinary f16 decode (default) or experimental "turboquant" (prodMode=false).'
    );
  }
  if (normalized !== 'turboquant-outlier') {
    return;
  }
  throw new Error(
    `${label}="turboquant-outlier" is not supported yet. ` +
    'TurboQuant outlier high-precision buffers and decode kernels are not wired end to end; ' +
    'use ordinary f16 decode (default) or experimental "turboquant" (prodMode=false).'
  );
}

function hasFullAttentionLayers(layerTypes) {
  if (!Array.isArray(layerTypes) || layerTypes.length === 0) {
    return false;
  }
  return layerTypes.some((layerType) => !isSlidingLayerType(layerType));
}

function resolveContiguousKVPolicy(modelConfig) {
  if (modelConfig.causalAttention === false) {
    return {
      forceContiguousKVCache: true,
      reason: 'notCausal',
    };
  }
  if (hasFullAttentionLayers(modelConfig.layerTypes)) {
    return {
      forceContiguousKVCache: true,
      reason: 'layerPattern',
    };
  }
  if (modelConfig.layerTypes == null && modelConfig.slidingWindow == null) {
    return {
      forceContiguousKVCache: true,
      reason: 'slidingWindow',
    };
  }
  return {
    forceContiguousKVCache: false,
    reason: 'none',
  };
}

function layerOwnsNoAttentionKV(layerType) {
  return hasLinearAttentionLayers([layerType]) || isConvLayerType(layerType);
}

function usesMixedGeometryKVCache(modelConfig) {
  if (!modelConfig || typeof modelConfig !== 'object') {
    return false;
  }
  const schedule = modelConfig.executionSchedule ?? null;
  if (schedule && schedule.kind === 'fixed-loop') {
    return true;
  }
  if (schedule && schedule.stateSlotCount !== modelConfig.numLayers) {
    return true;
  }
  const hasMixedAttentionGeometry = Number.isFinite(modelConfig.globalHeadDim)
    && modelConfig.globalHeadDim > 0
    && modelConfig.globalHeadDim !== modelConfig.headDim;
  const hasSharedKvLayers = Number.isFinite(modelConfig.numKvSharedLayers)
    && modelConfig.numKvSharedLayers > 0;
  const hasExplicitLayerTypes = Array.isArray(modelConfig.layerTypes)
    && modelConfig.layerTypes.length === modelConfig.numLayers;
  return hasExplicitLayerTypes && (hasMixedAttentionGeometry || hasSharedKvLayers);
}

function resolveMixedGeometrySlidingLayerLayout(modelConfig) {
  const diffusionGemmaContract = modelConfig?.diffusionGemma ?? null;
  if (diffusionGemmaContract == null) {
    // A ring holds one window, too few keys for a prefill of more than one token past it. Only the
    // fixed-loop executor adds the chunk's own keys to the ring.
    return modelConfig?.executionSchedule?.kind === 'fixed-loop' ? 'ring' : 'contiguous';
  }
  if (diffusionGemmaContract.decoderCacheMode === 'encoder-kv-readonly-canvas-concat') {
    return 'contiguous';
  }
  throw new Error(
    `Unsupported DiffusionGemma decoderCacheMode="${String(diffusionGemmaContract.decoderCacheMode)}" ` +
    'for mixed-geometry KV cache.'
  );
}

function getRequiredKernelMaxKVLen(operation, variant, label) {
  const config = getKernelConfig(operation, variant);
  const maxKVLen = config.variantMetadata?.maxKVLen;
  if (!Number.isFinite(maxKVLen) || maxKVLen <= 0) {
    throw new Error(`${label} kernel "${variant}" is missing variantMetadata.maxKVLen.`);
  }
  return maxKVLen;
}

function resolveTieredRequestedQuantMode(runtimeKV) {
  const tiering = requirePlainObject(
    runtimeKV?.tiering,
    'runtime.inference.session.kvcache.tiering'
  );
  const tieringMode = requireText(
    tiering.mode,
    'runtime.inference.session.kvcache.tiering.mode'
  ).toLowerCase();
  assertSupportedTurboQuantMode(tieringMode, 'runtime.inference.session.kvcache.tiering.mode');
  const compression = requirePlainObject(
    tiering.compression,
    'runtime.inference.session.kvcache.tiering.compression'
  );
  const compressionMode = requireText(
    compression.mode,
    'runtime.inference.session.kvcache.tiering.compression.mode'
  ).toLowerCase();
  assertSupportedTurboQuantMode(
    compressionMode,
    'runtime.inference.session.kvcache.tiering.compression.mode'
  );
  const gating = requirePlainObject(
    tiering.gating,
    'runtime.inference.session.kvcache.tiering.gating'
  );
  const gatingMode = requireText(
    gating.mode,
    'runtime.inference.session.kvcache.tiering.gating.mode'
  ).toLowerCase();
  if (gatingMode === 'force-off') {
    return 'none';
  }
  assertSupportedTurboQuantProdFlag(
    compression.prodMode,
    'runtime.inference.session.kvcache.tiering.compression.prodMode'
  );
  return compressionMode;
}

function resolveContiguousRequestedQuantMode(runtimeKV) {
  const quantization = requirePlainObject(
    runtimeKV?.quantization,
    'runtime.inference.session.kvcache.quantization'
  );
  const quantMode = requireText(
    quantization.mode,
    'runtime.inference.session.kvcache.quantization.mode'
  ).toLowerCase();
  assertSupportedTurboQuantMode(
    quantMode,
    'runtime.inference.session.kvcache.quantization.mode'
  );
  assertSupportedTurboQuantProdFlag(
    quantization.prodMode,
    'runtime.inference.session.kvcache.quantization.prodMode'
  );
  return quantMode;
}

// Refused at load, because an answer would otherwise end with an error once it passes the limit.
function assertCacheFitsKernel(label, cacheMaxSeqLen, operation, variant) {
  const maxKVLen = getRequiredKernelMaxKVLen(operation, variant, label);
  if (cacheMaxSeqLen > maxKVLen) {
    throw new Error(`${label} requires maxSeqLen <= ${maxKVLen}; got ${cacheMaxSeqLen}.`);
  }
}

function assertCacheKernelSupport(modelConfig, cacheLayout, cacheMaxSeqLen, runtimeKV) {
  if (cacheLayout === 'contiguous-quantized') {
    if (modelConfig.headDim > 256) {
      throw new Error(
        `Contiguous quantized KV cache requires headDim <= 256; got ${modelConfig.headDim}.`
      );
    }
    const quantMode = resolveContiguousRequestedQuantMode(runtimeKV);
    const variant = selectKernelRuleValue('attention', 'contiguousQuantVariant', { mode: quantMode });
    const maxKVLen = getRequiredKernelMaxKVLen(
      'attention_contiguous_quant',
      variant,
      'Contiguous quant attention'
    );
    if (cacheMaxSeqLen > maxKVLen) {
      throw new Error(
        `Contiguous quantized KV cache requires maxSeqLen <= ${maxKVLen}; got ${cacheMaxSeqLen}.`
      );
    }
    return;
  }

  if (cacheLayout === 'bdpa') {
    assertCacheFitsKernel('BDPA KV cache', cacheMaxSeqLen, 'attention_bdpa', 'decode_bdpa_f16');
    return;
  }

  if (cacheLayout !== 'tiered') {
    return;
  }

  const coldQuantMode = resolveTieredRequestedQuantMode(runtimeKV);
  if (coldQuantMode === 'none') {
    for (const useF16 of [true, false]) {
      assertCacheFitsKernel('Tiered KV cache', cacheMaxSeqLen, 'attention_tiered',
        selectKernelRuleValue('attention', 'tieredVariant', { useF16 }));
    }
    return;
  }
  if (modelConfig.headDim > 256) {
    throw new Error(
      `Tiered quantized KV cache requires headDim <= 256; got ${modelConfig.headDim}.`
    );
  }
  const variant = selectKernelRuleValue('attention', 'tieredQuantVariant', { mode: coldQuantMode });
  const maxKVLen = getRequiredKernelMaxKVLen(
    'attention_tiered_quant',
    variant,
    'Tiered quant attention'
  );
  if (cacheMaxSeqLen > maxKVLen) {
    throw new Error(
      `Tiered quantized KV cache requires maxSeqLen <= ${maxKVLen}; got ${cacheMaxSeqLen}.`
    );
  }
}

// ============================================================================
// KV Cache Setup
// ============================================================================

export function createKVCache(modelConfig, useGPU, debug = false, runtimeConfig, layerRange = null) {
  const schedule = modelConfig?.executionSchedule ?? null;
  const isFixedLoopSchedule = schedule?.kind === 'fixed-loop';
  const effectiveSlotCount = isFixedLoopSchedule ? schedule.stateSlotCount : modelConfig.numLayers;
  let allocatedLayerCount = resolveKVCacheLayerCount(effectiveSlotCount, layerRange);
  if (modelConfig?.decodeStrategy === 'replay-prefill') {
    throw new Error(
      'Live KV cache creation is not supported for models that require replay-prefill decode. ' +
      'Skip createKVCache() when the model config does not resolve explicit layerTypes for mixed-geometry/shared-KV decode.'
    );
  }
  const runtimeKV = resolveRuntimeKVConfig(runtimeConfig);
  const requiresMixedGeometryKVCache = usesMixedGeometryKVCache(modelConfig);
  if (layerRange !== null && requiresMixedGeometryKVCache) {
    throw new Error('Resident partition KV cache does not support mixed geometry or shared KV layers.');
  }
  // Linear attention and short-convolution layers own recurrent or convolution
  // state, not per-token attention keys/values. Keep mixed geometry/shared-KV
  // ownership unchanged; its source-layer mapping is a separate cache contract.
  let allocatedLayerIndices = null;
  if (!requiresMixedGeometryKVCache && Array.isArray(modelConfig.layerTypes)
    && modelConfig.layerTypes.some(layerOwnsNoAttentionKV)) {
    if (modelConfig.layerTypes.length !== modelConfig.numLayers) {
      throw new Error('Hybrid KV allocation requires explicit types for every model layer.');
    }
    const firstLayer = layerRange === null ? 0 : layerRange[0];
    allocatedLayerIndices = Array.from({ length: allocatedLayerCount }, (_, index) => firstLayer + index)
      .filter(layer => !layerOwnsNoAttentionKV(modelConfig.layerTypes[layer]));
    allocatedLayerCount = allocatedLayerIndices.length;
  }
  const contiguousKVPolicy = resolveContiguousKVPolicy(modelConfig);
  const forceContiguousKVCache = contiguousKVPolicy.forceContiguousKVCache;
  const modelMaxSeqLen = modelConfig.maxSeqLen;
  if (!Number.isFinite(modelMaxSeqLen) || modelMaxSeqLen <= 0) {
    throw new Error('Model config is missing maxSeqLen.');
  }
  let slidingWindow = modelConfig.slidingWindow;

  // The session KV limit is declared, never defaulted: a runtime profile or
  // override wins over the manifest's inference.session.kvcache.maxSeqLen
  // (merged by applyModelBatchingRuntimeDefaults). The model context caps it.
  const declaredMaxSeqLen = requireDeclaredKVMaxSeqLen(runtimeKV.maxSeqLen);
  let cacheMaxSeqLen = Math.min(modelMaxSeqLen, declaredMaxSeqLen);

  
  let cacheLayout = runtimeKV.layout;
  if (!cacheLayout) {
    throw new Error('runtime.inference.session.kvcache.layout is required.');
  }
  if (cacheLayout === 'tiered' && !runtimeKV.tiering) {
    throw new Error('runtime.inference.session.kvcache.tiering is required for tiered layout.');
  }
  const tieringMode = runtimeKV.tiering?.mode;
  if (tieringMode == null) {
    throw new Error('runtime.inference.session.kvcache.tiering.mode is required.');
  }
  let layoutSource = 'runtime';
  if (tieringMode !== 'off' && cacheLayout !== 'tiered') {
    if (cacheLayout !== 'contiguous') {
      throw new Error('runtime.inference.session.kvcache.layout must be "tiered" when tiering.mode is enabled.');
    }
    cacheLayout = 'tiered';
    layoutSource = 'tiering';
  }
  if (!forceContiguousKVCache && cacheLayout === 'contiguous' && cacheMaxSeqLen >= PAGED_LAYOUT_SEQ_LEN_THRESHOLD) {
    cacheLayout = 'paged';
    layoutSource = 'threshold';
  }
  const quantMode = resolveContiguousRequestedQuantMode(runtimeKV);
  if (forceContiguousKVCache && cacheLayout === 'contiguous' && quantMode !== 'none') {
    cacheLayout = 'contiguous-quantized';
    layoutSource = 'quantization';
  }
  if (forceContiguousKVCache && cacheLayout === 'paged') {
    throw new Error(
      'Paged KV cache layout is not supported for models with full-attention layers. ' +
      'Set runtime.inference.session.kvcache.layout to "contiguous" instead.'
    );
  }
  if (layerRange !== null && cacheLayout !== 'contiguous') {
    throw new Error(`Resident partition KV cache requires resolved contiguous layout; got ${cacheLayout}.`);
  }
  if (requiresMixedGeometryKVCache) {
    if (cacheLayout !== 'contiguous') {
      throw new Error(
        `Mixed-geometry incremental KV cache requires layout="contiguous"; got "${cacheLayout}". ` +
        'Disable tiering and quantized KV cache for this model.'
      );
    }
    if (runtimeKV.tiering?.mode != null && runtimeKV.tiering.mode !== 'off') {
      throw new Error(
        `Mixed-geometry incremental KV cache requires tiering.mode="off"; got "${runtimeKV.tiering.mode}".`
      );
    }
    if (resolveContiguousRequestedQuantMode(runtimeKV) !== 'none') {
      throw new Error(
        'Mixed-geometry incremental KV cache does not support contiguous quantization yet. ' +
        'Set runtime.inference.session.kvcache.quantization.mode="none".'
      );
    }
    if (!useGPU) {
      throw new Error(
        'Mixed-geometry incremental KV cache requires GPU execution. ' +
        'Use a WebGPU-capable surface.'
      );
    }
  }
  if (debug && cacheLayout !== runtimeKV.layout) {
    log.debug('Pipeline', `KV cache layout override: ${runtimeKV.layout} -> ${cacheLayout} (${layoutSource})`);
  }

  // Sliding-window attention only needs a bounded KV cache on contiguous layouts.
  if (slidingWindow && Number.isFinite(slidingWindow) && slidingWindow > 0) {
    if (runtimeKV.windowSize > 0) {
      slidingWindow = Math.min(slidingWindow, runtimeKV.windowSize);
    }
    if (!forceContiguousKVCache && cacheLayout !== 'paged' && cacheLayout !== 'tiered') {
      cacheMaxSeqLen = Math.min(cacheMaxSeqLen, slidingWindow);
    }
  }

  // Use f16 KV cache when supported to reduce VRAM.
  // For models with attention logit softcapping, allow forcing F32 via runtime config
  // to avoid precision issues in attention. See: https://github.com/ggerganov/llama.cpp/issues/8853
  const gpuCaps = getKernelCapabilities();
  // Use config value directly instead of model detection flag (manifest-first architecture)
  // Check > 0 to allow explicit "disabled" encoding as 0 or null
  const attnSoftcap = modelConfig.attnLogitSoftcapping;
  const hasAttnSoftcapping = attnSoftcap != null && attnSoftcap > 0;
  const forceF32Softcap = runtimeKV.forceF32Softcap === true;
  const forceF32KV = hasAttnSoftcapping && forceF32Softcap;
  
  const kvDtype = selectRuleValue('inference', 'dtype', 'kvCacheDtype', {
    requested: runtimeKV.kvDtype,
    useGPU,
    hasF16: gpuCaps.hasF16,
    forceF32: forceF32KV,
  });
  if (forceF32KV && debug) {
    log.debug('Pipeline', `Forcing F32 KV cache (attnLogitSoftcapping=${modelConfig.attnLogitSoftcapping}, forceF32Softcap=true)`);
  }
  if (cacheLayout === 'tiered' && kvDtype !== 'f16') {
    throw new Error('Tiered KV cache requires kvDtype="f16" (no f32 tiered kernels yet).');
  }
  if (cacheLayout === 'contiguous-quantized' && kvDtype !== 'f16') {
    throw new Error('Contiguous quantized KV cache requires kvDtype="f16".');
  }
  if (cacheLayout === 'contiguous-quantized' && !useGPU) {
    throw new Error('Contiguous quantized KV cache requires GPU.');
  }

  if (useGPU && (cacheLayout === 'paged' || cacheLayout === 'tiered' || cacheLayout === 'bdpa' || cacheLayout === 'contiguous-quantized')) {
    const limits = getDeviceLimits();
    if (limits) {
      const maxLayerHeadDim = Math.max(
        modelConfig.headDim,
        Number.isFinite(modelConfig.globalHeadDim) && modelConfig.globalHeadDim > 0
          ? modelConfig.globalHeadDim
          : modelConfig.headDim
      );
      const bytesPerToken = modelConfig.numKVHeads * maxLayerHeadDim * (kvDtype === 'f16' ? 2 : 4);
      const maxByBinding = Math.floor(limits.maxStorageBufferBindingSize / bytesPerToken);
      const maxByBuffer = Math.floor(limits.maxBufferSize / bytesPerToken);
      const fallbackMax = Number.isFinite(runtimeKV.gpuPagedFallbackMaxSeqLen) && runtimeKV.gpuPagedFallbackMaxSeqLen > 0
        ? runtimeKV.gpuPagedFallbackMaxSeqLen
        : Infinity;
      const limitMax = Math.min(maxByBinding, maxByBuffer, fallbackMax);
      if (!Number.isFinite(limitMax) || limitMax <= 0) {
        throw new Error('KV cache maxSeqLen exceeds device buffer limits.');
      }
      if (Number.isFinite(limitMax) && limitMax > 0 && limitMax < cacheMaxSeqLen) {
        log.warn(
          'Pipeline',
          `KV cache maxSeqLen capped ${cacheMaxSeqLen} -> ${limitMax} (layout=${cacheLayout}, limit=${limits.maxStorageBufferBindingSize}).`
        );
        cacheMaxSeqLen = limitMax;
      }
    }
  }

  assertCacheKernelSupport(modelConfig, cacheLayout, cacheMaxSeqLen, runtimeKV);

  
	  const cacheConfig = {
	    numLayers: allocatedLayerCount,
	    numHeads: modelConfig.numKVHeads,
	    headDim: modelConfig.headDim,
	    maxSeqLen: cacheMaxSeqLen,
	    useGPU,
	    layout: cacheLayout,
	    kvDtype,
	    bdpaVocabSize: runtimeKV.bdpaVocabSize,
	    pageSize: runtimeKV.pageSize,
	  };

  
  let kvCache;

  if (requiresMixedGeometryKVCache) {
    const slotLayerTypes = isFixedLoopSchedule
      ? [...schedule.slotLayerTypes]
      : modelConfig.layerTypes;
    const slidingLayerLayout = resolveMixedGeometrySlidingLayerLayout(modelConfig);
    if (isFixedLoopSchedule) {
      assertScheduleSlotGeometry(schedule, {
        stateSlotCount: schedule.stateSlotCount,
        slidingSlots: schedule.expectedSlotCounts?.sliding ?? schedule.slidingSlotCount,
        fullSlots: schedule.expectedSlotCounts?.full ?? schedule.fullSlotCount,
        requireSlidingRing: schedule.slidingSlotCount > 0 && slidingLayerLayout === 'ring',
      });
    }
    kvCache = new MixedGeometryKVCache({
      ...cacheConfig,
      numLayers: isFixedLoopSchedule ? schedule.stateSlotCount : cacheConfig.numLayers,
      numHeads: modelConfig.numKVHeads,
      globalNumHeads: modelConfig.numGlobalKVHeads ?? modelConfig.numKVHeads,
      globalHeadDim: modelConfig.globalHeadDim ?? null,
      slidingWindow,
      slidingLayerLayout,
      layerTypes: slotLayerTypes,
    });
    if (isFixedLoopSchedule) {
      const summary = kvCache.getSlotGeometrySummary();
      const expectedRing = schedule.expectedSlotCounts?.sliding ?? schedule.slidingSlotCount;
      const expectedFull = schedule.expectedSlotCounts?.full ?? schedule.fullSlotCount;
      if (
        summary.totalSlots !== schedule.stateSlotCount
        || summary.ringSlots !== expectedRing
        || summary.contiguousSlots !== expectedFull
      ) {
        kvCache.destroy();
        throw new Error(
          `Pre-load KV slot geometry assertion failed: allocated ${summary.totalSlots} slots ` +
          `(${summary.ringSlots} ring, ${summary.contiguousSlots} contiguous), ` +
          `expected ${schedule.stateSlotCount} (${expectedRing} ring, ${expectedFull} contiguous).`
        );
      }
    }
  } else if (modelConfig.slidingWindow && !forceContiguousKVCache && cacheLayout !== 'paged' && cacheLayout !== 'tiered' && cacheLayout !== 'bdpa') {
    kvCache = new SlidingWindowKVCache({
      ...cacheConfig,
      windowSize: slidingWindow ?? modelConfig.slidingWindow,
    });
  } else if (cacheLayout === 'bdpa') {
    kvCache = new BasisDecomposedPagedCache({
      ...cacheConfig,
    });
  } else if (cacheLayout === 'tiered') {
    kvCache = new TieredKVCache({
      ...cacheConfig,
      tiering: runtimeKV.tiering,
    });
  } else if (cacheLayout === 'contiguous-quantized') {
    const quantCfg = requirePlainObject(
      runtimeKV.quantization,
      'runtime.inference.kvcache.quantization'
    );
    const bitWidth = requirePositiveInteger(
      quantCfg.bitWidth,
      'runtime.inference.kvcache.quantization.bitWidth'
    );
    const qCache = new QuantizedKVCache({
      ...cacheConfig,
      quantMode,
      bitWidth,
      prodMode: quantCfg.prodMode === true,
    });
    const device = getDevice();
    qCache.setSharedBuffers(retainTurboQuantSharedBuffers(device, {
      headDim: modelConfig.headDim,
      bitWidth,
      prodMode: quantCfg.prodMode === true,
    }));
    kvCache = qCache;
  } else {
    kvCache = new KVCache(cacheConfig);
  }

  // Diagnostic logging: actual vs requested KV cache parameters
  const requestedKvDtype = runtimeKV.kvDtype ?? 'unset';
  const requestedMaxSeqLen = declaredMaxSeqLen;
  const actualKvDtype = kvDtype;
  const actualMaxSeqLen = cacheMaxSeqLen;

  if (requestedKvDtype !== 'unset' && requestedKvDtype !== actualKvDtype) {
    log.warn(
      'Pipeline',
      `KV cache kvDtype mismatch: requested=${requestedKvDtype}, actual=${actualKvDtype} ` +
      `(rule-based resolution may have changed the dtype due to GPU capabilities or softcap policy)`
    );
  }
  if (requestedMaxSeqLen !== actualMaxSeqLen) {
    log.debug(
      'Pipeline',
      `KV cache maxSeqLen adjusted: requested=${requestedMaxSeqLen}, actual=${actualMaxSeqLen}`
    );
  }

  log.info(
    'Pipeline',
    `KV cache allocated: kvDtype=${actualKvDtype}, maxSeqLen=${actualMaxSeqLen}, ` +
    `layout=${cacheLayout}, modelMaxSeqLen=${modelMaxSeqLen}, ` +
    `requestedKvDtype=${requestedKvDtype}, requestedMaxSeqLen=${requestedMaxSeqLen}`
  );

  if (debug) {
    if (contiguousKVPolicy.reason === 'layerPattern') {
      log.debug('Pipeline', 'Layer pattern includes full-attention layers; paged layout blocked, contiguous enforced.');
    } else if (contiguousKVPolicy.reason === 'slidingWindow') {
      log.debug('Pipeline', 'Model declares attention.slidingWindow=null without explicit layerTypes; treating KV layout as contiguous-compatible.');
    }
    const isSliding = kvCache instanceof SlidingWindowKVCache;
    log.debug('Pipeline', `KV cache: type=${kvCache?.constructor?.name || 'unknown'}, kvDtype=${kvCache.kvDtype}, layout=${kvCache.layout}, maxSeqLen=${kvCache.maxSeqLen}, windowSize=${isSliding ? kvCache.windowSize : null}`);
  }

  if (allocatedLayerIndices !== null) return scopeKVCacheLayerIndices(kvCache, allocatedLayerIndices);
  return layerRange === null ? kvCache : scopeKVCacheLayerRange(kvCache, layerRange[0]);
}

function requirePlainObject(value, label) {
  if (!isPlainObject(value)) {
    throw new Error(`${label} is required.`);
  }
  return value;
}

