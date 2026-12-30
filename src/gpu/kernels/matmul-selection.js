import { getKernelCapabilities } from '../device.js';
import { getBuffer, getLayout } from '../weight-buffer.js';
import { log, trace, isTraceEnabled } from '../../debug/index.js';
import { acquireBuffer } from '../../memory/buffer-pool.js';
import { ALIGNMENT, QUANTIZATION, TILE_SIZES } from './constants.js';
import { getKernelConfig } from './kernel-configs.js';
import { hasRequiredFeatures } from './feature-check.js';
import { getKernelThresholdSnapshot } from '../../config/schema/index.js';
import { getKernelPathMatmulConstants, getKernelPathMatmulVariant, getKernelPathStrict } from '../../config/kernel-path-loader.js';
import { selectRuleValue as selectKernelRuleValue } from './rule-registry.js';
import { selectRuleValue as selectSharedRuleValue } from '../../rules/rule-registry.js';
import { logKernelSelectionOnce } from '../kernel-selection-log.js';
import { resolvePipelineIdentity } from './pipeline-cache.js';
import { assertSubgroupPartition } from './kernel-geometry.js';
import { isShaderAllowedInActiveScope } from './shader-source-scope.js';
import { validateMatmulWorkgroupCapacity, validateQ4KMatmulConstants } from './matmul-workgroup-capacity.js';

function isMatmulVariantInActiveScope(variant) {
  return isShaderAllowedInActiveScope(getKernelConfig('matmul', variant).shaderFile);
}

const preparedMatmulConfigs = new WeakMap();
const Q4K_PREFILL_TILED_MIN_ROWS = 64;
const F32_PREFILL_TILED_TILE_SIZE = 64;
const F32_PREFILL_TILED_MIN_WORKGROUPS = 32;
const F32_PREFILL_TILED_MIN_OUTPUT_ELEMENTS = 24 * F32_PREFILL_TILED_TILE_SIZE * F32_PREFILL_TILED_TILE_SIZE;
const F16W_F32A_PREFILL_TILED_MIN_ROWS = 32;
const F16W_F32A_PREFILL_TILED_MIN_COLS = 64;
const F16W_F32A_PREFILL_TILED_MIN_OUTPUT_ELEMENTS = 16 * 64 * 64;

function qualifiesF32PrefillTiled(rows, cols) {
  return rows >= F32_PREFILL_TILED_TILE_SIZE && cols >= F32_PREFILL_TILED_TILE_SIZE
    && rows * cols >= F32_PREFILL_TILED_MIN_OUTPUT_ELEMENTS
    && Math.ceil(rows / F32_PREFILL_TILED_TILE_SIZE) * Math.ceil(cols / F32_PREFILL_TILED_TILE_SIZE) >= F32_PREFILL_TILED_MIN_WORKGROUPS;
}

function qualifiesF16wF32aPrefillTiled(rows, cols) {
  return rows >= F16W_F32A_PREFILL_TILED_MIN_ROWS
    && cols >= F16W_F32A_PREFILL_TILED_MIN_COLS
    && rows * cols >= F16W_F32A_PREFILL_TILED_MIN_OUTPUT_ELEMENTS;
}

function qualifiesQ4KF16APrefillTiled(rows, cols) {
  const mn = rows * cols;
  return rows >= 128 && cols >= 512 && mn >= 262144 && 5 * mn >= 4 * Math.ceil(rows / 64) * Math.ceil(cols / 64) * 4096;
}

function canUpgradeQ4KWideTilePrefill(options, phase, capabilities) {
  if (resolveMatmulConstants(options, phase) != null) return false;
  const adapterVendor = typeof capabilities?.adapterInfo?.vendor === 'string'
    ? capabilities.adapterInfo.vendor.trim().toLowerCase()
    : '';
  const context = adapterVendor ? { platformVendor: adapterVendor } : {};
  return selectKernelRuleValue('matmul', 'q4kWideTilePrefillUpgrade', context) === true;
}

// =============================================================================
// Q4K Variant Lookup Tables
// =============================================================================

function selectQ4KFusedVariant(isM1, wantF16Output, aDtype, phase) {
  const useF16A = wantF16Output && aDtype === 'f16';
  const useF16Out = wantF16Output && aDtype !== 'f16';
  const isPrefill = phase === 'prefill' && !isM1;
  return selectKernelRuleValue('matmul', 'q4kFusedVariant', { useF16A, useF16Out, isM1, isPrefill });
}

function selectLiteRTInt4FusedVariant(outputDtype, aDtype, transposeB) {
  return selectKernelRuleValue('matmul', 'litertInt4FusedVariant', {
    activationDtype: aDtype,
    outputDtype,
    transposeB,
  });
}

function selectW4A16FusedVariant(outputDtype, aDtype, transposeB, isPrefill) {
  return selectKernelRuleValue('matmul', 'w4a16FusedVariant', {
    activationDtype: aDtype,
    outputDtype,
    transposeB,
    isPrefill,
  });
}

export function resolveMatmulPhase(M, phaseOverride = null) {
  if (phaseOverride != null) {
    if (phaseOverride !== 'decode' && phaseOverride !== 'prefill') {
      throw new Error(`[Matmul] Invalid phase override "${phaseOverride}". Expected "decode" or "prefill".`);
    }
    return phaseOverride;
  }
  return selectKernelRuleValue('matmul', 'phase', { isDecode: M === 1 });
}

export function resolveMatmulConstants(options, phase) {
  if (options.constants && Object.keys(options.constants).length > 0) {
    return options.constants;
  }
  const pathConstants = getKernelPathMatmulConstants(
    options.role,
    phase,
    options.layerIdx,
    options.kernelPath
  );
  if (pathConstants && Object.keys(pathConstants).length > 0) {
    return pathConstants;
  }
  return null;
}

function applyMatmulConstants(config, constants) {
  if (!constants && config.variantMetadata?.workgroupConstants === undefined) return config;

  let workgroupSize = config.workgroupSize;
  let variantMetadata = config.variantMetadata;
  let updated = false;

  if (Number.isFinite(constants?.WORKGROUP_SIZE)) {
    workgroupSize = [constants.WORKGROUP_SIZE, workgroupSize[1], workgroupSize[2]];
    updated = true;
  }
  if (Number.isFinite(constants?.TILE_M)) {
    variantMetadata = { ...(variantMetadata ?? {}), tileM: constants.TILE_M };
    updated = true;
  }
  if (Number.isFinite(constants?.TILE_N)) {
    workgroupSize = [constants.TILE_N, workgroupSize[1], workgroupSize[2]];
    variantMetadata = { ...(variantMetadata ?? {}), colsPerWg: constants.TILE_N };
    updated = true;
  }
  if (Number.isFinite(constants?.COLS_PER_WG)) {
    variantMetadata = { ...(variantMetadata ?? {}), colsPerWg: constants.COLS_PER_WG };
    updated = true;
  }
  if (Number.isFinite(constants?.MULTICOL_COLS_PER_WG)) {
    variantMetadata = { ...(variantMetadata ?? {}), colsPerWg: constants.MULTICOL_COLS_PER_WG };
    updated = true;
  }
  validateQ4KMatmulConstants(config, workgroupSize, variantMetadata, constants);

  const bindings = variantMetadata?.workgroupConstants;
  if (bindings !== undefined) {
    if (!Array.isArray(bindings) || bindings.length !== 3
      || bindings.some(name => name !== null && (typeof name !== 'string' || name.length === 0))) {
      throw new Error(`Matmul kernel "${config.variant}" requires three workgroupConstants names or null axes.`);
    }
    workgroupSize = bindings.map((name, axis) => name === null ? workgroupSize[axis] : constants?.[name]);
    if (workgroupSize.some(value => !Number.isSafeInteger(value) || value <= 0 || value > 0xffffffff)) {
      throw new Error(`Matmul kernel "${config.variant}" requires positive u32 resolved workgroup dimensions.`);
    }
    if (!Number.isSafeInteger(workgroupSize.reduce((product, value) => product * value, 1))) {
      throw new Error(`Matmul kernel "${config.variant}" workgroup invocation count is not a safe integer.`);
    }
    updated = true;
  }

  if (!updated) return config;
  return Object.freeze({ ...config, workgroupSize: Object.freeze(workgroupSize),
    variantMetadata: variantMetadata === null ? null : Object.freeze(variantMetadata) });
}

export function getMatmulConfig(variant, constants) {
  const config = getKernelConfig('matmul', variant);
  let plans = preparedMatmulConfigs.get(config);
  if (!plans) {
    plans = { empty: null, inputs: new WeakMap() };
    preparedMatmulConfigs.set(config, plans);
  }
  let resolved = constants == null ? plans.empty : plans.inputs.get(constants);
  if (!resolved) {
    resolved = applyMatmulConstants(config,
      resolvePipelineIdentity({ operation: 'matmul', variant, constants }).constants);
    if (constants == null) plans.empty = resolved;
    else if (Object.isFrozen(constants)
      && Object.values(Object.getOwnPropertyDescriptors(constants)).every(descriptor => 'value' in descriptor)) {
      plans.inputs.set(constants, resolved);
    }
  }
  // Geometry is program-owned; capacity belongs to the current device, including
  // when the immutable geometry plan came from a previous device's cache hit.
  validateMatmulWorkgroupCapacity(resolved);
  return resolved;
}

export function isFusedQ4KDisabled(options = {}) {
  if (options.disableFusedQ4K === true) return true;
  const capabilities = getKernelCapabilities();
  const hasSubgroups = capabilities?.hasSubgroups === true;
  // Subgroups are the only hardware gate for fused Q4K. When available,
  // fused Q4K is always selectable regardless of kernel path contents.
  // The preferredWeightDtype rule decides whether to route weights to Q4K;
  // this function only gates whether the fused variant is *allowed*.
  return !hasSubgroups;
}

export function toMatmulDtype(dtype) {
  return selectSharedRuleValue('shared', 'dtype', 'matmulDtype', { dtype });
}

export function selectMatmulKernel(options = {}) {
  const capabilities = getKernelCapabilities();
  const { useVec4 = false, aDtype = null, bDtype = null, isPrefill = false, prefillRows = 0, prefillCols = 0, transposeB = true } = options;
  const outputDtype = options.outputDtype;
  if (outputDtype !== 'f16' && outputDtype !== 'f32') {
    throw new Error(`[Matmul] selectMatmulKernel requires outputDtype "f16" or "f32", got ${String(outputDtype)}.`);
  }
  const { tiledPrefillMinRows } = getKernelThresholdSnapshot().matmul;
  const inputsAreF16 = aDtype === 'f16' && bDtype === 'f16';
  if (bDtype === 'f16' && !capabilities.hasF16) {
    throw new Error('[Matmul] F16 weight storage requires shader-f16 or explicit materialization before selection.');
  }
  // F16 weights needing F32a path: weights are F16 and either activation is F32 or output is F32.
  const weightsAreF16 = bDtype === 'f16' && (aDtype !== 'f16' || outputDtype !== 'f16');
  const useF16Matmul = outputDtype === 'f16' && inputsAreF16 && capabilities.hasF16;
  const useF16wF32a = weightsAreF16 && capabilities.hasF16;
  const useTiled = isPrefill && useF16Matmul && transposeB === true && prefillRows >= tiledPrefillMinRows;
  const useF16wF32aTiled = isPrefill && useF16wF32a && transposeB === true && prefillRows >= tiledPrefillMinRows
    && isMatmulVariantInActiveScope('f16w_f32a_tiled');
  const useF32Tiled = isPrefill && !useF16Matmul && !useF16wF32a && outputDtype === 'f32'
    && !(options.constants && Object.keys(options.constants).length > 0)
    && qualifiesF32PrefillTiled(prefillRows, prefillCols)
    && isMatmulVariantInActiveScope('f32_tiled');
  return selectKernelRuleValue('matmul', 'matmulKernel', { useF16Matmul, useF16wF32a, useF16wF32aTiled, useVec4, useTiled, useF32Tiled });
}

// Debug counter to limit logging
let _transposeDebugCount = 0;
const MATMUL_OVERRIDE_WARNINGS = new Set();

export function resolveTransposeB(B, transposeBOption) {
  if (transposeBOption === 'auto') {
    const weightLayout = getLayout(B);
    const buffer = getBuffer(B);
    const isColMajor = weightLayout === 'column';
    const result = !isColMajor;
    if (isTraceEnabled('kernels') && _transposeDebugCount < 50) {
      _transposeDebugCount++;
      trace.kernels(`resolveTransposeB: layout=${weightLayout}, isColumnMajor=${isColMajor}, transposeB=${result}, bufSize=${buffer.size}`);
    }
    return result;
  }
  return transposeBOption;
}

export function validateMatmulDimensions(label, M, N, K) {
  if (!Number.isFinite(M) || !Number.isFinite(N) || !Number.isFinite(K)) {
    throw new Error(`[${label}] Invalid dimensions: M=${M}, N=${N}, K=${K}`);
  }
  if (M <= 0 || N <= 0 || K <= 0) {
    throw new Error(`[${label}] Dimensions must be positive: M=${M}, N=${N}, K=${K}`);
  }
}

export function validateMatmulOffsets(label, aOffset, bOffset, cOffset) {
  if (!Number.isFinite(aOffset) || aOffset < 0 ||
      !Number.isFinite(bOffset) || bOffset < 0 ||
      !Number.isFinite(cOffset) || cOffset < 0) {
    throw new Error(`[${label}] Invalid buffer offsets: aOffset=${aOffset}, bOffset=${bOffset}, cOffset=${cOffset}`);
  }

  const storageAlignment = ALIGNMENT.STORAGE;
  if (aOffset % storageAlignment !== 0 ||
      bOffset % storageAlignment !== 0 ||
      cOffset % storageAlignment !== 0) {
    throw new Error(
      `[${label}] Buffer offsets must be ${storageAlignment}-byte aligned: ` +
      `aOffset=${aOffset}, bOffset=${bOffset}, cOffset=${cOffset}`
    );
  }
}

export function getMatmulBindingSizes(label, A, B, M, N, K, aDtype, bDtype, transposeB, aOffset, bOffset, kernelWeightDtype = null) {
  if (kernelWeightDtype !== null && kernelWeightDtype !== bDtype) {
    throw new Error(`[${label}] Selected kernel requires ${kernelWeightDtype} weight storage, but B dtype is ${bDtype}.`);
  }
  const aBytesPerElem = aDtype === 'f16' ? 2 : 4;
  const aBindingSize = Math.ceil((M * K * aBytesPerElem) / 4) * 4;
  const aRequired = aOffset + aBindingSize;
  if (A.size < aRequired) {
    throw new Error(`[${label}] A buffer too small: ${A.size} < ${aRequired} (M=${M}, K=${K}, aDtype=${aDtype})`);
  }

  const QK_K = TILE_SIZES.Q4K_SUPER_BLOCK_SIZE;
  const Q4K_BLOCK_BYTES = QUANTIZATION.Q4K_BLOCK_BYTES;

  let bBindingSize;
  let bRequired;

  if (bDtype === 'q4_0') {
    if (K % 32) throw new Error('Q4_0 binding K must be divisible by 32.');
    bBindingSize = Math.ceil(N * (K / 32) * 18 / 4) * 4;
    bRequired = bOffset + bBindingSize;
  } else if (bDtype === 'q4k') {
    const numBlocksPerRow = Math.ceil(K / QK_K);
    bBindingSize = Math.ceil((N * numBlocksPerRow * Q4K_BLOCK_BYTES) / 4) * 4;
    bRequired = bOffset + bBindingSize;
  } else if (bDtype === 'litert_int4') {
    const packedBytesPerRow = Math.ceil(K / 2);
    bBindingSize = Math.ceil((N * packedBytesPerRow) / 4) * 4;
    bRequired = bOffset + bBindingSize;
  } else if (bDtype === 'w4a16') {
    const groupsPerRow = Math.ceil(K / 32);
    bBindingSize = Math.ceil((N * groupsPerRow * 16) / 4) * 4;
    bRequired = bOffset + bBindingSize;
  } else {
    const bBytesPerElem = bDtype === 'f16' || bDtype === 'bf16' ? 2 : 4;
    const bElements = transposeB ? N * K : K * N;
    bBindingSize = Math.ceil((bElements * bBytesPerElem) / 4) * 4;
    bRequired = bOffset + bBindingSize;
  }

  if (B.size < bRequired) {
    throw new Error(
      `[${label}] B buffer too small: ${B.size} < ${bRequired} ` +
      `(N=${N}, K=${K}, bDtype=${bDtype}, transposeB=${transposeB})`
    );
  }

  return { aBindingSize, bBindingSize };
}

function isQ4KFusedVariant(variant) {
  return variant.startsWith('q4_fused');
}

function isLiteRTInt4FusedVariant(variant) {
  return variant.startsWith('litert_int4_');
}

function isW4A16FusedVariant(variant) {
  return variant.startsWith('w4a16_');
}

function isGemvVariant(variant) {
  return variant.startsWith('gemv');
}

function supportsF16Input(variant) {
  return variant === 'f16'
    || variant === 'f16_vec4'
    || variant === 'f16_tiled'
    || variant.endsWith('_f16a')
    || variant.includes('_f16a_');
}

export function requiresF32Input(variant) {
  return !supportsF16Input(variant);
}

function resolveRequiredWeightDtype(config) {
  return config?.weightDtype ?? null;
}

function resolveMatmulOverride(
  variantOverride,
  M,
  K,
  aDtype,
  bDtype,
  transposeB,
  requestedOutputDtype,
  capabilities,
  strict,
  fusedQ4KDisabled
) {
  const override = variantOverride.trim();
  if (!override) return null;

  const failOrWarn = (message) => {
    if (strict) {
      throw new Error(message);
    }
    if (!MATMUL_OVERRIDE_WARNINGS.has(message)) {
      MATMUL_OVERRIDE_WARNINGS.add(message);
      log.warn('Matmul', message);
    }
    return null;
  };

  let config;
  try {
    config = getKernelConfig('matmul', override);
  } catch {
    return failOrWarn(`Unknown matmul kernel variant "${variantOverride}".`);
  }

  const outputDtype = config.outputDtype;
  if (config.variantMetadata?.subgroupPartitionLanes !== undefined) {
    assertSubgroupPartition(config.variantMetadata.subgroupPartitionLanes, capabilities.adapterInfo);
  }
  if (!outputDtype) {
    return failOrWarn(`Matmul kernel "${variantOverride}" is missing outputDtype.`);
  }
  if (requestedOutputDtype && outputDtype !== requestedOutputDtype) {
    return failOrWarn(
      `Matmul kernel "${variantOverride}" outputs ${outputDtype} but ${requestedOutputDtype} was requested. [M=${M} K=${K} aDtype=${aDtype} bDtype=${bDtype}]`
    );
  }

  const requiredWeightDtype = resolveRequiredWeightDtype(config);
  const weightDtypeOk = !requiredWeightDtype
    || bDtype === requiredWeightDtype;
  if (!weightDtypeOk) {
    const overridePolicy = selectKernelRuleValue(
      'matmul', 'weightDtypeMismatchPolicy',
      {
        requiredWeightDtype,
        actualWeightDtype: bDtype,
        hasSubgroups: capabilities?.hasSubgroups === true,
      }
    );
    if (overridePolicy === 'fallthrough') {
      return null;
    }
    return failOrWarn(
      `Matmul kernel "${variantOverride}" requires ${requiredWeightDtype} weights but B dtype is ${bDtype}.`
    );
  }

  if (supportsF16Input(override) && aDtype !== 'f16') {
    return failOrWarn(`Matmul kernel "${variantOverride}" requires f16 activations but A dtype is ${aDtype}.`);
  }

  if (override.includes('vec4') && (K % 4 !== 0)) {
    return failOrWarn(`Matmul kernel "${variantOverride}" requires K divisible by 4 but got K=${K}.`);
  }

  if (!hasRequiredFeatures(config.requires, capabilities)) {
    return failOrWarn(`Matmul kernel "${variantOverride}" requires unsupported GPU features.`);
  }

  const useQ4KFused = isQ4KFusedVariant(override);
  const useLiteRTInt4Fused = isLiteRTInt4FusedVariant(override);
  if (useQ4KFused) {
    if (bDtype !== 'q4k') {
      return failOrWarn(`Matmul kernel "${variantOverride}" requires Q4K weights but B dtype is ${bDtype}.`);
    }
    if (fusedQ4KDisabled) {
      return failOrWarn(`Matmul kernel "${variantOverride}" blocked by kernel path (fused Q4K disabled).`);
    }
  }
  if (useLiteRTInt4Fused) {
    if (bDtype !== 'litert_int4') {
      return failOrWarn(`Matmul kernel "${variantOverride}" requires LiteRT INT4 weights but B dtype is ${bDtype}.`);
    }
    if (transposeB !== true) {
      return failOrWarn(`Matmul kernel "${variantOverride}" requires transposeB=true for row-packed [N,K] weights.`);
    }
  }
  const useW4A16Fused = isW4A16FusedVariant(override);
  if (useW4A16Fused) {
    if (bDtype !== 'w4a16') {
      return failOrWarn(`Matmul kernel "${variantOverride}" requires W4A16 weights but B dtype is ${bDtype}.`);
    }
    if (transposeB !== true) {
      return failOrWarn(`Matmul kernel "${variantOverride}" requires transposeB=true for row-packed [N,K] weights.`);
    }
  }

  const useGemv = isGemvVariant(override);
  const { rows = null, inputMultiple = 1, inputMax = Infinity } = config.variantMetadata ?? {};
  if ((useGemv || rows === 1) && M !== 1) {
    return failOrWarn(`Matmul kernel "${variantOverride}" requires M=1 but got M=${M}.`);
  }
  if (K % inputMultiple !== 0 || K > inputMax) {
    return failOrWarn(`Matmul kernel "${variantOverride}" requires K to be a multiple of ${inputMultiple} up to ${inputMax}, got K=${K}.`);
  }

  return { variant: override, useQ4KFused, useGemv, useLiteRTInt4Fused, useW4A16Fused };
}

function resolveGemvPathVariant(pathVariant, aDtype, requestedOutputDtype, N, multicolThreshold) {
  const useF16GemvPath = pathVariant === 'gemv_f16a' && aDtype === 'f16' && requestedOutputDtype === 'f16';
  const useF32GemvPath = pathVariant === 'gemv' && aDtype === 'f32';
  const useMulticol = N > multicolThreshold;
  return selectKernelRuleValue(
    'matmul',
    'gemvPathVariant',
    { useF16GemvPath, useF32GemvPath, useMulticol, pathVariant }
  );
}

function selectGemvVariant(useF16Gemv, useF32Gemv, hasSubgroups, useVec4, N, multicolThreshold) {
  const useMulticol = N > multicolThreshold;
  return selectKernelRuleValue(
    'matmul',
    'gemvVariant',
    { hasSubgroups, useF16Gemv, useF32Gemv, useVec4, useMulticol }
  );
}

export function selectMatmulVariantAndFlags(mode, M, N, K, aDtype, bDtype, transposeB, requestedOutputDtype, options) {
  const capabilities = getKernelCapabilities();
  const strict = getKernelPathStrict();
  const phase = resolveMatmulPhase(M, options.phaseOverride ?? null);
  let pathVariant = getKernelPathMatmulVariant(options.role, phase, options.layerIdx, options.kernelPath);
  const hadPathVariant = Boolean(pathVariant);

  if (pathVariant && !strict && M === 1 && bDtype === 'f16' && capabilities.hasSubgroups) {
    const { multicolThreshold } = getKernelThresholdSnapshot().matmul;
    const upgraded = resolveGemvPathVariant(pathVariant, aDtype, requestedOutputDtype, N, multicolThreshold);
    if (upgraded === pathVariant || isMatmulVariantInActiveScope(upgraded)) {
      pathVariant = upgraded;
    }
  }

  const fusedQ4KDisabled = isFusedQ4KDisabled(options);

  if (pathVariant) {
    const override = resolveMatmulOverride(
      pathVariant,
      M,
      K,
      aDtype,
      bDtype,
      transposeB,
      requestedOutputDtype,
      capabilities,
      strict,
      fusedQ4KDisabled
    );
    if (!override && strict) {
      // When weights resolved to packed quantized storage but the path variant requires F16,
      // fall through to auto-selection rather than throwing. The auto path will pick
      // the correct fused variant for the actual weight dtype.
      if (bDtype === 'q4k' || bDtype === 'litert_int4' || bDtype === 'w4a16') {
        logKernelSelectionOnce('matmul', {
          variant: pathVariant,
          reason: 'path-override-quantized-fallthrough',
        });
      } else if ((bDtype === 'f16' || bDtype === 'f32') && isQ4KFusedVariant(pathVariant)) {
        logKernelSelectionOnce('matmul', {
          variant: pathVariant,
          reason: bDtype === 'f16' ? 'path-override-f16-fallthrough' : 'path-override-f32-fallthrough',
        });
      } else {
        throw new Error(`[Matmul] Path variant "${pathVariant}" rejected for role=${options.role ?? '?'} layerIdx=${options.layerIdx ?? '?'} phase=${phase} M=${M} K=${K} aDtype=${aDtype} bDtype=${bDtype} outDtype=${requestedOutputDtype}`);
      }
    }
    if (override) {
      if (
        phase === 'prefill' && override.variant === 'f16_tiled'
        && aDtype === 'f16' && bDtype === 'f16' && requestedOutputDtype === 'f16' && transposeB === true
      ) {
        const { tiledPrefillMinRows } = getKernelThresholdSnapshot().matmul;
        if (M <= tiledPrefillMinRows) {
          const adaptiveVariant = selectMatmulKernel({
            ...options, aDtype, bDtype, outputDtype: requestedOutputDtype, isPrefill: true, prefillRows: M, transposeB,
          });
          if (adaptiveVariant !== override.variant && isMatmulVariantInActiveScope(adaptiveVariant)) {
            const adaptiveSelection = {
              variant: adaptiveVariant, useQ4KFused: false, useGemv: false, useLiteRTInt4Fused: false,
            };
            logKernelSelectionOnce('matmul', { variant: adaptiveSelection.variant, reason: 'path-override-adaptive-fallback' });
            return adaptiveSelection;
          }
        }
      }
      if (
        override.variant === 'f32' && phase === 'prefill'
        && aDtype === 'f32' && bDtype === 'f32' && requestedOutputDtype === 'f32'
        && qualifiesF32PrefillTiled(M, N) && resolveMatmulConstants(options, phase) == null
        && isMatmulVariantInActiveScope('f32_tiled')
      ) {
        logKernelSelectionOnce('matmul', { variant: 'f32_tiled', reason: 'path-override-adaptive-prefill' });
        return { ...override, variant: 'f32_tiled' };
      }
      if (
        override.variant === 'f16w_f32a' && phase === 'prefill'
        && aDtype === 'f32' && bDtype === 'f16' && transposeB === true
        && requestedOutputDtype === 'f32' && capabilities.hasF16 === true
        && qualifiesF16wF32aPrefillTiled(M, N) && resolveMatmulConstants(options, phase) == null
        && isMatmulVariantInActiveScope('f16w_f32a_tiled')
      ) {
        logKernelSelectionOnce('matmul', { variant: 'f16w_f32a_tiled', reason: 'path-override-adaptive-prefill' });
        return { ...override, variant: 'f16w_f32a_tiled' };
      }
      if (
        override.variant === 'q4_fused_widetile' && phase === 'prefill'
        && M >= Q4K_PREFILL_TILED_MIN_ROWS && aDtype === 'f32' && bDtype === 'q4k'
        && transposeB === true && requestedOutputDtype === 'f32'
        && !options.residualTensor && !options.normWeight
        && canUpgradeQ4KWideTilePrefill(options, phase, capabilities)
        && isMatmulVariantInActiveScope('q4_fused_prefill_tiled')
      ) {
        logKernelSelectionOnce('matmul', { variant: 'q4_fused_prefill_tiled', reason: 'path-override-adaptive-prefill' });
        return { ...override, variant: 'q4_fused_prefill_tiled' };
      }
      if (
        override.variant === 'q4_fused_widetile_f16a' && phase === 'prefill'
        && aDtype === 'f16' && bDtype === 'q4k' && transposeB === true
        && requestedOutputDtype === 'f16' && capabilities.hasF16 === true
        && !options.residualTensor && !options.normWeight
        && resolveMatmulConstants(options, phase) == null && qualifiesQ4KF16APrefillTiled(M, N)
        && isMatmulVariantInActiveScope('q4_fused_prefill_tiled_f16a')
      ) {
        logKernelSelectionOnce('matmul', { variant: 'q4_fused_prefill_tiled_f16a', reason: 'path-override-adaptive-prefill' });
        return { ...override, variant: 'q4_fused_prefill_tiled_f16a' };
      }
      logKernelSelectionOnce('matmul', { variant: override.variant, reason: 'path-override' });
      return override;
    }
  }

  const fusedAllowed = !fusedQ4KDisabled;
  const isQ4K = bDtype === 'q4k';
  const isLiteRTInt4 = bDtype === 'litert_int4';
  const isW4A16 = bDtype === 'w4a16';
  const wantF16Output = requestedOutputDtype === 'f16' && capabilities.hasF16;
  const litertInt4Variant = isLiteRTInt4 && capabilities.hasF16
    ? selectLiteRTInt4FusedVariant(requestedOutputDtype, aDtype, transposeB)
    : null;
  const useLiteRTInt4Fused = litertInt4Variant != null;
  const w4a16Variant = isW4A16 && capabilities.hasF16
    ? selectW4A16FusedVariant(requestedOutputDtype, aDtype, transposeB, M > 1)
    : null;
  const useW4A16Fused = w4a16Variant != null;
  if (isLiteRTInt4 && !useLiteRTInt4Fused) {
    throw new Error(
      `[Matmul] LiteRT INT4 weights require a fused kernel path. ` +
      `No variant matched M=${M} K=${K} aDtype=${aDtype} output=${requestedOutputDtype} transposeB=${transposeB}.`
    );
  }
  if (isW4A16 && !useW4A16Fused) {
    throw new Error(
      `[Matmul] W4A16 weights require a fused kernel path. ` +
      `No variant matched M=${M} K=${K} aDtype=${aDtype} output=${requestedOutputDtype} transposeB=${transposeB}.`
    );
  }
  let q4kVariant = isQ4K && capabilities.hasSubgroups && fusedAllowed
    ? selectQ4KFusedVariant(M === 1, wantF16Output, aDtype, phase)
    : null;
  // Opt-in tiled Q4_K prefill override (f16A/f16C and f32A/f16C at M>=16; f32A/f32C at M>=64).
  if (
    options.useTiledQ4KPrefill === true && phase === 'prefill'
    && transposeB === true && resolveMatmulConstants(options, phase) == null
  ) {
    if (aDtype === 'f16' && q4kVariant === 'q4_fused_batched_f16a' && M >= 16 && wantF16Output && capabilities.hasF16 === true && isMatmulVariantInActiveScope('q4_fused_prefill_tiled_f16a')) {
      q4kVariant = 'q4_fused_prefill_tiled_f16a';
    } else if (aDtype === 'f32' && q4kVariant === 'q4_fused_batched_f16' && M >= 16 && wantF16Output && capabilities.hasF16 === true && isMatmulVariantInActiveScope('q4_fused_prefill_tiled_f16')) {
      q4kVariant = 'q4_fused_prefill_tiled_f16';
    } else if (aDtype === 'f32' && q4kVariant === 'q4_fused_batched' && M >= Q4K_PREFILL_TILED_MIN_ROWS && !wantF16Output && isMatmulVariantInActiveScope('q4_fused_prefill_tiled')) {
      q4kVariant = 'q4_fused_prefill_tiled';
    }
  }
  // WideTile prefill override: F16 stays WideTile; F32 upgrades on rule-approved platforms at M>=64 without fusion/constants.
  if (options.useWideTileQ4KPrefill === true && phase === 'prefill' && M >= 4 && aDtype === 'f32' && capabilities.hasF16 === true) {
    if (wantF16Output && (q4kVariant === 'q4_fused_batched_f16' || q4kVariant === 'q4_fused_prefill_tiled_f16')) {
      q4kVariant = 'q4_fused_widetile_f16';
    } else if (!wantF16Output && (q4kVariant === 'q4_fused_batched' || q4kVariant === 'q4_fused_prefill_tiled')) {
      q4kVariant = (
        M >= Q4K_PREFILL_TILED_MIN_ROWS && transposeB === true
        && !options.residualTensor && !options.normWeight
        && canUpgradeQ4KWideTilePrefill(options, phase, capabilities)
        && isMatmulVariantInActiveScope('q4_fused_prefill_tiled')
      ) ? 'q4_fused_prefill_tiled' : 'q4_fused_widetile';
    }
  }
  if (
    options.useWideTileQ4KDecode === true && phase === 'decode' && M === 1
    && aDtype === 'f32' && !wantF16Output && capabilities.hasF16 === true
    && (q4kVariant === 'q4_fused_multicol' || q4kVariant === 'q4_fused')
  ) {
    q4kVariant = 'q4_fused_widetile';
  }
  if (options.useWideTileResidualFusion === true && options.residualTensor != null && q4kVariant === 'q4_fused_widetile') {
    q4kVariant = 'q4_fused_widetile_residual';
  }
  if (options.useFusedRmsnormWideTile === true && options.normWeight != null && q4kVariant === 'q4_fused_widetile') {
    q4kVariant = 'q4_fused_rmsnorm_widetile';
  }

  const effectiveBDtype = (bDtype === 'q4k' || bDtype === 'litert_int4' || bDtype === 'w4a16') ? 'f32' : bDtype;
  const prefillCols = phase === 'prefill' && qualifiesF32PrefillTiled(M, N) && resolveMatmulConstants(options, phase) == null ? N : 0;
  const matmulVariant = selectMatmulKernel({
    ...options,
    aDtype: aDtype === 'q4k' ? 'f32' : aDtype,
    bDtype: effectiveBDtype,
    outputDtype: requestedOutputDtype,
    isPrefill: M > 1,
    prefillRows: M,
    prefillCols,
    transposeB,
  });

  const canGemv = M === 1 && effectiveBDtype === 'f16' && capabilities.hasF16;
  const useF16Gemv = canGemv && aDtype === 'f16' && wantF16Output;
  // F32 GEMV: activation is F32, or activation is F16 with F32 output (will be cast to F32)
  const useF32Gemv = canGemv && (aDtype === 'f32' || (aDtype === 'f16' && !wantF16Output));
  const useGemv = useF16Gemv || useF32Gemv;
  const useVec4 = (K % 4 === 0);
  const { multicolThreshold } = getKernelThresholdSnapshot().matmul;
  const gemvVariant = useGemv
    ? selectGemvVariant(useF16Gemv, useF32Gemv, capabilities.hasSubgroups, useVec4, N, multicolThreshold)
    : null;

  const selection = selectKernelRuleValue(
    'matmul',
    'matmulSelection',
    { isQ4K, isLiteRTInt4, isW4A16, hasSubgroups: capabilities.hasSubgroups, fusedAllowed, useGemv, useLiteRTInt4Fused, useW4A16Fused, litertInt4Variant, w4a16Variant, q4kVariant, gemvVariant, matmulVariant }
  );
  const reason = selection.useLiteRTInt4Fused
    ? 'litert_int4_fused'
    : selection.useW4A16Fused
    ? 'w4a16_fused'
    : selection.useQ4KFused
    ? 'q4k_fused'
    : selection.useGemv
      ? 'gemv'
      : hadPathVariant
        ? 'path-override-fallback'
        : 'default';

  logKernelSelectionOnce('matmul', {
    variant: selection.variant,
    reason,
  });

  return selection;
}

export function resolveMatmulOutput(variant, M, N, outputBuffer) {
  const config = getKernelConfig('matmul', variant);
  if (!config.outputDtype) {
    throw new Error(`Matmul kernel "${variant}" is missing outputDtype.`);
  }
  const outputsF16 = config.outputDtype === 'f16';
  const elementSize = outputsF16 ? 2 : 4;

  const actualOutputDtype = selectSharedRuleValue('shared', 'dtype', 'f16OrF32FromDtype', {
    dtype: config.outputDtype,
  });
  const outputSize = M * N * elementSize;
  const cBindingSize = Math.ceil(outputSize / 4) * 4;
  const output = outputBuffer || acquireBuffer(outputSize, undefined, 'matmul_output');
  return { output, outputSize, cBindingSize, actualOutputDtype };
}
