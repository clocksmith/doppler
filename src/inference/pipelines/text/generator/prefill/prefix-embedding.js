import { getDevice } from "../../../../../gpu/device.js";
import { castF32ToF16 } from "../../../../../gpu/kernels/cast.js";
import { createTensor } from "../../../../../gpu/tensor.js";
import { isGpuBufferInstance } from "../../../../../gpu/weight-buffer.js";
import { acquireBuffer, releaseBuffer, uploadData } from "../../../../../memory/buffer-pool.js";
import { f32ToF16Array } from "../../../../kv-cache/types.js";
import { assertImplicitDtypeTransitionAllowed } from "../../policy/dtype-contract.js";

/**
 * @param {Record<string, unknown> | import("./prefix-embedding.js").PrefixEmbeddingOverrideExecutionOptions | null} options
 */
function normalizePrefixEmbeddingOverrideExecutionOptions(options) {
  if (
    options != null
    && typeof options === 'object'
    && !Array.isArray(options)
    && (
      Object.prototype.hasOwnProperty.call(options, 'executionPolicies')
      || Object.prototype.hasOwnProperty.call(options, 'transitionDeclaredBy')
    )
  ) {
    return {
      executionPolicies: options.executionPolicies ?? null,
      transitionDeclaredBy: /** @type {import('./prefix-embedding.js').PrefixEmbeddingOverrideTransitionDeclaration} */ (options.transitionDeclaredBy ?? null),
    };
  }
  return {
    executionPolicies: options ?? null,
    transitionDeclaredBy: null,
  };
}

/**
 * @param {string} value
 */
function normalizeExecutionDtype(value) {
  const normalized = typeof value === 'string' ? value.trim().toLowerCase() : '';
  return normalized === 'f16' || normalized === 'f32' ? normalized : null;
}

/** @type {typeof import('./prefix-embedding.js').resolvePrefixEmbeddingOverrideTransitionDeclaredBy} */
export function resolvePrefixEmbeddingOverrideTransitionDeclaredBy(executionV1State) {
  const steps = /** @type {{ resolvedSteps?: { all?: unknown } } | null | undefined} */ (executionV1State)?.resolvedSteps?.all;
  if (!Array.isArray(steps)) {
    return null;
  }
  for (const step of steps) {
    if (step?.op !== 'cast' || step?.section !== 'preLayer') {
      continue;
    }
    const fromDtype = normalizeExecutionDtype(step.fromDtype ?? step.precision?.inputDtype);
    const toDtype = normalizeExecutionDtype(step.toDtype ?? step.precision?.outputDtype);
    if (fromDtype === 'f32' && toDtype === 'f16') {
      return 'explicit-cast-step';
    }
  }
  return null;
}

/** @type {typeof import('./prefix-embedding.js').normalizePrefixEmbeddingOverride} */
export function normalizePrefixEmbeddingOverride(override, hiddenSize, numTokens, contextLabel) {
  if (override == null) {
    return null;
  }
  if (typeof override !== 'object') {
    throw new Error(`[Pipeline] ${contextLabel}: embeddingOverrides must be an object when provided.`);
  }
  const prefixLength = Number(override.prefixLength);
  if (!Number.isFinite(prefixLength) || prefixLength < 0 || Math.floor(prefixLength) !== prefixLength) {
    throw new Error(
      `[Pipeline] ${contextLabel}: embeddingOverrides.prefixLength must be a non-negative integer.`
    );
  }
  if (prefixLength === 0) {
    return null;
  }
  const offset = Number(override.offset ?? 0);
  if (!Number.isFinite(offset) || offset < 0 || Math.floor(offset) !== offset) {
    throw new Error(
      `[Pipeline] ${contextLabel}: embeddingOverrides.offset must be a non-negative integer.`
    );
  }
  if (offset + prefixLength > numTokens) {
    throw new Error(
      `[Pipeline] ${contextLabel}: embedding override offset=${offset} + prefixLength=${prefixLength} exceeds numTokens=${numTokens}.`
    );
  }
  const embeddings = override.embeddings ?? null;
  if (!embeddings) {
    throw new Error(`[Pipeline] ${contextLabel}: embeddingOverrides.embeddings is required when prefixLength > 0.`);
  }
  const expectedLength = prefixLength * hiddenSize;
  if (embeddings instanceof Float32Array) {
    if (embeddings.length !== expectedLength) {
      throw new Error(
        `[Pipeline] ${contextLabel}: embedding override length mismatch ` +
        `(expected=${expectedLength}, got=${embeddings.length}).`
      );
    }
  } else if (isGpuBufferInstance(embeddings)) {
    const expectedBytes = expectedLength * Float32Array.BYTES_PER_ELEMENT;
    if (embeddings.size < expectedBytes) {
      throw new Error(
        `[Pipeline] ${contextLabel}: embedding override GPUBuffer too small ` +
        `(expected>=${expectedBytes} bytes, got=${embeddings.size}).`
      );
    }
  } else {
    throw new Error(
      `[Pipeline] ${contextLabel}: embeddingOverrides.embeddings must be a Float32Array or GPUBuffer.`
    );
  }
  return {
    prefixLength,
    offset,
    embeddings,
    expectedLength,
    byteLength: expectedLength * Float32Array.BYTES_PER_ELEMENT,
    byteOffset: offset * hiddenSize * Float32Array.BYTES_PER_ELEMENT,
  };
}

/** @type {typeof import('./prefix-embedding.js').resolvePrefillEmbeddingInputIds} */
export function resolvePrefillEmbeddingInputIds(inputIds, embeddingInputSpan, contextLabel) {
  if (embeddingInputSpan == null) {
    return inputIds;
  }
  if (typeof embeddingInputSpan !== 'object') {
    throw new Error(`[Pipeline] ${contextLabel}: embeddingInputSpan must be an object when provided.`);
  }
  const offset = Number(embeddingInputSpan.offset);
  const length = Number(embeddingInputSpan.length);
  const tokenId = Number(embeddingInputSpan.tokenId);
  if (!Number.isFinite(offset) || Math.floor(offset) !== offset || offset < 0) {
    throw new Error(`[Pipeline] ${contextLabel}: embeddingInputSpan.offset must be a non-negative integer.`);
  }
  if (!Number.isFinite(length) || Math.floor(length) !== length || length < 0) {
    throw new Error(`[Pipeline] ${contextLabel}: embeddingInputSpan.length must be a non-negative integer.`);
  }
  if (!Number.isFinite(tokenId) || Math.floor(tokenId) !== tokenId || tokenId < 0) {
    throw new Error(`[Pipeline] ${contextLabel}: embeddingInputSpan.tokenId must be a non-negative integer.`);
  }
  if (offset + length > inputIds.length) {
    throw new Error(
      `[Pipeline] ${contextLabel}: embeddingInputSpan offset=${offset} + length=${length} ` +
      `exceeds inputIds length ${inputIds.length}.`
    );
  }
  const replacedInputIds = Array.from(inputIds);
  replacedInputIds.fill(tokenId, offset, offset + length);
  return replacedInputIds;
}

/** @type {typeof import('./prefix-embedding.js').resolvePrefillMultimodalBidirectionalSpan} */
export function resolvePrefillMultimodalBidirectionalSpan(inputIds, bidirectionalSpan, contextLabel) {
  if (bidirectionalSpan == null) {
    return null;
  }
  if (typeof bidirectionalSpan !== 'object') {
    throw new Error(`[Pipeline] ${contextLabel}: multimodalBidirectionalSpan must be an object when provided.`);
  }
  const offset = Number(bidirectionalSpan.offset);
  const length = Number(bidirectionalSpan.length);
  if (!Number.isFinite(offset) || Math.floor(offset) !== offset || offset < 0) {
    throw new Error(`[Pipeline] ${contextLabel}: multimodalBidirectionalSpan.offset must be a non-negative integer.`);
  }
  if (!Number.isFinite(length) || Math.floor(length) !== length || length < 1) {
    throw new Error(`[Pipeline] ${contextLabel}: multimodalBidirectionalSpan.length must be a positive integer.`);
  }
  if ((offset + length) > inputIds.length) {
    throw new Error(
      `[Pipeline] ${contextLabel}: multimodalBidirectionalSpan offset=${offset} + length=${length} ` +
      `exceeds inputIds length ${inputIds.length}.`
    );
  }
  return { offset, length };
}

/** @type {typeof import('./prefix-embedding.js').applyPrefixEmbeddingOverride} */
export async function applyPrefixEmbeddingOverride(
  baseTensor,
  override,
  hiddenSize,
  contextLabel,
  executionOptions = null
) {
  if (!override) {
    return baseTensor;
  }
  const {
    executionPolicies,
    transitionDeclaredBy,
  } = normalizePrefixEmbeddingOverrideExecutionOptions(executionOptions);
  if (baseTensor.dtype !== 'f32' && baseTensor.dtype !== 'f16') {
    throw new Error(
      `[Pipeline] ${contextLabel}: embedding overrides require f32 or f16 activations, got ${baseTensor.dtype}.`
    );
  }
  const device = getDevice();
  if (!device) {
    throw new Error(`[Pipeline] ${contextLabel}: GPU device is required for embedding overrides.`);
  }
  const outputBuffer = acquireBuffer(baseTensor.buffer.size, undefined, 'prefill_embedding_override');
  const targetElementOffset = override.offset * hiddenSize;
  const targetByteOffset = targetElementOffset * (baseTensor.dtype === 'f16' ? 2 : 4);
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(baseTensor.buffer, 0, outputBuffer, 0, baseTensor.buffer.size);
    if (baseTensor.dtype === 'f32') {
      if (isGpuBufferInstance(override.embeddings)) {
        encoder.copyBufferToBuffer(override.embeddings, 0, outputBuffer, override.byteOffset, override.byteLength);
        device.queue.submit([encoder.finish()]);
      } else {
        device.queue.submit([encoder.finish()]);
        uploadData(outputBuffer, override.embeddings, override.byteOffset);
      }
      return createTensor(outputBuffer, baseTensor.dtype, [...baseTensor.shape], 'prefill_embedding_override');
    }
    if (isGpuBufferInstance(override.embeddings)) {
      const overrideTensor = createTensor(
        override.embeddings,
        'f32',
        [override.prefixLength, hiddenSize],
        'prefill_embedding_override_f32'
      );
      assertImplicitDtypeTransitionAllowed({
        executionPolicies,
        fromDtype: 'f32',
        toDtype: 'f16',
        op: 'prefill_embedding_override',
        detail: 'Prefix embedding override would capsule GPU-provided f32 features into an f16 activation buffer.',
        transitionDeclaredBy,
      });
      const castedOverride = await castF32ToF16(overrideTensor);
      try {
        encoder.copyBufferToBuffer(
          castedOverride.buffer,
          0,
          outputBuffer,
          targetByteOffset,
          castedOverride.buffer.size
        );
        device.queue.submit([encoder.finish()]);
      } finally {
        releaseBuffer(castedOverride.buffer);
      }
    } else {
      assertImplicitDtypeTransitionAllowed({
        executionPolicies,
        fromDtype: 'f32',
        toDtype: 'f16',
        op: 'prefill_embedding_override',
        detail: 'Prefix embedding override would capsule CPU-provided f32 features into an f16 activation buffer.',
        transitionDeclaredBy,
      });
      const packedOverride = f32ToF16Array(override.embeddings);
      device.queue.submit([encoder.finish()]);
      uploadData(outputBuffer, packedOverride, targetByteOffset);
    }
    return createTensor(outputBuffer, baseTensor.dtype, [...baseTensor.shape], 'prefill_embedding_override');
  } catch (error) {
    releaseBuffer(outputBuffer);
    throw error;
  }
}
