

import { trace } from "../../../../debug/index.js";
import { resolveCapturePolicy } from "../../../../debug/capture-policy.js";
import { snapshotTensor, snapshotFromArray, decodeSnapshotData, snapshotElementBytes } from "../../../../debug/tensor.js";
import { sha256BytesHex } from "../../../../formats/sha256.js";
import { computeArrayStats } from "../../../../debug/stats.js";
import { getDevice } from "../../../../gpu/device.js";
import { allowReadback } from "../../../../debug/perf-guards.js";
import { f16ToF32 } from "../../../../loader/dtype-utils.js";
import { readBufferSlice } from "../../../../memory/buffer-pool.js";
import { getOperatorClass, canonicalizeProbeStage } from './stage-names.js';
import { buildOpId } from "../execution/operator-identity.js";

import { getDriftPolicyId } from "../policy/drift-policy.js";
import { maybeWriteFixtureSnapshot } from './tsir-fixture-writer.js';


const STAGE_DEFAULT_CATEGORY = {
  image_features_out: 'embed',
  glmocr_vision_patch_input: 'embed',
  glmocr_vision_patch_bias: 'embed',
  glmocr_vision_patch_projection: 'embed',
  glmocr_vision_attention_residual: 'embed',
  glmocr_vision_layer_out: 'embed',
  glmocr_vision_postnorm: 'embed',
  glmocr_vision_spatial_merge: 'embed',
  glmocr_vision_downsample: 'embed',
  glmocr_vision_merger_projection: 'embed',
  glmocr_vision_merger_normalized: 'embed',
  glmocr_vision_merger_gelu: 'embed',
  glmocr_vision_merger_gate: 'embed',
  glmocr_vision_merger_up: 'embed',
  glmocr_vision_merger_activated: 'embed',
  glmocr_vision_merger_output: 'embed',
  embed_weight_row: 'embed',
  embed_out: 'embed',
  prefill_base_embedding_out: 'embed',
  prefill_embedding_override_out: 'embed',
  per_layer_embed_out: 'embed',
  // Attention stages (per-layer)
  attn_input: 'attn',
  post_input_norm: 'attn',
  attn_normed: 'attn',
  linear_qkv_proj: 'attn',
  linear_z_proj: 'attn',
  linear_a_proj: 'attn',
  linear_b_proj: 'attn',
  linear_core_out: 'attn',
  q_proj: 'attn',
  k_proj: 'attn',
  v_proj: 'attn',
  q_norm: 'attn',
  q_scale: 'attn',
  k_norm: 'attn',
  v_norm: 'attn',
  q_rope: 'attn',
  k_rope: 'attn',
  attn_scores: 'attn',
  attn_core_out: 'attn',
  attn_out: 'attn',
  o_proj: 'attn',
  post_attn: 'attn',
  // FFN stages (per-layer)
  per_layer_projection_in: 'ffn',
  per_layer_projection_scaled: 'ffn',
  per_layer_input: 'ffn',
  per_layer_input_gate: 'ffn',
  per_layer_input_activation: 'ffn',
  per_layer_input_projection: 'ffn',
  post_per_layer_input_norm: 'ffn',
  post_per_layer_input: 'ffn',
  ffn_normed: 'ffn',
  ffn_in: 'ffn',
  ffn_gate: 'ffn',
  ffn_up: 'ffn',
  ffn_act: 'ffn',
  ffn_out: 'ffn',
  layer_out: 'ffn',
  // Final stages
  pre_final_norm: 'logits',
  final_norm: 'logits',
  logits: 'logits',
  logits_final: 'logits',
};


function matchesLayer(layers, layerIdx) {
  if (!layers || layers.length === 0) return true;
  if (layerIdx === undefined || layerIdx === null) return false;
  return layers.includes(layerIdx);
}


function resolveTokens(tokens, numTokens) {
  const raw = tokens && tokens.length > 0 ? tokens : [0];
  
  const resolved = [];
  for (const t of raw) {
    const idx = t < 0 ? numTokens + t : t;
    if (idx >= 0 && idx < numTokens) {
      resolved.push(idx);
    }
  }
  return resolved;
}


function getTraceLogger(category, layerIdx) {
  switch (category) {
    case 'attn':
      return ( message) =>  (trace.attn)(layerIdx ?? -1, message);
    case 'ffn':
      return ( message) =>  (trace.ffn)(layerIdx ?? -1, message);
    case 'kv':
      return ( message) =>  (trace.kv)(layerIdx ?? -1, message);
    case 'loader':
      return ( message) => trace.loader(message);
    case 'kernels':
      return ( message) => trace.kernels(message);
    case 'logits':
      return ( message) => trace.logits(message);
    case 'embed':
      return ( message) => trace.embed(message);
    case 'sample':
      return ( message) => trace.sample(message);
    case 'buffers':
      return ( message) => trace.buffers(message);
    case 'perf':
      return ( message) => trace.perf(message);
    case 'all':
    default: {
      return ( message) => trace.embed(message);
    }
  }
}

function formatProbeNumber(value) {
  return Number.isFinite(value) ? value.toFixed(4) : String(value);
}

function alignUp4(value) {
  return Math.ceil(value / 4) * 4;
}

async function readGpuScalar(buffer, elementOffset, dtype, bytesPerElement, representation) {
  const byteOffset = elementOffset * bytesPerElement;
  const alignedOffset = Math.floor(byteOffset / 4) * 4;
  const offsetWithinRead = byteOffset - alignedOffset;
  const readback = await readBufferSlice(buffer, alignedOffset, Math.max(4, bytesPerElement));
  if (bytesPerElement === 8) return decodeSnapshotData(readback, dtype, representation)[0];
  if (dtype === 'f16') {
    const u16Array = new Uint16Array(readback);
    return f16ToF32(u16Array[offsetWithinRead / 2]);
  }
  return new Float32Array(readback, offsetWithinRead, 1)[0];
}

async function readTokenRow(buffer, tokenIdx, hiddenSize, dtype, isCpuBuffer, representation) {
  if (isCpuBuffer) {
    const start = tokenIdx * hiddenSize;
    const end = start + hiddenSize;
    return buffer.slice(start, end);
  }

  const bytesPerElement = snapshotElementBytes(dtype, representation);
  const byteOffset = tokenIdx * hiddenSize * bytesPerElement;
  const rowBytes = hiddenSize * bytesPerElement;
  const alignedOffset = Math.floor(byteOffset / 4) * 4;
  const offsetWithinRead = byteOffset - alignedOffset;
  const readSize = alignUp4(offsetWithinRead + rowBytes);
  const readback = await readBufferSlice(buffer, alignedOffset, readSize);
  if (bytesPerElement === 8) return decodeSnapshotData(readback, dtype, representation);
  const values = new Float32Array(hiddenSize);

  if (dtype === 'f16') {
    const u16Array = new Uint16Array(readback);
    const start = offsetWithinRead / 2;
    for (let i = 0; i < hiddenSize; i++) {
      values[i] = f16ToF32(u16Array[start + i]);
    }
    return values;
  }

  const f32Array = new Float32Array(readback, offsetWithinRead, hiddenSize);
  values.set(f32Array);
  return values;
}

function formatProbeStats(stats, firstNonFiniteIndex = -1) {
  const fields = [
    `min=${formatProbeNumber(stats.min)}`,
    `max=${formatProbeNumber(stats.max)}`,
    `mean=${formatProbeNumber(stats.mean)}`,
    `std=${formatProbeNumber(stats.std)}`,
    `maxAbs=${formatProbeNumber(stats.maxAbs)}`,
    `valid=${stats.validCount}`,
    `nan=${stats.nanCount}`,
    `inf=${stats.infCount}`,
    `zero=${stats.zeroCount}`,
  ];
  if (firstNonFiniteIndex >= 0) {
    fields.push(`firstNonFinite=${firstNonFiniteIndex}`);
  }
  return fields.join(', ');
}


// A probe decodes a tensor by its declared storage, not by its component dtype alone:
// a two-F32 tensor has F32 components but eight-byte logical elements.
export function tensorProbeOptions(tensor) {
  return { dtype: tensor.dtype, precision: tensor.precision, components: tensor.components,
    elementStrideBytes: tensor.elementStrideBytes };
}

const RESOLVED_VOID = Promise.resolve();

export function runProbes(stage, buffer, options) {
  if (!options || typeof options !== 'object') {
    return runProbesAsync(stage, buffer, options);
  }
  if (!buffer) return RESOLVED_VOID;
  try {
    const hasPairedMeta = options.precision !== undefined
      || options.components !== undefined
      || options.elementStrideBytes !== undefined;
    const diag = options.operatorDiagnostics;
    const hasActivity = diag?.activity != null;
    const hasDiagCapture = Boolean(diag?.tsirFixture?.dir || (diag?.enabled && diag?.emitter));
    const hasActiveProbes = !options.recorder && Boolean(options.probes && options.probes.length > 0);
    if (!hasPairedMeta && !hasActivity && !hasDiagCapture && !hasActiveProbes) {
      return RESOLVED_VOID;
    }
  } catch (error) {
    return Promise.reject(error);
  }
  return runProbesAsync(stage, buffer, options);
}

async function runProbesAsync(stage, buffer, options) {
  const { layerIdx, numTokens, hiddenSize, probes, recorder, dtype = 'f32' } = options;
  if (!buffer) return;
  await options.operatorDiagnostics?.activity?.probe(stage, buffer, options);
  const representation = { precision: options.precision, components: options.components,
    elementStrideBytes: options.elementStrideBytes };
  const elementBytes = snapshotElementBytes(dtype, representation);
  if (elementBytes === 8 && buffer.size !== undefined && buffer.size < numTokens * hiddenSize * elementBytes) {
    throw new Error('Paired probe buffer is smaller than its declared logical shape.');
  }
  // Skip when a recorder is in flight unless operatorDiagnostics is
  // actively capturing (diagnose mode emitter or tsirFixture writer).
  if (recorder
    && !options.operatorDiagnostics?.enabled
    && !options.operatorDiagnostics?.tsirFixture?.dir) return;

  const isCpuBuffer = buffer instanceof Float32Array || buffer instanceof Float64Array;
  const storedCpuComponents = isCpuBuffer && elementBytes === 8 ? buffer : null;
  if (storedCpuComponents) {
    if (!(storedCpuComponents instanceof Float32Array)) throw new Error('Paired CPU probes require stored F32 components.');
    buffer = decodeSnapshotData(storedCpuComponents.buffer.slice(storedCpuComponents.byteOffset,
      storedCpuComponents.byteOffset + storedCpuComponents.byteLength), dtype, representation);
  }
  const device = isCpuBuffer ? null : getDevice();
  if (!isCpuBuffer && !device) return;

  const diagnostics = options.operatorDiagnostics ?? null;
  // TSIR fixture writer: when operatorDiagnostics.tsirFixture.dir is
  // set and the stage maps to a Doppler-to-CSL handoff or TSIR
  // boundary point, capture the activation tensor as a .npy file under
  // <dir>/layer_<layerIdx>/<tsirStage>.npy for Doe validators and
  // splice receipts.
  if (diagnostics?.tsirFixture?.dir) {
    if (elementBytes === 8) throw new Error('Scalar TSIR fixture export does not support paired storage; use full operator captures.');
    const tsirRecord = await maybeWriteFixtureSnapshot(stage, buffer, {
      tsirFixture: diagnostics.tsirFixture,
      layerIdx,
      numTokens,
      hiddenSize,
      dtype,
      recorder,
    });
    if (tsirRecord) {
      const recordList = (diagnostics.tsirFixture.records ??= []);
      recordList.push(tsirRecord);
    }
  }
  const canonicalStage = canonicalizeProbeStage(stage);
  if (diagnostics?.enabled && diagnostics.emitter && canonicalStage) {
    const opId = buildOpId(canonicalStage, layerIdx);
    const operatorClass = getOperatorClass(canonicalStage);
    const captureLevel = resolveCapturePolicy(opId, diagnostics.captureConfig, operatorClass);
    const capture = await buildDiagnosticCapture(captureLevel, buffer, {
      isCpuBuffer,
      ...representation,
      shape: [numTokens, hiddenSize],
      dtype,
      recorder,
    });
    if (capture && storedCpuComponents) {
      capture.storageDigest = `sha256:${sha256BytesHex(new Uint8Array(storedCpuComponents.buffer,
        storedCpuComponents.byteOffset, storedCpuComponents.byteLength))}`;
      if (captureLevel === 'full') capture.storageComponents = Array.from(storedCpuComponents);
    }
    if (capture && options.storageLayout) {
      capture.storageLayout = { ...options.storageLayout };
    }
    diagnostics.emitter.emitRecord(canonicalStage, {
      layerIdx,
      phase: options.phase ?? null,
      tokenIndex: options.tokenIndex ?? null,
      dtype,
      shapeSignature: `${numTokens}x${hiddenSize}`,
      opType: operatorClass,
      capturePolicy: captureLevel,
      driftPolicyId: getDriftPolicyId(operatorClass),
      capture,
      captureArtifactIds: capture ? [`${opId}:capture`] : [],
    });
  }

  if (!probes || probes.length === 0) return;
  if (recorder) return;

  const stageProbes = probes.filter((probe) => probe.stage === stage);
  if (stageProbes.length === 0) return;
  if (!isCpuBuffer && !allowReadback(`probe.${stage}`)) return;

  const bytesPerElement = snapshotElementBytes(dtype, representation);

  for (const probe of stageProbes) {
    if (!matchesLayer(probe.layers, layerIdx)) continue;

    const dims = Array.isArray(probe.dims) ? probe.dims : [];
    const includeStats = probe.stats === true;
    if (dims.length === 0 && !includeStats) continue;

    const tokens = resolveTokens(probe.tokens, numTokens);
    if (tokens.length === 0) continue;

    const category = probe.category && probe.category !== 'all'
      ? probe.category
      : STAGE_DEFAULT_CATEGORY[stage];
    const logger = getTraceLogger(category, layerIdx);
    const probeId = probe.id ? ` ${probe.id}` : '';

    for (const tokenIdx of tokens) {

      let statsText = null;
      if (includeStats) {
        const row = await readTokenRow(buffer, tokenIdx, hiddenSize, dtype, isCpuBuffer, representation);
        const firstNonFiniteIndex = row.findIndex((value) => !Number.isFinite(value));
        statsText = formatProbeStats(computeArrayStats(row), firstNonFiniteIndex);
      }

      const values = [];
      for (const dimIdx of dims) {
        if (dimIdx < 0 || dimIdx >= hiddenSize) {
          values.push(`${dimIdx}=out_of_range`);
          continue;
        }
        if (isCpuBuffer) {
          const idx = tokenIdx * hiddenSize + dimIdx;
          const value =  (buffer)[idx];
          values.push(`${dimIdx}=${value.toFixed(4)}`);
          continue;
        }
        const elementOffset = tokenIdx * hiddenSize + dimIdx;
        const value = await readGpuScalar(buffer, elementOffset, dtype, bytesPerElement, representation);
        values.push(`${dimIdx}=${formatProbeNumber(value)}`);
      }

      const fields = [`PROBE${probeId} stage=${stage} token=${tokenIdx}`];
      if (statsText) {
        fields.push(`stats=[${statsText}]`);
      }
      if (values.length > 0) {
        fields.push(`values=[${values.join(', ')}]`);
      }
      logger(fields.join(' '));
    }
  }
}


async function buildDiagnosticCapture(level, buffer, options) {
  if (level === 'none') return null;

  const { isCpuBuffer, shape, dtype, recorder } = options;
  const includeData = level === 'full';
  if (!isCpuBuffer && recorder) {
    return createDeferredDiagnosticCapture(level, buffer, {
      ...options,
      recorder,
      shape,
      dtype,
    });
  }
  const snapshot = isCpuBuffer
    ? snapshotFromArray(buffer, shape, dtype, { ...options, includeData })
    : await snapshotTensor(buffer, shape, dtype, { ...options, includeData });
  if (!snapshot?.ok) {
    return {
      level,
      error: snapshot?.error ?? 'capture-failed',
      shape,
      dtype,
      sample: null,
      stats: null,
    };
  }

  return {
    ...snapshot,
    level,
    shape: snapshot.shape,
    dtype: snapshot.dtype,
    sample: Array.isArray(snapshot.sample) ? snapshot.sample : null,
    sampleCoordinates: Array.isArray(snapshot.sampleCoordinates)
      ? snapshot.sampleCoordinates
      : null,
    fullTensorDigest: snapshot.fullTensorDigest ?? null,
    stats: snapshot.stats ?? null,
    hasNaN: snapshot.hasNaN === true,
    hasInf: snapshot.hasInf === true,
    data: Array.isArray(snapshot.data) ? snapshot.data : undefined,
  };
}

function createDeferredDiagnosticCapture(level, buffer, options) {
  const { recorder, shape, dtype } = options;
  const elementSize = snapshotElementBytes(dtype, options);
  const numElements = (shape ?? []).reduce((a, b) => a * b, 1);
  const readSize = numElements > 0
    ? Math.min(buffer.size, numElements * elementSize)
    : buffer.size;
  const staging = recorder.createTempBuffer(
    readSize, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, 'diagnostic_capture'
  );
  recorder.getEncoder().copyBufferToBuffer(buffer, 0, staging, 0, readSize);

  const capture = {
    level,
    shape,
    dtype,
    sample: null,
    sampleCoordinates: null,
    fullTensorDigest: null,
    stats: null,
    hasNaN: false,
    hasInf: false,
  };

  recorder.enqueueCompletionTask(async () => {
    let mapped = false;
    try {
      await staging.mapAsync(GPUMapMode.READ);
      mapped = true;
      const storedBytes = staging.getMappedRange().slice(0);
      const snapshot = snapshotFromArray(
        decodeSnapshotBytes(storedBytes, dtype, options),
        shape,
        dtype,
        { ...options, includeData: level === 'full' }
      );
      if (options.precision === 'two-f32') {
        capture.precision = options.precision;
        capture.components = 2;
        capture.elementStrideBytes = 8;
        capture.storageDigest = `sha256:${sha256BytesHex(new Uint8Array(storedBytes))}`;
        if (level === 'full') capture.storageComponents = Array.from(new Float32Array(storedBytes));
      }
      capture.shape = snapshot.shape;
      capture.dtype = snapshot.dtype;
      capture.sample = Array.isArray(snapshot.sample) ? snapshot.sample : null;
      capture.sampleCoordinates = Array.isArray(snapshot.sampleCoordinates)
        ? snapshot.sampleCoordinates
        : null;
      capture.fullTensorDigest = snapshot.fullTensorDigest ?? null;
      capture.stats = snapshot.stats ?? null;
      capture.hasNaN = snapshot.hasNaN === true;
      capture.hasInf = snapshot.hasInf === true;
      capture.data = Array.isArray(snapshot.data) ? snapshot.data : undefined;
    } catch (error) {
      capture.error = error instanceof Error ? error.message : String(error);
      capture.sample = null;
      capture.stats = null;
    } finally {
      if (mapped) {
        staging.unmap();
      }
      // Recorder owns destruction on successful completion, failed submission, or abort.
    }
  });

  return capture;
}

function decodeSnapshotBytes(data, dtype, options) {
  if (options.precision === 'two-f32') return decodeSnapshotData(data, dtype, options);
  if (dtype === 'f16') {
    const src = new Uint16Array(data);
    const decoded = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) {
      decoded[i] = f16ToF32(src[i]);
    }
    return decoded;
  }
  return new Float32Array(data);
}
