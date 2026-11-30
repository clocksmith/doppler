import { LORA_MODULE_ALIASES } from '../../inference/pipelines/text/lora.js';
import { applyAdapterManifestDefaults, validateManifest } from './adapter-manifest.js';
import { log } from '../../debug/index.js';
import { computeCanonicalSha256 } from '../../formats/canonical-hash.js';
import { resolveLoRAWeightLayout } from '../../config/lora-layouts.js';
import {
  assertBundledResolutionNotRevoked,
  authorizeBundledAdapter,
} from '../../config/revocation-policy.js';

export const parseLoRATensorName = (name) => {
  const text = String(name || '');
  const match = text.match(/(?:^|\.)layers?\.?(\d+)\.(?:[A-Za-z0-9_]+\.)*?((?:[qkvo]_proj\.linear|o_proj\.gate_proj)|[A-Za-z0-9_]+)\.lora_([ab])(?:\.[A-Za-z0-9_]+)?$/i);
  if (!match) return null;
  const layer = parseInt(match[1], 10);
  const rawModule = match[2].toLowerCase();
  const module = rawModule === 'o_proj.gate_proj'
    ? 'o_gate_proj'
    : LORA_MODULE_ALIASES[rawModule.replace(/\.linear$/, '')];
  if (!module) return null;
  const kind = match[3].toLowerCase() === 'a' ? 'a' : 'b';
  return { layer, module, kind };
};

function resolveAdapterLayout(manifest, options) {
  if (manifest.weightsLayout !== undefined && options.weightsLayout !== undefined
    && manifest.weightsLayout !== options.weightsLayout) {
    throw new Error('LoRA manifest weight layout conflicts with the requested format.');
  }
  return resolveLoRAWeightLayout(options.weightsLayout === undefined ? manifest.weightsLayout : options.weightsLayout);
}

function retainTensorShape(weights, kind, shape, layout) {
  const axis = kind === 'a' ? layout.aRankAxis : layout.bRankAxis;
  if (!Array.isArray(shape) || shape.length !== 2
    || !shape.every(value => Number.isSafeInteger(value) && value > 0) || shape[axis] !== weights.rank) {
    throw new Error(`LoRA ${kind.toUpperCase()} shape conflicts with ${layout.name} layout and rank ${weights.rank}.`);
  }
  weights[`${kind}Shape`] = Object.freeze([...shape]);
  weights.weightsLayout = layout.name;
}


const decodeBase64ToFloat32 = (base64) => {
  let binary;
  if (typeof atob === 'function') {
    const decoded = atob(base64);
    binary = new Uint8Array(decoded.length);
    for (let i = 0; i < decoded.length; i++) {
      binary[i] = decoded.charCodeAt(i);
    }
  } else if (typeof Buffer !== 'undefined') {
    binary = new Uint8Array(Buffer.from(base64, 'base64'));
  } else {
    throw new Error('Base64 decode not supported in this environment');
  }
  return new Float32Array(binary.buffer.slice(binary.byteOffset, binary.byteOffset + binary.byteLength));
};


const toFloat32Array = async (tensor, options) => {
  if (tensor.data) return new Float32Array(tensor.data);
  if (tensor.base64) return decodeBase64ToFloat32(tensor.base64);
  if (tensor.opfsPath && options.readOPFS) {
    const data = await options.readOPFS(tensor.opfsPath);
    return new Float32Array(data);
  }
  if (tensor.url && options.fetchUrl) {
    const data = await options.fetchUrl(tensor.url);
    if (tensor.opfsPath && options.writeOPFS) {
      await options.writeOPFS(tensor.opfsPath, data);
    }
    return new Float32Array(data);
  }
  throw new Error(`LoRA tensor ${tensor.name} missing data`);
};


const validateShape = (tensor, data) => {
  const dtype = tensor.dtype;
  if (!dtype) {
    throw new Error(`LoRA tensor ${tensor.name} missing dtype`);
  }
  if (dtype !== 'f32') {
    throw new Error(`LoRA tensor ${tensor.name} has unsupported dtype: ${dtype}`);
  }
  const [rows, cols] = tensor.shape;
  const expected = rows * cols;
  if (data.length !== expected) {
    throw new Error(`LoRA tensor ${tensor.name} shape mismatch: expected ${expected}, got ${data.length}`);
  }
};


function asArrayBuffer(data) {
  if (data instanceof ArrayBuffer) return data;
  if (ArrayBuffer.isView(data)) {
    return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
  }
  throw new Error('Expected ArrayBuffer or typed array data');
}

async function computeSHA256(data) {
  const input = data instanceof ArrayBuffer || ArrayBuffer.isView(data)
    ? data
    : asArrayBuffer(data);
  const hashBuffer = await crypto.subtle.digest('SHA-256', input);
  const hashArray = new Uint8Array(hashBuffer);
  return Array.from(hashArray).map(b => b.toString(16).padStart(2, '0')).join('');
}

function stripHashPrefix(value) {
  return String(value || '').replace(/^sha256:/i, '').toLowerCase();
}

function isUrl(value) {
  return /^https?:\/\//i.test(String(value || ''));
}

async function readPathBytes(sourcePath, options = {}) {
  const text = String(sourcePath || '').trim();
  if (!text) {
    throw new Error('LoRA weightsPath is required');
  }
  if (isUrl(text)) {
    if (options.fetchUrl) return options.fetchUrl(text);
    const res = await fetch(text);
    if (!res.ok) {
      throw new Error(`Failed to fetch LoRA weights: ${res.status}`);
    }
    return res.arrayBuffer();
  }
  if (options.readFile) {
    const path = options.resolvePath
      ? options.resolvePath(text)
      : (options.basePath ? `${String(options.basePath).replace(/\/$/, '')}/${text}` : text);
    return options.readFile(path);
  }
  if (options.readOPFS) {
    return options.readOPFS(text);
  }
  if (options.fetchUrl) {
    return options.fetchUrl(text);
  }
  throw new Error('Cannot load LoRA weightsPath without fetchUrl, readFile, or readOPFS');
}

async function assertChecksum(data, manifest) {
  const expected = stripHashPrefix(manifest.checksum);
  const algorithm = String(manifest.checksumAlgorithm || 'sha256').toLowerCase();
  if (algorithm !== 'sha256') {
    throw new Error(`Unsupported LoRA checksum algorithm: ${algorithm}`);
  }
  const computed = await computeSHA256(data);
  if (expected && computed.toLowerCase() !== expected) {
    throw new Error(`LoRA checksum mismatch: expected ${expected}, got ${computed}`);
  }
  return `sha256:${computed}`;
}

async function loadExternalWeights(manifest, options = {}) {
  const format = String(manifest.weightsFormat || 'safetensors').toLowerCase();
  if (format !== 'safetensors') {
    throw new Error(`Unsupported LoRA weightsFormat for external weights: ${format}`);
  }
  const data = await readPathBytes(manifest.weightsPath, options);
  const sourceDigest = options.skipVerify
    ? `sha256:${await computeSHA256(data)}`
    : await assertChecksum(data, manifest);
  return loadLoRAFromSafetensors(asArrayBuffer(data), manifest, sourceDigest, options);
}

function assertCompleteAdapterLayers(adapter) {
  const targetModules = new Set(adapter.targetModules || []);
  const loadedModules = new Set();
  for (const [layerIndex, layer] of adapter.layers.entries()) {
    for (const [moduleName, weights] of Object.entries(layer)) {
      if (!targetModules.has(moduleName)) {
        throw new Error(
          `LoRA adapter layer ${layerIndex} contains module ${moduleName} outside targetModules.`
        );
      }
      const hasA = weights?.a instanceof Float32Array && weights.a.length > 0;
      const hasB = weights?.b instanceof Float32Array && weights.b.length > 0;
      if (!hasA || !hasB) {
        throw new Error(
          `LoRA adapter layer ${layerIndex} module ${moduleName} is incomplete; both lora_a and lora_b tensors are required.`
        );
      }
      loadedModules.add(moduleName);
    }
  }
  for (const moduleName of targetModules) {
    if (!loadedModules.has(moduleName)) {
      throw new Error(
        `LoRA adapter targetModules declares ${moduleName}, but no complete tensors were loaded for it.`
      );
    }
  }
}

async function buildAdapterExecutionIdentity(adapter, sourceDigest = null) {
  const tensors = [];
  const layers = [...adapter.layers.entries()]
    .sort(([left], [right]) => Number(left) - Number(right));
  for (const [layerIndex, layer] of layers) {
    for (const [moduleName, weights] of Object.entries(layer).sort(([left], [right]) => (
      left.localeCompare(right)
    ))) {
      if (!ArrayBuffer.isView(weights.a) || !ArrayBuffer.isView(weights.b)) {
        throw new Error(
          `LoRA adapter identity requires loaded tensor bytes for ${moduleName} at layer ${layerIndex}.`
        );
      }
      const [a, b] = sourceDigest
        ? [{ byteLength: weights.a.byteLength }, { byteLength: weights.b.byteLength }]
        : await Promise.all([weights.a, weights.b].map(async (tensor) => ({
          byteLength: tensor.byteLength,
          sha256: `sha256:${await computeSHA256(tensor)}`,
        })));
      tensors.push({
        layerIndex: Number(layerIndex),
        moduleName,
        rank: weights.rank,
        alpha: weights.alpha,
        scale: weights.scale,
        a,
        b,
        ...(resolveLoRAWeightLayout(weights.weightsLayout).identityLayout === null ? {} : {
          weightsLayout: weights.weightsLayout, aShape: weights.aShape, bShape: weights.bShape,
        }),
      });
    }
  }
  const core = {
    schema: 'doppler.lora-execution-identity/v1',
    id: String(adapter.id || '').trim() || null,
    name: String(adapter.name || '').trim(),
    version: String(adapter.version || '').trim() || null,
    baseModel: String(adapter.baseModel || '').trim(),
    rank: adapter.rank,
    alpha: adapter.alpha,
    targetModules: [...(adapter.targetModules || [])].sort(),
    sourceDigest,
    tensors,
  };
  return Object.freeze({
    schema: core.schema,
    id: core.id,
    name: core.name,
    tensorCount: tensors.length * 2,
    digest: computeCanonicalSha256(core),
  });
}

export async function finalizeLoRAAdapter(adapter, sourceDigest = null) {
  assertCompleteAdapterLayers(adapter);
  if (sourceDigest) {
    await assertBundledResolutionNotRevoked({ adapterId: adapter.id, adapterDigest: sourceDigest });
  }
  adapter.identity = await buildAdapterExecutionIdentity(adapter, sourceDigest);
  return authorizeBundledAdapter(adapter);
}

export async function loadLoRAWeights(path, options = {}) {
  if (path && typeof path === 'object') {
    const manifest = applyAdapterManifestDefaults(path);
    const validation = validateManifest(manifest);
    if (!validation.valid) {
      const errors = validation.errors.map(e => `${e.field}: ${e.message}`).join('; ');
      throw new Error(`Invalid LoRA manifest: ${errors}`);
    }
    const adapter = await loadLoRAFromManifest(manifest, options);
    return {
      adapter,
      manifest,
      loadedFromCache: false,
      checksumValid: manifest.checksum && !options.skipVerify ? true : undefined,
    };
  }

  let manifestJson;
  let loadedFromCache = false;

  const isUrl = path.startsWith('http://') || path.startsWith('https://');

  if (isUrl) {
    const res = await fetch(path);
    if (!res.ok) {
      throw new Error(`Failed to fetch LoRA manifest: ${res.status} ${res.statusText}`);
    }
    manifestJson = await res.text();
  } else if (options.readOPFS) {
    try {
      const buffer = await options.readOPFS(path);
      manifestJson = new TextDecoder().decode(buffer);
      loadedFromCache = true;
    } catch (e) {
      throw new Error(`Failed to read LoRA manifest from OPFS: ${e.message}`);
    }
  } else {
    throw new Error('Cannot load LoRA weights: path is not a URL and no OPFS reader provided');
  }

  let manifest;
  try {
    manifest = JSON.parse(manifestJson);
  } catch (e) {
    throw new Error(`Invalid LoRA manifest JSON: ${e.message}`);
  }

  manifest = applyAdapterManifestDefaults(manifest);
  const validation = validateManifest(manifest);
  if (!validation.valid) {
    const errors = validation.errors.map(e => `${e.field}: ${e.message}`).join('; ');
    throw new Error(`Invalid LoRA manifest: ${errors}`);
  }

  const baseUrl = isUrl ? path.substring(0, path.lastIndexOf('/') + 1) : '';

  const fetchWithBase = async (url) => {
    const fullUrl = url.startsWith('http') ? url : baseUrl + url;
    if (options.fetchUrl) {
      return options.fetchUrl(fullUrl);
    }
    const res = await fetch(fullUrl);
    if (!res.ok) {
      throw new Error(`Failed to fetch: ${res.status}`);
    }
    return res.arrayBuffer();
  };

  const manifestLoadOptions = isUrl
    ? {
        ...options,
        readFile: undefined,
        readOPFS: undefined,
        fetchUrl: fetchWithBase,
      }
    : { ...options, fetchUrl: fetchWithBase };
  const adapter = await loadLoRAFromManifest(manifest, manifestLoadOptions);

  let checksumValid;
  if (manifest.checksum && !options.skipVerify && Array.isArray(manifest.tensors) && manifest.tensors.length > 0) {
    const algorithm = manifest.checksumAlgorithm;
    if (algorithm !== 'sha256') {
      throw new Error(`Unsupported LoRA checksum algorithm: ${algorithm}`);
    } else if (manifest.tensors && manifest.tensors.length > 0) {
      // For inline tensors, compute checksum over concatenated tensor data
      const tensorBuffers = [];
      for (const tensor of manifest.tensors) {
        if (tensor.base64) {
          const decoded = decodeBase64ToFloat32(tensor.base64);
          tensorBuffers.push(decoded.buffer.slice(decoded.byteOffset, decoded.byteOffset + decoded.byteLength));
        } else if (tensor.data) {
          tensorBuffers.push(new Float32Array(tensor.data).buffer);
        }
      }
      if (tensorBuffers.length > 0) {
        const totalSize = tensorBuffers.reduce((sum, buf) => sum + buf.byteLength, 0);
        const combined = new Uint8Array(totalSize);
        let offset = 0;
        for (const buf of tensorBuffers) {
          combined.set(new Uint8Array(buf), offset);
          offset += buf.byteLength;
        }
        const computedHash = await computeSHA256(combined.buffer);
        checksumValid = computedHash.toLowerCase() === stripHashPrefix(manifest.checksum);
        if (!checksumValid) {
          throw new Error(`LoRA checksum mismatch: expected ${manifest.checksum}, got ${computedHash}`);
        }
      }
    }
  }

  return {
    adapter,
    manifest,
    loadedFromCache,
    checksumValid: manifest.checksum && !options.skipVerify && checksumValid !== false ? true : checksumValid,
  };
}


export async function loadLoRAFromManifest(manifest, options = {}) {
  const layout = resolveAdapterLayout(manifest, options);
  const checksum = stripHashPrefix(manifest?.checksum);
  await assertBundledResolutionNotRevoked({
    adapterId: manifest?.id,
    adapterDigest: checksum ? `sha256:${checksum}` : null,
  });
  if (manifest?.weightsPath && !Array.isArray(manifest.tensors)) {
    return loadExternalWeights(manifest, options);
  }

  const adapter = {
    id: manifest.id,
    name: manifest.name,
    version: manifest.version,
    baseModel: manifest.baseModel,
    rank: manifest.rank,
    alpha: manifest.alpha,
    targetModules: manifest.targetModules,
    layers: new Map(),
  };

  const tensors = manifest.tensors;
  if (!Array.isArray(tensors)) {
    throw new Error('LoRA manifest missing tensors array');
  }
  const total = tensors.length;
  let loaded = 0;

  for (const tensor of tensors) {
    const parsed = parseLoRATensorName(tensor.name);
    if (!parsed) {
      throw new Error(`Unrecognized LoRA tensor name: ${tensor.name}`);
    }

    let data;
    try {
      data = await toFloat32Array(tensor, options);
    } catch (error) {
      log.error('LoRA', `Failed to load tensor data for component "${tensor.name}" (layer=${parsed.layer}, module=${parsed.module}, kind=${parsed.kind}): ${error.message}`);
      throw error;
    }
    try {
      validateShape(tensor, data);
    } catch (error) {
      log.error('LoRA', `Shape validation failed for component "${tensor.name}" (layer=${parsed.layer}, module=${parsed.module}): ${error.message}`);
      throw error;
    }

    const layer = adapter.layers.get(parsed.layer) || {};
    const scale = manifest.rank > 0 ? manifest.alpha / manifest.rank : 1;

    if (!layer[parsed.module]) {
      layer[parsed.module] = {
        a: new Float32Array(0),
        b: new Float32Array(0),
        rank: manifest.rank,
        alpha: manifest.alpha,
        scale,
      };
    }

    if (parsed.kind === 'a') {
      layer[parsed.module].a = data;
    } else {
      layer[parsed.module].b = data;
    }
    retainTensorShape(layer[parsed.module], parsed.kind, tensor.shape, layout);

    adapter.layers.set(parsed.layer, layer);

    loaded++;
    if (options.onProgress) {
      options.onProgress(loaded, total);
    }
  }

  return finalizeLoRAAdapter(adapter);
}


export async function loadLoRAFromUrl(url, options = {}) {
  const result = await loadLoRAWeights(url, options);
  return result.adapter;
}


export function applyDeltaWeights(baseWeight, loraA, loraB, scale) {
  log.warn('LoRA', 'Direct weight fusion not implemented - use runtime application');
  return baseWeight;
}

export async function loadLoRAFromSafetensors(data, manifest, sourceDigest = null, options = {}) {
  const layout = resolveAdapterLayout(manifest, options);
  const buffer = asArrayBuffer(data);
  sourceDigest ??= `sha256:${await computeSHA256(buffer)}`;
  const view = new DataView(buffer);
  const headerSize = Number(view.getBigUint64(0, true));
  const headerJson = new TextDecoder().decode(
    new Uint8Array(buffer, 8, headerSize)
  );
  const header = JSON.parse(headerJson);

  const adapter = {
    id: manifest.id,
    name: manifest.name,
    version: manifest.version,
    baseModel: manifest.baseModel,
    rank: manifest.rank,
    alpha: manifest.alpha,
    targetModules: manifest.targetModules,
    layers: new Map(),
  };

  const dataOffset = 8 + headerSize;

  for (const [tensorName, tensorInfo] of Object.entries(header)) {
    if (tensorName === '__metadata__') continue;

    const parsed = parseLoRATensorName(tensorName);
    if (!parsed) {
      throw new Error(`Unrecognized LoRA safetensors tensor name: ${tensorName}`);
    }

    const [start, end] = tensorInfo.data_offsets;
    const tensorData = new Uint8Array(buffer, dataOffset + start, end - start);

    let floatData;
    if (tensorInfo.dtype === 'F32') {
      const aligned = tensorData.slice();
      floatData = new Float32Array(aligned.buffer, aligned.byteOffset, aligned.byteLength / 4);
    } else if (tensorInfo.dtype === 'F16' || tensorInfo.dtype === 'BF16') {
      const aligned = tensorData.slice();
      const f16View = new Uint16Array(aligned.buffer, aligned.byteOffset, aligned.byteLength / 2);
      floatData = new Float32Array(f16View.length);
      for (let i = 0; i < f16View.length; i++) {
        if (tensorInfo.dtype === 'F16') {
          floatData[i] = float16ToFloat32(f16View[i]);
        } else {
          floatData[i] = bfloat16ToFloat32(f16View[i]);
        }
      }
    } else {
      log.warn('LoRA', `Unsupported dtype ${tensorInfo.dtype} for component "${tensorName}" (layer=${parsed.layer}, module=${parsed.module}); skipping`);
      continue;
    }

    const shape = Array.isArray(tensorInfo.shape) ? tensorInfo.shape : [];
    const expected = shape.reduce((product, value) => product * Number(value || 0), 1);
    if (shape.length !== 2 || floatData.length !== expected) {
      throw new Error(`LoRA safetensors tensor ${tensorName} shape mismatch: expected ${expected}, got ${floatData.length}`);
    }

    const layer = adapter.layers.get(parsed.layer) || {};
    const scale = manifest.rank > 0 ? manifest.alpha / manifest.rank : 1;

    if (!layer[parsed.module]) {
      layer[parsed.module] = {
        a: new Float32Array(0),
        b: new Float32Array(0),
        rank: manifest.rank,
        alpha: manifest.alpha,
        scale,
      };
    }

    if (parsed.kind === 'a') {
      layer[parsed.module].a = floatData;
    } else {
      layer[parsed.module].b = floatData;
    }
    retainTensorShape(layer[parsed.module], parsed.kind, shape, layout);

    adapter.layers.set(parsed.layer, layer);
  }

  return finalizeLoRAAdapter(adapter, sourceDigest);
}


function float16ToFloat32(h) {
  const sign = (h & 0x8000) >> 15;
  const exp = (h & 0x7C00) >> 10;
  const frac = h & 0x03FF;

  if (exp === 0) {
    if (frac === 0) return sign ? -0 : 0;
    let e = -14;
    let m = frac;
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e--;
    }
    m &= 0x03FF;
    return (sign ? -1 : 1) * Math.pow(2, e) * (1 + m / 1024);
  }
  if (exp === 31) {
    return frac ? NaN : (sign ? -Infinity : Infinity);
  }

  return (sign ? -1 : 1) * Math.pow(2, exp - 15) * (1 + frac / 1024);
}


function bfloat16ToFloat32(bf) {
  const bytes = new Uint8Array(4);
  bytes[2] = bf & 0xFF;
  bytes[3] = (bf >> 8) & 0xFF;
  return new Float32Array(bytes.buffer)[0];
}
