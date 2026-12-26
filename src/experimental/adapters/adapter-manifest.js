import {
  VALID_LORA_TARGET_MODULES,
  DEFAULT_ADAPTER_VALIDATION_CONFIG,
} from '../../config/schema/index.js';
import { resolveLoRAWeightLayout } from '../../config/lora-layouts.js';

export const DEFAULT_ADAPTER_MANIFEST_DEFAULTS = {
  version: '1.0.0',
  checksumAlgorithm: 'sha256',
  weightsFormat: 'safetensors',
  tensorDtype: 'f32',
};

// ============================================================================
// JSON Schema Definition (as TypeScript const for runtime validation)
// ============================================================================


// ============================================================================
// Validation Functions
// ============================================================================


export function validateManifest(manifest) {
  const errors = [];

  if (!manifest || typeof manifest !== 'object') {
    return { valid: false, errors: [{ field: 'root', message: 'Manifest must be an object' }] };
  }

  const m = manifest;

  // Required fields
  if (!m.id || typeof m.id !== 'string') {
    errors.push({ field: 'id', message: 'id is required and must be a string', value: m.id });
  } else if (!/^[a-zA-Z0-9_-]+$/.test(m.id)) {
    errors.push({ field: 'id', message: 'id must only contain alphanumeric characters, underscores, and hyphens', value: m.id });
  }

  if (!m.name || typeof m.name !== 'string') {
    errors.push({ field: 'name', message: 'name is required and must be a string', value: m.name });
  } else if (m.name.length > 256) {
    errors.push({ field: 'name', message: 'name must not exceed 256 characters', value: m.name });
  }

  if (!m.baseModel || typeof m.baseModel !== 'string') {
    errors.push({ field: 'baseModel', message: 'baseModel is required and must be a string', value: m.baseModel });
  }

  const { minRank, maxRank, minAlpha } = DEFAULT_ADAPTER_VALIDATION_CONFIG;

  if (typeof m.rank !== 'number' || !Number.isInteger(m.rank) || m.rank < minRank || m.rank > maxRank) {
    errors.push({ field: 'rank', message: `rank must be an integer between ${minRank} and ${maxRank}`, value: m.rank });
  }

  if (typeof m.alpha !== 'number' || m.alpha < minAlpha) {
    errors.push({ field: 'alpha', message: `alpha must be a number >= ${minAlpha}`, value: m.alpha });
  }

  if (!Array.isArray(m.targetModules) || m.targetModules.length === 0) {
    errors.push({ field: 'targetModules', message: 'targetModules must be a non-empty array', value: m.targetModules });
  } else {
    const uniqueModules = new Set();
    for (const mod of m.targetModules) {
      if (!VALID_LORA_TARGET_MODULES.includes(mod)) {
        errors.push({ field: 'targetModules', message: `Invalid target module: ${mod}`, value: mod });
      }
      if (uniqueModules.has(mod)) {
        errors.push({ field: 'targetModules', message: `Duplicate target module: ${mod}`, value: mod });
      }
      uniqueModules.add(mod);
    }
  }

  // Optional fields validation
  if (m.weightsLayout !== undefined) {
    try { resolveLoRAWeightLayout(m.weightsLayout); }
    catch (error) { errors.push({ field: 'weightsLayout', message: error.message, value: m.weightsLayout }); }
  }
  if (m.version !== undefined && typeof m.version === 'string') {
    if (!/^\d+\.\d+\.\d+(-[a-zA-Z0-9.]+)?$/.test(m.version)) {
      errors.push({ field: 'version', message: 'version must follow semantic versioning', value: m.version });
    }
  }

  if (m.checksum !== undefined && typeof m.checksum === 'string') {
    if (!/^[a-fA-F0-9]{64}$/.test(m.checksum)) {
      errors.push({ field: 'checksum', message: 'checksum must be a 64-character hex string', value: m.checksum });
    }
  }

  if (m.checksumAlgorithm !== undefined) {
    if (m.checksumAlgorithm !== 'sha256' && m.checksumAlgorithm !== 'blake3') {
      errors.push({ field: 'checksumAlgorithm', message: 'checksumAlgorithm must be sha256 or blake3', value: m.checksumAlgorithm });
    }
  }

  if (m.weightsFormat !== undefined) {
    const validFormats = ['safetensors', 'npz', 'json', 'binary'];
    if (!validFormats.includes(m.weightsFormat)) {
      errors.push({ field: 'weightsFormat', message: `weightsFormat must be one of: ${validFormats.join(', ')}`, value: m.weightsFormat });
    }
  }

  if (m.tensors !== undefined && Array.isArray(m.tensors)) {
    for (let i = 0; i < m.tensors.length; i++) {
      const tensor = m.tensors[i];
      if (!tensor.name || typeof tensor.name !== 'string') {
        errors.push({ field: `tensors[${i}].name`, message: 'tensor name is required', value: tensor.name });
      }
      if (!Array.isArray(tensor.shape) || tensor.shape.length !== 2) {
        errors.push({ field: `tensors[${i}].shape`, message: 'tensor shape must be [rows, cols]', value: tensor.shape });
      }
    }
  }

  return { valid: errors.length === 0, errors };
}

export function applyAdapterManifestDefaults(manifest) {
  if (!manifest || typeof manifest !== 'object') {
    throw new Error('Adapter manifest must be an object');
  }

  const merged = { ...manifest };
  if (!merged.version) {
    merged.version = DEFAULT_ADAPTER_MANIFEST_DEFAULTS.version;
  }
  if (!merged.checksumAlgorithm) {
    merged.checksumAlgorithm = DEFAULT_ADAPTER_MANIFEST_DEFAULTS.checksumAlgorithm;
  }
  if (!merged.weightsFormat) {
    merged.weightsFormat = DEFAULT_ADAPTER_MANIFEST_DEFAULTS.weightsFormat;
  }

  if (Array.isArray(merged.tensors)) {
    merged.tensors = merged.tensors.map((tensor) => {
      if (tensor && typeof tensor === 'object' && !tensor.dtype) {
        return { ...tensor, dtype: DEFAULT_ADAPTER_MANIFEST_DEFAULTS.tensorDtype };
      }
      return tensor;
    });
  }

  return merged;
}


export function parseManifest(json) {
  let parsed;
  try {
    parsed = JSON.parse(json);
  } catch (e) {
    throw new Error(`Invalid JSON: ${e.message}`);
  }

  const validation = validateManifest(parsed);
  if (!validation.valid) {
    const errorMessages = validation.errors.map(e => `${e.field}: ${e.message}`).join('; ');
    throw new Error(`Manifest validation failed: ${errorMessages}`);
  }

  return parsed;
}


export function serializeManifest(manifest, pretty = false) {
  const validation = validateManifest(manifest);
  if (!validation.valid) {
    const errorMessages = validation.errors.map(e => `${e.field}: ${e.message}`).join('; ');
    throw new Error(`Cannot serialize invalid manifest: ${errorMessages}`);
  }

  return JSON.stringify(manifest, null, pretty ? 2 : undefined);
}


export function createManifest(options) {
  return {
    version: '1.0.0',
    checksumAlgorithm: 'sha256',
    weightsFormat: 'safetensors',
    ...options,
  };
}
