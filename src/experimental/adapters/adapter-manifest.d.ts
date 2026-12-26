/**
 * Adapter Manifest Format Definition
 *
 * Defines the JSON schema and TypeScript types for adapter manifests.
 * This enables self-describing adapters with versioning, checksum validation,
 * and compatibility checking.
 *
 * @module adapters/adapter-manifest
 */

import type { LoRAModuleName } from '../../inference/pipelines/text/lora-types.js';

export declare const DEFAULT_ADAPTER_MANIFEST_DEFAULTS: {
  readonly version: '1.0.0';
  readonly checksumAlgorithm: 'sha256';
  readonly weightsFormat: 'safetensors';
  readonly tensorDtype: 'f32';
};

/**
 * Tensor specification for inline weight data.
 */
export interface AdapterTensorSpec {
  /** Tensor name following pattern: layer.{N}.{module}.lora_{a|b} */
  name: string;
  /** Shape as [rows, cols] */
  shape: [number, number];
  /** Data type (default: f32) */
  dtype?: 'f32' | 'f16' | 'bf16';
  /** Inline data as number array */
  data?: number[];
  /** Base64-encoded binary data */
  base64?: string;
  /** Path in OPFS storage */
  opfsPath?: string;
  /** URL to fetch tensor data from */
  url?: string;
}

/**
 * Adapter metadata for tracking provenance.
 */
export interface AdapterMetadata {
  /** Author or organization */
  author?: string;
  /** License identifier (e.g., 'MIT', 'Apache-2.0') */
  license?: string;
  /** Tags for categorization */
  tags?: string[];
  /** Description of training data */
  trainedOn?: string;
  /** Number of training epochs */
  epochs?: number;
  /** Training learning rate */
  learningRate?: number;
  /** Creation timestamp (ISO 8601) */
  createdAt?: string;
  /** Last update timestamp (ISO 8601) */
  updatedAt?: string;
  /** Additional custom metadata */
  [key: string]: unknown;
}

/**
 * Full adapter manifest structure.
 * This is the primary type for adapter definitions.
 */
export interface AdapterManifest {
  /** Unique identifier (UUID or slug) */
  id: string;
  /** Human-readable name */
  name: string;
  /** Semantic version (default: '1.0.0') */
  version?: string;
  /** Detailed description */
  description?: string;
  /** Base model identifier this adapter is compatible with */
  baseModel: string;
  /** LoRA rank (dimensionality) */
  rank: number;
  /** LoRA alpha scaling factor */
  alpha: number;
  /** List of modules this adapter modifies */
  targetModules: LoRAModuleName[];
  /** Content checksum for integrity verification */
  checksum?: string;
  /** Algorithm used for checksum */
  checksumAlgorithm?: 'sha256' | 'blake3';
  /** Format of weight tensors */
  weightsFormat?: 'safetensors' | 'npz' | 'json' | 'binary';
  weightsLayout?: import('../../config/lora-layouts.js').LoRAWeightLayoutName;
  /** Path or URL to weights file */
  weightsPath?: string;
  /** Size of weights file in bytes */
  weightsSize?: number;
  /** Inline tensor specifications */
  tensors?: AdapterTensorSpec[];
  /** Additional metadata */
  metadata?: AdapterMetadata;
}

/**
 * Minimal adapter manifest with only required fields.
 */
export type MinimalAdapterManifest = Pick<
  AdapterManifest,
  'id' | 'name' | 'baseModel' | 'rank' | 'alpha' | 'targetModules'
>;

/**
 * Adapter manifest validation result.
 */
export interface ManifestValidationResult {
  valid: boolean;
  errors: ManifestValidationError[];
}

/**
 * Validation error details.
 */
export interface ManifestValidationError {
  field: string;
  message: string;
  value?: unknown;
}

/**
 * Validates an adapter manifest against the schema.
 */
export declare function validateManifest(manifest: unknown): ManifestValidationResult;

export declare function applyAdapterManifestDefaults<T extends Record<string, unknown>>(manifest: T): T;

/**
 * Parses and validates a manifest from JSON string.
 */
export declare function parseManifest(json: string): AdapterManifest;

/**
 * Serializes an adapter manifest to JSON string.
 */
export declare function serializeManifest(manifest: AdapterManifest, pretty?: boolean): string;

/**
 * Creates a minimal valid manifest with defaults.
 */
export declare function createManifest(
  options: MinimalAdapterManifest & Partial<AdapterManifest>
): AdapterManifest;
