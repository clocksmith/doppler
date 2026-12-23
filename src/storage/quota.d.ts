import { DopplerErrorBase } from '../errors/doppler-error.js';
/**
 * quota.ts - Storage Quota Management
 *
 * Handles:
 * - Storage persistence requests (navigator.storage.persist())
 * - Quota detection and monitoring
 * - Graceful quota exhaustion handling
 *
 * @module storage/quota
 */

/**
 * Storage quota information
 */
export interface QuotaInfo {
  /** Current storage usage in bytes */
  usage: number;
  /** Total available quota in bytes */
  quota: number;
  /** Available space (quota - usage) */
  available: number;
  /** Usage as percentage of quota */
  usagePercent: number;
  /** Whether storage is persisted */
  persisted: boolean;
  /** True if available < 500MB */
  lowSpace: boolean;
  /** True if available < 100MB */
  criticalSpace: boolean;
}

/**
 * Persistence request result
 */
export interface PersistenceResult {
  granted: boolean;
  reason: string;
}

/**
 * Explicit non-persistent acquisition options for advisory storage quota checks
 */
export interface SpaceCheckOptions {
  allowAdvisoryQuotaBypass?: boolean;
  maxAuthorizedBytes?: number;
}

/**
 * Space check result
 */
export interface SpaceCheckResult {
  hasSpace: boolean;
  info: QuotaInfo;
  shortfall: number;
  advisoryBypassed?: boolean;
  authorizedLimitBytes?: number;
}

/**
 * Checks if the Storage API is available
 */
export declare function isStorageAPIAvailable(): boolean;

/**
 * Checks if OPFS is available
 */
export declare function isOPFSAvailable(): boolean;

/**
 * Checks if IndexedDB is available
 */
export declare function isIndexedDBAvailable(): boolean;

/**
 * Gets current storage quota information
 */
export declare function getQuotaInfo(): Promise<QuotaInfo>;

/**
 * Checks if storage is currently persisted
 */
export declare function isPersisted(): Promise<boolean>;

/**
 * Requests persistent storage from the browser
 */
export declare function requestPersistence(): Promise<PersistenceResult>;

/**
 * Checks if there's enough space for a download
 */
export declare function checkSpaceAvailable(
  requiredBytes: number,
  options?: SpaceCheckOptions
): Promise<SpaceCheckResult>;

/**
 * Checks available space and throws QuotaExceededError if insufficient
 */
export declare function assertSpaceAvailable(
  requiredBytes: number,
  options?: SpaceCheckOptions
): Promise<SpaceCheckResult>;

/**
 * Returns true if an error represents storage quota exhaustion
 */
export declare function isQuotaExceededError(error: unknown): boolean;

/**
 * Normalizes and validates advisory quota bypass options
 */
export declare function resolveAdvisoryQuotaOptions(options?: SpaceCheckOptions): {
  allowAdvisoryQuotaBypass: boolean;
  maxAuthorizedBytes: number | null;
};

/**
 * Formats bytes into human-readable string
 */
export declare function formatBytes(bytes: number): string;

/**
 * Error class for quota-related errors
 */
export declare class QuotaExceededError extends DopplerErrorBase {
  readonly required: number;
  readonly available: number;
  readonly shortfall: number;
  constructor(required: number, available: number);
}
