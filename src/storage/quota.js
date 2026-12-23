import { DopplerErrorBase } from '../errors/doppler-error.js';


import { log } from '../debug/index.js';
import { getRuntimeConfig } from '../config/runtime.js';


function getQuotaConfig() {
  return getRuntimeConfig().loading.storage.quota;
}

// Cached persistence state

let persistenceState = null;


export function isStorageAPIAvailable() {
  return typeof navigator !== 'undefined' &&
    !!navigator.storage &&
    typeof navigator.storage.estimate === 'function';
}


export function isOPFSAvailable() {
  return typeof navigator !== 'undefined' &&
    !!navigator.storage &&
    typeof navigator.storage.getDirectory === 'function';
}


export function isIndexedDBAvailable() {
  return typeof indexedDB !== 'undefined';
}


export async function getQuotaInfo() {
  if (!isStorageAPIAvailable()) {
    // Return conservative defaults when API unavailable
    return {
      usage: 0,
      quota: 0,
      available: 0,
      usagePercent: 0,
      persisted: false,
      lowSpace: true,
      criticalSpace: true
    };
  }

  try {
    const estimate = await navigator.storage.estimate();
    const usage = estimate.usage || 0;
    const quota = estimate.quota || 0;
    const available = Math.max(0, quota - usage);

    // Check persistence state
    const persisted = await isPersisted();

    return {
      usage,
      quota,
      available,
      usagePercent: quota > 0 ? (usage / quota) * 100 : 0,
      persisted,
      lowSpace: available < getQuotaConfig().lowSpaceThresholdBytes,
      criticalSpace: available < getQuotaConfig().criticalSpaceThresholdBytes
    };
  } catch (error) {
    log.warn('Quota', `Failed to get storage quota: ${ (error).message}`);
    return {
      usage: 0,
      quota: 0,
      available: 0,
      usagePercent: 0,
      persisted: false,
      lowSpace: true,
      criticalSpace: true
    };
  }
}


export async function isPersisted() {
  if (persistenceState !== null) {
    return persistenceState;
  }

  if (!isStorageAPIAvailable() || typeof navigator.storage.persisted !== 'function') {
    persistenceState = false;
    return false;
  }

  try {
    persistenceState = await navigator.storage.persisted();
    return persistenceState;
  } catch (error) {
    log.warn('Quota', `Failed to check persistence status: ${ (error).message}`);
    persistenceState = false;
    return false;
  }
}


export async function requestPersistence() {
  if (!isStorageAPIAvailable() || typeof navigator.storage.persist !== 'function') {
    return {
      granted: false,
      reason: 'Storage API not available'
    };
  }

  // Check if already persisted
  const alreadyPersisted = await isPersisted();
  if (alreadyPersisted) {
    return {
      granted: true,
      reason: 'Already persisted'
    };
  }

  try {
    const granted = await navigator.storage.persist();
    persistenceState = granted;

    if (granted) {
      return {
        granted: true,
        reason: 'Persistence granted'
      };
    } else {
      // Browser may deny based on heuristics (engagement, bookmarked, etc.)
      return {
        granted: false,
        reason: 'Browser denied persistence request (try bookmarking the site)'
      };
    }
  } catch (error) {
    return {
      granted: false,
      reason: `Persistence request failed: ${ (error).message}`
    };
  }
}


export function isQuotaExceededError(error) {
  return error instanceof QuotaExceededError
    || (typeof error === 'object' && error !== null && error.name === 'QuotaExceededError');
}

export function resolveAdvisoryQuotaOptions(options = {}) {
  const allowRaw = options?.allowAdvisoryQuotaBypass;
  if (allowRaw !== undefined && typeof allowRaw !== 'boolean') {
    throw new Error('allowAdvisoryQuotaBypass must be a boolean when provided.');
  }
  const allowAdvisoryQuotaBypass = allowRaw === true;
  if (!allowAdvisoryQuotaBypass) {
    return {
      allowAdvisoryQuotaBypass: false,
      maxAuthorizedBytes: null,
    };
  }
  const maxAuthorizedBytes = options?.maxAuthorizedBytes;
  if (
    typeof maxAuthorizedBytes !== 'number'
    || !Number.isFinite(maxAuthorizedBytes)
    || maxAuthorizedBytes < 0
  ) {
    throw new Error('allowAdvisoryQuotaBypass requires a finite non-negative maxAuthorizedBytes ceiling.');
  }
  return {
    allowAdvisoryQuotaBypass: true,
    maxAuthorizedBytes,
  };
}


export async function checkSpaceAvailable(requiredBytes, options = {}) {
  const advisoryQuota = resolveAdvisoryQuotaOptions(options);
  const info = await getQuotaInfo();

  if (advisoryQuota.allowAdvisoryQuotaBypass) {
    const maxAuthorizedBytes = advisoryQuota.maxAuthorizedBytes;
    const hasSpace = requiredBytes <= maxAuthorizedBytes;
    const shortfall = hasSpace ? 0 : requiredBytes - maxAuthorizedBytes;
    return {
      hasSpace,
      info,
      shortfall,
      advisoryBypassed: hasSpace && info.available < requiredBytes,
      authorizedLimitBytes: maxAuthorizedBytes,
    };
  }

  const hasSpace = info.available >= requiredBytes;
  const shortfall = hasSpace ? 0 : requiredBytes - info.available;

  return {
    hasSpace,
    info,
    shortfall
  };
}

export async function assertSpaceAvailable(requiredBytes, options = {}) {
  const spaceCheck = await checkSpaceAvailable(requiredBytes, options);
  if (!spaceCheck.hasSpace) {
    throw new QuotaExceededError(
      requiredBytes,
      spaceCheck.authorizedLimitBytes ?? spaceCheck.info.available
    );
  }
  return spaceCheck;
}


export function formatBytes(bytes) {
  if (typeof bytes !== 'number' || Number.isNaN(bytes)) return 'NaN';
  if (bytes <= 0) return '0 B';

  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const k = 1024;
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  const value = bytes / Math.pow(k, i);

  return `${value.toFixed(i > 0 ? 2 : 0)} ${units[i]}`;
}


async function calculateDirectorySize(dirHandle) {
  let totalSize = 0;

  const entries =  ( (dirHandle)).entries();
  for await (const [_name, handle] of entries) {
    if (handle.kind === 'file') {
      try {
        const file = await  (handle).getFile();
        totalSize += file.size;
      } catch (_e) {
        // File might be locked or inaccessible
      }
    } else if (handle.kind === 'directory') {
      totalSize += await calculateDirectorySize( (handle));
    }
  }

  return totalSize;
}


export class QuotaExceededError extends DopplerErrorBase {
  
  constructor(required, available) {
    super(`Insufficient storage: need ${formatBytes(required)}, have ${formatBytes(available)}`);
    this.name = 'QuotaExceededError';
    
    this.required = required;
    
    this.available = available;
    
    this.shortfall = required - available;
  }
}

