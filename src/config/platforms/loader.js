import { loadJson } from '../../formats/load-json.js';
import { log } from '../../debug/index.js';
import appleM3 from './apple-m3.json' with { type: 'json' };
import appleM2 from './apple-m2.json' with { type: 'json' };
import appleM1 from './apple-m1.json' with { type: 'json' };
import amdStrixHaloGfx1151 from './amd-strix-halo-gfx1151.json' with { type: 'json' };
import nvidiaRtx40 from './nvidia-rtx40.json' with { type: 'json' };
import nvidiaRtx30 from './nvidia-rtx30.json' with { type: 'json' };
import amdRdna3 from './amd-rdna3.json' with { type: 'json' };
import generic from './generic.json' with { type: 'json' };

let currentPlatform = null;

let currentCapabilities = null;

const platformCache = new Map();

let platformsBaseUrl = null;

// Detection order: the first matching profile wins.
const PACKAGED_PLATFORMS = new Map([
  ['apple-m3', appleM3],
  ['apple-m2', appleM2],
  ['apple-m1', appleM1],
  ['amd-strix-halo-gfx1151', amdStrixHaloGfx1151],
  ['nvidia-rtx40', nvidiaRtx40],
  ['nvidia-rtx30', nvidiaRtx30],
  ['amd-rdna3', amdRdna3],
  ['generic', generic],
]);

function normalizeDetectionValue(value) {
  if (value == null) {
    return '';
  }
  return String(value).toLowerCase().replace(/[^a-z0-9]+/g, '');
}

export function setPlatformsBaseUrl(baseUrl) {
  platformsBaseUrl = baseUrl;
  platformCache.clear();
  currentPlatform = null;
}

async function loadPlatformConfig(platformId, failures) {
  if (platformCache.has(platformId)) {
    return platformCache.get(platformId) || null;
  }

  try {
    const config = platformsBaseUrl
      ? await loadJson(`${platformId}.json`, platformsBaseUrl, 'Failed to load platform config')
      : structuredClone(PACKAGED_PLATFORMS.get(platformId));
    if (!config) {
      throw new Error('Failed to load platform config: empty document');
    }
    platformCache.set(platformId, config);
    return config;
  } catch (error) {
    // Detection continues without this profile, which can change kernel selection,
    // so the loss is reported with the result instead of looking like a non-match.
    if (!failures.some((failure) => failure.platformId === platformId)) {
      failures.push({ platformId, message: error instanceof Error ? error.message : String(error) });
    }
    return null;
  }
}

export async function detectPlatform(adapterInfo) {
  return detectPlatformInto(adapterInfo, []);
}

async function detectPlatformInto(adapterInfo, failures) {
  const vendor = normalizeDetectionValue(adapterInfo.vendor);
  const architecture = normalizeDetectionValue(adapterInfo.architecture);
  const device = normalizeDetectionValue(adapterInfo.device);
  const description = normalizeDetectionValue(adapterInfo.description);

  for (const platformId of PACKAGED_PLATFORMS.keys()) {
    const config = await loadPlatformConfig(platformId, failures);
    if (!config) continue;

    const detection = config.detection;
    let matches = true;

    const checkMatch = (actual, expected) => {
      if (!expected) return true;
      const expectedList = Array.isArray(expected) ? expected : [expected];
      return expectedList.some(exp => actual.includes(normalizeDetectionValue(exp)));
    };

    if (!checkMatch(vendor, detection.vendor)) matches = false;
    if (!checkMatch(architecture, detection.architecture)) matches = false;
    if (!checkMatch(device, detection.device)) matches = false;
    if (!checkMatch(description, detection.description)) matches = false;

    if (matches && !config.isGeneric) {
      currentPlatform = config;
      return config;
    }
  }

  log.info('Platform', 'No specific platform matched for adapter (vendor=' + (adapterInfo.vendor || 'unknown') + ', arch=' + (adapterInfo.architecture || 'unknown') + '), falling back to generic');
  const genericConfig = await loadPlatformConfig('generic', failures);
  if (genericConfig) {
    currentPlatform = genericConfig;
    return genericConfig;
  }

  log.info('Platform', 'Generic platform config not available, using built-in fallback');
  const fallback = {
    id: 'unknown',
    name: 'Unknown Platform',
    detection: {},
    isGeneric: true,
  };
  currentPlatform = fallback;
  return fallback;
}

export async function initializePlatform(adapter) {
  const adapterInfo = adapter.info;
  const loadFailures = [];
  const platform = await detectPlatformInto(adapterInfo, loadFailures);

  const features = adapter.features;
  currentCapabilities = {
    hasF16: features.has('shader-f16'),
    hasSubgroups: features.has('subgroups'),
    subgroupSize: features.has('subgroups') ? 32 : undefined,
    maxWorkgroupSize: adapter.limits.maxComputeWorkgroupSizeX,
    maxSharedMemory: adapter.limits.maxComputeWorkgroupStorageSize,
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
  };

  return {
    platform,
    capabilities: currentCapabilities,
    ...(loadFailures.length > 0 ? { loadFailures } : {}),
  };
}

export function getPlatform() {
  if (!currentPlatform) {
    throw new Error('Platform not initialized. Call initializePlatform() first.');
  }
  return currentPlatform;
}

export function clearPlatformCache() {
  platformCache.clear();
  currentPlatform = null;
  currentCapabilities = null;
}
