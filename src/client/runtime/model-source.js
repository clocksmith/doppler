import { canonicalizeLegacyEnumValues } from '../../config/legacy-enum-values.js';
import { readManifestFormat } from '../../config/manifest-format.js';
import { log } from '../../debug/index.js';
import { isCancellation } from '../../errors/doppler-error.js';
import { getManifestUrl, parseManifest } from '../../formats/rdrr/index.js';
import {
  assertBundledResolutionNotRevoked,
} from '../../config/revocation-policy.js';
import { buildQuickstartModelBaseUrl, resolveQuickstartModel } from '../doppler-registry.js';
import { importNodeModule } from '../../storage/runtime-env.js';
import { trimmedText } from '../../formats/require-value.js';

export function createDefaultNodeLoadProgressLogger() {
  return (event) => {
    const message = typeof event?.message === 'string' ? event.message.trim() : '';
    if (!message) return;
    log.info('doppler', message);
  };
}

export function resolveLoadProgressHandlers(options = {}, defaultLoadProgressLogger = null) {
  const onProgress = typeof options?.onProgress === 'function' ? options.onProgress : null;
  if (onProgress) {
    return {
      userProgress: onProgress,
      pipelineProgress: onProgress,
    };
  }
  if (typeof defaultLoadProgressLogger === 'function') {
    return {
      userProgress: defaultLoadProgressLogger,
      pipelineProgress: null,
    };
  }
  log.debug('doppler', 'resolveLoadProgressHandlers: no progress handler configured, returning null handlers');
  return {
    userProgress: null,
    pipelineProgress: null,
  };
}

export async function fetchManifestPayloadFromBaseUrl(baseUrl, signal, manifestUrl = getManifestUrl(baseUrl)) {
  if (/^file:\/\//i.test(manifestUrl)) {
    let text;
    try {
      const [{ readFile }, { fileURLToPath }] = await Promise.all([
        importNodeModule('node:fs/promises'),
        importNodeModule('node:url'),
      ]);
      text = await readFile(fileURLToPath(manifestUrl), { encoding: 'utf8', signal });
    } catch (error) {
      if (isCancellation(error, signal)) throw error;
      throw new Error(
        `Failed to read manifest from ${manifestUrl}: ${error?.message || String(error)}`
      );
    }
    return {
      text,
      manifest: parseManifest(text),
      manifestHash: await sha256ManifestText(text),
    };
  }
  const response = await fetch(manifestUrl, { signal });
  if (!response.ok) {
    throw new Error(`Failed to fetch manifest from ${manifestUrl}: ${response.status}`);
  }
  const text = await response.text();
  return {
    text,
    manifest: parseManifest(text),
    manifestHash: await sha256ManifestText(text),
  };
}

export function assertRegistryManifest(resolved, payload) {
  if (!resolved.expectedManifestHash) return;
  if (payload.manifest?.modelId !== resolved.modelId || payload.manifestHash !== resolved.expectedManifestHash) {
    throw new Error(`Manifest identity mismatch for ${resolved.modelId}: expected SHA-256 ${resolved.expectedManifestHash}, got ${payload.manifestHash} (${payload.manifest?.modelId}).`);
  }
}

function normalizeDigest(value) {
  const normalized = trimmedText(value).toLowerCase();
  if (!normalized) return null;
  return normalized.startsWith('sha256:') ? normalized.slice('sha256:'.length) : normalized;
}

export async function sha256ManifestText(value) {
  if (typeof crypto === 'undefined' || !crypto?.subtle) {
    throw new Error('weightsRef manifestDigest verification requires crypto.subtle.');
  }
  const bytes = new TextEncoder().encode(String(value));
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

function resolveWeightsRefBaseUrl(baseUrl, artifactRoot) {
  const root = trimmedText(artifactRoot);
  if (!root) {
    throw new Error('weightsRef.artifactRoot is required.');
  }
  if (/^(https?|file):\/\//i.test(root)) {
    return root.replace(/\/+$/, '');
  }
  if (root.startsWith('/')) {
    return root.replace(/\/+$/, '');
  }
  const base = trimmedText(baseUrl);
  if (!base) {
    throw new Error('Relative weightsRef.artifactRoot requires a model baseUrl.');
  }
  if (/^https?:\/\//i.test(base) || /^file:\/\//i.test(base)) {
    return new URL(root, base.endsWith('/') ? base : `${base}/`).toString().replace(/\/+$/, '');
  }
  return `${base.replace(/\/+$/, '')}/${root.replace(/^\/+/, '')}`.replace(/\/+$/, '');
}

function assertWeightsRefIdentity(variantManifest, weightsManifest, weightsRef, storageBaseUrl) {
  const modelId = variantManifest?.modelId ?? 'unknown';
  const expectedWeightCapsuleId = trimmedText(weightsRef?.weightCapsuleId);
  if (!expectedWeightCapsuleId) {
    throw new Error(`${modelId}: weightsRef.weightCapsuleId is required.`);
  }
  const variantWeightCapsuleId = trimmedText(variantManifest?.artifactIdentity?.weightCapsuleId);
  if (variantWeightCapsuleId && variantWeightCapsuleId !== expectedWeightCapsuleId) {
    throw new Error(
      `${modelId}: weightsRef.weightCapsuleId "${expectedWeightCapsuleId}" does not match ` +
      `manifest artifactIdentity.weightCapsuleId "${variantWeightCapsuleId}".`
    );
  }
  const storageWeightCapsuleId = trimmedText(weightsManifest?.artifactIdentity?.weightCapsuleId);
  if (storageWeightCapsuleId !== expectedWeightCapsuleId) {
    throw new Error(
      `${modelId}: weightsRef target ${storageBaseUrl} has artifactIdentity.weightCapsuleId ` +
      `"${storageWeightCapsuleId}", expected "${expectedWeightCapsuleId}".`
    );
  }
  const expectedShardSetHash = trimmedText(weightsRef?.shardSetHash);
  if (expectedShardSetHash) {
    const actualShardSetHash = trimmedText(weightsManifest?.artifactIdentity?.shardSetHash)
      || trimmedText(weightsManifest?.artifactIdentity?.weightCapsuleHash);
    if (actualShardSetHash !== expectedShardSetHash) {
      throw new Error(
        `${modelId}: weightsRef.shardSetHash "${expectedShardSetHash}" does not match ` +
        `target artifact identity "${actualShardSetHash}".`
      );
    }
  }
}

export async function resolveManifestArtifactSource(resolved, manifestPayload, signal) {
  const manifest = manifestPayload?.manifest;
  if (!manifest || typeof manifest !== 'object') {
    throw new Error('Manifest payload is required before artifact source resolution.');
  }
  const weightsRef = manifest.weightsRef;
  if (weightsRef == null) {
    return {
      ...resolved,
      manifest,
      manifestText: manifestPayload?.text ?? JSON.stringify(manifest),
      storageManifest: resolved?.storageManifest ?? manifest,
      storageManifestText: manifestPayload?.text ?? JSON.stringify(manifest),
      storageBaseUrl: resolved?.storageBaseUrl ?? resolved?.baseUrl ?? null,
      variantBaseUrl: resolved?.baseUrl ?? null,
      storageContext: resolved?.storageContext ?? resolved?.storage ?? null,
    };
  }

  const storageBaseUrl = resolveWeightsRefBaseUrl(resolved?.baseUrl, weightsRef.artifactRoot);
  const storageManifestPayload = await fetchManifestPayloadFromBaseUrl(storageBaseUrl, signal);
  const expectedManifestDigest = normalizeDigest(weightsRef.manifestDigest);
  if (expectedManifestDigest) {
    const actualManifestDigest = await sha256ManifestText(storageManifestPayload.text);
    if (actualManifestDigest !== expectedManifestDigest) {
      throw new Error(
        `${manifest.modelId ?? 'unknown'}: weightsRef.manifestDigest mismatch for ${storageBaseUrl}. ` +
        `Expected ${expectedManifestDigest}, got ${actualManifestDigest}.`
      );
    }
  }
  assertWeightsRefIdentity(manifest, storageManifestPayload.manifest, weightsRef, storageBaseUrl);
  return {
    ...resolved,
    baseUrl: storageBaseUrl,
    manifest,
    manifestText: manifestPayload?.text ?? JSON.stringify(manifest),
    storageManifest: storageManifestPayload.manifest,
    storageManifestText: storageManifestPayload.text,
    storageBaseUrl,
    variantBaseUrl: resolved?.baseUrl ?? null,
    trace: [
      ...(Array.isArray(resolved?.trace) ? resolved.trace : []),
      { source: 'weightsRef', id: storageBaseUrl, outcome: 'resolved' },
    ],
  };
}

export async function resolveModelSource(model) {
  const trace = [];
  const registryId = typeof model === 'string'
    ? model
    : trimmedText(model?.registryId);

  if (registryId) {
    try {
      const entry = await resolveQuickstartModel(registryId);
      const logicalModelId = trimmedText(model?.logicalModelId) || registryId;
      await assertBundledResolutionNotRevoked({
        logicalModelId,
        modelId: entry.modelId,
        sourceCheckpointId: entry.sourceCheckpointId,
        weightCapsuleId: entry.weightCapsuleId,
        manifestVariantId: entry.manifestVariantId,
      });
      trace.push({ source: 'quickstart-registry', id: registryId, outcome: 'resolved' });
      log.debug('doppler', `Model resolved via quickstart-registry: ${entry.modelId}`, { trace });
      return {
        logicalModelId,
        modelId: entry.modelId,
        baseUrl: trimmedText(model?.url) || buildQuickstartModelBaseUrl(entry),
        ...(entry.hostedSource ? {
          expectedManifestHash: entry.hostedSource.expectedManifestHash,
          manifestUrl: trimmedText(model?.url) ? undefined : entry.hostedSource.manifestUrl,
        } : {}),
        manifest: null,
        trace,
      };
    } catch (registryError) {
      if (trimmedText(model?.url)) throw registryError;
      if (registryError?.code === 'DOPPLER_REVOKED') throw registryError;
      trace.push({
        source: 'quickstart-registry',
        id: registryId,
        outcome: registryError?.message || 'not-found',
      });
    }
  }

  if (model && typeof model === 'object' && typeof model.url === 'string' && model.url.trim().length > 0) {
    const logicalModelId = trimmedText(model.logicalModelId) || model.url.trim();
    await assertBundledResolutionNotRevoked({ logicalModelId });
    trace.push({ source: 'url', id: model.url.trim(), outcome: 'resolved' });
    log.debug('doppler', `Model resolved via explicit url: ${model.url.trim()}`, { trace });
    return {
      logicalModelId,
      modelId: model.url.trim(),
      baseUrl: model.url.trim(),
      manifest: null,
      storageContext: model.storageContext || model.storage || null,
      storage: model.storage || model.storageContext || null,
      storageManifest: model.storageManifest && typeof model.storageManifest === 'object'
        ? model.storageManifest
        : null,
      storageBaseUrl: typeof model.storageBaseUrl === 'string' && model.storageBaseUrl.length > 0
        ? model.storageBaseUrl
        : null,
      trace,
    };
  }
  if (model && typeof model === 'object' && typeof model.url === 'string') {
    trace.push({ source: 'url', id: String(model.url), outcome: 'empty-url' });
  }

  if (model && typeof model === 'object' && model.manifest && typeof model.manifest === 'object') {
    const manifestText = typeof model.manifestText === 'string' && model.manifestText.length > 0
      ? model.manifestText
      : null;
    const expectedManifestHash = normalizeDigest(model.manifestHash);
    if (expectedManifestHash && !manifestText) {
      throw new Error('Inline manifestHash requires manifestText so byte identity can be verified.');
    }
    const actualManifestHash = manifestText ? await sha256ManifestText(manifestText) : null;
    if (expectedManifestHash && actualManifestHash !== expectedManifestHash) {
      throw new Error(
        `Inline manifest hash mismatch: expected ${expectedManifestHash}, got ${actualManifestHash}.`
      );
    }
    // An inline manifest object written before 0.2.0 is read like manifest text (legacy spellings canonicalized).
    const manifest = manifestText ? parseManifest(manifestText)
      : canonicalizeLegacyEnumValues(readManifestFormat(model.manifest));
    const declaredModelId = typeof model.manifest.modelId === 'string' ? model.manifest.modelId : '';
    if (declaredModelId && manifest.modelId && declaredModelId !== manifest.modelId) {
      throw new Error(
        `Inline manifest modelId mismatch: object declares ${declaredModelId}, text declares ${manifest.modelId}.`
      );
    }
    const modelId = typeof manifest.modelId === 'string' && manifest.modelId.length > 0
      ? manifest.modelId
      : 'manifest';
    const logicalModelId = trimmedText(model.logicalModelId) || modelId;
    await assertBundledResolutionNotRevoked({
      logicalModelId,
      modelId,
      sourceCheckpointId: manifest.artifactIdentity?.sourceCheckpointId,
      weightCapsuleId: manifest.artifactIdentity?.weightCapsuleId,
      manifestVariantId: manifest.artifactIdentity?.manifestVariantId,
      artifactVariantId: actualManifestHash === null ? null : `sha256:${actualManifestHash}`,
    });
    trace.push({ source: 'inline-manifest', id: modelId, outcome: 'resolved' });
    log.debug('doppler', `Model resolved via inline manifest: ${modelId}`, { trace });
    return {
      logicalModelId,
      modelId,
      baseUrl: typeof model.baseUrl === 'string' && model.baseUrl.length > 0 ? model.baseUrl : null,
      manifest,
      manifestText,
      manifestHash: actualManifestHash,
      storageContext: model.storageContext || model.storage || null,
      storage: model.storage || model.storageContext || null,
      storageManifest: model.storageManifest && typeof model.storageManifest === 'object'
        ? model.storageManifest
        : null,
      storageBaseUrl: typeof model.storageBaseUrl === 'string' && model.storageBaseUrl.length > 0
        ? model.storageBaseUrl
        : null,
      trace,
    };
  }

  const traceDescription = trace.length > 0
    ? trace.map((entry) => `${entry.source} (${entry.outcome})`).join(', ')
    : 'no sources attempted';
  throw new Error(
    `Model not found. Attempted: ${traceDescription}. ` +
    'doppler.load expects a quickstart registry id, { registryId }, { url }, or { manifest, baseUrl? }.'
  );
}
