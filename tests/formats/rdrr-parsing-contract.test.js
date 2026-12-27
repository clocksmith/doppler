import assert from 'node:assert/strict';
import { createRDRRManifestFixture } from '../helpers/rdrr-manifest-fixture.js';

import { parseManifest } from '../../src/formats/rdrr/parsing.js';

function clone(value) {
  if (typeof structuredClone === 'function') {
    return structuredClone(value);
  }
  return JSON.parse(JSON.stringify(value));
}

const canonicalManifest = createRDRRManifestFixture();

// A manifest of a later format is refused, not read as if it were this one. One without a number is refused by the validator.
for (const version of [2, 0, 1.1, '2.0', 'next', null]) {
  assert.throws(() => parseManifest(JSON.stringify({ ...canonicalManifest, version })), /has format version .*; this release of Doppler reads version 1\./, `version ${JSON.stringify(version)}`);
}
assert.throws(() => parseManifest(JSON.stringify({ ...canonicalManifest, version: undefined })), /Invalid version: undefined/);
for (const version of [1, '1', '1.0']) {
  assert.equal(parseManifest(JSON.stringify({ ...canonicalManifest, version })).modelId, canonicalManifest.modelId);
}

{
  const missingSession = clone(canonicalManifest);
  delete missingSession.inference.session;
  assert.throws(
    () => parseManifest(JSON.stringify(missingSession)),
    /Invalid manifest:/,
    'transformer manifests must not parse without inference.session'
  );
}

{
  const legacySessionDefaults = clone(canonicalManifest);
  legacySessionDefaults.inference.sessionDefaults = legacySessionDefaults.inference.session;
  delete legacySessionDefaults.inference.session;
  assert.throws(
    () => parseManifest(JSON.stringify(legacySessionDefaults)),
    /Invalid manifest:/,
    'parser must not silently promote sessionDefaults to session'
  );
}

{
  const missingDecodeLoop = clone(canonicalManifest);
  delete missingDecodeLoop.inference.session.decodeLoop;
  assert.throws(
    () => parseManifest(JSON.stringify(missingDecodeLoop)),
    /Invalid manifest:/,
    'transformer manifests must not parse without inference.session.decodeLoop'
  );
}

{
  const identityManifest = clone(canonicalManifest);
  identityManifest.artifactIdentity = {
    sourceCheckpointId: 'google/gemma-3-1b-it@example',
    sourceRepo: 'google/gemma-3-1b-it',
    sourceRevision: 'example',
    sourceFormat: 'safetensors',
    conversionConfigPath: 'src/config/conversion/gemma3/gemma-3-1b-it-q4k-ehf16-af32.json',
    conversionConfigDigest: 'sha256:conversion-config',
    weightCapsuleId: 'gemma3-1b-text-q4k-ehf16-v1',
    weightCapsuleHash: 'sha256:weight-capsule',
    manifestVariantId: 'gemma3-1b-text-q4k-ehf16-af32-exec-v1',
    modalitySet: ['text'],
    materializationProfile: 'standard',
    artifactCompleteness: 'complete',
  };
  identityManifest.weightsRef = {
    weightCapsuleId: 'gemma3-1b-text-q4k-ehf16-v1',
    artifactRoot: 'models/local/gemma-3-1b-it-q4k-ehf16-af32',
    manifestDigest: 'sha256:manifest',
    shardSetHash: 'sha256:shard-set',
  };
  const parsed = parseManifest(JSON.stringify(identityManifest));
  assert.deepEqual(parsed.artifactIdentity, identityManifest.artifactIdentity);
  assert.deepEqual(parsed.weightsRef, identityManifest.weightsRef);
}

{
  const legacyIdentityManifest = clone(canonicalManifest);
  delete legacyIdentityManifest.artifactIdentity;
  delete legacyIdentityManifest.weightsRef;
  const parsed = parseManifest(JSON.stringify(legacyIdentityManifest));
  assert.equal(parsed.artifactIdentity, undefined);
  assert.equal(parsed.weightsRef, undefined);
}

{
  const invalidIdentityManifest = clone(canonicalManifest);
  invalidIdentityManifest.artifactIdentity = {
    weightCapsuleId: '',
  };
  assert.throws(
    () => parseManifest(JSON.stringify(invalidIdentityManifest)),
    /Invalid artifactIdentity\.weightCapsuleId/,
    'artifact identity fields must be non-empty when present'
  );
}

{
  const invalidWeightsRefManifest = clone(canonicalManifest);
  invalidWeightsRefManifest.weightsRef = {
    weightCapsuleId: 'gemma3-1b-text-q4k-ehf16-v1',
    artifactRoot: 'models/local/gemma-3-1b-it-q4k-ehf16-af32',
    shardSetHash: 'sha256:shard-set',
  };
  assert.throws(
    () => parseManifest(JSON.stringify(invalidWeightsRefManifest)),
    /Missing or invalid weightsRef\.manifestDigest/,
    'weightsRef must carry enough identity to resolve a shared weight capsule explicitly'
  );
}

{
  const manifestWithIntegrityExtensions = clone(canonicalManifest);
  manifestWithIntegrityExtensions.integrityExtensions = {
    contractVersion: 1,
    blockMerkle: {
      blockSize: 1048576,
      roots: {
        'model.embed_tokens.weight': 'sha256:embed-root',
        'model.layers.0.self_attn.q_proj.weight': 'sha256:qproj-root',
      },
    },
  };
  const parsed = parseManifest(JSON.stringify(manifestWithIntegrityExtensions));
  assert.deepEqual(
    parsed.integrityExtensions,
    manifestWithIntegrityExtensions.integrityExtensions
  );
}

{
  const invalidIntegrityExtensionsManifest = clone(canonicalManifest);
  invalidIntegrityExtensionsManifest.integrityExtensions = {
    contractVersion: 2,
    blockMerkle: {
      blockSize: 0,
      roots: {
        'model.embed_tokens.weight': '',
      },
    },
  };
  assert.throws(
    () => parseManifest(JSON.stringify(invalidIntegrityExtensionsManifest)),
    /Invalid integrityExtensions\./,
    'integrity extensions must fail closed when malformed or unsupported'
  );
}

// A generic shard hash inherits its declared algorithm. Normalization and a
// refresh/serialize round trip must never relabel a SHA-256 digest as BLAKE3.
{
  const sha = 'a'.repeat(64), blake = 'b'.repeat(64);
  const source = clone(canonicalManifest);
  source.hashAlgorithm = 'sha256';
  source.shards[0].hash = sha;
  delete source.shards[0].blake3;
  const parsed = parseManifest(JSON.stringify(source));
  assert.equal(parsed.shards[0].hash, sha);
  assert.equal(parsed.shards[0].blake3, undefined);
  assert.equal(Object.hasOwn(JSON.parse(JSON.stringify(parsed)).shards[0], 'blake3'), false);

  source.shards[0].blake3 = blake;
  const dualHash = parseManifest(JSON.stringify(source));
  assert.equal(dualHash.shards[0].hash, sha);
  assert.equal(dualHash.shards[0].blake3, blake, 'An explicitly supplied secondary digest is preserved');

  source.hashAlgorithm = 'blake3';
  source.shards[0].hash = blake;
  delete source.shards[0].blake3;
  const legacyBlake = parseManifest(JSON.stringify(source));
  assert.equal(legacyBlake.shards[0].hash, blake);
  assert.equal(legacyBlake.shards[0].blake3, blake, 'Legacy generic BLAKE3 hashes retain their correct alias');
}

console.log('rdrr-parsing-contract.test: ok');
