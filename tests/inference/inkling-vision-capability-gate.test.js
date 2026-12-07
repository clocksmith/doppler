import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { forgeInkling2SourceTruth } from '../../src/converter/inkling2-source-truth.js';
import { validateModelIRV2 } from '../../src/config/model-ir-v2.js';
import { InferencePipeline } from '../../src/inference/pipelines/text.js';
import { encodeImage } from '../../src/inference/pipelines/vision/index.js';
import { preprocessGemma4Image } from '../../src/inference/pipelines/vision/gemma4.js';
import {
  describeVisionUnavailable,
  executableVisionArchitectures,
  resolveVisionArchitectureSupport,
  resolveVisionCapability,
} from '../../src/inference/pipelines/vision/support.js';

const pinned = JSON.parse(
  readFileSync(new URL('../fixtures/inkling2-mini/official-source-metadata.json', import.meta.url), 'utf8')
);

// 1. Inkling ModelIR v2 keeps model.visual.* / vision.encode explicitly unlowered & unqualified
{
  const { receipt, validation } = forgeInkling2SourceTruth(pinned.config, pinned.tensors, {
    checkpointId: pinned.checkpointId,
    repository: pinned.checkpointId,
    revision: pinned.revision,
  });
  assert.equal(validateModelIRV2(receipt.modelIR).ok, true);
  assert.equal(validation.visionTensors, 422);
  assert.deepEqual(receipt.modelIR.supportScope.loweredEntryPoints, ['text.generate']);
  assert.deepEqual(receipt.modelIR.supportScope.qualifiedEntryPoints, []);
  assert.equal(receipt.modelIR.supportScope.unloweredEntryPoints.includes('vision.encode'), true);

  const visionEntry = receipt.modelIR.entryPoints.find((entry) => entry.id === 'vision.encode');
  assert.ok(visionEntry);
  assert.equal(visionEntry.status, 'unlowered');
}

// 2. Runtime vision capability stays fail-closed for Inkling text manifests and unlowered vision declarations
{
  const inklingTextManifest = {
    modelId: 'inkling-2-mini-text-nvfp4-mxfp8',
    modelType: 'transformer',
    quantizationInfo: { weights: 'bf16' },
  };
  const absentCapability = resolveVisionCapability(inklingTextManifest, {});
  assert.equal(absentCapability.state.visionCapable, false);
  assert.equal(absentCapability.state.imageTokenId, null);
  assert.equal(absentCapability.state.visionConfig, null);
  assert.equal(absentCapability.state.visionUnsupportedReason, null);

  // Even if a manifest mistakenly declares image_token_id + quantizationInfo.vision for inkling2,
  // resolveVisionCapability and encodeImage must remain fail-closed.
  const unloweredInklingManifest = {
    modelId: 'inkling-2-mini-unlowered-vision',
    image_token_id: 200011,
    quantizationInfo: { weights: 'bf16', vision: 'bf16' },
  };
  const unloweredCapability = resolveVisionCapability(unloweredInklingManifest, {
    visionConfig: { visionArchitecture: 'inkling2' },
  });
  assert.equal(unloweredCapability.state.visionCapable, false);
  assert.match(unloweredCapability.state.visionUnsupportedReason, /not executable/);
  assert.match(unloweredCapability.warning, /Vision unavailable/);

  const support = resolveVisionArchitectureSupport('inkling2');
  assert.deepEqual(support, {
    architecture: 'inkling2',
    declared: false,
    executable: false,
    reason: 'no vision encoder is implemented for this architecture',
  });
  assert.equal(executableVisionArchitectures().includes('inkling2'), false);

  await assert.rejects(
    () => encodeImage({
      pixels: new Uint8Array(4 * 4 * 3),
      width: 4,
      height: 4,
      visionConfig: { visionArchitecture: 'inkling2' },
      weights: {},
    }),
    /Unsupported vision architecture "inkling2"/
  );

  const pipeline = new InferencePipeline();
  assert.equal(pipeline.visionCapable, false);
  assert.equal(pipeline.capabilities.includes('multimodal'), false);
  assert.match(
    describeVisionUnavailable(unloweredCapability.state, 'image encoding'),
    /not executable/
  );
  await assert.rejects(
    () => pipeline.transcribeImage({ imageBytes: new Uint8Array(12), width: 2, height: 2 }),
    /does not support image transcription/
  );
}

// 3. Reference agreement on supported vision contract (Gemma 4)
{
  const gemmaManifest = {
    modelId: 'gemma-4-vision-contract',
    image_token_id: 255999,
    quantizationInfo: { weights: 'q4k', vision: 'f16' },
  };
  const gemmaVisionConfig = {
    visionArchitecture: 'gemma4',
    patchSize: 2,
    poolingKernelSize: 2,
    defaultOutputLength: 1,
    softTokenBudgetTiers: [1, 4],
  };
  const capability = resolveVisionCapability(gemmaManifest, { visionConfig: gemmaVisionConfig });
  assert.equal(capability.state.visionCapable, true);
  assert.equal(capability.state.visionUnsupportedReason, null);
  assert.equal(capability.state.imageTokenId, 255999);

  // Exact 4x4 RGB image at identity target size (4x4 = 2x2 patches of 2x2, pooled by 2x2 -> 1 soft token)
  const pixels = new Uint8Array(4 * 4 * 3);
  for (let y = 0; y < 4; y++) {
    for (let x = 0; x < 4; x++) {
      const idx = (y * 4 + x) * 3;
      pixels[idx] = x * 50;
      pixels[idx + 1] = y * 60;
      pixels[idx + 2] = (x + y) * 30;
    }
  }
  const actual = preprocessGemma4Image(pixels, 4, 4, gemmaVisionConfig, 1);
  assert.equal(actual.gridHeight, 2);
  assert.equal(actual.gridWidth, 2);
  assert.equal(actual.numPatches, 4);
  assert.equal(actual.outputLength, 1);
  assert.deepEqual(Array.from(actual.positions), [0, 0, 1, 0, 0, 1, 1, 1]);

  // Independent reference check for patch 0 (top-left 2x2) and patch 3 (bottom-right 2x2)
  const expectedPatch0 = [
    pixels[0] / 255, pixels[1] / 255, pixels[2] / 255,
    pixels[3] / 255, pixels[4] / 255, pixels[5] / 255,
    pixels[12] / 255, pixels[13] / 255, pixels[14] / 255,
    pixels[15] / 255, pixels[16] / 255, pixels[17] / 255,
  ];
  const patchArea = 3 * 2 * 2;
  for (let i = 0; i < patchArea; i++) {
    assert.ok(
      Math.abs(actual.patches[i] - expectedPatch0[i]) < 1e-6,
      `patch 0 mismatch at index ${i}: ${actual.patches[i]} vs ${expectedPatch0[i]}`
    );
  }

  // Invalid softTokenBudget tier must reject
  assert.throws(
    () => preprocessGemma4Image(pixels, 4, 4, gemmaVisionConfig, 2),
    /not in the allowed tiers/
  );
}

console.log('inkling-vision-capability-gate.test: ok');
