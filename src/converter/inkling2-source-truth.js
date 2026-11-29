import { createSourceTruthPacket, forgeModelIRV2 } from './source-truth-forge.js';
import { sha256Hex } from '../formats/sha256.js';
import { stableSortObject } from '../formats/stable-sort-object.js';
import {
  resolveInkling2LoopSchedule,
  resolveInkling2LoopLayer,
  resolveInkling2LayerAttentionTypes,
  validateInkling2SourceHeader,
} from './inkling2-loop-source.js';

/** @param {unknown} value @returns {string} */
function canonicalSha256Digest(value) {
  return `sha256:${sha256Hex(JSON.stringify(stableSortObject(value)))}`;
}

/** @type {typeof import("./inkling2-source-truth.js").forgeInkling2SourceTruth} */
export function forgeInkling2SourceTruth(rawConfig, headerTensors, options = {}) {
  const validation = validateInkling2SourceHeader(rawConfig, headerTensors);
  const schedule = resolveInkling2LoopSchedule(rawConfig);
  const attention = resolveInkling2LayerAttentionTypes(rawConfig);
  if (!schedule || !attention) {
    throw new Error('forgeInkling2SourceTruth requires a valid Inkling 2 loop config.');
  }

  const configHash = options.configHash ?? canonicalSha256Digest(rawConfig);
  const headersArtifact = { tensors: headerTensors };
  const headersHash = options.headersHash ?? canonicalSha256Digest(headersArtifact);
  const modelId = options.modelId ?? 'inkling-2-mini-text-nvfp4-mxfp8';
  const checkpointId = options.checkpointId ?? 'thinkingmachines/Inkling-2-Mini';
  const repository = options.repository ?? 'thinkingmachines/Inkling-2-Mini';
  const revision = options.revision ?? 'c9d028302cd0f035fdf8e7e91f089a4ce94d2195';

  const sourceIdentity = {
    checkpointId,
    repository,
    revision,
    artifacts: [
      { artifactId: 'config', path: 'config.json', role: 'source-config', hash: configHash },
      { artifactId: 'headers', path: 'model.safetensors.index.json', role: 'tensor-headers', hash: headersHash },
    ],
  };

  const sources = {
    config: { content: rawConfig, hash: configHash },
    headers: { content: headersArtifact, hash: headersHash },
  };

  const packet = createSourceTruthPacket({
    modelId,
    sourceIdentity,
    defaultAuthorship: { kind: 'tool', actor: 'inkling2-loop-source-adapter' },
    candidateAudit: { generated: 1, rejected: 0, acceptedProposalId: 'inkling2-mini-pinned-source-v1' },
    facts: [
      { id: 'source.model_type', subject: 'model', predicate: 'modelType', source: { artifactId: 'config', file: 'config.json', pointer: '/model_type' } },
      { id: 'text.model_type', subject: 'component.text_decoder', predicate: 'modelType', source: { artifactId: 'config', file: 'config.json', pointer: '/text_config/model_type' } },
      { id: 'text.hidden_size', subject: 'component.text_decoder', predicate: 'hiddenSize', source: { artifactId: 'config', file: 'config.json', pointer: '/text_config/hidden_size' } },
      { id: 'text.num_hidden_layers', subject: 'component.text_decoder', predicate: 'weightLayers', source: { artifactId: 'config', file: 'config.json', pointer: '/text_config/num_hidden_layers' } },
      { id: 'text.vocab_size', subject: 'component.text_decoder', predicate: 'embeddingVocabSize', source: { artifactId: 'config', file: 'config.json', pointer: '/text_config/vocab_size' } },
      { id: 'text.unpadded_vocab_size', subject: 'head.text_lm', predicate: 'unpaddedVocabSize', source: { artifactId: 'config', file: 'config.json', pointer: '/text_config/unpadded_vocab_size' } },
      { id: 'text.sliding_window_size', subject: 'state.kv_slots', predicate: 'slidingWindow', source: { artifactId: 'config', file: 'config.json', pointer: '/text_config/sliding_window_size' } },
      { id: 'text.loop_config', subject: 'schedule.text_loop', predicate: 'loopConfig', source: { artifactId: 'config', file: 'config.json', pointer: '/text_config/loop_config' } },
      { id: 'text.n_routed_experts', subject: 'component.text_decoder', predicate: 'numExperts', source: { artifactId: 'config', file: 'config.json', pointer: '/text_config/n_routed_experts' } },
      { id: 'vision.model_type', subject: 'component.vision_encoder', predicate: 'modelType', source: { artifactId: 'config', file: 'config.json', pointer: '/vision_config/model_type' } },
      { id: 'drafter.block_size', subject: 'component.speculative_drafter', predicate: 'blockSize', source: { artifactId: 'config', file: 'config.json', pointer: '/mtp_config/block_size' } },
      { id: 'tensor.embed', subject: 'tensor.embed', predicate: 'header', source: { kind: 'tensor-header', artifactId: 'headers', file: 'model.safetensors.index.json', tensorName: 'model.llm.embed.weight' } },
      { id: 'tensor.unembed', subject: 'tensor.unembed', predicate: 'header', source: { kind: 'tensor-header', artifactId: 'headers', file: 'model.safetensors.index.json', tensorName: 'model.llm.unembed.weight' } },
      { id: 'tensor.layer0_w13_nvfp4', subject: 'tensor.layer0_w13', predicate: 'header', source: { kind: 'tensor-header', artifactId: 'headers', file: 'model.safetensors.index.json', tensorName: 'model.llm.layers.0.mlp.experts.w13_weight' } },
      { id: 'tensor.layer20_w13_mxfp8', subject: 'tensor.layer20_w13', predicate: 'header', source: { kind: 'tensor-header', artifactId: 'headers', file: 'model.safetensors.index.json', tensorName: 'model.llm.layers.20.mlp.experts.w13_weight' } },
    ],
    unresolvedFacts: [
      {
        id: 'vision.entry_point_qualification',
        subject: 'entry.vision_encode',
        predicate: 'qualification',
        confidence: 'unsupported',
        reason: 'Vision preprocessing, encoder, and projector are preserved in source topology and qualified separately after text parity.',
        source: { artifactId: 'config', file: 'config.json', pointer: '/vision_config' },
      },
      {
        id: 'drafter.entry_point_qualification',
        subject: 'entry.drafter_speculate',
        predicate: 'qualification',
        confidence: 'unsupported',
        reason: 'Bundled MTP speculative drafter is preserved in source topology and qualified separately against ordinary decode.',
        source: { artifactId: 'config', file: 'config.json', pointer: '/mtp_config' },
      },
    ],
    topology: {
      components: [
        {
          id: 'text_decoder',
          type: 'fixed-loop-moe-decoder',
          role: 'primary',
          factRefs: ['source.model_type', 'text.model_type', 'text.hidden_size', 'text.num_hidden_layers', 'text.loop_config', 'text.n_routed_experts'],
          properties: {
            hiddenSize: { $fact: 'text.hidden_size' },
            weightLayers: { $fact: 'text.num_hidden_layers' },
            executionLayers: schedule.executionLayers,
            expertFormatByLayer: validation.expertFormatByLayer,
          },
        },
        {
          id: 'vision_encoder',
          type: 'vision-encoder',
          role: 'multimodal-preserved',
          factRefs: ['vision.model_type'],
          properties: { tensorCount: validation.visionTensors, lowered: false },
        },
        {
          id: 'speculative_drafter',
          type: 'mtp-drafter',
          role: 'speculative-preserved',
          factRefs: ['drafter.block_size'],
          properties: { blockSize: { $fact: 'drafter.block_size' }, tensorCount: validation.drafterTensors, lowered: false },
        },
      ],
      blockClasses: [
        {
          id: 'sliding_nvfp4',
          kind: 'inkling2-sliding-nvfp4',
          factRefs: ['text.sliding_window_size', 'tensor.layer0_w13_nvfp4'],
          geometry: { attention: 'sliding_attention', slidingWindow: { $fact: 'text.sliding_window_size' } },
          normalization: { rmsNorm: true, valueNormNoGamma: true },
          positional: { rope: false, projectedRelativeBias: true, sink: true },
          feedForward: { moe: true, expertFormat: 'nvfp4', w13RowLayout: 'interleaved' },
          phaseBehavior: { prefill: true, decode: true },
        },
        {
          id: 'full_nvfp4',
          kind: 'inkling2-full-nvfp4',
          factRefs: ['tensor.layer0_w13_nvfp4'],
          geometry: { attention: 'full_attention', dynamicShortConv: true, logScaling: true },
          normalization: { rmsNorm: true, valueNormNoGamma: true, splitQKVNorms: true },
          positional: { rope: false, projectedRelativeBias: true, sink: true },
          feedForward: { moe: true, expertFormat: 'nvfp4', w13RowLayout: 'interleaved' },
          phaseBehavior: { prefill: true, decode: true },
        },
        {
          id: 'sliding_mxfp8',
          kind: 'inkling2-sliding-mxfp8',
          factRefs: ['text.sliding_window_size', 'tensor.layer20_w13_mxfp8'],
          geometry: { attention: 'sliding_attention', slidingWindow: { $fact: 'text.sliding_window_size' } },
          normalization: { rmsNorm: true, valueNormNoGamma: true },
          positional: { rope: false, projectedRelativeBias: true, sink: true },
          feedForward: { moe: true, expertFormat: 'mxfp8', w13RowLayout: 'interleaved' },
          phaseBehavior: { prefill: true, decode: true },
        },
        {
          id: 'full_mxfp8',
          kind: 'inkling2-full-mxfp8',
          factRefs: ['tensor.layer20_w13_mxfp8'],
          geometry: { attention: 'full_attention', dynamicShortConv: true, logScaling: true },
          normalization: { rmsNorm: true, valueNormNoGamma: true, splitQKVNorms: true },
          positional: { rope: false, projectedRelativeBias: true, sink: true },
          feedForward: { moe: true, expertFormat: 'mxfp8', w13RowLayout: 'interleaved' },
          phaseBehavior: { prefill: true, decode: true },
        },
      ],
      blockSchedules: [
        {
          id: 'text_decoder.fixed_loop_48',
          componentId: 'text_decoder',
          factRefs: ['text.num_hidden_layers', 'text.loop_config'],
          blocks: Array.from({ length: schedule.executionLayers }, (_, stepIdx) => {
            const { weightIndex } = resolveInkling2LoopLayer(schedule, stepIdx);
            const isSliding = attention.weightLayerTypes[weightIndex] === 'sliding_attention';
            const fmt = validation.expertFormatByLayer[weightIndex];
            return { index: stepIdx, blockClassId: `${isSliding ? 'sliding' : 'full'}_${fmt}` };
          }),
        },
      ],
      stateSpaces: [
        {
          id: 'text_decoder.kv_slots',
          kind: 'mixed-geometry-kv',
          persistence: 'session',
          factRefs: ['text.sliding_window_size', 'text.loop_config'],
          contract: {
            totalSlots: schedule.executionLayers,
            ringSlots: attention.slotCounts.sliding,
            contiguousSlots: attention.slotCounts.full,
            slidingWindow: attention.slidingWindow,
          },
        },
        {
          id: 'text_decoder.conv_slots',
          kind: 'packed-short-conv',
          persistence: 'session',
          factRefs: ['text.loop_config'],
          contract: {
            totalSlots: schedule.executionLayers,
            buffers: ['kConv', 'vConv', 'postAttnConv', 'postMlpConv'],
          },
        },
      ],
      tensorRoleBindings: [
        {
          id: 'text_decoder.embedding',
          componentId: 'text_decoder',
          role: 'token-embedding',
          factRefs: ['tensor.embed', 'text.vocab_size'],
          selector: { exact: 'model.llm.embed.weight' },
        },
        {
          id: 'text_decoder.unembed',
          componentId: 'text_decoder',
          role: 'lm-head',
          factRefs: ['tensor.unembed', 'text.unpadded_vocab_size'],
          selector: { exact: 'model.llm.unembed.weight', unpadRows: { $fact: 'text.unpadded_vocab_size' } },
        },
        {
          id: 'text_decoder.experts_nvfp4',
          componentId: 'text_decoder',
          role: 'moe-experts-nvfp4',
          factRefs: ['tensor.layer0_w13_nvfp4'],
          selector: { layerRange: [0, 19], format: 'nvfp4', rowInterleavedW13: true },
        },
        {
          id: 'text_decoder.experts_mxfp8',
          componentId: 'text_decoder',
          role: 'moe-experts-mxfp8',
          factRefs: ['tensor.layer20_w13_mxfp8'],
          selector: { layerRange: [20, 23], format: 'mxfp8', rowInterleavedW13: true },
        },
      ],
      entryPoints: [
        {
          id: 'text.generate',
          componentId: 'text_decoder',
          kind: 'generate',
          status: 'lowered',
          phases: ['prefill', 'decode'],
          factRefs: ['text.model_type', 'text.loop_config'],
        },
        {
          id: 'vision.encode',
          componentId: 'vision_encoder',
          kind: 'vision-encode',
          status: 'unlowered',
          phases: [],
          reason: 'Vision preprocessing, encoder, and projector are preserved in source topology and qualified separately after text parity.',
          factRefs: ['vision.model_type'],
        },
        {
          id: 'drafter.speculate',
          componentId: 'speculative_drafter',
          kind: 'speculative-draft',
          status: 'unlowered',
          phases: [],
          reason: 'Bundled MTP speculative drafter is preserved in source topology and qualified separately against ordinary decode.',
          factRefs: ['drafter.block_size'],
        },
      ],
      outputHeads: [
        {
          id: 'text.lm_head',
          componentId: 'text_decoder',
          kind: 'untied-softcapped-causal-lm',
          factRefs: ['tensor.unembed', 'text.unpadded_vocab_size'],
        },
      ],
      supportScope: {
        sourceTopology: 'complete',
        loweredEntryPoints: ['text.generate'],
        qualifiedEntryPoints: [],
        unloweredEntryPoints: ['vision.encode', 'drafter.speculate'],
      },
    },
  }, sources);

  return {
    receipt: forgeModelIRV2(packet, sources),
    validation,
  };
}
