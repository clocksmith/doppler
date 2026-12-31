import assert from 'node:assert/strict';
import test from 'node:test';

import {
  bindAttentionPlan,
  createAttentionExecutor,
  executeBoundAttentionPlan,
  resolveAttentionPlan,
  resolveAttentionPlanForDispatch,
} from '../../src/inference/pipelines/text/attention/plan.js';
import {
  resolveRecordedAttentionDispatch,
} from '../../src/inference/pipelines/text/attention/interpreter/immediate.js';
import {
  failRecordedAttention,
  finalizeRecordedAttentionSuccess,
} from '../../src/inference/pipelines/text/attention/interpreter/recorded.js';
import {
  createRefactorReceipt,
  verifyRefactorReceipt,
} from '../../src/inference/refactor-receipt.js';
import { deepFreeze } from '../../src/formats/deep-freeze.js';
import { setDevice } from '../../src/gpu/device.js';

function createPlanInput() {
  return {
    phase: 'decode',
    geometry: {
      layerIdx: 3,
      numTokens: 1,
      numHeads: 8,
      numKVHeads: 2,
      headDim: 128,
      hiddenSize: 1024,
      currentSeqLen: 12,
    },
    dtypes: {
      input: 'f32',
      activation: 'f32',
      projection: 'f32',
      kv: 'f16',
      cachedK: 'f16',
      cachedV: 'f16',
      outputProjectionInput: 'f32',
      output: 'f32',
    },
    kv: {
      layout: 'contiguous',
      coldQuantMode: 'none',
      length: 13,
      pageSize: 0,
    },
    session: {
      useWideTileResidualFusion: false,
      retainQ4KMaterialization: false,
    },
    capabilities: {
      hasF16: true,
      hasSubgroups: true,
    },
    fusion: {
      inputNormProjection: true,
      qkvProjection: true,
      qkNorm: false,
      qkNormRoPE: false,
    },
    queryTransform: {
      scale: 1,
      rope: 'enabled',
    },
    outputGate: {
      enabled: false,
      tensorDtype: null,
      tensorElementCount: 0,
      kernelPathSupportsFusion: false,
    },
    outputProjection: {
      weightDtype: 'f16',
      hasResidual: true,
      residualDtype: 'f32',
      hasLoRA: false,
    },
    diagnosticsEligible: false,
    sharedKV: {
      reuses: false,
      stores: false,
    },
    diffusionGemmaDecoder: false,
  };
}

test('immediate and recorded modes consume the identical semantic plan', async () => {
  const immediatePlan = resolveAttentionPlan(createPlanInput());
  const recordedPlan = resolveAttentionPlan(createPlanInput());

  assert.equal(immediatePlan.id, recordedPlan.id);
  assert.deepEqual(immediatePlan, recordedPlan);
  assert.equal(JSON.stringify(immediatePlan).includes('GPU'), false);

  const immediateStages = [];
  const recordedStages = [];
  const immediate = bindAttentionPlan(immediatePlan, {});
  const recorded = bindAttentionPlan(recordedPlan, {});
  await executeBoundAttentionPlan(immediate, createAttentionExecutor('immediate', {
    attention: () => immediateStages.push('attention'),
  }));
  await executeBoundAttentionPlan(recorded, createAttentionExecutor('recorded', {
    attention: () => recordedStages.push('attention'),
  }));
  assert.deepEqual(immediateStages, recordedStages);
});

test('changing one semantic decision changes the plan identity', () => {
  const baseline = resolveAttentionPlan(createPlanInput());
  const changedInput = createPlanInput();
  changedInput.kv.layout = 'tiered';
  const changed = resolveAttentionPlan(changedInput);

  assert.notEqual(baseline.id, changed.id);
  assert.notEqual(baseline.attention.implementation, changed.attention.implementation);
});

test('query scaling and NoPE are immutable plan identity', () => {
  const baseline = resolveAttentionPlan(createPlanInput());
  const changedInput = createPlanInput();
  changedInput.queryTransform.scale = 3.87;
  changedInput.queryTransform.rope = 'disabled';
  const changed = resolveAttentionPlan(changedInput);

  assert.notEqual(baseline.id, changed.id);
  assert.deepEqual(changed.queryTransform, { scale: 3.87, rope: 'disabled' });
  assert.throws(() => resolveAttentionPlan({
    ...createPlanInput(),
    queryTransform: { scale: 0, rope: 'enabled' },
  }), /positive finite number/);
});

test('semantic plans are deeply immutable and JSON-safe', () => {
  const plan = resolveAttentionPlan(createPlanInput());
  assert.doesNotThrow(() => JSON.stringify(plan));
  assert.equal(Object.isFrozen(plan), true);
  assert.equal(Object.isFrozen(plan.outputProjection), true);
  assert.throws(() => {
    plan.outputProjection.residualMode = 'separate';
  }, TypeError);
});

test('characterization matrix covers phase, dtype, capability, KV, fusion, LoRA, gate, and failure contracts', () => {
  const cases = [
    {
      id: 'gemma-decode-f32-contiguous',
      mutate() {},
    },
    {
      id: 'gemma-prefill-f16-paged',
      mutate(input) {
        input.phase = 'prefill';
        input.geometry.numTokens = 16;
        input.geometry.currentSeqLen = 0;
        for (const key of Object.keys(input.dtypes)) {
          input.dtypes[key] = 'f16';
        }
        input.kv.layout = 'paged';
        input.kv.length = 16;
        input.kv.pageSize = 16;
        input.session.useFlashPrefillAttention = true;
        input.fusion.qkNorm = true;
        input.fusion.qkNormRoPE = true;
        input.outputProjection.hasResidual = false;
        input.outputProjection.residualDtype = null;
        input.diagnosticsEligible = true;
      },
    },
    {
      id: 'qwen-decode-tiered-int8-lora',
      mutate(input) {
        input.kv.layout = 'tiered';
        input.kv.coldQuantMode = 'int8';
        input.kv.length = 64;
        input.fusion.qkvProjection = false;
        input.outputProjection.hasLoRA = true;
        input.sharedKV.reuses = true;
      },
    },
    {
      id: 'qwen-decode-output-gate-fused',
      mutate(input) {
        input.geometry.headDim = 256;
        input.geometry.hiddenSize = 2048;
        input.outputGate.enabled = true;
        input.outputGate.tensorDtype = 'f32';
        input.outputGate.tensorElementCount = 2048;
        input.outputGate.kernelPathSupportsFusion = true;
        input.session.attentionDecodeOnline = {
          useOutputGateFusion: true,
        };
      },
    },
    {
      id: 'llama-decode-no-f16-failure',
      failure: {
        boundary: 'output-projection',
        name: 'Error',
        message: 'fixture failure',
        cleanup: 'completed',
      },
      mutate(input) {
        input.capabilities.hasF16 = false;
        input.capabilities.hasSubgroups = false;
        input.dtypes.kv = 'f32';
        input.dtypes.cachedK = 'f32';
        input.dtypes.cachedV = 'f32';
        input.outputProjection.weightDtype = 'q4k';
        input.session.useWideTileResidualFusion = true;
        input.session.retainQ4KMaterialization = true;
        input.session.useWideTileQ4KDecode = true;
      },
    },
  ];

  const planIds = new Set();
  for (const characterization of cases) {
    const input = createPlanInput();
    characterization.mutate(input);
    const plan = resolveAttentionPlan(input);
    const repeated = resolveAttentionPlan(input);
    assert.deepEqual(plan, repeated, `${characterization.id} must be deterministic`);
    planIds.add(plan.id);

    const receipt = createRefactorReceipt({
      commandContext: {
        command: 'verify',
        workload: 'inference',
        intent: 'verify',
      },
      resolvedSession: {
        id: characterization.id,
        capabilities: input.capabilities,
        dtypes: input.dtypes,
      },
      observationContext: {
        diagnostics: input.diagnosticsEligible ? 'always' : 'on-failure',
        receiptPolicy: 'always',
      },
      operationPlan: plan,
      operations: plan.stages.map((stage, sequence) => ({ sequence, stage })),
      dtypeTransitions: Object.entries(plan.transitions)
        .filter(([, transition]) => transition !== null)
        .map(([boundary, transition]) => ({ boundary, transition })),
      resourceEvents: [
        { sequence: 0, action: 'acquire', label: 'query', ownership: 'scopeOwned' },
        { sequence: 1, action: 'release', label: 'query', ownership: 'scopeOwned' },
      ],
      failure: characterization.failure ?? null,
    });
    assert.equal(verifyRefactorReceipt(receipt), true);
  }

  assert.equal(planIds.size, cases.length);
});

test('paired intermediates select separate residual/gate paths and exclude scalar flash epilogues', () => {
  const input=createPlanInput();
  input.geometry.headDim=256;
  input.outputGate={enabled:true,tensorDtype:'f32',tensorElementCount:2048,kernelPathSupportsFusion:true};
  input.session={...input.session,intermediatePrecision:'two-f32',attentionDecodeOnline:{useOutputGateFusion:true},useWideTileResidualFusion:true,retainQ4KMaterialization:true,useWideTileQ4KDecode:true,useFlashPrefillAttention:true,useOrtFlashPrefillAttention:true};
  const plan=resolveAttentionPlan(input);
  assert.equal(plan.outputGate.mode,'sigmoid-post-attention');
  assert.equal(plan.outputProjection.residualMode,'separate');
  const prefill=resolveAttentionPlan({...input,phase:'prefill',geometry:{...input.geometry,numTokens:4}});
  assert.equal(prefill.attention.flashPrefill,false);
  assert.equal(prefill.attention.ortFlashPrefill,false);
});

test('plan id is lazy on dispatch, frozen before read, and matches serialization contracts', async () => {
  const plan = resolveAttentionPlan(createPlanInput());
  const other = resolveAttentionPlan(createPlanInput());

  // Shared frozen stages reference across plans.
  assert.equal(plan.stages, other.stages);
  assert.equal(Object.isFrozen(plan.stages), true);

  // `id` is an enumerable, non-configurable lazy getter; `plan` is already frozen before reading `.id`.
  const desc = Object.getOwnPropertyDescriptor(plan, 'id');
  assert.equal(typeof desc?.get, 'function');
  assert.equal(desc?.enumerable, true);
  assert.equal(desc?.configurable, false);
  assert.equal(Object.isFrozen(plan), true);
  assert.equal(Object.isFrozen(plan.outputProjection), true);
  assert.equal(deepFreeze(plan), plan);
  assert.throws(() => {
    plan.id = 'sha256:tampered';
  }, TypeError);

  // Dispatch-path reads + bindAttentionPlan + executeBoundAttentionPlan must never access `.id`.
  const noIdProxy = new Proxy(plan, {
    get(target, prop, receiver) {
      if (prop === 'id') {
        throw new Error('Dispatch path must not read plan.id');
      }
      return Reflect.get(target, prop, receiver);
    },
  });
  assert.equal(noIdProxy.attention.implementation, 'contiguous');
  assert.equal(noIdProxy.outputGate.mode, 'none');
  assert.equal(noIdProxy.outputProjection.residualMode, 'matmul-residual');
  const stages = [];
  await executeBoundAttentionPlan(
    bindAttentionPlan(noIdProxy, {}),
    createAttentionExecutor('recorded', {
      attention: () => stages.push('attention'),
    }),
  );
  assert.deepEqual(stages, ['attention']);

  // Reading `.id`, JSON.stringify, structuredClone, object spread, deepStrictEqual, and receipts agree.
  const id = plan.id;
  assert.match(id, /^sha256:[0-9a-f]{64}$/);
  assert.equal(plan.id, id);
  assert.equal(other.id, id);
  assert.deepStrictEqual(plan, other);
  assert.equal(JSON.parse(JSON.stringify(plan)).id, id);
  assert.equal(structuredClone(plan).id, id);
  assert.equal(({ ...plan }).id, id);
  const receipt = createRefactorReceipt({
    operationPlan: plan,
    observationContext: { receiptPolicy: 'always' },
  });
  assert.equal(verifyRefactorReceipt(receipt), true);
  assert.equal(receipt.operationPlan.id, id);
});

test('sliding-window decode steps above window cap keep distinct plan ids when read', () => {
  const stepA = createPlanInput();
  stepA.geometry.currentSeqLen = 512;
  stepA.kv.length = 512;
  const stepB = createPlanInput();
  stepB.geometry.currentSeqLen = 513;
  stepB.kv.length = 512;

  const planA = resolveAttentionPlan(stepA);
  const planB = resolveAttentionPlan(stepB);
  assert.equal(planA.kv.length, 512);
  assert.equal(planB.kv.length, 512);
  assert.notEqual(planA.id, planB.id);
});

test('resolveAttentionPlanForDispatch skips scanning kernelPath when output gate is disabled', () => {
  const throwingKernelPath = {
    decode: new Proxy({}, {
      get(_target, prop) {
        throw new Error(`Unexpected kernelPath.decode.${String(prop)} access when output gate is off`);
      },
    }),
  };
  const baseDispatch = {
    config: {
      isPrefill: false,
      layerIdx: 0,
      numTokens: 1,
      numHeads: 4,
      numKVHeads: 1,
      headDim: 256,
      hiddenSize: 1024,
      currentSeqLen: 10,
      queryScale: 1,
      disableRoPE: false,
      attentionOutputGate: false,
      kernelPath: throwingKernelPath,
    },
    inputDtype: 'f32',
    activationDtype: 'f32',
    projectionDtype: 'f32',
    kvDtype: 'f16',
    outputProjectionInputDtype: 'f32',
    outputDtype: 'f32',
    session: { attentionDecodeOnline: { useOutputGateFusion: true } },
    capabilities: { hasF16: true, hasSubgroups: true },
    fusion: {},
    qGateTensor: null,
    kvState: { kvLayout: 'contiguous', coldQuantMode: 'none', kvLenForAttention: 11, kvPageSize: 0 },
    dispatchParams: { cachedKDtype: 'f16', cachedVDtype: 'f16' },
  };
  const noGatePlan = resolveAttentionPlanForDispatch(baseDispatch);
  assert.equal(noGatePlan.outputGate.enabled, false);
  assert.equal(noGatePlan.outputGate.mode, 'none');

  const fusedGatePlan = resolveAttentionPlanForDispatch({
    ...baseDispatch,
    config: {
      ...baseDispatch.config,
      attentionOutputGate: true,
      kernelPath: {
        decode: {
          steps: [{ op: 'attention', kernel: 'attention_decode_online_head256_f16kv_output_gate.wgsl' }],
        },
      },
    },
    qGateTensor: { dtype: 'f32', shape: [1, 1024] },
  });
  assert.equal(fusedGatePlan.outputGate.mode, 'attention-epilogue');

  const unfusedGatePlan = resolveAttentionPlanForDispatch({
    ...baseDispatch,
    config: {
      ...baseDispatch.config,
      attentionOutputGate: true,
      kernelPath: {
        decode: {
          steps: [{ op: 'attention', kernel: 'attention_decode_online_f16kv.wgsl' }],
        },
      },
    },
    qGateTensor: { dtype: 'f32', shape: [1, 1024] },
  });
  assert.equal(unfusedGatePlan.outputGate.mode, 'sigmoid-post-attention');
});

test('missing observationContext defaults to receiptPolicy off in dispatch and recorder finalizers', () => {
  const cached = { __dopplerFakeGPUBuffer: true, size: 16 * 256 * 2 };
  const input = { buffer: cached, dtype: 'f32', shape: [1, 1024] };
  const makeDispatch = (observationContext) => ({
    attentionActivationDtype: 'f32',
    attentionPrecisionContract: { resolvedKvCacheDtype: 'f16' },
    config: {
      numHeads: 4, numKVHeads: 1, headDim: 256, hiddenSize: 1024, numTokens: 1,
      layerIdx: 0, currentSeqLen: 4, queryScale: 1, causalAttention: true, attentionOutputGate: false,
    },
    input,
    normed: input,
    isPrefill: false,
    numTokens: 1,
    numHeads: 4,
    numKVHeads: 1,
    headDim: 256,
    hiddenSize: 1024,
    layerIdx: 0,
    kvCacheDtype: 'f16',
    kvState: {
      kvLayout: 'contiguous', kvLenForAttention: 5, startPosForMask: 4,
      coldQuantMode: 'none', cachedK: cached, cachedV: cached, hasCache: true,
    },
    kTensor: { buffer: cached, dtype: 'f16', shape: [1, 256] },
    vTensor: { buffer: cached, dtype: 'f16', shape: [1, 256] },
    qTensor: { buffer: cached, dtype: 'f32', shape: [1, 1024] },
    matmulOutputDtype: 'f32',
    oProjInputDtype: 'f32',
    oProjOutputDtype: 'f32',
    layerWeights: {},
    runtimeSession: {},
    state: { kvCache: { kvDtype: 'f16' }, observationContext, stats: {} },
  });

  const makeScope = () => ({
    release() {},
    register() {},
    retain() {},
    close(outcome) { return [{ sequence: 0, action: outcome, label: 'attention-output', ownership: 'scopeOwned' }]; },
  });

  setDevice({ features: new Set(['shader-f16']), limits: {}, createBindGroup() {}, queue: { submit() {} } });
  try {
    for (const missingContext of [undefined, null]) {
      const opts = makeDispatch(missingContext);
      const dispatched = resolveRecordedAttentionDispatch(opts);
      assert.equal(opts.state.stats.attentionPlans, undefined);

      finalizeRecordedAttentionSuccess({
        attentionPlan: dispatched.attentionPlan,
        buffersToTrack: [],
        finalOutput: { buffer: cached },
        kTensor: null,
        qGateTensor: null,
        qTensor: null,
        resourceScope: makeScope(),
        retainSharedKvBuffers: true,
        state: opts.state,
        vTensor: null,
      });
      assert.equal(opts.state.stats.attentionResourceEvents, undefined);
      assert.equal(opts.state.stats.refactorReceipts, undefined);

      assert.throws(() => failRecordedAttention({
        resourceScope: makeScope(),
        state: opts.state,
        attentionPlan: dispatched.attentionPlan,
        error: new Error('synthetic attention failure'),
      }), /synthetic attention failure/);
      assert.equal(opts.state.stats.attentionResourceEvents, undefined);
      assert.equal(opts.state.stats.refactorReceipts, undefined);
    }

    const enabledOpts = makeDispatch({ receiptPolicy: 'always' });
    const enabledDispatched = resolveRecordedAttentionDispatch(enabledOpts);
    assert.equal(enabledOpts.state.stats.attentionPlans?.length, 1);
    finalizeRecordedAttentionSuccess({
      attentionPlan: enabledDispatched.attentionPlan,
      buffersToTrack: [],
      finalOutput: { buffer: cached },
      kTensor: null,
      qGateTensor: null,
      qTensor: null,
      resourceScope: makeScope(),
      retainSharedKvBuffers: true,
      state: enabledOpts.state,
      vTensor: null,
    });
    assert.equal(enabledOpts.state.stats.attentionResourceEvents?.length, 1);
    assert.equal(enabledOpts.state.stats.refactorReceipts?.length, 1);
  } finally {
    setDevice(null);
  }
});
