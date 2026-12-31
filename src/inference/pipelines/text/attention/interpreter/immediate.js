import { getWeightDtype } from '../../../../../gpu/weight-buffer.js';
import { getKernelCapabilities } from '../../../../../gpu/device.js';
import { getLoRAModule } from '../../lora.js';
import {
  recordAttentionInputs,
  hasAttentionProjectionDiagnostics,
  hasAttentionStageDiagnostics,
} from '../projections.js';
import {
  buildAttentionDispatchParams,
  buildAttentionInputsData,
} from '../dispatch-params.js';
import { assertImplicitDtypeTransitionAllowed } from "../../policy/dtype-contract.js";
import {
  resolveAttentionPlanForDispatch,
} from '../plan.js';

export function assertAttentionDtypeTransitionAllowed(state, fromDtype, toDtype, detail, transitionDeclaredBy = null) {
  assertImplicitDtypeTransitionAllowed({
    executionPolicies: state?.executionPolicies ?? null,
    fromDtype,
    toDtype,
    op: 'attention',
    detail,
    transitionDeclaredBy,
  });
}

export function resolveRecordedAttentionDispatch(options) {
  const {
    attentionActivationDtype,
    attentionPrecisionContract,
    canFuseInputNormProjRec,
    config,
    diffusionGemmaDecoder,
    headDim,
    hiddenSize,
    input,
    isPrefill,
    kTensor,
    kvCacheDtype,
    kvState,
    layerIdx,
    layerType,
    layerWeights,
    lora,
    matmulOutputDtype,
    normed,
    numHeads,
    numKVHeads,
    numTokens,
    oProjInputDtype,
    oProjOutputDtype,
    qGateTensor,
    qTensor,
    qkNormApplied,
    queryPreAttnScalar,
    reusesSharedKV,
    ropeApplied,
    runtimeSession,
    kernelPath,
    skipKVCacheWrites,
    slidingWindow,
    state,
    storeSharedKV,
    usedFusedQKV,
    useF16Activations,
    vTensor,
  } = options;
  // A prepared selection is an operation fact, shared by kernel dispatch and
  // the semantic plan. Dropping it silently turns indexed attention dense.
  const indexedSelection = state.qsa != null;
  const dispatchConfig = {
    layerIdx, numTokens, isPrefill, numHeads, numKVHeads, headDim, hiddenSize,
    slidingWindow: diffusionGemmaDecoder ? null : slidingWindow,
    layerType, layerTypes: config.layerTypes,
    queryPreAttnScalar,
    causalAttention: diffusionGemmaDecoder ? false : config.causalAttention,
    activationDtype: attentionActivationDtype,
    kvCacheDtype: attentionPrecisionContract.resolvedKvCacheDtype ?? state.kvCache?.kvDtype ?? null,
    indexedSelection,
  };
  const dispatchParams = buildAttentionDispatchParams(dispatchConfig, state, kTensor, vTensor, kvState);
  const {
    effectiveSlidingWindow, attentionKernelVariant, attnScale,
    cachedKDtype, cachedVDtype, cachedKTensor, cachedVTensor,
    prefillFallbackNeedsCast, causalForAttention,
  } = dispatchParams;
  // Without cache writes the shader is chosen by capability, except where only the manifest's
  // shader can mask a two-sided window.
  const keepsManifestShader = config.causalAttention === false && effectiveSlidingWindow > 0;
  const attentionKernelPath = skipKVCacheWrites && !keepsManifestShader ? null : kernelPath;

  // 5. Attention

  recordAttentionInputs(state, buildAttentionInputsData(
    dispatchConfig, input, normed, kvState, dispatchParams,
    { useF16Activations, matmulOutputDtype },
    usedFusedQKV, qTensor, kTensor, vTensor,
  ));
  const mergedSessionRec = runtimeSession;
  const plannedOProjLoRA = getLoRAModule(lora, layerIdx, 'o_proj');
  const attentionPlan = resolveAttentionPlanForDispatch({
    config: {
      ...config,
      indexedSelection,
      kernelPath: attentionKernelPath,
    },
    inputDtype: input.dtype,
    activationDtype: attentionActivationDtype,
    projectionDtype: matmulOutputDtype,
    kvDtype: kvCacheDtype,
    outputProjectionInputDtype: oProjInputDtype,
    outputDtype: oProjOutputDtype,
    outputProjectionWeightDtype: layerWeights.oProj
      ? getWeightDtype(layerWeights.oProj)
      : null,
    outputProjectionHasLoRA: plannedOProjLoRA != null,
    session: mergedSessionRec,
    capabilities: getKernelCapabilities(),
    fusion: {
      inputNormProjection: canFuseInputNormProjRec,
      qkvProjection: usedFusedQKV,
      qkNorm: qkNormApplied,
      qkNormRoPE: qkNormApplied && ropeApplied,
    },
    qGateTensor,
    diagnosticsEligible: hasAttentionProjectionDiagnostics(state)
      || hasAttentionStageDiagnostics(state, ['q_proj', 'k_proj', 'v_proj', 'q_norm', 'k_norm']),
    sharedKV: {
      reuses: reusesSharedKV,
      stores: storeSharedKV,
    },
    kvState,
    dispatchParams,
  });
  if (attentionPlan.attention.implementation !== attentionKernelVariant) {
    throw new Error(
      `Attention plan/dispatch mismatch at layer ${layerIdx}: ` +
      `plan=${attentionPlan.attention.implementation}, dispatch=${attentionKernelVariant}.`
    );
  }
  if ((state.observationContext?.receiptPolicy ?? 'off') !== 'off') {
    state.stats.attentionPlans ??= [];
    state.stats.attentionPlans.push(attentionPlan);
  }

  return {
    attentionKernelVariant,
    attentionKernelPath,
    attentionPlan,
    attnScale,
    cachedKTensor,
    cachedKDtype,
    cachedVTensor,
    cachedVDtype,
    causalForAttention,
    effectiveSlidingWindow,
    prefillFallbackNeedsCast,
  };
}
