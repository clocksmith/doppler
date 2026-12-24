import { DEFAULT_MANIFEST_INFERENCE } from '../config/schema/index.js';

function asObject(value) {
  if (value == null || typeof value !== 'object' || Array.isArray(value)) {
    return null;
  }
  return value;
}

function asFiniteNumber(value) {
  if (value == null || value === '') {
    return null;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function asBoolean(value) {
  return typeof value === 'boolean' ? value : null;
}

function asNumberArray(value) {
  if (!Array.isArray(value)) return null;
  const normalized = value.map((entry) => asFiniteNumber(entry));
  if (normalized.some((entry) => entry == null || entry <= 0)) {
    return null;
  }
  return normalized.map((entry) => Math.trunc(entry));
}

function asPositiveNumberArray(value) {
  if (!Array.isArray(value)) return null;
  const normalized = value.map((entry) => asFiniteNumber(entry));
  if (normalized.some((entry) => entry == null || entry <= 0)) {
    return null;
  }
  return normalized.map((entry) => Number(entry));
}

function normalizeRoPEType(value) {
  if (typeof value !== 'string') return null;
  const normalized = value.trim().toLowerCase();
  if (normalized === '' || normalized === 'default' || normalized === 'none') {
    return null;
  }
  return normalized;
}

function normalizePositiveEvenInt(value, label) {
  const parsed = asFiniteNumber(value);
  if (parsed == null) {
    return null;
  }
  const normalized = Math.trunc(parsed);
  if (normalized <= 0 || (normalized % 2) !== 0) {
    throw new Error(`${label} must be a positive even integer; got ${value}.`);
  }
  return normalized;
}

function resolveFrequencyBaseDim(configuredValue, ropeParameters, headDim, fieldName, sourceLabel) {
  const configured = normalizePositiveEvenInt(configuredValue, `${fieldName} (converter config)`);
  const ropeType = normalizeRoPEType(ropeParameters?.rope_type ?? ropeParameters?.type);
  if (ropeType !== 'proportional') {
    return configured ?? null;
  }

  const derived = normalizePositiveEvenInt(headDim, `${sourceLabel} head dimension`);
  if (derived == null) {
    throw new Error(
      `${sourceLabel} uses proportional RoPE, but the attention head dimension is missing. ` +
      `Set ${fieldName} explicitly in the conversion config or provide the required HF config fields.`
    );
  }
  if (configured != null && configured !== derived) {
    throw new Error(
      `${fieldName}=${configured} conflicts with ${sourceLabel} proportional RoPE head dimension ${derived}.`
    );
  }
  return derived;
}

// Llama 3 scaling keeps the fast rotations, slows the slow ones by `factor` and blends between. It depends on the source
// config alone, so the manifest carries the resulting frequencies and the runtime needs no scaling type for it.
export function resolveLlama3InverseFrequencies(config, configured = null) {
  const configObject = asObject(config) ?? {};
  const source = asObject(configObject.text_config) ?? asObject(configObject.language_config) ?? configObject;
  const scaling = asObject(source.rope_scaling) ?? asObject(source.rope_parameters);
  if (normalizeRoPEType(scaling?.rope_type ?? scaling?.type) !== 'llama3') return configured;
  const factor = asFiniteNumber(scaling.factor);
  const low = asFiniteNumber(scaling.low_freq_factor);
  const high = asFiniteNumber(scaling.high_freq_factor);
  const originalMaxPos = asFiniteNumber(scaling.original_max_position_embeddings);
  const theta = asFiniteNumber(scaling.rope_theta) ?? asFiniteNumber(source.rope_theta);
  const headDim = normalizePositiveEvenInt(
    source.head_dim ?? asFiniteNumber(source.hidden_size) / asFiniteNumber(source.num_attention_heads),
    'HF config head dimension'
  );
  if (!(factor >= 1) || !(low > 0) || !(high > low) || !(originalMaxPos > 0) || !(theta > 0) || headDim == null) {
    throw new Error(
      'Llama 3 RoPE scaling requires factor >= 1, 0 < low_freq_factor < high_freq_factor, ' +
      'original_max_position_embeddings, rope_theta and the head dimension. ' +
      `Got: factor=${factor}, low_freq_factor=${low}, high_freq_factor=${high}, ` +
      `original_max_position_embeddings=${originalMaxPos}, rope_theta=${theta}, head_dim=${headDim}`
    );
  }
  const frequencies = Array.from({ length: headDim / 2 }, (_, index) => {
    const frequency = 1 / (theta ** (2 * index / headDim));
    const cycles = originalMaxPos * frequency / (2 * Math.PI);
    const kept = Math.min(1, Math.max(0, (cycles - low) / (high - low)));
    return Math.fround(frequency * (kept + (1 - kept) / factor));
  });
  if (configured != null && JSON.stringify(configured) !== JSON.stringify(frequencies)) {
    throw new Error('inference.rope.ropeInverseFrequencies conflicts with the Llama 3 rope scaling of the source config.');
  }
  return frequencies;
}

function resolveScalingConfig(ropeScalingConfig, options = {}) {
  const { strictMissingTypeAndFactor = false, sourceLabel = 'HF config' } = options;
  const scalingTypeRaw = ropeScalingConfig.type ?? ropeScalingConfig.rope_type;
  const scalingType = normalizeRoPEType(scalingTypeRaw);
  const factor = asFiniteNumber(ropeScalingConfig.factor);

  if (scalingTypeRaw == null && factor == null) {
    if (strictMissingTypeAndFactor) {
      throw new Error(
        `${sourceLabel} includes rope_scaling but is missing type/rope_type and factor. ` +
        'Provide a scaling type or factor to build manifest inference.'
      );
    }
    return {
      ropeScalingType: null,
      ropeScalingFactor: DEFAULT_MANIFEST_INFERENCE.rope.ropeScalingFactor,
      yarnBetaFast: null,
      yarnBetaSlow: null,
      yarnOriginalMaxPos: null,
      longropeShortFactor: null,
      longropeLongFactor: null,
      longropeOriginalMaxPos: null,
    };
  }

  let ropeScalingType = scalingType;
  let ropeScalingFactor = DEFAULT_MANIFEST_INFERENCE.rope.ropeScalingFactor;
  let yarnBetaFast = null;
  let yarnBetaSlow = null;
  let yarnOriginalMaxPos = null;
  let longropeShortFactor = null;
  let longropeLongFactor = null;
  let longropeOriginalMaxPos = null;

  if (ropeScalingType == null) {
    if (factor != null && factor > 0 && factor !== 1.0) {
      ropeScalingType = 'linear';
      ropeScalingFactor = factor;
    }
  } else if (factor != null && factor > 0) {
    ropeScalingFactor = factor;
  }

  if (ropeScalingType === 'yarn') {
    const betaFast = asFiniteNumber(ropeScalingConfig.beta_fast);
    const betaSlow = asFiniteNumber(ropeScalingConfig.beta_slow);
    const origMaxPos = asFiniteNumber(ropeScalingConfig.original_max_position_embeddings);
    if (betaFast == null || betaSlow == null || origMaxPos == null) {
      throw new Error(
        'YARN scaling detected but required params missing in HF config. ' +
        'YARN requires beta_fast, beta_slow, and original_max_position_embeddings. ' +
        `Got: beta_fast=${betaFast}, beta_slow=${betaSlow}, original_max_position_embeddings=${origMaxPos}`
      );
    }
    yarnBetaFast = betaFast;
    yarnBetaSlow = betaSlow;
    yarnOriginalMaxPos = origMaxPos;
  }
  if (ropeScalingType === 'longrope') {
    const shortFactor = asPositiveNumberArray(ropeScalingConfig.short_factor);
    const longFactor = asPositiveNumberArray(ropeScalingConfig.long_factor);
    const origMaxPos = asFiniteNumber(ropeScalingConfig.original_max_position_embeddings);
    if (!shortFactor || !longFactor || origMaxPos == null) {
      throw new Error(
        'LongRoPE scaling detected but required params missing in HF config. ' +
        'LongRoPE requires short_factor, long_factor, and original_max_position_embeddings. ' +
        `Got: short_factor=${Array.isArray(ropeScalingConfig.short_factor) ? ropeScalingConfig.short_factor.length : ropeScalingConfig.short_factor}, ` +
        `long_factor=${Array.isArray(ropeScalingConfig.long_factor) ? ropeScalingConfig.long_factor.length : ropeScalingConfig.long_factor}, ` +
        `original_max_position_embeddings=${origMaxPos}`
      );
    }
    longropeShortFactor = shortFactor;
    longropeLongFactor = longFactor;
    longropeOriginalMaxPos = origMaxPos;
  }

  return {
    ropeScalingType,
    ropeScalingFactor,
    yarnBetaFast,
    yarnBetaSlow,
    yarnOriginalMaxPos,
    longropeShortFactor,
    longropeLongFactor,
    longropeOriginalMaxPos,
  };
}

function hasScalingDirective(ropeScalingConfig) {
  if (!ropeScalingConfig) return false;
  return ropeScalingConfig.type != null
    || ropeScalingConfig.rope_type != null
    || ropeScalingConfig.factor != null
    || ropeScalingConfig.beta_fast != null
    || ropeScalingConfig.beta_slow != null
    || ropeScalingConfig.original_max_position_embeddings != null
    || ropeScalingConfig.short_factor != null
    || ropeScalingConfig.long_factor != null;
}

function hasMeaningfulScalingConfig(resolvedScaling) {
  if (!resolvedScaling) return false;
  return resolvedScaling.ropeScalingType != null
    || resolvedScaling.ropeScalingFactor !== DEFAULT_MANIFEST_INFERENCE.rope.ropeScalingFactor
    || resolvedScaling.yarnBetaFast != null
    || resolvedScaling.yarnBetaSlow != null
    || resolvedScaling.yarnOriginalMaxPos != null
    || resolvedScaling.longropeShortFactor != null
    || resolvedScaling.longropeLongFactor != null
    || resolvedScaling.longropeOriginalMaxPos != null;
}

function isSameScalingConfig(left, right) {
  return left.ropeScalingType === right.ropeScalingType
    && left.ropeScalingFactor === right.ropeScalingFactor
    && left.yarnBetaFast === right.yarnBetaFast
    && left.yarnBetaSlow === right.yarnBetaSlow
    && left.yarnOriginalMaxPos === right.yarnOriginalMaxPos
    && JSON.stringify(left.longropeShortFactor ?? null) === JSON.stringify(right.longropeShortFactor ?? null)
    && JSON.stringify(left.longropeLongFactor ?? null) === JSON.stringify(right.longropeLongFactor ?? null)
    && left.longropeOriginalMaxPos === right.longropeOriginalMaxPos;
}

function failOnConflictingScaling(sourceLabel, canonicalScaling, candidateScaling) {
  if (!hasMeaningfulScalingConfig(candidateScaling)) {
    return;
  }
  if (isSameScalingConfig(canonicalScaling, candidateScaling)) {
    return;
  }
  throw new Error(
    `${sourceLabel} scaling conflicts with top-level rope_scaling. ` +
    'Doppler treats rope_scaling as highest precedence and cannot safely auto-resolve this mismatch. ' +
    'Remove one source or align both scaling configs.'
  );
}

export function buildRoPEConfig(converterInference, config) {
  const configObject = asObject(config) ?? {};
  const textConfig = asObject(configObject.text_config) ?? asObject(configObject.language_config);
  const resolvedConfig = textConfig ?? configObject;
  const ropeScaling = asObject(resolvedConfig.rope_scaling);
  const ropeParameters = asObject(resolvedConfig.rope_parameters);
  const flatRoPEParameters = (
    ropeParameters
      && !asObject(ropeParameters.full_attention)
      && !asObject(ropeParameters.sliding_attention)
  )
    ? ropeParameters
    : null;
  const fullAttentionRoPE = asObject(ropeParameters?.full_attention);
  const slidingAttentionRoPE = asObject(ropeParameters?.sliding_attention);
  const configuredRoPE = converterInference.rope ?? {};
  const configuredAttention = converterInference.attention;
  const fullAttentionHeadDim = normalizePositiveEvenInt(
    resolvedConfig.global_head_dim ?? resolvedConfig.head_dim,
    'HF config full-attention head dimension'
  );
  const localAttentionHeadDim = normalizePositiveEvenInt(
    resolvedConfig.head_dim,
    'HF config local-attention head dimension'
  );

  let globalScaling = {
    ropeScalingType: configuredRoPE.ropeScalingType
      ?? configuredAttention?.ropeScalingType  // Deprecated location
      ?? null,
    ropeScalingFactor: configuredRoPE.ropeScalingFactor
      ?? configuredAttention?.ropeScalingFactor  // Deprecated location
      ?? DEFAULT_MANIFEST_INFERENCE.rope.ropeScalingFactor,
    yarnBetaFast: configuredRoPE.yarnBetaFast ?? null,
    yarnBetaSlow: configuredRoPE.yarnBetaSlow ?? null,
    yarnOriginalMaxPos: configuredRoPE.yarnOriginalMaxPos ?? null,
    longropeShortFactor: configuredRoPE.longropeShortFactor ?? null,
    longropeLongFactor: configuredRoPE.longropeLongFactor ?? null,
    longropeOriginalMaxPos: configuredRoPE.longropeOriginalMaxPos ?? null,
  };

  if (ropeScaling) {
    // HF rope_scaling is source of truth when present.
    globalScaling = resolveScalingConfig(ropeScaling, {
      strictMissingTypeAndFactor: true,
      sourceLabel: 'HF config',
    });
    if (slidingAttentionRoPE && hasScalingDirective(slidingAttentionRoPE)) {
      failOnConflictingScaling(
        'HF config rope_parameters.sliding_attention',
        globalScaling,
        resolveScalingConfig(slidingAttentionRoPE, {
          strictMissingTypeAndFactor: false,
          sourceLabel: 'HF config rope_parameters.sliding_attention',
        })
      );
    }
  } else if (fullAttentionRoPE) {
    // Gemma 3 style rope_parameters uses per-layer-type settings.
    globalScaling = resolveScalingConfig(fullAttentionRoPE, {
      strictMissingTypeAndFactor: false,
      sourceLabel: 'HF config rope_parameters.full_attention',
    });
  } else if (flatRoPEParameters) {
    globalScaling = resolveScalingConfig(flatRoPEParameters, {
      strictMissingTypeAndFactor: false,
      sourceLabel: 'HF config rope_parameters',
    });
  }

  const hasConfiguredLocalScaling = configuredRoPE.ropeLocalScalingType !== undefined
    || configuredRoPE.ropeLocalScalingFactor !== undefined
    || configuredRoPE.ropeLocalYarnBetaFast !== undefined
    || configuredRoPE.ropeLocalYarnBetaSlow !== undefined
    || configuredRoPE.ropeLocalYarnOriginalMaxPos !== undefined;
  let localScaling = hasConfiguredLocalScaling
    ? {
        ropeScalingType: configuredRoPE.ropeLocalScalingType ?? globalScaling.ropeScalingType,
        ropeScalingFactor: configuredRoPE.ropeLocalScalingFactor ?? globalScaling.ropeScalingFactor,
        yarnBetaFast: configuredRoPE.ropeLocalYarnBetaFast ?? globalScaling.yarnBetaFast,
        yarnBetaSlow: configuredRoPE.ropeLocalYarnBetaSlow ?? globalScaling.yarnBetaSlow,
        yarnOriginalMaxPos: configuredRoPE.ropeLocalYarnOriginalMaxPos ?? globalScaling.yarnOriginalMaxPos,
        longropeShortFactor: globalScaling.longropeShortFactor,
        longropeLongFactor: globalScaling.longropeLongFactor,
        longropeOriginalMaxPos: globalScaling.longropeOriginalMaxPos,
      }
    : { ...globalScaling };
  if (ropeScaling) {
    localScaling = { ...globalScaling };
  } else if (slidingAttentionRoPE) {
    localScaling = resolveScalingConfig(slidingAttentionRoPE, {
      strictMissingTypeAndFactor: false,
      sourceLabel: 'HF config rope_parameters.sliding_attention',
    });
  }

  // HF config is source of truth for ropeTheta when provided:
  // prefer rope_parameters.full_attention.rope_theta, then rope_theta.
  const ropeTheta = asFiniteNumber(fullAttentionRoPE?.rope_theta)
    ?? asFiniteNumber(flatRoPEParameters?.rope_theta)
    ?? asFiniteNumber(resolvedConfig.rope_theta)
    ?? converterInference.rope?.ropeTheta
    ?? DEFAULT_MANIFEST_INFERENCE.rope.ropeTheta;

  const ropeInverseFrequencies = resolveLlama3InverseFrequencies(config,
    configuredRoPE.ropeInverseFrequencies ?? DEFAULT_MANIFEST_INFERENCE.rope.ropeInverseFrequencies);
  if (globalScaling.ropeScalingType === 'llama3') {
    globalScaling = { ...globalScaling, ropeScalingType: null,
      ropeScalingFactor: DEFAULT_MANIFEST_INFERENCE.rope.ropeScalingFactor };
    localScaling = { ...globalScaling };
  }

  // For Gemma 3, local sliding attention theta comes from rope_parameters.sliding_attention.
  const ropeLocalTheta = asFiniteNumber(slidingAttentionRoPE?.rope_theta)
    ?? converterInference.rope?.ropeLocalTheta
    ?? null;
  const ropeInterleaved = asBoolean(flatRoPEParameters?.rope_interleaved)
    ?? converterInference.rope?.ropeInterleaved
    ?? DEFAULT_MANIFEST_INFERENCE.rope.ropeInterleaved;

  const mropeInterleaved = asBoolean(flatRoPEParameters?.mrope_interleaved)
    ?? converterInference.rope?.mropeInterleaved
    ?? DEFAULT_MANIFEST_INFERENCE.rope.mropeInterleaved;
  const mropeSection = asNumberArray(flatRoPEParameters?.mrope_section)
    ?? converterInference.rope?.mropeSection
    ?? null;
  const partialRotaryFactor = asFiniteNumber(fullAttentionRoPE?.partial_rotary_factor)
    ?? asFiniteNumber(flatRoPEParameters?.partial_rotary_factor)
    ?? asFiniteNumber(converterInference.rope?.partialRotaryFactor)
    ?? DEFAULT_MANIFEST_INFERENCE.rope.partialRotaryFactor;
  const ropeLocalPartialRotaryFactor = asFiniteNumber(slidingAttentionRoPE?.partial_rotary_factor)
    ?? asFiniteNumber(converterInference.rope?.ropeLocalPartialRotaryFactor)
    ?? DEFAULT_MANIFEST_INFERENCE.rope.ropeLocalPartialRotaryFactor;
  const ropeFrequencyBaseDim = resolveFrequencyBaseDim(
    configuredRoPE.ropeFrequencyBaseDim,
    fullAttentionRoPE ?? flatRoPEParameters,
    fullAttentionHeadDim,
    'rope.ropeFrequencyBaseDim',
    fullAttentionRoPE ? 'HF config rope_parameters.full_attention' : 'HF config rope_parameters'
  );
  const ropeLocalFrequencyBaseDim = resolveFrequencyBaseDim(
    configuredRoPE.ropeLocalFrequencyBaseDim,
    slidingAttentionRoPE,
    localAttentionHeadDim,
    'rope.ropeLocalFrequencyBaseDim',
    'HF config rope_parameters.sliding_attention'
  );

  return {
    ropeTheta,
    ropeLocalTheta,
    ropeInterleaved,
    mropeInterleaved,
    mropeSection,
    partialRotaryFactor,
    ropeLocalPartialRotaryFactor,
    ropeInverseFrequencies,
    ropeFrequencyBaseDim,
    ropeLocalFrequencyBaseDim,
    ropeScalingType: globalScaling.ropeScalingType,
    ropeScalingFactor: globalScaling.ropeScalingFactor,
    yarnBetaFast: globalScaling.yarnBetaFast,
    yarnBetaSlow: globalScaling.yarnBetaSlow,
    yarnOriginalMaxPos: globalScaling.yarnOriginalMaxPos,
    longropeShortFactor: globalScaling.longropeShortFactor,
    longropeLongFactor: globalScaling.longropeLongFactor,
    longropeOriginalMaxPos: globalScaling.longropeOriginalMaxPos,
    ropeLocalScalingType: localScaling.ropeScalingType,
    ropeLocalScalingFactor: localScaling.ropeScalingFactor,
    ropeLocalYarnBetaFast: localScaling.yarnBetaFast,
    ropeLocalYarnBetaSlow: localScaling.yarnBetaSlow,
    ropeLocalYarnOriginalMaxPos: localScaling.yarnOriginalMaxPos,
  };
}
