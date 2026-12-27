// The reference's rule, transformers 4.57.0 (the same in every release since EmbeddingGemma):
// - configuration_gemma3.py, Gemma3TextConfig.__init__: with use_bidirectional_attention,
//   `self.sliding_window = (self.sliding_window // 2) + 1`, called an exclusive bound.
// - modeling_gemma3.py, _bidirectional_window_overlay: a token attends to another when
//   `abs(q_idx - kv_idx) < sliding_window`, on the sliding layers only.
// So a source that says 512 has 257: a token sees itself and 256 tokens on each side.
const HALVED_EXCLUSIVE_WINDOW_FAMILIES = new Set(['gemma3_text', 'gemma3']);

/** @type {typeof import('./attention-window.js').resolveSourceAttentionWindow} */
export function resolveSourceAttentionWindow(rawConfig) {
  const nested = rawConfig?.text_config;
  const source = /** @type {Record<string, unknown>} */ (
    nested && typeof nested === 'object' ? { ...rawConfig, ...nested } : rawConfig ?? {}
  );
  if (source.use_bidirectional_attention !== true) return null;
  const window = source.sliding_window ?? null;
  if (window === null) return { causal: false, slidingWindow: null, slidingWindowSides: null };
  const family = String(source.model_type ?? '').trim().toLowerCase();
  if (!HALVED_EXCLUSIVE_WINDOW_FAMILIES.has(family)) {
    throw new Error(
      `Source model_type "${family}" attends in both directions with sliding_window=${JSON.stringify(window)}, and the ` +
      'converter does not know how that family counts it. Add its rule, with the reference, to attention-window.js.'
    );
  }
  if (typeof window !== 'number' || !Number.isInteger(window) || window < 1) {
    throw new Error(`Source sliding_window must be a positive integer or null; got ${JSON.stringify(window)}.`);
  }
  return { causal: false, slidingWindow: Math.floor(window / 2) + 1, slidingWindowSides: 'both' };
}

/** @type {typeof import('./attention-window.js').applySourceAttentionWindow} */
export function applySourceAttentionWindow(attention, rawConfig, modelId) {
  const source = resolveSourceAttentionWindow(rawConfig);
  if (source === null || !attention) return attention;
  for (const [field, value] of Object.entries(source)) {
    const authored = attention[field];
    if (authored !== undefined && authored !== value) {
      throw new Error(
        `Config for "${modelId}" has inference.attention.${field}=${JSON.stringify(authored)}, but its source, which ` +
        `attends in both directions, gives ${JSON.stringify(value)}.`
      );
    }
  }
  return { ...attention, ...source };
}
