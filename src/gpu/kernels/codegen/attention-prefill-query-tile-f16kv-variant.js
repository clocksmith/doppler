// One attention algorithm owns both cache representations; all arithmetic stays F32.
export const ATTENTION_PREFILL_QUERY_TILE_F16KV_VARIANT = {
  id: 'attention-prefill-query-tile-f16kv',
  source: 'src/gpu/kernels/attention_prefill_query_tile_f32.wgsl',
  target: 'src/gpu/kernels/attention_prefill_query_tile_f16kv.wgsl',
  rules: [
    { type: 'literal', count: 1,
      from: '// F32 prefill query tile. Existing attention uniform/cache/mask contract.',
      to: '// F32 query/output and F16 KV prefill query tile. Existing attention uniform/cache/mask contract.' },
    { type: 'literal', count: 1, from: 'enable subgroups;', to: 'enable f16;\nenable subgroups;' },
    { type: 'literal', count: 1,
      from: 'var<storage, read> K: array<f32>;', to: 'var<storage, read> K: array<f16>;' },
    { type: 'literal', count: 1,
      from: 'var<storage, read> V: array<f32>;', to: 'var<storage, read> V: array<f16>;' },
    { type: 'literal', count: 1,
      from: 'value = vec4<f32>(K[off], K[off + 1u], K[off + 2u], K[off + 3u]);',
      to: 'value = vec4<f32>(f32(K[off]), f32(K[off + 1u]), f32(K[off + 2u]), f32(K[off + 3u]));' },
    { type: 'literal', count: 1,
      from: 'value = vec4<f32>(V[off], V[off + 1u], V[off + 2u], V[off + 3u]);',
      to: 'value = vec4<f32>(f32(V[off]), f32(V[off + 1u]), f32(V[off + 2u]), f32(V[off + 3u]));' },
  ],
};
