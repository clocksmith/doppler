// Paired pointwise kernels share the same arithmetic and dispatch geometry.
// Keep operation-specific bindings and bodies at build time, not in a runtime branch.
const PAIRED_POINTWISE_INPUT = '@group(0) @binding(1) var<storage, read> a: array<vec2<f32>>;';
const PAIRED_POINTWISE_EXTRA_INPUT = '@group(0) @binding(2) var<storage, read> b: array<vec2<f32>>;';
const PAIRED_POINTWISE_OUTPUT = '@group(0) @binding(3) var<storage, read_write> output: array<vec2<f32>>;';
const PAIRED_POINTWISE_SCALE = 'vec2<f32>(u.scale_hi, u.scale_lo)';

/**
 * @param {string} op
 * @param {string} body
 * @param {string[][]} bindingRules
 */
function pairedPointwiseVariant(op, body, bindingRules = []) {
  return {
    id: `paired-${op.replaceAll('_', '-')}`,
    source: 'src/gpu/kernels/paired_silu_unary.wgsl',
    target: `src/gpu/kernels/paired_${op}.wgsl`,
    byteIdenticalTarget: true,
    rules: [
      ...bindingRules.map(([from, to]) => ({ type: 'literal', count: 1, from, to })),
      { type: 'literal', count: 1, from: '    output[i] = pair_silu(a[i]);', to: body },
    ],
  };
}

const PAIRED_POINTWISE_BINARY_BINDINGS = [
  [PAIRED_POINTWISE_INPUT, [PAIRED_POINTWISE_INPUT, PAIRED_POINTWISE_EXTRA_INPUT].join('\n')],
];
const PAIRED_POINTWISE_GATED_BINDINGS = [
  ...PAIRED_POINTWISE_BINARY_BINDINGS,
  [PAIRED_POINTWISE_OUTPUT, [
    PAIRED_POINTWISE_OUTPUT, 'override HAS_GATE: bool = false;', 'override INPUT_USE_IDENTITY: bool = false;',
  ].join('\n')],
];
/** @param {string} fn */
const pairedPointwiseGate = fn => [
  '    var value = a[i];',
  '    if (!INPUT_USE_IDENTITY) { value = pair_silu(value); }',
  `    if (HAS_GATE) { value = pair_mul(value, ${fn}(b[i])); }`,
  '    output[i] = value;',
].join('\n');

export const PAIRED_POINTWISE_VARIANTS = [
  pairedPointwiseVariant('add', `    output[i] = pair_mul(pair_add(a[i], b[i]), ${PAIRED_POINTWISE_SCALE});`, PAIRED_POINTWISE_BINARY_BINDINGS),
  pairedPointwiseVariant('multiply', '    output[i] = pair_mul(a[i], b[i]);', PAIRED_POINTWISE_BINARY_BINDINGS),
  pairedPointwiseVariant('scale', `    output[i] = pair_mul(a[i], ${PAIRED_POINTWISE_SCALE});`),
  pairedPointwiseVariant('scale_inplace', `    output[i] = pair_mul(output[i], ${PAIRED_POINTWISE_SCALE});`, [
    ['// Explicit interleaved two-F32 pointwise operation. Scalar paths stay unchanged.',
      '// In-place scale has one read-write binding; no overlapping read/write aliases.'],
    [[PAIRED_POINTWISE_INPUT, PAIRED_POINTWISE_OUTPUT].join('\n'),
      '@group(0) @binding(1) var<storage, read_write> output: array<vec2<f32>>;'],
  ]),
  pairedPointwiseVariant('sigmoid', pairedPointwiseGate('pair_sigmoid'), PAIRED_POINTWISE_GATED_BINDINGS),
  pairedPointwiseVariant('silu', pairedPointwiseGate('pair_silu'), PAIRED_POINTWISE_GATED_BINDINGS),
];
