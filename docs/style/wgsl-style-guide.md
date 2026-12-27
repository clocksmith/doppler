# Doppler WGSL Style Guide

<!-- style-rules: wgsl-comments, wgsl-override-name, wgsl-function-name, wgsl-padding-access, wgsl-f16-enable, wgsl-binding-unique, wgsl-buffer-vec3, wgsl-loop-variable-value -->
Mechanical coverage and review-only limits: [style rule registry](../../tools/policies/style-guide-rules.json).
Run `npm run check:fast` while editing; `npm run style:guides:check` scans all files.
These checks do not replace the semantic requirements below.

WebGPU Shading Language conventions for DOPPLER kernels.
Shared naming/logging/testing policy is canonical in [General Style Guide](./general-style-guide.md).

## Kernel Plane Responsibility

- WGSL is the compute plane: it executes resolved dispatch parameters and may use constants and uniforms for values, but never branches for policy selection.
- Control-plane decisions (kernel choice, precision policy, fallback mode) are resolved before dispatch; variant and compatibility policy stays in JSON/rule assets and JS wrappers, which compile deterministic shader paths.

## File Structure

```wgsl
// kernel_name.wgsl

// ═══════════════════════════════════════════════════════════════════
// CONSTANTS (override at pipeline creation)
// ═══════════════════════════════════════════════════════════════════

override HIDDEN_SIZE: u32 = 2048u;       // From manifest
override HEAD_DIM: u32 = 64u;            // From manifest
override NUM_HEADS: u32 = 32u;           // From manifest
override WORKGROUP_SIZE: u32 = 256u;     // Device-tuned

// ═══════════════════════════════════════════════════════════════════
// UNIFORMS (set per-dispatch)
// ═══════════════════════════════════════════════════════════════════

struct Uniforms {
    seq_len: u32,      // Changes every inference
    start_pos: u32,    // Changes every decode step
    kv_len: u32,       // Changes as KV cache grows
    _pad: u32,         // Explicit padding, written as 0
}

@group(0) @binding(0) var<uniform> u: Uniforms;

// ═══════════════════════════════════════════════════════════════════
// BINDINGS (buffers)
// ═══════════════════════════════════════════════════════════════════

@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

// ═══════════════════════════════════════════════════════════════════
// ENTRY POINT
// ═══════════════════════════════════════════════════════════════════

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Kernel implementation
}
```

---

## Constants vs Uniforms

`override` constants are fixed at pipeline creation; uniforms change per
dispatch ([decision table](#entry-points-vs-override-constants-vs-uniforms)).

### Constants (use `override`)

Values known at model load time:

```wgsl
// Model dimensions - from manifest.json
override HIDDEN_SIZE: u32 = 2048u;
override HEAD_DIM: u32 = 64u;
override NUM_HEADS: u32 = 32u;
override NUM_KV_HEADS: u32 = 8u;
override INTERMEDIATE_SIZE: u32 = 8192u;
override VOCAB_SIZE: u32 = 32000u;

// Quantization params - from format spec
override BLOCK_SIZE: u32 = 256u;        // Q4K block size

// Device tuning - from capability detection
override WORKGROUP_SIZE: u32 = 256u;
override TILE_SIZE: u32 = 16u;

// Feature flags - from manifest
override SCALE_EMBEDDINGS: bool = false;
override RMS_NORM_OFFSET: bool = true;   // Gemma (1+weight) formula
override USE_CAUSAL_MASK: bool = true;

// Model layout - from resolved manifest config
override SPATIAL_MERGE_SIZE: u32 = 1u;
override CHANNEL_FIRST: bool = false;
override INPUT_BLOCK_MAJOR: bool = false;
```

Model layout and storage choices are specialization constants even when a
wrapper currently has one caller. JavaScript must pass the resolved value
explicitly; shader defaults are compile-time declarations, not fallback
authority. Missing geometry or layout fields fail before pipeline creation.

### Uniforms (use struct)

Values that change per inference (`seq_len`, `start_pos`, `kv_len`, flags such
as `is_prefill`) go in the `Uniforms` struct shown in [File Structure](#file-structure).

### Runtime Flags

Runtime-toggled behavior MUST be an explicit uniform field, never a "hidden"
flag in `_pad`. Keep JavaScript and WGSL layouts in lockstep.

```wgsl
// uniform-layout-example
struct Uniforms {
    has_residual: u32,  // 0 or 1
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
```

```javascript
const UNIFORM_LAYOUT = {
  hasResidual: { offset: 0, size: 4 },
  _pad: { offset: 4, size: 12 },
}; // Total size is 16 bytes.
```

Do not put a `vec3` in a uniform or storage buffer: it takes 12 bytes but aligns
to 16, so as padding it would start at offset 16 and double this struct. Use
scalars or a `vec4`. The example above is compiled and read back by `tests/kernels/kernel-uniform-echo-physical.test.js`.

### Policy Constants Must Be Config-Driven

Numerical policy values (safety thresholds, tuning bounds, optional feature toggles) must not be hidden as magic literals in shader code. Config owns them; WGSL consumes resolved values.

- Policy fixed for a kernel path/model family: an `override` constant set from kernel-path/config metadata.
- Policy that may vary per dispatch/run: an explicit uniform field.

---

## Binding Conventions

### Standard Layout

Binding order: uniforms at `@binding(0)`, then `read` inputs, then
`read_write` outputs, as in [File Structure](#file-structure).

### With Multiple Weight Buffers

Extra weights take consecutive `read` bindings after `input` (FFN:
`gate_weights`, `up_weights`, `down_weights` at 2–4), then `output`.

### Quantized Weights

```wgsl
// Q4K weights are packed differently
struct Q4KBlock {
    d: f16,                    // Scale
    dmin: f16,                 // Min scale
    scales: array<u8, 12>,     // Per-group scales
    qs: array<u8, 128>,        // Quantized values
}

@group(0) @binding(2) var<storage, read> weights_q4k: array<Q4KBlock>;
```

---

## Entry Points vs Override Constants vs Uniforms

**Strict Rule (The "Topology Test"):**
Do not fork entry points for data values, dimensions, or optional math operations. Only fork entry points when the **loop nesting order** or **synchronization strategy** changes.

**Config Reminder:** Runtime tunables live in config only. Do not add WGSL-side flags that are toggled via URL overrides.

| Mechanism | When Set | Perf Cost | Use For |
|-----------|----------|-----------|---------|
| **Entry points** | Pipeline creation | None (separate code) | **Different Algorithms** (Control flow/Sync changes) |
| **Override constants** | Pipeline creation | None (compiler eliminates) | **Parametrization** (Dims, flags, loop bounds) |
| **Uniforms** | Per-dispatch | Branch divergence | **Dynamic State** (Per-call values only) |

### USE Entry Points For (Topology Changes)

A last resort, only when the algorithm structure is incompatible:

*   **Algorithm Topology:** Matrix Multiplication (2D tiled loops) vs Matrix-Vector (1D reduction).
*   **Hardware Strategy:** `workgroupBarrier()` (Shared Memory) vs `subgroupAdd()` (Intrinsics).
*   **Multi-phase Ops:** `topk_phase1` (local reduction) vs `topk_phase2` (global merge).

### USE Override Constants For (Parametrization)

Even if 10+ constants change (e.g., `WORKGROUP_SIZE`, `TILE_SIZE`, `UNROLL_FACTOR`), if the topology is the same, use overrides.

*   **Dimensions:** `HIDDEN_SIZE`, `NUM_HEADS`.
*   **Tuning:** `WORKGROUP_SIZE`, `TILE_SIZE`.
*   **Feature Flags:** `HAS_BIAS`, `HAS_GATE`, `USE_VEC4`.
    *   *Why:* `if (HAS_BIAS) { ... }` is eliminated by the compiler (dead code elimination).
*   **Layouts:** `LAYOUT_ID` (0=contiguous, 1=strided).
*   **Math Variants:** `RMS_NORM_OFFSET` (Gemma 1+w formula).

### USE Uniforms For

*   **Dynamic State:** `seq_len`, `start_pos`, `kv_len`.
*   **Sampling Params:** `temperature` (if it changes per step).
*   **Runtime Switches:** Only if the value *must* change without reloading the pipeline (rare).

### DON'T: Explode Entry Points for Feature Combinations

```wgsl
// ☒ BAD - 16 entry points for feature combinations
fn silu()
fn silu_bias()
fn silu_gate()
fn silu_gate_bias()
fn silu_vec4()
fn silu_gate_vec4()
// ... explosion of combinations

// ✓ GOOD - override constants, compiler eliminates dead code
override HAS_BIAS: bool = false;
override HAS_GATE: bool = false;
override USE_VEC4: bool = false;

fn main() {
    var x = load_input();
    if (HAS_BIAS) { x += bias; }      // Eliminated if false
    x = silu(x);
    if (HAS_GATE) { x *= gate; }      // Eliminated if false
    store_output(x);
}
```

### File Organization

Don't mix activation functions in one file.

| Pattern | File Structure |
|---------|----------------|
| Different activations | `silu.wgsl`, `gelu.wgsl`, `relu.wgsl` |
| Same op, different quant | `matmul_f32.wgsl`, `matmul_f16.wgsl`, `matmul_q4k.wgsl` |
| Fused ops | `fused_ffn.wgsl`, `fused_ffn_q4k.wgsl` |
| Hardware variants | Same file with `main()` and `main_subgroup()` |

---

## Pipeline Layout Rules

**One pipeline layout per file.** Each file maps to a single combination of bindings + workgroup size + capability requirements.

### Hard Constraints

1. **Binding element types are fixed at compile time**
   - `array<f16>` vs `array<f32>` outputs cannot be toggled by override
   - For one code path use packed `u32` with explicit unpacking; otherwise keep separate files (`matmul_f16.wgsl`, `matmul_f32.wgsl`)

2. **Array footprint depends on address space**
   - The outermost array of a workgroup variable may use an override-expression
     for its element count; its size is resolved at pipeline creation.
   - Host-shareable storage and uniform layouts require creation-fixed element
     footprints. Do not generalize the workgroup exception to those layouts.
   - Bound each specialization against the device's workgroup storage and
     invocation limits. A fixed maximum is an implementation choice, not a
     blanket WGSL requirement.
   ```wgsl
   override TILE_ELEMENTS: u32;
   var<workgroup> tile: array<f32, TILE_ELEMENTS>;
   ```
   See [WGSL fixed-size arrays](https://google.github.io/tour-of-wgsl/types/arrays/fixed-size-arrays/)
   and the executable `benchmarks/compute/override_probe.wgsl` probe.

3. **Workgroup size is part of the pipeline**
   - Different `@workgroup_size` values are separate pipelines: use separate files or entrypoints with clear variant IDs

4. **Capability requirements are compile-time**
   - If any code path uses `enable f16` or `enable subgroups`, the pipeline requires that capability
   - Keep subgroup/f16 fallbacks as separate files when needed

### Subgroups and Rows

Do not use subgroup operations, ids or sizes in a workgroup of more than one row
(`@workgroup_size(X, Y, Z)` with Y or Z above 1). WGSL does not say how a
workgroup is cut into subgroups. On an AMD Radeon 760M under Direct3D 12, a
subgroup of 64 covers 32 columns of two rows, so a per-row `subgroupAdd` added
two prompt tokens together. A check on subgroup size does not make this safe.

Store one partial value per invocation in workgroup memory, indexed by
`local_invocation_id`, and reduce it after `workgroupBarrier()`. For F16 sums,
reduce in levels: one long F16 total loses accuracy.

`tests/config/subgroup-workgroup-rows.test.js` reads every shader under `src`
and fails on a violation. It treats any Y or Z that is not a literal 1 as more
than one row. It does not check one-row workgroups, where using a subgroup as a
run of consecutive invocations is still an assumption.

### Layout Boundaries

| Operation | Separate Files For |
|-----------|-------------------|
| **Attention** | KV dtype (f32 vs f16kv), subgroup vs non-subgroup |
| **Matmul** | Binding types (f32, f16, f16w_f32a), GEMV vs GEMM |
| **Dequant** | Output dtype (f32 vs f16), quant format (Q4K, Q6K, Q8_0) |
| **Activations** | dtype (f32 vs f16); use overrides for gate/bias/vec4 within dtype |
| **Sampling** | Multi-phase ops with different bind group layouts |

### Baseline Kernels

Keep non-optimized baseline variants available for debugging:
- f32 (no shader-f16 requirement)
- Non-subgroup (no subgroup requirement)
- Non-fused (individual operations)

### Enforcement

`npm run kernels:check` is the kernel gate: uniform interfaces, codegen,
registry inventory and naming (`kernels:registry:check`), digests and the
language contract. Run it when the change touches kernel files or the registry. The kernel
harness (`tests/harness.html`, mode `kernels`) reports registry and policy
violations as console warnings; it is a browser/GPU run governed by the repo
Development verification rules.

---

## Workgroup Sizes

### Use Override (Tunable)

```wgsl
// GOOD - can be tuned per-device
override WORKGROUP_SIZE: u32 = 256u;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(...) { }
```

### DON'T Hardcode

```wgsl
// BAD - can't tune for different devices
@compute @workgroup_size(256, 1, 1)
fn main(...) { }
```

### Common Sizes by Operation

| Operation | Typical Size | Notes |
|-----------|--------------|-------|
| Matmul | 16x16 (256) | 2D tiling |
| GEMV (M=1) | 256x1 | 1D reduction |
| Attention | 32-64 | Memory-bound |
| RMSNorm | 256 | Reduction |
| Element-wise | 256 | Max occupancy |

---

## Naming Conventions

### Kernel Identity and File Names

Kernel operation IDs, variant IDs, WGSL filenames, entry points, feature
requirements, bindings, uniforms, and metadata are owned by
`src/config/kernels/registry.json`. Filename inventory and basic naming checks
live in `tools/sync-kernel-reachability.js --check` (`npm run kernels:registry:check`).
A file that one experimental loader compiles by path is listed with that loader in
`tools/policies/directly-loaded-kernels.json` instead of being registered.
Do not add independent kernel suffix grammars in docs; update the registry
schema/reachability check when the grammar changes. WGSL files use
`snake_case.wgsl`.

### Constants

```wgsl
// UPPER_SNAKE_CASE
override HIDDEN_SIZE: u32 = 2048u;
override NUM_HEADS: u32 = 32u;
override WORKGROUP_SIZE: u32 = 256u;
```

### Struct Fields

```wgsl
// snake_case for WGSL
struct Uniforms {
    seq_len: u32,
    start_pos: u32,
    num_tokens: u32,
}
```

### Functions

```wgsl
// snake_case
fn compute_attention_score(q: vec4<f32>, k: vec4<f32>) -> f32 { }
fn apply_rope(x: vec2<f32>, cos: f32, sin: f32) -> vec2<f32> { }
```

---

## Common Patterns

### Index Calculation

```wgsl
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;

    // Bounds check
    if (idx >= u.seq_len * HIDDEN_SIZE) {
        return;
    }

    // Decompose into token and dimension
    let token_idx = idx / HIDDEN_SIZE;
    let dim_idx = idx % HIDDEN_SIZE;
}
```

### Tiled Access (Matmul)

```wgsl
override TILE_SIZE: u32 = 16u;

var<workgroup> tile_a: array<f32, 256>;  // TILE_SIZE * TILE_SIZE
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(TILE_SIZE, TILE_SIZE, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let row = wid.y * TILE_SIZE + lid.y;
    let col = wid.x * TILE_SIZE + lid.x;

    var sum = 0.0f;

    for (var t = 0u; t < K / TILE_SIZE; t++) {
        // Load tile to shared memory
        tile_a[lid.y * TILE_SIZE + lid.x] = A[row * K + t * TILE_SIZE + lid.x];
        tile_b[lid.y * TILE_SIZE + lid.x] = B[(t * TILE_SIZE + lid.y) * N + col];

        workgroupBarrier();

        // Compute partial sum
        for (var k = 0u; k < TILE_SIZE; k++) {
            sum += tile_a[lid.y * TILE_SIZE + k] * tile_b[k * TILE_SIZE + lid.x];
        }

        workgroupBarrier();
    }

    C[row * N + col] = sum;
}
```

### Reduction (RMSNorm)

```wgsl
var<workgroup> shared_sum: array<f32, 256>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn rmsnorm(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let token_idx = gid.x / WORKGROUP_SIZE;
    let local_idx = lid.x;

    // Each thread sums a portion
    var local_sum = 0.0f;
    for (var i = local_idx; i < HIDDEN_SIZE; i += WORKGROUP_SIZE) {
        let val = input[token_idx * HIDDEN_SIZE + i];
        local_sum += val * val;
    }

    shared_sum[local_idx] = local_sum;
    workgroupBarrier();

    // Tree reduction
    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride /= 2u) {
        if (local_idx < stride) {
            shared_sum[local_idx] += shared_sum[local_idx + stride];
        }
        workgroupBarrier();
    }

    // Normalize
    let rms = sqrt(shared_sum[0] / f32(HIDDEN_SIZE) + 1e-6f);

    for (var i = local_idx; i < HIDDEN_SIZE; i += WORKGROUP_SIZE) {
        let val = input[token_idx * HIDDEN_SIZE + i];
        let w = weights[i];
        // Gemma uses (1 + weight) formula when RMS_NORM_OFFSET is true
        let weight_val = select(w, 1.0f + w, RMS_NORM_OFFSET);
        output[token_idx * HIDDEN_SIZE + i] = (val / rms) * weight_val;
    }
}
```

---

## Anti-Patterns

### DON'T: Use Magic Numbers

```wgsl
// BAD
let idx = gid.x * 2048 + lid.x;  // What is 2048?

// GOOD
let idx = gid.x * HIDDEN_SIZE + lid.x;
```

### DON'T: Hardcode Model Dimensions

```wgsl
// BAD - breaks for different models
const HEAD_DIM: u32 = 64u;

// GOOD - override from JavaScript
override HEAD_DIM: u32 = 64u;
```

### DON'T: Skip Bounds Checks

```wgsl
// BAD - out of bounds read
let val = input[gid.x];

// GOOD
if (gid.x < u.seq_len * HIDDEN_SIZE) {
    let val = input[gid.x];
}
```

### DON'T: Leave a Loop Variable Without a Value

```wgsl
for (var i = 0u; i < 4u; i++) {
    // BAD - can still hold the last iteration's sums
    var sums: array<f32, 8>;

    // GOOD
    var sums = array<f32, 8>();
}
```

WGSL sets such a variable to zero in every iteration, but Dawn's SPIR-V output before
its commit `a61a46bb8f19` does so only once, so on Vulkan the old value stays.

### DON'T: Leave Padding Implicit

```wgsl
// BAD - the vec4 starts at byte 16, not 12
struct Uniforms {
    a: u32,
    b: u32,
    c: u32,
    scale: vec4<f32>,
}

// GOOD - the gap is a named field that JavaScript also writes
struct Uniforms {
    a: u32,
    b: u32,
    c: u32,
    _pad: u32,
    scale: vec4<f32>,
}
```

A struct of scalars needs no padding at its end: its size does not have to be a
multiple of 16. `npm run kernels:uniforms:check` compares every registry kernel's
offsets and size with its WGSL struct.

---

## See Also

- [JavaScript Style Guide](./javascript-style-guide.md) - Kernel wrapper conventions
- [General Style Guide](./general-style-guide.md) - General patterns

---

## Kernel Compatibility and Overrides

### Runtime Kernel Paths

Kernel-path string IDs are removed. Portable kernel identity comes from
execution-v1 graph steps with pinned WGSL files, entry points, and digests.
Runtime config (`runtime.inference.kernelPath`) may carry only an inline
execution-v1-derived object, or `null` for no explicit override.
Kernel-path precedence and `null` semantics are defined in
[`../conversion-runtime-contract.md`](../conversion-runtime-contract.md).

### RDRR Layout vs Runtime Kernels

The execution-v1 step names the exact `matmul` variant; the families below are
registry variant IDs (`src/config/kernels/registry.json`), not selectable modes.
`q4kLayout` is `row` or `col` (`src/converter/quantization-info.js`); the converter
also accepts `row_wise` and `column_wise` as input aliases.

| RDRR Quantization | Layout Metadata | Matmul variant families | Requirements | Notes |
|---|---|---|---|---|
| F16 / BF16 | `defaultWeightLayout=row` or `column` | `f16_vec4`, `f16_tiled`, `f16w_f32a`, `f16w_f32a_tiled`, `bf16w_f32a`, `gemv_subgroup_bf16w*` | `shader-f16` for F16 | Layout affects transpose; the step controls arithmetic. |
| Q4_K_M | `q4kLayout=row` | `q4_fused_*` (gemv, multicol, batched, widetile) or `dequant` + an F16 family | `subgroups` for most fused variants; `shader-f16` for F16 | Row-wise layout required for fused Q4K. |
| Q4_K_M | `q4kLayout=col` | `dequant` + an F16 family | `shader-f16` for F16 | Column-wise capsules are not fused-compatible. |
| Q4_K_M | non-2-D tensor (flat block packing) | `dequant` + an F16 family | `shader-f16` for F16 | Flat packing has no fused kernel. |
| GGUF Q4_0 / Q4_1 / Q8_0 | GGUF block layout | `q4_0_cooperative`, `q4_1_cooperative`, `q8_0_cooperative`, `q4_0_pair*`, `q8_0_pair` | `subgroups` for pair variants | Native GGUF blocks; no repacking. |
| MXFP4 | N/A | `dequant` + matmul | `shader-f16` for F16 | Used for MoE experts; no fused matmul. |

### OPFS Purge

Manifest updates in OPFS require a purge to take effect. The DevTools snippet is
in [Operations](../operations.md#opfs-cache-persistence).
