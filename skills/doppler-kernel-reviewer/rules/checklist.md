# Kernel Review Checklist

## WGSL (`*.wgsl`)

- [ ] **Data Layout**: JavaScript and WGSL must agree on every field's offset and on the struct's size.
    - `npm run kernels:uniforms:check` compares both for registry kernels. Compare by hand when a shader loads outside the registry.
    - The total size does not have to be a multiple of 16: `Uniforms` in `attention.wgsl` takes 76 bytes.
    - `vec3` is NOT allowed in buffers (`npm run style:guides:check` enforces it).
- [ ] **Naming**:
    - Constants: `UPPER_SNAKE_CASE` (e.g., `WORKGROUP_SIZE`).
    - Functions/Vars: `snake_case`.
    - Structs: `PascalCase`.
    - Kernel operation IDs, variant IDs, WGSL filenames, and entry points are registry-owned. Use `src/config/kernels/registry.json` and `npm run kernels:registry:check`; do not apply a separate suffix grammar in review.
- [ ] **Overrides vs Uniforms**:
    - Use `override` for values known at pipeline creation (dims, workgroup size, flags that change topology).
    - Use `uniform` ONLY for values that change per-dispatch (seq values, dynamic offsets).
- [ ] **Bounds Checks**: All global memory access must be bounds-checked or proven safe.
    - `if (idx >= u.seq_len * HIDDEN_SIZE) return;`
- [ ] **Workgroup Size**: Must be an `override` constant, NOT hardcoded (unless truly invariant).
    - `@workgroup_size(WORKGROUP_SIZE, 1, 1)`

## JavaScript (`*.js`)

- [ ] **Checked Types**: Public definitions belong in `.d.ts`; a module listed as
    unchecked in `tools/policies/source-type-debt.json` may not contain implementation type
    annotations, as required by the canonical JavaScript style guide. Verify source typechecking.
- [ ] **Config as Code**:
    - No inline `if (isDecode) ...` for kernel variant strings. Use `src/rules/*.json`.
    - No hardcoded magic numbers for block sizes. Import from `quantization-constants.js`.
- [ ] **Pipeline Caching**:
    - Must cache pipelines using a key derived from all constants.
    - Do NOT call `createComputePipeline` on every frame.
- [ ] **Uniform Layout**:
    - JS `UNIFORM_LAYOUT` object must match WGSL struct layout exactly.
    - Explicit `_pad` fields must be written as 0.

## TypeScript Definitions (`*.d.ts`)

- [ ] **Completeness**: Every JS function exported must have a TS signature.
- [ ] **Interfaces**: define `KernelUniforms` and `KernelConstants` interfaces.
