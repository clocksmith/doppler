# Inkling 2 Mini: text-first onboarding and qualification

**Status:**
- **Phase 1 (tiny 24-layer / 48-slot fixed-loop runtime): PASSED on physical WebGPU** (Apple Metal-3).
- **Phase 2A (packed NVFP4 + MXFP8 WGSL kernels, independent golden slices, pinned 1,244-tensor source adapter + signed ModelIR v2, and 24-layer mixed NVFP4/MXFP8 pipeline): PASSED on physical WebGPU** (Apple Metal-3).
- **Phase 2B (official 19.5 GB checkpoint CLI + Chromium qualification): PASSED on Apple Metal-3** (Node CLI WebGPU + HeadlessChrome 158 WebGPU, 16/16 exact greedy token parity, `errorCount=0`, `warnCount=0`, peak GPU `19.35 GB`).
- **Phase 3 (vision, chat/tool-call round trip, speculative MTP drafter, support matrix): UNQUALIFIED (preserved unlowered in ModelIR v2 topology; ready to proceed after Phase 2B text parity).**

Inkling 2 Small and the variable-loop research checkpoint remain separate targets.

## Pinned source

- [Thinking Machines config and weight index](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195).
  - Config SHA-256: `a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2`.
  - Header SHA-256: `4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2`.
  - Total header entries: 1,244 tensors (19,525,870,752 bytes): 822 `model.llm.*` tensors (18.889 GB native packed) + 422 `model.visual.*` tensors (0.637 GB preserved unlowered).
  - Expert packing verified from header:
    - Layers 0–19: **NVFP4** (`U8` packed 2× E2M1 nibbles/byte, even in low nibble; `F8_E4M3` 16-element block scales; `F32` per-expert `amax` and `outer_scale_denominator`; interleaved `w13` rows).
    - Layers 20–23: **MXFP8** (`F8_E4M3` weights; `U8` UE8M0 32-element power-of-two block scales `2^(scale - 127)`; interleaved `w13` rows).
- [Transformers reference](https://github.com/huggingface/transformers/blob/b62646bbda836d467060b7e3d64028202079b77d/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py).
- Conversion asset: `src/config/conversion/inkling2/inkling-2-mini-text-nvfp4-mxfp8.json`.
- Pinned source adapter & signed ModelIR v2 forge: `src/converter/inkling2-loop-source.js`, `src/converter/inkling2-source-truth.js`.

## Verified architecture and runtime contract

- **Execution schedule**: `0..5 -> (6..17) × 3 -> 18..23` (24 weight layers, 48 applications, non-monotonic `stateSlotId` map `0..17, 24..35, 36..47, 18..23`).
- **KV geometry**: 40 sliding-window rings (`sliding_window = 1,024`) + 8 full contiguous caches (`416 MiB` at 8K context, `f16` KV vs `1.5 GiB` naive contiguous), verified pre-load in `init-kv-cache.js` and `lifecycle.js`.
- **Short-conv state**: 4 packed slot-indexed GPU buffers (`[48, 3, width]` for K, V, post-attention, post-MLP), atomically snapshotted and restored alongside `MixedGeometryKVCache` by `withLoopSequenceTransaction()` and `copyKVCacheState()`.
- **Untied vocab & single softcap**: `embed` reads `[201,024, 2,304]`; `lm_head` emits `200,058` logits with FP32 `softcap(30)` applied once; padded IDs `200,058..201,023` cannot be sampled.
- **Packed experts**: `inkling_expert_matmul/nvfp4` (outer scale applied once outside the inner K-loop) and `inkling_expert_matmul/mxfp8` execute directly over packed checkpoint bytes without browser bank dequantization, selected via `src/rules/kernels/moe.rules.json`.

## Frozen Phase 2 numeric tolerances

| Check | Format / Lane | Max Abs Tolerance | Relative / Exact Gate |
| --- | --- | --- | --- |
| Independent dequant slice | NVFP4 (`dequant_nvfp4_expert.wgsl`) | `<= 1e-6` | Exact E2M1 + E4M3 + outer scale vs Transformers `Inkling2LoopDequantizeExperts` |
| Independent dequant slice | MXFP8 (`dequant_mxfp8_expert.wgsl`) | `<= 1e-6` | Exact E4M3 + UE8M0 `2^(s-127)` vs Transformers `Inkling2LoopDequantizeExperts` |
| Fused packed MoE | NVFP4 / MXFP8 | `<= 1e-4` | `rtol <= 1e-4`, exact top-k router indices |
| 24L / 48-slot F32 KV pipeline | Mixed NVFP4 (L0–19) + MXFP8 (L20–23) | `<= 2e-4` | Exact greedy token parity across chunked prefill, cached decode, and ring wrap |
| 24L / 48-slot F16 KV pipeline | F16 KV ring + full caches | `<= 5e-3` | Exact greedy token parity |
| Official 19.5 GB checkpoint (Phase 2B) | BF16 dense + NVFP4/MXFP8 experts | Logits `<= 5e-2` (F32 KV) / `<= 1e-1` (F16 KV) | Top-1 greedy token match + top-8 router agreement + peak VRAM, TTFT, decode tok/s, max passing context recorded per device (CLI + Chromium) |

## Verification commands

```bash
# Source schedule, 1,244-tensor header validation, signed ModelIR v2, and schema guards
node tools/run-node-tests.js \
  tests/config/execution-schedule.test.js \
  tests/converter/inkling2-loop-source.test.js \
  tests/converter/inkling2-source-truth.test.js

# Physical WebGPU: boundary d=1023/1024 + ring wrap past 1,024 + sink absorption
node tests/kernels/inkling-attention-boundary-physical.test.js

# Physical WebGPU: 40-ring/8-full 8K footprint (416 MiB) + ring/conv rollback + copyKVCacheState + poison refusal
node tests/inference/loop-slot-state-physical.test.js

# Physical WebGPU: independent NVFP4 & MXFP8 golden dequant slices + fused packed MoE
node tests/kernels/inkling-packed-experts-physical.test.js

# Physical WebGPU: 24L/48-slot tiny pipeline (F32 & F16 KV, chunked prefill, decode wrap, negative slot-alias, fault rollback/poison)
node tests/inference/inkling2-tiny-pipeline-physical.test.js

# Physical WebGPU: 24L/48-slot mixed native packed NVFP4 (L0-19) + MXFP8 (L20-23) pipeline (zero bank dequant)
node tests/inference/inkling2-mixed-packed-pipeline-physical.test.js

# CPU / Contract capability gates: tool-call round trip, fail-closed vision.encode + Gemma 4 ref, lookup/delta-rollback token preservation
node tools/run-node-tests.js \
  tests/inference/fixed-loop-speculative-recovery.test.js \
  tests/inference/speculative-decoding.test.js \
  tests/inference/speculative-lookup.test.js \
  tests/inference/vision-pipeline-capability.test.js \
  tests/inference/inkling-acceptance-benchmark.test.js \
  tests/inference/inkling-tool-call-gate.test.js \
  tests/inference/inkling-vision-capability-gate.test.js \
  tests/inference/inkling-speculative-preservation-gate.test.js
```

## Support matrix (current)

| Target | Text (`text.generate`) | Images (`vision.encode`) | Chat & Tool Round Trip | Speculative Drafter (`drafter.speculate`) | Max Verified Context |
| --- | --- | --- | --- | --- | --- |
| CPU / Contract Capability Gates (Node, synthetic/mock GPU) | **PASS** (`inkling2` chat template + output decoder, `ModelIR v2` source truth) | **Fail-closed verified** (`vision.encode` stays `unlowered` / `visionCapable=false` for Inkling; Gemma 4 preprocessing reference verified) | **Contract gate PASS** (JSON grammar mask + `tool-boundary` stop + Inkling 2 round trip + strict malformed arg rejection; not hardware-qualified) | **Preservation gate PASS** (lookup + delta-rollback exact token preservation + acceptance/latency metrics; `drafter.speculate` stays `unlowered` and not hardware-qualified) | Synthetic fixed-loop ring/conv window (`1,024`-slot boundary unit tests) |
| Tiny 24L/48-slot F32 + Mixed NVFP4/MXFP8 (Apple Metal-3 CLI) | **PASS** (`<= 1.68e-6` vs Transformers) | Unlowered | Unqualified on hardware | Unqualified on hardware (`drafter.speculate` unlowered) | 1,028-token ring wrap kernel; 64-token full 24L |
| Official Inkling 2 Mini 19.5 GB (Apple M3 CLI / Chromium) | **PASS** (16/16 exact greedy token parity: CLI `142.2s` load, `73.5s` TTFT, `0.08 tok/s`; Chromium `170.2s` load, `58.3s` TTFT, `0.83 tok/s`; peak GPU `19.35 GB`) | Unlowered | Unqualified on hardware | Unqualified on hardware (`drafter.speculate` unlowered) | 8K KV configured (`416 MiB` F16 mixed-geometry) |
| Official Inkling 2 Mini 19.5 GB (Jupiter CLI / Chromium) | Checkpoint provisioned. Reploid recorded [three matched answers per arm on Chromium 146/Vulkan using DopplerX 0.2.10](https://github.com/clocksmith/reploid/blob/44753fa83b4dd8b25f2574c65a5178292496c69e/docs/evidence/inkling-serving/README.md#full-chromium-run-on-jupiter). This is serving evidence, not a clean release qualification. | Unlowered | Unqualified on hardware | Unqualified on hardware (`drafter.speculate` unlowered) | 8K configured in the recorded Chromium run |
