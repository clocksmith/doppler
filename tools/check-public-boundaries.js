#!/usr/bin/env node

import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import fs from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';
import { moduleSpecifiers } from './lib/javascript-dependency-graph.js';
import { assertPackageSourceClosure } from './package-source-closure.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const PACKAGE_CONTENT_LIMITS = Object.freeze({
  // Host composition/evidence extraction and Forge candidate evaluation add five
  // reachable files; compatibility facades replace, not duplicate, implementation.
  // Public Electron signature verification adds its existing declaration to closure.
  // Package-19 inventory: 1755 entries, 2,082,234 packed and 10,765,058 unpacked bytes.
  // The F16 reranker recipe adds 1,560 bytes of pinned helper-kernel declarations.
  // Its generated registry references add 528 unpacked bytes (10,765,586 total).
  // Identical file inventories compress to 2,082,249 bytes with Node 22.22.1/npm 9.2.0
  // and 2,083,864 with CI's Node 22.23.2/npm 10.9.8; payload budgets stay fixed.
  // The embedding F16 recipe, generated reachability, and nullable evidence timings
  // bring this inventory to 1756 files, 2,083,847 packed / 10,780,482 unpacked bytes
  // on Node 22.22.1/npm 9.2.0. Retain the observed cross-npm compression allowance.
  // No repository tools or evaluation fixtures ship; Capsule root remains isolated.
  // The standalone Node host adapter adds one shipped implementation module.
  // Installed-package probe: 1757 files, 2,086,799 packed / 10,791,041 unpacked
  // before the final lifecycle assertions; retain the cross-npm allowance.
  // Application-aware plan selection, including the host snapshot: unchanged
  // 1758-file closure, 2,089,629 packed / 10,802,391 unpacked bytes.
  // Repository onboarding modules stay excluded.
  // Capsule HTTP transport adds six reachable files, not another model engine:
  // 1764 entries, 2,093,537 packed / 10,815,644 unpacked on Node 22/npm 9.
  // Preserve the observed cross-npm compression allowance; core closure stays 46 files.
  // Staged Capsule loading adds five acquisition/policy files. Observed inventory:
  // 1769 entries, 2,096,452 packed / 10,827,703 unpacked on Node 22/npm 9.
  // Retain the cross-npm compression allowance; the isolated core has 49 files.
  // Request-bound adapter policy and exclusive session execution add seven files.
  // Measured npm 9 inventory: 1776 entries, 2,102,329 packed / 10,856,136 unpacked.
  // Explicit LoRA layout policy adds three files. npm 9 measured 1779 entries,
  // 2,103,827 packed / 10,861,748 unpacked bytes; no model weights are shipped.
  // Exporting the existing OPFS backend adds its declaration to the public closure.
  // Public generation contract and shared scalar sampler: measured 1784 files.
  // Evidence: artifacts/generation-contract-2026-09-08/package-audit.json.
  // Versioned incremental streaming adds five shipped files. Exact candidate
  // inventory: artifacts/incremental-streaming-2026-09-12/current-package-audit.json.
  // Ownership contracts and retained import facades add 17 files; no second
  // inference engine. Inventory: artifacts/architecture-consolidation-2026-09-19/package-audit.json.
  // Combined branch integration: 1858 entries, 2,145,728 packed / 11,301,865
  // unpacked bytes on Node 22.22.1/npm 9.2.0. Adds declared GPU selection,
  // rotary source contracts and experimental training; no repository tools.
  // Evidence: artifacts/main-integration-2026-09-19/package-audit.json.
  // The explicit backing-owner port includes its existing declaration in closure.
  // Explicit partition contract JS/types plus extracted model-load orchestration.
  // The minimal Capsule root retains its independent closure check.
  // Resident sessions add ten required JS/declaration files. The installed
  // package smoke measured 1881 entries on Node 22.22.1/npm 9.2.0.
  // Choice scoring and regenerated reachability admit 1,893 package entries.
  // Exact npm 9 inventory: reports/choice-scoring/package-inventory.json.
  // The installed kernel suite requires four captured-operand fixtures already
  // present in 0.6.15 and 0.6.18. No model weights or new runtime modules.
  // Exact 0.6.19 inventory: artifacts/recovery-20261009/package-inventory.json.
  // Public embedding batch semantics adds its previously internal declaration.
  // W8A8 source and intervening lifecycle fixes; independent oracle stays unshipped.
  // Exact delta: artifacts/w8a8-package-20261011/inventory-delta.json.
  // Paired execution, generation/resident contracts and sigmoid norm-gate kernels
  // add 74 src/ entries (31 WGSL, 43 JS/declarations); measured 1991 on npm 10.9.3.
  // Exact delta: artifacts/package-budget-20261014/inventory-delta.json.
  // Resident stage pipeline preparation adds one shipped module,
  // inference/pipelines/text/resident-pipeline-preparation.js; its declaration
  // stays outside the public type closure. Measured 1992 on npm 10.9.3.
  // The tiled paired attention shader adds one WGSL entry: measured 1993.
  // The sliced paired RMSNorm shader adds one WGSL entry: measured 1994.
  // The sliced state and parallel Q/K shaders and the extracted linear-attention config
  // module (its declaration stays outside the public type closure) add three: measured 1997.
  // The compensated paired matmul shader adds one WGSL entry: measured 1998.
  // The rolled sliced paired state program (77c5d9b2) adds one WGSL entry: measured 1999.
  // DRY extraction adds five reachable JS owners for FlatBuffers, range-backed
  // weights, aligned writes, per-layer buffer release and recorder statistics.
  // Audited npm dry-run: 2004 entries; declarations stay repository-only.
  // Source review inventory on Node 22.20.0/npm 10.9.3: 2020 files.
  // e8b8edd2 packed 1995 files / 3,781,051 bytes / 16,107,590 unpacked bytes.
  // Concern extraction and a refreshed closure add 25 entries; the candidate
  // packs to 3,788,822 bytes / 16,107,174 unpacked bytes. Retain the
  // existing 2,158-byte cross-npm allowance; no model payloads or extra references ship.
  // Prime-field partition shares, MoE pre-staging/loader owners and Qwen 3.8
  // conversion profiles add 24 reachable entries on main: measured 2044 entries,
  // 3,828,152 packed / 16,112,946 unpacked bytes on Node 22.20.0/npm 10.9.3.
  // The immutable 0.7.5 archive already has 2046 files. The 0.7.7 closure adds the
  // registered gather shader and routed-expert trace, and drops one unused Orin profile.
  // dopplerx 0.1.5 adds standalone loopback prefix cache, expert-loading stats, HF source
  // resolution, empirical choice calibration, and NOTICE: measured 2062 entries.
  // Target sequence scoring (contract, scorer, adapter, log-softmax) adds 7 entries:
  // measured 2069 on Node 22.20.0/npm 10.9.3.
  // The kebab-case enum migration adds src/config/legacy-enum-values.js, imported by
  // RDRR manifest parsing to read legacy snake_case spellings: measured 2070.
  // TabGPT full training adds 11 files (npm 10.9.3); preserve the prior margin.
  // DopplerX 0.2.1 (Inkling 2 Mini loader, NVFP4/MXFP8 kernels, conversion config, declarations, typed generation phases): measured 2117 entries.
  // DopplerX 0.2.9 (+5 entries since 0.2.1: compat.browser.{js,d.ts}, bind-group-cache.js, ordered-reuse.js, prefill-scheduling-policy.js): measured 2122 entries.
  // Since 0.2.9 (+4 entries, all runtime): Inkling split-K decode attention shaders
  // (inkling_attention_split_k{,_f16kv,_reduce}.wgsl, registered in kernels/registry.json) and
  // kv-cache/mixed-row-journal.js (imported by mixed-geometry.js and loop-transaction.js): measured 2126 entries.
  // DopplerX 0.2.13 (+1 entry: src/config/conversion/qwen3/qwen-4-35b-a3b-text-q4k-ehf16-af32.json): measured 2127 entries.
  // DopplerX 0.2.14 (+2 entries: src/gpu/kernels/moe_route_q4_subgroup_f32.wgsl, the Qwen4 subgroup MoE route,
  // and storage/node-stat-verification.js, split out of artifact-storage-context.js): measured 2129 entries.
  // Since DopplerX 0.2.16 (+7 entries, all runtime): attention_decode_lanes_f16kv.wgsl and
  // attention_prefill_lanes_head64_f16kv.wgsl, the Inkling expert pool with its public declaration, the two
  // storage range reader modules, and loop/loop-settings.js: measured 2136 entries.
  // createOpfsRangeReaders is public in dopplerx/tooling/storage, so its declaration ships: measured 2137 entries.
  // tooling/manifest-gpu-needs.js and its declaration, public in dopplerx/tooling/manifest: measured 2139 entries.
  // config/schema/runtime/ecosystem.schema.js and an unused test helper removed: measured 2136 entries.
  // Shared helpers split out of duplicated code, then six single-use or pass-through modules folded
  // into their owners: measured 2135 entries.
  // attention/flash-prefill.js, which settles the flash prefill setting at load (+1 runtime entry): 2136 entries.
  // converter/attention-window.js, attention/window-shaders.js and attention_small_two_sided.wgsl, the
  // window that is cut on both sides (+3 runtime entries): measured 2139 entries.
  // loading/speed-settings.js, the one place that settles the speed settings of a load (+1 runtime entry): 2140 entries.
  // config/manifest-format.js, the one reader and writer of a manifest's window (+1 runtime entry): 2141 entries.
  // storage/http-verified-shard.worker.js and storage/http-verified-shard-worker-pool.js, the browser verified-shard
  // module worker and bounded pool (+2 runtime entries): 2143 entries.
  // gpu/kernels/fused_matmul_q4_prefill_tiled.wgsl, the F32-output register-tiled Q4_K prefill shader
  // (+1 runtime entry): 2144 entries.
  // gpu/kernels/matmul_f32_tiled.wgsl, the 64x64x16 register-tiled F32 prefill shader
  // (+1 runtime entry): 2145 entries.
  // gpu/kernels/fused_matmul_q4_prefill_tiled_f16a.wgsl, the F16-activation register-tiled Q4_K
  // prefill shader (+1 runtime entry): 2146 entries.
  // tooling/node-webgpu-poll-throttle.js, synchronously scoped Node Dawn polling throttle
  // (+1 runtime entry): 2147 entries.
  maxEntryCount: 2147,
  // add14e4b: npm 9.2.0 produces 2,104,958 bytes; CI Node 22.23.2/npm 10.9.8
  // produces 2,107,073. Keep the measured cross-toolchain compression allowance.
  // Evidence: reports/capsule-baseline/20260907-release/remote-package-budget-failure.log.
  // Upstream generation constraints add 1,228 source bytes, no files. Measured
  // npm 9: 2,105,323; CI npm 10: 2,107,481. The failure receipt is retained in
  // reports/model-revision-discovery/20260907/remote-merge-budget-failure.log.
  // RNE conversion and reviewed generation constraints keep 1780 entries.
  // Node 22.23.2/npm 10.9.8: 2,107,701 packed; six shipped files add 2,597 bytes.
  // Evidence: artifacts/f16-conversion-rounding-2026-09-07/package-audit.json.
  // Reconciled 810b91fd: 34 shipped files change; ten add 3,571 source bytes.
  // Exact-erf GELU/config binding and static-server changes; closure unchanged.
  // Evidence: artifacts/f16-conversion-rounding-2026-09-07/reconciled-package-audit.json.
  // Opt-in linear-state observation adds 789 bytes in one existing module.
  // Evidence: artifacts/f16-conversion-rounding-2026-09-07/state-probe-package-audit.json.
  // Independent full-prompt reset adds 86 bytes in the existing decode runtime.
  // Evidence: artifacts/f16-conversion-rounding-2026-09-07/prompt-reset-package-audit.json.
  // Measured npm 9: 2,112,518 packed; retain the observed 2,158-byte npm allowance.
  // Before browser-export repair, remote Node 22/npm 10 packed 2,118,944 bytes.
  // The repaired archive measures 2,115,842 on npm 9 and 2,118,939 on Node
  // 22.23.2/npm 10.9.8. Both inventories and the initial failure are retained.
  // The shared-device generation guard adds 223 bytes in the existing GPU module.
  // Node 22.23.2/npm 10.9.8: artifacts/incremental-streaming-2026-09-12/shared-pool-package.json.
  // Consolidated candidate: 2,122,307 packed bytes plus the retained, measured
  // 2,158-byte cross-npm compression allowance.
  // Main integration CI on Node 22.23.2/npm 10.9.8 measures 2,149,817
  // compressed bytes with the same 1858 entries / 11,301,865 unpacked bytes.
  // Preserve exact payload limits; only the measured gzip allowance changes.
  // Evidence: artifacts/main-integration-2026-09-19/remote-ci-initial.json.
  // Shared session-close completion adds 342 unpacked bytes in two existing files.
  // Node 22.23.2/npm 10.9.8: 2,149,978 packed bytes; inventory unchanged.
  // Evidence: artifacts/session-interleaving-2026-09-19/package-audit.json.
  // Adapter/session exclusion: eight shipped files add 5,665 unpacked bytes.
  // Exact Node 22.23.2/npm 10.9.8 archive; no inventory growth.
  // Evidence: artifacts/adapter-session-ownership-2026-09-19/package-audit.json.
  // Main reset forwarding: Node 22.23.2/npm 10.9.8 adds 19 compressed bytes.
  // Evidence: artifacts/release-acceptance-2026-09-19/main-package-audit.json.
  // Incremental hashing plus incoming live-token/cache progress changes: same
  // 1858 files, measured with Node 22.23.2/npm 10.9.8. No tools or fixtures ship.
  // Evidence: artifacts/memory-safe-loading-2026-09-20/package-audit.json.
  // Private block backing and host leases, measured with the same CI toolchain.
  // Evidence: artifacts/memory-safe-loading-2026-09-20/blocks-package-audit.json.
  // Owned-snapshot verification reuse: four existing shipped files change.
  // Evidence: artifacts/startup-verification-2026-09-20/package-audit.json.
  // Bounded streaming acquisition, explicit yielding, and checked reader ports.
  // Evidence: artifacts/bounded-consolidation-2026-09-20/loading-package-audit.json.
  // Direct SHA state reads avoid per-block iteration; one shipped file changes.
  // Evidence: artifacts/bounded-consolidation-2026-09-20/hash-package-audit.json.
  // Owned KV/decode/QKV/RoPE cleanup and allocation-class observations.
  // Evidence: artifacts/bounded-consolidation-2026-09-20/cleanup-package-audit.json.
  // Explicit operation contracts, checked scheduling, and cycle-free model dispatch.
  // Evidence: artifacts/bounded-consolidation-2026-09-20/contracts-package-audit.json.
  // Partition contracts and typed load orchestration: 2,164,412 measured bytes
  // plus the retained 2,158-byte npm compression allowance. Inventory and scope:
  // artifacts/reploid-partitions-2026-09-26/package-audit.json.
  // Final candidate: 2,170,299 bytes on Node 22/npm 9, plus the retained
  // 2,158-byte cross-npm compression allowance.
  // Resident candidate with a shared plan digest measures 2,178,189 packed bytes on npm 9; retain the
  // previously measured 2,158-byte cross-npm compression allowance.
  // Scoring inventory: 2,194,974 packed bytes; preserve the existing measured
  // 2,158-byte cross-npm allowance. No model weights or test operands ship.
  // Those four fixtures and the retained numerical corrections measure
  // 3,339,005 bytes on npm 9; preserve the existing 2,158-byte npm allowance.
  // Head-256 attention refinement: exact payload plus the retained npm allowance.
  // Evidence: artifacts/recovery-20261009/package-inventory-023.json.
  // Resident contract 0.6.27: measured archive plus the existing npm allowance.
  // Evidence: artifacts/partition-contracts-20261010/npm-pack.json.
  // Measured npm 9 payload plus the same 2,158-byte compression allowance.
  // The 74 entries of artifacts/package-budget-20261014/inventory-delta.json:
  // measured 3,474,000 packed on Node 22.20.0/npm 10.9.3, plus that allowance.
  // Resident stage pipeline preparation (one module plus pipeline resolvers in
  // 23 shipped files): measured 3,481,792 on Node 22.20.0/npm 10.9.3, plus that allowance.
  // Its progress, declared bound and cancel ownership change nine shipped files, no new
  // entries: measured 3,483,596 on Node 22.20.0/npm 10.9.3, plus that allowance.
  // The tiled paired attention shader and its selection: measured 3,486,660, plus that allowance.
  // The sliced paired RMSNorm shader and its selection: measured 3,488,420, plus that allowance.
  // Declared paired linear-attention replacement programs: measured 3,491,743, plus that allowance.
  // The compensated paired matmul programs: measured 3,493,137, plus that allowance.
  // The rolled sliced paired state program (77c5d9b2) and paired Q/K head normalization
  // graph steps (36b73ec8): measured 3,495,841 on Node 22.20.0/npm 10.9.3, plus that allowance.
  // Reviewed baseline/candidate: docs/cleanup/package-audit-2026-11-01.json.
  // Retain the existing 2,158-byte cross-npm compression allowance.
  // Reviewed inventory: reports/runtime-isolation-20261104/package-inventory.json.
  // Retain the existing 2,158-byte cross-npm compression allowance.
  // Flash-Next source contracts, declared kernels and loader bindings: reviewed
  // inventory in reports/flash-next-loader-20261105/package-inventory.json.
  // Measured 3,598,875 bytes; retain the existing 2,158-byte npm allowance.
  // Runtime operator integration: exact inventory retained in
  // reports/flash-next-runtime-20261105/package-inventory.json.
  // Integrated retained-source conversion recipe and runtime: 3,635,872 bytes
  // plus the same 2,158-byte npm allowance.
  // Loader materialization and bounded 512-expert routing: 3,637,145 measured,
  // with the same 2,158-byte cross-npm allowance. See runtime-package-audit.json.
  // Two-bank Qwen paging, immediate logit observation and shared-output shape:
  // 3,640,218 measured plus the same 2,158-byte npm allowance.
  // Exact shipped delta: reports/flash-next-qualification-20261105/paging-package-audit.json.
  // 0.7.0 release: sequence state, routed expert cache, indexed attention, paged
  // source reader and activity traces; 30 files added, none removed.
  // 3,689,061 measured plus the same 2,158-byte npm allowance.
  // Exact shipped delta: reports/package-release-20261110/package-audit.json.
  // Selective activity capture (e56cf5d6): seven existing files grow, none added.
  // 3,692,295 measured plus the same 2,158-byte npm allowance.
  // Exact shipped delta: reports/package-selective-capture-20261110/package-audit.json.
  // 0.7.1 release: unclamped gate sigmoid kernels and budgeted sequence-boundary
  // retirement (one file added, none removed). 3,694,298 measured plus the same
  // 2,158-byte npm allowance.
  // Exact shipped delta: reports/package-release-20261111/package-audit.json.
  // Layer projection (model.inspect.projectLayerOutputs): three files added, +2,527
  // packed over main with the README hero. 3,697,001 measured plus the same
  // 2,158-byte npm allowance.
  // Exact delta: reports/package-layer-projection-20261111/package-audit.json.
  // 0.7.2: projection snapshot fix, version and release notes; 3,697,347
  // measured plus the existing 2,158-byte npm allowance. Exact delta:
  // reports/package-release-0.7.2/package-audit.json.
  // 0.7.4: committed Flash source kernels/contracts, channel gains, canonical
  // partition transport/planning and registry digests: 1963 entries, 3,762,667
  // packed / 16,038,629 unpacked. Preserve the existing 2,158-byte npm allowance.
  // Exact inventory: reports/package-release-0.7.4/package-audit.json.
  // Refreshed main closure (2044 entries): 3,828,152 measured plus 2,158-byte allowance.
  // 0.7.7 measures 3,835,430 packed bytes plus the existing cross-npm allowance.
  // dopplerx 0.1.5 (2062 entries) measures 3,878,157 packed bytes plus 2,158-byte allowance.
  // Target sequence scoring (2069 entries) measures 3,886,419 packed bytes plus the same allowance.
  // DopplerX 0.1.7 plus the legacy enum alias reader (2070 entries) measures 3,890,514 packed bytes.
  // DopplerX 0.2.0 (2070 entries, runtime-config legacy reads, changelog) measures 3,892,412 packed bytes.
  // The 0.2.0 emitted-value conversion (alias table for 355 more values, readers, migration notes) measures
  // 3,898,986 packed bytes plus the same 260-byte allowance.
  // Reading legacy spellings in manifest objects (createPipeline, inline sources) measures 3,899,389.
  // Pruning dead package.json scripts shrinks unpacked bytes while shifting gzip to 3,899,729 (+260 allowance).
  // TabGPT full training adds 13,672 packed bytes (npm 10.9.3); preserve the prior margin.
  // DopplerX 0.2.1 (2117 entries, Inkling 2 Mini + generation phase events) measures 3,963,226 packed bytes plus the 2,158-byte cross-npm allowance.
  // Since 0.2.9 (d4007289e, 3,962,107 packed), 20 runtime commits add Inkling split-K decode attention
  // (three shaders plus registry entries) and KV-cache delta rollback: measured 3,976,127 packed bytes
  // (npm 10.9.3) plus the 2,158-byte cross-npm allowance.
  // DopplerX 0.2.13 adds Qwen4-35B-A3B !hasF16 / split F32 lm_head / RoutedExpertCache clearBuffer support:
  // measured 3,982,015 packed bytes plus the 2,158-byte cross-npm allowance.
  // DopplerX 0.2.14 adds the Qwen4 subgroup MoE route, bind-group trie cache and the NVIDIA f16 toggle:
  // measured 3,985,523 packed bytes plus the 2,158-byte cross-npm allowance.
  // Since DopplerX 0.2.16 (3,987,520 packed), the partial Inkling expert pool, two attention kernels, the worker
  // storage readers and rotary conversion fixes: measured 4,000,004 packed bytes (npm 10.9.3) plus the same allowance.
  // Sampling without a sort: twelve kernel entries and the shader's exact sums replace the top-k heaps;
  // measured 4,004,358 packed bytes plus the same allowance.
  maxPackedSize: 4_006_516,
  // Capsule naming changes identifiers and declarations, not the shipped file count.
  // Measured 0.6.0 payload: 2,097,039 packed / 10,835,420 unpacked bytes.
  // The remaining GPU diagnostic label adds three uncompressed bytes.
  // Sequence classification, public OPFS, retention, and device recovery: measured npm 9 archive.
  // GPU logits probe forwarding and failure cleanup add 192 bytes, no files.
  // Evidence: artifacts/f16-conversion-rounding-2026-09-07/probe-package-audit.json.
  // Baseline 6734945b: 1,784 files / 10,885,029 unpacked bytes. Existing stats
  // and benchmark-observation changes preceded installed-consumer work; its
  // application fixtures remain outside the package. The archive inventory is
  // retained in artifacts/installed-consumers-2026-09-12/candidate/npm-pack.json.
  // Main's public reset forwarding method and declaration add exactly 114 bytes
  // in two existing files; all other archive entries are byte-identical.
  // Evidence: artifacts/release-acceptance-2026-09-19/main-package-audit.json.
  // Rig/Run names and compatibility exports: same 1864-file inventory,
  // 2,154,292 packed / 11,334,081 unpacked bytes on Node 22/npm 9.
  // Exact inventory: artifacts/rig-run-naming-2026-09-26/package-audit.json.
  // Loading limits, owned-backing release and digest-preserving hash acceleration:
  // same 1864 files; audited in artifacts/document-search-loading-2026-09-26/package-audit.json.
  // Chunk-local legacy-hash scratch reuse adds 403 bytes in one existing file.
  // Evidence: artifacts/document-search-diagnosis-2026-09-26/package-audit.json.
  // Stateless ModelIR validation/declaration and maintenance README: +320 bytes,
  // unchanged file count. The delivered loader archive remains separately pinned.
  // Evidence: artifacts/document-search-minilm-embedding-2026-09-26/package-audit.json.
  // Final measured candidate; no new package entries.
  // Exact resident candidate: 11,435,846 unpacked bytes; no model weights ship.
  // Scoring contract/qualification and public declarations: 11,504,740 bytes.
  // Baseline drift and this existing-file safety delta are separately audited.
  // Evidence: artifacts/buffer-retirement-2026-10-05/package-audit.json.
  // Exact 0.6.19 payload, including the installed kernel suite's operands.
  // Refined RoPE and attention add shader bytes; the file inventory is unchanged.
  // 0.6.24: unchanged 1897-file inventory; README +2237 and F32 decode +759 bytes.
  // Evidence: artifacts/numerical-20261010/package-audit.json.
  // 0.6.25: the same files; F32 sigmoid gate +249 bytes.
  // Evidence: artifacts/numerical-20261010/package-audit-025.json.
  // 0.6.26: same 1897 files; compensated F32 online attention +4803 bytes.
  // Evidence: artifacts/numerical-20261010/package-audit-026.json.
  // 0.6.27: unchanged inventory; resident declarations, admission and changelog.
  // Evidence: artifacts/partition-contracts-20261010/npm-pack.json.
  // Typed resident output-allocation error: 186 bytes across existing shipped files.
  // Inventory: artifacts/resident-output-error-20261011/package-inventory.json.
  // Additive embedding semantics, declarations and qualification evaluator.
  // Exact source inventory: artifacts/embedding-subdivision-20261011/package-inventory.json.
  // Exact W8A8 candidate including awaited retirement and first-token cancellation.
  // CPU-logits ownership adds 34 source bytes; file count is unchanged.
  // Submitted-prefill failure settlement adds 817 bytes in one existing module.
  // First-token completion classification adds 324 bytes across two existing modules.
  // Evidence: artifacts/w8a8-package-20261011/completion-package-inventory.json.gz.
  // The 74 entries of artifacts/package-budget-20261014/inventory-delta.json:
  // measured 13,996,039 unpacked bytes. The shipped browser kernel suite's
  // shader-f16 gate and declared F32 state add 217 bytes (c628f98f).
  // The package.json test:smoke script (a7263035) added 67 bytes without a
  // budget update (13,996,323 at HEAD). Resident stage pipeline preparation adds
  // 26,027: measured 14,022,350 on Node 22.20.0/npm 10.9.3. Its progress, declared
  // bound and cancel ownership add 5,865: measured 14,028,215 on the same toolchain.
  // The tiled paired attention shader and its selection add 22,420: measured 14,050,635.
  // The sliced paired RMSNorm shader and its selection add 20,437: measured 14,071,072.
  // Declared paired linear-attention replacement programs add 43,607: measured 14,114,679.
  // The compensated paired matmul programs add 29,698: measured 14,144,377.
  // The rolled sliced paired state program (77c5d9b2) and paired Q/K head normalization
  // graph steps (36b73ec8) add 28,520: measured 14,172,897.
  // Exact reviewed payload: docs/cleanup/package-audit-2026-11-01.json.
  // Exact reviewed payload: reports/runtime-isolation-20261104/package-inventory.json.
  // Exact reviewed Flash-Next closure (1876 entries, unchanged entry ceiling).
  // Evidence: reports/flash-next-loader-20261105/package-inventory.json.
  // Runtime and conversion integration adds 21 reachable files, no source weights or table bytes.
  // No-link retained-source preparation: reports/flash-next-runtime-20261105/retention-package-inventory.json.
  // Evidence: reports/flash-next-runtime-20261105/package-inventory.json.
  // Expert-format correction plus the sigmoid recipe: +363 bytes, no files.
  // Audited in reports/flash-next-qualification-20261105/package-audit.json.
  // One WGSL resource and its declared routing/materialization contracts.
  // Inventory: reports/flash-next-qualification-20261105/runtime-package-audit.json.
  // Paging audit includes the newly reachable expert-loader declaration.
  // Live QSA dispatch and query view: two existing implementations, +955 bytes.
  // Parent execution-plan evidence adds one byte; no package entry is added.
  // Inventory: reports/flash-next-qualification-20261105/qsa-package-audit.json.
  // 0.7.0 release, measured: reports/package-release-20261110/package-audit.json.
  // Selective activity capture: +10,347 bytes in seven existing files, measured in
  // reports/package-selective-capture-20261110/package-audit.json.
  // 0.7.1 release, measured: reports/package-release-20261111/package-audit.json.
  // README hero: +466 bytes in README.md only; the hero assets are not packed.
  // Measured in reports/package-readme-hero-20261111/package-audit.json.
  // Layer projection: +8,383 bytes, measured in
  // reports/package-layer-projection-20261111/package-audit.json.
  // 0.7.2: +1,015 bytes over the projection candidate, no new entries.
  // Exact inventory: reports/package-release-0.7.2/package-audit.json.
  // Release comparison notes add 613 bytes; source closure is byte-identical
  // to the physically tested archive. See the 0.7.2 package audit.
  // 0.7.3: doppler and doppler-serve compare real paths (bin-link start fix,
  // 2e4ecb2e) plus its changelog section; measured below, no new entries.
  // Refreshed main closure (2044 entries): 16,112,946 unpacked bytes on Node 22.20.0/npm 10.9.3.
  // The same archive measures 16,153,314 unpacked bytes.
  // dopplerx 0.1.5 (2062 entries) measures 16,387,941 unpacked bytes; allow 8 KB for README/receipt updates.
  // Target sequence scoring (2069 entries) measures 16,419,257 unpacked bytes; same 8 KB allowance.
  // DopplerX 0.1.7 plus the legacy enum alias reader (2070 entries) measures 16,431,211; same 8 KB allowance.
  // DopplerX 0.2.0 (2070 entries) measures 16,436,907 unpacked bytes.
  // The emitted-value conversion measures 16,462,747 unpacked bytes plus the same 2,496-byte allowance.
  // Manifest-object legacy reads measure 16,463,808.
  // TabGPT full training adds 47,439 unpacked bytes (npm 10.9.3); preserve the prior margin.
  // DopplerX 0.2.3 (Inkling 2 response framing) measures 16,801,998 unpacked bytes plus the existing 2,496-byte allowance.
  // Since 0.2.9 (16,780,020 unpacked), the same Inkling split-K and KV-cache delta-rollback commits
  // measure 16,869,886 unpacked bytes (npm 10.9.3) plus the existing 2,496-byte allowance.
  // DopplerX 0.2.13 adds Qwen4-35B-A3B !hasF16 / split F32 lm_head / RoutedExpertCache clearBuffer support:
  // measured 16,905,732 unpacked bytes plus the existing 2,496-byte allowance.
  // DopplerX 0.2.14 (same additions): measured 16,922,199 unpacked bytes plus the existing 2,496-byte allowance.
  // Since 0.2.14, the Node quickstart cache, capability-transform rules, model-host and tokenizer changes
  // measure 16,926,902 unpacked bytes (npm 10.9.3); the cap is that measure, +2,207 bytes over 0.2.14's.
  maxUnpackedSize: 16_926_902,
});
const REQUIRED_PACKAGE_FILES = Object.freeze([
  'README.md',
  'CHANGELOG.doc.jsonl',
  'LICENSE',
  'assets/doppler.svg',
  'models/catalog.json',
  'src/tooling/command-runner.html',
  'tools/convert-safetensors-node.js',
]);
const FORBIDDEN_PACKAGE_PREFIXES = Object.freeze([
  'src/debug/reference/',
  'src/gpu/kernels/codegen/',
]);
const FORBIDDEN_PACKAGE_FILES = Object.freeze(['assets/doppler-runtime-map.svg']);
const FORBIDDEN_PACKAGE_SUFFIXES = Object.freeze(['.diff', '.py']);

const FILE_RULES = [
  {
    file: 'src/capsule-runtime.js',
    allowed: new Set([
      './version.js',
      './config/generation-contract.js',
      './config/choice-scoring.js',
      './config/target-sequence-scoring.js',
      './config/embedding-contract.js',
      './client/runtime/composition-root.js',
      './client/runtime/fetch-capsule-artifact-store.js',
      './client/runtime/capsule-forecast-program.js',
      './client/runtime/capsule-operation-stream.js',
    ]),
    forbidden: [
      'export * from',
      './index.js',
      './client/doppler-api.js',
      './client/provider.js',
      './tooling-exports',
      './converter/',
      './experimental/',
      './models/',
      './inference/',
      './gpu/',
      './storage/',
    ],
  },
  {
    file: 'src/capsule-runtime.d.ts',
    allowed: new Set([
      './version.js',
      './config/generation-contract.js',
      './config/choice-scoring.js',
      './config/target-sequence-scoring.js',
      './config/embedding-contract.js',
      "./config/capsule/capsule.js",
      "./config/capsule/capsule-operation.js",
      './client/runtime/composition-root.js',
      './client/runtime/fetch-capsule-artifact-store.js',
      './client/runtime/capsule-forecast-program.js',
      './client/runtime/capsule-rerank.js',
      './client/runtime/capsule-operation-stream.js',
      './client/runtime/capsule-operation-executor.js',
    ]),
    forbidden: [
      'export * from',
      './index.js',
      './client/doppler-api.js',
      './client/provider.js',
      './tooling-exports',
      './converter/',
      './experimental/',
      './models/',
      './inference/',
      './gpu/',
      './storage/',
    ],
  },
  {
    file: 'src/index.js',
    allowed: new Set(['./version.js', './client/doppler-api.js', './client/provider.js', './config/generation-contract.js', './client/runtime/capsule-operation-stream.js']),
    forbidden: [
      'export * from',
      './tooling-exports',
      './loader/',
      './loaders/',
      './generation/',
      './experimental/orchestration/',
      './inference/',
      './gpu/',
      './experimental/adapters/',
      './storage/',
      './formats/',
    ],
  },
  {
    file: 'src/index.d.ts',
    allowed: new Set(['./version.js', './client/doppler-api.js', './client/provider.js', './config/generation-contract.js', './client/runtime/capsule-operation-stream.js']),
    forbidden: [
      'export * from',
      './tooling-exports',
      './loader/',
      './loaders/',
      './generation/',
      './experimental/orchestration/',
      './inference/',
      './gpu/',
      './experimental/adapters/',
      './storage/',
      './formats/',
    ],
  },
  {
    file: 'src/index-browser.js',
    allowed: new Set(['./version.js', './client/doppler-api.browser.js']),
    forbidden: [
      'export * from',
      './tooling-exports',
      './loader/',
      './loaders/',
      './generation/',
      './experimental/orchestration/',
      './inference/',
      './gpu/',
      './experimental/adapters/',
      './storage/',
      './config/',
      './formats/',
    ],
  },
  {
    file: 'src/index-browser.d.ts',
    allowed: new Set(['./version.js', './client/doppler-api.browser.js']),
    forbidden: [
      'export * from',
      './tooling-exports',
      './loader/',
      './loaders/',
      './generation/',
      './experimental/orchestration/',
      './inference/',
      './gpu/',
      './experimental/adapters/',
      './storage/',
      './config/',
      './formats/',
    ],
  },
  {
    file: 'src/generation/index.js',
    allowed: new Set(['../inference/pipelines/text.js']),
    forbidden: [
      'export * from',
      '../inference/pipelines/text/config.js',
      '../inference/pipelines/text/init.js',
      "../inference/pipelines/text/loading/model-load.js",
      '../inference/pipelines/structured/',
      '../inference/pipelines/energy-head/',
      '../gpu/',
      '../experimental/adapters/',
    ],
  },
  {
    file: 'src/generation/index.d.ts',
    allowed: new Set([
      '../inference/pipelines/text.js',
      '../inference/pipelines/text/config.js',
      "../inference/pipelines/text/generator/sampling/sampling.js",
      '../inference/pipelines/text/lora-types.js',
    ]),
    forbidden: [
      'export * from',
      '../inference/pipelines/text/init.js',
      "../inference/pipelines/text/loading/model-load.js",
      '../inference/pipelines/structured/',
      '../inference/pipelines/energy-head/',
      '../gpu/',
      '../experimental/adapters/',
    ],
  },
];

function assert(condition, message) {
  if (!condition) {
    throw new Error(message);
  }
}

async function readText(relativePath) {
  return fs.readFile(path.join(ROOT_DIR, relativePath), 'utf8');
}

function isRelativeSpecifier(specifier) {
  return specifier.startsWith('./') || specifier.startsWith('../');
}

function validateFile(relativePath, rule, source) {
  const specifiers = moduleSpecifiers(source, relativePath);
  for (const specifier of specifiers) {
    if (!isRelativeSpecifier(specifier)) {
      continue;
    }
    const isAllowed = rule.allowed.has(specifier);
    const isForbidden = rule.forbidden.some((token) => specifier.includes(token));
    assert(
      isAllowed,
      `${relativePath} exposes undeclared local specifier "${specifier}". Allowed: ${Array.from(rule.allowed).join(', ')}.`
    );
    assert(
      isAllowed || !isForbidden,
      `${relativePath} exposes forbidden local specifier "${specifier}".`
    );
  }

  for (const token of rule.forbidden) {
    assert(
      !source.includes(token),
      `${relativePath} contains forbidden boundary token "${token}".`
    );
  }
}

function normalizePackageTarget(target) {
  return target.startsWith('./') ? target.slice(2) : target;
}

function assertPackageTargetShape(target, label, options = {}) {
  assert(typeof target === 'string' && target.trim(), `${label} must be a non-empty string target.`);
  if (options.requireNodeExportPrefix) {
    assert(target.startsWith('./'), `${label} must use a package export target beginning with "./".`);
  }
  const normalized = normalizePackageTarget(target);
  assert(!path.isAbsolute(normalized), `${label} must be repo-relative.`);
  assert(!normalized.includes('\\'), `${label} must use forward slashes.`);
  assert(!normalized.split('/').includes('..'), `${label} must not traverse upward.`);
  return normalized;
}

async function assertPackageTargetExists(target, label, options = {}) {
  const normalized = assertPackageTargetShape(target, label, options);
  try {
    await fs.stat(path.join(ROOT_DIR, normalized));
  } catch {
    throw new Error(`${label} target does not exist: ${target}`);
  }
}

async function validatePackageExportTarget(target, label) {
  if (typeof target === 'string') {
    await assertPackageTargetExists(target, label, { requireNodeExportPrefix: true });
    return;
  }
  if (Array.isArray(target)) {
    for (let i = 0; i < target.length; i += 1) {
      await validatePackageExportTarget(target[i], `${label}[${i}]`);
    }
    return;
  }
  assert(target && typeof target === 'object', `${label} must be a string, array, or condition object.`);
  for (const [key, value] of Object.entries(target)) {
    await validatePackageExportTarget(value, `${label}.${key}`);
  }
}

async function validatePackageExportTargets(exportsField) {
  for (const [exportKey, target] of Object.entries(exportsField)) {
    await validatePackageExportTarget(target, `package.json exports ${exportKey}`);
  }
}

async function validatePackageBinTargets(packageJson) {
  const bins = packageJson.bin || {};
  if (typeof bins === 'string') {
    await assertPackageTargetExists(bins, 'package.json bin');
    return;
  }
  assert(bins && typeof bins === 'object' && !Array.isArray(bins), 'package.json bin must be a string or object.');
  for (const [name, target] of Object.entries(bins)) {
    await assertPackageTargetExists(target, `package.json bin ${name}`);
  }
}

function collectPackageTargets(target, output) {
  if (typeof target === 'string') {
    output.add(normalizePackageTarget(target));
    return;
  }
  if (Array.isArray(target)) {
    for (const entry of target) collectPackageTargets(entry, output);
    return;
  }
  if (!target || typeof target !== 'object') return;
  for (const value of Object.values(target)) collectPackageTargets(value, output);
}

function collectRequiredPackageFiles(packageJson) {
  const required = new Set(REQUIRED_PACKAGE_FILES);
  collectPackageTargets(packageJson.exports, required);
  collectPackageTargets(packageJson.bin, required);
  if (typeof packageJson.main === 'string') required.add(normalizePackageTarget(packageJson.main));
  if (typeof packageJson.types === 'string') required.add(normalizePackageTarget(packageJson.types));
  return required;
}

function validatePackedClosure(packedPaths, closure) {
  const requiredPaths = new Set([
    ...closure.runtimeFiles,
    ...closure.typeFiles,
    ...closure.packageResourceFiles,
  ]);
  const missingPaths = [...requiredPaths].filter((requiredPath) => !packedPaths.has(requiredPath));
  assert(
    missingPaths.length === 0,
    `npm package is missing source-closure files:\n${missingPaths.map((file) => `- ${file}`).join('\n')}`
  );

  const extraPaths = [...packedPaths].filter((packedPath) => {
    if (packedPath === 'package.json') return false;
    if (packedPath.endsWith('.js')) return !closure.runtimeFiles.has(packedPath);
    if (packedPath.endsWith('.d.ts')) return !closure.typeFiles.has(packedPath);
    if (
      packedPath.endsWith('.json')
      || packedPath.endsWith('.wgsl')
      || packedPath.endsWith('.html')
    ) {
      return !closure.packageResourceFiles.has(packedPath);
    }
    return false;
  });
  assert(
    extraPaths.length === 0,
    `npm package contains files outside the public source closure:\n${extraPaths.map((file) => `- ${file}`).join('\n')}`
  );
}

function inspectPackedPackage(packageJson, closure) {
  const cacheDir = mkdtempSync(path.join(tmpdir(), 'doppler-npm-package-cache-'));
  try {
    const npmCommand = process.platform === 'win32' ? 'npm.cmd' : 'npm';
    const result = spawnSync(
      npmCommand,
      ['pack', '--dry-run', '--json', '--ignore-scripts', '--cache', cacheDir],
      {
        cwd: ROOT_DIR,
        encoding: 'utf8',
        maxBuffer: 64 * 1024 * 1024,
      }
    );
    assert(
      result.status === 0,
      `npm pack --dry-run failed:\n${result.stderr || result.stdout || `exit code ${result.status ?? 1}`}`
    );

    let payload;
    try {
      payload = JSON.parse(result.stdout);
    } catch (error) {
      throw new Error(`npm pack --dry-run returned invalid JSON: ${error.message}`);
    }
    assert(Array.isArray(payload) && payload.length === 1, 'npm pack --dry-run must return one package.');

    const packed = payload[0];
    const packedPaths = new Set((packed.files || []).map((entry) => entry.path));
    for (const requiredPath of collectRequiredPackageFiles(packageJson)) {
      assert(packedPaths.has(requiredPath), `npm package is missing required file: ${requiredPath}`);
    }
    validatePackedClosure(packedPaths, closure);

    const forbiddenPaths = [...packedPaths].filter((packedPath) =>
      FORBIDDEN_PACKAGE_FILES.includes(packedPath)
      || FORBIDDEN_PACKAGE_PREFIXES.some((prefix) => packedPath.startsWith(prefix))
      || FORBIDDEN_PACKAGE_SUFFIXES.some((suffix) => packedPath.endsWith(suffix))
    );
    assert(
      forbiddenPaths.length === 0,
      `npm package contains repository-only files:\n${forbiddenPaths.map((file) => `- ${file}`).join('\n')}`
    );
    assert(
      packed.entryCount <= PACKAGE_CONTENT_LIMITS.maxEntryCount,
      `npm package file budget exceeded: ${packed.entryCount} > ${PACKAGE_CONTENT_LIMITS.maxEntryCount}`
    );
    assert(
      packed.size <= PACKAGE_CONTENT_LIMITS.maxPackedSize,
      `npm package packed-size budget exceeded: ${packed.size} > ${PACKAGE_CONTENT_LIMITS.maxPackedSize}`
    );
    assert(
      packed.unpackedSize <= PACKAGE_CONTENT_LIMITS.maxUnpackedSize,
      `npm package unpacked-size budget exceeded: ${packed.unpackedSize} > ${PACKAGE_CONTENT_LIMITS.maxUnpackedSize}`
    );
    return packed;
  } finally {
    rmSync(cacheDir, { recursive: true, force: true });
  }
}

async function validatePackageExports() {
  const packageJson = JSON.parse(await readText('package.json'));
  const exportsField = packageJson.exports || {};

  assert(exportsField['.'], 'package.json exports is missing the root entry.');
  assert(exportsField['./runtime'], 'package.json exports must include ./runtime.');
  assert(exportsField['./compat'], 'package.json exports must include ./compat.');
  assert(exportsField['./provider'], 'package.json exports must include ./provider.');
  assert(!exportsField['./internal'], 'package.json exports must not include ./internal.');
  assert(exportsField['./tooling'], 'package.json exports must include ./tooling.');
  assert(exportsField['./generation'], 'package.json exports must include ./generation.');
  assert(exportsField['./training'], 'package.json exports must include ./training.');

  const rootExport = exportsField['.'];
  assert(
    rootExport?.import === './src/capsule-runtime.js' && rootExport?.types === './src/capsule-runtime.d.ts',
    'package.json root export must point to src/capsule-runtime.js and src/capsule-runtime.d.ts.'
  );

  const runtimeExport = exportsField['./runtime'];
  assert(
    runtimeExport?.import === rootExport.import && runtimeExport?.types === rootExport.types,
    'package.json ./runtime export must alias the Capsule-native root export.'
  );

  const compatExport = exportsField['./compat'];
  assert(
    compatExport?.import === './src/index.js' && compatExport?.types === './src/index.d.ts',
    'package.json ./compat export must point to src/index.js and src/index.d.ts.'
  );

  const providerExport = exportsField['./provider'];
  assert(
    providerExport?.import === './src/client/provider.js' && providerExport?.types === './src/client/provider.d.ts',
    'package.json ./provider export must point to src/client/provider.js and src/client/provider.d.ts.'
  );

  await validatePackageExportTargets(exportsField);
  await validatePackageBinTargets(packageJson);
  return packageJson;
}

async function main() {
  const packageJson = await validatePackageExports();
  const packageClosure = await assertPackageSourceClosure(packageJson);

  for (const rule of FILE_RULES) {
    const source = await readText(rule.file);
    validateFile(rule.file, rule, source);
  }

  const packed = inspectPackedPackage(packageJson, packageClosure);
  console.log(
    `public boundary check passed (npm package: ${packed.entryCount} files, `
    + `${packed.size} bytes packed, ${packed.unpackedSize} bytes unpacked)`
  );
}

try {
  await main();
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
