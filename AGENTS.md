## DOPPLER Code Agent

Repository: https://github.com/clocksmith/doppler

When this repository is checked out under Deco, `../AGENTS.md` supplies the
shared operating rules. This file covers Doppler-specific commands and contracts;
a standalone checkout does not require the Deco workspace.

**Prime Directive:** Build Doppler as a dependable JavaScript library for local
WebGPU inference; Rig prepares signed Capsules and Run executes them unchanged.

**Current priorities:** [Project goals](README.md#current-priorities) describes mission and
priorities. The maintainers' ordered roadmap is private (in the deco workspace:
`../ouroboros/docs/projects/doppler/roadmap.md`); public contributors follow
GitHub issues and [project goals](README.md#project-goals). Reploid is a consumer, not the owner of Doppler's
roadmap. Retained campaigns are evidence, not mandatory next work.

**File Extensions:** Always use `.js`; never create `.mjs`. `package.json` sets `"type": "module"`, so every `.js` file is already an ES module. Code is JavaScript only (WGSL shaders are fine): no Python or Go files, and no scripts that run them. `npm run js-only:check`, part of `check:fast`, enforces this; run vendor or reference stacks that need Python outside the repository and import their JSON.

### Style guides

**Git delivery** follows the [workspace rule](https://github.com/clocksmith/ouroboros/blob/main/deco/AGENTS.md#git-delivery). Publishing to npm and
creating release tags still need the owner's approval.

Match the check to the risk. Times are from one laptop; CI runs on Linux.

| When | Run | Time |
| --- | --- | --- |
| Editing, once the behavior is ready to verify | The test file for the loader, pipeline or kernel you changed: `node tools/run-node-tests.js <file>` | under 2 s a file |
| After changing a file that others are generated from | `npm run sync:changed`: writes the affected generated files in dependency order | seconds |
| Before every push | `npm run check:smoke`: every step of CI `Smoke`, read from its workflow file, on your computer | 1 min |
| Before pushing to `main` | The contract tests for the behavior you changed (below) and `npm run check:changed`, which runs only the policy checks your files select | seconds |
| Every push to `main` | CI `Smoke` (`.github/workflows/check-green.yml`): contract tests, declaration types, `check:fast`, style guides, the installed-package smoke. No GPU, browser or model download | 2.5 min |
| Release, hardware work, or a change that justifies it | `npm run check:green` and `npm run test:unit` (the whole unit suite, no GPU), `test:unit:webgpu` and `test:gpu` (both open a GPU device), the browser harness and the manual workflows | not in CI |

Contract tests that stay when their behavior changes:
command and error contracts (`tests/inference/execution-backend-contract.test.js`,
`tests/config/error-taxonomy.test.js`, `tests/config/public-error-contract.test.js`),
config ownership (`tests/config/runtime-transform-ownership.test.js`,
`tests/integration/execution-graph-transforms.test.js`), Capsule trust
(`tests/capsule/`, `tests/runtime/capsule-artifact-source.test.js`), cancellation
(`tests/inference/pipeline-load-cancellation.test.js`,
`tests/inference/pipeline-scope-cancellation.test.js`,
`tests/inference/generator-abort-delivery.test.js`), the consumer boundary Reploid calls
(`tests/integration/doppler-scoped-session.test.js`,
`tests/integration/doppler-browser-api-parity.test.js`, `npm run package:smoke`) and the
privacy protocol (`npm test --prefix tools/privacy-demo`). Model parity is qualified on
hardware, not by these.

**What opens a GPU device.** A Node test gets a device only through the optional `webgpu`
or `doe-gpu` package, so a checkout installed with `npm ci --omit=optional`, as CI installs,
cannot open one (device tests fail there instead). The `unit-webgpu` suite in
`tools/policies/test-coverage-policy.json` lists the test files outside `tests/kernels`
that can load either package, those that wait for a model folder or a variable included;
`unit-browser` lists the ones that drive a browser. `npm run test:unit:webgpu`,
`test:unit:browser` and `test:gpu` (`tests/kernels`) run them. The `unit`, `ci-smoke`,
`tools-peer` and `tools-privacy` suites say `"gpuPackages": "blocked"`: the runner refuses
both packages and any browser start in their Node processes, so `npm test` and
`check:behavior` open no device, and a test that tries fails with a message naming the
list to add it to. A file named alone (`node tools/run-node-tests.js <file>`) is not blocked: look for it in
`--suite unit-webgpu --list` and `--suite unit-browser --list` first.
Do not run a suite that opens a GPU beside a live provider without the agreement of whoever
holds that machine.

There is no reading list: open the owner document for the change at hand.

| Change | Single canonical owner |
| --- | --- |
| Execution, fallback & logging constraints | [General style guide](docs/style/general-style-guide.doc.jsonl#invariants-quick-reference) |
| Config composition, precedence, manifest-first resolution & kernel-path selection | [Config style guide](docs/style/config-style-guide.doc.jsonl) (with JS enforcement in [JavaScript guide](docs/style/javascript-style-guide.doc.jsonl)) |
| CLI input validation, flag mutual exclusion & command parity | [Command-interface guide](docs/style/command-interface-design-guide.doc.jsonl) |
| Kernels or shaders | [WGSL guide](docs/style/wgsl-style-guide.doc.jsonl), [JavaScript guide](docs/style/javascript-style-guide.doc.jsonl); `doppler-kernel-reviewer` adds the config guide when review touches rule selection, dtype policy or kernel-path metadata |
| Debugging inference output | [Debug protocol](docs/agents/debug-protocol.doc.jsonl), [hardware notes](docs/agents/hardware-notes.doc.jsonl), [harness guide](docs/style/harness-style-guide.doc.jsonl), [command-interface guide](docs/style/command-interface-design-guide.doc.jsonl) |
| Benchmarks or performance | [Benchmark protocol](docs/agents/benchmark-protocol.doc.jsonl), [benchmark guide](docs/style/benchmark-style-guide.doc.jsonl), [harness guide](docs/style/harness-style-guide.doc.jsonl); the WGSL guide for shader changes and the command-interface guide when `bench`/`debug` behavior changes |
| Conversion | [Conversion protocol](docs/agents/conversion-protocol.doc.jsonl), [config guide](docs/style/config-style-guide.doc.jsonl), [command-interface guide](docs/style/command-interface-design-guide.doc.jsonl) |
| Adding or changing runtime profiles, conversion configs, kernel-path registries, manifest/runtime fields, chat template formatters, sampling knobs, activations, kernels, commands, attention variants, quantization formats or KV-cache layouts; onboarding a model or pipeline family | [Developer guides index](docs/developer-guides/README.md) and the matching playbook; for model adoption, the [depth and reusable support checklist](docs/developer-guides/model-onboarding-playbook.doc.jsonl#depth-and-reusable-support) |
| Text inference flow | `docs/architecture.doc.jsonl`, `docs/rdrr-format.doc.jsonl`, `src/tooling/command-api.js` (command parity contract); `src/inference/pipelines/text.js` registers factories by `modelType`. Under `text/`, `pipeline.js` composes the API, `init.js` forwards initialization, `lifecycle.js` coordinates loading, `generator/generator.js` owns generation sessions, and `execution/layer.js` executes layers. |

Contracts live in `docs/style/`, `docs/config.doc.jsonl` and
`docs/conversion-runtime-contract.doc.jsonl`; developer guides are checklists.

A change that could silently rewrite manifest/runtime behavior must fail fast
with an actionable error or add a regression test proving it cannot. Keep component support, artifact preparation
and full-model qualification distinct in status reports; a profile copied from a
smaller model is a candidate, not evidence that its kernels admit the new model's
geometry or precisions.

### Directory Structure

`tools/policies/source-architecture-policy.json` lists every `src/` owner and root
facade. `src/experimental/` is quarantined; `models/` holds metadata and pointers, not
weights. `files` in `package.json` says what ships; what is public and what is
internal: [tooling surface](docs/agents/tooling-surface.doc.jsonl).

When you change a `catscan.json` charter or a component boundary, run `npm run catscan:check`.

### Command Surfaces (1:1 Contract)

- `runBrowserCommand()` (`src/tooling/browser-command-runner.js`) and
  `runNodeCommand()` (`src/tooling/node-command-runner.js`) keep the same semantics
  and failures. An unsupported capability fails; it never falls back silently.
- New commands go in `src/tooling/command-api.js`. Workload and intent rules:
  `src/rules/tooling/command-runtime.rules.json`; do not guess the workload.
  CLI usage: [docs/cli.doc.jsonl](docs/cli.doc.jsonl).

### Config System

- Change behavior through runtime profiles (`src/config/runtime/profiles/`) and
  conversion configs (`src/config/conversion/`), not per-field flags or defaults in
  code. Read tunables with `getRuntimeConfig()`.
- `request.intent` alone decides a run's intent. Profiles declare top-level
  `compatibleIntents`; never author the removed `runtime.shared.tooling.intent`.
- A model-scoped dtype lane is a runtime profile plus an execution-v1 capability
  transform. Leave catalog and release metadata alone until a matching
  browser/WebGPU transcript or parity receipt exists.
- Capability-transform rules (`src/rules/inference/capability-transforms.rules.json`)
  carry `kind`, `dtypeEffect`, `reason` and `evidence`
  ([categories](docs/style/config-style-guide.doc.jsonl#capability-transform-categories));
  execution receipts show the rule that matched. Run
  `npm run capability-policy:check`. If you cannot classify a rule, fail fast.

### Behavior and evidence

- Wrong output after a change (garbled text, drift, repeats): trace it to the first
  broken boundary, fix that, rerun the workload
  ([steps](docs/agents/debug-protocol.doc.jsonl#8-regression-after-a-code-change)). Label a
  disabled path as a workaround, and say what it avoids.
- A change to a runtime-visible field or metric updates its schema, harness
  mapping, compare contract and docs together.
- Isolate config and kernel-path changes per run and restore them on exit. Bench and
  debug output keeps seed, sampling, cache mode and kernel-path source.
- Asked what works: build a scoreboard from current registry entries, manifests and
  reports, with exact model and platform scope. Browser-only does not imply Node.
  Release status comes from `package.json`, the package and actual publish output.
- Benchmarks follow the [protocol](docs/agents/benchmark-protocol.doc.jsonl): prefill and
  decode apart, parity and throughput apart, GPU time apart from orchestration. Fix
  fairness gaps before editing claims; no win or loss wording until the claim gate passes.
- Runtime code logs through `src/debug/index.js`, with existing trace categories.
  Direct `console` output belongs to `src/cli/`, `src/debug/`, startup in
  `src/gpu/device.js`, and code outside `src/`.
- Handle GPU device loss; validate tensor shapes at kernel boundaries.

### Agent Instruction + Skills Parity (Required)

Edit `AGENTS.md` for repository instructions. Edit skill records in `skills/`
([index](skills/README.md)); the agent folders link to it. Run `npm run agents:verify`
after moving either, or after renaming a heading listed in
`tools/policies/agent-parity-policy.json`.

Edit [project goals](README.md#project-goals) in `ouroboros/deco/mesh/registry/goals/doppler.json`.
