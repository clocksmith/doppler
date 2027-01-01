# Doppler Style Guides

Coding conventions for the DOPPLER codebase.

## Guide lookup

Look up the guides relevant to an implementation question or invariant. This is
a reference map, not a prerequisite reading sequence. Inspect the code and run
the changed system early; update an outdated guide when the design changes.

| Change area | Relevant guides | Additional reference when |
|---|---|---|
| Cross-cutting behavior | General + JavaScript (the Invariants section at the top of each is the quick-ref) | — |
| Runtime tunables or config schema | Config | changing merge order or category rules |
| New kernel or WGSL changes | General, JavaScript, WGSL | rule selection / dtype policy: Config |
| Bench / debug / verify command behavior | General, JavaScript, Config, Command Interface, Harness | benchmark methodology: Benchmark |
| Benchmark harness or claim | General, JavaScript, Config, Harness, Benchmark | command surface: Command Interface |
| Converter / manifest field | General, JavaScript, Config, Command Interface | — |
| Docs / logs / status output | Emoji Policy | anywhere Unicode symbols replace prose or status glyphs |

## Guides

| Guide | Scope |
|-------|-------|
| [General Style Guide](./general-style-guide.doc.jsonl) | Invariants quick-ref + architecture, language policy, file organization, naming |
| [JavaScript Style Guide](./javascript-style-guide.doc.jsonl) | Invariants quick-ref + kernel wrappers, config-as-code, declaration-file workflow, rule maps |
| [WGSL Style Guide](./wgsl-style-guide.doc.jsonl) | Shader structure, constants vs uniforms, bindings |
| [Config Style Guide](./config-style-guide.doc.jsonl) | Config ownership, merge order, runtime boundaries |
| [Command Interface Design Guide](./command-interface-design-guide.doc.jsonl) | Shared command schema, intent mapping, parity contract |
| [Harness Interface Style Guide](./harness-style-guide.doc.jsonl) | Browser + CLI execution rules and config-only controls |
| [Benchmark Style Guide](./benchmark-style-guide.doc.jsonl) | Benchmark harnesses, output schema, baselines |
| [Model Naming](./model-naming.doc.jsonl) | Model ID characters, shape, the generated format suffix, and why a rename is a new identity |
| [Emoji Policy](./emoji.doc.jsonl) | Strict no-emoji rule and the approved Unicode symbol set for status/log/doc output |

Machine-owned source architecture, dependency exceptions, facade declarations,
and legacy oversize extraction boundaries live in
`tools/policies/source-architecture-policy.json`. When you edit that policy or
move code across its boundaries, run `npm run source:architecture:check`.

Shared rule ownership:
- Cross-language naming/logging/testing policy is canonical in [General Style Guide](./general-style-guide.doc.jsonl).
- Benchmark claim policy is canonical in [../benchmark-methodology.doc.jsonl](../benchmark-methodology.doc.jsonl).
- Execution-plane invariants appear as the Invariants quick-ref at the top of General; detailed sections live further down in the same guide.

## Quick Reference

- Language policy (JavaScript with `.d.ts` declarations): [General: Language Policy](./general-style-guide.doc.jsonl#language-policy-javascript--declaration-files)
- Invariants and config flow: [General: Invariants](./general-style-guide.doc.jsonl#invariants-quick-reference) and [JavaScript: Invariants](./javascript-style-guide.doc.jsonl#invariants-quick-reference)
- Merge order: [Config: Merge Order](./config-style-guide.doc.jsonl#merge-order)
- Benchmark contract and engine overlay: [Config: Benchmark Config Split](./config-style-guide.doc.jsonl#benchmark-config-split-required)
- File, type, constant and enum-value naming: [General: Naming Conventions](./general-style-guide.doc.jsonl#naming-conventions)

## Executable coverage

The [rule registry](../../tools/policies/style-guide-rules.json) maps every guide
to stable rule IDs, detectors, positive/negative fixtures where applicable, and
honest limitations. Guide markers and detector IDs are checked for drift.

- `npm run check:fast`: source style and unused-locals, source architecture,
  style-guide baseline checks on the last commit and staged, unstaged and
  nonignored new files, the artifact retention inventory, kebab-case enum
  values, and the JS-only check.
- `npm run style:guides:check`: full tracked + nonignored new JS/MJS, JSON,
  WGSL and WGSL include scan, independent of directory. Automatic CI runs this
  complete baseline. Reports, examples, tools and tests are not silently skipped.
- `npm run style:guides:test`: detector and registry positive/negative fixtures.
- `npm run kernels:check`: generated interface/codegen/registry/digest parity for
  kernel changes; shader compilation and numerical GPU tests remain separate.

Full **file** coverage means each file receives applicable baseline checks, not
that every semantic sentence is lint-provable. Existing type/unused-local gates
remain explicitly scoped. Benchmark fairness, resource lifecycle, semantic DRY,
performance and output correctness need focused tests and review. Emoji policy
remains contextual review; tokenizer data and quoted evidence are not prose.

[Retained debt](../../tools/policies/style-guide-debt.json) identifies exact
file/rule/source-line/count exceptions with reasons and removal conditions.
New or changed violations fail. Removed debt must be removed from the ledger;
there is no automatic baseline-refresh switch. Existing `.mjs` artifacts and
examples have exact legacy paths in the rule registry, not a folder exemption.
