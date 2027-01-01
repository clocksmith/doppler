# Agent Protocol Documents

Task-specific protocol docs loaded by skills on demand. These are NOT loaded for every task — only when the matching skill is active.

| Document | Skills | Purpose |
|----------|--------|---------|
| [conversion-protocol.doc.jsonl](./conversion-protocol.doc.jsonl) | `doppler-convert` | Conversion triage + promotion gate |
| [debug-protocol.doc.jsonl](./debug-protocol.doc.jsonl) | Reference | Inference debug ladder |
| [benchmark-protocol.doc.jsonl](./benchmark-protocol.doc.jsonl) | `doppler-bench`, `doppler-perf` | Vendor benchmark registry |
| [qwen3-debug-benchmark-protocol.doc.jsonl](./qwen3-debug-benchmark-protocol.doc.jsonl) | `doppler-bench`, `doppler-perf` | Qwen 3.5 artifact, correctness, and compare-lane guardrails |
| [hardware-notes.doc.jsonl](./hardware-notes.doc.jsonl) | All inference skills | GPU memory assumptions |
| [tooling-surface.doc.jsonl](./tooling-surface.doc.jsonl) | Reference | Public vs internal tooling boundary |
