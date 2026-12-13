# CATSCAN: Observatory

Component: `doppler.observatory`

Parent: [Doppler Repository](../CATSCAN.md)

## Target

Doppler's one public page. Owner, 2026-12-13: "yes I'd rather have a single page, defaulting to the simplest demo that we will tune" ([README](README.md#who-it-is-for)). Visitors should believe, in order: a model ran here; I saw its answer form.

## Authority

- Owns the one page, Benchmark, the saved-run format, views, signal math and
  benchmark-result comparison.
- Does not own runtime algorithms, inspection capture or model facts.

## Scope

- `public/`, `config/`, `server/`, `scripts/` and `test/` in this folder.

## Contracts

- Input: the public runtime API (`dr` models, `inspect`,
  `loadRuntimeProfile`) from `/doppler/src/`; styles and the recorded example
  from `/doppler/demo/`.
- Output: runs on screen, `doppler.observatory.run/v1` files and benchmark
  result files.

## Invariants

- Views show only what was recorded; gaps are marked.
- Answer and benchmark-result comparisons stay separate.
- Instrumented runs are never speed measurements.
- First view: prompt, Send/Stop, Model chip, recorded answer, its pictures, install line.
- Show, don't tell: sentences wait for Details.
- Only Send downloads a model unasked, naming its size.
- Old saved runs keep opening; retired addresses redirect.
- Nothing uploads.

## Acceptance

- `npm test` and `npm run check:workspace` pass in this folder.
- Evidence: [Observatory tests](test) and [browser check](scripts/check-workspace.js).

## Freedom

Any implementation is permitted if it preserves these boundaries and passes the acceptance evidence.

## Non-goals

- Speed figures on the one page; Benchmark owns them.
- A second runtime, rankings, or uploads without a backend, consent and abuse handling.
