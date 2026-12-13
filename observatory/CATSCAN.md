# CATSCAN: Observatory

Component: `doppler.observatory`

Parent: [Doppler Repository](../CATSCAN.md)

## Target

Doppler's one public page. Owner, 2026-12-13: "yes I'd rather have a single page, defaulting to the simplest demo that we will tune" (supersedes 2026-12-12; [README](README.md#who-it-is-for)). First view: chosen model, prompt, Send/Stop, streamed answer; models and precision behind the Model chip; views behind Look inside.

## Authority

- Owns the one page, the Benchmark page, the saved-run format, views,
  signal math and benchmark-result comparison.
- Does not own runtime algorithms, inspection capture or model facts.

## Scope

- `public/`, `config/`, `server/`, `scripts/` and `test/` in this folder.

## Contracts

- Input: the public runtime API (`dr` model listing, loading and removal,
  `inspect`, `loadRuntimeProfile`) from `/doppler/src/`; the demo's styles and
  recorded example from `/doppler/demo/`.
- Output: user-visible runs, `doppler.observatory.run/v1` files and
  device-benchmark result files.

## Invariants

- Views show only what a run recorded; gaps are marked.
- Answer and benchmark-result comparisons stay separate.
- Instrumented runs are never speed measurements.
- The first view shows only the prompt, Send/Stop, the Model chip and the answer.
- Saved runs from earlier versions keep opening; retired addresses redirect.
- Nothing uploads.

## Acceptance

- `npm test` and `npm run check:workspace` pass in this folder.
- Evidence: [Observatory tests](test) and [browser check](scripts/check-workspace.js).

## Freedom

Any implementation is permitted if it preserves these boundaries and passes the acceptance evidence.

## Non-goals

- Speed figures on the one page; Benchmark owns them.
- A second runtime, rankings, or uploads without a backend, consent and abuse handling.
