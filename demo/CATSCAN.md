# CATSCAN: Browser Demo

Component: `doppler.demo`

Parent: [Doppler Repository](../CATSCAN.md)

## Target

No page of its own. Owner, 2026-12-13: "yes I'd rather have a single page, defaulting to the simplest demo that we will tune". `index.html` redirects to that page ([Observatory](../observatory/README.md), `/observatory/#model`), which owns model choice, saved models and precision comparison.

## Authority

- Owns the shared styles, recorded example, recording import and decoding, assets and shell manifest the one page and d4da load from here.
- Does not own a page, runtime algorithms, model facts or command semantics.

## Scope

- This folder. `demo.js` and modules only it imports are unreachable; delete them once d4da's publisher and the shell manifest move to the one page.

## Contracts

- Input: public package APIs.
- Output: files served under `/doppler/demo/`.

## Invariants

- Live code uses public package boundaries.
- Recorded samples keep their text and measurements together.
- The old address keeps landing on the one page.

## Acceptance

- `npm run demo:reachability:check` and `npm run demo:shell:check` pass. `test:demo:contract` and `test:demo:hardware` drive the retired page and fail against the redirect.
- Evidence: [demo tests](../tests/demo).

## Non-goals

- A second page or runtime implementation.

## Freedom

Any implementation is permitted if it preserves these boundaries and passes the acceptance evidence.
