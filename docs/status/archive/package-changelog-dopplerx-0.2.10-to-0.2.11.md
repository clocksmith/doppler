# DopplerX 0.2.10 and 0.2.11 changelog

Moved out of the runtime archive. Current notes are in the root `CHANGELOG.md`.

## DopplerX 0.2.11 (2026-12-07)

- Accept per-request thinking controls, advertise supported thinking capabilities,
  and report the applied setting as `thinkingApplied`.
- Reject TurboQuant production mode until the observed first-token divergence
  is fixed. The default ordinary KV path is unchanged.
- Finish the rename from `doppler-gpu`. The Node quickstart cache moves to
  `~/.cache/dopplerx/models`; a complete model under `~/.cache/doppler-gpu/models`
  is moved there on first use instead of downloaded again. `doppler-serve`
  receipts report `runtime: 'dopplerx'` and `runtimePath: 'dopplerx.chatText'`
  (receipts recorded before the rename still validate). The `doppler-gpu` command
  remains as a deprecated alias.
- Add `packages/doppler-gpu`, the 0.8.0 forwarding release of the former package
  name: it depends on `dopplerx`, re-exports every subpath, and warns on import
  and from its command. Every `doppler-gpu` version is deprecated on npm.

## DopplerX 0.2.10

- Unify thinking prompt behavior and enforce the Inkling text prefill setting
  when thinking is off.
