# Add a Built-In Chat Template Formatter

## Goal

Add a new built-in chat template type that can be referenced by `manifest.inference.chatTemplate.type`.

## When To Use This Guide

- The model needs a prompt format that the built-in registry does not already support.
- You want the formatter to be part of Doppler's reusable template set.

## Blast Radius

- JS + type declarations + tests

## Required Touch Points

- `src/inference/pipelines/text/generator/request/chat-format.js`
- `src/inference/pipelines/text/generator/request/chat-format.d.ts`
- `src/inference/pipelines/text/initialization/init-chat-templates.js` (single-turn delegation via `formatChatMessages`)
- `src/inference/pipelines/text/initialization/init-chat-templates.d.ts`
- If you expose a named helper on the provider surface:
  `src/client/model-host/model-session.js`
  `src/client/model-host/model-session.d.ts`
  `src/client/doppler-api.js`
  `src/client/doppler-api.d.ts`
- A conversion config or test fixture that uses the new template key
- A targeted test under `tests/`

## Recommended Order

1. Implement the formatter in `src/inference/pipelines/text/generator/request/chat-format.js`.
2. Register the new key in `CHAT_FORMATTERS` (and wire `PROMPT_TEMPLATES` in `src/inference/pipelines/text/initialization/init-chat-templates.js` through `formatChatMessages` so single-turn string prompts stay aligned).
3. Update `chat-format.d.ts`, `init-chat-templates.d.ts`, and any provider exports you want to keep public.
4. Point a conversion config or test case at the new template key.
5. Add tests for supported roles, rejected roles, and output shape.

## Verification

- Focused non-GPU test: `node tools/run-node-tests.js tests/integration/generation-surface-contract.test.js` (`npm test` / `test:unit` opens no GPU device; `npm run test:unit:webgpu` runs the tests that do)
- Run one debug pass or direct formatter call with multi-turn messages and inspect the exact emitted prompt

## Common Misses

- Registering the formatter in JS but forgetting the `.d.ts` updates.
- Forgetting the provider export when following an existing public formatter pattern.
- Silently dropping unsupported roles instead of throwing an explicit error.
- Not re-converting artifacts whose manifests should now carry the new template type.

## Related Guides

- [02-assign-chat-template.md](02-assign-chat-template.md)
- [03-model-family-config.md](03-model-family-config.md)

## Canonical References

- `src/inference/pipelines/text/generator/request/chat-format.js`
- `src/inference/pipelines/text/generator/request/chat-format.d.ts`
- `tests/integration/qwen-chat-template.test.js`
- `tests/integration/gemma4-chat-template.test.js`
- `tests/inference/glmocr-chat-format-contract.test.js`
