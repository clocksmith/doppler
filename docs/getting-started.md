# Doppler Getting Started

Doppler is a JavaScript library for local model execution through WebGPU.
Start with a published package and an obtainable model; model preparation,
qualification, and benchmarking are separate engineering workflows.

## Published first run

This guide pins `dopplerx@0.2.16`. Notes for each version are in the
[changelog](../CHANGELOG.md); published versions are in the
[npm package history](https://www.npmjs.com/package/dopplerx?activeTab=versions).
The pinned quickstart includes the
`qwen3-0.8b-text` alias for the hosted Qwen 3.5 0.8B text model:

```sh
npx --yes --package dopplerx@0.2.16 dopplerx --help
npx --yes --package dopplerx@0.2.16 dopplerx --list-models
npx --yes --package dopplerx@0.2.16 dopplerx --model qwen3-0.8b-text --prompt "Describe WebGPU briefly"
```

Use Node 22 (what CI and qualified runs use) and a working WebGPU provider; the
package declares no `engines` minimum and older Node versions are untested. The published package has
optional native provider dependencies; JavaScript does not remove host GPU,
driver, or native installation requirements. A provider error needs an explicit
supported configuration, not a silent CPU or cloud fallback. Browser use requires
a WebGPU-capable browser; browser and Node qualification are separate.

The model needs a GPU that allows a 143,032,320-byte storage buffer binding. On a
device limited to 128 MiB, use `--model gemma3-270m`.

The package's registry pins model revision
`d18e62cafc7309efe93022b9bcb8a04e5c1cd35e`. The seven hosted weight shards total
436,311,040 bytes, plus tokenizer, manifest, package, and cache overhead.
This guide makes no fresh physical inference, minimum-memory, or
offline-reopening qualification claim. See the [model evidence](model-support-matrix.md) for exact support
scope. First execution downloads model assets. Retain required assets before
expecting offline operation.

## Package name

The package was published as `doppler-gpu` up to 0.7.x (last 0.7.8) and is now
`dopplerx`, whose version numbering restarts at 0.1. Install and import
`dopplerx`.

Every `doppler-gpu` version is deprecated on npm. `doppler-gpu` 0.8.0 contains no
runtime: it depends on `dopplerx`, re-exports each of its subpaths, and prints a
deprecation warning on import and from its `doppler-gpu` command. It exists so
that `npm install doppler-gpu` no longer installs the old runtime. Versions
0.7.8 and earlier are the former runtime itself. Its source is generated into
`packages/doppler-gpu` by `npm run forward:doppler-gpu:sync`.

`dopplerx` still ships a `doppler-gpu` command for the quickstart; it is kept for
old scripts and will be removed in a later release. Models downloaded under the
former cache directory, `~/.cache/doppler-gpu/models`, are moved to
`~/.cache/dopplerx/models` the first time they are used. Older text that names
`doppler-gpu` versions or subpaths describes the former package.

## Embed the published compatibility path

Install the exact release:

```sh
npm install --save-exact dopplerx@0.2.16
```

The shortest embedding path is `dopplerx/compat`, the manifest-loading
[compatibility facade](api/compat.md). It is tier `experimental` in the
[subsystem support matrix](subsystem-support-matrix.md); the primary
application surface is the [signed Run API](api/root.md) (`dopplerx/host`),
which opens signed Capsules under application-supplied trust.

```js
import { dr } from 'dopplerx/compat';

const session = await dr.open('qwen3-0.8b-text');
try {
  console.log(await session.generate('Describe WebGPU briefly'));
} finally {
  await session.close();
}
```

Keep sessions open across requests when appropriate and close them at
application shutdown. The [signed Run API](api/root.md), [choice scoring](api/choice-scoring.md), and
[resident partitions](distribution/resident-partition-execution.md) have their
own version, model, and host qualification boundaries. Consult those contracts
before using them. Applications own prompts, policy, trust, updates, and
presentation; Doppler owns loading and execution lifecycle.

## Retained search starter

The [0.1.1 search starter](../examples/document-search/README.md) demonstrates
embedding/reranking with resident sessions and application-owned indexing. Its
fresh-install signed eligibility ended September 28, 2026, 00:55:40.930 UTC.
Treat it as a versioned example until metadata and delivery are renewed; do not
change signed historical bytes or imply that existing installed acceptance
qualifies fresh installation. Its [Node guide](../examples/document-search/NODE.md)
and [retained receipts](../artifacts/document-search-maintenance-2026-09-26/README.md)
have separate host scopes.

## Next steps

- [API index](api/index.md): select operations qualified for your model and host.
- [Current priorities](../GOALS.md#current-priorities): one maintained implementation.
- [Engineering workflows](developer-guides/library-engineering-workflows.md):
  repository setup, conversion, verification, and benchmark commands.
- [Operations](operations.md): diagnostics and failure handling.
- [Performance and sizing](performance-sizing.md): measured limits and host requirements.
