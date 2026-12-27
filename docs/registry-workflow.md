# Registry Workflow

This page covers Hugging Face registry validation, publication, and derived catalog checks.

For the end-to-end promotion workflow across repo metadata, external-volume RDRR storage, and Hugging Face hosting, use [model-promotion-playbook.md](model-promotion-playbook.md).

## Architecture

Three surfaces, one direction:

1. **External volume** (`$DOPPLER_EXTERNAL_MODELS_ROOT/rdrr/`) — source of truth for RDRR artifact bytes and local complete artifact directories.
2. **`models/catalog.json`** (repo) — source of truth for repo-visible model registry metadata: labels, aliases, lifecycle, artifact identity, benchmark mapping, benchmark evidence citations, quickstart/demo visibility, and HF coordinates.
3. **HF `clocksmith/rdrr`** — published subset generated from approved catalog entries and verified artifact directories.

`src/config/revocation-registry.json` is a deny-only overlay on these surfaces.
It can make a previously available identity unusable, but it cannot rewrite the
artifact facts owned by the external volume or catalog.

```
External volume scan → artifact-identity inventory (what's physically on disk)

models/catalog.json (repo model registry)
  ↓ cross-validated against artifact identity
  ↓ filtered + published to
HF registry/catalog.json
```

For the full layer map, use
[`developer-guides/config-source-of-truth.md`](developer-guides/config-source-of-truth.md#model-registry-management).

## Validate catalog and hosted registry

Run the full catalog check before release, before demo deploy, and after any hosted catalog change:

```bash
npm run ci:catalog:check
```

This runs:
- `npm run support:matrix:check`
- `npm run support:inventory:check`
- `npm run registry:hf:check`

Run `npm run revocations:check` in the same release workflow. A matching
revocation requires the catalog runtime lifecycle to be `revoked`, disables
quickstart and demo visibility, and withdraws claimable downstream rows. See
[Model and Artifact Revocation](revocation.md).

Model IDs and aliases are arguments to the single registry-driven command:

```bash
npm run verify -- qwen3-0.8b
```

To run only the hosted registry validation:

```bash
npm run registry:hf:check
```

To probe live hosted manifests and sidecars as well:

```bash
npm run registry:hf:probe
```

Validation guarantees:
- every approved hosted entry has `hf.repoId`, `hf.revision`, and `hf.path`
- every approved hosted entry carries artifact identity metadata:
  `sourceCheckpointId`, `weightCapsuleId`, `manifestVariantId`,
  `artifactCompleteness`, `runtimePromotionState`, and `weightsRefAllowed`
- the remote registry does not contain extra models outside the approved canonical hosted set
- remote registry metadata matches the approved canonical hosted set
- documented remote-only registry drift must be listed in `tools/policies/hf-registry-remote-drift-allowlist.json`

`npm run registry:hf:probe` additionally verifies:
- the remote manifest resolves
- the remote manifest artifact identity matches the approved catalog entry
- each manifest declares shard filenames, positive sizes, and digests
- required sidecars such as tokenizer and tensor metadata resolve

Before a release, and after publishing a manifest or adding a required field, also run:

```bash
npm run registry:by-name:published
```

It downloads the published manifest of every model that `load()` offers by name, or that the
catalog calls verified, and sends it through the real load path as far as the tokenizer, without a
GPU or weights. It fails when one is refused, or when its weight digests differ from the SHA-256
that the hub lists. Digests that cannot be compared fail a model offered by name, unless the
script names that exact manifest as an exception; for the others they are listed. It does not show
that a model answers well. It needs the network, so CI does not run it.

## Audit external volume artifact identity

After adding or removing models on the external volume:

```bash
npm run artifact-identity:inventory -- --root $DOPPLER_EXTERNAL_MODELS_ROOT/rdrr --json --pretty
npm run artifact-identity:check -- --root $DOPPLER_EXTERNAL_MODELS_ROOT/rdrr
```

This scans manifests, shards, `weightsRef` links, catalog entries, and identity
metadata without creating another registry file.

## Publish a hosted model to Hugging Face

The catalog fields the tool requires before it uploads anything are the
promotion gate in
[Model Promotion Playbook](model-promotion-playbook.md#7-verify-the-publish-tool-gate-before-publishing).

Publish a canonically approved artifact directory and rebuild the remote `clocksmith/rdrr` registry from the approved hosted set in one workflow:

```bash
npm run registry:publish:hf -- \
  --model-id translategemma-4b-it-q4k-ehf16-af32 \
  --local-dir "$DOPPLER_EXTERNAL_MODELS_ROOT/rdrr/translategemma-4b-it-q4k-ehf16-af32"
```

The publish workflow:
1. reads the model entry from `models/catalog.json` and checks the promotion gate
2. stages `manifest.json` and `origin.json` from the manifest directory, and
   links every other file (shards, tokenizer, tensor metadata) from the shard
   directory
3. uploads the staged artifact and captures the artifact commit SHA
4. rebuilds `registry/catalog.json` from the approved catalog subset, pinning the just-published revision
5. verifies the published manifest resolve URL
6. writes the new `hf.revision` back to `models/catalog.json`

Source directories (`buildArtifactUploadPlan()` in `tools/publish-hf-registry-model.js`):

| Source | Flag | Default |
| --- | --- | --- |
| Manifest directory (`manifest.json`, `origin.json`) | `--local-dir <dir>` or `--local-root <root>` (`<root>/<model-id>`) | `models/local/<model-id>` (repo-local cache) |
| Shard directory (all other files) | `--shard-dir <dir>` or `--shard-root <root>` (`<root>/<model-id>`) | `$DOPPLER_EXTERNAL_MODELS_ROOT/rdrr/<model-id>` |

`models/local/` is a non-authoritative developer cache (see
[models/GUIDE.md](../models/GUIDE.md)). For release publishing, pass
`--local-dir` pointing at the external-volume artifact so the manifest and the
shards come from the same canonical directory.

Dry run:

```bash
npm run registry:publish:hf -- \
  --model-id translategemma-4b-it-q4k-ehf16-af32 \
  --local-dir "$DOPPLER_EXTERNAL_MODELS_ROOT/rdrr/translategemma-4b-it-q4k-ehf16-af32" \
  --dry-run
```

Dry-run validates the local manifest and all manifest-declared artifact files before it prints the upload plan.
In a manifest-only dry run, `shardDir` is `null` in the output because shard
staging is skipped; a real manifest-only publish still fails unless
`manifest.weightsRef` is present and resolves.

### First publish (bootstrap)

Pass `--bootstrap` for an entry that has never been uploaded (`hf` has no
`revision` and `lifecycle.availability.hf` is `false`). The flag rejects any
entry whose `availability.hf` is not `false`, so it cannot be used for
republishes. On success the tool writes the new `hf.revision` into
`models/catalog.json` and sets `availability.hf` to `true`; later publishes
are normal republishes without the flag.

### Manifest-only `weightsRef` republish

When a kernel-ref swap or routing change regenerates only `manifest.json`, the
manifest must declare `weightsRef` to the already-hosted weight capsule and the
catalog entry must set `weightsRefAllowed: true`. Pass `--manifest-only`; the
tool uploads only manifest metadata, verifies the referenced weight-capsule
manifest digest and required artifact files before upload, rebuilds the hosted
registry, probes the published manifest, and verifies the referenced files again
at the published revision.

## Lane variants and weights-ref siblings

A single Q4K weight capsule can back multiple manifest variants — for example,
the f32-activation lane and a sibling f16-activation lane that reuses the
same shards. Two shapes are valid:

| Shape | `artifactCompleteness` | `weightsRefAllowed` | Manifest carries `weightsRef` | Publish flag |
| --- | --- | --- | --- | --- |
| Primary lane | `complete` | `false` | no | (default) |
| Manifest-only sibling | `weights-ref` | `true` | yes | `--manifest-only` |

Rules enforced across the catalog, the HF registry validator, and the
publish tool:

- Primary lanes publish shards alongside the manifest. Self-contained — a
  fresh client can fetch one URL and run.
- Manifest-only siblings publish `manifest.json` (and `origin.json` if
  present) only. Their `weightsRef` block points at a primary lane that
  must already be published in the same payload (matched by
  `weightCapsuleId`). Without the primary, the sibling is rejected at
  validation time and at publish time.
- The shapes are exclusive: `artifactCompleteness=complete` requires
  `weightsRefAllowed=false`, and `artifactCompleteness=weights-ref`
  requires `weightsRefAllowed=true`.

Publish a manifest-only sibling explicitly with `--manifest-only`:

```bash
npm run registry:publish:hf -- \
  --model-id gemma-4-31b-it-text-q4k-ehf16-af16 \
  --manifest-only
```

The demo surface follows the same rule: a weights-ref sibling is shown
only when its primary lane is itself demo-eligible in the same catalog
view (matched by `weightCapsuleId`). Removing the manifest-only sibling
from OPFS does not remove the shared weights — the demo copy reflects
this.

## Repair all approved hosted entries

If `clocksmith/rdrr` drifted behind the local catalog or manifest contract, first validate the exact repair set without uploading:

```bash
npm run registry:publish:hf:all -- \
  --local-root "$DOPPLER_EXTERNAL_MODELS_ROOT/rdrr" \
  --shard-root "$DOPPLER_EXTERNAL_MODELS_ROOT/rdrr" \
  --dry-run
```

After `hf auth login`, run the same command without `--dry-run` to republish every approved hosted artifact and rebuild `registry/catalog.json` after each successful upload.

`--all-approved` (what `registry:publish:hf:all` passes) accepts only
`--local-root` and `--shard-root`. Without `--local-root` it reads manifests
from `models/local/`, which is not a release source; do not publish from it.

## After publishing

The publish tool writes the published commit SHA back to `hf.revision` in `models/catalog.json`.
After publishing, regenerate the derived support matrix:

```bash
npm run support:matrix:sync
```

Then rerun:

```bash
npm run ci:catalog:check
```

## Demo surface rule

The live demo should only surface models that are actually fetchable from their published remote location.

Do not rely on implicit local or curated path fallback for hosted entries. If an entry is intended for the demo:
- the remote registry entry must resolve to a real hosted base URL
- the manifest must exist
- every shard referenced by the manifest must exist
