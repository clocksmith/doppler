# Training Migrations

Schema versions and metrics fields that changed. Commands, workload capsules and
current support are in the [training handbook](training-handbook.md); run roots
and artifacts are in the [artifact policy](training-artifact-policy.md).

## Current Schema Baseline

- training command schema version is pinned to `1`
- workload-capsule schema version is pinned to `1`
- `trainingSchemaVersion` must be `1` for training flows

## Legacy Training Fields

- legacy training-only fields are valid only for `verify` with
  `"workload":"training"` and for `bench` with `"workload":"training"` and
  `"workloadType":"training"`
- `forceResumeReason`, `forceResumeSource`, and `checkpointOperator` still require
  `forceResume=true` on those flows

## Metrics Schema Migration Highlights

Objective-aware metrics schema includes explicit unions for
(`OBJECTIVE_SET` in `src/config/schema/training/training-metrics.schema.js`):

- `cross-entropy`
- `causal-lm-cross-entropy`
- `ul-stage1-joint`
- `ul-stage2-base`
- `kd`
- `triplet`

dopplerx 0.2.0 writes kebab-case values. The older snake_case spellings
(`cross_entropy`, `causal_lm_cross_entropy`, `ul_stage1_joint`,
`ul_stage2_base`) are still accepted in workload capsules: the workload loader
(`src/experimental/training/workloads.js`) maps them to kebab-case through
`src/config/legacy-enum-values.js` after reading the bytes.

Each objective requires its own field set and rejects incompatible stage and objective mixes.

Distill objective config fields are enforced as required payload fields:

- KD (`objective="kd"`): `distill_temperature`, `distill_alpha_kd`, `distill_alpha_ce`, `distill_loss_total`
- triplet (`objective="triplet"`): `distill_triplet_margin`, `distill_triplet_active_count`

Core replay context fields remain part of the metrics contract:

- `lr` / `effective_lr`
- `seed`
- `model_id`
- `runtime_profile`
- `kernel_path`
- `environment_metadata`
- `memory_stats`
- `build_provenance`

## Migration Guidance

- producers: emit required workload, checkpoint, eval, and artifact fields explicitly
- consumers: treat missing required fields as invalid payloads
- preserve deterministic content-hash semantics when introducing new fields
- prefer workload-capsule updates over new runtime-only flags
