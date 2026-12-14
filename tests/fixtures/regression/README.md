# Public regression fixtures

This directory holds the **public** regression fixtures of KC-Learner.

Every fixture is fully synthetic. No fixture contains a real dataset, a real
checkpoint, a real learner / item / knowledge-component identifier, a private
project path, or an author absolute path. Every fixture can be redistributed
as part of the public repository.

* Index: [`manifest.json`](manifest.json)
* Public test entry point: `tests/test_public_regression_fixtures.py`
* Regeneration utility: `tools/regenerate_regression_fixtures.py`
* Narrative documentation: `docs/regression_validation.md`

## What a fixture contains

| Block | Meaning |
| --- | --- |
| `fixture_id`, `title` | Stable identity of the fixture. |
| `dataset_semantics` | `ednet_compatible` or `assistments_compatible`. |
| `model` | Model name, dimensions, and hyperparameters. |
| `execution` | The synthetic rows, the execution kind, the phase, and (for neural models) the deterministic weight construction. |
| `initial_state` | Explicitly specified synthetic initial ability / difficulty / residual state. |
| `comparison` | The numerical tolerance, the relative tolerance, and the dtype. |
| `provenance` | **Where the expected values come from.** See below. |
| `validation_scope` | Exactly which observable quantities the fixture pins down. |
| `expected` | The fixed expected outputs. Never regenerated during a test run. |

## Expected-output provenance

The `provenance.class` field is the authoritative statement of where the
`expected` block came from. It is one of:

| Class | Meaning | Independence |
| --- | --- | --- |
| `historical_private_reference` | A historical private reference implementation. **Not available in this repository.** | — |
| `public_release_reference` | The public KC-Learner release `v0.2.0`, commit `1a02bbb9b0d5775c230d087b51fcde2f82938378`, executed in an isolated Python process with a verified import origin. | Independent of the *current* tree, but **not** an independent mathematical proof and **not** parity with the private historical implementation. |
| `independent_mathematical_oracle` | The WP3.4 / WP3.5 independent scalar mathematical oracles (`tests/irt_mathematical_oracle.py`, `tests/arkt_mathematical_oracle.py`), which import no production module. | Genuinely independent of the production mathematics. |
| `current_implementation_snapshot` | The current working tree. | **Not** an independent reference. Detects regressions only. |

A `public_release_reference` fixture and an `independent_mathematical_oracle`
fixture answer different questions and must not be presented as the same kind
of evidence.

## Fixtures in this directory

| File | Model | Semantics | Provenance |
| --- | --- | --- | --- |
| `irt_ednet_compatible_streaming.json` | IRT | `ednet_compatible` | `independent_mathematical_oracle` |
| `ar_kt_ednet_compatible_ednet_token.json` | AR-KT (`ednet_token`) | `ednet_compatible` | `independent_mathematical_oracle` |
| `ar_kt_assistments_compatible_skill_mean.json` | AR-KT (`assistments_skill_mean`) | `assistments_compatible` | `independent_mathematical_oracle` |
| `historical_oov_aliasing_behavior_irt_ar_kt.json` | IRT + AR-KT | `assistments_compatible` | `public_release_reference` |
| `corrected_oov_neutral_difficulty_irt.json` | IRT | `assistments_compatible` | `independent_mathematical_oracle` |
| `corrected_oov_neutral_difficulty_ar_kt.json` | AR-KT | `assistments_compatible` | `independent_mathematical_oracle` |
| `corrected_oov_mixed_bundle_known_index_0.json` | IRT | `assistments_compatible` | `independent_mathematical_oracle` |
| `irt_checkpoint_continuation.json` | IRT | `ednet_compatible` | `public_release_reference` |
| `dkt_q_synthetic_trace.json` | DKT-Q | `ednet_compatible` | `public_release_reference` |
| `dkt_qc_synthetic_trace.json` | DKT-QC | `assistments_compatible` | `public_release_reference` |
| `dkvmn_q_synthetic_trace.json` | DKVMN-Q | `ednet_compatible` | `public_release_reference` |
| `dkvmn_qc_synthetic_trace.json` | DKVMN-QC | `assistments_compatible` | `public_release_reference` |

## The historical OOV fixture

`historical_oov_aliasing_behavior_irt_ar_kt.json` carries the fixture label
`historical_oov_aliasing_behavior`.

It **preserves** the confirmed historical defect OOV-01: in the evaluation
phase a problem-OOV row resolves to dense item index 0, which is also a
real known item, so the row reads that item's difficulty instead of a
neutral value.

The label is an evidence label only. It does **not** create a formal
protocol identity, and it does **not** mean the corrected protocol is
required to reproduce the defect. The corrected OOV protocol of the
follow-up work package *differs* from this fixture, and the difference must
be recorded as an intentional, documented protocol change rather than as a
regression.

The fixture's expected payload is **unchanged** by the OOV-01 correction,
and the public test entry point executes it under the historical execution
semantics explicitly.

## The corrected OOV fixtures

`corrected_oov_neutral_difficulty_irt.json`,
`corrected_oov_neutral_difficulty_ar_kt.json`, and
`corrected_oov_mixed_bundle_known_index_0.json` pin down the **corrected**
problem-OOV execution semantics:

- a problem-OOV row reads the fixed neutral difficulty `0.0` and reads no
  real item difficulty;
- the known item at dense index `0` keeps its own difficulty and its own
  item update;
- in a mixed bundle the problem-OOV row writes no item difficulty, so the
  known item at the same dense index keeps its own last-write-wins update;
- the learner ability update, the AR-KT anchor update, the knowledge
  component residual innovation, the knowledge component multiplicity, the
  missing-knowledge-component behaviour, and the metric exclusion are
  preserved.

Their expected values come from the test-local scalar oracles and carry the
provenance class `independent_mathematical_oracle`. They are **not** v0.2.0
reference behaviour.

## Regenerating the fixtures

The regeneration utility is a separate program. It is never imported by a
test and it never writes into this directory.

```bash
# Regenerate from the independent mathematical oracles.
python tools/regenerate_regression_fixtures.py \
    --source oracle \
    --output-dir /tmp/kclearner-fixtures-oracle

# Regenerate from an extracted public release tree.
python tools/regenerate_regression_fixtures.py \
    --source public_release \
    --output-dir /tmp/kclearner-fixtures-v020 \
    --reference-root /path/to/kclearner-v0.2.0/src

# Regenerate from the current working tree (NOT an independent reference).
python tools/regenerate_regression_fixtures.py \
    --source current \
    --output-dir /tmp/kclearner-fixtures-current
```

The utility never reads a real dataset, a real checkpoint, a private
project, or the network, and it never installs a dependency.
