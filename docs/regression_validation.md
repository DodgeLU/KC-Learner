# Regression validation

This document describes how KC-Learner validates that its sequential
learning models still behave as they are supposed to behave, and — just as
importantly — **what kind of evidence each check actually provides**.

The scope of this document is *source-tree* usability. A fresh installed-state
verification (wheel / sdist) is out of scope here and belongs to the final
integration work package.

## 1. Purpose

Regression validation answers one question:

> Given a fixed synthetic input, does the current production execution path
> still produce the values that the project has committed to?

It is deliberately **not** a benchmark. It does not measure accuracy on real
EdNet or ASSISTments data, and it must never be presented as one. Its purpose
is to make the *mathematics and the execution semantics* of the models
auditable by any external user, without access to the author's private
historical implementation, the author's absolute paths, the author's real
data, or the author's private checkpoints.

## 2. Four kinds of expected-output provenance

The central design decision of this work package is that every committed
expected output declares **where it came from**. There are exactly four
provenance classes, and they are not interchangeable.

### 2.1 `historical_private_reference`

The expected output was produced by a historical private reference
implementation (the `project_c` research tree).

This label is only legitimate when the reference output has verifiable
provenance **and** the inputs and outputs are confirmed to be legally
redistributable.

**Status in this repository: `NOT_AVAILABLE`.**

The private historical project was not accessed while building these
fixtures. Consequently no fixture carries this label, and the public test
suite explicitly asserts that no fixture claims it. The historical
validation ranges that remain non-reproducible are listed in
[§9](#9-limitations).

### 2.2 `public_release_reference`

The expected output was produced by a **public** KC-Learner release.

For this work package the reference is:

| Item | Value |
| --- | --- |
| Release tag | `v0.2.0` |
| Full commit SHA | `1a02bbb9b0d5775c230d087b51fcde2f82938378` |
| Extraction | `git archive --format=zip` into an isolated temporary directory |
| Execution | a **separate** Python process whose `sys.path` starts with the release `src` directory, with `PYTHONPATH` cleared |
| Import-origin check | the reference process records `__file__` of every loaded `kclearner` module; the regeneration utility refuses the result if any module was loaded from outside the reference tree |

This class proves **matched public software behaviour**: that the current
revision still behaves like the public release under identical semantics and
configuration.

It does **not** prove:

- independent mathematical correctness (see §2.3), nor
- parity with the private historical implementation (§2.1).

The distinction matters: the public release was, at the time of publication,
believed to be consistent with the private historical implementation, but a
public release fixture may never be relabelled as private historical parity.

### 2.3 `independent_mathematical_oracle`

The expected output was produced by an **independent mathematical
computation** — a scalar oracle that states the model equations directly and
imports **no production KC-Learner module**.

The oracles in use are:

| Oracle | Specification | Work package |
| --- | --- | --- |
| `tests/irt_mathematical_oracle.py` | `docs/irt_mathematical_specification.md` | WP3.4 |
| `tests/arkt_mathematical_oracle.py` | `docs/arkt_mathematical_specification.md` | WP3.5 |

This is the strongest class available without the private historical
implementation. It validates the *mathematics*, not the historical
experiment.

### 2.4 `current_implementation_snapshot`

The expected output was produced by the current working tree.

This is a **regression detector only**. It is explicitly **not** an
independent correctness validation and **not** a historical reference
parity. Two snapshots with the same `pyproject` version are not the same
source identity, so a snapshot fixture also records a source fingerprint.

### 2.5 Summary

| Class | Independent of the current code? | Independent mathematically? | Parity with the private historical implementation? | Present here? |
| --- | --- | --- | --- | --- |
| `historical_private_reference` | yes | not necessarily | yes by construction | **no — `NOT_AVAILABLE`** |
| `public_release_reference` | yes | no | not established | yes (6 fixtures) |
| `independent_mathematical_oracle` | yes | **yes** | not established | yes (6 fixtures) |
| `current_implementation_snapshot` | no | no | not established | not used in this work package |

## 3. How the synthetic fixtures are constructed

The fixtures live in `tests/fixtures/regression/` and are plain, readable
JSON. Index: [`tests/fixtures/regression/manifest.json`](../tests/fixtures/regression/manifest.json).

Each fixture declares:

1. `fixture_id` and `title`.
2. `dataset_semantics` — `ednet_compatible` or `assistments_compatible`.
3. `model` — the model name, its dimensions, and its hyperparameters.
4. `execution` — the synthetic rows and the execution kind
   (`streaming`, `assistments_streaming`, `neural`, `streaming_checkpoint`,
   `neural_checkpoint`), plus the deterministic weight construction for the
   neural models.
5. `initial_state` — an explicitly written synthetic initial ability /
   difficulty / residual state, so that no fixture depends on a checkpoint.
6. `comparison` — the absolute and relative tolerances and the dtype.
7. `provenance` — the expected-output origin, see §2.
8. `validation_scope` — exactly which observable quantities the fixture pins.
9. `expected` — the fixed expected outputs.

The synthetic input deliberately exercises the situations that a regression
would hide in:

- several learners, several items, several knowledge components;
- single-KC, multi-KC, **duplicate KC**, and **missing KC** rows;
- several semantic bundles, including a bundle that contains the same item
  twice (which makes the last-write-wins item rule and the bundle order
  observable);
- correct and incorrect responses;
- a metric-masked interaction;
- an ASSISTments-compatible problem-OOV row.

All identifiers are fictional (`syn-…`, `assist17-syn…`).

For the neural models the weights are not stored in the fixture. They are
constructed by a deterministic, RNG-free lattice rule evaluated over the
sorted `state_dict` keys:

\[
v(n) = \frac{\bigl((n \cdot 37 + \text{seed} \cdot 101) \bmod 211\bigr) - 105}{1000}
\]

Because the rule is a pure function of the flat index, the resulting weights
are independent of the platform RNG, of the device, and of the order in which
PyTorch happens to allocate the parameters. The fixture records the seed and
the resulting canonical SHA-256 fingerprint.

## 4. Model and dataset-semantics coverage

| Model | Fixture | Dataset semantics | Provenance |
| --- | --- | --- | --- |
| IRT | `irt_ednet_compatible_streaming.json` | `ednet_compatible` | `independent_mathematical_oracle` |
| IRT | `irt_checkpoint_continuation.json` | `ednet_compatible` | `public_release_reference` |
| IRT + AR-KT | `historical_oov_aliasing_behavior_irt_ar_kt.json` | `assistments_compatible` | `public_release_reference` |
| IRT | `corrected_oov_neutral_difficulty_irt.json` | `assistments_compatible` | `independent_mathematical_oracle` |
| AR-KT | `corrected_oov_neutral_difficulty_ar_kt.json` | `assistments_compatible` | `independent_mathematical_oracle` |
| IRT | `corrected_oov_mixed_bundle_known_index_0.json` | `assistments_compatible` | `independent_mathematical_oracle` |
| AR-KT (`ednet_token`) | `ar_kt_ednet_compatible_ednet_token.json` | `ednet_compatible` | `independent_mathematical_oracle` |
| AR-KT (`assistments_skill_mean`) | `ar_kt_assistments_compatible_skill_mean.json` | `assistments_compatible` | `independent_mathematical_oracle` |
| DKT-Q | `dkt_q_synthetic_trace.json` | `ednet_compatible` | `public_release_reference` |
| DKT-QC | `dkt_qc_synthetic_trace.json` | `assistments_compatible` | `public_release_reference` |
| DKVMN-Q | `dkvmn_q_synthetic_trace.json` | `ednet_compatible` | `public_release_reference` |
| DKVMN-QC | `dkvmn_qc_synthetic_trace.json` | `assistments_compatible` | `public_release_reference` |

The two AR-KT residual update modes are covered by **separate** fixtures and
are deliberately **not** merged: `ednet_token` and `assistments_skill_mean`
have different residual update semantics, and a fixture that used one while
claiming the other would be meaningless.

### Observed quantities per model

| Model | Compared |
| --- | --- |
| IRT | per-row probability, learner ability `theta` before/after each bundle, global item difficulty `b` before/after each bundle, bundle run spans, the bundle mean-gradient rule, the last-write-wins rule for a repeated item, checkpoint continuation |
| AR-KT | as IRT, plus the per-KC residual `r_post` before/after each bundle, the bundle innovation `e_group`, the bundle mean `r_bar`, and the `k_c` token count with duplicate KC ids kept |
| DKT-Q / DKT-QC | per-row logit and probability, the pre-run hidden state, the final recurrent state per learner, the run segmentation, and the KC contribution checksum |
| DKVMN-Q / DKVMN-QC | per-row logit and probability, the pre-run value-memory read, the final value memory per learner, the run segmentation, and the attention / read / concept / memory checksums |

No production API was added to expose internal state. Where a model exposes no
directly observable internal state, the fixture compares only what is
legitimately observable, and the fixture's `validation_scope` says so.

## 5. Public test invocation

From the repository root, with the declared public dependencies installed:

```bash
python -m pytest tests/test_public_regression_fixtures.py -v
```

or, without pytest:

```bash
python -m unittest tests.test_public_regression_fixtures -v
```

The test needs no network access, no real dataset, no private checkpoint, no
private project, and no dependency installation beyond the declared public
dependency set.

The test **never regenerates** expected outputs. It loads the committed
`expected` blocks and compares them with the result of the current production
execution path.

## 6. Regeneration procedure

Regeneration lives in a separate program,
`tools/regenerate_regression_fixtures.py`, which:

- is **never imported by any test** (this is asserted by an AST-based test);
- refuses to write into `tests/fixtures/regression/`;
- requires an explicit `--output-dir` and refuses to overwrite an existing
  file unless `--force` is given;
- runs the reference source in a **separate Python process** and verifies the
  import origin of every loaded `kclearner` module;
- never reads a real dataset, a real checkpoint, a private project, or the
  network, and never installs a dependency.

```bash
python tools/regenerate_regression_fixtures.py --source oracle \
    --output-dir /tmp/kc-fixtures-oracle

python tools/regenerate_regression_fixtures.py --source public_release \
    --output-dir /tmp/kc-fixtures-v020 \
    --reference-root /path/to/kclearner-v0.2.0/src

python tools/regenerate_regression_fixtures.py --source current \
    --output-dir /tmp/kc-fixtures-current
```

`--source current` produces `current_implementation_snapshot` fixtures. Such
output is **not** an independent reference and must not be relabelled.

## 7. Numerical tolerance

The tolerances are fixed in each fixture's `comparison` block and are applied
by the shared comparison helper.

| Model family | `atol` | `rtol` | dtype |
| --- | --- | --- | --- |
| IRT / AR-KT | `1e-12` | `1e-12` | `float64` |
| DKT-Q / DKT-QC / DKVMN-Q / DKVMN-QC | `1e-06` | `1e-06` | `float32` |

Rationale:

- The IRT and AR-KT paths are pure `float64` scalar arithmetic with a fixed
  operation order, so a very tight tolerance is meaningful and was verified
  to be achievable (the observed maximum absolute difference across the
  whole fixture set is `0.0`).
- The neural paths are `float32` PyTorch computations. **Bitwise**
  reproducibility across PyTorch versions, across CPU and GPU backends, and
  across BLAS implementations is *not* asserted and is not achievable. The
  `1e-06` tolerance is set for a `float32` execution on CPU with deterministic
  inference.

No fixture contains a NaN or an Inf in its expected block.

### Detection sensitivity

The regression tests verify that the fixtures actually **detect** a wrong
implementation. Each case uses a test-local wrong candidate or a temporary
copy of a fixture; no production source file and no committed fixture file is
modified. The observed detection margins are:

| Representative regression | Detected | Observed maximum absolute difference | Tolerance |
| --- | --- | --- | --- |
| A prediction value is changed | yes | `0.5` | `1e-12` |
| The bundle / row order is changed | yes | `2e-2` | `1e-12` |
| The KC multiplicity is mishandled | yes | `5e-2` | `1e-12` |
| The state continuation is broken | yes | `1.995e-2` | `1e-12` |
| The historical OOV behaviour is changed | yes | `0.5` | `1e-12` |
| A neural prediction is changed | yes | `1.620e-1` | `1e-06` |
| The neural weight construction is changed | yes | `2.350e-1` | `1e-06` |

Every detected difference is many orders of magnitude larger than the
corresponding tolerance, so the fixtures are sensitive well beyond the noise
floor of their own arithmetic.

## 8. The OOV-01 defect, preserved on purpose, and its corrected counterpart

### 8.1 The historical fixture

The fixture `historical_oov_aliasing_behavior_irt_ar_kt.json` carries the
label `historical_oov_aliasing_behavior`.

It **preserves** the confirmed historical defect: in the evaluation phase, a
problem-OOV row resolves to dense item index 0, which is also a real known
item, so the row reads that item's difficulty instead of a neutral value.
The defect propagates into the learner ability, into the AR-KT residual, and
into the next metric-eligible known-item prediction.

The label is an **evidence label only**:

- it does **not** create a formal protocol identity;
- it does **not** assert that the behaviour is scientifically desirable;
- it does **not** require the corrected protocol to reproduce it.

The corrected OOV protocol produces a **different** result. That difference
is recorded as an intentional, documented protocol change — not as a
regression, and not by editing this fixture. The independent analytic
derivation of the aliasing chain is in
`tests/test_oov_01_synthetic_causal.py` and in
`wp3_evidence/wp3_5/oov_01_synthetic_causal_evidence.json`.

The **expected payload of this fixture is unchanged**. Its file digest and
its expected-block digest are the same before and after the OOV-01
correction, and the public test entry point executes it under the
**historical** execution semantics explicitly.

### 8.2 The corrected fixtures

Three corrected fixtures were added:

| Fixture | What it pins down |
| --- | --- |
| `corrected_oov_neutral_difficulty_irt.json` | IRT: a problem-OOV row reads the fixed neutral difficulty `0.0` while the real item at dense index `0` keeps its own non-zero difficulty. |
| `corrected_oov_neutral_difficulty_ar_kt.json` | AR-KT: the same neutral-difficulty read, together with the preserved `assistments_skill_mean` residual innovation tracking. |
| `corrected_oov_mixed_bundle_known_index_0.json` | IRT: a train-phase bundle that contains both the known item at dense index `0` and a problem-OOV row at the same dense index — the known item keeps its own item update and the problem-OOV row writes nothing. |

All three carry the provenance class **`independent_mathematical_oracle`**.
Their expected values are produced by the test-local scalar oracles
(`tests/irt_mathematical_oracle.py`, `tests/arkt_mathematical_oracle.py`),
which import **no production KC-Learner module**. They are therefore not a
record of the current implementation output.

They are **not** labelled as v0.2.0 reference behaviour, and they are not a
claim about predictive performance.

### 8.3 IDX-01: negative-index boundary validation

IDX-01 records that a negative dense index would silently alias the **last**
element of a NumPy array instead of failing. The correction adds a fail-fast
guard at the public validation boundary:

- a negative `student_idx`, `problem_idx`, or KC index is rejected when the
  execution row is constructed;
- a positive out-of-range index is rejected before a bundle is executed;
- the legitimate sentinel values are **preserved**: the missing-KC
  representation is an empty tag tuple, the missing-item representation is
  the explicit `is_problem_oov` marker, and `group_id = -1` remains valid
  because it is not used as an array index.

The guards do not change the model mathematics, the knowledge-component
multiplicity, the missing-KC behaviour, the OOV behaviour, or any historical
execution result.

### 8.4 Status

- OOV-01 **implementation**: corrected under the explicit identifier
  `problem_oov_neutral_difficulty_v1`, with the historical behaviour
  preserved and selectable under
  `legacy_problem_oov_sentinel_aliasing_v1`.
- OOV-01 **real-data impact**: `NOT_MEASURED`. No real dataset was read.
- IDX-01: resolved at the public validation boundary.

## 9. Limitations

### 9.1 Private historical validation ranges that remain non-reproducible

The historical integration suite compares the current implementation against
the private historical implementation on real data and against private
checkpoints. Those comparisons are, by construction, **not** reproducible by
an external user, and this work package does not and cannot make them so.

Concretely, the following historical validation ranges remain dependent on the
private project, on real data, or on private checkpoints, and therefore have
**no** public fixture:

- the EdNet dev5000 IRT / AR-KT parity against `project_c/models/ednet_art_kt.py`;
- the EdNet dev5000 DKT-Q / DKT-QC seed-42 checkpoint parity;
- the EdNet dev5000 DKVMN-Q / DKVMN-QC seed-42 checkpoint parity;
- the formal EdNet dev5000 train-only checkpoint parity for IRT and AR-KT;
- the ASSISTments MAIN_V1 index identity and VALID checkpoint parity for
  IRT, AR-KT, DKT-Q, DKT-QC, DKVMN-Q, and DKVMN-QC;
- the EdNet 50k pilot filename / hash identity;
- the EdNet corrected dev5000 split membership against the legacy identity.

A future, separately approved extraction of **synthetic-only** reference
outputs from the private implementation could close some of these ranges.
That extraction is **not** performed here.

### 9.2 Scope of the neural fixtures

The neural fixtures validate the **inference** path of DKT-Q, DKT-QC,
DKVMN-Q, and DKVMN-QC on a small synthetic sequence with deterministic
weights. They do **not** validate the training loop, the checkpoint
selection criterion, or the trained-model accuracy. Training and the public
backend parity study belong to later work packages.

### 9.3 Platform and dependency limits

- The `float64` tolerances were verified on CPython 3.10 with the declared
  dependency set, on CPU.
- The `float32` neural tolerances assume a CPU execution with deterministic
  inference and dropout disabled. A GPU backend or a different BLAS may
  produce differences above `1e-06`; such a result must be reported as an
  environment difference, not silently relaxed.
- The reference and the current tree were compared under **matched**
  execution semantics: same synthetic input, same vocabulary and dense index
  mapping, same initialization, same hyperparameters, same seeds, same
  device (CPU), same dtype, same weights, same prediction target, same bundle
  ordering, same KC multiplicity, same missing-KC behaviour, same phase
  behaviour, same metric eligibility, and same OOV behaviour.

## 10. Relationship to the other evidence files

| File | Relationship |
| --- | --- |
| `wp3_evidence/wp3_4/wp3_4_independent_irt_oracle_evidence.json` | The WP3.4 IRT oracle evidence. Unchanged by this work package. |
| `wp3_evidence/wp3_4/wp3_4_evidence_errata.json` | Wording corrections to the WP3.4 evidence. The original file is unchanged. |
| `wp3_evidence/wp3_5/wp3_5_independent_arkt_oracle_evidence.json` | The WP3.5 AR-KT oracle evidence. |
| `wp3_evidence/wp3_5/oov_01_synthetic_causal_evidence.json` | The OOV-01 analytic causal evidence. |
| `wp3_evidence/wp3_6/wp3_6_public_regression_fixtures_evidence.json` | The evidence record of the public regression fixture work package. |
| `wp3_evidence/wp3_6_r/wp3_6_r_oov_semantics_correction_evidence.json` | The evidence record of the OOV-01 correction and the IDX-01 boundary validation. |
