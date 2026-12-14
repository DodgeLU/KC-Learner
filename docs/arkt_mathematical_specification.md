# AR-KT mathematical specification

This file states the mathematics of the AR-KT model that KC-Learner bundles,
and it describes how that mathematics is verified independently of the
implementation.

The scope is the AR-KT family: the IRT anchor plus a learner-specific
knowledge-component residual. The neural models, the predictive benchmarks,
and the scientific protocol decisions are out of scope.

Everything in this file was checked against the source in
`src/kclearner/models/streaming.py`, `src/kclearner/models/ar_kt.py`,
`src/kclearner/models/state.py`, and
`src/kclearner/data/adapters/assistments2017.py`. The verification is the
test module `tests/test_arkt_mathematical_oracle.py` together with its
independent reference implementation `tests/arkt_mathematical_oracle.py`, and
the separate OOV-01 module `tests/test_oov_01_synthetic_causal.py`.

The corrected problem-OOV execution semantics of section 9.5 is verified
separately by `tests/test_oov_01_corrected_semantics.py` (both residual
update modes), `tests/test_oov_01_protocol_identity_integration.py`
(protocol identity and selection), and
`tests/test_idx_01_index_boundaries.py` (index boundary validation). The two
corrected AR-KT regression fixtures carry the provenance class
`independent_mathematical_oracle`.

The IRT anchor is specified separately in
`docs/irt_mathematical_specification.md`. This file restates only what the
AR-KT model adds to, or changes in, that anchor.

## 1. Model scope

KC-Learner bundles two deterministic psychometric baselines:

| Model | Family | Knowledge-component aware | Headline probability |
| --- | --- | --- | --- |
| `irt` | `irt` | no | `p_global` |
| `ar_kt` | `ar_kt` | yes | `p_art` |

The AR-KT model is the IRT anchor plus a **learner-specific knowledge
component residual**. The residual is stored per `(learner, KC)` pair, it is
initialized to zero, and it decays toward the current innovation.

There is no time decay. The EdNet runtime forces `use_time=False`, and the
model factory rejects an AR-KT recipe with `use_time` true.

There is no neural component, no attention, and no sequence encoder.

## 2. Notation

| Symbol | Meaning |
| --- | --- |
| `u` | learner index |
| `i` | item index |
| `c` | knowledge-component (KC) index |
| `y` | observed response, `1` for correct and `0` for incorrect |
| `theta_u` | learner ability of learner `u` |
| `b_i` | item difficulty of item `i` |
| `r[u, c]` | residual of learner `u` on knowledge component `c` |
| `p_g` | global (anchor) predicted probability |
| `p_a` | residual-augmented (headline) predicted probability |
| `eta_theta` | `theta_lr`, the learner ability learning rate |
| `eta_b` | `b_lr`, the item difficulty learning rate |
| `lambda_theta` | `theta_l2`, the learner ability L2 coefficient |
| `lambda_b` | `b_l2`, the item difficulty L2 coefficient |
| `eta_r` | `eta_r`, the residual learning rate |

The frozen default hyperparameter values are:

```text
eta_r             0.20
theta_lr          0.05
b_lr              0.02
theta_l2          1e-4
b_l2              1e-4
learn_b           true
freeze_global_in_eval  true
```

The ASSISTments MAIN_V1 recipe additionally sets
`residual_update = "assistments_skill_mean"`. The EdNet recipe sets
`residual_update = "ednet_token"`.

## 3. State and initialization

| State | Shape | Meaning | Scope |
| --- | --- | --- | --- |
| `theta` | `(n_learners,)` | learner ability | learner-specific |
| `b` | `(n_items,)` | item difficulty | global, shared by all learners |
| `r_post` | `(n_learners, n_skills)` | KC residual | learner-specific |
| `r_seen` | `(n_learners, n_skills)` | whether the KC was ever updated | learner-specific |
| `last_r_update_ts` | `(n_learners, n_skills)` | last update timestamp; persistence bookkeeping only, see section 3.1 | learner-specific |

`theta` and `b` are initialized to `0.0`. `r_post` is initialized to `0.0`.
`r_seen` is initialized to `False`. `last_r_update_ts` is initialized to
`-1`.

The initial state is therefore the neutral state, not a fitted state.

### 3.1 `last_r_update_ts` is persistence bookkeeping, not a model term

`last_r_update_ts[u, c]` records the timestamp of the most recent update
to the residual of learner `u` on knowledge component `c`. Its role must
be stated precisely, because the name suggests a temporal dynamic that the
model does not have.

**What it is.** A per-`(learner, KC)` bookkeeping field, written
immediately after the corresponding `r_post[u, c]` write, in the same
statement block. It is carried in the native checkpoint so that a
restored model reports the same state it was saved with.

**What it is not.** It does **not** participate in any mathematical
update:

| Question | Answer |
| --- | --- |
| Is it read anywhere in the prediction path? | **no** — there is no read site in the production source |
| Does it influence `p_art` or `p_global`? | **no** |
| Does it influence `theta` or `b`? | **no** |
| Does it influence the KC residual `r_post`, the mean residual `r_bar`, or any KC residual contribution? | **no** |
| Is there an actual time-decay computation anywhere? | **no** — time decay is not implemented; the EdNet runtime forces `use_time=False` and the model factory rejects an AR-KT recipe with `use_time` true |

The residual update itself is `r_post[u, c] <- (1 - eta_r) * r_prev +
eta_r * innovation`. The factor `(1 - eta_r)` is a fixed learning-rate
weight, **not** a function of elapsed time. No timestamp enters it.

The two writes in the production source are the only writes:

* the corrected-EdNet group branch, which stamps the bundle timestamp
  after the group residual update;
* the ASSISTments MAIN_V1 branch, which stamps the bundle clock after the
  per-skill residual update.

**Verification scope.** The field is verified as **checkpoint
persistence and restore**: the native checkpoint round-trip test asserts
that `last_r_update_ts` is byte-for-byte equal between a running model
and its restored copy, and the legacy-checkpoint loader test asserts that
a stored array is restored exactly. These are **persistence** claims.

The field is **not** claimed to be validated by an independent
mathematical oracle, because it has no mathematical role to validate. It
is explicitly **not** presented as a verified temporal-dynamics term, and
it must not be cited as evidence that the model implements a time-decayed
residual.

## 4. Prediction equation

### 4.1 Global logit and probability

The AR-KT model inherits the global logit of the IRT anchor:

```text
z_g = theta_u - b_i
p_g = sigmoid(z_g)
```

### 4.2 Residual contribution

For a row whose knowledge-component annotation is the tuple
`tags = (c_1, ..., c_m)`, the residual contribution is the **mean** of the
learner-specific residuals of the annotated components:

```text
r_bar = mean(r[u, c] for c in tags)
```

Two properties of this definition are part of the semantics and are not
implementation accidents:

1. **The multiplicity of a repeated component is kept.** A row annotated
   `(c, c, d)` contributes `r[u, c]` twice and `r[u, d]` once, so
   `r_bar = (2 * r[u, c] + r[u, d]) / 3`.
2. **An empty annotation yields `r_bar = 0.0`.**

### 4.3 Headline logit and probability

```text
z_a = z_g + r_bar
p_a = sigmoid(z_a)
```

The **headline** probability of AR-KT is `p_art`, which is `p_a`. The
implementation computes `p_a` from the same pre-bundle state as `p_g`, and
reports both in the row trace.

### 4.4 Numerically stable sigmoid

The implementation evaluates the sigmoid in two branches, one for `z >= 0`
and one for `z < 0`, both in float64:

```text
z >= 0:  p = 1 / (1 + exp(-z))
z <  0:  p = exp(z) / (1 + exp(z))
```

Both branches are exact at `z = 0`, where `p = 0.5`. There is no clipping of
the logit, no clipping of the probability, and no explicit bound on `theta`,
`b`, or `r`. The logistic function keeps `p` inside `[0, 1]` and does not
overflow for large `|z|`.

## 5. Knowledge-component aggregation semantics

### 5.1 Single KC

A row annotated with one component `c` uses

```text
r_bar = r[u, c]
```

### 5.2 Multi-KC

A row annotated with several **distinct** components uses the mean over
those components:

```text
r_bar = (r[u, c_1] + ... + r[u, c_m]) / m
```

The multi-KC case is not a sum. The number of annotated components changes
the magnitude of `r_bar` in a way that a sum-based aggregation would not
produce.

### 5.3 Duplicate KC and multiplicity

A row may repeat a knowledge component. The repetition is **not** a data
error and it is **not** deduplicated. The repeated token contributes its
residual repeatedly to the mean:

```text
tags = (c, c, d)  ->  r_bar = (r[u, c] + r[u, c] + r[u, d]) / 3
```

The canonical dataset keeps the repeated token in the `kc_ids` tuple, and
`DatasetValidator.report_duplicate_kc` lists such rows without changing
them.

The same multiplicity is carried into the residual-update count `k_c`
(section 6.3).

### 5.4 Missing KC

A row with no knowledge-component annotation has `r_bar = 0.0`, so

```text
z_a = z_g
p_a = p_g
```

No knowledge-component residual is read and none is written for that row.
Under the same parameter state and the same execution configuration, an
AR-KT run over rows with empty annotations is therefore mathematically
identical to an IRT anchor run over the same rows. The test module verifies
this equivalence on the learner ability, the item difficulty, the
probabilities, and the residual state.

### 5.5 The `assistments_skill_mean` restriction

The `assistments_skill_mean` residual rule requires **exactly one** knowledge
component per row. The implementation raises a `ValueError` when a row
carries more than one. This matches the MAIN_V1 dataset contract, in which
every in-vocabulary row carries exactly one skill.

## 6. Parameter update equations

### 6.1 The objective that `theta` and `b` descend on

The residual does **not** enter the `theta` and `b` gradients. Both are
updated on the global probability `p_g`, so the objective is the regularized
Bernoulli negative log-likelihood of the IRT anchor:

```text
J(theta_u, b_i) = -[ y log p_g + (1 - y) log(1 - p_g) ]
                  + 0.5 * lambda_theta * theta_u^2
                  + 0.5 * lambda_b * b_i^2
```

with analytic gradients

```text
dJ/dtheta_u = (p_g - y) + lambda_theta * theta_u
dJ/db_i     = (y - p_g) + lambda_b * b_i
```

For a **single interaction**, the learner ability step and the item
difficulty step of that interaction are exact gradient-descent steps on this
objective:

```text
theta_u <- theta_u + eta_theta * [ (y - p_g) - lambda_theta * theta_u ]
b_i     <- b_i     + eta_b     * [ (p_g - y) - lambda_b * b_i ]
```

The L2 penalty is applied to the **pre-update** parameter value. The
coefficients are the coefficients of `0.5 * lambda * parameter^2`, so their
gradient is `lambda * parameter`, and the penalty is equivalent to a
Gaussian prior with precision `lambda`.

### 6.2 The knowledge-component residual update is not a gradient step

The residual update is an **innovation-tracking** rule, not a descent step
on `J`. It has no L2 term, no gradient, and no objective that it descends.

For the `ednet_token` rule, with `e_group` the mean innovation of the bundle
and `k_c` the total number of times concept `c` occurs in the bundle:

```text
e_group = mean_j(y_j - p_g,j)

r[u, c] <- (1 - eta_r) * r[u, c] + eta_r * (e_group / k_c)
```

Three points are part of the semantics:

1. `e_group` is computed on the **global** probability `p_g`, not on the
   headline probability `p_a`. The residual therefore does not feed back
   into its own innovation.
2. `k_c` is the **total** count of concept `c` in the bundle, including
   repetitions inside one row and repetitions across rows of the bundle.
3. The residual is learner-specific. A learner who never answered a concept
   keeps `r[u, c] = 0`.

For the `assistments_skill_mean` rule, one skill per row:

```text
e_skill[c] = mean over the rows j carrying skill c of (y_j - p_g,j)

r[u, c] <- (1 - eta_r) * r[u, c] + eta_r * e_skill[c]
```

The two rules differ numerically. The `ednet_token` rule divides the
**bundle-level** mean innovation by the total concept count. The
`assistments_skill_mean` rule divides the **concept's own** summed error by
the number of rows carrying that concept. On a bundle where two rows carry
the same concept and both are correct, `ednet_token` produces
`0.20 * 0.5 / 2 = 0.05` while `assistments_skill_mean` produces
`0.20 * 0.5 = 0.10`.

### 6.3 The residual update in a bundle

The residual update is performed **once per bundle**, after every row of the
bundle has been predicted. The bundle-level quantities are:

```text
e_group = mean_j(y_j - p_g,j)        over all rows of the bundle
k_c     = total count of concept c     over all rows of the bundle
```

and the update applies to every concept that appears in the bundle, whether
or not that concept appeared in every row.

### 6.4 Regularization in a bundle

The L2 penalty on `theta_u` is applied **once** to the pre-bundle
`theta_u`, together with the bundle-mean data gradient:

```text
theta_u <- theta_u + eta_theta * [ mean_j(y_j - p_g,j) - lambda_theta * theta_u ]
```

The L2 penalty on `b_i` is applied to the pre-bundle `b_i` of the row that
determines the item update (section 7.2).

## 7. Bundle-level prediction and state-transition semantics

A **bundle** is the set of rows that share one learner and one group id. The
streaming walker flushes a bundle when either `(learner, group)` changes.

### 7.1 Shared pre-bundle prediction

Every row of one bundle is predicted from the state that existed **before**
the bundle was committed:

```text
z_g,j = theta_u(pre) - b_i,j(pre)
r_bar,j = mean of r[u, c](pre) over the annotated components
z_a,j = z_g,j + r_bar,j
```

There is no re-prediction inside the bundle. This differs from a row-wise
predict-then-update execution, in which each row is predicted from the state
left behind by the previous row of the same bundle. The two executions are
numerically different whenever the bundle changes the state, so the contract
is observable. The test module contains a test-local row-wise double and
records the numerical difference.

### 7.2 The item difficulty update convention

For each item that appears in the bundle:

```text
b_i <- b_i + eta_b * [ (p_g,j - y_j) - lambda_b * b_i ]
```

where `j` is the **last row of that item inside the bundle**. The
implementation writes the whole bundle's item update as one vectorized
NumPy write, so when an item appears more than once in one bundle, only the
last occurrence of that item determines the update.

This is a **last-write-wins execution convention**, not a sum and not a mean
over the rows of that item, and it is not claimed to be a theoretically
optimal gradient aggregation.

Because of this rule, the row order inside one bundle is part of the
semantics. The specification does not claim permutation invariance within a
bundle, and the test module asserts that a permuted bundle is allowed to
produce a different difficulty.

### 7.3 Scope limit: the bundle update is not one exact gradient step

The single-interaction objective of section 6.1 is the only objective that
the updates are claimed to descend on **exactly**. For a bundle of several
interactions:

1. the learner ability step uses the **mean** of the per-row `theta`
   gradients, which is the gradient of the *bundle-mean* Bernoulli negative
   log-likelihood with the L2 penalty applied once;
2. the item difficulty step uses the gradient of the **last row of that item
   inside the bundle**, a last-write-wins rule;
3. the row order inside the bundle therefore affects the committed item
   difficulty;
4. the knowledge-component residual update is not a gradient step at all.

Because of point 2, the committed bundle state is **not** claimed to be the
result of an exact gradient-descent step on any single global bundle
objective, and no such objective is defined here.

### 7.4 The commit order inside one bundle

1. Read the pre-bundle `theta_u`, the pre-bundle `b_i` of every row, and the
   pre-bundle `r[u, c]` of every annotated component.
2. Compute `p_g,j` and `p_a,j` for every row of the bundle.
3. Update every item of the bundle (last-write-wins per item).
4. Update the learner ability of the bundle.
5. Update the knowledge-component residuals of the bundle.
6. Commit. The next bundle reads the committed state.

## 8. Phase-specific freezing

The streaming walker accepts two phases, `train` and `eval`. Any other phase
name is rejected.

| Phase | `theta_u` | `b_i` | `r[u, c]` |
| --- | --- | --- | --- |
| `train` | updated | updated, when `learn_b` is true | updated |
| `eval` | updated | frozen, when `freeze_global_in_eval` is true | updated |

`freeze_global_in_eval` freezes the global item parameter during evaluation.
When it is true, the eval phase reads `b_i` and never writes it. When it is
false, the eval phase updates `b_i` exactly like the train phase.

`learn_b` disables the item difficulty update entirely. When it is false,
`b_i` is never written, in any phase.

`theta_u` and `r[u, c]` are learner-specific and are updated in every phase.
There is no separate replay state and no per-phase copy of the parameters.
The state that an evaluation phase starts from is whatever the caller has
committed before.

The mapping from the public phase names to the walker phases is:

| Public phase | Walker phase |
| --- | --- |
| TRAIN | `train` |
| VALID | `eval` |
| TEST-like evaluation | `eval` |

The formal TEST path scores the TEST rows through the `eval` phase, so the
item difficulty stays frozen during a formal TEST evaluation.

## 9. Metric eligibility and OOV behavior

### 9.1 Metric eligibility

`metric_mask` is a **metric** concern. It decides whether a row is counted in
the aggregate NLL, Brier score, and AUC. It does not change the model
semantics.

A metric-ineligible row:

- still receives a prediction,
- still updates the learner ability,
- still updates the item difficulty in a phase that updates it,
- still updates the knowledge-component residual,
- keeps its own item; it is not remapped onto a sentinel index.

A metric-ineligible row is therefore **not** equivalent to an
out-of-vocabulary row. The two are different declarations in the canonical
dataset.

### 9.2 Declared OOV contract

The formal ASSISTments MAIN_V1 rules are:

| Property | IRT | AR-KT |
| --- | --- | --- |
| receives a prediction | yes | yes |
| updates the learner state | yes | yes |
| updates the item state | no | no |
| updates the knowledge-component state | no | yes |
| eligible for metrics | no | no |
| fallback problem index | `0` | `0` |

An out-of-vocabulary problem is represented by the dense item index `0`. The
row stays in the sequence and still moves the learner ability. For AR-KT the
row also moves the knowledge-component residual, if the row carries a valid
knowledge-component annotation.

### 9.3 OOV-01: the sentinel and known-item difficulty aliasing

The MAIN_V1 item vocabulary is a lexicographic **string** order, so the
problem `"10"` occupies the dense index `0`. The out-of-vocabulary sentinel
is also the dense index `0`. An out-of-vocabulary row therefore **reads** the
difficulty of the real item at dense index `0`.

This is registered as issue **OOV-01 — Problem-OOV sentinel and known-item
difficulty aliasing**. The following is **verified current behavior**:

1. The sentinel index collides with a real known item at dense index `0`.
2. Under the historical semantics the out-of-vocabulary marker does **not**
   guard the prediction read. It is dataset metadata; the streaming row
   carries no out-of-vocabulary flag and no metric mask. (Under the
   corrected semantics of section 9.5 the row carries an explicit
   `is_problem_oov` flag.)
3. In the evaluation phase the item parameters are **byte-identical** before
   and after an out-of-vocabulary row, so the **write** aliasing is excluded
   by the frozen evaluation-phase rule.
4. The out-of-vocabulary **prediction** depends on the aliased difficulty.
5. The **learner ability** update depends on the aliased difficulty, for
   both IRT and AR-KT.
6. The **knowledge-component residual** update depends on the aliased
   difficulty, for AR-KT.
7. A later **metric-eligible** prediction on a *different* item index changes
   as a consequence, for both IRT and AR-KT.

The mechanism is a read aliasing that propagates through the innovation
`y - p_g` into the learner state and then into later metric-eligible
predictions of the same learner. The synthetic counterexample is in
`tests/test_oov_01_synthetic_causal.py`; the evidence is in
`wp3_evidence/wp3_5/oov_01_synthetic_causal_evidence.json`.

The following was an **open scientific protocol question** when OOV-01 was
confirmed:

- whether the historical sentinel aliasing should be retained, replaced by a
  neutral out-of-vocabulary difficulty, or replaced by a dedicated
  out-of-vocabulary difficulty state;
- whether that decision requires a new protocol identity;
- whether a sensitivity analysis is required in the formal experiments.

The **corrected** semantics has since been designed and implemented; see
section 9.5. The historical behavior is not claimed to be scientifically
optimal and is retained only for reproduction and for the future sensitivity
analysis. The real-data magnitude of the effect is still **unknown**, because
no real dataset was read.

The phrase "nominal TEST tail" denotes the held-out split suffix. It does
**not** by itself guarantee that the out-of-vocabulary rows precede every
metric-eligible row, nor that they are contiguous at the end. The two
meanings are kept distinct.

### 9.4 What is not established

No real dataset was read. The real-data frequency of problem
out-of-vocabulary rows, their position relative to metric-eligible rows, and
the real-data magnitude of the aliasing effect are all undetermined.

### 9.5 The corrected problem-OOV execution semantics

The AR-KT family implements the same two selectable problem-OOV execution
semantics as the IRT anchor, with one AR-KT-specific addition: the
knowledge-component residual innovation is affected by the difficulty that
the problem-OOV row reads.

| Identifier | Meaning |
| --- | --- |
| `legacy_problem_oov_sentinel_aliasing_v1` | Historical MAIN_V1 behaviour: a problem-OOV row reads `b[item_index]`, which for the sentinel index `0` is the difficulty of the real item at dense index `0`. |
| `problem_oov_neutral_difficulty_v1` | Corrected behaviour: a problem-OOV row reads the fixed neutral difficulty `0.0` and reads no real item difficulty. |

The historical identifier is the default, so no existing entry point changes
silently. The corrected identifier must be selected explicitly, through the
corrected protocol resource `ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1` or
through the `--problem-oov-semantics` CLI flag. An unknown identifier is
rejected.

#### 9.5.1 The effective difficulty and the anchor probability

Under the corrected semantics the AR-KT anchor probability is computed from
the **effective difficulty**:

```text
known item        effective_difficulty = b[item_index]
problem-OOV       effective_difficulty = 0.0

z_g = theta - effective_difficulty
p_g = sigmoid(z_g)
z_a = z_g + r_bar
p_a = sigmoid(z_a)
```

The corrected OOV path never reads `b[0]` and then overwrites the result with
`0.0`; the real item difficulty of the sentinel index is never read for a
problem-OOV row. The headline AR-KT probability keeps its original
knowledge-component residual aggregation, and the `ednet_token` and
`assistments_skill_mean` innovation rules are **unchanged**.

The corrected semantics is verified for **both** residual update modes.

#### 9.5.2 What the corrected semantics preserves

Under the corrected semantics the following are **unchanged**:

- the AR-KT **anchor update** of the learner ability, including the bundle
  mean-gradient rule;
- the **knowledge-component residual innovation tracking**, including the
  per-skill innovation mean of `assistments_skill_mean` and the token-count
  weighted innovation of `ednet_token`;
- the **knowledge-component multiplicity**, so a duplicate KC id in one row
  keeps its multiplicity, and the **missing-KC** representation, which is an
  empty tag tuple and never a negative index;
- the shared pre-bundle prediction state;
- the metric exclusion of the problem-OOV row;
- the item update of every **known** item, including the known item at dense
  index `0`.

The corrected semantics changes exactly two things:

1. the **read** of the item difficulty for a problem-OOV row, and therefore
   the innovation `y - p_g` that drives the anchor update and the
   knowledge-component residual update;
2. the **write** of the item difficulty for a problem-OOV row.

#### 9.5.3 The item-write exclusion

Under the corrected semantics a problem-OOV row never writes any real item
difficulty, in any phase. The candidate item-update set of a bundle is
restricted to the known-item rows of that bundle, and every candidate uses
the **pre-bundle** difficulty of its own item.

In a bundle that contains both the known item at dense index `0` and a
problem-OOV row at the same sentinel index, the known item keeps its own
last-write-wins update. The problem-OOV row never overwrites it.

#### 9.5.4 The two protocol identities

The corrected semantics has its own protocol resource:

| Item | Historical | Corrected |
| --- | --- | --- |
| `protocol_id` | `ASSISTMENTS2017_MAIN_V1` | `ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1` |
| Resource | `configs/assistments2017/protocol.json` | `configs/assistments2017_oov_neutral/protocol.json` |
| `problem_oov_semantics_id` | not declared (historical default) | `problem_oov_neutral_difficulty_v1` |

The historical protocol resource is **unchanged**. The two protocols describe
the same dataset, split, vocabulary, known-item indexing, hyperparameters,
seeds, bundle rules, and metric eligibility. They differ only in the
problem-OOV execution semantics, and they are distinct identities: their run
identifiers, their configuration hashes, and their freeze identifiers differ.

A freeze recorded under one semantics does not authorize an execution under
the other. The TEST evaluation gate rejects the mismatch before any TEST row
is read.

#### 9.5.5 Native checkpoint compatibility

The native checkpoint format `kclearner_ednet_streaming_state_v1` is
**unchanged** and does not carry the problem-OOV execution semantics, so a
restore declares the semantics explicitly. A checkpoint written under one
semantics can be continued under the other, and the continuation behaviour
differs **only** in the problem-OOV prediction.

Numerical checkpoint compatibility is **not** an experiment identity that may
be reused across protocols. A formal experiment still needs its own
protocol, configuration, and freeze evidence.

#### 9.5.6 What is not established

- the real-data magnitude of the effect is **not measured**; no real dataset
  was read in this work package;
- no claim is made that the corrected semantics improves predictive
  performance;
- the historical experiments are **not** invalidated.

The verification is synthetic and causal. It is recorded in
`tests/test_oov_01_corrected_semantics.py`,
`tests/test_oov_01_protocol_identity_integration.py`,
`tests/test_idx_01_index_boundaries.py`, and in the evidence file
`wp3_evidence/wp3_6_r/wp3_6_r_oov_semantics_correction_evidence.json`.

## 10. Native checkpoint continuation

The native state format is `kclearner_ednet_streaming_state_v1`. It stores
every array the walker needs to continue, plus the hyperparameters that affect
later updates:

```text
theta, b, r_post, r_seen, last_r_update_ts
eta_r, theta_lr, b_lr, theta_l2, b_l2
learn_b, freeze_global_in_eval, residual_update
n_students, n_problems, n_skills
```

`ARKTModel.save_state` writes this file and `ARKTModel.load_state` restores
it. The restored model continues the trajectory exactly: the test module
compares an independent oracle trajectory, an uninterrupted actual
trajectory, and a restored actual trajectory, row by row, on the prediction,
the learner ability, the item difficulty, the knowledge-component residual,
and the effective hyperparameters.

The native format is not modified by this work package, and a standalone
native checkpoint does not carry an external vocabulary identity binding.

## 11. Independent oracle design

The independent reference implementation is `tests/arkt_mathematical_oracle.py`.
It is a scalar implementation that uses only the Python standard library and
IEEE-754 double precision Python floats.

Its independence is enforced, not merely asserted:

- it imports no `kclearner` module,
- it imports only `math`, `dataclasses`, and `typing`,
- it never calls `ARKTModel`, `run_streaming`, the production `sigmoid`
  helper, the production bundle aggregation, or the production
  state-transition code,
- it derives its expected values from the objective and the update rules
  written in sections 4 and 6, not from the output of the model under test,
- the finite-difference gradient check evaluates the objective analytically
  and never involves the production model.

The oracle is not a transcription of the production implementation. It works
with explicit scalar states, explicit learner, item, and KC indexes, and
hand-written small initial states, and it states the bundle aggregation rules
directly.

The production model is used only on the **actual** side of a comparison.

### 11.1 A worked example: single KC

One step, with `theta = 0.3`, `b = -0.2`, `r[0, 0] = 0.15`, `y = 1`, one
annotated component, `eta_r = 0.20`, `theta_lr = 0.05`, `b_lr = 0.02`,
`theta_l2 = b_l2 = 1e-4`:

```text
z_g    = 0.3 - (-0.2)                          = 0.5
p_g    = sigmoid(0.5)                          = 0.6224593312018546
r_bar  = 0.15
z_a    = 0.5 + 0.15                            = 0.65
p_a    = sigmoid(0.65)                         = 0.6570104626734988

e_group = 1 - 0.6224593312018546               = 0.3775406687981454
k_c     = 1
r_post  = 0.8 * 0.15 + 0.20 * (0.3775406687981454 / 1)
        = 0.19550813375962908

theta_post = 0.3 + 0.05 * [ 0.3775406687981454 - 1e-4 * 0.3 ]
           = 0.31887553343990727
b_post     = -0.2 + 0.02 * [ (0.6224593312018546 - 1) - 1e-4 * (-0.2) ]
           = -0.20755041337596292
```

### 11.2 A worked example: multi-KC

One step, with `theta = 0`, `b = 0`, `r[0, 0] = 0.2`, `r[0, 1] = -0.3`,
`y = 1`, two distinct annotated components:

```text
r_bar  = (0.2 + (-0.3)) / 2                   = -0.05
p_g    = sigmoid(0)                            = 0.5
p_a    = sigmoid(-0.05)                        = 0.48750260351578967

e_group = 1 - 0.5                              = 0.5
k_c(0)  = 1,  k_c(1) = 1
r_post[0] = 0.8 * 0.2  + 0.20 * (0.5 / 1)      = 0.26
r_post[1] = 0.8 * (-0.3) + 0.20 * (0.5 / 1)    = -0.14

theta_post = 0 + 0.05 * (0.5 - 0)              = 0.025
b_post     = 0 + 0.02 * ((0.5 - 1) - 0)        = -0.01
```

Both worked examples are asserted in the test module, in the production
model and in the independent oracle.

### 11.3 Independent finite difference

The analytic gradients of section 6.1 are checked against an independent
central finite difference of the objective. The finite difference evaluates
the objective analytically inside the oracle and never involves the
production model. It is applied in non-saturated, non-zero-gradient cases.

## 12. Numerical tolerance

| Quantity | Production representation | Oracle representation |
| --- | --- | --- |
| `theta`, `b` | `numpy.float64` | Python `float` (IEEE-754 binary64) |
| `r_post` | `numpy.float64` | Python `float` |
| `p` | `numpy.float64` | Python `float` |
| gradient | `numpy.float64` | Python `float` |

The comparison tolerance is

```text
atol = 1e-12
rtol = 1e-10
```

applied as `abs(actual - expected) <= atol + rtol * abs(expected)`.

The finite-difference gradient check uses a separate tolerance,
`atol = 1e-6`, with a central-difference step of `1e-6`. That bound is
dominated by the `O(h^2)` truncation error of the central difference and not
by float64 round-off.

The tolerances are fixed before the comparison and are not widened after a
failure. The maximum observed absolute differences are recorded in the
work-package evidence file.

An observed difference below the tolerance is not an observed zero. The
recorded maximum absolute errors are the actual observed values.

## 13. Public test invocation

```text
python -m unittest tests.test_arkt_mathematical_oracle -v
python -m unittest tests.test_oov_01_synthetic_causal -v
```

The modules need only NumPy and the standard library. They read no real
dataset, no real checkpoint, and no private historical asset. They run in
the core-only CI environment.

## 14. Validation scope and limitations

What this validation establishes:

- the full prediction equation, including the residual contribution and its
  aggregation over single, multiple, duplicate, and missing annotations,
- the direction and the magnitude of the learner ability, item difficulty,
  and knowledge-component residual updates,
- the distinction between the objective that `theta` and `b` descend on and
  the bundle-level execution conventions,
- the L2 penalty definition and the fact that it uses the pre-update value,
- the bundle predict-before-update contract and the post-bundle state,
- the phase-specific freezing of the global item parameter,
- that the mathematically verified behavior is preserved through the native
  checkpoint format and through the public execution path,
- the OOV-01 read aliasing, its propagation into the learner state, and its
  effect on later metric-eligible predictions.

What this validation does **not** establish:

- **Historical regression equivalence.** The tests do not compare against the
  private historical implementation or against any historical checkpoint.
- **Real-data predictive performance.** No real dataset was read and no
  predictive benchmark was computed. The synthetic inputs are small and
  hand-written; they are designed to be mathematically discriminating, not
  representative.
- **Agreement with a textbook static AR-KT.** The bundle mean-gradient rule,
  the last-write-wins item rule, and the innovation-tracking residual rule
  are properties of this sequential streaming implementation. They are
  stated here as the implemented semantics, verified against the source and
  against an independent oracle, not as a claim about an external AR-KT
  reference.
- **The scientific correctness of the OOV sentinel semantics.** See sections
  9.3 and 9.5. The historical behavior is verified and preserved; the
  corrected behavior is verified as an execution convention against the
  independent oracle. Neither is a claim about predictive performance.
- **The real-data magnitude of the OOV-01 effect.** No real dataset was read.
- **Anything about the neural families.** DKT and DKVMN are out of scope.

## 15. Literature verification status

This document deliberately contains no external literature citations, no
bibliography, and no DOI references. The mathematical claims above are
derived from, and verified against, the implementation in this repository.

The claims that a reviewer might expect to see tied to an external reference
are the following, and they are marked as **pending manuscript literature
verification**:

1. that the residual-augmented logit form `p = sigmoid(theta - b + r_bar)`
   is the appropriate reference form for an additive-residual knowledge
   tracing baseline,
2. the standard citation for the L2 weight-decay view of the penalty term,
3. the standard citation for the logistic loss and its Bernoulli negative
   log-likelihood form,
4. the standard citation for the mean residual as the concept-level
   aggregation of a multi-concept annotation.

These are verification tasks for the manuscript stage. They are not resolved
in this work package.
