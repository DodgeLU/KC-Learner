# IRT mathematical specification

This file states the mathematics of the Item Response Theory (IRT) model that
KC-Learner bundles, and it describes how that mathematics is verified
independently of the implementation.

The scope is the Q-only IRT anchor. The AR-KT model, the neural models, and
every predictive benchmark are out of scope.

Everything in this file was checked against the source in
`src/kclearner/models/streaming.py`, `src/kclearner/models/irt.py`,
`src/kclearner/models/state.py`, and
`src/kclearner/examples/irt_streaming_adapter.py`. The verification is the
test module `tests/test_irt_mathematical_oracle.py` together with its
independent reference implementation `tests/irt_mathematical_oracle.py`.

The corrected problem-OOV execution semantics of section 8.3 is verified
separately by `tests/test_oov_01_corrected_semantics.py` (corrected
semantics against the independent oracle),
`tests/test_oov_01_protocol_identity_integration.py` (protocol identity and
selection), and `tests/test_idx_01_index_boundaries.py` (index boundary
validation). The three corrected regression fixtures carry the provenance
class `independent_mathematical_oracle`.

## 1. Model definition

KC-Learner uses a one-parameter Rasch-type item response model with a
learner ability parameter and an item difficulty parameter. The model is
deterministic. There is no residual layer, no time decay, and no
knowledge-component term.

The state is two vectors:

| State | Shape | Meaning | Scope |
| --- | --- | --- | --- |
| `theta` | `(n_learners,)` | learner ability | learner-specific |
| `b` | `(n_items,)` | item difficulty | global, shared by all learners |

`theta` is initialized to `0.0` for every learner and `b` is initialized to
`0.0` for every item. The initial state is therefore the neutral state, not
a fitted state.

The IRT anchor additionally keeps the residual arrays of the shared streaming
walker (`r_post`, `r_seen`, `last_r_update_ts`). For IRT they stay at their
zero / unseen initialization forever, because the IRT anchor sets
`use_residual=False` and `eta_r=0.0`. They are not part of the IRT
mathematics.

## 2. Notation

| Symbol | Meaning |
| --- | --- |
| `u` | learner index |
| `i` | item index |
| `y` | observed response, `1` for correct and `0` for incorrect |
| `theta_u` | learner ability of learner `u` |
| `b_i` | item difficulty of item `i` |
| `p` | predicted probability of a correct response |
| `eta_theta` | `theta_lr`, the learner ability learning rate |
| `eta_b` | `b_lr`, the item difficulty learning rate |
| `lambda_theta` | `theta_l2`, the learner ability L2 coefficient |
| `lambda_b` | `b_l2`, the item difficulty L2 coefficient |

The frozen default hyperparameter values are:

```text
theta_lr 0.05
b_lr     0.02
theta_l2 1e-4
b_l2     1e-4
learn_b  true
freeze_global_in_eval true
```

## 3. Prediction equation

The prediction logit is the ability-difficulty difference and the probability
is the logistic function of that logit:

```text
z = theta_u - b_i
p = sigmoid(z) = 1 / (1 + exp(-z))
```

The implementation evaluates the sigmoid in two numerically stable branches,
one for `z >= 0` and one for `z < 0`, both in float64. The two branches
agree exactly at `z = 0`, where `p = 0.5`.

There is no clipping of the logit, no clipping of the probability, and no
explicit boundary constraint on `theta` or `b`. The logistic function itself
keeps `p` inside `[0, 1]`, and it is computed in a way that does not overflow
for large `|z|`. The probability can therefore reach a value that is exactly
`0.0` or `1.0` only in the limit; no finite float64 input produces an
out-of-range probability.

For the Q-only IRT anchor, the reported headline probability is `p_global`.
The additional `p_art` field that the shared walker also computes is
identical to `p_global` for IRT, because the residual is zero.

## 4. The objective the updates descend on

### 4.1 Single-interaction regularized Bernoulli objective

For **one interaction** of learner `u` on item `i` with response `y`, the
regularized Bernoulli negative log-likelihood is

```text
J(theta_u, b_i) = -[ y log p + (1 - y) log(1 - p) ]
                  + 0.5 * lambda_theta * theta_u^2
                  + 0.5 * lambda_b * b_i^2

p = sigmoid(theta_u - b_i)
```

Differentiating with respect to `theta_u` and `b_i` gives

```text
dJ/dtheta_u = (p - y) + lambda_theta * theta_u
dJ/db_i     = (y - p) + lambda_b * b_i
```

so a descent step of size `eta` is

```text
theta_u <- theta_u - eta_theta * [ (p - y) + lambda_theta * theta_u ]
b_i     <- b_i     - eta_b     * [ (y - p) + lambda_b * b_i ]
```

which is the same as the update rules written with the sign of the residual
flipped:

```text
theta_u <- theta_u + eta_theta * [ (y - p) - lambda_theta * theta_u ]
b_i     <- b_i     + eta_b     * [ (p - y) - lambda_b * b_i ]
```

For a single interaction, the learner ability step and the item difficulty
step of that interaction are exact gradient-descent steps on this one
objective.

The finite-difference check in the test module verifies these analytic
gradients against an independent central finite difference of `J`. The
finite difference uses only the objective above and never the production
model.

The L2 penalty is applied to the **pre-update** parameter value in both
updates. The penalty is not applied to the post-update value.

### 4.2 What the L2 coefficient means

`lambda_theta` and `lambda_b` are the coefficients of the quadratic penalty
terms `0.5 * lambda * parameter^2` inside `J`. The frozen values are
`1e-4`. Because the penalty is `0.5 * lambda * parameter^2`, its gradient is
`lambda * parameter`. The penalty is therefore equivalent to a Gaussian prior
on the parameter with precision `lambda`, and the effective weight decay of
the update is `eta * lambda`.

This is a statement about the coefficient definition that the implementation
actually uses. It is not a claim about any particular external reference.

### 4.3 Scope limit: the bundle update is not one exact gradient step

The single-interaction objective above is the only objective that this
document claims the updates descend on **exactly**. For a bundle of several
interactions, the implementation applies three **execution conventions**,
described in section 5:

1. the learner ability step uses the **mean** of the per-row `theta`
   gradients of the bundle, which is the gradient of the *bundle-mean*
   Bernoulli negative log-likelihood with the L2 penalty applied once;
2. the item difficulty step uses the gradient of the **last row of that item
   inside the bundle**, which is a last-write-wins rule rather than a sum or
   a mean over the rows of that item;
3. the row order inside the bundle therefore affects the committed item
   difficulty.

Because of point 2, the committed bundle state is **not** claimed to be the
result of an exact gradient-descent step on any single global bundle
objective, and no such objective is defined here. The bundle rules are
reported as the implemented semantics, verified against the source and
against an independent oracle.

## 5. Online update rules

### 5.1 Learner ability

For a bundle with rows `j = 1..n` belonging to one learner `u`, with
probabilities `p_j` computed from the pre-bundle state and responses `y_j`:

```text
theta_u <- theta_u + eta_theta * [ mean_j(y_j - p_j) - lambda_theta * theta_u ]
```

The bundle gradient is the **mean** of the per-row gradients, not their sum.
The data-gradient contribution is averaged over interactions within the
bundle, rather than summed. Its magnitude therefore does not necessarily
increase with bundle size. The regularization term is applied once, to the
pre-bundle `theta_u`.

### 5.2 Item difficulty

For each item `i` that appears in the bundle:

```text
b_i <- b_i + eta_b * [ (p_j - y_j) - lambda_b * b_i ]
```

where `j` is the **last row of that item inside the bundle**. The
implementation writes the whole bundle's item update as one vectorized
write, so when an item appears more than once in one bundle, only the last
occurrence of that item determines the update. This is a last-write-wins
rule, not a sum over the rows of that item.

Because of this rule, the order of the rows inside one bundle is part of the
semantics. The specification does not claim permutation invariance within a
bundle, and the test module asserts that a permuted bundle is allowed to
produce a different difficulty.

### 5.3 Both updates use the same pre-bundle prediction

The item difficulty update and the learner ability update of one bundle use
the same probability values, and those values are computed from the state that
existed **before** the bundle was committed. There is no re-prediction inside
the bundle and no order dependence between the two updates.

### 5.4 The update sequence inside one bundle

1. Read the pre-bundle `theta_u` and the pre-bundle `b_i` of every row.
2. Compute `p_j = sigmoid(theta_u - b_i)` for every row of the bundle.
3. Update every item of the bundle.
4. Update the learner ability of the bundle.
5. Commit. The next bundle reads the committed state.

## 6. Phase-specific parameter freezing

The streaming walker accepts two phases, `train` and `eval`. Any other phase
name is rejected.

| Phase | `theta_u` | `b_i` |
| --- | --- | --- |
| `train` | updated | updated, when `learn_b` is true |
| `eval` | updated | frozen, when `freeze_global_in_eval` is true |

`freeze_global_in_eval` is the switch that freezes the global item parameter
during evaluation. When it is true, the eval phase reads `b_i` and never
writes it. When it is false, the eval phase updates `b_i` exactly like the
train phase.

`learn_b` is the switch that disables the item difficulty update entirely.
When it is false, `b_i` is never written, in any phase.

`theta_u` is learner-specific and is updated in every phase. There is no
separate replay state and no per-phase copy of the parameters. The state that
an evaluation phase starts from is whatever the caller has committed before.

The mapping from the public phase names to the walker phases is:

| Public phase | Walker phase | Adapter method |
| --- | --- | --- |
| TRAIN | `train` | `execute_phase(rows, phase="train")` |
| VALID | `eval` | `execute_phase(rows, phase="valid")` |
| TEST-like evaluation | `eval` | `execute_phase(rows, phase="valid")` |

The formal TEST path scores the TEST rows through the `valid` phase, so the
item difficulty stays frozen during a formal TEST evaluation.

## 7. Bundle prediction and state-transition semantics

A **bundle** is the set of rows that share one learner and one bundle
identifier. The bundled IRT adapter names the semantic
`irt_bundle_predict_before_update_v1`.

The bundle contract is:

> Every row of one bundle is predicted from the state that existed before the
> bundle, and the state is committed once, after the whole bundle has been
> predicted.

This differs from a row-wise predict-then-update execution, in which each row
is predicted from the state left behind by the previous row of the same
bundle. The two executions are numerically different whenever a bundle
changes the state, so the contract is observable. The test module contains a
test-local row-wise double and records the numerical difference.

The adapter traverses the rows learner-major, with the learner-local order
ascending. A bundle is contiguous under that traversal, and two bundles of one
learner are never merged. The declared traversal id is
`learner_major_learner_local_order_v1`.

Because the item difficulty is global, the state that a learner sees depends
on the learners that were executed before it. The traversal order is
therefore part of the scientific protocol, not an implementation detail.

## 8. Metric eligibility and OOV behavior

### 8.1 Metric eligibility

`metric_mask` is a **metric** concern. It decides whether a row is counted in
the aggregate NLL, Brier score, and AUC. It does not change the model
semantics.

A metric-ineligible row:

- still receives a prediction,
- still updates the learner ability,
- still updates the item difficulty,
- keeps its own item; it is not remapped onto a sentinel index.

A metric-ineligible row is therefore **not** equivalent to an out-of-vocabulary
row. The two are different declarations in the canonical dataset.

The generic runner applies the mask when it aggregates the metrics. The
bundled adapter does not drop masked rows.

### 8.2 Problem out-of-vocabulary behavior

The formal ASSISTments MAIN_V1 rule for the IRT family is:

| Property | IRT |
| --- | --- |
| receives a prediction | yes |
| updates the learner state | yes |
| updates the item state | no |
| updates the knowledge-component state | no |
| eligible for metrics | no |
| fallback problem index | `0` |

An out-of-vocabulary problem is represented by the dense item index `0`.
The row stays in the sequence and still moves the learner ability.

Two properties of the sentinel index follow from the vocabulary construction
and are verified by the test module:

1. The MAIN_V1 item vocabulary is a lexicographic **string** order, so the
   problem `"10"` occupies the dense index `0`. The out-of-vocabulary
   sentinel is also the dense index `0`. Under the **historical** semantics
   an out-of-vocabulary row therefore **reads** the difficulty of the real
   item at dense index `0`. It never **writes** it, because the evaluation
   phase freezes the item difficulty.
2. In the evaluation phase the sentinel difficulty is read and not written,
   so an out-of-vocabulary row cannot corrupt a real item parameter.

Both the historical and the corrected execution semantics are implemented and
are selectable. Section 8.3 states the corrected semantics.

### 8.2.1 OOV-01: the read aliasing is not inert

The read/write asymmetry in point 1 above does **not** make the sentinel
collision inert. Freezing the item difficulty prevents the **write**. It does
not prevent the **read** from changing the learner state.

The mechanism is:

1. the out-of-vocabulary row reads `b[0]`, the difficulty of the real item
   at dense index `0`;
2. that difficulty shifts the out-of-vocabulary prediction `p_g`;
3. the shifted prediction shifts the innovation `y - p_g`;
4. the shifted innovation shifts the learner ability update, and, for AR-KT,
   the knowledge-component residual update;
5. the shifted learner state shifts every later metric-eligible prediction
   of the same learner.

This is registered as issue **OOV-01 — Problem-OOV sentinel and known-item
difficulty aliasing**. It was confirmed with a minimal synthetic
ASSISTments-compatible execution case in
`tests/test_oov_01_synthetic_causal.py`, and the evidence is recorded in
`wp3_evidence/wp3_5/oov_01_synthetic_causal_evidence.json`.

The confirmed implementation facts are:

- the sentinel index collides with a real known item at dense index `0`;
- the out-of-vocabulary marker does **not** guard the prediction read: it is
  dataset metadata, and the streaming row carries no out-of-vocabulary flag;
- the item parameters are byte-identical before and after an evaluation-phase
  out-of-vocabulary row, so the **write** aliasing is excluded by the frozen
  evaluation-phase rule;
- the out-of-vocabulary **prediction**, the **learner ability update**, and,
  for AR-KT, the **knowledge-component residual update** all depend on the
  aliased difficulty;
- a later metric-eligible prediction on a *different* item index changes as
  a result.

The MAIN_V1 problem-out-of-vocabulary rows exist on the nominal TEST tail
(949 rows in the frozen universe). "Nominal TEST tail" denotes the
held-out split suffix, and it does **not** by itself guarantee that the
out-of-vocabulary rows precede every metric-eligible row, nor that the
out-of-vocabulary rows are all contiguous at the end. The two meanings are
kept distinct.

No scientific protocol decision had been taken when OOV-01 was confirmed.
The **corrected** semantics has since been designed and implemented; see
section 8.3. The historical sentinel behaviour is not claimed to be
scientifically optimal and is retained only for reproduction and for the
future sensitivity analysis.

In a phase that *does* update the item difficulty, a row carrying the
sentinel index would write into the difficulty of the real item at dense
index `0`. The test module records this behaviour explicitly, so that a
future protocol change that placed an out-of-vocabulary row in an
item-updating phase cannot introduce the collision silently.

The bundled `IRTStreamingAdapter` declares a different policy,
`reject_unknown_vocabulary_v1`. It refuses a learner, item, or knowledge
component that is not in the declared vocabulary, and it never maps an
unknown item to index `0` and never drops it. The out-of-vocabulary
semantics above therefore belong to the ASSISTments-compatible path, and the
adapter cannot express them.

### 8.3 The corrected problem-OOV execution semantics

Two problem-OOV execution semantics exist for the IRT family. They are
selected by the identifier `problem_oov_semantics_id` and are bound into the
run configuration, the configuration hash, the freeze identity, and the
TEST evaluation gate.

| Identifier | Meaning |
| --- | --- |
| `legacy_problem_oov_sentinel_aliasing_v1` | The historical MAIN_V1 behaviour: a problem-OOV row reads `b[item_index]`, which for the sentinel index `0` is the difficulty of the real item at dense index `0`. |
| `problem_oov_neutral_difficulty_v1` | The corrected behaviour: a problem-OOV row reads the fixed neutral difficulty `0.0` and reads no real item difficulty. |

The historical identifier is the default, so an existing entry point keeps
its exact result and no run changes silently. The corrected identifier must
be selected explicitly, either through the protocol resource or through the
`--problem-oov-semantics` CLI flag. An unknown identifier is rejected; it
never falls back to the historical behaviour and never falls back to the
corrected behaviour.

#### 8.3.1 The effective difficulty

The corrected semantics replaces the raw `b[item_index]` read with an
**effective difficulty**:

```text
known item        effective_difficulty = b[item_index]
problem-OOV       effective_difficulty = 0.0
```

The neutral difficulty is a **declared execution convention**, not an
estimate of the true difficulty of an unknown item, and not a trainable
parameter. It is the same constant in every execution, so a corrected run
never depends on the fitted item parameters.

The corrected semantics does **not** read `b[0]` and then overwrite the
result with `0.0`. The real item difficulty of the sentinel index is never
read for a problem-OOV row, so the corrected OOV prediction is invariant to
the value of `b[0]` even in a bundle that also contains the known item at
dense index `0`.

#### 8.3.2 The explicit problem-OOV marker

The corrected semantics identifies a problem-OOV row by an **explicit
marker**, `StreamingRow.is_problem_oov`, which defaults to `False`. The
marker is propagated from the canonical dataset row (`oov_problem`) through
`AssistmentsModelRow` into the execution row.

The marker is:

- never inferred from the dense item index — a known item at dense index `0`
  keeps its own `b[0]`;
- never inferred from the metric mask — an ordinary metric-ineligible known
  item keeps its own difficulty and its own item update;
- never inferred from the phase.

Three row kinds must therefore stay distinguishable:

| Row | `problem_idx` | `is_problem_oov` | `metric_mask` |
| --- | --- | --- | --- |
| known item at dense index `0` | `0` | `False` | any |
| problem-OOV at the historical sentinel | `0` | `True` | `False` |
| ordinary metric-ineligible known item | its own index | `False` | `False` |

#### 8.3.3 What the corrected semantics preserves

Under the corrected semantics the following are **unchanged**:

- the learner ability update, including the bundle mean-gradient rule;
- the shared pre-bundle prediction state;
- the phase-specific freezing of the global item parameter;
- the metric exclusion of the problem-OOV row;
- the item update of every **known** item, including the known item at dense
  index `0`, with its own last-write-wins rule inside a bundle.

The corrected semantics changes exactly two things:

1. the **read** of the item difficulty for a problem-OOV row;
2. the **write** of the item difficulty for a problem-OOV row.

#### 8.3.4 The item-write exclusion

Under the corrected semantics a problem-OOV row never writes any real item
difficulty. The candidate item-update set of a bundle is restricted to the
known-item rows of that bundle. Every candidate uses the **pre-bundle**
difficulty of its own item, exactly as in the historical semantics.

In a bundle that contains both the known item at dense index `0` and a
problem-OOV row at the same sentinel index, the known item keeps its own
last-write-wins update. The problem-OOV row never overwrites it and never
cancels it. This holds in **every** phase, not only in the evaluation phase,
so the exclusion does not rely on the frozen evaluation-phase rule.

#### 8.3.5 The two protocol identities

The corrected semantics has its own protocol resource:

| Item | Historical | Corrected |
| --- | --- | --- |
| `protocol_id` | `ASSISTMENTS2017_MAIN_V1` | `ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1` |
| Resource | `configs/assistments2017/protocol.json` | `configs/assistments2017_oov_neutral/protocol.json` |
| `problem_oov_semantics_id` | not declared (historical default) | `problem_oov_neutral_difficulty_v1` |

The historical protocol resource is **unchanged**. The two protocols describe
the same dataset, the same split membership, the same vocabulary, the same
known-item indexing, the same model hyperparameters, the same seeds, the same
bundle rules, and the same metric eligibility. They differ only in the
problem-OOV execution semantics, and they are distinct identities: their
run identifiers, their configuration hashes, and their freeze identifiers
differ.

A freeze recorded under one semantics does not authorize an execution under
the other. The TEST evaluation gate compares the semantics recorded in the
freeze identity with the semantics the evaluator is about to execute and
rejects a mismatch before any TEST row is read.

#### 8.3.6 Native checkpoint compatibility

The native checkpoint format `kclearner_ednet_streaming_state_v1` is
**unchanged**. It does not carry the problem-OOV execution semantics, so a
restore declares the semantics explicitly. A checkpoint written under one
semantics can therefore be continued under the other, and the continuation
behaviour differs **only** in the problem-OOV prediction.

Numerical compatibility of the checkpoint is **not** the same as an
experiment identity that may be reused across protocols. A formal experiment
still needs its own protocol, configuration, and freeze evidence.

#### 8.3.7 What is not established

The corrected semantics is an **execution convention**, not a validated
scientific improvement:

- the real-data magnitude of the effect is **not measured**; no real dataset
  was read in this work package;
- no claim is made that the corrected semantics improves predictive
  performance;
- the historical experiments are **not** invalidated, and no historical
  result is required to be recomputed by this change alone.

The verification is synthetic and causal. It is recorded in
`tests/test_oov_01_corrected_semantics.py`,
`tests/test_oov_01_protocol_identity_integration.py`,
`tests/test_idx_01_index_boundaries.py`, and in the evidence file
`wp3_evidence/wp3_6_r/wp3_6_r_oov_semantics_correction_evidence.json`.

## 9. Knowledge components

The IRT anchor is a Q-only model. It has no knowledge-component term. The
prediction and the state updates do not read `tag_idxs` at all.

Consequently, for the same learner, item, response, and execution order,
changing the knowledge-component annotations of a row does not change the
prediction, the learner ability, or the item difficulty. A row with a missing
knowledge component and a row with several knowledge components are
mathematically equivalent for this model.

## 10. Independent oracle design

The independent reference implementation is
`tests/irt_mathematical_oracle.py`. It is a scalar implementation that uses
only the Python standard library and IEEE-754 double precision Python floats.

Its independence is enforced, not merely asserted:

- it imports no `kclearner` module,
- it imports only `math`, `dataclasses`, and `typing`,
- it never calls `IRTModel`, `run_streaming`, the production `sigmoid`
  helper, the production bundle aggregation, or the production
  state-transition code,
- it derives its expected values from the objective and the update rules
  written in sections 4 and 5, not from the output of the model under test,
- the finite-difference gradient check evaluates the objective analytically
  and never involves the production model.

The oracle is not a transcription of the production implementation. It works
with explicit scalar states, explicit learner and item indexes, and
hand-written small initial states, and it states the two bundle aggregation
rules (mean learner gradient, last-write-wins item gradient) directly.

### 10.1 A worked example

One step, with `theta = 0`, `b = 0`, `y = 1`, `theta_lr = 0.05`,
`b_lr = 0.02`, `theta_l2 = b_l2 = 1e-4`:

```text
p        = sigmoid(0 - 0)            = 0.5
dJ/db    = (1 - 0.5) + 1e-4 * 0      = 0.5
b_post   = 0 - 0.02 * 0.5            = -0.01
dJ/dtheta= (0.5 - 1) + 1e-4 * 0      = -0.5
theta_post = 0 + 0.05 * 0.5          = 0.025
```

One step, with `theta = 0.4`, `b = -0.3`, `y = 1`:

```text
p         = sigmoid(0.7)             = 0.6681877721681662
b_post    = -0.3 + 0.02 * [(0.6681877721681662 - 1) - 1e-4 * (-0.3)]
          = -0.3066356445566367
theta_post = 0.4 + 0.05 * [(1 - 0.6681877721681662) - 1e-4 * 0.4]
           = 0.4165886113915917
```

Both numbers are asserted in the test module, in the production model and in
the independent oracle. They are single-interaction examples, so the
bundle-level execution conventions of section 5 do not apply to them.

## 11. Numerical tolerance

| Quantity | Production representation | Oracle representation |
| --- | --- | --- |
| `theta`, `b` | `numpy.float64` | Python `float` (IEEE-754 binary64) |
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
by float64 round-off. The finite-difference check is only applied in a
non-saturated, non-zero-gradient case.

The tolerances are fixed before the comparison and are not widened after a
failure. The maximum observed absolute differences are recorded in the
work-package evidence file.

## 12. Public test invocation

```text
python -m unittest tests.test_irt_mathematical_oracle -v
```

The module needs only NumPy and the standard library. It reads no real
dataset, no real checkpoint, and no private historical asset. It runs in the
core-only CI environment.

## 13. Validation scope and limitations

What this validation establishes:

- the prediction formula and its numerical boundaries,
- the direction and the magnitude of both online updates,
- the L2 penalty definition and the fact that it uses the pre-update value,
- the bundle predict-before-update contract and the post-bundle state,
- the phase-specific freezing of the global item parameter,
- that the mathematically verified behavior is preserved through the native
  checkpoint format and through the bundled adapter.

What this validation does **not** establish:

- **Historical regression equivalence.** The tests do not compare against the
  private historical implementation or against any historical checkpoint.
- **Real-data predictive performance.** No real dataset was read and no
  predictive benchmark was computed. The synthetic inputs are small and
  hand-written; they are designed to be mathematically discriminating, not
  representative.
- **Agreement with a textbook static IRT.** The bundle mean-gradient rule and
  the last-write-wins item rule are properties of this sequential streaming
  implementation. They are stated here as the implemented semantics, verified
  against the source and against an independent oracle, not as a claim about
  an external IRT reference. The single-interaction objective in section 4.1
  is the only objective that the updates are claimed to descend on exactly;
  the bundle rules in section 5 are execution conventions.
- **The scientific correctness of the out-of-vocabulary sentinel semantics.**
  Issue OOV-01 (section 8.2.1) confirms a causal read aliasing between the
  problem-out-of-vocabulary sentinel and the real item at dense index `0`.
  The corrected semantics of section 8.3 removes that read aliasing and the
  matching item-write aliasing. The validation establishes the *corrected
  execution semantics* and its causal invariance; it does not estimate the
  real-data magnitude of the effect, and it does not establish that the
  corrected semantics predicts better.
- **Anything about AR-KT.** The residual layer, the `ednet_token` and
  `assistments_skill_mean` residual rules, and the AR-KT headline probability
  are out of scope here. They are specified in
  `docs/arkt_mathematical_specification.md`.
- **Anything about the neural families.** DKT and DKVMN are out of scope.

## 14. Literature verification status

This document deliberately contains no external literature citations, no
bibliography, and no DOI references. The mathematical claims above are
derived from, and verified against, the implementation in this repository.

The claims that a reviewer might expect to see tied to an external reference
are the following, and they are marked as **pending manuscript literature
verification**:

1. that the Rasch one-parameter form `p = sigmoid(theta - b)` with a
   logistic link is the appropriate reference family for this baseline,
2. the standard citation for the L2 weight-decay view of the penalty term,
3. the standard citation for the logistic loss and its Bernoulli negative
   log-likelihood form.

These are verification tasks for the manuscript stage. They are not resolved
in this work package.
