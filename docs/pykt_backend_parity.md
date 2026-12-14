# pyKT backend parity for the question-only neural models

This document records the WP3.7-A result: a matched comparison of the
KC-Learner question-only neural models against the **public** pyKT
toolkit. It provides an independent and public correctness validation of the
question-only neural execution path.

## 1. What is compared, and what that means

| Model | Public reference | KC-Learner side |
| --- | --- | --- |
| DKT-Q | `pykt.models.dkt.DKT` | `kclearner.models.dkt.DKTQModel` |
| DKVMN-Q | `pykt.models.dkvmn.DKVMN` | `kclearner.models.dkvmn.DKVMNQModel` |

**KC-Learner's DKT-Q and DKVMN-Q are thin wrappers over the very same
public pyKT modules.** The LSTM, the interaction embedding, the output
layer, the key/value memory and the read/write layers all live inside
pyKT; KC-Learner supplies the execution orchestration, the run
segmentation and the trace.

The consequence must be stated plainly:

> This work package establishes **wrapper / backend execution parity**.
> It shows that the KC-Learner execution path produces the same
> per-interaction predictions and the same observable states as the
> public pyKT implementation under a matched setup.
>
> It is **not** a proof of the correctness of the DKT or DKVMN algorithm
> against a second, independent mathematical implementation.

The same honesty applies to the numbers below: they are exactly the
numbers that a shared backend produces, and the reader must not read them
as an algorithmic cross-validation.

## 2. The public reference

| Item | Value |
| --- | --- |
| Distribution | `pykt-toolkit` |
| Installed version | `0.0.38` |
| Manuscript declaration | `pykt-toolkit==0.0.38` |
| Import origin | `site-packages/pykt/__init__.py` |
| DKT reference module | `site-packages/pykt/models/dkt.py` |
| DKVMN reference module | `site-packages/pykt/models/dkvmn.py` |

The imported package is the installed public distribution. It is not a
local copy inside the repository, and the test module asserts this.

The declared dependencies of the distribution are `numpy`, `pandas`,
`scikit-learn`, `torch` and `wandb`.

## 3. The matched setup

* CPU only.
* `float32` (the default PyTorch dtype).
* `eval()` mode on both sides, `dropout=0.0`, so no stochastic element is
  active.
* Identical, non-trivial, deterministic weights. One reference module is
  created and filled with a seeded generator; the production module then
  loads **that exact state dict** with `strict=True`. The test asserts
  that every parameter tensor is bit-identical on both sides.
* A short synthetic sequence of five interactions with several question
  ids, a repeated item, and both correct and incorrect responses.
* Singleton bundles, one interaction per run. This is the matched
  semantics for the public pyKT sequence execution.

### Tolerance

`atol = 1e-6`, `rtol = 1e-6`, declared before the comparison.

The rationale is the arithmetic of a recurrent network and of a memory
read/write chain in CPU `float32`. The measured differences are at or
below `6e-8`, which is inside that resolution.

## 4. DKT-Q

### Encoding and input representation

The public pyKT `DKT` encodes a question-response pair as `q + num_c * r`
and embeds it with `interaction_emb`. The production path uses the same
rule on the same module, so the embedded LSTM input is compared element by
element and matches exactly.

### Prediction target alignment

This is the one point that needs care.

The public pyKT `DKT.forward` embeds `q + num_c * r` and produces the
output at position `t` from a state that has already consumed the response
of step `t`. That output is the prediction for the **subsequent** target,
not for the item of step `t`. The public pyKT evaluation harness pairs
that output with the **shifted** question, i.e. the question of step
`t + 1`.

The KC-Learner DKT-Q path predicts the question of row `t` from the
history that ends at row `t - 1`.

Therefore:

* production row `t` (for `t >= 1`) corresponds to the public pyKT output
  at step `t - 1`, selected at the question of row `t`;
* production row `0` predicts the first question from an empty history and
  has **no** public pyKT counterpart in the sequence API.

The first row is reported as the single unmatched case. It is not
silently compared against a mismatched public quantity.

### Result

| Quantity | Comparisons | Max absolute difference |
| --- | --- | --- |
| Per-interaction probability | 4 | `0.0` |
| Hidden state vector | 4 | `0.0` |
| Final hidden / cell state | 2 | `0.0` |

## 5. DKVMN-Q

The following quantities are compared, each against the **public pyKT**
execution:

* the question embedding (`k_emb_layer`);
* the question-response encoding (`v_emb_layer` over `q + num_c * r`);
* the key memory `Mk` and the initial value memory `Mv0`;
* the attention weights (the softmax over `k @ Mk.T`);
* the memory read (the attention-weighted value memory);
* the prediction head (`f_layer` -> `p_layer` -> sigmoid);
* the erase/add memory update (`e_layer`, `a_layer`);
* the read-before-write timing.

### Read-before-write timing

The public pyKT write loop appends one memory entry per step, so the
memory at index `t` is the memory **after** the writes of steps
`0 .. t - 1`. That is exactly the memory that the read of step `t`
consumes. The test asserts both that a step's write really changes the
memory and that a read-after-write candidate is distinguishable.

### Result

| Quantity | Comparisons | Max absolute difference |
| --- | --- | --- |
| Per-interaction probability | 5 | `0.0` |
| Attention, read, value memory | 5 | `6.0e-08` |
| Final value memory | 1 | `6.0e-08` |

## 6. Sensitivity of the comparison

The comparison must be able to fail. Three wrong candidates were built
**without touching any production source**:

| Wrong candidate | Detected | Absolute difference |
| --- | --- | --- |
| Wrong response encoding (responses shifted by one position) | yes | `1.3e-02` |
| Wrong prediction alignment (public step `t` instead of `t - 1`) | yes | `2.5e-02` |
| Wrong memory-update timing (read after write) | yes | `1.5e+00` |

All three are orders of magnitude above the tolerance, so the comparison
is sensitive rather than vacuously true.

## 7. The knowledge-component variants (WP3.7-B)

### 7.1 Why there is no public QC reference

The public pyKT toolkit provides **no** knowledge-component-aware DKT or
DKVMN model. There is therefore **no** public full-model QC reference,
and none is fabricated here. The QC variants are verified in two
separate parts:

* **shared component parity** against the public pyKT backend, and
* **independent KC representation checks** computed from directly
  checkable tensor constructions in the test module, never by calling the
  production aggregation helper to produce the expected value.

### 7.2 The DKT-QC representation

| Item | Value |
| --- | --- |
| KC aggregation rule | the **mean** of `concept_interaction_emb[kc + n_concepts * response]` over the row's knowledge components |
| Duplicated concept | counted in the mean, so the duplicate of one concept equals that concept's entry |
| Missing concept | contributes **exactly zero** |
| Question-response representation | `interaction_emb[q + n_questions * r]`, unchanged |
| Combination | the KC contribution is **added** to the question-response embedding |
| Recurrent input dimension | `emb_size`, unchanged |
| Shared recurrent component | the public pyKT `LSTM` |
| Prediction head | the public pyKT `out_layer`, unchanged |

### 7.3 The DKVMN-QC representation

| Item | Value |
| --- | --- |
| KC aggregation rule | the **mean** of `human_concept_emb[kc]`; the table is **not** shifted by the response |
| Duplicated concept | counted in the mean |
| Missing concept | contributes **exactly zero** |
| Where the KC enters | the **read vector** that the prediction head consumes |
| Where the KC does **not** enter | the question representation, the attention, the value memory and the erase-add write |

The read/write boundary is **verified**, not assumed: the memory write,
the attention and the raw read are bit-identical with and without the KC
contribution, while the prediction probability changes.

**Multiplicity is recorded, not fully discriminated.** The aggregation
rule above states that a duplicated concept is counted in the mean. The
existing test coverage discriminates the two families differently:

| Family | Discriminating test | Status |
| --- | --- | --- |
| DKT-QC | `tests/test_dkt_semantics.py::test_qc_keeps_duplicate_tokens_and_zero_missing_kc` compares the mixed duplicate tags `(0, 1, 0)` against `(0, 1)` and asserts the KC contribution checksum differs | **discriminated** |
| DKVMN-QC | `tests/test_dkvmn_semantics.py` asserts that a `(0, 1, 0)` row has a non-zero concept checksum | **not discriminated** from de-duplicated averaging by an existing test |
| AR-KT | `tests/test_ar_kt_streaming.py` performs the same multiplicity discrimination | **discriminated** |

For DKVMN-QC a single duplicated concept alone is numerically identical
to the de-duplicated mean, and the existing test does not compare the
mixed-duplicate case against the de-duplicated mean. The stated rule is
the implemented rule; it is simply not pinned by a discriminating test for
DKVMN-QC. This is a **narrow, non-blocking coverage gap**, not a
statement that the rule differs from what is documented.

### 7.4 Restricted reduction conditions

Both QC variants reduce exactly to their Q-only counterpart when the KC
table is all zero:

| Reduction | Max prediction difference |
| --- | --- |
| DKT-QC with a zero KC table vs DKT-Q | `0.0` |
| DKVMN-QC with a zero KC table vs the public pyKT DKVMN | `0.0` |

This is a mathematically legitimate restricted condition. It does **not**
establish that the public pyKT model is a full QC model.

**Distinguishing the KC effect from a parity error.** Two different
quantities must not be conflated:

| Quantity | What it measures | Expected value |
| --- | --- | --- |
| **KC effect** | the prediction difference between the **non-zero-KC** DKVMN-QC execution and the **zero-KC** DKVMN-QC execution | non-zero; this is the intended effect of the knowledge-component table |
| **parity error** | the prediction difference between the **zero-KC** DKVMN-QC execution and the **public pyKT** DKVMN execution | `0.0`; the zero-KC reduction must reproduce the public reference exactly |

A non-zero **KC effect** is not a parity error, and a non-zero **parity
error** would be a defect. The WP3.7-B evidence JSON carries the KC
effect value in both a `recorded_differences` block and a
`restricted_reduction` block, where the latter label can be misread as
asserting a zero-KC-versus-public-parity error. The value itself is
correct and is the expected KC effect; only the label is ambiguous. The
authoritative statement is the table above.

### 7.5 The minimal neural execution boundary

**Multi-row bundles.** Every row of one bundle is predicted from a single
shared pre-bundle state, and the outcome is committed after the bundle.
Flipping the response of the first row changes neither its own prediction
nor the other rows of its bundle, and it changes the rows of the next
bundle.

The bundle semantics differ from the row-wise public pyKT sequence
execution by construction: the public execution consumes the response of
a step and the resulting output is the prediction for the **subsequent**
target, while the bundle predicts every row from the state that existed
before the bundle. The difference is measured and explained, not claimed as
parity.

**Problem-OOV and metric mask.** All four neural variants are
state-transparent: a problem-OOV row never enters the neural state and
never enters the metrics. A metric-masked **known** row is kept in the
execution sequence and is excluded only from the metric computation. The
psychometric OOV semantics of WP3.6-R act on IRT and AR-KT and do not
change the neural rule.

**Checkpoint restore.** The DKT runtime file stores the model state dict
and the learner-specific hidden and cell state; the DKVMN runtime file
stores the model state dict and the learner-specific value memory. Both
store the state **after** the recorded run.

The two families are **not** equally covered, and the difference is
recorded rather than smoothed over:

| Family | Verified by an existing test | Not verified |
| --- | --- | --- |
| DKT-Q | numeric weight restore: reloading the file and replaying the same rows reproduces the original predictions and hidden states within tolerance (`test_c3_the_dkt_runtime_restores_the_weights_exactly`) | arbitrary mid-sequence continuation |
| DKVMN-Q | the restored memory is present with the expected shape, and a continuation from the stored memory is verified to be a **different** execution (`test_c3_the_dkvmn_runtime_restores_the_weights_and_the_memory`) | numeric weight-restore equality of the DKVMN predictions; arbitrary mid-sequence continuation |

**Arbitrary mid-sequence continuation** is **not verified** for either
family and is reported as an explicit limitation. The checkpoint format
was not modified.

## 8. Correspondence matrix

| Model | Correspondence class | Public reference |
| --- | --- | --- |
| DKT-Q | full matched wrapper/backend parity | `pykt.models.dkt.DKT` |
| DKVMN-Q | full matched wrapper/backend parity | `pykt.models.dkvmn.DKVMN` |
| DKT-QC | shared component parity + independent KC representation checks | none exists |
| DKVMN-QC | shared component parity + independent KC representation checks | none exists |

Additional classes that apply to individual rows:

* **restricted reduction cases** - the zero-KC reductions of section 7.4;
* **not applicable** - a full public QC model;
* **not verified** - arbitrary mid-sequence continuation, real-data
  benchmarks and full-data pipeline equivalence.

## 9. Scope of this document

This document covers the Q-only models and the representation-specific
KC extensions, plus the minimal neural execution boundary. It does
**not** claim:

* a real-data benchmark;
* full-data pipeline equivalence;
* an independent algorithm correctness proof;
* a public full-model QC correspondence.

## 10. Reproducing

```bash
python -m unittest tests.test_public_pykt_q_backend_parity -v
python -m unittest tests.test_public_pykt_qc_backend_parity -v
```

The modules need no network access, no real dataset, no private
checkpoint and no private project. The test-local helper is
`tests/pykt_q_parity_harness.py`.
