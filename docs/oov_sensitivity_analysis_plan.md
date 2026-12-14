# WP5 sensitivity analysis plan: historical versus corrected problem-OOV semantics

This file is a **plan**. It was written without reading any real data, and
none of the numbers below are filled in. It exists so that a future
comparison between the historical and the corrected ASSISTments protocol is
pre-registered in its design, not decided after the fact.

The comparison is **not** authorised by this document. It requires its own
run authorisation and its own protocol, configuration, and freeze evidence.

## 1. The one thing that changes

Everything except one variable is held fixed:

| Held fixed | Value |
| --- | --- |
| Dataset version | `assistments2017` / `assist17_primary_v1` |
| Split membership | `assist17_b_temporal_bundle_safe_v1` (BASE `B_temporal_v1`) |
| Vocabulary | `assist17_train_valid_problem_skill_v1`, the TRAIN+VALID item / KC / learner vocabulary |
| Known-item indexing | lexicographic problem-id string order over TRAIN+VALID; the dense index `0` is the real item `"10"` |
| Learner indexing | lexicographic student-id string order over TRAIN+VALID |
| Model hyperparameters | the frozen MAIN_V1 recipes, verbatim |
| Training configuration | bundle `(student_id, timestamp)`, predict-before-update, phase-specific item freezing |
| Seeds | the closed publication set `[42, 43, 44, 45, 46]` |
| Device and dtype | the recorded requested / resolved device; `float64` for IRT and AR-KT |
| Bundle rules | unchanged |
| Metric eligibility | unchanged |

The **only** changed variable is the problem-OOV execution semantics:

| Arm | `problem_oov_semantics_id` | `protocol_id` |
| --- | --- | --- |
| A (historical) | `legacy_problem_oov_sentinel_aliasing_v1` | `ASSISTMENTS2017_MAIN_V1` |
| B (corrected) | `problem_oov_neutral_difficulty_v1` | `ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1` |

## 2. Design rules

1. The two arms must be run as **two separate formal experiments**, each
   with its own protocol, configuration, run directory, and freeze manifest.
   The identifiers, the configuration hashes, and the freeze identifiers
   differ, and that difference is the point.
2. A checkpoint, a freeze manifest, or a TEST authorisation from one arm
   must **not** be reused for the other arm, even where the underlying
   numbers happen to be numerically compatible. The native checkpoint format
   does not carry the OOV execution semantics; a restore declares the
   semantics explicitly, and that declaration is part of the experiment
   identity, not a numeric detail.
3. The choice of the neutral difficulty was **pre-determined** as a
   scientific design decision in the OOV-01 correction. It is **not** chosen
   on the basis of any TEST result. No arm is selected because it scored
   better on TEST.
4. No TEST metric is used to select the OOV difficulty convention, the
   architecture, the hyperparameters, the seeds, the vocabulary, the split,
   or anything else.

## 3. What to report

### 3.1 Structural counts

- the number of problem-OOV rows, per split and per phase;
- the number of affected learners;
- the number of learners that still have metric-eligible interactions
  **after** their last problem-OOV row.

### 3.2 Prediction and state differences

For every metric-eligible row, the difference between arm A and arm B:

- the headline prediction (`p_art` for AR-KT, `p_global` for IRT);
- the global prediction `p_global` for AR-KT as well;
- the learner ability `theta` before and after each bundle;
- the AR-KT knowledge-component residual `r_post` before and after each
  bundle;
- the global item difficulty `b` before and after each bundle.

The difference must be reported as a distribution, not only as a mean or a
maximum, and the number of rows with a non-zero difference must be
reported next to it.

### 3.3 Aggregate metrics

For each arm, and for the paired difference:

- AUC, NLL, Brier, and the eligible `n`.

The eligible `n` is expected to be identical between the arms, because the
metric eligibility rule is unchanged. A difference in `n` is a **bug**, not
a finding, and must be investigated before anything else is reported.

### 3.4 Identity evidence

- the `config_hash` of each arm;
- the `freeze_id` of each arm;
- the checkpoint SHA-256 of each arm;
- the `problem_oov_semantics_id` recorded in each freeze identity;
- the protocol identifier of each arm.

### 3.5 Neural families

DKT-Q, DKT-QC, DKVMN-Q, and DKVMN-QC are **state-transparent** for
problem-OOV rows and their OOV semantics are unchanged. They are therefore
expected to be **identical** between the arms. Any difference is a defect,
not a finding, and must be reported as such.

## 4. The controlled-comparison option

If the real training phase turns out to contain **no** problem-OOV rows,
and the training behaviour is confirmed to be identical between the arms,
then the same TRAIN-only checkpoint may be used for the numerical
comparison, **provided** that separate, legitimate, auditable
protocol / configuration / freeze evidence is built for each arm.

That is a convenience for the comparison only. It is **not** a reuse of an
authorisation. The historical freeze does not authorise the corrected
execution, and the corrected freeze does not authorise the historical
execution. The TEST evaluation gate checks the recorded semantics against
the requested semantics and rejects a mismatch before any TEST row is read.

## 5. What this plan does not do

- It does not fill in any real number and it does not predict that the
  corrected arm performs better.
- It does not authorise the comparison, and it does not authorise a
  re-run of the historical formal experiments.
- It does not change the historical protocol resource, the historical
  fixtures, or any historical evidence file.
- It does not resolve WP3.1-R, and it does not start WP3.7.

## 6. References

- `docs/irt_mathematical_specification.md` section 8.3 — the corrected IRT
  problem-OOV execution semantics.
- `docs/arkt_mathematical_specification.md` section 9.5 — the corrected AR-KT
  problem-OOV execution semantics.
- `docs/regression_validation.md` section 8 — the historical fixture, the
  corrected fixtures, and the IDX-01 boundary validation.
- `wp3_evidence/wp3_6_r/wp3_6_r_oov_semantics_correction_evidence.json` —
  the OOV-01 correction evidence.
