# Algebra 2005-2006 preparation infrastructure (WP4-B1)

This document describes the TRAIN-side preparation infrastructure added
for WP4-B1. It is a **scope** document: it states what the new modules
do, what they deliberately do not do, and which access rule they
enforce.

## Modules

| Module | Responsibility |
| --- | --- |
| `kclearner/data/algebra2005_access.py` | Role-restricted archive access. Opens the approved TRAIN member only. |
| `kclearner/data/algebra2005_prepare.py` | Source schema parsing, KC parsing, the official `step_time` rule, tie diagnostics, row accounting, and the TRAIN-side diagnostic functions. |
| `kclearner/data/algebra2005_report.py` | Runs the diagnostics over the authorized member and writes the aggregate evidence JSON. |

## The access rule

`RoleRestrictedArchiveReader` implements an **explicit allowlist**: the
single authorized member is `algebra_2005_2006_train.txt`.

* A request for any other member is **rejected before the member is
  opened**. The rejection path never calls `ZipFile.open` and never
  touches the member's bytes.
* `algebra_2005_2006_test.txt` and `algebra_2005_2006_master.txt` are
  sealed under the current policy. They are named in
  `SEALED_MEMBER_NAMES` so that an explicit request produces a precise,
  auditable rejection rather than a generic allowlist failure.
* The archive is **never extracted wholesale**. The TRAIN member is
  streamed.
* Archive directory metadata is read only to locate the authorized
  member and to diagnose its absence.
* Every attempt is recorded in an `AccessLedger`, which reports the
  names actually opened, the names rejected, and the content-access
  counter for each sealed member.

`materialize_formal_directory` is **not** used. It requires every
split, including TEST, and is inappropriate for this phase.

## The official ordering rule

```
step_time = Correct Transaction Time   (when available)
            Step End Time                (otherwise)
```

* `First Transaction Time` is never substituted.
* The source `Row` column is never used as an authoritative ordering
  key.
* The source row index provides a deterministic **computational**
  ordering and tiebreak only. It is never an authoritative temporal
  claim and never the canonical interaction identity.

## The multi-KC policy

The canonical representation preserves the original atomic KC
identities and the original multi-KC sets. The composite encoding is a
**model-side AKT projection** only:

* unordered-set semantics,
* atomic KC indices sorted and deduplicated deterministically,
* composite tuples serialized with length prefixing, so two different
  sets cannot collide,
* a separate model-side composite vocabulary,
* multi-KC interactions are **not** filtered,
* one interaction is **not** expanded into multiple response targets,
* an authoritative model vocabulary is **not** built from TEST data.

No token list is published by the diagnostics.

## Row accounting

The row accounting is an **exact partition of the observed released
TRAIN-side rows**:

```
observed_source_rows
  == validly_parsed_rows
   + excluded_missing_learner
   + excluded_missing_response
   + excluded_invalid_response
   + excluded_missing_step_time
   + excluded_missing_kc
```

The denominator is the population this phase actually read. It is
explicitly **not** the global pre-discard population, which is unknown.
The official discarded-tail count is reported as `null` with the status
`NOT_ESTABLISHED` and is deferred to the authorized WP4-D stage; the
unknown discarded rows are **not** asserted to be zero. The full
five-term invariant from WP4-A-R2-Final-R1 §3.4a is conditional on
obtaining a sufficient authorized source population at WP4-D.

## Deliberately out of scope

This phase does not produce a canonical dataset, a final vocabulary, a
dataset logical identity, a formal checkpoint, a freeze, or any TEST
access. It does not train or evaluate a model.
