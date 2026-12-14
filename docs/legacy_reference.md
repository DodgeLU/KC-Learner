# Legacy regression reference

`project_c/` is not part of this repository. Where a local checkout exists,
`project_c/` next to this repository is a read-only regression reference.
KC-Learner does not modify it, copy its checkpoints, or import it. Paths below
are repository-relative; the private legacy artifacts are not distributed.

## EdNet

The formal legacy regression target is the current **dev5000** path.

- Split: `ednet_split_v1`, directory
  `project_c/data_proc/ednet_kt1/ednet_kt1_pilot_v1_from_v2_split_v1`
- Cohort: dev5000
- Models: IRT, AR-KT, DKT-Q, DKT-QC, DKVMN-Q, DKVMN-QC
- Neural model seeds in the frozen summary: 42, 43, 44
- IRT / AR-KT checkpoints:
  `project_c/final_valid_pt/EdNet/IRT/ednet_irt_dev5000/`
  `project_c/final_valid_pt/EdNet/AR-KT/ednet_ar_kt_dev5000/`
- Result summary: `project_c/final_test_results/EdNet/`

Legacy preprocessing id: `ednet_kt1_preproc_v1`. That pipeline parses
`tags="-1"` from `questions.csv` into tag id `-1`, which may later be mapped to
a dense KC index. This behaviour is preserved.

## Corrected EdNet preprocessing

KC-Learner id: `ednet_question_tags_corrected_v1`.

```text
tags = "-1"        ->  no KC annotation  ->  kc_ids = ()
blank / missing    ->  kc_ids = ()
tags = "5;-1;2"    ->  error (mixed -1 is still invalid)
non-integer token  ->  error naming question_id, raw tags, invalid token
```

Valid tags keep their source order, including repeated tokens. `"5;2;5"`
stays `(5, 2, 5)`; nothing is de-duplicated. The public rebuild identity is
`ednet_kt1_corrected_v1`: it reads each learner's raw KT1 CSV, keeps file row
order, and defines a bundle as `(user_id, solving_id)`. It does not read
interim shards. dev5000 is the first 5000 user ids in lexicographic order over
the TRAIN union VALID user ids of the historical `ednet_split_v1`. The user id
list is written only to a local `generated/` directory; the repository keeps
only its SHA-256.

Differences from the legacy parquet fall into three classes. Intentional
corrections: restore source row order, restore the `(user_id, solving_id)`
bundle, and treat `tags="-1"` as a missing KC. Retained eligibility rules:
empty or invalid answers are still filtered; 222 empty-answer rows are not a
new drop rule. Representation differences: canonical columns, and source ids
stored in the parquet; the dense indices used for publication are determined
separately by the 12,259 items and 188 KCs (after removing `-1`) of the
`ednet_split_v1` TRAIN+VALID population. The formal experiment protocol is in
`docs/final_experiment_protocol.md`.

> KC-Learner uses source-faithful preprocessing for EdNet. Valid
> dataset-provided annotations and source interaction order are preserved.
> Dataset-specific missing/sentinel encodings are normalized, while potential
> source-data irregularities are reported rather than silently corrected.

- Repeated attempts are allowed. Multiple observations of the same
  `question_id` are not automatically deleted as duplicates.
- Duplicate KC tokens in question metadata are preserved as-is.
- `solving_id` only defines the bundle `(learner_id, solving_id)`; it is not
  used to reorder history.
- Replay order is the filtered source record order, also within a bundle.
- Timestamps are metadata and diagnostics only. solving_id or timestamp
  inversions are recorded in diagnostics, never used to drop or reorder rows.
- `user_answer="-1"`, empty answers, abnormal answers and missing question
  metadata are filtered and counted by reason, never written as `correct=0`.

The `bundle_id` in `questions.csv` is a content identifier, recorded as
`content_bundle_id`. It is not an interaction bundle.

The generic `assign_fractional_bundle_split()` only writes split labels for
synthetic or custom data; it does not change row order. It splits by
first-appearance order of bundles. It is not used for the formal EdNet legacy
regression and does not rewrite the dev5000 parquet.

## Formal EdNet regression contract

The legacy regression reference is the combination of three things and is
not regenerated:

```text
formal dev5000 existing split labels
+ physical row order stored inside each split parquet
+ actual legacy bundle execution behavior
```

Do not reorder by `solving_id` or timestamp, and do not replace existing
split labels with the fractional splitter.

Within the dev5000 TRAIN / VALID / TEST parquet, many `(user_id, solving_id)`
pairs are not contiguous in a learner's physical subsequence. The formal
runner does not merge those rows into one logical bundle. The execution unit
is a contiguous physical segment: it ends whenever `(student_idx,
solving_id)` changes. Within a segment, all rows are predicted first, state
is updated, then the next segment begins.

For IRT and AR-KT, `EdNetARTKTModel.run_streaming` walks the whole DataFrame,
so another learner's rows in between also cut the current segment. DKT and
DKVMN first take a learner subsequence and then cut `BundleSpan`s with
`list_user_bundles` on contiguous solving_id changes, so interleaved learners
do not cut them.

## Corrected EdNet identity

The new public preprocessing keeps `tags="-1"` as a missing KC, keeps valid
tag order and repetition, and keeps source record order. It does not
reproduce legacy predictions numerically. Do not return the public adapter to
the historical `-1` behaviour for parity.

AR-KT prediction-level parity should use a fixed sequence without
`tags="-1"` interactions, or a separate legacy-only fixture.

## ASSISTments 2017

Formal regression target: `ASSISTMENTS2017_MAIN_V1`. The loader is
`kclearner.data.adapters.assistments2017`. It does not read `strict.csv` and
does not compute TEST metrics.

- Source: `project_c/data_proc/assistments2017/primary.csv`
  (`assist17_primary_v1`, `attempt_count == 1`)
- Ordering: stable sort by `(student_id, timestamp)`
- Bundle: `(student_id, timestamp)`. The model `group_id` is the dense index
  of this key over TRAIN+VALID.
- Split: nominal 70/10/20 per learner (`B_temporal_v1`). Bundles spanning
  TRAIN/VALID move wholly to VALID (`assist17_b_temporal_bundle_safe_v1`). The
  VALID/TEST boundary is not closed.
- Vocabulary: string order over TRAIN+VALID. 2909 items, 102 KCs, 1709
  students.
- Rows: TRAIN 299,907, VALID 42,847, nominal TEST 85,741.
- Item OOV appears only in nominal TEST: 949 rows are excluded from metrics.
  IRT / AR-KT still run them in eval with `problem_idx = 0` and update theta
  (AR-KT also updates that skill residual) while `b` is frozen. DKT / DKVMN
  are state-transparent for these rows: no prediction, no LSTM or value
  memory update.
- AR-KT `eta_r = 0.20`, `use_time = False`. The residual is the within-bundle
  mean of `(y - p_global)` per skill, not the EdNet token formula.
- Neural checkpoints: `final_valid_pt/assistments2017/{DKT,DKVMN}/seed_42/{q,qc}/`

`CP2_AR_KT_V0.3` (`eta_r = 0.50`) is a historical protocol, not this
regression path.

## KC-Learner IRT / AR-KT port

The streaming code in `kclearner.models` is a port of
`EdNetARTKTModel.run_streaming` from `project_c/models/ednet_art_kt.py`. It
scans in physical input row order with execution key `(student_idx,
group_id)`. It does not call `replay_bundle_pre_state()`.

IRT uses `use_residual=False`, `eta_r=0`. AR-KT defaults to the EdNet token
residual: `use_residual=True`, `eta_r=0.20`, `use_time=False`. The
ASSISTments checkpoint selects `assistments_skill_mean` separately without
changing the EdNet default.

The public EdNet adapter keeps `tags="-1"` -> `kc_ids=()`. Legacy parity does
not change this; the local window excludes raw tag `-1` directly.

Local comparisons are described in `integration/FIXTURE_MANIFEST.md` and run
only with `python -m unittest discover -s integration -v`.

The native state format is `kclearner_ednet_streaming_state_v1`.
`load_legacy_checkpoint` reads EdNet and ASSISTments MAIN_V1 `.npz` files. The
IRT snapshot has no residual arrays; the AR-KT snapshot carries `r_post`,
`r_seen`, `last_r_update_ts`. `model_id` decides residual updates. This does
not change the public EdNet adapter.
