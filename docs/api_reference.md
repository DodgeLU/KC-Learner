# API reference

This is a static reference for the public Python interfaces of KC-Learner
0.3.0. It documents what the package actually exports; it is not a generated
website. Signatures below match the installed source.

Package root: `import kclearner`.

## Data model

### `Interaction`
`kclearner.data.schema.Interaction`

```text
Interaction(interaction_id, learner_id, item_id, correct, kc_ids, order,
            timestamp, bundle_id, split, metric_mask)
```

One source interaction. `kc_ids` is a tuple of integer knowledge-component
ids, `split` is `"train"`, `"valid"`, `"test"` or `None`, and `metric_mask`
marks whether the row is eligible for metrics.

- `.to_dict() -> dict[str, Any]`

### `StreamingRow`
`kclearner.models.streaming.StreamingRow`

```text
StreamingRow(student_idx, problem_idx, group_id, correct, tag_idxs=(),
             interaction_id="", timestamp_ms=0, group_last_timestamp_ms=0,
             is_problem_oov=False)
```

One execution row in dense index space. `group_id` is the bundle id
(`solving_id`). `is_problem_oov` is an explicit marker for a row whose item
is outside the item vocabulary; it is never inferred from the dense index.

### `StreamingResult` and `StreamingRowTrace`
`StreamingResult(rows)` holds the per-row trace of one streaming pass.
`StreamingResult.run_spans()` returns the executed contiguous spans as
`(row_index, run_id, run_start, run_end, ...)` tuples.

`StreamingRowTrace` records, per row: `theta_pre`, `b_pre`, `probability`,
`correct`, `theta_post`, `b_post`, `p_global`, `p_art`, `kc_ids`,
`r_post_pre`, `r_bar`, `e_group`, `k_c`, and `r_post_post`.

## Models

### `IRTModel`
`kclearner.models.irt.IRTModel`

```text
IRTModel(n_students, n_problems, n_skills=1, *, theta_lr=0.05, b_lr=0.02,
         theta_l2=0.0001, b_l2=0.0001, learn_b=True, freeze_global_in_eval=True,
         problem_oov_semantics_id=None)
```

- `.run_streaming(rows, phase="train") -> StreamingResult`
- `.save_state(path) -> None`
- `.load_state(path, *, problem_oov_semantics_id=None) -> IRTModel` (classmethod)

The native state file does not carry the problem-OOV semantics, so a restore
declares it explicitly. `None` resolves to the historical default.

### `ARKTModel`
`kclearner.models.ar_kt.ARKTModel`

```text
ARKTModel(n_students, n_problems, n_skills, *, eta_r=0.2, theta_lr=0.05,
          b_lr=0.02, theta_l2=0.0001, b_l2=0.0001, learn_b=True,
          freeze_global_in_eval=True, residual_update="ednet_token",
          problem_oov_semantics_id=None)
```

Same `run_streaming`, `save_state` and `load_state` interface as `IRTModel`.

### Metrics
`kclearner.models.metrics`

- `metric_auc(y, p) -> float`
- `metric_brier(y, p) -> float`
- `metric_nll(y, p) -> float`

`y` and `p` are NumPy arrays of labels and probabilities.

## Data loading and preparation

- `load_ednet_kt1_interactions(interactions, questions) -> EdNetKT1LoadResult`
- `load_ednet_question_metadata(source) -> tuple[EdNetQuestionMetadata, ...]`
- `parse_ednet_tags(tags, *, question_id=None) -> tuple[int, ...]`
- `ensure_bundle_id(source_bundle_id, interaction_id) -> str`
- `prediction_target_count(interactions) -> int`
- `assign_fractional_bundle_split(interactions, *, train_fraction, valid_fraction) -> tuple[Interaction, ...]`
- `make_toy_interactions() -> tuple[Interaction, ...]`
- `CORRECTED_PREPROCESSING_ID == "ednet_question_tags_corrected_v1"`

Supporting records: `EdNetKT1LoadResult`, `EdNetFilterStats`,
`EdNetDiagnostics`, `EdNetQuestionMetadata`, `DropReasonCount`,
`EdNetAdapterError`, `EdNetTagParseError`.

## Validation

- `DatasetValidator().validate(interactions, *, check_temporal=True, check_bundle_contiguity=True) -> ValidationResult`
- `DatasetValidator().report_duplicate_kc(interactions) -> tuple[ValidationIssue, ...]`

`ValidationResult.issues` is a tuple of `ValidationIssue(code, message,
interaction_id)`.

## Bundle semantics

- `replay_bundle_pre_state(interactions) -> tuple[BundleStepRecord, ...]`

`BundleStepRecord(interaction_id, learner_id, bundle_id, order,
pre_bundle_update_count)` describes the predict-before-update state of one
row.

## Lifecycle entry points

The formal lifecycle is exposed through the module-level functions below,
not through the package root.

### Reference path
`kclearner.experiments.runner`, `kclearner.experiments.freeze`,
`kclearner.experiments.evaluate`, driven by the CLI.

```text
python -m kclearner.experiments.cli prepare ...
python -m kclearner.experiments.cli run ...
python -m kclearner.experiments.cli evaluate ... --enable-test-execution
```

`run` writes `freeze_manifest.json` after formal TRAIN and VALID. TEST is a
separate `evaluate` command requiring the freeze, the TRAIN-only checkpoint
and explicit `--enable-test-execution`.

- `evaluate_prepared(..., device=None) -> dict` evaluates one prepared
  dataset. `device` selects the execution device of a neural evaluation;
  `None` keeps the historical CPU behaviour. It is ignored by the
  psychometric path, which always replays on CPU. An explicit CUDA request
  that is unavailable raises `DeviceError` rather than falling back.
- `_resolve_neural_device(model, device)` returns the torch device for a
  neural evaluation, or `None` for the CPU default.

### Device selection and checkpoints
`kclearner.experiments.neural_training`

- `resolve_device(requested: str) -> torch.device` resolves `auto`, `cpu`,
  or `cuda`. `auto` picks CUDA when available. An explicit `cuda` request
  raises `DeviceError` when CUDA is unavailable; there is no fallback.
- `DeviceError` is the exception raised for an unusable device request.
- `fit_neural(..., requested_device=...)` records `requested_device` and
  `resolved_device` in its report and in `environment.json`.
- `load_checkpoint(path, model, optimizer=None) -> dict` restores a best
  checkpoint. Weights are restored onto CPU first, so a checkpoint saved on
  CUDA loads into a CPU model and vice versa. When an optimizer is supplied
  its state is restored natively onto the device of the parameters.
- `CHECKPOINT_FORMAT == "kclearner_neural_checkpoint_v1"`.

CUDA execution is supported for `dkt_q`, `dkt_qc`, `dkvmn_q`, and `dkvmn_qc`
only. IRT and AR-KT always execute on CPU.

### External path
`kclearner.experiments.external_formal`

- `materialize_formal_directory(canonical_dir, formal_dir)`
- `run_external_formal(formal_dir, adapter_spec, config, *, phase_state_semantics_id, runs_dir, access)`
- `write_external_freeze(formal_run, formal_dir, access=...)`
- `authorize_external_test(freeze_path, formal_dir, adapter_spec, config, *, enable_test, access=...)`

An adapter must satisfy the contract in `docs/external_model_adapter.md`.

## Synthetic end-to-end example

`kclearner.examples.synthetic_irt_workflow`

```text
python -m kclearner.examples.synthetic_irt_workflow --output-dir <dir> [--enable-test]
```

- `run_demo(output_dir, *, seed, enable_test=False) -> dict`
- `run_synthetic_irt_formal(workspace, *, seed, learner_count, item_count, kc_count, ...) -> SyntheticFormalResult`
- `freeze_synthetic_irt(result, *, config=None) -> SyntheticFreezeResult`
- `authorize_synthetic_test(result, *, enable_test=False, config=None) -> SyntheticTestResult`

The demo writes `synthetic_demo_summary.json` and refuses to overwrite an
existing run.

## CLI

`kclearner` (console script) or `python -m kclearner.experiments.cli`:

- `prepare`
- `run`
- `run-canonical`
- `run-external`
- `evaluate`

See `README.md` and `docs/installation.md` for full arguments.
