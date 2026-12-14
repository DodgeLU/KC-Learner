# KC-Learner

KC-Learner is reproducible experimental infrastructure for knowledge-component-aware sequential learner modeling, with a focus on research workflows in educational data mining (EDM) and artificial intelligence in education (AIED).

The Python package name is `kclearner`. The version recorded in `pyproject.toml` and `kclearner.__version__` is `0.3.0`. The published archive of the previous release (v0.2.0) is [10.5281/zenodo.23265408](https://doi.org/10.5281/zenodo.23265408); no archive DOI has been assigned to v0.3.0 yet.

## Overview

KC-Learner is research software for running learner–item–response–knowledge-component logs through a shared experiment path. It makes data semantics, execution assumptions, evaluation conditions, and provenance explicit, supporting reproducible replication, comparison, and extension of learner-modeling experiments. It standardizes interaction records, keeps dataset-specific knowledge-component encodings explicit, and runs several existing learner-model families without forcing them to share one internal mathematical implementation.

It is not a learning-management system, a student-facing tutor, a recommendation system, or a new state-of-the-art knowledge-tracing algorithm.

## Installation

KC-Learner is a Python package with a lightweight core and two optional
extras. The full guide is in [`docs/installation.md`](docs/installation.md).

```bash
# Core: numpy only. Protocol resolution, CLI, IRT and AR-KT.
python -m pip install .

# Core plus Parquet support: prepare / run / evaluate on prepared data.
python -m pip install ".[parquet]"

# Core plus neural support: DKT-Q, DKT-QC, DKVMN-Q, DKVMN-QC.
python -m pip install ".[neural]"

# Everything, plus the build tooling.
python -m pip install -e ".[parquet,neural,dev]"
```

For a CPU-only PyTorch build, install torch from the PyTorch CPU index
first:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install ".[neural]"
```

Python 3.10 or newer is required. No GPU is required: IRT and AR-KT always
execute on CPU, and CUDA is optional for the neural families.

### Verifying an installation

```bash
python -c "import kclearner, importlib.metadata as m; print(kclearner.__version__, m.version('kclearner'))"
python -m kclearner.experiments.cli --help
```

The two version numbers must be identical. The installed console script
`kclearner` is equivalent to `python -m kclearner.experiments.cli`.

### Reproducibility environment

`requirements/reproducibility-cpu.txt` and
`requirements/constraints-cpu.txt` pin the environment that was actually
validated. They pin the direct dependencies; they are pinned requirements
and constraints, not a full transitive lock. The dependency audit behind
them, the torch CPU installation source, and the NumPy/pyarrow ABI
observations are in
[`docs/reproducible_environment.md`](docs/reproducible_environment.md).

## Workflow

KC-Learner has three usage levels. They do not share one raw-data loader.

1. Installation and interface verification. This checks the canonical interaction representation. It does not train the bundled models.

```bash
pip install -e .
python examples/toy_dataset.py
```

Expected first line:

```text
interactions=7 targets=7 ok=True
```

2. Reference datasets. EdNet-KT1 and ASSISTments 2017 each have a source-faithful adapter and a `prepare` command. Do not convert those raw files into the external canonical directory by hand. Preparation writes dataset-specific artifacts, including Parquet splits, manifests, vocabularies, and provenance records. Commands are in [Data availability and third-party datasets](#data-availability-and-third-party-datasets).

3. External extensions. A dataset from outside those two adapters must already satisfy the canonical dataset contract. KC-Learner does not convert an arbitrary raw educational archive. The user supplies the interaction records, vocabulary files, split roles, bundle semantics, metric-eligibility semantics, OOV representation semantics, and provenance. See [Extending KC-Learner](#extending-kc-learner).

## Key features

- One interaction remains one prediction target, including items with several knowledge components.
- Canonical interaction checks for identity, order, bundles, and time.
- EdNet-KT1 and ASSISTments 2017 adapters, plus a synthetic dataset that does not read those sources.
- Source order and repeated knowledge-component tokens are preserved. A missing EdNet tag is an empty `kc_ids` tuple, not an invented `UNKNOWN_KC`.
- Bundle-aware sequential execution, including predict-before-update behavior.
- Six bundled reference models. Question-only and KC-aware pairs exist only for the bundled DKT and DKVMN variants.
- Run artifacts that record the config hash, environment, and dataset identity.
- Unit and semantic tests on synthetic data. Local regression checks stay outside the default test command.

## Supported learner-model families

The families do not share one internal update rule.

- Psychometric / online latent-state: `irt`, `ar_kt`
- Recurrent: `dkt_q`, `dkt_qc`
- Memory-augmented: `dkvmn_q`, `dkvmn_qc`

| Model | Family | KC-aware comparison |
| --- | --- | --- |
| IRT | Psychometric | Residual layer off. The prediction is learner ability minus item difficulty. |
| AR-KT | Psychometric | KC residual on the same streaming state |
| DKT-Q | Recurrent | Question-response only |
| DKT-QC | Recurrent | KC interaction representation |
| DKVMN-Q | Memory-augmented | Question-response only |
| DKVMN-QC | Memory-augmented | KC embedding used when that variant is selected |

`Q` variants do not consume knowledge-component ids. `QC` variants do. KC-Learner does not automatically generate a Q version and a QC version for an arbitrary model. Those paired comparisons are implemented only for the bundled DKT and DKVMN classes. A new external model must supply its own KC-aware implementation and its own non-KC implementation when that comparison is wanted.

IRT and AR-KT are deterministic; seed 42 is stored as provenance only. Formal neural runs accept only the frozen publication seeds: EdNet `42, 43, 44` and ASSISTments `42, 43, 44, 45, 46`. Dry-run and smoke may use another integer seed, and those runs set `publication_protocol` to false. LSTM and DKVMN modules come from `pykt-toolkit==0.0.38` when the neural extra is installed.

## Supported datasets

- EdNet-KT1, through the corrected adapter `ednet_kt1_corrected_v1`
- ASSISTments 2017, through `load_assistments2017_main_v1`
- Synthetic interactions from `make_toy_interactions()`

## Extending KC-Learner

KC-Learner can run two kinds of extension beside the reference datasets and the six reference models:

1. External canonical datasets.
2. External learner-model adapters.

Externally prepared canonical datasets can be integrated through the dataset contract. KC-Learner does not read an arbitrary raw archive and infer that contract. The directory must already contain interaction records, ordered learner, item, and KC vocabularies, split roles, bundle semantics, metric-eligibility semantics, OOV representation semantics, and provenance.

External models participate through representation-specific adapter contracts. The two families are psychometric streaming and neural bundle. Following a contract means the implementation declares execution, traversal, checkpoint, and OOV-state semantics and returns probabilities in the runner's row order. It does not mean automatic benchmark compatibility, automatic Q/QC generation, predictive equivalence with a bundled model, or superiority over the bundled models. A Python class that can be imported is not, by itself, a formal experiment.

The software guarantees controlled execution and comparison under the contracts that the dataset and the adapter declare. It does not guarantee that every model works well on every dataset, that every external dataset is automatically compatible, or that an external implementation generalizes.

Reference EdNet and ASSISTments runs stay on their existing commands. They are not migrated onto the external adapter path.

- [External dataset contract](docs/external_dataset_contract.md)
- [External model adapter](docs/external_model_adapter.md)
- [External formal workflow](docs/external_formal_workflow.md)
- [API reference](docs/api_reference.md)
- [IRT mathematical specification](docs/irt_mathematical_specification.md)
- [Regression validation](docs/regression_validation.md)
- [Problem-OOV sensitivity analysis plan](docs/oov_sensitivity_analysis_plan.md)

`examples/toy_streaming_adapter.py` and `examples/toy_neural_adapter.py` show the two adapter shapes. They are architecture demonstrations. They are not benchmark models, scientific performance results, or replacements for IRT, AR-KT, DKT, or DKVMN.

Non-formal external TRAIN then VALID is available as `run-external`. The formal external freeze and TEST workflow is a Python API, documented in the formal-workflow note. It has no CLI command.

## Data availability and third-party datasets

KC-Learner does not redistribute EdNet-KT1 or ASSISTments 2017. Raw archives, per-user interaction dumps, processed cohorts, and locally generated publication files are not part of this repository. `generated/` and `runs/` are gitignored.

These datasets are third-party resources. The KC-Learner software license does not cover them. Users obtain each dataset from its provider and comply with that provider's access rules and terms. Do not commit dataset files, access tokens, or provider credentials into this repository.

### EdNet-KT1

The provider repository is [riiid/ednet](https://github.com/riiid/ednet). Its README publishes the KT1 archive link `https://bit.ly/ednet_kt1` and the contents archive link `https://bit.ly/ednet-content`. That README states that the dataset is released under Creative Commons Attribution-NonCommercial 4.0 International for research purposes. KC-Learner does not restate that statement as its own license grant.

KT1 is a directory of per-user files named `{user_id}.csv`. The contents archive supplies the question table with columns `question_id`, `bundle_id`, `explanation_id`, `correct_answer`, `part`, `tags`, and `deployed_at`. Pass that questions CSV to the adapter. Required interaction columns are `user_id`, `timestamp`, `solving_id`, `question_id`, and `user_answer`. Preparation reads a directory of `{user_id}.csv` files plus the questions CSV. It does not ship a user-id list.

```bash
python -m kclearner.experiments.cli prepare --dataset ednet_kt1 --raw-dir /path/to/KT1 --questions /path/to/questions.csv
```

`prepare` requires the parquet extra (`pyarrow`). The command writes `generated/ednet_kt1_corrected_v1/` unless `--output-dir` is set. It applies the historical frozen 50k sampler, then the dev5000 cohort. The publication vocabulary is the 50k TRAIN+VALID item and KC sets. The dataset logical hash does not include the model, seed, device, or Parquet bytes. A later prepare of the same inputs reuses a completed directory when the identity matches. `--rebuild` is the explicit rebuild switch.

Historical EdNet IRT and AR-KT checkpoints were trained on `ednet_kt1_preproc_v1` split parquets, not on this corrected order. Those predictive numbers are not an oracle for the corrected dataset. See `docs/historical_psychometric_outputs.md`.

The question table's `bundle_id` is content identity. The interaction bundle is `(learner_id, solving_id)`. Preparation keeps learner interaction order, multi-KC tag order and repeats, and writes a missing EdNet tag as an empty KC tuple rather than an invented id. This directory is the reference artifact. It is not the external canonical dataset directory.

### ASSISTments 2017

Obtain ASSISTments 2017 through the access procedure published by the ASSISTments data provider, and comply with the applicable terms of use. The provider page for the 2017 data-mining competition dataset is:

https://sites.google.com/view/assistmentsdatamining/dataset

That page states that access requires signup, that the dataset link is sent by email, and that use requires agreement to the provider's Terms of Use. The page text fetched for this release does not include a stable form URL, so this README does not invent one.

`load_assistments2017_main_v1` expects columns `student_id`, `problem_id`, `skill_id`, `correct`, `timestamp`, and `attempt_count`. There is no required path inside this repository.

```bash
python -m kclearner.experiments.cli prepare --dataset assistments2017 --raw-file /path/to/primary.csv
```

This also requires `pyarrow`. The default output is `generated/assistments2017_main_v1/`. Rows with `attempt_count` other than 1 are excluded. Blank skills are dropped and counted. Retained rows are ordered by `student_id`, then `timestamp`, then source-file order, and the vocabulary is built from those rows. The execution bundle is `(student_id, timestamp)`. TRAIN and VALID rows that fall inside that vocabulary are metric-eligible. On TEST, a row outside the TRAIN+VALID problem, skill, or learner vocabulary is not metric-eligible. This directory is the reference artifact. It is not the external canonical dataset directory.

On ASSISTments TEST, 949 item-OOV rows stay in the IRT and AR-KT sequence, use problem index 0, and are excluded from metrics. DKT and DKVMN drop those same rows from state and from metrics. The two rules are intentionally different.

### Problem-OOV execution semantics

The IRT and AR-KT families support two selectable problem-OOV execution semantics. They are selected by an explicit identifier, and they are bound into the run configuration, the configuration hash, the freeze identity, and the TEST evaluation gate.

| Identifier | Behaviour |
| --- | --- |
| `legacy_problem_oov_sentinel_aliasing_v1` | The historical MAIN_V1 behaviour. A problem-OOV row reads `b[item_index]`, which for the sentinel index `0` is the difficulty of the real item that occupies that dense index. |
| `problem_oov_neutral_difficulty_v1` | The corrected behaviour. A problem-OOV row reads the fixed neutral difficulty `0.0`. It never reads and never writes a real item difficulty. |

The historical identifier is the default, so an existing entry point keeps its exact result and no run changes silently. The corrected identifier must be selected explicitly, either through the protocol resource or through the `--problem-oov-semantics` flag on `run` and `evaluate`. An unknown identifier is rejected; it never silently falls back to either behaviour.

Under the corrected semantics:

- a problem-OOV row is identified by an explicit `is_problem_oov` marker on the execution row, never by the dense item index and never by the metric mask;
- a known item at dense index `0` keeps its own difficulty and its own item update;
- an ordinary metric-ineligible known item is not treated as out-of-vocabulary;
- the learner ability update, the AR-KT anchor update, the applicable knowledge-component residual innovation, the knowledge-component multiplicity, the missing-knowledge-component behaviour, and the metric exclusion are unchanged;
- the corrected neutral difficulty is a declared execution convention, not an estimate of the true difficulty of an unknown item.

The corrected semantics has its own protocol identity:

```text
ASSISTMENTS2017_MAIN_V1                  historical
ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1   corrected
```

The historical protocol resource `configs/assistments2017/protocol.json` is unchanged. The corrected resource is `configs/assistments2017_oov_neutral/protocol.json`. The two protocols describe the same dataset, split, vocabulary, known-item indexing, hyperparameters, seeds, bundle rules, and metric eligibility, and they differ only in the problem-OOV execution semantics. Their run identifiers, configuration hashes, and freeze identifiers differ, and a freeze recorded under one semantics does not authorize an execution under the other.

The native checkpoint format is unchanged and does not carry the semantics, so a restore declares the semantics explicitly. Numerical checkpoint compatibility is not an experiment identity that may be reused across protocols.

The real-data magnitude of the difference is **not measured**. See `docs/irt_mathematical_specification.md` section 8.3, `docs/arkt_mathematical_specification.md` section 9.5, and `docs/regression_validation.md` section 8.

## Installation

Python 3.10 or newer.

```bash
pip install -e .
```

Neural models:

```bash
pip install -e ".[neural]"
```

Parquet reads and writes import `pyarrow`. Core import and the synthetic example do not. There is no version pin:

```bash
pip install -e ".[parquet]"
```

The console script is `kclearner`. If that script is not on `PATH`, use `python -m kclearner.experiments.cli`.

Core import does not import torch or pyarrow. `prepare`, and any run that reads a prepared Parquet dataset, imports pyarrow. Neural model construction imports torch and pyKT only for `dkt_q`, `dkt_qc`, `dkvmn_q`, and `dkvmn_qc`.

One CPU smoke that completed on prepared EdNet data used Python 3.10.18, torch `2.13.0+cpu`, and pykt-toolkit `0.0.38`, with CUDA unavailable. That check covered all four neural models for one epoch, checkpoint write, and checkpoint restore. It does not promise the same bitwise result on every torch build or GPU. A machine that cannot load torch is an environment problem, not a change to the model mathematics.

## Requirements

| Piece | Declared requirement |
| --- | --- |
| Python | `>=3.10` |
| Core | `numpy>=1.23` |
| Neural extra | `torch>=2.0`, `pykt-toolkit==0.0.38` |
| Parquet extra | `pyarrow` (no minimum declared) |
| Build | setuptools `>=68`, wheel |

IRT and AR-KT use NumPy and do not import PyTorch. DKT and DKVMN import PyTorch and pyKT only when that model is constructed.

## Quick start

### Quick verification without third-party datasets

A fresh clone can check the package without EdNet or ASSISTments.

```bash
pip install -e .
python examples/toy_dataset.py
```

Expected first line:

```text
interactions=7 targets=7 ok=True
```

That command checks the interaction representation and bundle pre-state. It does not train IRT, AR-KT, DKT, or DKVMN.

### Synthetic end-to-end example

A complete formal workflow can be run with one command. The demo generates
its own synthetic dataset, trains the real bundled IRT model on it, and
writes the formal artifacts.

```bash
python -m pip install .          # core install; numpy is the only core dependency
python -m kclearner.examples.synthetic_irt_workflow --output-dir ./synthetic_demo_freeze
```

The command performs, in order: synthetic dataset generation, canonical
validation and formal materialization, IRT TRAIN, the immutable TRAIN-only
checkpoint, a fresh VALID replay, and the formal freeze. It stops there.

```text
TEST not executed; explicit authorization was not supplied.
```

The synthetic TEST split is written during data preparation but is never
opened unless authorization is supplied explicitly. To also run the
authorized synthetic TEST evaluation:

```bash
python -m kclearner.examples.synthetic_irt_workflow --output-dir ./synthetic_demo_full --enable-test
```

`--enable-test` is the explicit authorization. There is no default that
runs TEST, and no option that bypasses it.

These are two independent run modes, not two steps of one run. Use a
different output directory for each one. The output directory must not
already exist, or must be empty: the demo refuses to overwrite an existing
run, and there is no `--force` option and no automatic cleanup.

The demonstration uses six explicit hyperparameters. They are part of the
configuration, so they enter the config hash and are restored from the
frozen checkpoint:

```text
theta_lr             0.05
b_lr                 0.02
learn_b              True
theta_l2             0.0001
b_l2                 0.0001
freeze_global_in_eval True
```

The main artifacts are written under the output directory:

```text
synthetic_demo_freeze/
  synthetic_demo_summary.json                      # machine-readable summary
  canonical/                                        # generated synthetic dataset
  formal/                                           # role files and sealed commitment
  runs/formal_*/checkpoint_train_only.json          # TRAIN-only checkpoint
  runs/formal_*/external_formal_run.json            # formal run record
  runs/formal_*/external_freeze_manifest.json       # formal freeze manifest

synthetic_demo_full/
  ... the same, plus:
  runs/formal_*/external_test_result.json           # only with --enable-test
```

The demo needs no real data, no private checkpoint, and no `project_c`
artifacts. It runs the real bundled IRT, reuses the canonical data and
external formal workflow, and keeps the native checkpoint as TRAIN-only.

#### TEST isolation in the reporting layer

The synthetic TEST role file is opened only by the authorized evaluation.
The summary reports the TEST row count from the sealed dataset identity
(`formal/logical_identity.json`), not by reading the TEST role file, so
even the freeze-only run never opens `interactions_test.jsonl`. The
counting helpers raise `ValueError` if they are ever called with the
`test` role, so the isolation cannot be bypassed by accident.

In the authorized run the TEST statistics come from the authorized
`external_test_result.json` artifact, so the TEST role file is read
exactly once.

```bash
# This is the verification command for the isolation.
python tools/check_synthetic_demo.py
```

It runs both modes from a working directory that is not the source tree
and checks that the default mode never executes TEST, that the authorized
mode does, that the summary agrees with the underlying formal artifacts,
and that the TRAIN-only checkpoint is byte-identical across the two runs.

`python -m pip install .` installs from the current source tree. No new
official release that contains this example has been published yet, so the
version reported by an installation of this example is the source tree's
own version, not a published release.

Verification status of this example:

| State | Status |
| --- | --- |
| Source tree, editable install | verified; 24/24 checks in `tools/check_synthetic_demo.py` |
| Wheel built by WP2.6A (before the reporting fix) | verified separately, not the current build |
| Wheel built by WP2.6C2 (current) | built and archive-validated; installed-state validation is pending |

**The synthetic metrics are not a performance benchmark.** They demonstrate
the software workflow. Do not use them to judge model quality, and do not
tune hyperparameters or seeds against them.

Scope of this example:

- The run path uses the real bundled IRT model.
- The native checkpoint is kept TRAIN-only; the VALID replay and the TEST
  evaluation continue from a fresh restore in memory and never overwrite it.
- Out-of-vocabulary row behavior is **not** exercised by this demo.
- Some additional consistency guards are provided by the example driver
  rather than by the core framework. The core framework does not recompute
  the config hash during freeze, does not recompute the freeze identity
  during authorization, and the native checkpoint does not carry the
  vocabulary strings.

### Full dataset experiments

Corrected-EdNet CLI runs expect a locally built `generated/ednet_kt1_corrected_v1/` directory. ASSISTments runs expect a CSV obtained from the provider. Neither dataset is in this repository. See [Data availability and third-party datasets](#data-availability-and-third-party-datasets).

EdNet tag parsing, with no data files:

```python
from kclearner import parse_ednet_tags

parse_ednet_tags("5;2;182")  # (5, 2, 182)
parse_ednet_tags("-1")       # ()
```

`parse_ednet_tags("5;-1;2")` raises `EdNetTagParseError`.

## Configuration-driven experiments

The CLI loads the packaged default protocol for the selected dataset unless `--protocol` points elsewhere. The default protocols ship inside the installed package:

```text
kclearner/protocols/ednet_corrected/protocol.json
kclearner/protocols/assistments2017/protocol.json
kclearner/protocols/assistments2017_oov_neutral/protocol.json
```

They are resolved through `importlib.resources`, so they do not depend on the working directory and do not require a source checkout. The repository-level `configs/ednet_corrected/protocol.json`, `configs/assistments2017/protocol.json`, and `configs/assistments2017_oov_neutral/protocol.json` hold the same files and remain the editable source of truth; `tests/test_packaging_resources.py` fails if the packaged copies and `configs/` ever drift apart.

The corrected ASSISTments protocol is **not** the default for the `assistments2017` dataset. It is selected explicitly with `--protocol`, or by declaring the semantics with `--problem-oov-semantics`.

For the corrected-EdNet protocol the `protocol_id` must be `ednet_corrected_publication_v1`; for ASSISTments 2017 it must be `ASSISTMENTS2017_MAIN_V1` or `ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1`. A run is the protocol plus `--model` and, for a neural model, `--seed`.

An explicit `--protocol` always wins. A relative path is resolved against the current working directory; an absolute path is used as given; a path that does not exist produces an error that names the offending path.

`--device` accepts `auto`, `cpu`, or `cuda`. The default in the protocol file is `auto`.

Dry-run checks the local dataset identity and constructs the model. It does not train.

```bash
python -m kclearner.experiments.cli run --model irt --device cpu --dry-run
```

### Dataset directory and run outputs

The CLI keeps the package installation, the working directory, the dataset directory, and the run-output directory apart. The installation directory is never used for user data or run outputs.

The default dataset directory is `generated/ednet_kt1_corrected_v1` (`generated/assistments2017_main_v1` for ASSISTments) **under the current working directory**. The default runs directory is `runs/` under the current working directory. `--dataset-dir` and `--runs-dir` override both.

That directory is produced locally and is not in this repository. When it is absent the command stops with an error that names the missing directory, the working directory it was resolved against, and the two remedies: run `prepare`, or pass `--dataset-dir`. It never falls back to a different scientific protocol, and it never searches for private historical data.

A neural dry-run also needs the neural extra and a seed:

```bash
python -m kclearner.experiments.cli run --model dkt_q --seed 42 --device cpu --dry-run
```

`--dry-run`, `--smoke`, and `--authorize-formal` are mutually exclusive. `--smoke` runs a few source-order bundles and writes a non-publication artifact. Omitting all three stops before training. `--authorize-formal` authorizes TRAIN then VALID only. It does not authorize TEST.

Dataset logical identity is fixed before the model, seed, optimizer, or device is chosen. Changing those run settings does not change the prepared dataset hash.

```bash
python -m kclearner.experiments.cli run --dataset assistments2017 --model irt --dry-run --dataset-dir /path/to/prepared
python -m kclearner.experiments.cli run --dataset ednet_kt1 --model dkt_q --seed 7 --smoke --device cpu --dataset-dir /path/to/prepared
```

Seed 7 is an exploratory smoke seed. It is outside the EdNet publication set, and the artifact records `publication_protocol: false`.

## Freeze and TEST

Formal TRAIN and VALID write `freeze_manifest.json`. TEST is a separate command. It requires the freeze, the TRAIN-only checkpoint, and `--enable-test-execution`. There is no `--phase test` shortcut.

```bash
python -m kclearner.experiments.cli evaluate --dataset assistments2017 --model irt --freeze /path/to/freeze_manifest.json --dataset-dir /path/to/prepared --checkpoint /path/to/state_train_only.npz --output-dir /path/to/test-output --enable-test-execution
```

Psychometric TEST replays VALID from the TRAIN-only state and stops before TEST if that replay misses the frozen VALID metrics. Neural TEST checks freeze identity and then continues the TRAIN then VALID state into TEST. It does not add a numerical VALID replay gate. An existing TEST result for the same freeze id is left in place.

## Sequential and bundle semantics

One row is one prediction target. Rows in a bundle are scored from the state that exists before that bundle, and the state updates after those predictions. For the corrected EdNet protocol the bundle is `(learner_id, solving_id)`.

IRT and AR-KT streaming walks physical row order and closes a contiguous run when `(student_idx, group_id)` changes. DKT and DKVMN take each learner's subsequence and cut bundles where `solving_id` changes. Those execution details are family-specific. The package does not collapse them into one shared state update.

`solving_id` and timestamp do not reorder the history. Inversions are reported. Duplicate responses are kept.

## Knowledge-component handling

`kc_ids` is a tuple. Length zero means the source recorded no knowledge component. Length greater than one stays on the same interaction. Repeated ids stay repeated.

EdNet `tags="-1"` and a blank tag cell become `()`. A `-1` token mixed with other tags is an error. ASSISTments blank skills are dropped rather than mapped to a placeholder id. Out-of-vocabulary behavior remains dataset- and model-specific.

## Outputs and experiment artifacts

A dry-run writes a directory under `runs/<run_id>/` (or `--runs-dir`):

- `config.json`: canonical run config
- `metadata.json`: version, dataset ids, hashes, model, seed, device
- `environment.json`: Python, NumPy, and, when installed, torch, pyKT, and CUDA
- `dry_run.json`: identity check and whether the model was constructed

These artifacts are marked `publication: false`. `runs/` is gitignored.

A smoke or formal run may also write predictions, `metrics.json`, a checkpoint (`checkpoint.npz`, `state_train_only.npz`, or `best_checkpoint_epoch_*.pt`), `training_log.csv`, and a copy of the dataset manifest. Metadata records the package version, dataset identity, config hash, and environment. External formal runs add an implementation fingerprint and write `checkpoint_train_only.json` plus `external_freeze_manifest.json`.

Reference and external formal evaluation follow the same gate order: a TRAIN-only checkpoint, then VALID replay or VALID evidence, then an experiment freeze, then a separately authorized TEST evaluation. TEST does not start as part of TRAIN. Reference TEST uses `evaluate --enable-test-execution`. External TEST uses `authorize_external_test` in Python, with `enable_test=True`.

## Reproducibility and provenance

Preparation identity is a logical hash of protocol, cohort, split counts, vocabulary, and ordered interactions. It is not a hash of Parquet bytes, paths, or clocks. Two files can differ as bytes and still be the same dataset. Neural training is seed- and environment-dependent. This package does not claim bitwise identity across hardware or torch builds.

Each resolved run has a SHA-256 `config_hash` over the canonical config JSON. Metadata records the package version, dataset id, cohort hash, vocabulary hashes, seed role, requested device, and resolved device. IRT and AR-KT always execute on CPU. A CUDA request for those models is recorded and is not treated as a neural device. Neural `cuda` fails when CUDA is absent. Formal neural runs use a publication seed. Dry-run and smoke do not.

`project_c/` is not part of this repository. It is an external read-only regression reference when a local checkout exists. Integration tests that need it skip when those files are absent.

## Quick verification

Without third-party data, after `pip install -e .`:

```bash
python -c "import kclearner, kclearner.data"
python examples/toy_dataset.py
python -m unittest discover -s tests -v
python -m kclearner.experiments.cli prepare --help
python -m kclearner.experiments.cli run --help
python -m kclearner.experiments.cli evaluate --help
```

Success indicators: the import prints nothing and returns, the toy example prints `interactions=7 targets=7 ok=True`, unit tests finish with failures=0, and each `--help` lists the subcommand. Neural tests skip when torch is not installed. That skip is not a core-install failure.

With EdNet, install the parquet extra, run the `prepare` command above, then:

```bash
python -m kclearner.experiments.cli run --dataset ednet_kt1 --model irt --dry-run --dataset-dir generated/ednet_kt1_corrected_v1
```

With ASSISTments, prepare from the provider CSV, then the same `run` form with `--dataset assistments2017`. Reviewers do not need full publication training or TEST to verify the package.

## Testing

From the repository root, after `pip install -e .`:

```bash
python -m unittest discover -s tests -v
python examples/toy_dataset.py
python -m kclearner.experiments.cli --help
```

`tests/` uses synthetic inputs. DKT and DKVMN tests skip when torch or pyKT cannot be imported. This command does not read EdNet, ASSISTments, or TEST partitions.

Check the repository out with LF line endings. A `.gitattributes` policy
enforces LF for source, protocol, configuration and text fixture files,
because several tests hash raw file bytes. On Windows, leave
`core.autocrlf` at its default or set it to `input`; do not override the
attributes with `core.eol=crlf`.

The public suite contains **234 tests** and is expected to complete with
exactly **one skip**, `test_prepared_logical_identities_when_present`,
which needs a locally prepared `generated/` dataset. Any additional skip
indicates a missing optional dependency and is treated as a defect in CI.

### Private historical integration tests

`integration/` exercises the frozen historical parity contracts. Those
tests require private historical assets — the raw KT1 file,
`questions.csv`, the legacy split Parquets, and the formal
`state_train_only` / `MAIN_V1` checkpoints — which are not part of the
public repository.

```bash
python -m unittest discover -s integration -v
```

In a public environment this discovers **14 tests**, of which **2 pass**
and **12 skip** because the private assets are absent. The skips are
expected and are not failures. The suite is not required to install or
import the package, and it is not part of the CI gate for the public
test suite.

See `integration/FIXTURE_MANIFEST.md` for the asset list. The historical
checkpoints and Parquet artefacts themselves are unchanged by the current
development work.

## CPU and CUDA execution

`auto` uses CUDA when `torch.cuda.is_available()` is true, otherwise CPU. `cpu` forces CPU. `cuda` raises `DeviceError` when CUDA is missing; it does not fall back. IRT and AR-KT do not require a GPU. A CUDA run needs a CUDA build of PyTorch installed by the user. This repository does not pin a CUDA wheel.

### What CUDA support covers

CUDA execution is supported for the four bundled neural variants only:
`dkt_q`, `dkt_qc`, `dkvmn_q`, and `dkvmn_qc`. It is not universal GPU
support:

- **IRT and AR-KT** are NumPy implementations and always run on CPU. A
  `cuda` request for them is recorded in provenance but does not move them
  off CPU.
- **The external AKT adapter** is CPU-only and has not been extended to
  CUDA. It runs on CPU even inside a CUDA-enabled PyTorch installation:
  the adapter pins pyKT's module-global device to CPU for each forward
  pass, so the attention mask never lands on the GPU. This override is a
  scoped process-global change; do not run AKT forwards concurrently in
  several threads.
- No other model family is claimed to run on CUDA.

### Device selection and defaults

Training (`run`) and evaluation (`evaluate`) do not share one default
rule, so read the actual default of each command:

- `run --device {auto,cpu,cuda}`. When `--device` is omitted: a dry-run or
  smoke run defaults to `cpu`; a formal run (`--authorize-formal`) uses the
  protocol `device` value, which is `auto` in the shipped protocols.
- `evaluate --device {auto,cpu,cuda}`. When `--device` is omitted, neural
  evaluation stays on the historical CPU path. This is an explicit
  default, not a fallback from a failed CUDA request.

`auto` selects CUDA when it is available and CPU otherwise. An explicit
`cuda` request raises `DeviceError` when CUDA is unavailable; there is no
silent fallback to CPU.

### Explicit neural CUDA evaluation

Neural TEST/VALID evaluation can be placed on CUDA explicitly:

```bash
python -m kclearner.experiments.cli evaluate \
  --dataset assistments2017 --model dkt_q --seed 42 \
  --freeze /path/to/freeze_manifest.json \
  --dataset-dir /path/to/prepared \
  --checkpoint /path/to/best_checkpoint_epoch_000.pt \
  --output-dir /path/to/test-output \
  --device cuda --enable-test-execution
```

Evaluation may run on a different device than training. The run provenance
records the training device and the evaluation device separately
(`evaluation_requested_device`, `evaluation_resolved_device`); the
training-device provenance is never overwritten.

### Checkpoint portability

Checkpoints are portable between CPU and CUDA in both directions. Weights
are restored onto CPU first and then moved to the target device, so a
checkpoint trained on CUDA loads into a CPU model and vice versa.
Supported Adam optimizer state is restored natively onto the device of the
parameters it belongs to.

### Numerical reproducibility

CPU and CUDA do not produce bitwise-identical results. In the accepted
synthetic qualification the maximum absolute prediction difference between
CPU and CUDA for the same checkpoint was:

| Variant | Maximum absolute difference |
| --- | ---: |
| DKT-Q | 2.98e-7 |
| DKT-QC | 2.38e-7 |
| DKVMN-Q | 5.96e-8 |
| DKVMN-QC | 5.96e-8 |

The operational float32 qualification thresholds were `atol=1e-5, rtol=0`
for prediction probabilities and `atol=1e-5, rtol=1e-5` for hidden, cell,
and memory states. These are synthetic-fixture thresholds, not universal
numerical guarantees. Different hardware, CUDA versions, or PyTorch builds
can differ.

## Repository structure

```text
src/kclearner/          package
  data/                 schema, validation, toy data, adapters
  models/               IRT, AR-KT, DKT, DKVMN
  experiments/          protocol, CLI, dry-run, smoke, external contracts
  protocols/            packaged copies of the two frozen default protocols
  sequence/             bundle pre-state contract
configs/                corrected-EdNet and ASSISTments protocols
docs/                   protocol notes, logical identity, external contracts
  installation.md              install and verify the package
  reproducible_environment.md  pinned CPU environment
  irt_mathematical_specification.md  IRT model, updates, and independent oracle
  regression_validation.md   public regression fixtures and their provenance
  oov_sensitivity_analysis_plan.md  planned historical-vs-corrected OOV comparison
examples/               toy interactions and two architecture-only adapters
requirements/           pinned CPU reproducibility environment and constraints
tests/                  synthetic unit and semantic tests
  fixtures/regression/   public, fully synthetic regression fixtures
  test_packaging_resources.py  package-resource, drift and archive tests
integration/            optional local regression; skips if artifacts are absent
tools/                  archive validation and installed-package smoke checks
  regenerate_regression_fixtures.py  explicit fixture regeneration program
.github/workflows/ci.yml public CI: compatibility, tests, packaging
```

`generated/` and `runs/` are local and ignored. They are resolved
relative to the working directory, so an installed package never writes
into its own installation directory.

The two frozen default protocols exist in two places by design:
`configs/` is the source of truth in the repository, and
`src/kclearner/protocols/` carries a byte-identical copy inside the
package so that the CLI works from an installed wheel. An automated test
asserts that the copies do not drift apart.

## Citation

If you use KC-Learner in research, please cite this release:

KC-Learner v0.3.0

Fu X, Chen Z, Lu W. KC-Learner. Version 0.3.0.

The published previous release is KC-Learner v0.2.0 — https://doi.org/10.5281/zenodo.23265408

The release before that remains KC-Learner v0.1.0 — https://doi.org/10.5281/zenodo.23227279

Citation metadata are also available in [`CITATION.cff`](CITATION.cff).

## License

KC-Learner is released under the MIT License. The terms are in [`Licence.txt`](Licence.txt).

EdNet, ASSISTments, and any other third-party dataset are not covered by the KC-Learner MIT License. See [Data availability and third-party datasets](#data-availability-and-third-party-datasets).

## Support

Questions about KC-Learner: luwentao@sairi.com.cn

## Current limitations

- KC-Learner does not automatically interpret arbitrary raw educational datasets.
- External datasets require canonical preparation before they can be loaded.
- External models require an explicit psychometric-streaming or neural-bundle adapter.
- Q/QC comparisons are not generated automatically. They exist only where a bundled reference model implements both variants.
- The software is experimental infrastructure for declared contracts. It is not a universal learner-model benchmark.

## Limitations / scope

- This is the v0.3.0 release candidate; it has not been published. The Zenodo archive of the previous release is KC-Learner v0.2.0, and the v0.1.0 archive remains the record of that earlier release.
- The public interface is the Python package, the examples, and the CLI above. External formal freeze and TEST are Python functions, not CLI commands. Protocol values live in `configs/*/protocol.json`.
- Extensions run under declared contracts. They do not add automatic raw-dataset interpretation or a claim that an external model generalizes. See [Extending KC-Learner](#extending-kc-learner).
- Default CLI invocation without `--dry-run` or `--smoke` does not run a full experiment; the formal entry point is blocked unless explicitly authorized.
- Corrected-EdNet dry-run and smoke require a locally built dataset directory that is not distributed here.
- Neural training depends on the optional PyTorch and pyKT extra.
- This release does not publish new corrected-EdNet predictive results.
- KC-aware behavior is limited to the bundled variants that implement it. Carrying KC fields is not a claim that KC information improves learner modeling, and it does not create a KC-aware twin for an external model.
