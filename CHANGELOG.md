# Changelog

## 0.3.0

Release notes for KC-Learner v0.3.0 (SoftwareX major revision,
SOFTX-D-26-01417). This version has not been published. It supersedes the
unpublished 0.2.0 revision build and keeps every 0.2.0 public interface.

### Added

- CUDA execution for the four bundled neural variants DKT-Q, DKT-QC,
  DKVMN-Q and DKVMN-QC, with an explicit `evaluate --device {auto,cpu,cuda}`
  option and separate requested/resolved evaluation-device records in
  provenance. This is not universal GPU support: IRT and AR-KT remain NumPy
  CPU implementations, and the external AKT adapter stays CPU-only.
- CPU/CUDA checkpoint portability in both directions. Weights restore onto
  CPU first, and supported Adam optimizer state is restored onto the
  parameter device. Replay normalizes continuation state and input tensors
  onto the backend device.
- A corrected problem-OOV protocol variant,
  `ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1`
  (`configs/assistments2017_oov_neutral/protocol.json`), selectable by the
  semantics identifier `problem_oov_neutral_difficulty_v1`. The historical
  `legacy_problem_oov_sentinel_aliasing_v1` remains the default.
- Public regression fixtures for all six bundled variants with declared
  provenance classes, and independent scalar mathematical oracles for IRT
  and AR-KT.
- Packaged protocol resources under `src/kclearner/protocols/`, byte-identical
  to `configs/`, with a drift test.
- `docs/api_reference.md`, `docs/installation.md`,
  `docs/reproducible_environment.md`, and an English
  `docs/legacy_reference.md` with repository-relative paths.
- `requirements/reproducibility-cpu.txt` and `requirements/constraints-cpu.txt`
  describing one tested CPU environment.
- Sanitized aggregate evidence summaries under `wp7_evidence/public_index/`.
  The authoritative originals remain local.

### Changed

- The problem-OOV semantics identifier is recorded in the run configuration,
  covered by the configuration hash, bound into the freeze identity, and
  checked by the TEST evaluation gate. A freeze recorded under one semantics
  does not authorize execution under the other.
- The CLI resolves its default protocol through `importlib.resources`, and
  the default dataset and runs directories resolve against the working
  directory rather than the installation directory.
- CPU AKT compatibility under a CUDA-enabled PyTorch: the adapter pins pyKT's
  import-time mask-device global to CPU for each forward pass and restores it
  afterwards. AKT stays CPU-only, pyKT is not modified, and concurrent AKT
  forwards in several threads are not supported.
- The public aggregation of the 0.2.0 notes is consolidated into these
  release notes; the v0.2.0 and 0.1.0 sections below are unchanged.

### Fixed

- IDX-01: negative learner, item or knowledge-component indices are rejected
  at the public validation boundary instead of silently aliasing the last
  NumPy element, and positive out-of-range indices are rejected before a
  bundle executes.
- The synthetic demonstration summary counted TEST rows by opening the TEST
  role file in the freeze-only path. The count now comes from the sealed
  dataset identity, and the TEST role file is read only in the authorized
  path.
- The archive-content test built its wheel inside the tree under test,
  writing `egg-info` into it. It now builds from a temporary copy.
- Line endings: a narrow `.gitattributes` policy checks out text as LF, and
  the ASSISTments OOV-neutral packaged-protocol digest uses the canonical LF
  bytes of the unchanged content.

### Validation

- Clean-source CPU suite: 1332 tests, 1320 passed, 12 documented skips, zero
  failures.
- Focused CUDA-environment suite: 83 tests passed, including 55 AKT lifecycle
  tests in CUDA-enabled PyTorch.
- Wheel and sdist build, the wheel rebuilt from the extracted sdist, both
  archive validators, installed core/neural/sdist smoke tests, and the
  installed synthetic IRT lifecycle.
- Descriptive CPU overhead and learner-count scalability evidence (WP6) and
  matched GPU overhead (G-3) are summarized in the public evidence index.
  They are descriptive measurements for single synthetic workloads, not
  performance claims.

### Known limitations

- CUDA support covers only the four listed neural variants. IRT and AR-KT stay
  on CPU, and a CUDA request for them is recorded but not applied.
- CPU and CUDA numerics differ (float32-level). The accepted thresholds are
  fixtures, not universal guarantees.
- Concurrent AKT forwards in several threads are not supported.
- G-3 was measured on one GPU, one synthetic workload, one model and one
  seed; no statistical significance, equivalence or acceleration is claimed.
- The accepted experiments (WP4-WP7, GPU-2 correctness and G-3 profiling)
  were performed on their recorded development snapshots. The G-3 summary
  records its own development source identity, which is not a final release
  identity. Their recorded versions, fingerprints, identities and numerical
  values are unchanged.
- The corrected problem-OOV semantics has not been shown to improve or
  degrade real-data predictive performance.

## v0.2.0

### Added

- Canonical dataset contract for external datasets. Users preprocess raw data into that contract.
- External model adapter contracts for the psychometric streaming and neural bundle families.
- External formal experiment lifecycle with a TRAIN-only checkpoint, VALID verification, freeze, and explicit TEST authorization.

### Changed

- Documentation for the external extension workflow.
- Release documentation for reproducible external experiments under those declared contracts.

### Validated

- External formal workflow tests.
- Canonical dataset and adapter contract tests.

## 0.1.0

Archived public release, DOI `10.5281/zenodo.23227279`. The data package was missing from that Git tree. The notes below describe the software that the release intended to contain.

Software in this version:

- Canonical interaction record: one row is one prediction target, with `kc_ids` as an ordered tuple that may be empty or contain repeats.
- Dataset validation for identity, order, bundle, and time.
- Synthetic dataset `make_toy_interactions()`, used by `examples/toy_dataset.py`, with no EdNet or ASSISTments files.
- EdNet-KT1 adapter. A standalone `tags="-1"` cell becomes no knowledge component. Mixed `-1` tags raise. Source order and repeated tokens are kept.
- Corrected EdNet protocol `ednet_corrected_publication_v1` in `configs/ednet_corrected/protocol.json`. The cohort file list is local and is not packaged.
- ASSISTments 2017 adapter `load_assistments2017_main_v1`. Blank skills are dropped and counted rather than replaced with a placeholder id.
- Six model variants: IRT, AR-KT, DKT-Q, DKT-QC, DKVMN-Q, and DKVMN-QC. The three families keep their own execution paths.
- Bundle-aware sequential runs, including predict-before-update scoring.
- Configuration-driven CLI for the corrected-EdNet protocol: `python -m kclearner.experiments.cli run`, with `--dry-run` and `--smoke`.
- Run artifacts for config, metadata, and environment. Dry-run and smoke artifacts are marked non-publication.
- Device selection `auto`, `cpu`, or `cuda`. CPU is supported. CUDA is optional and is not substituted when it was requested and is absent.
- Provenance fields: package version, config hash, dataset id, cohort hash, vocabulary hashes, seed, and resolved device.
- Synthetic tests under `tests/`. Optional integration checks skip when local regression artifacts are absent.

This note does not claim that knowledge-component fields have been shown to improve learner modeling, and it does not report corrected-EdNet predictive numbers.

EdNet-KT1 and ASSISTments 2017 are not included. Users obtain them from their providers.
