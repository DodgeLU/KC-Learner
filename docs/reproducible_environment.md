# Reproducible environment

This note records the environment that was actually used to validate the
SoftwareX engineering work, explains how the dependency declarations were
derived, and states precisely what is and is not pinned.

## 1. Two different questions

KC-Learner answers two distinct questions about versions, and they are
kept in two distinct places.

| Question | Where it is answered |
| --- | --- |
| *Which versions may a user install?* | `pyproject.toml` (supported ranges) |
| *Which versions were verified, and against which Python?* | `requirements/reproducibility-cpu.txt` and `requirements/constraints-cpu.txt` (pinned) |

Changing one does not require changing the other.

## 2. Dependency audit

The dependency declarations in `pyproject.toml` were audited against the
**actual import graph** of the public runtime path, that is of
`src/kclearner`. The audit was performed with a static search over every
module under `src/kclearner`, not by inference from the historical test
suite.

| Package | Status | Evidence |
| --- | --- | --- |
| `numpy` | **Core hard dependency** | Imported by the model implementations (`src/kclearner/models/streaming.py` and the neural wrappers) and used throughout the execution path. Every model family needs it. |
| `pandas` | **Not a runtime dependency** | No module under `src/kclearner` imports `pandas`. It appears only in the historical integration-test helpers and in ad-hoc analysis scripts outside the package. `pandas` is required *transitively* by `pykt-toolkit`, which declares `pandas >= 1.1.5`. Adding it as a hard dependency would break the lightweight-core design goal for no runtime benefit. |
| `pyarrow` | **Optional `parquet` extra** | Imported by the Parquet preparation path (`data/ednet_prepare.py`, `data/assistments_prepare.py`, `data/ednet_corrected.py`), by the Parquet reading path (`experiments/runner.py`, `experiments/evaluate.py`), and by the logical-identity module. Both preparation functions already raise an explicit, actionable error when `pyarrow` is missing, so the extra boundary is respected at runtime as well as at install time. |
| `torch` | **Optional `neural` extra** | Imported by `models/dkt.py`, `models/dkvmn.py`, `experiments/neural_training.py`, and `experiments/environment.py`. The `environment_report()` import is guarded and only records the version. The psychometric path never needs torch. |
| `pykt-toolkit` | **Optional `neural` extra**, pinned | `models/dkt.py` and `models/dkvmn.py` import `pykt.models.dkt.DKT` and `pykt.models.dkvmn.DKVMN` lazily, only when a neural family is requested. The pin `==0.0.38` matches the frozen model registry and is unchanged. |

### Which commands need which extra

| Command | Core | `parquet` | `neural` |
| --- | --- | --- | --- |
| `prepare` | no | **yes** | no |
| `run --model irt` / `--model ar_kt` | yes | **yes** (reads the prepared splits) | no |
| `run --model dkt_q` / `--model dkt_qc` / `--model dkvmn_q` / `--model dkvmn_qc` | yes | **yes** | **yes** |
| `run-canonical` | yes | depends on the canonical directory | depends on the adapter |
| `run-external` | yes | depends on the canonical directory | depends on the adapter |
| `evaluate` | yes | **yes** | depends on the model |
| `--help`, protocol resolution, `matrix_ids()` | yes | no | no |

### Development tooling

`build`, `wheel`, `setuptools`, and `twine` are declared in a `dev` extra.
They are build-time tools and are not runtime dependencies.

## 3. The validated environment

The primary development environment for this work package:

| Item | Value |
| --- | --- |
| Interpreter | a conda environment named `fina-bench` (any absolute install path works) |
| Python | 3.10.18 |
| numpy | 2.2.6 |
| pandas | 2.3.3 |
| pyarrow | 25.0.1 |
| torch | 2.13.0+cpu |
| pykt-toolkit | 0.0.38 |
| CUDA | unavailable |
| Platform | Windows, AMD64 |

Resolved transitive dependencies of `torch` and `pykt-toolkit` in that
environment:

| Package | Version |
| --- | --- |
| filelock | 3.32.3 |
| typing-extensions | 4.15.0 |
| sympy | 1.14.0 |
| networkx | 3.4.2 |
| jinja2 | 3.1.6 |
| scipy | 1.15.3 |
| scikit-learn | 1.7.2 |
| tqdm | 4.67.1 |

## 4. The pinned environment files

```text
requirements/
  README.md
  reproducibility-cpu.txt
  constraints-cpu.txt
```

Both files pin the **direct** dependencies of the three installation
layers:

```text
numpy==2.2.6
pyarrow==25.0.1
torch==2.13.0
pykt-toolkit==0.0.38
pandas==2.3.3
```

`pandas` is pinned only because `pykt-toolkit` requires it and because the
historical integration-test helpers use it. It is pinned for determinism,
not because the runtime needs it.

### These are not full lock files

The files pin the direct dependencies. The transitive closure of `torch`
(`filelock`, `sympy`, `networkx`, `jinja2`, `fsspec`, `typing-extensions`)
and of `pykt-toolkit` (`scikit-learn`, `wandb`) is resolved by the
installer. Calling these files a complete lock would be inaccurate.

They are accurately described as **pinned requirements** and
**constraints**, and they are named that way.

## 5. torch CPU build: installation source

`torch 2.13.0+cpu` was observed locally. The `+cpu` local version tag is
produced by the PyTorch CPU wheel index, not by the default PyPI wheel.

Both sources were checked against the public package index during this
work package:

| Source | Availability |
| --- | --- |
| `https://download.pytorch.org/whl/cpu` | `torch 2.13.0+cpu` is published. |
| Default PyPI (`pypi.org`) | `torch 2.13.0` is published. |

The requirement `torch==2.13.0` is satisfied by both. The difference is
the bundled platform:

- The **PyPI** wheel on Linux bundles the CUDA runtime and is a large
  download. On Windows and macOS the PyPI wheel is CPU-only.
- The **CPU-index** wheel is CPU-only on every platform and is smaller.

For a CPU-only installation, install torch from the CPU index first and
then the requirements file:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install -r requirements/reproducibility-cpu.txt
```

The `pyproject.toml` neural extra keeps the wide range `torch>=2.0`. That
is deliberate: the software does not require one torch build, and pinning
one there would exclude CUDA users who install torch themselves.

## 6. Reproducibility: three different questions

"Reproducible" covers three distinct claims, and KC-Learner checks each
one with the right tool. They are not interchangeable.

| Claim | How it is established | Scope |
| --- | --- | --- |
| **Exact artifact integrity** | SHA-256 of the artifact bytes equals the hash recorded in the summary and in the formal evidence; the checkpoint is unchanged by TEST | Any environment, any platform |
| **Same-environment repeatability** | Two runs in one environment produce identical checkpoint bytes and an identical VALID trace hash | One environment |
| **Cross-platform numerical reproducibility** | The decoded scientific state, the prediction probabilities in execution order, and the metrics agree with the numerical reference within a tolerance | Any platform |

A binary SHA-256 of a float64 training result is *not* portable across
platforms, CPU architectures or math libraries. A last-bit difference in
the floating-point arithmetic changes the bytes, and therefore the hash,
even when every scientific value agrees. The synthetic IRT demo therefore
has a numerical reference
(`tests/fixtures/synthetic_irt_reference/reference_v0_3_0.json`) generated
from the accepted Windows reference run of the unchanged baseline
implementation. Its generation verified that run against the recorded
historical checkpoint and VALID trace hashes.

The historical hashes (`ecebe0e8...` for the checkpoint, `2e765d66...` for
the VALID trace) remain recorded as **platform-specific observations** of
the reference environment (Windows x86-64, numpy 2.2.6). Tests that assert
them run only in that environment and skip elsewhere.

The approved numerical tolerance for this synthetic float64 IRT
qualification is:

```text
atol = 1e-12, rtol = 1e-12
```

This tolerance applies to **this specific synthetic IRT qualification
only**. It is not a universal claim about every model or workload. The
neural families, for example, involve torch and a different execution
path, and they are not covered by it. A difference above the tolerance
fails closed; it is not accepted by widening the tolerance.

## 7. NumPy / pyarrow ABI compatibility

`numpy 2.2.6` and `pyarrow 25.0.1` were installed and exercised together
in the primary development environment and in a freshly created isolated
virtual environment. The Parquet read/write paths (`pyarrow.parquet.read_table`,
`pyarrow.Table.to_pydict`, `pyarrow.parquet.write_table`) ran successfully
against both.

`pyarrow 25.0.1` ships a NumPy 2 compatible build. The combination is
recorded here as **verified on Windows AMD64 / CPython 3.10.18**.

What is **not** claimed: bitwise-identical Parquet bytes across
platforms, PyArrow versions, or Parquet format settings. KC-Learner's
dataset identity is a logical hash and is explicitly not a hash of Parquet
bytes, so this is by design rather than a gap.

## 8. Clean-environment reproduction status

| Check | Status |
| --- | --- |
| Wheel builds from the public source copy | **VERIFIED** |
| Sdist builds from the public source copy | **VERIFIED** |
| Wheel builds from the sdist | **VERIFIED** |
| Wheel installs into a fresh virtual environment | **VERIFIED** |
| Installed package imports from an empty working directory | **VERIFIED** |
| Installed package distribution metadata matches the source version | **VERIFIED** |
| Installed package CLI resolves both default protocols | **VERIFIED** |
| Pinned `requirements/reproducibility-cpu.txt` installs in a fresh environment | See the WP1 implementation report |
| `torch 2.13.0` and `pykt-toolkit 0.0.38` import in that environment | See the WP1 implementation report |

The exact commands and their outputs are recorded in the WP1
implementation report and in the WP1 evidence directory.

## 9. Stale editable metadata

The primary development environment carried stale distribution metadata:

```text
kclearner.__version__                  -> 0.2.0
importlib.metadata.version("kclearner") -> 0.1.0
```

The cause is an outdated editable-install `*.egg-info` directory left over
from an earlier install of version 0.1.0. The source version is
authoritative; the metadata is stale.

**This is not worked around in the code.** The software does not
substitute a hard-coded version for `importlib.metadata.version`, and the
adapter implementation fingerprint policy is unchanged.

The documented refresh procedure is in
[Installation: Refreshing stale editable metadata](installation.md#refreshing-stale-editable-metadata):

```bash
python -m pip install --force-reinstall --no-deps --editable .
```

The existing installation in the primary development environment was
**not** modified as part of this work package. The refresh behavior was
verified in an isolated environment instead.

## 10. Reproducing the validation

```bash
# 1. Build the public copy and the archives.
powershell -File tools/make_public_copy.ps1 -Destination /tmp/kc_public
cd /tmp/kc_public
python -m build --wheel --sdist --outdir dist .

# 2. Verify the archive contents.
python tools/validate_archives.py \
  --wheel dist/kclearner-*.whl \
  --sdist dist/kclearner-*.tar.gz

# 3. Install the wheel into a clean environment and smoke test it.
python -m venv /tmp/kc_venv
/tmp/kc_venv/bin/python -m pip install dist/kclearner-*.whl
cd /tmp && /tmp/kc_venv/bin/python /path/to/kc_public/tools/installed_package_smoke.py
```

The `tools/` scripts are also what the CI workflow
(`.github/workflows/ci.yml`) runs.
