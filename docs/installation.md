# Installation

This note describes how to install KC-Learner, what each installation
layer contains, and how to verify the installation. It replaces the
one-line `pip install -e .` that older notes used to assume.

## Requirements

| Item | Requirement |
| --- | --- |
| Python | 3.10 or newer |
| Core dependency | `numpy >= 1.23` |
| Operating system | Any platform supported by the dependency set. CPU execution is the supported default; CUDA is optional. |

KC-Learner does not require a GPU. The psychometric models (IRT, AR-KT)
always execute on CPU.

## Installation layers

The package is split into a lightweight core and two optional extras.

### Core

```bash
python -m pip install kclearner
```

The core installation contains the interaction schema, the validation
layer, the IRT and AR-KT models, the protocol resolution, the CLI, and the
packaged default protocols. It depends on `numpy` only.

### Core plus Parquet support

```bash
python -m pip install "kclearner[parquet]"
```

Adds `pyarrow`. You need this layer for:

- `prepare` (both reference datasets write Parquet splits),
- `run` and `smoke` on a prepared EdNet dataset,
- `evaluate` on a prepared dataset.

The core layer alone can import the package, resolve protocols, and print
CLI help. It cannot prepare or read a Parquet dataset.

### Core plus neural support

```bash
python -m pip install "kclearner[neural]"
```

Adds `torch >= 2.0` and `pykt-toolkit == 0.0.38`. You need this layer for
the `dkt_q`, `dkt_qc`, `dkvmn_q`, and `dkvmn_qc` model families and for
neural training.

For a CPU-only PyTorch build, install torch from the PyTorch CPU index
first:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install "kclearner[neural]"
```

#### Optional CUDA build

The `neural` extra keeps the wide range `torch>=2.0`, so a CUDA user installs
the CUDA build of PyTorch themselves. Nothing in the core installation
requires CUDA, and the CPU workflow above is unchanged.

A CUDA build was qualified on Windows with an NVIDIA RTX 3060 Ti (8 GiB,
compute capability 8.6) using `torch 2.13.0+cu126` and CUDA runtime 12.6.
That is the tested combination, not a requirement: other CUDA builds that
satisfy `torch>=2.0` may work but were not qualified.

```bash
# Example: install a CUDA build of torch, then the neural extra.
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install "kclearner[neural]"
```

CUDA execution is supported only for the four bundled neural variants
(`dkt_q`, `dkt_qc`, `dkvmn_q`, `dkvmn_qc`). IRT and AR-KT always run on CPU.
The AKT adapter is CPU-only: it runs on CPU even with a CUDA build of
PyTorch, and it is not extended to CUDA.
See the README section "CPU and CUDA execution" for device defaults,
evaluation-device selection, checkpoint portability, and numerical
limitations.

### Everything

```bash
python -m pip install "kclearner[parquet,neural]"
```

### Development

```bash
python -m pip install -e ".[parquet,neural,dev]"
```

The `dev` extra adds the build and release tooling (`build`, `wheel`,
`setuptools`, `twine`). It is not needed to run the software.

Check the repository out with LF line endings. A `.gitattributes` policy
enforces LF for source, protocol, configuration and text fixture files,
because several tests hash raw file bytes. On Windows, do not override the
attributes with `core.eol=crlf`.

## Verifying the installation

Run these from a directory that contains no `configs/` directory. The
default protocols are package resources, so the commands behave the same
in a source checkout and in an installed environment.

```bash
python -c "import kclearner, importlib.metadata as m; print(kclearner.__version__); print(m.version('kclearner'))"
python -c "from kclearner.protocols import protocol_text; print(len(protocol_text('ednet_kt1')))"
python -m kclearner.experiments.cli --help
python -m kclearner.experiments.cli run --help
```

The two version numbers printed by the first command must be identical. If
they differ, the installed distribution metadata is stale; see
[Refreshing stale editable metadata](#refreshing-stale-editable-metadata).

## Running the CLI from an installed package

The console script is installed with the package:

```bash
kclearner --help
kclearner run --dataset ednet_kt1 --model irt --dry-run
```

The module form is equivalent:

```bash
python -m kclearner.experiments.cli --help
```

### Where the default protocol comes from

Three protocol resources ship inside the package:

```text
kclearner/protocols/ednet_corrected/protocol.json
kclearner/protocols/assistments2017/protocol.json
kclearner/protocols/assistments2017_oov_neutral/protocol.json
```

The first two are the defaults for their datasets. The third is the
corrected ASSISTments 2017 OOV-neutral protocol; it is not a default and
must be selected explicitly. All three are resolved through
`importlib.resources`, so they do not depend on the working directory and
do not depend on a source checkout being present. The repository-level
`configs/` directory holds the same files and is the editable source of
truth; a test (`tests/test_packaging_resources.py`) fails if the two ever
drift apart.

### Explicit protocol paths

`--protocol` always wins over the packaged default:

```bash
python -m kclearner.experiments.cli run \
  --dataset ednet_kt1 --model irt --dry-run \
  --protocol /path/to/protocol.json
```

A relative path is resolved against the current working directory. An
absolute path is used as given. A path that does not exist produces an error
that names the offending path.

### Where data and run outputs go

The CLI keeps four locations apart:

| Location | Role |
| --- | --- |
| Package installation | Read-only. Never used for user data or run outputs. |
| Working directory | The user's own space. Relative paths resolve here. |
| `--dataset-dir` | The prepared dataset directory. |
| `--runs-dir` | The run output directory. |

The default prepared-dataset directory is `generated/<dataset>/` **under
the current working directory**, and the default runs directory is `runs/`
under the current working directory. An installed package never writes into
`site-packages`.

When the prepared dataset directory does not exist, the CLI stops with an
error that names the missing directory, the working directory it was
resolved against, and the two remedies: run `prepare`, or pass
`--dataset-dir`.

## Running the synthetic IRT demonstration

The package ships a one-command synthetic demonstration. It needs no real
data and no optional extras: it uses only the standard library.

```bash
python -m kclearner.examples.synthetic_irt_workflow --output-dir ./synthetic_demo_freeze
```

This stops after the formal freeze. The synthetic TEST split is written
during data preparation but never opened.

```bash
python -m kclearner.examples.synthetic_irt_workflow --output-dir ./synthetic_demo_full --enable-test
```

This also runs the explicitly authorized synthetic TEST evaluation. The two
are independent run modes; use a different output directory for each one.

To verify an installation, run the check from the source checkout:

```bash
python tools/check_synthetic_demo.py
```

This script is a repository maintenance script. It is not an
installed-package console entry point, and it is not shipped inside the
wheel or the sdist; run it from a source checkout.

It exercises both modes from a working directory that is not the source
tree, and verifies that the default mode never executes TEST, that the
authorized mode does, that the summary agrees with the formal artifacts,
and that the TRAIN-only checkpoint is byte-identical across the two runs.

The synthetic metrics are not a performance benchmark.

## Building the wheel and sdist

```bash
python -m pip install build
python -m build --wheel --sdist --outdir dist .
```

The wheel contains the runtime modules and all three packaged protocol
resources. The sdist contains the same, plus the tests, docs, configs, and
the requirements files.

To verify the archives and to build a wheel from the sdist, run these
commands from a source checkout.

> **The `tools/` scripts must be run from a source checkout.** The
> `tools/` directory is **not** shipped inside the wheel and **not**
> shipped inside the sdist. The archive validators and the demo check
> script are repository maintenance tools: they are not installed-package
> console entry points, and they cannot be invoked from an installed
> environment. An installation of the released package therefore cannot
> run them.

```bash
python tools/validate_archives.py \
  --wheel dist/kclearner-*.whl \
  --sdist dist/kclearner-*.tar.gz
```

The validator checks **all three** packaged protocol resources
(`ednet_corrected`, `assistments2017` and `assistments2017_oov_neutral`)
for presence in the wheel and the sdist, and for byte equality between
the wheel and the sdist. The second validator,
`tools/validate_wp2_archives.py`, additionally checks each packaged
protocol resource against the authoritative `configs/<dataset>/protocol.json`
source, again for all three resources.

```bash
mkdir -p sdist_build && tar -xzf dist/kclearner-*.tar.gz -C sdist_build
cd sdist_build/kclearner-* && python -m build --wheel --outdir ../out .
```

The wheel built from the sdist must contain the same protocol resources as
the wheel built directly from the source tree.

To check the distribution metadata before publishing:

```bash
python -m twine check dist/*
```

## What has been validated in the installed state

The released artifact was validated by installing the built wheel into a
**disposable virtual environment** created without `--system-site-packages`,
with no repository source tree on `sys.path`.

| Scope | Status |
| --- | --- |
| **wheel** — the `kclearner/` package payload installed and compared byte for byte against the wheel members | **validated**: 57 of 57 payload entries exact |
| **wheel** — the packaged protocols resolved through `importlib.resources`, and their digests | **validated**: all three protocol resources |
| **wheel** — the installed-state test suite | **validated**: 124 of 124 approved tests |
| **sdist** — the archive contents, the exclusions and the rebuild | **validated** at archive level |
| **sdist** — installation into an environment and the installed-state tests | **not validated**: the sdist installation step is deferred |

The sdist was validated as an **archive** — its member list, its protocol
bytes, its exclusions and the fact that a wheel rebuilt from it is
byte-identical — but the sdist was **not** itself installed and exercised.
An installed-state claim therefore covers the **wheel only**.

No real dataset, no TEST rows and no private checkpoint were read in any
of these validations, and the package has **not** been published to PyPI.

## Refreshing stale editable metadata

An editable installation can leave behind distribution metadata from an
earlier version. The symptom is:

```text
kclearner.__version__                  -> 0.2.0
importlib.metadata.version("kclearner") -> 0.1.0
```

The source version is authoritative; the metadata is stale. Refresh it
without touching the source tree:

```bash
python -m pip install --force-reinstall --no-deps --editable .
```

or, to rebuild the metadata in place:

```bash
python -m pip install --no-deps --editable .
```

If an old `*.egg-info` directory remains in the source tree, remove it and
reinstall. Do not edit `importlib.metadata` calls to work around the
mismatch: the metadata is the record of what was actually installed.

## Running the public tests

From a source checkout:

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic inputs only. They do not read EdNet, ASSISTments,
or any TEST partition.

A few WP4 tests assert against the private research runners. They skip
when that private evidence is not present. Set
`KCLEARNER_RUN_PRIVATE_WP4_EVIDENCE=1` to request them explicitly; a
missing asset is then an error rather than a skip.

The optional local regression suite needs private historical artifacts and
skips when they are absent:

```bash
python -m unittest discover -s integration -v
```

## See also

- [API reference](api_reference.md)
- [Reproducible environment](reproducible_environment.md)
- [README](../README.md)
