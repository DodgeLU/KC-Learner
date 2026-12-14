# Requirements directory

This directory holds the *tested environment* definitions for KC-Learner.

| File | Purpose |
| --- | --- |
| `reproducibility-cpu.txt` | The pinned direct dependencies of the CPU environment that was actually used for the SoftwareX engineering validation (Python 3.10). |
| `constraints-cpu.txt` | The same versions expressed as a `pip` constraints file, for use with `-c` when the caller wants to pin without installing. |

Both files cover the **direct** dependencies of the three installation
layers:

- core runtime (`numpy`),
- Parquet extra (`pyarrow`),
- neural extra (`torch`, `pykt-toolkit`).

`pandas` is pinned because `pykt-toolkit` requires it and the historical
integration-test helpers use it. It is **not** a dependency of the KC-Learner
runtime itself; see `docs/reproducible_environment.md` for the audit result.

These files are **not** a full transitive lock. The transitive closure of
`torch` (for example `filelock`, `sympy`, `networkx`, `jinja2`, `fsspec`,
`typing-extensions`) and of `pykt-toolkit` (`scikit-learn`, `wandb`) is
resolved by the installer. The resolved versions of the primary development
environment are recorded in `docs/reproducible_environment.md`.

## Installation

```bash
# CPU-only torch build (recommended, smallest download)
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install -r requirements/reproducibility-cpu.txt
```

```bash
# Or, with the constraints file
python -m pip install -r requirements/reproducibility-cpu.txt \
    -c requirements/constraints-cpu.txt
```

## Relationship to `pyproject.toml`

`pyproject.toml` declares the *supported range* of dependency versions. The
files here declare one *tested* combination. A change to one does not
require a change to the other; they answer different questions:

- `pyproject.toml`: which versions may a user install?
- `requirements/`: which versions were verified, and against which Python?
