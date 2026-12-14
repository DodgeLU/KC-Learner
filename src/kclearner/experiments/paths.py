"""Resolution of protocol and dataset paths for the public CLI.

Three concerns are kept apart on purpose:

* **Package resources** — the two frozen default protocols ship inside the
  installed package. They are found with :mod:`importlib.resources`, never
  through the repository layout.
* **The user's working directory** — a relative ``--protocol`` path, the
  default dataset directory, and the default runs directory are resolved
  against the current working directory.
* **The installation directory** — never used as a default place for user
  data or run outputs.

The default dataset directory and the default runs directory deliberately
live under the working directory, so an installed package never writes into
``site-packages``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kclearner.protocols import PROTOCOL_RESOURCE_PATHS, protocol_text

__all__ = [
    "DEFAULT_DATASET_DIRECTORIES",
    "DEFAULT_RUNS_DIRECTORY",
    "DatasetDirectoryError",
    "ProtocolResolutionError",
    "ResolvedProtocol",
    "default_dataset_dir",
    "default_runs_dir",
    "resolve_dataset_dir",
    "resolve_protocol",
    "resolve_protocol_path",
]


#: Default prepared-dataset directory per dataset key, relative to the
#: working directory. These match the historical repository layout, so the
#: documented source-checkout workflow keeps working unchanged.
DEFAULT_DATASET_DIRECTORIES: dict[str, str] = {
    "ednet_kt1": "generated/ednet_kt1_corrected_v1",
    "assistments2017": "generated/assistments2017_main_v1",
}

#: Default run-output directory, relative to the working directory.
DEFAULT_RUNS_DIRECTORY = "runs"


class ProtocolResolutionError(FileNotFoundError):
    """A protocol file could not be resolved or read."""


class DatasetDirectoryError(FileNotFoundError):
    """The prepared dataset directory is missing or unusable."""


@dataclass(frozen=True)
class ResolvedProtocol:
    """One resolved protocol source."""

    dataset: str
    origin: str
    payload: dict[str, Any]

    @property
    def is_packaged(self) -> bool:
        return self.origin == "package"


def _packaged_datasets() -> frozenset[str]:
    return frozenset(PROTOCOL_RESOURCE_PATHS)


def resolve_protocol_path(
    protocol: str | os.PathLike[str] | None,
    dataset: str,
) -> Path:
    """Return an informational path for the protocol of ``dataset``.

    This is only meaningful for an explicit ``--protocol``. The packaged
    default has no guaranteed filesystem path, so it must be read through
    :func:`kclearner.protocols.protocol_text` instead of being opened.
    """

    if protocol is not None:
        path = Path(protocol)
        if not path.is_file():
            raise ProtocolResolutionError(
                f"protocol file not found: {path}\n"
                f"(resolved against the working directory {Path.cwd()})\n"
                f"Pass an existing file path to --protocol."
            )
        return path
    if dataset not in _packaged_datasets():
        raise ProtocolResolutionError(
            f"no default protocol is packaged for dataset {dataset!r}; "
            f"pass --protocol with an explicit file path"
        )
    from kclearner.protocols import protocol_path as _packaged_path

    return Path(_packaged_path(dataset))


def resolve_protocol(
    protocol: str | os.PathLike[str] | None,
    dataset: str,
) -> ResolvedProtocol:
    """Resolve and load the protocol payload for ``dataset``.

    An explicit ``protocol`` always wins and keeps its usual path
    semantics: a relative path is resolved against the working directory,
    an absolute path is used as given. A missing explicit path raises
    :class:`ProtocolResolutionError` and the offending path appears in the
    message.

    Without an explicit path the packaged default protocol for ``dataset``
    is used. That lookup never depends on the working directory and never
    depends on the repository layout.
    """

    if protocol is not None:
        path = Path(protocol)
        payload = _read_protocol_file(path)
        return ResolvedProtocol(dataset=dataset, origin="explicit", payload=payload)
    if dataset not in _packaged_datasets():
        raise ProtocolResolutionError(
            f"no default protocol is packaged for dataset {dataset!r}; "
            f"pass --protocol with an explicit file path"
        )
    payload = json.loads(protocol_text(dataset))
    return ResolvedProtocol(dataset=dataset, origin="package", payload=payload)


def _read_protocol_file(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ProtocolResolutionError(
            f"protocol file not found: {path}\n"
            f"(resolved against the working directory {Path.cwd()})"
        ) from exc
    except OSError as exc:
        raise ProtocolResolutionError(
            f"protocol file could not be read: {path}: {exc}"
        ) from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolResolutionError(
            f"protocol file is not valid JSON: {path}: {exc}"
        ) from exc


def default_dataset_dir(dataset: str) -> Path:
    """Default prepared-dataset directory for ``dataset``.

    The default is relative to the working directory, not to the package
    installation. An installed package therefore never treats its own
    installation directory as the user's data directory.
    """

    if dataset not in DEFAULT_DATASET_DIRECTORIES:
        raise DatasetDirectoryError(
            f"no default dataset directory is defined for dataset {dataset!r}; "
            f"pass --dataset-dir with an explicit directory"
        )
    return Path.cwd() / DEFAULT_DATASET_DIRECTORIES[dataset]


def default_runs_dir() -> Path:
    """Default run-output directory, relative to the working directory."""

    return Path.cwd() / DEFAULT_RUNS_DIRECTORY


def resolve_dataset_dir(
    dataset: str,
    explicit: str | os.PathLike[str] | None,
) -> Path:
    """Resolve the prepared-dataset directory for ``dataset``.

    An explicit ``--dataset-dir`` wins. A relative explicit path is resolved
    against the working directory. Without an explicit path the default
    directory under the working directory is used.

    Existence is *not* checked here; use :func:`require_dataset_dir` for
    that, so that callers which only need the path keep working.
    """

    if explicit is not None:
        return Path(explicit)
    return default_dataset_dir(dataset)


def require_dataset_dir(
    dataset: str,
    explicit: str | os.PathLike[str] | None,
) -> Path:
    """Resolve the dataset directory and fail with an actionable message.

    The error names the missing directory, the working directory it was
    resolved against, and the two supported remedies: build the prepared
    dataset, or point ``--dataset-dir`` at an existing one.
    """

    path = resolve_dataset_dir(dataset, explicit)
    if path.is_dir():
        return path
    source = "--dataset-dir" if explicit is not None else "the default dataset directory"
    raise DatasetDirectoryError(
        f"prepared dataset directory not found: {path}\n"
        f"(resolved from {source}, against the working directory {Path.cwd()})\n"
        f"Remedies:\n"
        f"  - build it with: python -m kclearner.experiments.cli prepare "
        f"--dataset {dataset} ...\n"
        f"  - or pass --dataset-dir <existing prepared directory>"
    )
