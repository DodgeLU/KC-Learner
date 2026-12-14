"""Packaged default protocol resources.

The two frozen protocol files shipped inside the wheel live under this
package directory:

``protocols/ednet_corrected/protocol.json``
    The frozen corrected-EdNet protocol ``ednet_corrected_publication_v1``.
``protocols/assistments2017/protocol.json``
    The frozen ASSISTments 2017 protocol ``ASSISTMENTS2017_MAIN_V1``.
``protocols/assistments2017_oov_neutral/protocol.json``
    The corrected ASSISTments 2017 protocol
    ``ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1``. It differs from the
    historical ASSISTments protocol only in the problem-OOV execution
    semantics: a problem-OOV row reads a fixed neutral difficulty of
    ``0.0`` and never reads or writes a real item difficulty.

They are byte-for-byte copies of the repository-level ``configs/`` files.
``configs/`` remains the editable source of truth for humans; this package
directory is the authoritative *distributed* copy. A drift test
(``tests/test_packaging_resources.py``) fails if the two ever diverge.

Use :func:`kclearner.protocols.protocol_text` or
:func:`kclearner.protocols.protocol_bytes` to read a packaged protocol
without assuming a filesystem layout.
"""

from __future__ import annotations

from importlib import resources
from typing import Any

__all__ = [
    "ALL_PROTOCOL_RESOURCE_PATHS",
    "CORRECTED_ASSISTMENTS_PROTOCOL_KEY",
    "CORRECTED_ASSISTMENTS_PROTOCOL_RESOURCE_PATH",
    "PROTOCOL_RESOURCE_PATHS",
    "protocol_bytes",
    "protocol_path",
    "protocol_text",
    "read_protocol_text",
]

#: Mapping of dataset key to the packaged protocol resource path, relative
#: to this package. ``ednet_kt1`` is the CLI spelling of the corrected-EdNet
#: protocol.
PROTOCOL_RESOURCE_PATHS: dict[str, str] = {
    "ednet_kt1": "ednet_corrected/protocol.json",
    "assistments2017": "assistments2017/protocol.json",
}

#: The additional packaged ASSISTments protocol that selects the corrected
#: problem-OOV execution semantics. It is **not** the default protocol for
#: ``assistments2017``: it must be selected explicitly, so that no existing
#: entry point changes its result without an explicit request.
CORRECTED_ASSISTMENTS_PROTOCOL_KEY = "assistments2017_oov_neutral"
CORRECTED_ASSISTMENTS_PROTOCOL_RESOURCE_PATH = (
    "assistments2017_oov_neutral/protocol.json"
)

#: Every packaged protocol resource, keyed by its resource key.
ALL_PROTOCOL_RESOURCE_PATHS: dict[str, str] = {
    **PROTOCOL_RESOURCE_PATHS,
    CORRECTED_ASSISTMENTS_PROTOCOL_KEY: (
        CORRECTED_ASSISTMENTS_PROTOCOL_RESOURCE_PATH
    ),
}


def _traversable(dataset: str):
    relative = ALL_PROTOCOL_RESOURCE_PATHS.get(dataset)
    if relative is None:
        raise KeyError(
            f"no packaged protocol for dataset {dataset!r}; "
            f"known datasets: {sorted(ALL_PROTOCOL_RESOURCE_PATHS)}"
        )
    resource = resources.files(__package__).joinpath(relative)
    return resource


def protocol_bytes(dataset: str) -> bytes:
    """Return the raw packaged protocol bytes for ``dataset``."""

    return _traversable(dataset).read_bytes()


def protocol_text(dataset: str, *, encoding: str = "utf-8") -> str:
    """Return the packaged protocol text for ``dataset``."""

    return _traversable(dataset).read_text(encoding=encoding)


def protocol_path(dataset: str) -> str:
    """Return a printable location of the packaged protocol resource.

    The returned string is informational only. It is not guaranteed to be a
    real filesystem path (a zip-imported package has no real path), so it
    must never be used to open the file. Use :func:`protocol_text` instead.
    """

    return str(_traversable(dataset))


def read_protocol_text(dataset: str, *, encoding: str = "utf-8") -> str:
    """Alias of :func:`protocol_text` kept for call-site readability."""

    return protocol_text(dataset, encoding=encoding)
