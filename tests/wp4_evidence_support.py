"""Opt-in gate for tests that need retained private WP4 research evidence.

Some WP4 regression tests assert against the private research runners
(``wp4_evidence/wp4_d1``, ``wp4_evidence/wp4_d2``). Those files are not part
of the public repository, so the default public run must skip them, while
independently executable tests keep running.

The gate is explicit and documented:

* By default (no environment variable) a private-evidence test is skipped
  with a reason that names the missing path.
* ``KCLEARNER_RUN_PRIVATE_WP4_EVIDENCE=1`` requests the private checks. If
  the required asset is missing, the module errors clearly instead of
  skipping, so an explicitly requested verification cannot silently pass.

No private artifact is copied, generated or uploaded by this module.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

REQUEST_VARIABLE = "KCLEARNER_RUN_PRIVATE_WP4_EVIDENCE"


def private_evidence_requested() -> bool:
    return os.environ.get(REQUEST_VARIABLE, "") == "1"


def skip_unless_private_evidence(path: Path):
    """A ``skipUnless`` decorator that names the missing path."""

    return unittest.skipUnless(
        path.exists(),
        f"private WP4 research evidence is absent: {path} "
        f"(set {REQUEST_VARIABLE}=1 to require it)",
    )


def check_private_evidence_request(path: Path) -> None:
    """Skip the module by default; error when requested but absent.

    Called from ``setUpModule``. ``unittest`` reports a ``SkipTest`` raised
    there as a skip of every test in the module, and another exception as a
    module error.
    """

    if path.exists():
        return
    if private_evidence_requested():
        raise AssertionError(
            f"{REQUEST_VARIABLE}=1 was requested but the private evidence "
            f"asset {path} is missing"
        )
    raise unittest.SkipTest(
        f"private WP4 research evidence is absent: {path} "
        f"(set {REQUEST_VARIABLE}=1 to require it)"
    )
