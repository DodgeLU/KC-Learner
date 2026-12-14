"""Availability of the optional extras, for dependency-aware test guards.

The core installation contains only the core dependencies (numpy). The
neural extra adds torch and pykt-toolkit, and the parquet extra adds
pyarrow. A test that genuinely needs one of them is skipped with a
dependency-specific reason when that dependency is absent, and runs
normally when it is installed.

A dependency is treated as *available* whenever it can be found. A
dependency that is installed but broken is therefore not silently
treated as missing: its import error surfaces as a test error, which is
the correct outcome. Only a genuinely absent module (or an absent
distribution) is reported as a skip.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util

TORCH_SKIP_REASON = (
    "requires the optional neural extra: torch is not installed"
)
PYKT_SKIP_REASON = (
    "requires the optional neural extra: pykt-toolkit is not installed"
)
PYARROW_SKIP_REASON = (
    "requires the optional parquet extra: pyarrow is not installed"
)


def module_present(name: str) -> bool:
    """Whether ``name`` can be found, without importing it."""

    return importlib.util.find_spec(name) is not None


def distribution_present(name: str) -> bool:
    """Whether the distribution ``name`` has installed metadata."""

    try:
        importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


TORCH_AVAILABLE = module_present("torch")
PYARROW_AVAILABLE = module_present("pyarrow")
# pykt models import torch, and the project reads the pykt-toolkit version,
# so the neural stack needs both the module and its distribution metadata.
PYKT_AVAILABLE = module_present("pykt") and distribution_present("pykt-toolkit")
NEURAL_AVAILABLE = TORCH_AVAILABLE and PYKT_AVAILABLE


def requires_torch(test):
    """Skip ``test`` when torch is absent."""

    import unittest

    return unittest.skipUnless(TORCH_AVAILABLE, TORCH_SKIP_REASON)(test)


def requires_pykt(test):
    """Skip ``test`` when the pyKT neural stack is absent."""

    import unittest

    return unittest.skipUnless(NEURAL_AVAILABLE, PYKT_SKIP_REASON)(test)


def requires_pyarrow(test):
    """Skip ``test`` when pyarrow is absent."""

    import unittest

    return unittest.skipUnless(PYARROW_AVAILABLE, PYARROW_SKIP_REASON)(test)
