"""Installable example helpers that ship with the KC-Learner package.

This subpackage holds demonstration code that is distributed with the
wheel, so that an installed package can produce and run a synthetic
demonstration without a source checkout.

The modules here are demonstrations and utilities. They are not part of
the scientific model implementations, and nothing in them changes a
frozen protocol, an identity algorithm, or the formal lifecycle.
"""

from __future__ import annotations

__all__ = ["synthetic_dataset"]
