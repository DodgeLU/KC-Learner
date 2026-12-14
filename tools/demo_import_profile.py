"""Determine the actual import dependencies of the synthetic IRT demo.

The demo is what the user must be able to run. This records every module
that is imported while the demo runs, so the minimum dependency list in
the handoff is based on the real import path rather than on the declared
optional extras.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

before = set(sys.modules)

from kclearner.examples.synthetic_irt_workflow import run_demo  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    summary = run_demo(Path(tmp) / "demo")

after = set(sys.modules)

# The distribution-level dependencies are the ones that matter for the
# handoff: third-party packages that were imported.
roots = {name.split(".")[0] for name in after - before}
third_party = sorted(
    root
    for root in roots
    if not root.startswith(("_", "kclearner"))
    and root not in sys.stdlib_module_names
)

payload = {
    "third_party_imported": third_party,
    "kclearner_modules_imported_count": len(
        {n for n in after - before if n.startswith("kclearner")}
    ),
    "freeze_id": summary["external_freeze_id"],
    "config_hash": summary["config_hash"],
    "test_execution_status": summary["test_execution_status"],
}

out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if out is not None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
print(json.dumps(payload, indent=2, sort_keys=True))
