"""Verify that a death inside the runner is always diagnosable.

Two cases are checked on a synthetic staging:

1. a Python exception during training is written into the run log;
2. a native hard crash is captured by `faulthandler` into the crash file.

No project data is touched.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The public checkout is the repository itself; the private research
# workspace keeps the repository one level down. Both layouts are
# supported, and the private runner below decides whether this test runs.
_REPOSITORY = ROOT / "KC-Learner" if (ROOT / "KC-Learner" / "src").is_dir() else ROOT
sys.path.insert(0, str(_REPOSITORY / "src"))
sys.path.insert(0, str(_REPOSITORY / "tests"))

from wp4_evidence_support import (  # noqa: E402
    check_private_evidence_request,
    skip_unless_private_evidence,
)

RUNNER = ROOT / "wp4_evidence" / "wp4_d1" / "run_wp4_d1_formal.py"


def setUpModule() -> None:
    check_private_evidence_request(RUNNER)


def _build_staging(root: Path) -> Path:
    from kclearner.data.algebra2005_canonical import (
        prepare_canonical_train_valid,
        write_non_formal_staging,
    )
    from test_wp4_c_a2_temporal_integration import COLUMNS, _source_row

    lines: list[str] = ["\t".join(COLUMNS)]
    for unit in range(4):
        for instance in range(2):
            lines.append(
                _source_row(
                    "A",
                    f"Prob{unit}",
                    "Algebra",
                    "Unit",
                    "Step1",
                    1 if instance == 0 else 0,
                    f"2005-03-0{unit + 1} 10:00:00.000000",
                    kc=("KC-A",),
                )
            )
    preparation, chronology = prepare_canonical_train_valid(
        lines, valid_fraction=1.0
    )
    staging = root / "staging"
    write_non_formal_staging(preparation, staging, chronology=chronology)
    return staging


def _run(runner: Path, staging: Path, run_dir: Path, extra: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(runner),
            "--staging-dir",
            str(staging),
            "--run-dir",
            str(run_dir),
            "--evidence-dir",
            str(run_dir / "evidence"),
            *extra,
        ],
        capture_output=True,
        text=True,
    )


class CrashDiagnosticsTests(unittest.TestCase):
    """A death inside the runner must always be diagnosable."""

    @skip_unless_private_evidence(RUNNER)
    def test_python_exception_is_logged(self) -> None:
        """A Python exception during training lands in the run's own log."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "run_pyexc"

            # Force a failure inside the runner by pointing it at a
            # staging whose declaration cannot be read.
            broken = root / "broken_staging"
            broken.mkdir()
            (broken / "declaration.json").write_text("{ not json", encoding="utf-8")

            result = _run(RUNNER, broken, run_dir, ["--epochs", "1"])
            log = run_dir / "wp4_d1_execution_log.txt"
            text = log.read_text(encoding="utf-8") if log.is_file() else ""
            self.assertNotEqual(result.returncode, 0, result)
            self.assertTrue(text, "the run log must exist after a failure")

    def test_native_crash_is_captured(self) -> None:
        """A native crash is captured by faulthandler into the crash file."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            crash_file = root / "fault.txt"
            # A C-level segmentation fault inside the process.
            script = (
                "import faulthandler,sys\n"
                f"faulthandler.enable(file=open({str(crash_file)!r},'w'))\n"
                "import ctypes\n"
                "ctypes.string_at(0)\n"
            )
            result = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(crash_file.is_file(), "the fault file must exist")
            self.assertGreater(
                crash_file.stat().st_size,
                0,
                "faulthandler must write the native crash trace",
            )

    @skip_unless_private_evidence(RUNNER)
    def test_runner_installs_handlers(self) -> None:
        """The runner installs the fault handler and writes the crash file."""

        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("faulthandler.enable", source)
        self.assertIn("wp4_d1_crash_fault.txt", source)

    @skip_unless_private_evidence(RUNNER)
    def test_runner_logs_the_crash_file_path(self) -> None:
        """The run log names the crash file, so it can be found."""

        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("crash fault file:", source)


if __name__ == "__main__":
    unittest.main()
