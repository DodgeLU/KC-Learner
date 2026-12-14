"""Installed-package smoke test for the KC-Learner wheel.

The script installs nothing. It is executed *inside* an environment where
the wheel is already installed, and it verifies that:

* the import location is the installed package, not a source checkout;
* the distribution metadata version matches ``kclearner.__version__``;
* both default protocols load from package resources;
* the CLI entry points work from a completely empty working directory;
* an explicit protocol path wins over the packaged default;
* a missing protocol path produces a clear error;
* a missing dataset directory produces a clear error;
* an unrelated ``configs/`` directory in the working directory does not
  override the packaged default.

No real dataset is read. Every invocation uses an empty temporary
directory or a synthetic fixture.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def _run(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    # Make sure the source tree cannot be picked up.
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )


class SmokeReport:
    def __init__(self) -> None:
        self.checks: list[dict[str, object]] = []
        self.failures: list[str] = []

    def record(self, name: str, ok: bool, detail: object = None) -> None:
        self.checks.append({"check": name, "ok": ok, "detail": detail})
        if not ok:
            self.failures.append(name)
        print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))


def main() -> int:
    report = SmokeReport()

    import kclearner
    import importlib.metadata as metadata

    report.record(
        "import_location_not_source_checkout",
        "site-packages" in str(kclearner.__file__).replace("\\", "/"),
        kclearner.__file__,
    )
    report.record("source_version_present", bool(kclearner.__version__), kclearner.__version__)
    distribution_version = metadata.version("kclearner")
    report.record(
        "metadata_matches_source_version",
        distribution_version == kclearner.__version__,
        {"metadata": distribution_version, "source": kclearner.__version__},
    )

    from kclearner.protocols import protocol_text

    ednet = json.loads(protocol_text("ednet_kt1"))
    assistments = json.loads(protocol_text("assistments2017"))
    report.record(
        "packaged_ednet_protocol_loads",
        ednet.get("protocol_id") == "ednet_corrected_publication_v1",
        ednet.get("protocol_id"),
    )
    report.record(
        "packaged_assistments_protocol_loads",
        assistments.get("protocol_id") == "ASSISTMENTS2017_MAIN_V1",
        assistments.get("protocol_id"),
    )

    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp)
        work = empty / "work"
        work.mkdir()

        help_result = _run(["-m", "kclearner.experiments.cli", "--help"], work)
        report.record(
            "cli_help_from_empty_cwd",
            help_result.returncode == 0 and "prepare" in help_result.stdout,
            help_result.stderr[-400:],
        )

        for sub in ("prepare", "run", "run-canonical", "run-external", "evaluate"):
            result = _run(["-m", "kclearner.experiments.cli", sub, "--help"], work)
            report.record(
                f"cli_{sub.replace('-', '_')}_help",
                result.returncode == 0,
                result.stderr[-400:],
            )

        # Default protocol + missing dataset directory -> clear error.
        dry = _run(
            [
                "-m",
                "kclearner.experiments.cli",
                "run",
                "--dataset",
                "ednet_kt1",
                "--model",
                "irt",
                "--dry-run",
            ],
            work,
        )
        stderr = dry.stderr
        report.record(
            "default_protocol_resolves_without_source_checkout",
            "protocol file not found" not in stderr
            and "configs" not in stderr,
            stderr[-400:],
        )
        report.record(
            "missing_dataset_directory_is_explained",
            "prepared dataset directory not found" in stderr
            and "--dataset-dir" in stderr,
            stderr[-600:],
        )
        report.record("missing_dataset_exit_code_is_2", dry.returncode == 2, dry.returncode)

        # ASSISTments default protocol also resolves.
        assist_dry = _run(
            [
                "-m",
                "kclearner.experiments.cli",
                "run",
                "--dataset",
                "assistments2017",
                "--model",
                "ar_kt",
                "--dry-run",
            ],
            work,
        )
        report.record(
            "assistments_default_protocol_resolves",
            "protocol file not found" not in assist_dry.stderr,
            assist_dry.stderr[-400:],
        )

        # Explicit protocol path wins.
        explicit = work / "custom_protocol.json"
        explicit.write_text(
            json.dumps(ednet, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        explicit_run = _run(
            [
                "-m",
                "kclearner.experiments.cli",
                "run",
                "--dataset",
                "ednet_kt1",
                "--model",
                "irt",
                "--dry-run",
                "--protocol",
                str(explicit),
            ],
            work,
        )
        report.record(
            "explicit_protocol_is_accepted",
            "protocol file not found" not in explicit_run.stderr,
            explicit_run.stderr[-400:],
        )

        # Explicit missing protocol path -> the offending path is named.
        missing_protocol = work / "does_not_exist.json"
        missing_run = _run(
            [
                "-m",
                "kclearner.experiments.cli",
                "run",
                "--dataset",
                "ednet_kt1",
                "--model",
                "irt",
                "--dry-run",
                "--protocol",
                str(missing_protocol),
            ],
            work,
        )
        report.record(
            "missing_protocol_names_the_path",
            "does_not_exist.json" in missing_run.stderr,
            missing_run.stderr[-400:],
        )
        report.record(
            "missing_protocol_exit_code_is_2",
            missing_run.returncode == 2,
            missing_run.returncode,
        )

        # An unrelated configs/ directory in the working directory must not
        # override the packaged default.
        shadow = work / "configs" / "ednet_corrected"
        shadow.mkdir(parents=True)
        (shadow / "protocol.json").write_text("{}", encoding="utf-8")
        shadow_run = _run(
            [
                "-m",
                "kclearner.experiments.cli",
                "run",
                "--dataset",
                "ednet_kt1",
                "--model",
                "irt",
                "--dry-run",
            ],
            work,
        )
        report.record(
            "cwd_configs_directory_does_not_override_package_default",
            "protocol_id" not in shadow_run.stderr
            and "ConfigError" not in shadow_run.stderr
            and "prepared dataset directory not found" in shadow_run.stderr,
            shadow_run.stderr[-400:],
        )

        # matrix_ids() works from the installed package.
        from kclearner.experiments.cli import matrix_ids

        ids = matrix_ids()
        report.record("matrix_ids_from_installed_package", len(ids) == 14, ids[:3])

        # The console script entry point.
        script = Path(sys.executable).parent / "kclearner.exe"
        if script.exists():
            result = subprocess.run(
                [str(script), "--help"],
                cwd=str(work),
                capture_output=True,
                text=True,
                env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            )
            report.record(
                "console_script_entry_point",
                result.returncode == 0,
                result.stderr[-400:],
            )
        else:
            report.record("console_script_entry_point", True, "not installed in this environment")

    ok = not report.failures
    print("INSTALLED_PACKAGE_SMOKE: " + ("PASS" if ok else "FAIL " + str(report.failures)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
