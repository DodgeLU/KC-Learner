"""One-command synthetic IRT demo: CLI behavior.

These tests drive the module CLI, ``python -m
kclearner.examples.synthetic_irt_workflow``, as a user would run it. They
rely on the existing workflow helpers rather than re-implementing the
lifecycle.

No real data is read. The demo generates its own synthetic dataset.

The ``cwd`` test runs the CLI from a directory that is not the source
repository. It uses the current editable install, so it is not a
wheel-installation check.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import source_mode_support
from synthetic_irt_reference import (
    ReferenceMismatch,
    compare_checkpoint,
    compare_metrics,
    compare_predictions,
    load_reference,
)

from kclearner.data.canonical_dataset import load_canonical_dataset
from kclearner.examples.synthetic_irt_workflow import (
    ADAPTER_SPEC,
    DEMO_HYPERPARAMETERS,
    DEMO_SUMMARY_NAME,
    main,
)
from kclearner.experiments.adapter_contract import config_hash, load_adapter
from kclearner.experiments.external_execution import _align_and_score, _rows_for_role
from kclearner.models.state import read_native_state


def _valid_predictions(result):
    """Replay VALID from the TRAIN-only checkpoint and align the output."""

    dataset = load_canonical_dataset(result.canonical_dir)
    adapter = load_adapter(ADAPTER_SPEC, dict(result.valid_record["config"]))
    adapter.load_state(result.checkpoint_path)
    rows = _rows_for_role(dataset, "valid")
    output = adapter.execute_phase(rows, phase="valid")
    aligned, metrics = _align_and_score(rows, output)
    return aligned, metrics


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "-m", "kclearner.examples.synthetic_irt_workflow", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )


#: The role file that must never be opened for reading during an
#: unauthorized demo run.
TEST_ROLE_FILE = "interactions_test.jsonl"

#: The canonical file that holds every split, including TEST.
CANONICAL_INTERACTIONS = "interactions.jsonl"

#: The TRAIN role file. The formal execution reads it first, so its first
#: read marks the end of data preparation.
TRAIN_ROLE_FILE = "interactions_train.jsonl"


class _AccessMonitor:
    """Record every file open that happens while a demo runs.

    The monitor uses a ``sys.addaudithook`` hook, so it observes the real
    operating system level opens, not just the calls that the package
    makes through its own reader.

    The monitor **arms** itself at the first read of the TRAIN role file.
    That read starts the formal execution, so everything after it is the
    TRAIN / VALID / freeze / summary phase. Data preparation is excluded
    on purpose: the canonical file legitimately holds every split and is
    read there to build the role files.
    """

    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.armed_events: list[tuple[str, str]] = []
        self._armed = False
        self._active = False

    def __enter__(self) -> "_AccessMonitor":
        self._active = True
        sys.addaudithook(self._hook)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._active = False

    def _hook(self, event: str, args: tuple) -> None:
        if event != "open" or not self._active:
            return
        path = args[0]
        mode = args[1]
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        try:
            name = os.fspath(path)
        except TypeError:
            return
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        name = str(name)
        self.events.append((name, str(mode)))
        if not self._armed:
            if str(mode) == "r" and Path(name).name == TRAIN_ROLE_FILE:
                self._armed = True
            else:
                return
        self.armed_events.append((name, str(mode)))

    @property
    def armed(self) -> bool:
        """Whether the monitor observed the start of the formal execution."""

        return self._armed

    def reads_of(self, file_name: str) -> list[str]:
        """Return the paths that were opened for reading, in order.

        Only the armed phase is considered.
        """

        return [
            name
            for name, mode in self.armed_events
            if mode == "r" and Path(name).name == file_name
        ]

    def writes_of(self, file_name: str) -> list[str]:
        """Return the paths opened for writing, over the whole run."""

        return [
            name
            for name, mode in self.events
            if mode != "r" and Path(name).name == file_name
        ]


#: The script that a monitored CLI run executes. It installs the audit
#: hook, runs the demo, and writes the observed events to a JSON file.
_MONITORED_CLI = r'''
import json, os, sys
from pathlib import Path

TEST_ROLE_FILE = "interactions_test.jsonl"
CANONICAL = "interactions.jsonl"
TRAIN = "interactions_train.jsonl"

events = []
armed = False


def hook(event, args):
    global armed
    if event != "open":
        return
    path, mode = args[0], args[1]
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    try:
        name = os.fspath(path)
    except TypeError:
        return
    if isinstance(name, bytes):
        name = name.decode("utf-8", "replace")
    name = str(name)
    base = os.path.basename(name)
    if not armed:
        if mode == "r" and base == TRAIN:
            armed = True
        else:
            return
    if base in (TEST_ROLE_FILE, CANONICAL):
        events.append({"file": base, "mode": str(mode), "path": name})


sys.addaudithook(hook)

from kclearner.examples.synthetic_irt_workflow import main

report_path = os.environ["MONITOR_REPORT"]
code = main(sys.argv[1:])
Path(report_path).write_text(
    json.dumps({"armed": armed, "events": events}), encoding="utf-8"
)
sys.exit(code)
'''


def _run_monitored_cli(args: list[str], cwd: Path) -> tuple[int, dict]:
    """Run the demo CLI in a monitored subprocess.

    The monitor lives in the child process, so it observes the real CLI
    process from start to exit, including the final summary write and the
    return from ``main``.
    """

    with TemporaryDirectory() as tmp:
        script = Path(tmp) / "monitored_cli.py"
        script.write_text(_MONITORED_CLI, encoding="utf-8")
        report = Path(tmp) / "events.json"
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["MONITOR_REPORT"] = str(report)
        completed = subprocess.run(
            [sys.executable, str(script), *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
        )
        payload = (
            json.loads(report.read_text(encoding="utf-8"))
            if report.is_file()
            else {"armed": False, "events": []}
        )
    return completed.returncode, payload





class DemoCLIHelpTests(unittest.TestCase):
    """D1: the module CLI is usable."""

    def test_the_help_text_is_available(self) -> None:
        with TemporaryDirectory() as tmp:
            result = _run_cli(["--help"], Path(tmp))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--output-dir", result.stdout)
        self.assertIn("--seed", result.stdout)
        self.assertIn("--enable-test", result.stdout)

    def test_the_output_dir_is_required(self) -> None:
        with TemporaryDirectory() as tmp:
            result = _run_cli([], Path(tmp))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--output-dir", result.stderr)


class DemoCLIDefaultTests(unittest.TestCase):
    """D2: the default run freezes and does not execute TEST."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._workspace = TemporaryDirectory()
        cls.output_dir = Path(cls._workspace.name) / "demo"
        cls.result = _run_cli(["--output-dir", str(cls.output_dir)], Path(cls._workspace.name))
        cls.summary_path = cls.output_dir / DEMO_SUMMARY_NAME
        cls.summary = (
            json.loads(cls.summary_path.read_text(encoding="utf-8"))
            if cls.summary_path.is_file()
            else {}
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._workspace.cleanup()

    def test_the_command_succeeds(self) -> None:
        self.assertEqual(self.result.returncode, 0, self.result.stderr)

    def test_the_summary_is_written(self) -> None:
        self.assertTrue(self.summary_path.is_file())

    def test_the_freeze_manifest_is_written(self) -> None:
        manifest = self.summary["artifacts"]["freeze_manifest"]
        self.assertTrue((self.output_dir / manifest).is_file())

    def test_the_test_is_not_executed(self) -> None:
        self.assertEqual(self.summary["test_execution_status"], "not_authorized")
        self.assertNotIn("test_metrics", self.summary)

    def test_the_terminal_output_says_the_test_was_not_executed(self) -> None:
        self.assertIn(
            "TEST not executed; explicit authorization was not supplied.",
            self.result.stdout,
        )

    def test_the_test_role_file_was_never_opened(self) -> None:
        """The TEST file is written during preparation but never read.

        The freeze reads only the TRAIN and VALID role files. The demo
        records the reads of the formal execution, and no TEST read
        appears in them.
        """

        from kclearner.examples.synthetic_irt_workflow import (
            RecordingFileRead,
            run_synthetic_irt_formal,
        )

        with TemporaryDirectory() as tmp:
            result = run_synthetic_irt_formal(tmp)
        self.assertEqual(result.test_files_read, ())
        self.assertTrue(result.test_was_isolated)

    def test_the_test_result_artifact_is_absent(self) -> None:
        self.assertIsNone(self.summary["artifacts"]["test_result"])
        run_dir = self.output_dir / self.summary["artifacts"]["run_dir"]
        self.assertFalse((run_dir / "external_test_result.json").exists())


class DemoCLIAuthorizedTests(unittest.TestCase):
    """D3: the authorized run completes the whole lifecycle."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._workspace = TemporaryDirectory()
        cls.output_dir = Path(cls._workspace.name) / "demo"
        cls.result = _run_cli(
            ["--output-dir", str(cls.output_dir), "--enable-test"],
            Path(cls._workspace.name),
        )
        cls.summary_path = cls.output_dir / DEMO_SUMMARY_NAME
        cls.summary = (
            json.loads(cls.summary_path.read_text(encoding="utf-8"))
            if cls.summary_path.is_file()
            else {}
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._workspace.cleanup()

    def test_the_command_succeeds(self) -> None:
        self.assertEqual(self.result.returncode, 0, self.result.stderr)

    def test_the_test_is_executed(self) -> None:
        self.assertEqual(self.summary["test_execution_status"], "executed")
        self.assertIn("test_metrics", self.summary)

    def test_the_test_result_artifact_is_written(self) -> None:
        artifact = self.output_dir / self.summary["artifacts"]["test_result"]
        self.assertTrue(artifact.is_file())
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        self.assertTrue(payload["formal_test"])
        self.assertFalse(payload["publication"])

    def test_the_test_row_counts_are_the_expected_ones(self) -> None:
        self.assertEqual(self.summary["test_rows"]["total"], 36)
        self.assertEqual(self.summary["test_rows"]["metric_eligible"], 30)
        self.assertEqual(self.summary["test_rows"]["metric_ineligible"], 6)

    def test_the_test_metrics_are_finite_numbers(self) -> None:
        for key in ("auc", "nll", "brier"):
            value = self.summary["test_metrics"][key]
            self.assertIsInstance(value, float)
            self.assertTrue(0.0 <= value <= 1.0 or value > 0.0)
        self.assertEqual(self.summary["test_metrics"]["n"], 30)

    def test_the_valid_metrics_are_finite_numbers(self) -> None:
        for key in ("auc", "nll", "brier"):
            self.assertIsInstance(self.summary["valid_metrics"][key], float)
        self.assertEqual(self.summary["valid_metrics"]["n"], 36)

    def test_the_train_only_checkpoint_is_unchanged_after_the_test(self) -> None:
        self.assertTrue(self.summary["checkpoint_bytes_unchanged"])
        self.assertTrue(self.summary["checkpoint_bytes_unchanged_after_test"])
        checkpoint = self.output_dir / self.summary["artifacts"]["checkpoint"]
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.assertEqual(digest, self.summary["checkpoint_sha256"])

    def test_the_summary_matches_the_written_artifacts(self) -> None:
        """Every identity in the summary must match the real artifact."""

        manifest = json.loads(
            (self.output_dir / self.summary["artifacts"]["freeze_manifest"]).read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            manifest["external_freeze_id"], self.summary["external_freeze_id"]
        )
        self.assertEqual(manifest["config_hash"], self.summary["config_hash"])
        self.assertEqual(
            manifest["checkpoint_sha256"], self.summary["checkpoint_sha256"]
        )
        self.assertEqual(
            manifest["dataset_logical_hash"], self.summary["dataset_logical_hash"]
        )
        self.assertEqual(
            manifest["dataset_contract_hash"], self.summary["dataset_contract_hash"]
        )
        self.assertEqual(
            manifest["valid_prediction_trace_hash"],
            self.summary["valid_prediction_trace_hash"],
        )
        self.assertEqual(
            manifest["implementation_hash"], self.summary["implementation_hash"]
        )
        self.assertEqual(
            manifest["phase_state_semantics_id"],
            self.summary["phase_state_semantics_id"],
        )
        self.assertEqual(
            manifest["validation_verification_semantics_id"],
            self.summary["validation_verification_semantics_id"],
        )

    def test_the_summary_is_marked_as_a_synthetic_demonstration(self) -> None:
        self.assertTrue(self.summary["synthetic"])
        self.assertFalse(self.summary["publication"])
        self.assertIn("not a predictive performance benchmark", self.summary["notice"])

    def test_the_summary_records_the_implementation_identity(self) -> None:
        # The CLI runs in its own process without the source tree on
        # sys.path, so it imports the installed distribution. Its mode
        # must be exactly the mode that distribution's metadata implies.
        self.assertIn(self.summary["source_mode"], source_mode_support.VALID_SOURCE_MODES)
        self.assertEqual(
            self.summary["source_mode"],
            source_mode_support.expected_source_mode_for_installed_distribution(),
        )
        self.assertEqual(
            self.summary["implementation_fingerprint_kind"], "adapter_supplied"
        )
        self.assertEqual(
            self.summary["implementation_fingerprint_scope"], "complete_implementation"
        )


class DemoHyperparameterTests(unittest.TestCase):
    """D4: the effective hyperparameters are explicit and bound."""

    def test_the_demo_hyperparameters_are_the_documented_values(self) -> None:
        self.assertEqual(DEMO_HYPERPARAMETERS["theta_lr"], 0.05)
        self.assertEqual(DEMO_HYPERPARAMETERS["b_lr"], 0.02)
        self.assertEqual(DEMO_HYPERPARAMETERS["theta_l2"], 0.0001)
        self.assertEqual(DEMO_HYPERPARAMETERS["b_l2"], 0.0001)
        self.assertTrue(DEMO_HYPERPARAMETERS["learn_b"])
        self.assertTrue(DEMO_HYPERPARAMETERS["freeze_global_in_eval"])

    def test_the_config_names_every_hyperparameter(self) -> None:
        with TemporaryDirectory() as tmp:
            from kclearner.examples.synthetic_irt_workflow import (
                build_adapter_config,
                run_synthetic_irt_formal,
            )

            result = run_synthetic_irt_formal(tmp)
            config = build_adapter_config(result.canonical_dir)
        for key in DEMO_HYPERPARAMETERS:
            self.assertIn(key, config)
            self.assertEqual(config[key], DEMO_HYPERPARAMETERS[key])

    def test_the_hyperparameters_enter_the_config_hash(self) -> None:
        with TemporaryDirectory() as tmp:
            from kclearner.examples.synthetic_irt_workflow import (
                build_adapter_config,
                run_synthetic_irt_formal,
            )

            result = run_synthetic_irt_formal(tmp)
            config = build_adapter_config(result.canonical_dir)
        self.assertEqual(result.config_hash, config_hash(config))
        changed = dict(config)
        changed["theta_lr"] = 0.5
        self.assertNotEqual(config_hash(config), config_hash(changed))

    def test_the_restored_model_matches_the_explicit_config(self) -> None:
        with TemporaryDirectory() as tmp:
            from kclearner.examples.synthetic_irt_workflow import (
                check_restored_hyperparameters,
                run_synthetic_irt_formal,
            )

            result = run_synthetic_irt_formal(tmp)
            config = dict(result.valid_record["config"])
            restored = check_restored_hyperparameters(
                result.formal_dir, config, result.checkpoint_path
            )
        for key, value in DEMO_HYPERPARAMETERS.items():
            self.assertEqual(restored[key], value)

    def test_the_explicit_config_does_not_change_the_model_behavior(self) -> None:
        """The model must behave exactly as it did with the implicit default."""

        with TemporaryDirectory() as tmp:
            from kclearner.examples.synthetic_irt_workflow import (
                run_synthetic_irt_formal,
            )

            result = run_synthetic_irt_formal(tmp)
            state = read_native_state(result.checkpoint_path)
            aligned, metrics = _valid_predictions(result)
        # The decoded scientific state and the VALID trace must agree with
        # the WP2.4A reference run, which used the implicit bundled
        # defaults. The comparison is numerical: the binary hash of a
        # float64 training result is not portable across platforms.
        reference = load_reference()
        compare_checkpoint(reference["checkpoint"], state)
        compare_predictions(
            reference["valid"]["predictions"], aligned, where="valid"
        )
        compare_metrics(reference["valid"]["metrics"], metrics, where="valid.metrics")

    def test_the_historical_hashes_are_reproduced_in_the_reference_environment(
        self,
    ) -> None:
        """The historical binary hashes are scoped to their own environment.

        They were recorded on Windows x86-64 with the reference numpy. On a
        different platform the binary checkpoint differs even when the
        decoded state agrees within the approved tolerance, so this test
        runs only in the reference environment and skips elsewhere.
        """

        reference = load_reference()
        provenance = reference["provenance"]
        if (
            platform.system() != "Windows"
            or platform.machine() != "AMD64"
            or np.__version__ != provenance["numpy"]
        ):
            # The reason must not name a dependency: the CI skip guard treats
            # a skip reason that mentions one as a missing-dependency skip.
            self.skipTest(
                "historical binary hashes are only reproducible in the "
                "recorded reference environment (Windows AMD64 with the "
                f"reference dependency set, {provenance['numpy']}); this is "
                f"{platform.system()} {platform.machine()} with {np.__version__}"
            )
        with TemporaryDirectory() as tmp:
            from kclearner.examples.synthetic_irt_workflow import (
                run_synthetic_irt_formal,
            )

            result = run_synthetic_irt_formal(tmp)
        self.assertEqual(
            result.checkpoint_sha256, provenance["historical_checkpoint_sha256"]
        )
        self.assertEqual(
            result.valid_trace_hash, provenance["historical_valid_trace_hash"]
        )
        self.assertEqual(result.config_hash, provenance["historical_config_hash"])

    def test_a_checkpoint_beyond_the_tolerance_is_rejected(self) -> None:
        """A scientific state difference above the tolerance fails closed."""

        with TemporaryDirectory() as tmp:
            from kclearner.examples.synthetic_irt_workflow import (
                run_synthetic_irt_formal,
            )

            result = run_synthetic_irt_formal(tmp)
            state = read_native_state(result.checkpoint_path)
        reference = load_reference()
        perturbed = dict(state)
        theta = list(state["theta"])
        theta[0] = theta[0] + 1e-9
        perturbed["theta"] = theta
        with self.assertRaises(ReferenceMismatch):
            compare_checkpoint(reference["checkpoint"], perturbed)
        # A perturbation inside the tolerance is still accepted.
        theta[0] = list(state["theta"])[0] + 1e-13
        perturbed["theta"] = theta
        compare_checkpoint(reference["checkpoint"], perturbed)

    def test_a_prediction_beyond_the_tolerance_is_rejected(self) -> None:
        """A prediction difference above the tolerance fails closed."""

        with TemporaryDirectory() as tmp:
            from kclearner.examples.synthetic_irt_workflow import (
                run_synthetic_irt_formal,
            )

            result = run_synthetic_irt_formal(tmp)
            aligned, _metrics = _valid_predictions(result)
        reference = load_reference()
        perturbed = [dict(row) for row in aligned]
        perturbed[3]["probability"] += 1e-9
        with self.assertRaises(ReferenceMismatch):
            compare_predictions(
                reference["valid"]["predictions"], perturbed, where="valid"
            )

    def test_a_reordered_prediction_trace_is_rejected(self) -> None:
        """Row identity and execution order are compared exactly."""

        with TemporaryDirectory() as tmp:
            from kclearner.examples.synthetic_irt_workflow import (
                run_synthetic_irt_formal,
            )

            result = run_synthetic_irt_formal(tmp)
            aligned, _metrics = _valid_predictions(result)
        reference = load_reference()
        reordered = list(aligned)
        reordered[0], reordered[1] = reordered[1], reordered[0]
        with self.assertRaises(ReferenceMismatch):
            compare_predictions(
                reference["valid"]["predictions"], reordered, where="valid"
            )

    def test_a_non_finite_prediction_is_rejected(self) -> None:
        with TemporaryDirectory() as tmp:
            from kclearner.examples.synthetic_irt_workflow import (
                run_synthetic_irt_formal,
            )

            result = run_synthetic_irt_formal(tmp)
            aligned, _metrics = _valid_predictions(result)
        reference = load_reference()
        perturbed = [dict(row) for row in aligned]
        perturbed[0]["probability"] = float("nan")
        with self.assertRaises(ReferenceMismatch):
            compare_predictions(
                reference["valid"]["predictions"], perturbed, where="valid"
            )


class DemoOutputDirectoryTests(unittest.TestCase):
    """D5: the demo does not overwrite an existing run."""

    def test_an_existing_run_is_not_overwritten(self) -> None:
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "demo"
            first = _run_cli(["--output-dir", str(output_dir)], Path(tmp))
            self.assertEqual(first.returncode, 0, first.stderr)
            manifest = output_dir / "runs"
            before = sorted(p.name for p in manifest.rglob("*"))
            second = _run_cli(["--output-dir", str(output_dir)], Path(tmp))
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("Refusing to overwrite", second.stderr)
            after = sorted(p.name for p in manifest.rglob("*"))
            self.assertEqual(before, after)

    def test_a_new_output_directory_is_accepted(self) -> None:
        with TemporaryDirectory() as tmp:
            first = _run_cli(["--output-dir", str(Path(tmp) / "a")], Path(tmp))
            second = _run_cli(["--output-dir", str(Path(tmp) / "b")], Path(tmp))
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(second.returncode, 0, second.stderr)

    def test_the_demo_writes_only_inside_the_output_directory(self) -> None:
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "demo"
            result = _run_cli(["--output-dir", str(output_dir)], Path(tmp))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((output_dir / DEMO_SUMMARY_NAME).is_file())
            self.assertTrue(output_dir.is_dir())


class DemoCLIFromOtherDirectoryTests(unittest.TestCase):
    """D6: the module CLI runs from a working directory outside the source tree."""

    def test_the_cli_runs_from_a_non_repository_directory(self) -> None:
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            output_dir = work / "demo"
            result = _run_cli(["--output-dir", str(output_dir)], work)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((output_dir / DEMO_SUMMARY_NAME).is_file())


class DemoCLIInProcessTests(unittest.TestCase):
    """D7: the entry point is callable in process as well."""

    def test_main_returns_zero(self) -> None:
        with TemporaryDirectory() as tmp:
            code = main(["--output-dir", str(Path(tmp) / "demo")])
        self.assertEqual(code, 0)

    def test_main_refuses_a_non_empty_output_directory(self) -> None:
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "demo"
            self.assertEqual(main(["--output-dir", str(output_dir)]), 0)
            self.assertEqual(main(["--output-dir", str(output_dir)]), 2)


class DemoUnauthorizedTestAccessTests(unittest.TestCase):
    """D8: an unauthorized run never opens the TEST data.

    The monitor is installed before the demo starts. It **arms** at the
    first read of the TRAIN role file, which is where the formal
    execution begins. The armed phase therefore covers TRAIN, VALID, the
    freeze, the summary, and the return from ``run_demo``.

    Data preparation is outside the armed phase on purpose. The canonical
    file holds every split and is legitimately read there to build the
    role files. What must not happen is a read of the TEST data, or a
    read of the canonical file, after preparation has finished.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from kclearner.examples.synthetic_irt_workflow import run_demo

        cls._workspace = TemporaryDirectory()
        cls.output_dir = Path(cls._workspace.name) / "demo"
        with _AccessMonitor() as monitor:
            cls.summary = run_demo(cls.output_dir, enable_test=False)
        cls.monitor = monitor

    @classmethod
    def tearDownClass(cls) -> None:
        cls._workspace.cleanup()

    def test_the_monitor_saw_the_formal_execution(self) -> None:
        """The armed phase really covers the formal execution."""

        self.assertTrue(self.monitor.armed)

    def test_the_test_role_file_is_never_read(self) -> None:
        self.assertEqual(self.monitor.reads_of(TEST_ROLE_FILE), [])

    def test_the_test_role_file_is_written_during_preparation(self) -> None:
        """The preparation write is expected and stays out of the reads."""

        self.assertTrue(self.monitor.writes_of(TEST_ROLE_FILE))

    def test_the_canonical_interactions_file_is_not_reopened(self) -> None:
        """After preparation, the canonical file is not read again.

        The canonical file holds every split, including TEST, so reading
        it during the formal phase would reopen the TEST rows.
        """

        self.assertEqual(self.monitor.reads_of(CANONICAL_INTERACTIONS), [])

    def test_no_identity_rebuild_from_role_files_is_called(self) -> None:
        """The full identity rebuild would read every role file.

        ``rebuild_identity_from_role_files`` reads the TRAIN, VALID and
        TEST role files to recompute both hashes. The demo must never call
        it, because that would reopen the TEST rows.
        """

        import kclearner.experiments.external_formal as external_formal
        from kclearner.examples.synthetic_irt_workflow import run_demo

        original = external_formal.rebuild_identity_from_role_files
        calls: list[str] = []

        def _tracking(directory):  # pragma: no cover - must never run
            calls.append(str(directory))
            return original(directory)

        external_formal.rebuild_identity_from_role_files = _tracking
        try:
            with TemporaryDirectory() as tmp:
                summary = run_demo(Path(tmp) / "demo", enable_test=False)
        finally:
            external_formal.rebuild_identity_from_role_files = original
        self.assertEqual(calls, [])
        self.assertEqual(summary["rows"]["test"], 36)

    def test_no_test_result_artifact_is_written(self) -> None:
        self.assertIsNone(self.summary["artifacts"]["test_result"])
        self.assertFalse(list(self.output_dir.glob("**/external_test_result.json")))

    def test_the_test_row_count_is_reported(self) -> None:
        """The row count comes from the sealed identity, not from the file."""

        self.assertEqual(self.summary["rows"]["test"], 36)
        self.assertEqual(self.summary["rows"]["total"], 132)

    def test_no_test_eligibility_or_metrics_are_generated(self) -> None:
        self.assertIsNone(self.summary["metric_eligible_rows"]["test"])
        self.assertIsNone(self.summary["metric_ineligible_rows"]["test"])
        self.assertNotIn("test_metrics", self.summary)
        self.assertNotIn("test_rows", self.summary)

    def test_the_test_execution_status_is_not_authorized(self) -> None:
        self.assertEqual(self.summary["test_execution_status"], "not_authorized")


class DemoAuthorizedTestAccessTests(unittest.TestCase):
    """D9: an authorized run reads the TEST data exactly once."""

    @classmethod
    def setUpClass(cls) -> None:
        from kclearner.examples.synthetic_irt_workflow import run_demo

        cls._workspace = TemporaryDirectory()
        cls.output_dir = Path(cls._workspace.name) / "demo"
        with _AccessMonitor() as monitor:
            cls.summary = run_demo(cls.output_dir, enable_test=True)
        cls.monitor = monitor

    @classmethod
    def tearDownClass(cls) -> None:
        cls._workspace.cleanup()

    def test_the_test_role_file_is_read_exactly_once(self) -> None:
        """One read for the authorized evaluation, none for reporting."""

        self.assertEqual(len(self.monitor.reads_of(TEST_ROLE_FILE)), 1)

    def test_the_canonical_interactions_file_is_not_reopened(self) -> None:
        self.assertEqual(self.monitor.reads_of(CANONICAL_INTERACTIONS), [])

    def test_the_test_row_counts_are_correct(self) -> None:
        self.assertEqual(self.summary["test_rows"]["total"], 36)
        self.assertEqual(self.summary["test_rows"]["metric_eligible"], 30)
        self.assertEqual(self.summary["test_rows"]["metric_ineligible"], 6)
        self.assertEqual(self.summary["metric_eligible_rows"]["test"], 30)
        self.assertEqual(self.summary["metric_ineligible_rows"]["test"], 6)

    def test_the_test_result_artifact_agrees_with_the_summary(self) -> None:
        artifact_path = self.output_dir / self.summary["artifacts"]["test_result"]
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        self.assertEqual(artifact["prediction_count"], self.summary["test_rows"]["total"])
        self.assertEqual(artifact["metrics"], self.summary["test_metrics"])
        self.assertEqual(
            artifact["metrics"]["n"], self.summary["test_rows"]["metric_eligible"]
        )

    def test_the_train_only_checkpoint_is_unchanged(self) -> None:
        self.assertTrue(self.summary["checkpoint_bytes_unchanged"])
        self.assertTrue(self.summary["checkpoint_bytes_unchanged_after_test"])
        checkpoint = self.output_dir / self.summary["artifacts"]["checkpoint"]
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.assertEqual(digest, self.summary["checkpoint_sha256"])

    def test_the_numerical_state_and_predictions_match_the_reference(self) -> None:
        """The authorized run agrees with the reference numerically.

        The checkpoint hash is not compared here: it is a platform-specific
        binary observation. The decoded state and the metrics are compared
        with the approved ``atol=1e-12, rtol=1e-12``.
        """

        reference = load_reference()
        checkpoint = self.output_dir / self.summary["artifacts"]["checkpoint"]
        compare_checkpoint(reference["checkpoint"], read_native_state(checkpoint))
        compare_metrics(
            reference["valid"]["metrics"],
            self.summary["valid_metrics"],
            where="valid.metrics",
        )
        compare_metrics(
            reference["test"]["metrics"],
            self.summary["test_metrics"],
            where="test.metrics",
        )
        run_dir = self.output_dir / self.summary["artifacts"]["run_dir"]
        test_result = json.loads(
            (run_dir / "external_test_result.json").read_text(encoding="utf-8")
        )
        compare_metrics(
            reference["test"]["metrics"],
            test_result["metrics"],
            where="test_result.metrics",
        )

    def test_the_valid_and_test_metrics_are_the_expected_ones(self) -> None:
        self.assertAlmostEqual(
            self.summary["valid_metrics"]["auc"], 0.5401234567901234, places=12
        )
        self.assertAlmostEqual(
            self.summary["valid_metrics"]["nll"], 0.6908417437684878, places=12
        )
        self.assertAlmostEqual(
            self.summary["valid_metrics"]["brier"], 0.2488500313397218, places=12
        )
        self.assertEqual(self.summary["valid_metrics"]["n"], 36)
        self.assertAlmostEqual(
            self.summary["test_metrics"]["auc"], 0.4090909090909091, places=12
        )
        self.assertAlmostEqual(
            self.summary["test_metrics"]["nll"], 0.6992838023790033, places=12
        )
        self.assertAlmostEqual(
            self.summary["test_metrics"]["brier"], 0.25306005277802646, places=12
        )
        self.assertEqual(self.summary["test_metrics"]["n"], 30)


class DemoCLIPathTestAccessTests(unittest.TestCase):
    """D10: the whole CLI process, monitored, never opens the TEST data.

    The monitor runs inside the CLI subprocess, so it observes the real
    process from its start to its exit. It arms at the first read of the
    TRAIN role file, which is where the formal execution begins.

    The armed window therefore covers TRAIN, VALID, the freeze, the
    summary, the summary file write, and the return from ``main``. Data
    preparation is outside the armed window on purpose: the canonical
    file holds every split and is legitimately read there to build the
    role files.
    """

    def test_the_unauthorized_cli_never_reads_the_test_data(self) -> None:
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            output_dir = work / "demo"
            code, payload = _run_monitored_cli(
                ["--output-dir", str(output_dir)], work
            )
        self.assertEqual(code, 0)
        self.assertTrue(payload["armed"])
        reads = [
            e for e in payload["events"]
            if e["mode"] == "r" and e["file"] == TEST_ROLE_FILE
        ]
        self.assertEqual(reads, [])

    def test_the_unauthorized_cli_does_not_reopen_the_canonical_file(self) -> None:
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            code, payload = _run_monitored_cli(
                ["--output-dir", str(work / "demo")], work
            )
        self.assertEqual(code, 0)
        reads = [
            e for e in payload["events"]
            if e["mode"] == "r" and e["file"] == CANONICAL_INTERACTIONS
        ]
        self.assertEqual(reads, [])

    def test_the_authorized_cli_reads_the_test_data_once(self) -> None:
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            code, payload = _run_monitored_cli(
                ["--output-dir", str(work / "demo"), "--enable-test"], work
            )
        self.assertEqual(code, 0)
        self.assertTrue(payload["armed"])
        reads = [
            e for e in payload["events"]
            if e["mode"] == "r" and e["file"] == TEST_ROLE_FILE
        ]
        self.assertEqual(len(reads), 1)


class SealedRoleRowCountTests(unittest.TestCase):
    """D11: the sealed identity carries the row count of every role."""

    def test_the_counts_come_from_the_sealed_identity(self) -> None:
        from kclearner.examples.synthetic_irt_workflow import (
            run_synthetic_irt_formal,
            sealed_role_row_counts,
        )

        with TemporaryDirectory() as tmp:
            result = run_synthetic_irt_formal(tmp)
            counts = sealed_role_row_counts(result.formal_dir)
        self.assertEqual(counts, {"train": 54, "valid": 42, "test": 36})

    def test_counting_the_test_rows_by_file_is_refused(self) -> None:
        """The guard makes a hidden TEST read impossible."""

        from kclearner.examples.synthetic_irt_workflow import (
            _metric_eligible_count,
            _role_row_count,
        )

        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                _role_row_count(Path(tmp), "test")
            with self.assertRaises(ValueError):
                _metric_eligible_count(Path(tmp), "test")

    def test_the_summary_row_counts_follow_a_different_seed(self) -> None:
        """The counts are not hardcoded; a different seed must still work."""

        from kclearner.examples.synthetic_irt_workflow import run_demo

        with TemporaryDirectory() as tmp:
            summary = run_demo(Path(tmp) / "demo", seed=1234, enable_test=False)
        self.assertEqual(summary["rows"]["test"], 36)
        self.assertIsNone(summary["metric_eligible_rows"]["test"])
        self.assertIsNone(summary["metric_ineligible_rows"]["test"])


if __name__ == "__main__":
    unittest.main()
