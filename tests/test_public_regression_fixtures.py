"""Public regression fixtures: compare the current production path with fixed expected outputs.

This module is the public test entry point of the WP3.6 regression
validation. It loads the **committed** expected values from
``tests/fixtures/regression`` and compares them with the result of the
**current** production execution path.

It never regenerates the expected values. The regeneration utility is
``tools/regenerate_regression_fixtures.py``, which is a separate program
that is never imported here.

The fixtures are fully synthetic. They contain no real dataset, no real
checkpoint, no private project path, and no author absolute path. The
test runs with no network access and needs no dependency installation
beyond the declared public dependency set.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import unittest
from pathlib import Path

from optional_dependencies import TORCH_AVAILABLE

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
FIXTURE_DIR = TESTS_DIR / "fixtures" / "regression"

# The runtime module is a test-local helper, not a package module.
_RUNTIME_PATH = TESTS_DIR / "regression_fixture_runtime.py"


def _load_runtime():
    spec = importlib.util.spec_from_file_location(
        "regression_fixture_runtime", _RUNTIME_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["regression_fixture_runtime"] = module
    spec.loader.exec_module(module)
    return module


rt = _load_runtime()


#: The fixture files that this module covers.
FIXTURE_NAMES = (
    "ar_kt_assistments_compatible_skill_mean.json",
    "ar_kt_ednet_compatible_ednet_token.json",
    "corrected_oov_mixed_bundle_known_index_0.json",
    "corrected_oov_neutral_difficulty_ar_kt.json",
    "corrected_oov_neutral_difficulty_irt.json",
    "dkt_q_synthetic_trace.json",
    "dkt_qc_synthetic_trace.json",
    "dkvmn_q_synthetic_trace.json",
    "dkvmn_qc_synthetic_trace.json",
    "historical_oov_aliasing_behavior_irt_ar_kt.json",
    "irt_checkpoint_continuation.json",
    "irt_ednet_compatible_streaming.json",
)

#: The fixtures whose execution builds a neural (torch) model. The other
#: fixtures run on the core dependencies and are always executed.
NEURAL_FIXTURES = frozenset(
    {
        "dkt_q_synthetic_trace.json",
        "dkt_qc_synthetic_trace.json",
        "dkvmn_q_synthetic_trace.json",
        "dkvmn_qc_synthetic_trace.json",
    }
)

#: The provenance classes this project recognises.
PROVENANCE_CLASSES = (
    "historical_private_reference",
    "public_release_reference",
    "independent_mathematical_oracle",
    "current_implementation_snapshot",
)


def _load(name: str) -> dict:
    with (FIXTURE_DIR / name).open("r", encoding="utf-8") as handle:
        return json.load(handle)


class PublicRegressionFixtureTests(unittest.TestCase):
    """A1: every committed fixture is reproduced by the current path."""

    def test_a1_every_expected_fixture_file_exists(self) -> None:
        present = set(rt.list_fixtures())
        for name in FIXTURE_NAMES:
            self.assertIn(name, present)

    def test_a1_every_fixture_reproduces_its_expected_values(self) -> None:
        for name in FIXTURE_NAMES:
            with self.subTest(fixture=name):
                if name in NEURAL_FIXTURES and not TORCH_AVAILABLE:
                    self.skipTest(
                        "requires the optional neural extra: torch is not installed"
                    )
                spec = _load(name)
                observed = rt.execute_fixture(spec)
                stats = rt.compare(
                    spec["expected"],
                    observed,
                    float(spec["comparison"]["prediction_atol"]),
                    float(spec["comparison"]["prediction_rtol"]),
                )
                self.assertEqual(
                    stats["mismatches"],
                    [],
                    msg=(
                        f"{name} does not reproduce its expected values; "
                        f"first mismatch: {stats['mismatches'][:3]}"
                    ),
                )
                self.assertGreater(stats["comparisons"], 0)


class PublicRegressionProvenanceTests(unittest.TestCase):
    """A2: every fixture records where its expected values came from."""

    def test_a2_every_fixture_records_a_known_provenance_class(self) -> None:
        for name in FIXTURE_NAMES:
            with self.subTest(fixture=name):
                spec = _load(name)
                self.assertIn(spec["provenance"]["class"], PROVENANCE_CLASSES)

    def test_a2_no_fixture_claims_private_historical_parity(self) -> None:
        """Class A is not available in this work package.

        The private historical implementation was not accessed in this
        work package, so no fixture may carry the
        ``historical_private_reference`` label.
        """

        for name in FIXTURE_NAMES:
            with self.subTest(fixture=name):
                spec = _load(name)
                self.assertNotEqual(
                    spec["provenance"]["class"],
                    "historical_private_reference",
                )

    def test_a2_the_oracle_fixtures_name_their_oracle_and_specification(self) -> None:
        for name in FIXTURE_NAMES:
            spec = _load(name)
            if spec["provenance"]["class"] != "independent_mathematical_oracle":
                continue
            with self.subTest(fixture=name):
                self.assertIn(
                    "oracle_module", spec["provenance"]
                )
                self.assertIn(
                    "mathematical_specification", spec["provenance"]
                )
                self.assertTrue(spec["provenance"]["independent_of_production"])

    def test_a2_the_release_fixtures_name_the_release_and_the_commit(self) -> None:
        for name in FIXTURE_NAMES:
            spec = _load(name)
            if spec["provenance"]["class"] != "public_release_reference":
                continue
            with self.subTest(fixture=name):
                self.assertEqual(
                    spec["provenance"].get("reference_release"), "v0.2.0"
                )
                self.assertEqual(
                    spec["provenance"].get("reference_commit"),
                    "1a02bbb9b0d5775c230d087b51fcde2f82938378",
                )

    def test_a2_the_expected_block_digest_matches_the_recorded_digest(self) -> None:
        import hashlib

        for name in FIXTURE_NAMES:
            spec = _load(name)
            recorded = spec["provenance"].get(
                "fixture_content_sha256_of_expected_block"
            )
            if not recorded:
                continue
            with self.subTest(fixture=name):
                digest = hashlib.sha256(
                    json.dumps(
                        spec["expected"], sort_keys=True, ensure_ascii=False
                    ).encode("utf-8")
                ).hexdigest()
                self.assertEqual(digest, recorded)

    def test_a2_no_fixture_contains_an_absolute_machine_path(self) -> None:
        """The public fixtures must not carry an author absolute path."""

        import re

        drive_letter = re.compile(r"[A-Za-z]:[\\/]{1,2}[A-Za-z0-9_]")
        for name in FIXTURE_NAMES:
            with self.subTest(fixture=name):
                text = (FIXTURE_DIR / name).read_text(encoding="utf-8")
                self.assertIsNone(
                    drive_letter.search(text),
                    msg=f"{name} contains an absolute machine path",
                )
                self.assertNotIn("project_c", text)
                self.assertNotIn("Users\\", text)

    def test_a2_no_fixture_contains_a_real_identifier(self) -> None:
        """Every learner, item, and KC id in the fixtures is fictional."""

        allowed_prefixes = ("syn-", "assist17-syn")
        for name in FIXTURE_NAMES:
            spec = _load(name)
            with self.subTest(fixture=name):
                for row in spec["execution"].get("rows", []):
                    interaction_id = str(row.get("interaction_id", ""))
                    self.assertTrue(
                        interaction_id.startswith(allowed_prefixes),
                        msg=f"unexpected interaction id {interaction_id!r}",
                    )
                vocabulary = spec["execution"].get("vocabulary")
                if vocabulary:
                    for group in (
                        "students_sorted",
                        "problems_sorted",
                        "skills_sorted",
                    ):
                        for value in vocabulary[group]:
                            self.assertTrue(
                                value.startswith(("10", "2", "3", "4", "1001", "1002", "kc_")),
                                msg=f"unexpected vocabulary id {value!r}",
                            )


class PublicRegressionSensitivityTests(unittest.TestCase):
    """A3: the fixtures actually detect representative regressions.

    Every case below uses a **local wrong candidate** or a temporary copy
    of the fixture. No production source file is modified, and no
    committed fixture file is modified.
    """

    def _perturbed(self, name: str, mutate) -> dict:
        spec = copy.deepcopy(_load(name))
        mutate(spec)
        return spec

    def test_a3_a_changed_prediction_value_is_detected(self) -> None:
        name = "irt_ednet_compatible_streaming.json"
        spec = self._perturbed(
            name,
            lambda s: s["expected"]["rows"][0].__setitem__(
                "probability", s["expected"]["rows"][0]["probability"] + 1e-6
            ),
        )
        observed = rt.execute_fixture(spec)
        stats = rt.compare(
            spec["expected"],
            observed,
            float(spec["comparison"]["prediction_atol"]),
            float(spec["comparison"]["prediction_rtol"]),
        )
        self.assertTrue(stats["mismatches"])
        self.assertGreater(stats["max_abs_error"], 1e-6)

    def test_a3_a_changed_bundle_order_is_detected(self) -> None:
        """Swapping two rows inside one bundle changes the committed state.

        The item difficulty of a repeated item follows the last-write-wins
        rule, so the row order inside one bundle is semantically relevant.
        """

        name = "irt_ednet_compatible_streaming.json"
        spec = self._perturbed(
            name,
            lambda s: s["execution"]["rows"].__setitem__(
                slice(2, 4), list(reversed(s["execution"]["rows"][2:4]))
            ),
        )
        observed = rt.execute_fixture(spec)
        stats = rt.compare(
            _load(name)["expected"],
            observed,
            1e-12,
            1e-12,
        )
        self.assertTrue(stats["mismatches"])

    def test_a3_a_changed_kc_multiplicity_is_detected(self) -> None:
        """Deduplicating the repeated KC id changes the AR-KT residual."""

        name = "ar_kt_ednet_compatible_ednet_token.json"
        spec = self._perturbed(
            name,
            lambda s: s["execution"]["rows"][6].__setitem__(
                "tag_idxs", [0]
            ),
        )
        observed = rt.execute_fixture(spec)
        stats = rt.compare(
            _load(name)["expected"],
            observed,
            1e-12,
            1e-12,
        )
        self.assertTrue(stats["mismatches"])

    def test_a3_a_changed_state_continuation_is_detected(self) -> None:
        """A checkpoint continuation that drops the prefix is detected."""

        name = "irt_checkpoint_continuation.json"
        spec = self._perturbed(
            name,
            lambda s: s["execution"].__setitem__("prefix_row_count", 0),
        )
        observed = rt.execute_fixture(spec)
        stats = rt.compare(
            _load(name)["expected"],
            observed,
            1e-12,
            1e-12,
        )
        self.assertTrue(stats["mismatches"])

    def test_a3_a_changed_historical_oov_behaviour_is_detected(self) -> None:
        """The preserved historical aliasing is observable by the fixture.

        The candidate here is the CORRECTED neutral semantics: the OOV row
        reads a neutral difficulty of 0 instead of the aliased difficulty
        of the first real item. The fixture must detect that difference.
        """

        name = "historical_oov_aliasing_behavior_irt_ar_kt.json"
        spec = self._perturbed(
            name,
            lambda s: s["initial_state"].__setitem__("b", [0.0, 0.0, 0.0]),
        )
        observed = rt.execute_fixture(spec)
        stats = rt.compare(
            _load(name)["expected"],
            observed,
            1e-12,
            1e-12,
        )
        self.assertTrue(stats["mismatches"])
        self.assertGreater(stats["max_abs_error"], 1e-3)

    @unittest.skipUnless(
        TORCH_AVAILABLE,
        "requires the optional neural extra: torch is not installed",
    )
    def test_a3_a_changed_neural_prediction_is_detected(self) -> None:
        name = "dkt_q_synthetic_trace.json"
        spec = self._perturbed(
            name,
            lambda s: s["expected"]["rows"][0].__setitem__(
                "probability", s["expected"]["rows"][0]["probability"] + 1e-4
            ),
        )
        observed = rt.execute_fixture(spec)
        stats = rt.compare(
            spec["expected"],
            observed,
            float(spec["comparison"]["prediction_atol"]),
            float(spec["comparison"]["prediction_rtol"]),
        )
        self.assertTrue(stats["mismatches"])

    @unittest.skipUnless(
        TORCH_AVAILABLE,
        "requires the optional neural extra: torch is not installed",
    )
    def test_a3_a_changed_neural_weight_construction_is_detected(self) -> None:
        """A different weight seed changes the neural prediction."""

        name = "dkvmn_q_synthetic_trace.json"
        spec = self._perturbed(
            name, lambda s: s["weights"].__setitem__("seed", 7)
        )
        observed = rt.execute_fixture(spec)
        stats = rt.compare(
            _load(name)["expected"],
            observed,
            float(spec["comparison"]["prediction_atol"]),
            float(spec["comparison"]["prediction_rtol"]),
        )
        self.assertTrue(stats["mismatches"])

    def test_a3_the_corrected_oov_fixture_detects_the_historical_aliasing(self) -> None:
        """The corrected fixture must reject the historical aliasing.

        The candidate is the historical convention: the problem-OOV row
        reads the difficulty of the real item at dense index 0. The
        corrected fixture has to detect that difference.
        """

        name = "corrected_oov_neutral_difficulty_irt.json"
        spec = self._perturbed(
            name,
            lambda s: s["execution"].__setitem__(
                "problem_oov_semantics_id",
                "legacy_problem_oov_sentinel_aliasing_v1",
            ),
        )
        observed = rt.execute_fixture(spec)
        stats = rt.compare(
            _load(name)["expected"],
            observed,
            1e-12,
            1e-12,
        )
        self.assertTrue(stats["mismatches"])
        self.assertGreater(stats["max_abs_error"], 1e-3)

    def test_a3_the_corrected_mixed_bundle_fixture_detects_an_oov_item_write(self) -> None:
        """The mixed-bundle fixture must reject a problem-OOV item write.

        The candidate is a convention in which the problem-OOV row writes
        the real item difficulty at dense index 0. The known item at the
        same dense index must keep its own update.
        """

        name = "corrected_oov_mixed_bundle_known_index_0.json"
        spec = self._perturbed(
            name,
            lambda s: s["initial_state"].__setitem__("b", [0.0, 0.25]),
        )
        observed = rt.execute_fixture(spec)
        stats = rt.compare(
            _load(name)["expected"],
            observed,
            1e-12,
            1e-12,
        )
        self.assertTrue(stats["mismatches"])


class PublicRegressionManifestTests(unittest.TestCase):
    """A5: the manifest is an accurate index over the committed fixtures."""

    def test_a5_the_manifest_lists_every_fixture_and_nothing_else(self) -> None:
        manifest = json.loads(
            (FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8")
        )
        listed = sorted(entry["file"] for entry in manifest["fixtures"])
        self.assertEqual(listed, sorted(FIXTURE_NAMES))
        self.assertEqual(manifest["fixture_count"], len(FIXTURE_NAMES))

    def test_a5_the_manifest_matches_the_fixture_files(self) -> None:
        import hashlib

        manifest = json.loads(
            (FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8")
        )
        for entry in manifest["fixtures"]:
            with self.subTest(fixture=entry["file"]):
                spec = _load(entry["file"])
                self.assertEqual(spec["fixture_id"], entry["fixture_id"])
                self.assertEqual(
                    spec["provenance"]["class"], entry["provenance_class"]
                )
                digest = hashlib.sha256(
                    (FIXTURE_DIR / entry["file"]).read_bytes()
                ).hexdigest()
                self.assertEqual(digest, entry["file_sha256"])

    def test_a5_the_manifest_counts_match_the_fixture_list(self) -> None:
        manifest = json.loads(
            (FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8")
        )
        counts = manifest["counts_by_provenance_class"]
        self.assertEqual(sum(counts.values()), len(FIXTURE_NAMES))
        for entry in manifest["fixtures"]:
            self.assertEqual(
                counts[entry["provenance_class"]],
                sum(
                    1
                    for other in manifest["fixtures"]
                    if other["provenance_class"]
                    == entry["provenance_class"]
                ),
            )

    def test_a5_the_manifest_carries_no_machine_path(self) -> None:
        import re

        text = (FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8")
        drive_letter = re.compile(r"[A-Za-z]:[\\/]{1,2}[A-Za-z0-9_]")
        self.assertIsNone(drive_letter.search(text))
        self.assertNotIn("project_c", text)
        self.assertNotIn("Users\\", text)


class PublicRegressionSeparationTests(unittest.TestCase):
    """A4: the regeneration path is separated from the test path."""

    def test_a4_the_test_module_does_not_import_the_regeneration_utility(self) -> None:
        """The regeneration utility must not be an import dependency.

        The check is AST based, so naming the utility in this module does
        not make the check pass or fail by accident.
        """

        import ast

        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    imported.add(f"{module}.{alias.name}")
        for name in imported:
            self.assertNotIn(
                "regenerate_regression_fixtures",
                name,
                msg=f"the test module imports {name}",
            )

    def test_a4_the_regeneration_utility_is_not_imported_by_any_test(self) -> None:
        import ast

        for path in sorted(TESTS_DIR.glob("test_*.py")):
            with self.subTest(module=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotIn(
                                "regenerate_regression_fixtures", alias.name
                            )
                    elif isinstance(node, ast.ImportFrom):
                        module = node.module or ""
                        self.assertNotIn(
                            "regenerate_regression_fixtures", module
                        )

    def test_a4_the_regeneration_utility_refuses_the_committed_directory(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "regenerate_regression_fixtures",
            REPO_ROOT / "tools" / "regenerate_regression_fixtures.py",
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["regenerate_regression_fixtures"] = module
        spec.loader.exec_module(module)
        with self.assertRaises(SystemExit):
            module.main(
                [
                    "--source",
                    "current",
                    "--output-dir",
                    str(module.FIXTURE_DIR),
                ]
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
