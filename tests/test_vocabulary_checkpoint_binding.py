"""Vocabulary, checkpoint, and restored-configuration binding.

WP3.2 covers three relations that must each hold on their own:

A. the initial dataset vocabulary and the adapter config;
B. the adapter config and the formal run identity;
C. the saved checkpoint semantics and the restored adapter config.

Relation A is enforced by the formal workflow before TRAIN starts. The
formal directory carries the ordered vocabulary in three files, and the
framework compares it against the config of an adapter that declares an
ordered vocabulary mapping. Relation C is enforced after every restore,
by comparing the hyperparameters the restored model actually runs with
against the effective configuration.

Every case uses synthetic data in a temporary directory. No real data, no
historical checkpoint, and no real experiment is read.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kclearner.data.canonical_dataset import load_canonical_vocabulary
from kclearner.examples.irt_streaming_adapter import (
    OOV_STATE_SEMANTICS_ID,
    IRTAdapterError,
    IRTStreamingAdapter,
)
from kclearner.examples.synthetic_irt_workflow import (
    ADAPTER_SPEC,
    PHASE_STATE_SEMANTICS_ID,
    build_adapter_config,
    run_synthetic_irt_formal,
)
from kclearner.experiments.adapter_contract import (
    AdapterContractError,
    check_restored_configuration,
    load_adapter,
)
from kclearner.experiments.external_formal import (
    ExternalFormalError,
    FileRead,
    run_external_formal,
)
from kclearner.models.irt import IRTModel


_WORKSPACES: list[TemporaryDirectory] = []


def _formal_run() -> object:
    """Run the synthetic formal TRAIN / VALID workflow once.

    The workspace is kept alive for the lifetime of the test process, so
    the returned result keeps referring to real files.
    """

    workspace = TemporaryDirectory()
    _WORKSPACES.append(workspace)
    return run_synthetic_irt_formal(workspace.name)


class VocabularyBindingTests(unittest.TestCase):
    """A: the dataset vocabulary is bound to the adapter config."""

    def setUp(self) -> None:
        self.result = _formal_run()
        self.config = build_adapter_config(self.result.canonical_dir)

    def _run_with(self, config) -> None:
        with TemporaryDirectory() as tmp:
            run_external_formal(
                self.result.formal_dir,
                ADAPTER_SPEC,
                config,
                phase_state_semantics_id=PHASE_STATE_SEMANTICS_ID,
                runs_dir=Path(tmp),
            )

    def test_the_correct_vocabulary_is_accepted(self) -> None:
        self._run_with(dict(self.config))

    def test_a_permuted_learner_vocabulary_is_rejected(self) -> None:
        config = dict(self.config)
        config["learner_ids"] = list(reversed(config["learner_ids"]))
        with self.assertRaises(ExternalFormalError) as ctx:
            self._run_with(config)
        self.assertIn("vocabulary", str(ctx.exception).lower())

    def test_a_permuted_item_vocabulary_is_rejected(self) -> None:
        config = dict(self.config)
        config["item_ids"] = list(reversed(config["item_ids"]))
        with self.assertRaises(ExternalFormalError) as ctx:
            self._run_with(config)
        self.assertIn("vocabulary", str(ctx.exception).lower())

    def test_a_permuted_kc_vocabulary_is_rejected(self) -> None:
        config = dict(self.config)
        config["kc_ids"] = list(reversed(config["kc_ids"]))
        with self.assertRaises(ExternalFormalError) as ctx:
            self._run_with(config)
        self.assertIn("vocabulary", str(ctx.exception).lower())

    def test_a_vocabulary_with_the_same_size_but_other_content_is_rejected(self) -> None:
        config = dict(self.config)
        config["item_ids"] = [f"OTHER{i}" for i in range(len(config["item_ids"]))]
        with self.assertRaises(ExternalFormalError) as ctx:
            self._run_with(config)
        self.assertIn("vocabulary", str(ctx.exception).lower())

    def test_a_missing_vocabulary_key_is_rejected(self) -> None:
        """A config without a vocabulary key is rejected.

        The adapter itself refuses a config without its vocabulary, and the
        framework rejects it as well. Either way the run does not start.
        """

        for key in ("learner_ids", "item_ids", "kc_ids"):
            with self.subTest(key=key):
                config = dict(self.config)
                del config[key]
                with self.assertRaises((ExternalFormalError, IRTAdapterError)):
                    self._run_with(config)

    def test_the_framework_rejects_a_missing_vocabulary_key(self) -> None:
        """The framework-level check rejects a missing vocabulary key.

        The check is applied directly, because the IRT adapter refuses
        such a config before the framework sees it.
        """

        from kclearner.experiments.external_formal import (
            _validate_vocabulary_binding,
        )

        adapter = IRTStreamingAdapter(dict(self.config))
        vocabulary = {
            "learner_ids": ("L1",),
            "item_ids": ("Q1",),
            "kc_ids": ("0",),
        }
        config = {"oov_state_semantics_id": OOV_STATE_SEMANTICS_ID}
        with self.assertRaises(ExternalFormalError) as ctx:
            _validate_vocabulary_binding(adapter, config, vocabulary)
        self.assertIn("learner_ids", str(ctx.exception))

    def test_an_illegal_vocabulary_mapping_is_rejected(self) -> None:
        config = dict(self.config)
        config["learner_ids"] = "L1L2L3"
        with self.assertRaises((ExternalFormalError, IRTAdapterError)):
            self._run_with(config)

    def test_the_framework_rejects_an_illegal_vocabulary_mapping(self) -> None:
        from kclearner.experiments.external_formal import (
            _validate_vocabulary_binding,
        )

        adapter = IRTStreamingAdapter(dict(self.config))
        vocabulary = {
            "learner_ids": ("L1",),
            "item_ids": ("Q1",),
            "kc_ids": ("0",),
        }
        config = dict(self.config)
        config["learner_ids"] = "L1L2L3"
        with self.assertRaises(ExternalFormalError) as ctx:
            _validate_vocabulary_binding(adapter, config, vocabulary)
        self.assertIn("sequence", str(ctx.exception).lower())

    def test_the_rejection_happens_before_train_starts(self) -> None:
        """A rejected vocabulary must not leave a trained run behind."""

        config = dict(self.config)
        config["learner_ids"] = list(reversed(config["learner_ids"]))
        with TemporaryDirectory() as tmp:
            runs = Path(tmp)
            with self.assertRaises(ExternalFormalError):
                run_external_formal(
                    self.result.formal_dir,
                    ADAPTER_SPEC,
                    config,
                    phase_state_semantics_id=PHASE_STATE_SEMANTICS_ID,
                    runs_dir=runs,
                )
            self.assertEqual(list(runs.glob("**/external_formal_run.json")), [])


class GenericAdapterCompatibilityTests(unittest.TestCase):
    """An adapter without IRT vocabulary is not rejected."""

    def test_an_adapter_without_a_vocabulary_config_is_not_rejected(self) -> None:
        """A plain external adapter declares no vocabulary mapping.

        The framework must not require it to name learner_ids, item_ids,
        or kc_ids.
        """

        from kclearner.experiments.external_formal import (
            _validate_vocabulary_binding,
        )

        class _PlainAdapter:
            vocabulary_binding = None

        _validate_vocabulary_binding(
            _PlainAdapter(),
            {"oov_state_semantics_id": "retain_and_score_v1"},
            {"learner_ids": ("L1",), "item_ids": ("Q1",), "kc_ids": ("0",)},
        )

    def test_the_toy_adapters_run_through_the_formal_workflow(self) -> None:
        from test_external_execution import EXAMPLES, _enable_example_import

        _enable_example_import()
        from kclearner.experiments.external_formal import (
            write_external_freeze,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            formal = _formal_tree(root)
            run = run_external_formal(
                formal,
                "toy_streaming_adapter:ToyStreamingAdapter",
                {"oov_state_semantics_id": "retain_and_score_v1"},
                phase_state_semantics_id="independent_test_state_v1",
                runs_dir=root / "runs",
            )
            write_external_freeze(run, formal)
        self.assertTrue(EXAMPLES.is_dir())


class RestoredConfigurationTests(unittest.TestCase):
    """C: the checkpoint and the effective configuration agree."""

    def setUp(self) -> None:
        self.result = _formal_run()
        self.config = build_adapter_config(self.result.canonical_dir)

    def test_the_restored_hyperparameters_match_the_config(self) -> None:
        adapter = IRTStreamingAdapter(dict(self.config))
        adapter.load_state(self.result.checkpoint_path)
        effective = check_restored_configuration(adapter, dict(self.config))
        self.assertIsNotNone(effective)
        self.assertEqual(effective["theta_lr"], self.config["theta_lr"])
        self.assertEqual(effective["b_lr"], self.config["b_lr"])
        self.assertEqual(effective["learn_b"], self.config["learn_b"])

    def test_a_checkpoint_with_a_different_theta_lr_is_rejected(self) -> None:
        config = dict(self.config)
        config["theta_lr"] = 0.5
        adapter = IRTStreamingAdapter(dict(config))
        adapter.load_state(self.result.checkpoint_path)
        with self.assertRaises(AdapterContractError) as ctx:
            check_restored_configuration(adapter, config)
        self.assertIn("theta_lr", str(ctx.exception))

    def test_a_checkpoint_with_a_different_b_lr_is_rejected(self) -> None:
        config = dict(self.config)
        config["b_lr"] = 0.5
        adapter = IRTStreamingAdapter(dict(config))
        adapter.load_state(self.result.checkpoint_path)
        with self.assertRaises(AdapterContractError) as ctx:
            check_restored_configuration(adapter, config)
        self.assertIn("b_lr", str(ctx.exception))

    def test_a_checkpoint_with_a_different_learn_b_is_rejected(self) -> None:
        config = dict(self.config)
        config["learn_b"] = not config["learn_b"]
        adapter = IRTStreamingAdapter(dict(config))
        adapter.load_state(self.result.checkpoint_path)
        with self.assertRaises(AdapterContractError) as ctx:
            check_restored_configuration(adapter, config)
        self.assertIn("learn_b", str(ctx.exception))

    def test_a_checkpoint_with_a_different_l2_is_rejected(self) -> None:
        for key in ("theta_l2", "b_l2"):
            with self.subTest(key=key):
                config = dict(self.config)
                config[key] = 0.5
                adapter = IRTStreamingAdapter(dict(config))
                adapter.load_state(self.result.checkpoint_path)
                with self.assertRaises(AdapterContractError) as ctx:
                    check_restored_configuration(adapter, config)
                self.assertIn(key, str(ctx.exception))

    def test_the_formal_workflow_rejects_a_mismatching_config(self) -> None:
        """A config that differs from the freeze is rejected.

        The config hash covers the hyperparameters, so a changed
        ``theta_lr`` is already caught by the recipe identity check. The
        restored-configuration check is the second layer, for a checkpoint
        that carries different hyperparameters under an unchanged config.
        """

        from kclearner.experiments.external_formal import (
            authorize_external_test,
            write_external_freeze,
        )

        workspace = TemporaryDirectory()
        _WORKSPACES.append(workspace)
        root = Path(workspace.name)
        run = run_external_formal(
            self.result.formal_dir,
            ADAPTER_SPEC,
            dict(self.config),
            phase_state_semantics_id=PHASE_STATE_SEMANTICS_ID,
            runs_dir=root / "runs",
        )
        write_external_freeze(run, self.result.formal_dir)
        wrong = dict(self.config)
        wrong["theta_lr"] = 0.5
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_external_test(
                run.run_dir / "external_freeze_manifest.json",
                self.result.formal_dir,
                ADAPTER_SPEC,
                wrong,
                enable_test=True,
            )
        self.assertIn("recipe identity", str(ctx.exception).lower())

    def test_a_foreign_checkpoint_is_rejected_by_the_restore_check(self) -> None:
        """A checkpoint with different hyperparameters is refused.

        The checkpoint was written by a model that ran with a different
        learning rate. The config is unchanged, so the config hash cannot
        detect this. The restored-configuration check does.
        """

        from kclearner.experiments.external_formal import _restore_family_state

        foreign_config = dict(self.config)
        foreign_config["theta_lr"] = 0.5
        with TemporaryDirectory() as tmp:
            foreign = Path(tmp) / "foreign"
            writer = IRTStreamingAdapter(dict(foreign_config))
            writer.save_state(foreign)
            adapter = IRTStreamingAdapter(dict(self.config))
            with self.assertRaises(ExternalFormalError) as ctx:
                _restore_family_state(adapter, foreign, dict(self.config))
        self.assertIn("configuration", str(ctx.exception).lower())

    def test_a_legal_roundtrip_keeps_the_model_behaviour(self) -> None:
        adapter = IRTStreamingAdapter(dict(self.config))
        adapter.load_state(self.result.checkpoint_path)
        effective = check_restored_configuration(adapter, dict(self.config))
        reference = IRTModel(
            len(self.config["learner_ids"]),
            len(self.config["item_ids"]),
            len(self.config["kc_ids"]),
        )
        self.assertEqual(effective["theta_lr"], reference._core.theta_lr)
        self.assertEqual(effective["b_lr"], reference._core.b_lr)
        self.assertEqual(effective["learn_b"], reference._core.learn_b)

    def test_the_native_restore_still_overwrites_the_configured_value(self) -> None:
        """The native restore semantics are unchanged.

        The framework rejects the mismatch. It does not change what the
        native restore does.
        """

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "oov_state_semantics_id": OOV_STATE_SEMANTICS_ID,
                "learner_ids": ["L1"],
                "item_ids": ["Q1"],
                "kc_ids": ["0"],
                "theta_lr": 0.05,
            }
            saved = IRTStreamingAdapter(dict(config))
            saved.save_state(root / "state")
            loaded = IRTStreamingAdapter({**config, "theta_lr": 0.5})
            loaded.load_state(root / "state")
        self.assertEqual(loaded.hyperparameters["theta_lr"], 0.05)


class ConfigConstructionReadTests(unittest.TestCase):
    """Task D: building the config does not read the interaction rows."""

    def test_building_the_config_does_not_open_the_interaction_file(self) -> None:
        import builtins

        result = _formal_run()
        opened: list[str] = []
        real_open = builtins.open

        def _recording_open(file, *args, **kwargs):
            opened.append(str(file))
            return real_open(file, *args, **kwargs)

        builtins.open = _recording_open
        try:
            config = build_adapter_config(result.canonical_dir)
        finally:
            builtins.open = real_open
        self.assertEqual(
            [name for name in opened if name.endswith("interactions.jsonl")],
            [],
            opened,
        )
        self.assertTrue(config["learner_ids"])

    def test_the_vocabulary_reader_matches_the_full_loader(self) -> None:
        from kclearner.data.canonical_dataset import load_canonical_dataset

        result = _formal_run()
        vocabulary = load_canonical_vocabulary(result.canonical_dir)
        dataset = load_canonical_dataset(result.canonical_dir)
        self.assertEqual(vocabulary["learner_ids"], dataset.learner_ids)
        self.assertEqual(vocabulary["item_ids"], dataset.item_ids)
        self.assertEqual(vocabulary["kc_ids"], dataset.kc_ids)

    def test_the_config_built_without_the_read_is_the_same_config(self) -> None:
        result = _formal_run()
        from kclearner.experiments.adapter_contract import config_hash

        self.assertEqual(
            config_hash(build_adapter_config(result.canonical_dir)),
            result.config_hash,
        )


def _formal_tree(root: Path) -> Path:
    """Build a small formal directory for the toy adapter."""

    from test_external_formal import _formal_tree as _build

    return _build(root)


if __name__ == "__main__":
    unittest.main()
