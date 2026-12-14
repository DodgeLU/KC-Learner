"""Deterministic synthetic canonical dataset generator.

This module produces a small, fully synthetic canonical dataset that the
existing external formal workflow can consume. It exists to demonstrate the
TRAIN / VALID / freeze / authorized-TEST lifecycle end to end without any
real student data.

The generated data is a **synthetic demonstration**. It is not EdNet, not
ASSISTments, not a benchmark, and not a scientific result. The declaration
provenance records that fact, and no scientific identity hash is affected by
it.

Determinism
-----------
The generator uses a private :class:`random.Random` instance, so the global
random state is never read or written. The same seed and the same shape
parameters produce byte-identical output.

The seed also determines the timestamp base (``seed * 1_000_000`` ms). Two
different seeds therefore always produce different row content, and so always
produce a different ``dataset_logical_hash``. The seed is additionally
recorded in the declaration provenance, which is *not* an input to any
identity hash.

Publication
-----------
Output is published through
:func:`kclearner.data.publish.publish_prepared_directory`, the same
staging-and-rename mechanism the EdNet and ASSISTments preparation paths
use. An existing destination is never overwritten unless ``rebuild=True``.

Layout
------
The generator writes the plain canonical layout:

* ``declaration.json``
* ``interactions.jsonl``
* ``learner_ids.txt``
* ``item_ids.txt``
* ``kc_ids.txt``

:func:`kclearner.experiments.external_formal.materialize_formal_directory`
turns that into the formal role layout. The generator does not write role
files itself and does not compute any identity hash itself.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from kclearner.data.canonical_dataset import (
    CANONICAL_SCHEMA_VERSION,
    DECLARATION_NAME,
    INTERACTIONS_NAME,
    ITEM_IDS_NAME,
    KC_IDS_NAME,
    LEARNER_IDS_NAME,
    load_canonical_dataset,
)
from kclearner.data.logical_identity import (
    DATASET_IDENTITY_VERSION,
    SERIALIZATION_VERSION,
)
from kclearner.data.publish import (
    discard_staging,
    make_staging_directory,
    publish_prepared_directory,
)
from kclearner.data.schema import Interaction

__all__ = [
    "DATASET_ID",
    "DEFAULT_SEED",
    "METRIC_MASK_SEMANTICS",
    "OOV_REPRESENTATION_SEMANTICS_ID",
    "PROTOCOL_ID",
    "PREPROCESSING_VERSION",
    "BUNDLE_SEMANTICS_ID",
    "SYNTHETIC_GENERATOR_VERSION",
    "SyntheticDataset",
    "SyntheticDatasetReport",
    "build_synthetic_dataset",
    "generate_synthetic_canonical_dataset",
]

#: Identifier of the synthetic dataset. It is deliberately not an EdNet or
#: ASSISTments identifier and it is not registered in
#: ``kclearner.experiments.config.DATASET_PROTOCOL_IDS``.
DATASET_ID = "synthetic_demo_v1"

#: Protocol identifier of the synthetic dataset. It matches no frozen
#: protocol and is never loaded through ``validate_protocol``.
PROTOCOL_ID = "synthetic_demo_protocol_v1"

#: Preprocessing version of the synthetic dataset. It takes part in the
#: dataset logical identity and is therefore independent of the seed.
PREPROCESSING_VERSION = "synthetic_demo_prep_v1"

#: Bundle semantics label. The canonical contract accepts a declared label;
#: the generator emits learner-scoped bundles that never cross a split.
BUNDLE_SEMANTICS_ID = "synthetic_demo_learner_scoped_bundle_v1"

#: OOV representation label. The generator emits no out-of-vocabulary row,
#: so this only declares how such a row would be represented. It matches the
#: label used by the reference example streaming adapter.
OOV_REPRESENTATION_SEMANTICS_ID = "row_retained_in_canonical_sequence_v1"

#: Metric mask label. Metric eligibility and out-of-vocabulary
#: representation are separate concepts in the canonical contract; this
#: dataset uses only the former.
METRIC_MASK_SEMANTICS = "synthetic_demo_metric_eligibility_v1"

#: Version of this generator, recorded in the declaration provenance.
SYNTHETIC_GENERATOR_VERSION = "synthetic_demo_generator_v1"

#: Default seed.
DEFAULT_SEED = 20260226

#: Split identifiers and their workflow roles.
_SPLIT_TRAIN = "synthetic_train_v1"
_SPLIT_VALID = "synthetic_valid_v1"
_SPLIT_TEST = "synthetic_test_v1"

_SPLIT_ORDER: tuple[str, ...] = (_SPLIT_TRAIN, _SPLIT_VALID, _SPLIT_TEST)
_SPLIT_ROLES: dict[str, str] = {
    _SPLIT_TRAIN: "train",
    _SPLIT_VALID: "valid",
    _SPLIT_TEST: "test",
}

#: Bundle plan per split. Each entry is ``(row_count, kind)``.
#:
#: ``mixed`` bundles carry both response classes so that a future AUC is
#: computable on every split. ``uniform`` bundles repeat one response value
#: across the bundle, which is what a mean-gradient update needs in order to
#: move the learner parameter. ``single`` bundles hold exactly one row and
#: carry no knowledge-component id, which is the "item with no KC ids" case.
_BUNDLE_PLAN: tuple[tuple[str, tuple[tuple[int, str], ...]], ...] = (
    (_SPLIT_TRAIN, ((3, "mixed"), (3, "uniform"), (2, "uniform"), (1, "single"))),
    (_SPLIT_VALID, ((3, "mixed"), (3, "uniform"), (1, "single"))),
    (_SPLIT_TEST, ((3, "mixed"), (2, "uniform"), (1, "single"))),
)

#: Learner and item id prefixes. They are prefixed so that a synthetic id
#: can never be mistaken for an EdNet or ASSISTments identifier. Knowledge
#: component ids are plain decimal integers, because the canonical contract
#: requires that form.
_LEARNER_PREFIX = "synthetic_learner_"
_ITEM_PREFIX = "synthetic_item_"

#: Milliseconds per synthetic row.
_ROW_INTERVAL_MS = 1000

#: Timestamp base per seed. It makes two different seeds produce different
#: row content, and therefore different dataset identities.
_TIMESTAMP_BASE_MS = 1_000_000


@dataclass(frozen=True)
class SyntheticDataset:
    """One generated synthetic dataset, before it is written to disk."""

    dataset_id: str
    protocol_id: str
    preprocessing_version: str
    learner_ids: tuple[str, ...]
    item_ids: tuple[str, ...]
    kc_ids: tuple[str, ...]
    interactions: tuple[Interaction, ...]
    split_order: tuple[str, ...]
    split_roles: tuple[tuple[str, str], ...]
    seed: int

    def declaration(self) -> dict[str, object]:
        """Return the declaration payload for this dataset."""

        return {
            "dataset_id": self.dataset_id,
            "protocol_id": self.protocol_id,
            "preprocessing_version": self.preprocessing_version,
            "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
            "interaction_identity_version": SERIALIZATION_VERSION,
            "dataset_identity_version": DATASET_IDENTITY_VERSION,
            "split_order": list(self.split_order),
            "split_roles": dict(self.split_roles),
            "bundle_semantics_id": BUNDLE_SEMANTICS_ID,
            "oov_representation_semantics_id": OOV_REPRESENTATION_SEMANTICS_ID,
            "metric_mask_semantics": METRIC_MASK_SEMANTICS,
            "provenance": {
                "synthetic": True,
                "kind": "synthetic_demonstration",
                "generator": "kclearner.examples.synthetic_dataset",
                "generator_version": SYNTHETIC_GENERATOR_VERSION,
                "seed": self.seed,
                "note": (
                    "Synthetic demonstration data generated by KC-Learner. "
                    "It is not EdNet, not ASSISTments, not a benchmark, and "
                    "not a scientific result."
                ),
            },
            "source_fingerprint": {
                "kind": "synthetic_generator",
                "generator_version": SYNTHETIC_GENERATOR_VERSION,
                "seed": self.seed,
            },
        }


@dataclass(frozen=True)
class SyntheticDatasetReport:
    """Summary of one published synthetic dataset directory."""

    output_dir: Path
    reused: bool
    dataset_logical_hash: str
    dataset_contract_hash: str
    seed: int
    learner_count: int
    item_count: int
    kc_count: int
    row_counts: dict[str, int]
    bundle_count: int
    multi_row_bundle_count: int
    multi_kc_count: int
    metric_eligible_count: int
    metric_ineligible_count: int


def build_synthetic_dataset(
    *,
    seed: int = DEFAULT_SEED,
    learner_count: int = 6,
    item_count: int = 8,
    kc_count: int = 4,
) -> SyntheticDataset:
    """Build the synthetic rows in memory.

    No file is written and no identity hash is computed here. The rows are
    written by :func:`generate_synthetic_canonical_dataset` and validated by
    the existing canonical loader.

    The generator emits:

    * a single-row bundle and a multi-row bundle for every learner;
    * a uniform multi-row bundle, which repeats one response value and
      therefore produces a non-zero mean-gradient update;
    * at least one multi-knowledge-component interaction per learner;
    * one metric-ineligible row per learner and split. A masked row stays in
      the execution sequence and is excluded only from metric aggregation;
    * both response classes among the metric-eligible rows of every split;
    * unique interaction identifiers and a contiguous learner-local order;
    * learner-scoped bundle identifiers that never cross a split.
    """

    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    if learner_count < 1:
        raise ValueError(f"learner_count must be >= 1, got {learner_count}")
    if item_count < 2:
        raise ValueError(f"item_count must be >= 2, got {item_count}")
    if kc_count < 1:
        raise ValueError(f"kc_count must be >= 1, got {kc_count}")

    learner_ids = tuple(
        f"{_LEARNER_PREFIX}{index:02d}" for index in range(learner_count)
    )
    item_ids = tuple(f"{_ITEM_PREFIX}{index:02d}" for index in range(item_count))
    # The canonical contract accepts only canonical decimal integers as
    # knowledge-component identifiers. The generator therefore emits "0",
    # "1", ... and does not renumber them afterwards.
    kc_ids = tuple(str(index) for index in range(kc_count))

    generator = random.Random(seed)
    timestamp_base = seed * _TIMESTAMP_BASE_MS

    interactions: list[Interaction] = []
    for learner_id in learner_ids:
        order = 0
        row_index = 0
        for split_id, plan in _BUNDLE_PLAN:
            for bundle_index, (size, kind) in enumerate(plan):
                bundle_id = f"{learner_id}|{split_id}|{bundle_index}"
                bundle_rows = _bundle_rows(
                    generator,
                    kind=kind,
                    size=size,
                    learner_id=learner_id,
                    split_id=split_id,
                    bundle_index=bundle_index,
                    row_index=row_index,
                    order=order,
                    item_ids=item_ids,
                    kc_ids=kc_ids,
                    timestamp_base=timestamp_base,
                )
                interactions.extend(bundle_rows)
                order += size
                row_index += size

    return SyntheticDataset(
        dataset_id=DATASET_ID,
        protocol_id=PROTOCOL_ID,
        preprocessing_version=PREPROCESSING_VERSION,
        learner_ids=learner_ids,
        item_ids=item_ids,
        kc_ids=kc_ids,
        interactions=tuple(interactions),
        split_order=_SPLIT_ORDER,
        split_roles=tuple((split_id, _SPLIT_ROLES[split_id]) for split_id in _SPLIT_ORDER),
        seed=seed,
    )


def generate_synthetic_canonical_dataset(
    output_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    learner_count: int = 6,
    item_count: int = 8,
    kc_count: int = 4,
    rebuild: bool = False,
) -> SyntheticDatasetReport:
    """Generate and publish one synthetic canonical dataset directory.

    The directory is published through the shared staging-and-rename
    mechanism, so a partially written directory is never visible. An
    existing destination with a different logical identity is left
    untouched and raises :class:`PublishError` unless ``rebuild=True``.

    The written dataset is validated by the existing canonical loader
    before it is published. The reported logical and contract hashes are
    the ones that loader computes; this module does not compute them
    itself.
    """

    dataset = build_synthetic_dataset(
        seed=seed,
        learner_count=learner_count,
        item_count=item_count,
        kc_count=kc_count,
    )
    destination = Path(output_dir)
    staging = make_staging_directory(destination)
    try:
        _write_directory(staging, dataset)
        # Validate with the existing loader. It checks the declaration
        # contract, the interaction schema, the dataset validator, and it
        # computes the two identity hashes with the existing code.
        loaded = load_canonical_dataset(staging)
        logical_hash = loaded.dataset_logical_hash
        contract_hash = loaded.dataset_contract_hash

        def assess() -> str:
            if not destination.exists():
                return "missing"
            try:
                existing = load_canonical_dataset(destination)
            except Exception:
                return "incompatible"
            if existing.dataset_logical_hash == logical_hash:
                return "reuse"
            return "incompatible"

        try:
            outcome = publish_prepared_directory(
                staging,
                destination,
                assess,
                rebuild=rebuild,
            )
        except Exception:
            discard_staging(staging)
            raise
    except Exception:
        discard_staging(staging)
        raise

    return _report(
        dataset=dataset,
        output_dir=destination,
        reused=outcome == "reused",
        logical_hash=logical_hash,
        contract_hash=contract_hash,
    )


def _bundle_rows(
    generator: random.Random,
    *,
    kind: str,
    size: int,
    learner_id: str,
    split_id: str,
    bundle_index: int,
    row_index: int,
    order: int,
    item_ids: Sequence[str],
    kc_ids: Sequence[str],
    timestamp_base: int,
) -> list[Interaction]:
    """Build the rows of one bundle.

    ``mixed`` bundles carry both response classes and mark the last row as
    metric-ineligible, so the metric-eligible rows of the bundle still hold
    both classes. ``uniform`` bundles repeat one response value. ``single``
    bundles carry no knowledge-component id.
    """

    if kind == "mixed":
        values = [1, 0, generator.randrange(2)]
    elif kind == "uniform":
        values = [generator.randrange(2)] * size
    elif kind == "single":
        values = [generator.randrange(2)]
    else:  # pragma: no cover - the plan is a module constant
        raise ValueError(f"unknown bundle kind {kind!r}")

    rows: list[Interaction] = []
    for position, value in enumerate(values):
        item_id = item_ids[generator.randrange(len(item_ids))]
        if kind == "single":
            kc_tuple: tuple[int, ...] = ()
        else:
            primary = generator.randrange(len(kc_ids))
            if kind == "uniform" and bundle_index == 1 and position == 0:
                # Guarantee at least one multi-KC interaction per learner.
                secondary = (primary + 1) % len(kc_ids)
                kc_tuple = (primary, secondary)
            else:
                kc_tuple = (primary,)
        interaction_id = (
            f"{learner_id}:{split_id}:{bundle_index}:{position}"
        )
        rows.append(
            Interaction(
                interaction_id=interaction_id,
                learner_id=learner_id,
                item_id=item_id,
                correct=int(value),
                kc_ids=kc_tuple,
                order=order + position,
                timestamp=timestamp_base + (row_index + position) * _ROW_INTERVAL_MS,
                bundle_id=_bundle_id_of(learner_id, split_id, bundle_index),
                split=split_id,
                metric_mask=not (kind == "mixed" and position == len(values) - 1),
            )
        )
    return rows


def _bundle_id_of(learner_id: str, split_id: str, bundle_index: int) -> str:
    """Return the learner-scoped bundle identifier."""

    return f"{learner_id}|{split_id}|{bundle_index}"


def _write_directory(root: Path, dataset: SyntheticDataset) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / DECLARATION_NAME).write_text(
        json.dumps(dataset.declaration(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (root / INTERACTIONS_NAME).write_text(
        "".join(
            json.dumps(row.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
            for row in dataset.interactions
        ),
        encoding="utf-8",
    )
    (root / LEARNER_IDS_NAME).write_text(
        "".join(f"{value}\n" for value in dataset.learner_ids),
        encoding="utf-8",
    )
    (root / ITEM_IDS_NAME).write_text(
        "".join(f"{value}\n" for value in dataset.item_ids),
        encoding="utf-8",
    )
    (root / KC_IDS_NAME).write_text(
        "".join(f"{value}\n" for value in dataset.kc_ids),
        encoding="utf-8",
    )
    (root / "README.md").write_text(_readme(dataset), encoding="utf-8")


def _readme(dataset: SyntheticDataset) -> str:
    return (
        "# Synthetic demonstration dataset\n\n"
        f"- dataset_id: `{dataset.dataset_id}`\n"
        f"- protocol_id: `{dataset.protocol_id}`\n"
        f"- preprocessing_version: `{dataset.preprocessing_version}`\n"
        f"- generator seed: `{dataset.seed}`\n\n"
        "This directory holds **synthetic demonstration data** generated by\n"
        "`kclearner.examples.synthetic_dataset`. It is not EdNet, not\n"
        "ASSISTments, not a benchmark dataset, and not a scientific result.\n"
        "No real student interaction was used to produce it.\n\n"
        "The files follow the plain canonical layout. Use\n"
        "`kclearner.experiments.external_formal.materialize_formal_directory`\n"
        "to obtain the formal role layout.\n"
    )


def _report(
    *,
    dataset: SyntheticDataset,
    output_dir: Path,
    reused: bool,
    logical_hash: str,
    contract_hash: str,
) -> SyntheticDatasetReport:
    interactions = dataset.interactions
    row_counts: dict[str, int] = {}
    for row in interactions:
        key = str(row.split)
        row_counts[key] = row_counts.get(key, 0) + 1

    bundle_sizes: dict[tuple[str, str], int] = {}
    for row in interactions:
        key = (row.learner_id, row.bundle_id)
        bundle_sizes[key] = bundle_sizes.get(key, 0) + 1

    eligible = sum(1 for row in interactions if row.metric_mask)
    ineligible = len(interactions) - eligible
    multi_kc = sum(1 for row in interactions if len(row.kc_ids) >= 2)

    return SyntheticDatasetReport(
        output_dir=output_dir,
        reused=reused,
        dataset_logical_hash=logical_hash,
        dataset_contract_hash=contract_hash,
        seed=dataset.seed,
        learner_count=len(dataset.learner_ids),
        item_count=len(dataset.item_ids),
        kc_count=len(dataset.kc_ids),
        row_counts=row_counts,
        bundle_count=len(bundle_sizes),
        multi_row_bundle_count=sum(1 for size in bundle_sizes.values() if size > 1),
        multi_kc_count=multi_kc,
        metric_eligible_count=eligible,
        metric_ineligible_count=ineligible,
    )
