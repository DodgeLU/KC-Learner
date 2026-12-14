"""Independent scalar mathematical oracle for the bundled KC-Learner AR-KT model.

This module is a **test-local reference implementation**. It is derived only
from the mathematical specification written down in
``docs/arkt_mathematical_specification.md``. It does not import, call,
subclass, or copy any production KC-Learner module. It uses only the Python
standard library and IEEE-754 double precision Python floats.

Why the oracle is written this way
----------------------------------
The production AR-KT model is vectorised over a bundle, writes the shared item
array in one NumPy statement, and folds the knowledge-component residual into
the logit. A transcription of that code would only restate the
implementation. This oracle instead starts from the declared mathematics:

* the **global** logit and probability, which the AR-KT model inherits from
  the IRT anchor::

      z_g = theta_u - b_i
      p_g = sigmoid(z_g)

* the **residual-augmented** logit and the headline probability::

      r_bar_j = mean(r_post[u, c] for c in tags_j)     (duplicates kept)
      z_a    = z_g + r_bar_j
      p_a    = sigmoid(z_a)

* the regularized Bernoulli objective of the IRT anchor, on which ``theta``
  and ``b`` are updated::

      J(theta, b) = -[ y log p_g + (1 - y) log(1 - p_g) ]
                    + 0.5 * theta_l2 * theta^2
                    + 0.5 * b_l2 * b^2

  with analytic gradients

      dJ/dtheta = (p_g - y) + theta_l2 * theta
      dJ/db     = (y - p_g) + b_l2 * b

* the **execution conventions** that the specification declares, which are
  *not* claimed to be the gradient of one single global bundle objective:

  1. the learner ability step uses the **mean** of the per-row ``theta``
     gradients of one bundle, and the L2 term is applied once, to the
     pre-bundle ``theta``;
  2. the item difficulty step uses the gradient of the **last row of that
     item inside the bundle** (a last-write-wins rule);
  3. the knowledge-component residual update is *not* a gradient descent step
     on ``J``. It is an innovation-tracking rule::

         e_group = mean_j(y_j - p_g,j)
         r_post[u, c] <- (1 - eta_r) * r_post[u, c] + eta_r * (e_group / k_c)

     where ``k_c`` is the total number of times concept ``c`` occurs in the
     bundle (duplicate KC tokens count with multiplicity), and ``e_group`` is
     computed on the **global** probability, not on the headline
     residual-augmented probability.

The analytic gradients are checked against an independent central finite
difference of the objective in :func:`finite_difference_gradient`. That finite
difference uses only the objective above, never the production model.

Nothing in this module may be used to *generate* an expected value for a
production call. The production model is the thing under test; the oracle is
the reference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

__all__ = [
    "OracleRow",
    "OracleBundle",
    "ARKTOracle",
    "sigmoid",
    "bernoulli_nll",
    "regularized_objective",
    "finite_difference_gradient",
    "residual_bar",
    "residual_update_candidates",
    "prediction_candidates",
    "ROW_WISE_BUNDLE",
    "EDNET_TOKEN",
    "ASSISTMENTS_SKILL_MEAN",
    "NEUTRAL_OOV_DIFFICULTY",
]

EDNET_TOKEN = "ednet_token"
ASSISTMENTS_SKILL_MEAN = "assistments_skill_mean"


# --------------------------------------------------------------------------
# Scalar primitives
# --------------------------------------------------------------------------

def sigmoid(z: float) -> float:
    """Numerically stable scalar sigmoid.

    The positive branch uses ``1 / (1 + exp(-z))`` and the negative branch uses
    ``exp(z) / (1 + exp(z))``. Both branches are exact for ``z == 0``.
    """

    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exponent = math.exp(z)
    return exponent / (1.0 + exponent)


def bernoulli_nll(y: int, p: float) -> float:
    """Bernoulli negative log likelihood of one observation."""

    if not 0.0 <= p <= 1.0:
        raise ValueError(f"probability must be inside [0, 1], got {p!r}")
    clipped = min(max(p, 1e-15), 1.0 - 1e-15)
    return -(y * math.log(clipped) + (1 - y) * math.log(1.0 - clipped))


def regularized_objective(
    y: int,
    theta: float,
    b: float,
    *,
    theta_l2: float = 0.0,
    b_l2: float = 0.0,
) -> float:
    """The scalar objective that the ``theta`` and ``b`` updates descend on.

    ``J = NLL(y, sigmoid(theta - b)) + 0.5 * theta_l2 * theta^2
    + 0.5 * b_l2 * b^2``.

    The residual layer is **not** part of this objective. The production model
    computes ``p_g`` from ``theta`` and ``b`` alone, so the residual does not
    enter the ``theta`` / ``b`` gradient.
    """

    return (
        bernoulli_nll(y, sigmoid(theta - b))
        + 0.5 * theta_l2 * theta * theta
        + 0.5 * b_l2 * b * b
    )


def finite_difference_gradient(
    y: int,
    theta: float,
    b: float,
    *,
    theta_l2: float = 0.0,
    b_l2: float = 0.0,
    step: float = 1e-6,
) -> tuple[float, float]:
    """Central finite difference of the objective in ``theta`` and ``b``.

    The objective is evaluated analytically here; the production model is not
    involved at any point.
    """

    plus = regularized_objective(y, theta + step, b, theta_l2=theta_l2, b_l2=b_l2)
    minus = regularized_objective(y, theta - step, b, theta_l2=theta_l2, b_l2=b_l2)
    d_theta = (plus - minus) / (2.0 * step)
    plus = regularized_objective(y, theta, b + step, theta_l2=theta_l2, b_l2=b_l2)
    minus = regularized_objective(y, theta, b - step, theta_l2=theta_l2, b_l2=b_l2)
    d_b = (plus - minus) / (2.0 * step)
    return d_theta, d_b


def residual_bar(r_post: Mapping[tuple[int, int], float], learner: int, tags: Sequence[int]) -> float:
    """``mean(r_post[u, c] for c in tags)`` with duplicate tags kept.

    An empty tag tuple yields ``0.0``. The multiplicity of a repeated tag is
    part of the mean: ``tags = (c, c)`` contributes ``r_post[u, c]`` twice.
    """

    if not tags:
        return 0.0
    total = 0.0
    for tag in tags:
        total += r_post.get((learner, tag), 0.0)
    return total / len(tags)


# --------------------------------------------------------------------------
# Oracle data records
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class OracleRow:
    """One interaction of one bundle.

    ``kcs`` is the tuple of dense KC indexes of the row. It keeps the source
    multiplicity: a repeated KC token appears more than once. An empty tuple
    marks a row with no KC annotation.
    """

    learner: int
    item: int
    y: int
    kcs: tuple[int, ...] = ()
    interaction_id: str = ""
    #: Explicit problem-OOV marker. It is never inferred from the item index
    #: and never inferred from a metric mask.
    is_problem_oov: bool = False


@dataclass(frozen=True)
class OracleBundle:
    """One execution bundle: all rows share one learner and one group id."""

    learner: int
    group_id: int
    rows: tuple[OracleRow, ...]


@dataclass(frozen=True)
class OracleTrace:
    """The observable result of one predicted row.

    ``theta_pre`` / ``b_pre`` / ``r_post_pre`` are the pre-bundle values.
    ``theta_post`` / ``b_post`` / ``r_post_post`` are the committed values
    after the bundle was flushed.

    For a corrected problem-OOV row there is **no** real item parameter.
    Its observed ``b_pre`` and ``b_post`` are therefore the fixed neutral
    difficulty ``0.0``, and no unrelated real item difficulty is reported.
    """

    run_index: int
    row_index: int
    learner: int
    item: int
    y: int
    kcs: tuple[int, ...]
    p_global: float
    p_art: float
    r_bar: float
    e_group: float
    theta_pre: float
    b_pre: float
    theta_post: float
    b_post: float
    r_post_pre: tuple[float, ...]
    r_post_post: tuple[float, ...]
    k_c: tuple[tuple[int, int], ...] = field(default=())
    #: The difficulty the row actually read. For a known item it is
    #: ``b[item]``. For a corrected problem-OOV row it is the fixed neutral
    #: difficulty ``0.0``; the real item difficulty is never read.
    effective_difficulty: float = 0.0
    #: Whether the row was an explicit problem-OOV row.
    is_problem_oov: bool = False


#: The fixed neutral difficulty a corrected problem-OOV row reads.
NEUTRAL_OOV_DIFFICULTY = 0.0


# --------------------------------------------------------------------------
# The oracle
# --------------------------------------------------------------------------

class ARKTOracle:
    """A small scalar reference model with the declared AR-KT mathematics."""

    def __init__(
        self,
        n_learners: int,
        n_items: int,
        n_kcs: int,
        *,
        eta_r: float = 0.20,
        theta_lr: float = 0.05,
        b_lr: float = 0.02,
        theta_l2: float = 1e-4,
        b_l2: float = 1e-4,
        learn_b: bool = True,
        freeze_global_in_eval: bool = True,
        residual_update: str = EDNET_TOKEN,
    ) -> None:
        if residual_update not in (EDNET_TOKEN, ASSISTMENTS_SKILL_MEAN):
            raise ValueError(
                "residual_update must be 'ednet_token' or "
                f"'assistments_skill_mean', got {residual_update!r}"
            )
        self.n_learners = int(n_learners)
        self.n_items = int(n_items)
        self.n_kcs = int(n_kcs)
        self.eta_r = float(eta_r)
        self.theta_lr = float(theta_lr)
        self.b_lr = float(b_lr)
        self.theta_l2 = float(theta_l2)
        self.b_l2 = float(b_l2)
        self.learn_b = bool(learn_b)
        self.freeze_global_in_eval = bool(freeze_global_in_eval)
        self.residual_update = residual_update

        self.theta = [0.0] * self.n_learners
        self.b = [0.0] * self.n_items
        self.r_post: dict[tuple[int, int], float] = {}
        self.r_seen: set[tuple[int, int]] = set()

    # -- state helpers -------------------------------------------------

    def r_value(self, learner: int, kc: int) -> float:
        """The residual of one (learner, KC) pair; ``0.0`` when unseen."""

        return self.r_post.get((learner, kc), 0.0)

    def set_r(self, learner: int, kc: int, value: float) -> None:
        self.r_post[(learner, kc)] = float(value)

    def freeze_items(self, phase: str) -> bool:
        """Whether the item difficulty must stay unchanged in ``phase``."""

        if phase not in ("train", "eval"):
            raise ValueError(f"phase must be 'train' or 'eval', got {phase!r}")
        return phase == "eval" and self.freeze_global_in_eval

    def residual_enabled(self) -> bool:
        """Whether the residual layer is active at all."""

        return self.eta_r > 0.0

    # -- execution -----------------------------------------------------

    def run(
        self,
        bundles: Sequence[OracleBundle | Sequence[OracleRow]],
        phase: str = "train",
    ) -> list[OracleTrace]:
        """Execute ``bundles`` and return one :class:`OracleTrace` per row.

        Every row of a bundle is predicted from the state that existed before
        the bundle, and the state is committed once, after the whole bundle was
        predicted.
        """

        frozen_items = self.freeze_items(phase)
        traces: list[OracleTrace] = []
        for run_index, bundle in enumerate(bundles):
            rows = _bundle_rows(bundle)
            if not rows:
                continue
            learners = {row.learner for row in rows}
            if len(learners) != 1:
                raise ValueError("one bundle must belong to exactly one learner")
            learner = rows[0].learner

            theta_pre = self.theta[learner]
            b_pres: list[float] = []
            p_globals: list[float] = []
            r_bars: list[float] = []
            r_pres: list[tuple[float, ...]] = []
            for row in rows:
                b_pre = self.b[row.item]
                p_global = sigmoid(theta_pre - b_pre)
                r_pre = tuple(self.r_value(learner, kc) for kc in row.kcs)
                r_bar = residual_bar(self.r_post, learner, row.kcs)
                b_pres.append(b_pre)
                p_globals.append(p_global)
                r_bars.append(r_bar)
                r_pres.append(r_pre)

            # 1. Item difficulty: last write wins per item.
            if self.learn_b and not frozen_items:
                last_row_of_item: dict[int, int] = {}
                for position, row in enumerate(rows):
                    last_row_of_item[row.item] = position
                for item, position in last_row_of_item.items():
                    y = rows[position].y
                    p_global = p_globals[position]
                    b_pre = self.b[item]
                    self.b[item] = b_pre + self.b_lr * (
                        (p_global - y) - self.b_l2 * b_pre
                    )

            # 2. Learner ability: mean of the per-row theta gradients.
            errors = [rows[j].y - p_globals[j] for j in range(len(rows))]
            mean_error = sum(errors) / len(errors)
            self.theta[learner] = theta_pre + self.theta_lr * (
                mean_error - self.theta_l2 * theta_pre
            )

            # 3. Knowledge-component residuals.
            e_group = mean_error
            k_c_counter: dict[int, int] = {}
            for row in rows:
                for kc in row.kcs:
                    k_c_counter[kc] = k_c_counter.get(kc, 0) + 1
            if self.residual_enabled():
                if self.residual_update == EDNET_TOKEN:
                    for kc, count in k_c_counter.items():
                        r_prev = self.r_value(learner, kc)
                        self.r_post[(learner, kc)] = (1.0 - self.eta_r) * r_prev + (
                            self.eta_r * (e_group / float(count))
                        )
                        self.r_seen.add((learner, kc))
                else:
                    sums: dict[int, float] = {}
                    counts: dict[int, int] = {}
                    for position, row in enumerate(rows):
                        if len(row.kcs) != 1:
                            raise ValueError(
                                "assistments_skill_mean requires exactly one "
                                "KC id per row"
                            )
                        kc = row.kcs[0]
                        sums[kc] = sums.get(kc, 0.0) + (
                            row.y - p_globals[position]
                        )
                        counts[kc] = counts.get(kc, 0) + 1
                    for kc, count in counts.items():
                        e_skill = sums[kc] / float(count)
                        r_prev = self.r_value(learner, kc)
                        self.r_post[(learner, kc)] = (
                            (1.0 - self.eta_r) * r_prev + self.eta_r * e_skill
                        )
                        self.r_seen.add((learner, kc))

            for position, row in enumerate(rows):
                p_art = sigmoid(theta_pre - b_pres[position] + r_bars[position])
                traces.append(
                    OracleTrace(
                        run_index=run_index,
                        row_index=position,
                        learner=learner,
                        item=row.item,
                        y=row.y,
                        kcs=row.kcs,
                        p_global=p_globals[position],
                        p_art=p_art,
                        r_bar=r_bars[position],
                        e_group=e_group,
                        theta_pre=theta_pre,
                        b_pre=b_pres[position],
                        theta_post=self.theta[learner],
                        b_post=self.b[row.item],
                        r_post_pre=r_pres[position],
                        r_post_post=tuple(
                            self.r_value(learner, kc) for kc in row.kcs
                        ),
                        k_c=tuple(k_c_counter.items()),
                        effective_difficulty=b_pres[position],
                        is_problem_oov=False,
                    )
                )
        return traces

    # -- corrected problem-OOV execution -------------------------------

    def run_corrected_oov(
        self,
        bundles: Sequence[OracleBundle | Sequence[OracleRow]],
        phase: str = "train",
    ) -> list[OracleTrace]:
        """Execute ``bundles`` under the corrected problem-OOV semantics.

        Reference semantics of ``problem_oov_neutral_difficulty_v1``:

        * a known item reads its own real difficulty ``b[item]``;
        * a problem-OOV row reads the fixed neutral difficulty ``0.0`` and
          never reads any real item difficulty;
        * a problem-OOV row never writes any real item difficulty, so the
          known-item last-write-wins rule only considers known rows;
        * the learner ability step and the knowledge-component residual
          innovation rule keep their original conventions, so the
          problem-OOV row still contributes to both states;
        * the residual innovation is still computed on the **global**
          probability, so the corrected difficulty selection also changes
          the residual innovation in the mathematically prescribed way;
        * all rows of one bundle are predicted from the state that existed
          before the bundle.

        This method never calls production code.
        """

        frozen_items = self.freeze_items(phase)
        traces: list[OracleTrace] = []
        for run_index, bundle in enumerate(bundles):
            rows = _bundle_rows(bundle)
            if not rows:
                continue
            learners = {row.learner for row in rows}
            if len(learners) != 1:
                raise ValueError("one bundle must belong to exactly one learner")
            learner = rows[0].learner

            theta_pre = self.theta[learner]
            b_pres: list[float] = []
            effective: list[float] = []
            p_globals: list[float] = []
            r_bars: list[float] = []
            r_pres: list[tuple[float, ...]] = []
            for row in rows:
                if row.is_problem_oov:
                    # Neutral difficulty: no real item difficulty is read.
                    # The row has no real item parameter, so its observed
                    # item difficulty is the fixed neutral difficulty both
                    # before and after the bundle.
                    b_pre = NEUTRAL_OOV_DIFFICULTY
                    effective.append(NEUTRAL_OOV_DIFFICULTY)
                    p_global = sigmoid(theta_pre - NEUTRAL_OOV_DIFFICULTY)
                else:
                    b_pre = self.b[row.item]
                    effective.append(self.b[row.item])
                    p_global = sigmoid(theta_pre - self.b[row.item])
                r_pre = tuple(self.r_value(learner, kc) for kc in row.kcs)
                r_bar = residual_bar(self.r_post, learner, row.kcs)
                b_pres.append(b_pre)
                p_globals.append(p_global)
                r_bars.append(r_bar)
                r_pres.append(r_pre)

            # 1. Item difficulty: last write wins per known item. A corrected
            #    problem-OOV row is never a candidate.
            if self.learn_b and not frozen_items:
                last_row_of_item: dict[int, int] = {}
                for position, row in enumerate(rows):
                    if row.is_problem_oov:
                        continue
                    last_row_of_item[row.item] = position
                for item, position in last_row_of_item.items():
                    y = rows[position].y
                    p_global = p_globals[position]
                    b_pre = self.b[item]
                    self.b[item] = b_pre + self.b_lr * (
                        (p_global - y) - self.b_l2 * b_pre
                    )

            # 2. Learner ability: mean of the per-row theta gradients.
            errors = [rows[j].y - p_globals[j] for j in range(len(rows))]
            mean_error = sum(errors) / len(errors)
            self.theta[learner] = theta_pre + self.theta_lr * (
                mean_error - self.theta_l2 * theta_pre
            )

            # 3. Knowledge-component residuals.
            e_group = mean_error
            k_c_counter: dict[int, int] = {}
            for row in rows:
                for kc in row.kcs:
                    k_c_counter[kc] = k_c_counter.get(kc, 0) + 1
            if self.residual_enabled():
                if self.residual_update == EDNET_TOKEN:
                    for kc, count in k_c_counter.items():
                        r_prev = self.r_value(learner, kc)
                        self.r_post[(learner, kc)] = (1.0 - self.eta_r) * r_prev + (
                            self.eta_r * (e_group / float(count))
                        )
                        self.r_seen.add((learner, kc))
                else:
                    sums: dict[int, float] = {}
                    counts: dict[int, int] = {}
                    for position, row in enumerate(rows):
                        if len(row.kcs) != 1:
                            raise ValueError(
                                "assistments_skill_mean requires exactly one "
                                "KC id per row"
                            )
                        kc = row.kcs[0]
                        sums[kc] = sums.get(kc, 0.0) + (
                            row.y - p_globals[position]
                        )
                        counts[kc] = counts.get(kc, 0) + 1
                    for kc, count in counts.items():
                        e_skill = sums[kc] / float(count)
                        r_prev = self.r_value(learner, kc)
                        self.r_post[(learner, kc)] = (
                            (1.0 - self.eta_r) * r_prev + self.eta_r * e_skill
                        )
                        self.r_seen.add((learner, kc))

            for position, row in enumerate(rows):
                p_art = sigmoid(
                    theta_pre - effective[position] + r_bars[position]
                )
                if row.is_problem_oov:
                    # The row has no real item parameter, so the observed
                    # post-bundle item difficulty stays the neutral value.
                    b_post = NEUTRAL_OOV_DIFFICULTY
                else:
                    b_post = self.b[row.item]
                traces.append(
                    OracleTrace(
                        run_index=run_index,
                        row_index=position,
                        learner=learner,
                        item=row.item,
                        y=row.y,
                        kcs=row.kcs,
                        p_global=p_globals[position],
                        p_art=p_art,
                        r_bar=r_bars[position],
                        e_group=e_group,
                        theta_pre=theta_pre,
                        b_pre=b_pres[position],
                        theta_post=self.theta[learner],
                        b_post=b_post,
                        r_post_pre=r_pres[position],
                        r_post_post=tuple(
                            self.r_value(learner, kc) for kc in row.kcs
                        ),
                        k_c=tuple(k_c_counter.items()),
                        effective_difficulty=effective[position],
                        is_problem_oov=row.is_problem_oov,
                    )
                )
        return traces


def _bundle_rows(bundle: OracleBundle | Sequence[OracleRow]) -> tuple[OracleRow, ...]:
    if isinstance(bundle, OracleBundle):
        return tuple(bundle.rows)
    return tuple(bundle)


# --------------------------------------------------------------------------
# Wrong candidate formulas, used only to show error detectability
# --------------------------------------------------------------------------

def prediction_candidates(
    theta: float,
    b: float,
    r_bar: float,
) -> dict[str, float]:
    """Candidate headline probabilities.

    ``correct`` is the declared specification. The other entries are the
    representative mathematical errors this oracle must be able to distinguish.
    """

    return {
        "correct": sigmoid(theta - b + r_bar),
        "residual_sign_flipped": sigmoid(theta - b - r_bar),
        "kc_sum_not_mean": sigmoid(theta - b + r_bar * 3.0),
        "no_residual": sigmoid(theta - b),
    }


def residual_update_candidates(
    r_prev: float,
    e_group: float,
    count: int,
    *,
    eta_r: float,
) -> dict[str, float]:
    """Candidate knowledge-component residual updates.

    ``correct`` is the declared specification. The other entries are the
    representative mathematical errors this oracle must be able to distinguish.
    """

    return {
        "correct": (1.0 - eta_r) * r_prev + eta_r * (e_group / float(count)),
        "count_ignored": (1.0 - eta_r) * r_prev + eta_r * e_group,
        "no_decay": r_prev + eta_r * (e_group / float(count)),
        "sign_flipped": (1.0 - eta_r) * r_prev - eta_r * (e_group / float(count)),
    }


#: A deliberately wrong execution rule: predict one row, update, then predict
#: the next row. It is used only to show that the bundle contract is
#: observable, never as an expected value.
ROW_WISE_BUNDLE = "row_wise_predict_then_update"
