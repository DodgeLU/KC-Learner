"""Independent scalar mathematical oracle for the bundled KC-Learner IRT anchor.

This module is a **test-local reference implementation**. It is derived only
from the mathematical specification written down in
``docs/irt_mathematical_specification.md``. It does not import, call,
subclass, or copy any production KC-Learner module. It uses only the Python
standard library and IEEE-754 double precision Python floats.

Why the oracle is written this way
----------------------------------
The production model is vectorised over a bundle and updates a shared item
array in one NumPy write. A transcription of that code would only restate the
implementation. This oracle instead starts from the objective

    J(theta, b) = -[ y log p + (1 - y) log(1 - p) ]
                  + 0.5 * theta_l2 * theta^2
                  + 0.5 * b_l2 * b^2,
    p = sigmoid(theta - b)

and from the two **bundle aggregation rules** that the specification
declares:

* the learner ability step uses the **mean** of the per-row gradients of one
  bundle, so the data-gradient contribution is averaged over the interactions
  within the bundle rather than summed;
* the item difficulty step uses the gradient of the **last row of that item
  inside the bundle** (a last-write-wins rule), not the sum over the rows of
  that item.

The gradient of the objective is derived here, not copied:

    dJ/dtheta = (p - y) + theta_l2 * theta
    dJ/db     = (y - p) + b_l2 * b

so a gradient-descent step is

    theta <- theta - theta_lr * dJ/dtheta
             = theta + theta_lr * [ (y - p) - theta_l2 * theta ]
    b     <- b     - b_lr     * dJ/db
             = b     + b_lr     * [ (p - y) - b_l2 * b ]

The analytic gradients are checked against an independent central finite
difference of the objective in
:func:`finite_difference_gradient`. That finite difference uses only the
objective above, never the production model.

Nothing in this module may be used to *generate* an expected value for a
production call. The production model is the thing under test; the oracle is
the reference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

__all__ = [
    "OracleStep",
    "OracleRow4",
    "IRTOracle",
    "sigmoid",
    "bernoulli_nll",
    "regularized_objective",
    "finite_difference_gradient",
    "b_update_candidates",
    "theta_update_candidates",
    "ROW_WISE_BUNDLE",
    "NEUTRAL_OOV_DIFFICULTY",
]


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
    """The scalar objective the production updates descend on.

    ``J = NLL(y, sigmoid(theta - b)) + 0.5 * theta_l2 * theta^2
    + 0.5 * b_l2 * b^2``.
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

    plus = regularized_objective(
        y, theta + step, b, theta_l2=theta_l2, b_l2=b_l2
    )
    minus = regularized_objective(
        y, theta - step, b, theta_l2=theta_l2, b_l2=b_l2
    )
    d_theta = (plus - minus) / (2.0 * step)
    plus = regularized_objective(
        y, theta, b + step, theta_l2=theta_l2, b_l2=b_l2
    )
    minus = regularized_objective(
        y, theta, b - step, theta_l2=theta_l2, b_l2=b_l2
    )
    d_b = (plus - minus) / (2.0 * step)
    return d_theta, d_b


@dataclass(frozen=True)
class OracleStep:
    """One predicted row of one bundle.

    ``theta_pre`` and ``b_pre`` are the values that existed before the bundle
    was committed. ``theta_post`` and ``b_post`` are the values after the
    bundle was committed. ``b_post`` is the value of the item difficulty after
    the whole bundle, so two rows of one bundle share the same ``b_post`` when
    they share the item.

    For a corrected problem-OOV row there is **no** real item parameter.
    Its observed ``b_pre`` and ``b_post`` are therefore the fixed neutral
    difficulty ``0.0``, and no unrelated real item difficulty is reported.
    """

    run_index: int
    row_index: int
    learner: int
    item: int
    y: int
    p: float
    theta_pre: float
    b_pre: float
    theta_post: float
    b_post: float
    #: The difficulty the row actually read. For a known item it is
    #: ``b[item]``. For a corrected problem-OOV row it is the fixed
    #: neutral difficulty ``0.0``, and the real item difficulty is never
    #: read.
    effective_difficulty: float = 0.0
    #: Whether the row was an explicit problem-OOV row.
    is_problem_oov: bool = False
    #: The bundle innovation ``mean_j(y_j - p_g,j)``. It is the same
    #: quantity the AR-KT residual innovation rule consumes.
    e_group: float = 0.0


#: The fixed neutral difficulty a corrected problem-OOV row reads.
NEUTRAL_OOV_DIFFICULTY = 0.0


@dataclass(frozen=True)
class OracleRow4:
    """One interaction of one bundle, for the corrected OOV semantics.

    ``is_problem_oov`` marks the row explicitly. It is never inferred from
    the item index and never inferred from a metric mask.
    """

    learner: int
    item: int
    y: int
    is_problem_oov: bool = False


class IRTOracle:
    """A small scalar reference model with the declared IRT mathematics."""

    def __init__(
        self,
        n_learners: int,
        n_items: int,
        *,
        theta_lr: float = 0.05,
        b_lr: float = 0.02,
        theta_l2: float = 1e-4,
        b_l2: float = 1e-4,
        learn_b: bool = True,
        freeze_global_in_eval: bool = True,
    ) -> None:
        self.n_learners = int(n_learners)
        self.n_items = int(n_items)
        self.theta_lr = float(theta_lr)
        self.b_lr = float(b_lr)
        self.theta_l2 = float(theta_l2)
        self.b_l2 = float(b_l2)
        self.learn_b = bool(learn_b)
        self.freeze_global_in_eval = bool(freeze_global_in_eval)
        self.theta = [0.0] * self.n_learners
        self.b = [0.0] * self.n_items

    # -- state helpers -------------------------------------------------

    @property
    def eval_mode(self) -> bool:
        """Whether the item difficulty is frozen in the current phase."""

        return self.freeze_global_in_eval

    def freeze_items(self, phase: str) -> bool:
        """Whether item difficulty must stay unchanged in ``phase``."""

        if phase not in ("train", "eval"):
            raise ValueError(f"phase must be 'train' or 'eval', got {phase!r}")
        return phase == "eval" and self.freeze_global_in_eval

    # -- execution -----------------------------------------------------

    def run(
        self,
        bundles: Sequence[Sequence[tuple[int, int, int]]],
        phase: str = "train",
    ) -> list[OracleStep]:
        """Execute ``bundles`` and return one :class:`OracleStep` per row.

        Each bundle is a sequence of ``(learner, item, y)`` triples that belong
        to one learner. Every row of a bundle is predicted from the state that
        existed before the bundle, and the state is committed once, after the
        whole bundle was predicted.
        """

        frozen_items = self.freeze_items(phase)
        steps: list[OracleStep] = []
        for run_index, bundle in enumerate(bundles):
            if not bundle:
                continue
            learners = {row[0] for row in bundle}
            if len(learners) != 1:
                raise ValueError("one bundle must belong to exactly one learner")
            learner = bundle[0][0]
            theta_pre = self.theta[learner]
            probabilities: list[float] = []
            b_pres: list[float] = []
            for _learner, item, _y in bundle:
                b_pres.append(self.b[item])
                probabilities.append(sigmoid(theta_pre - self.b[item]))

            if self.learn_b and not frozen_items:
                last_row_of_item: dict[int, int] = {}
                for position, (_learner, item, _y) in enumerate(bundle):
                    last_row_of_item[item] = position
                for item, position in last_row_of_item.items():
                    y = bundle[position][2]
                    p = probabilities[position]
                    b_pre = self.b[item]
                    self.b[item] = b_pre + self.b_lr * ((p - y) - self.b_l2 * b_pre)

            errors = [bundle[j][2] - probabilities[j] for j in range(len(bundle))]
            mean_error = sum(errors) / len(errors)
            self.theta[learner] = theta_pre + self.theta_lr * (
                mean_error - self.theta_l2 * theta_pre
            )

            for position, (row_learner, item, y) in enumerate(bundle):
                steps.append(
                    OracleStep(
                        run_index=run_index,
                        row_index=position,
                        learner=row_learner,
                        item=item,
                        y=y,
                        p=probabilities[position],
                        theta_pre=theta_pre,
                        b_pre=b_pres[position],
                        theta_post=self.theta[learner],
                        b_post=self.b[item],
                        effective_difficulty=b_pres[position],
                        is_problem_oov=False,
                        e_group=mean_error,
                    )
                )
        return steps

    # -- corrected problem-OOV execution -------------------------------

    def run_corrected_oov(
        self,
        bundles: Sequence[Sequence[OracleRow4]],
        phase: str,
    ) -> list[OracleStep]:
        """Execute bundles under the corrected problem-OOV semantics.

        Reference semantics of ``problem_oov_neutral_difficulty_v1``:

        * a known item reads its own real difficulty ``b[item]``;
        * a problem-OOV row reads the fixed neutral difficulty ``0.0`` and
          never reads any real item difficulty;
        * a problem-OOV row never writes any real item difficulty, not even
          when the bundle would otherwise allow item updates;
        * the learner ability update keeps the original bundle mean-gradient
          convention, so the problem-OOV row still contributes to the
          learner state;
        * all rows of one bundle are predicted from the state that existed
          before the bundle.

        This method never calls production code.
        """

        frozen_items = self.freeze_items(phase)
        steps: list[OracleStep] = []
        for run_index, bundle in enumerate(bundles):
            if not bundle:
                continue
            learners = {row.learner for row in bundle}
            if len(learners) != 1:
                raise ValueError("one bundle must belong to exactly one learner")
            learner = bundle[0].learner
            theta_pre = self.theta[learner]

            probabilities: list[float] = []
            b_pres: list[float] = []
            effective: list[float] = []
            for row in bundle:
                if row.is_problem_oov:
                    # Neutral difficulty: no real item difficulty is read.
                    # The row has no real item parameter, so its observed
                    # item difficulty is the fixed neutral difficulty both
                    # before and after the bundle.
                    b_pres.append(NEUTRAL_OOV_DIFFICULTY)
                    effective.append(NEUTRAL_OOV_DIFFICULTY)
                    probabilities.append(sigmoid(theta_pre - NEUTRAL_OOV_DIFFICULTY))
                else:
                    b_pres.append(self.b[row.item])
                    effective.append(self.b[row.item])
                    probabilities.append(sigmoid(theta_pre - self.b[row.item]))

            if self.learn_b and not frozen_items:
                # Only known items are candidates for an item update. A
                # corrected problem-OOV row must never write a real item
                # difficulty. Known items keep the last-write-wins
                # semantics among themselves.
                last_row_of_item: dict[int, int] = {}
                for position, row in enumerate(bundle):
                    if row.is_problem_oov:
                        continue
                    last_row_of_item[row.item] = position
                for item, position in last_row_of_item.items():
                    y = bundle[position].y
                    p = probabilities[position]
                    b_pre = self.b[item]
                    self.b[item] = b_pre + self.b_lr * ((p - y) - self.b_l2 * b_pre)

            errors = [bundle[j].y - probabilities[j] for j in range(len(bundle))]
            mean_error = sum(errors) / len(errors)
            self.theta[learner] = theta_pre + self.theta_lr * (
                mean_error - self.theta_l2 * theta_pre
            )

            for position, row in enumerate(bundle):
                if row.is_problem_oov:
                    # The row has no real item parameter, so the observed
                    # post-bundle item difficulty stays the neutral value.
                    b_post = NEUTRAL_OOV_DIFFICULTY
                else:
                    b_post = self.b[row.item]
                steps.append(
                    OracleStep(
                        run_index=run_index,
                        row_index=position,
                        learner=row.learner,
                        item=row.item,
                        y=row.y,
                        p=probabilities[position],
                        theta_pre=theta_pre,
                        b_pre=b_pres[position],
                        theta_post=self.theta[learner],
                        b_post=b_post,
                        effective_difficulty=effective[position],
                        is_problem_oov=row.is_problem_oov,
                        e_group=mean_error,
                    )
                )
        return steps


def b_update_candidates(
    b_pre: float,
    p: float,
    y: int,
    *,
    b_lr: float,
    b_l2: float,
) -> dict[str, float]:
    """Candidate item difficulty updates.

    ``correct`` is the declared specification. The other entries are the
    representative mathematical errors this oracle must be able to distinguish.
    """

    return {
        "correct": b_pre + b_lr * ((p - y) - b_l2 * b_pre),
        "sign_flipped": b_pre + b_lr * ((y - p) - b_l2 * b_pre),
        "missing_l2": b_pre + b_lr * (p - y),
    }


def theta_update_candidates(
    theta_pre: float,
    probabilities: Sequence[float],
    responses: Sequence[int],
    *,
    theta_lr: float,
    theta_l2: float,
) -> dict[str, float]:
    """Candidate learner ability updates.

    ``correct`` is the declared specification. The other entries are the
    representative mathematical errors this oracle must be able to distinguish.
    """

    mean_error = sum(
        responses[j] - probabilities[j] for j in range(len(probabilities))
    ) / len(probabilities)
    return {
        "correct": theta_pre + theta_lr * (mean_error - theta_l2 * theta_pre),
        "sign_flipped": theta_pre + theta_lr * (-mean_error - theta_l2 * theta_pre),
        "missing_l2": theta_pre + theta_lr * mean_error,
    }


#: A deliberately wrong execution rule: predict one row, update, then predict
#: the next row. It is used only to show that the bundle contract is
#: observable, never as an expected value.
ROW_WISE_BUNDLE = "row_wise_predict_then_update"
