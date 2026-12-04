"""Local search.

:func:`local_search` takes a model, or a list of them, and a *search*: it starts from a random
assignment and repeatedly destroys part of it and repairs it, until it satisfies the model or a
limit is reached. Every search runs the same loop; they differ in how they repair. A
:class:`BeliefPropagationSearch` repairs with belief propagation on the diagrams of the
constraints; :class:`NeuralPriorSearch` starts from the predictions of a trained network,
:class:`NeuralPriorBPSearch` then refines them with belief propagation, and
:class:`NeuralRelaxedMddSearch` samples them along the paths of a relaxed diagram of the model.

>>> import aicad as ac
>>> m = ac.Model()
>>> x = m.int_vars(3, domain=range(3))
>>> m.add(ac.all_different(x))
>>> search = ac.BeliefPropagationSearch(destroy_fraction=0.5)
>>> result = ac.local_search(m, search, ac.Limits(iterations=100), seed=0)
>>> result.status, m.check(result.assignment)
(<Status.FEASIBLE: 'feasible'>, True)

Only :class:`NeuralRelaxedMddSearch` can prove that a model has no solution, when its relaxed
diagram has no path; otherwise, compile the model (:class:`aicad.Compiler`).
"""

from __future__ import annotations

import enum
import math
import operator
import os
from dataclasses import dataclass, replace
from typing import Any, List, Optional, Sequence, Union, overload

from . import _core
from ._runtime import require_learning, set_seed
from .learning import Checkpoint
from .mdd import CompileLimits, _passes, _split_heuristic
from .model import Model, Var

__all__ = [
    "local_search",
    "Limits",
    "Result",
    "Status",
    "NeuralPriorSearch",
    "NeuralPriorBPSearch",
    "BeliefPropagationSearch",
    "NeuralRelaxedMddSearch",
]


class Status(str, enum.Enum):
    """What a search established."""

    FEASIBLE = "feasible"  #: a solution was found
    INFEASIBLE = "infeasible"  #: proved to have no solution (only by NeuralRelaxedMddSearch)
    UNKNOWN = "unknown"  #: none was found before a limit


def _status(native: Any) -> Status:
    """The :class:`Status` of the native status of a solution."""
    if native == _core.PyStatus.Satisfiable:
        return Status.FEASIBLE
    if native == _core.PyStatus.Unsatisfiable:
        return Status.INFEASIBLE
    return Status.UNKNOWN


@dataclass(frozen=True)
class Limits:
    """When to stop. Whichever limit is reached first stops the search.

    The limits apply to each problem separately: ``Limits(time=10)`` gives every problem of a
    list up to 10 seconds.
    """

    time: Optional[float] = None  #: wall-clock seconds
    iterations: Optional[int] = None  #: iterations of the search

    def __post_init__(self) -> None:
        if self.time is not None and not self.time > 0:
            raise ValueError(f"time must be positive, got {self.time!r}")
        if self.iterations is not None and self.iterations < 1:
            raise ValueError(f"iterations must be at least 1, got {self.iterations!r}")


@dataclass(frozen=True)
class Result:
    """The outcome of solving one model."""

    status: Status
    assignment: Optional[List[int]]  #: one value per variable; ``None`` unless FEASIBLE
    runtime: float  #: seconds, compilation included
    compile_time: float  #: seconds spent compiling the diagrams the search uses
    iterations: Optional[int]  #: iterations of the search
    search: str  #: which search produced it: "neural-prior", "neural-prior-bp" or "bp"

    @property
    def found(self) -> bool:
        """Whether a solution was found."""
        return self.status is Status.FEASIBLE


_DESTROY = {
    "random": _core.PyDestroyKind.Random,
    "worst": _core.PyDestroyKind.Worst,
    "related": _core.PyDestroyKind.Related,
    "unit": _core.PyDestroyKind.Unit,
}


def _check_search(destroy: str, destroy_fraction: float, batch_size: Optional[int]) -> None:
    """The checks shared by the local searches."""
    if destroy not in _DESTROY:
        raise ValueError(f"destroy must be one of {sorted(_DESTROY)}, got {destroy!r}")
    if not 0 < destroy_fraction <= 1:
        raise ValueError(f"destroy_fraction must be in (0, 1], got {destroy_fraction!r}")
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size!r}")


def _check_temperature(temperature: float) -> None:
    """The temperature of a softmax: a positive, finite number."""
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not (math.isfinite(temperature) and temperature > 0)
    ):
        raise ValueError(f"temperature must be a positive, finite number, got {temperature!r}")


def _check_tolerance(tolerance: float) -> None:
    """The tolerance that stops belief propagation once the marginals settle."""
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError(f"bp_tolerance must be a non-negative number, got {tolerance!r}")


class _LocalSearch:
    """What the searches share: they repeatedly destroy part of the current assignment and repair
    it, many problems of a :func:`local_search` call running together as batches.

    A subclass is one search architecture, with the settings of that architecture and nothing
    else; it says which native search it is (``_search``) and whether it uses a network
    (``_checkpoint``).
    """

    name: str
    batch_size: Optional[int]

    def with_(self, **changes: Any) -> Any:
        """A copy with some options changed."""
        return replace(self, **changes)  # type: ignore[type-var]

    def _search(self) -> Any:
        raise NotImplementedError

    def _checkpoint(self) -> Optional[Checkpoint]:
        return None

    def _solve(self, models: List[Model], limits: Limits, seed: Optional[int]) -> List[Result]:
        checkpoint = self._checkpoint()
        config = _core.PySolveConfig(
            search=self._search(),
            batch_size=self.batch_size,
            # The search takes whole seconds; a limit is rounded up so it is never cut short.
            time_limit=None if limits.time is None else math.ceil(limits.time),
            iteration_limit=limits.iterations,
            seed=seed,
        )
        solutions = _core.local_search(
            [m._native_problem() for m in models],
            config,
            None if checkpoint is None else str(checkpoint.path),
        )
        return [
            Result(
                status=_status(s.status),
                assignment=None if s.solution is None else list(s.solution),
                runtime=s.runtime,
                compile_time=s.compilation_runtime,
                iterations=s.iterations,
                search=self.name,
            )
            for s in solutions
        ]


def _load(checkpoint: Union[Checkpoint, str, "os.PathLike[str]"]) -> Checkpoint:
    return checkpoint if isinstance(checkpoint, Checkpoint) else Checkpoint.load(checkpoint)


@dataclass(frozen=True)
class NeuralPriorSearch(_LocalSearch):
    r"""Solves by local search guided by a trained network: at each iteration, part of the current
    assignment is destroyed and repaired from the network's predictions (its prior over the
    values).

    What problems a network accepts depends on the network: see its documentation in the Rust
    crate (``neural::consformer`` for ConsFormer).

    Args:
        checkpoint: The trained network, a :class:`~aicad.learning.Checkpoint` or the path of
            one.
        destroy: Which variables are repaired at each iteration: ``"random"`` ones, the ``"worst"``
            ones (those in the most violated constraints), ``"related"`` ones (the scopes of
            random constraints) or whole ``"unit"``\ s (the destroy units of the model, see
            :meth:`~aicad.Model.add_destroy_unit`, those of violated constraints first).
        destroy_fraction: The fraction of the variables repaired at each iteration.
        stochastic: Sample the values from the network's prediction instead of taking the most
            likely ones.
        temperature: Softens (above 1) or sharpens (below 1) the prediction when ``stochastic``.
        batch_size: How many problems are stepped together on the device; ``None`` puts them all in
            one batch. Batches run one after the other, each with the full limits. Use 1 to solve
            problems one at a time, as a deployment would.
    """

    checkpoint: Union[Checkpoint, str, "os.PathLike[str]"]
    destroy: str = "random"
    destroy_fraction: float = 1.0
    stochastic: bool = False
    temperature: float = 1.0
    batch_size: Optional[int] = None

    name = "neural-prior"

    def __post_init__(self) -> None:
        require_learning("NeuralPriorSearch")
        _check_search(self.destroy, self.destroy_fraction, self.batch_size)
        _check_temperature(self.temperature)

    def _checkpoint(self) -> Optional[Checkpoint]:
        return _load(self.checkpoint)

    def _search(self) -> Any:
        return _core.PySearch.NeuralPrior(
            destroy_kind=_DESTROY[self.destroy],
            destroy_fraction=self.destroy_fraction,
            stochastic=self.stochastic,
            temperature=self.temperature,
        )


@dataclass(frozen=True)
class NeuralPriorBPSearch(_LocalSearch):
    """Solves by local search guided by a trained network whose predictions are the prior of
    belief propagation on the MDDs of the constraints, which chooses the values.

    What problems a network accepts depends on the network: see its documentation in the Rust
    crate (``neural::consformer`` for ConsFormer).

    Args:
        checkpoint: The trained network, a :class:`~aicad.learning.Checkpoint` or the path of
            one.
        destroy: Which variables are repaired at each iteration; see :class:`NeuralPriorSearch`.
            ``"related"`` by default, which suits the refinement.
        destroy_fraction: The fraction of the variables repaired at each iteration.
        stochastic: Sample the values from the refined marginals instead of taking the most likely
            ones.
        bp_iterations: Rounds of belief propagation per iteration; the most rounds if
            ``bp_tolerance`` is positive.
        bp_tolerance: Stops belief propagation before ``bp_iterations`` rounds once no marginal
            moves by this much in a round, in total variation distance. ``0.0``, the default,
            runs every round.
        batch_size: How many problems are stepped together on the device; see
            :class:`NeuralPriorSearch`.
    """

    checkpoint: Union[Checkpoint, str, "os.PathLike[str]"]
    destroy: str = "related"
    destroy_fraction: float = 1.0
    stochastic: bool = False
    bp_iterations: int = 1
    bp_tolerance: float = 0.0
    batch_size: Optional[int] = None

    name = "neural-prior-bp"

    def __post_init__(self) -> None:
        require_learning("NeuralPriorBPSearch")
        _check_search(self.destroy, self.destroy_fraction, self.batch_size)
        if self.bp_iterations < 1:
            raise ValueError("bp_iterations must be at least 1")
        _check_tolerance(self.bp_tolerance)

    def _checkpoint(self) -> Optional[Checkpoint]:
        return _load(self.checkpoint)

    def _search(self) -> Any:
        return _core.PySearch.NeuralPriorBp(
            destroy_kind=_DESTROY[self.destroy],
            destroy_fraction=self.destroy_fraction,
            stochastic=self.stochastic,
            bp_iterations=self.bp_iterations,
            bp_tolerance=float(self.bp_tolerance),
        )


@dataclass(frozen=True)
class BeliefPropagationSearch(_LocalSearch):
    """Solves by local search that repairs with belief propagation on the MDDs of the constraints,
    starting from uniform probabilities. It needs no network and runs on the CPU only, and the
    problems of a batch may have different sizes.

    Args:
        destroy: Which variables are repaired at each iteration; see :class:`NeuralPriorSearch`.
        destroy_fraction: The fraction of the variables repaired at each iteration.
        stochastic: Sample the values from the marginals instead of taking the most likely ones.
            Uniform probabilities tie everywhere, so this is what lets the search move.
        bp_iterations: Rounds of belief propagation per iteration; the most rounds if
            ``bp_tolerance`` is positive.
        bp_tolerance: Stops belief propagation before ``bp_iterations`` rounds once no marginal
            moves by this much in a round, in total variation distance. ``0.0``, the default,
            runs every round.
        batch_size: How many problems are stepped together; see :class:`NeuralPriorSearch`.
    """

    destroy: str = "random"
    destroy_fraction: float = 1.0
    stochastic: bool = True
    bp_iterations: int = 1
    bp_tolerance: float = 0.0
    batch_size: Optional[int] = None

    name = "bp"

    def __post_init__(self) -> None:
        _check_search(self.destroy, self.destroy_fraction, self.batch_size)
        if self.bp_iterations < 1:
            raise ValueError("bp_iterations must be at least 1")
        _check_tolerance(self.bp_tolerance)

    def _search(self) -> Any:
        return _core.PySearch.BeliefPropagation(
            destroy_kind=_DESTROY[self.destroy],
            destroy_fraction=self.destroy_fraction,
            stochastic=self.stochastic,
            bp_iterations=self.bp_iterations,
            bp_tolerance=float(self.bp_tolerance),
        )


@dataclass(frozen=True)
class NeuralRelaxedMddSearch(_LocalSearch):
    """Solves by local search in a relaxed MDD of the whole problem, compiled once per problem with
    at most ``width`` nodes per layer, with the predictions of a trained network. The paths of the
    diagram are the assignments the search can move to, every solution among them; the network's
    probabilities are the distribution over them. At each iteration, part of the assignment is
    destroyed and a path is drawn edge by edge, each edge in proportion to the probability of its
    value; the variables not destroyed keep their values unless the path reaches a node without an
    edge for them. ``temperature`` softens the distribution to explore more paths, and a wider
    diagram holds fewer paths that are not solutions.

    A diagram without any path proves its problem infeasible, and a path of exact nodes is a
    solution: both are reported before the first iteration.

    What problems a network accepts depends on the network: see its documentation in the Rust
    crate (``neural::consformer`` for ConsFormer).

    Args:
        checkpoint: The trained network, a :class:`~aicad.learning.Checkpoint` or the path of
            one.
        destroy: Which variables are repaired at each iteration; see :class:`NeuralPriorSearch`.
        destroy_fraction: The fraction of the variables repaired at each iteration.
        width: The largest number of nodes of a layer of the relaxed MDD, at least 1.
        temperature: Softens (above 1) or sharpens (below 1) the network's prediction before it
            weights the paths.
        max_passes: The most passes of the refinement that compiles each diagram, as in
            :meth:`aicad.Compiler.compile`; ``None`` refines to the fix point. The later passes
            tighten a diagram little for what they cost.
        split: How the refinement that compiles each diagram splits nodes, as the ``split`` of
            :class:`aicad.Compiler`: ``"then_merge"`` (the default), ``"most_parents"`` or
            ``"spread_states"``.
        order: The order of the layers of each diagram: ``"auto"`` (the default, the order
            :class:`aicad.Compiler` chooses), or a sequence of variables (or their indices) from
            the first layer to the last. A sequence applies to every problem of the search and must
            list each of its variables once (the variables in no constraint, which have no layer,
            are skipped); a problem it does not suit makes :func:`aicad.local_search` raise
            ``ValueError``. The order decides what a diagram of a given width can capture: for
            constraints on rows of a grid, an order that finishes each row before the next keeps
            the count of the row exactly, where an order that interleaves the rows has to merge
            those counts away.
        compile_limits: Bounds the compilation of each diagram (:class:`aicad.CompileLimits`).
            A compilation that reaches a limit keeps the diagram built so far, still a valid
            relaxation, and the search uses it. The compilation time counts in the ``runtime``
            and ``compile_time`` of the result, and in the time limit of the search.
        batch_size: How many problems are stepped together on the device; see
            :class:`NeuralPriorSearch`.
    """

    checkpoint: Union[Checkpoint, str, "os.PathLike[str]"]
    destroy: str = "related"
    destroy_fraction: float = 1.0
    width: int = 1
    temperature: float = 1.0
    max_passes: Optional[int] = None
    compile_limits: Optional[CompileLimits] = None
    batch_size: Optional[int] = None
    split: str = "then_merge"
    order: Union[str, Sequence[Union[Var, int]]] = "auto"

    name = "neural-relaxed-mdd"

    def __post_init__(self) -> None:
        require_learning("NeuralRelaxedMddSearch")
        _check_search(self.destroy, self.destroy_fraction, self.batch_size)
        if isinstance(self.width, bool) or operator.index(self.width) < 1:
            raise ValueError(f"width must be an integer of at least 1, got {self.width!r}")
        _check_temperature(self.temperature)
        _passes(self.max_passes)
        _split_heuristic(self.split)
        _search_order(self.order)
        if self.compile_limits is not None and not isinstance(self.compile_limits, CompileLimits):
            raise TypeError(
                f"compile_limits must be a CompileLimits, got {type(self.compile_limits).__name__}"
            )

    def _checkpoint(self) -> Optional[Checkpoint]:
        return _load(self.checkpoint)

    def _search(self) -> Any:
        limits = self.compile_limits
        return _core.PySearch.NeuralRelaxedMdd(
            destroy_kind=_DESTROY[self.destroy],
            destroy_fraction=self.destroy_fraction,
            width=self.width,
            max_passes=self.max_passes,
            compile_time_limit=None if limits is None else limits.time_limit,
            compile_node_limit=None if limits is None else limits.node_limit,
            temperature=float(self.temperature),
            split=_split_heuristic(self.split),
            order=_search_order(self.order),
        )


def _search_order(order: Union[str, Sequence[Union[Var, int]]]) -> Optional[List[int]]:
    """The order of the layers of a relaxed MDD, as the native search takes it: ``None`` for the
    automatic order, the variable indices otherwise. Refuses what is not an order of distinct
    variables; whether it suits a problem is checked when the search starts."""
    if isinstance(order, str):
        if order != "auto":
            raise ValueError(f"order must be 'auto' or a sequence of variables, got {order!r}")
        return None
    indices = []
    for v in order:
        if isinstance(v, bool):
            raise TypeError(f"order lists {v!r}, not a variable")
        index = v.index if isinstance(v, Var) else operator.index(v)
        if index < 0:
            raise ValueError(f"order lists the negative index {index}")
        indices.append(index)
    if len(set(indices)) != len(indices):
        raise ValueError("order lists a variable twice")
    return indices


Search = Union[
    NeuralPriorSearch, NeuralPriorBPSearch, BeliefPropagationSearch, NeuralRelaxedMddSearch
]
_SEARCHES = (
    NeuralPriorSearch, NeuralPriorBPSearch, BeliefPropagationSearch, NeuralRelaxedMddSearch
)


@overload
def local_search(
    problems: Model,
    search: Search,
    limits: Optional[Limits] = ...,
    *,
    seed: Optional[int] = ...,
) -> Result: ...


@overload
def local_search(
    problems: Sequence[Model],
    search: Search,
    limits: Optional[Limits] = ...,
    *,
    seed: Optional[int] = ...,
) -> List[Result]: ...


def local_search(
    problems: Union[Model, Sequence[Model]],
    search: Search,
    limits: Optional[Limits] = None,
    *,
    seed: Optional[int] = None,
) -> Union[Result, List[Result]]:
    """Runs a local search on a model, or on a list of models, and returns a :class:`Result` for
    each.

    Args:
        problems: A model, giving one result, or a list of models, giving a list of results in the
            same order.
        search: How the search repairs: :class:`NeuralPriorSearch`, :class:`NeuralPriorBPSearch`,
            :class:`BeliefPropagationSearch` or :class:`NeuralRelaxedMddSearch`, with their
            settings.
        limits: When to stop, per problem. No limit by default: a search that finds no solution
            then runs forever.
        seed: Makes the run reproducible: it seeds the search and every other source of randomness
            (as :func:`aicad.set_seed` does). Unset, the run follows the current state of those.
    """
    if not isinstance(search, _SEARCHES):
        raise TypeError(
            "search must be a NeuralPriorSearch, a NeuralPriorBPSearch, a "
            f"BeliefPropagationSearch or a NeuralRelaxedMddSearch, got {search!r}"
        )
    limits = Limits() if limits is None else limits
    single = isinstance(problems, Model)
    models = [problems] if isinstance(problems, Model) else list(problems)
    for m in models:
        if not isinstance(m, Model):
            raise TypeError(f"expected a Model, got {m!r}")
    if not models:
        return []
    if seed is not None:
        # The destroy choices and the sampling follow `seed` directly; the network uses the
        # process-wide generators, which this seeds too.
        set_seed(seed)
    results = search._solve(models, limits, seed)
    return results[0] if single else results
