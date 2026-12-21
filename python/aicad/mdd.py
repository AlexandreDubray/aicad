"""Compiling a model into a multi-valued decision diagram (MDD).

>>> import aicad as ac
>>> m = ac.Model()
>>> x = m.int_vars(3, domain=range(3))
>>> m.add(ac.all_different(x))
>>> mdd = ac.Compiler(m).compile()
>>> mdd.count()
6
"""

from __future__ import annotations

import dataclasses
import enum
import math
import operator
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple, Union

from . import _core
from .errors import ModelError
from .model import Model, Var

__all__ = ["Compiler", "CompileLimits", "MDD", "StopReason"]

_USIZE_MAX = 2**64 - 1

_MERGE = {
    "less_relaxed": _core.PyMergeHeuristic.LessRelaxed,
    "most_likely": _core.PyMergeHeuristic.MostLikely,
    "state_similarity": _core.PyMergeHeuristic.StateSimilarity,
}


_SPLIT = {
    "then_merge": _core.PySplitHeuristic.ThenMerge,
    "most_parents": _core.PySplitHeuristic.MostParents,
    "spread_states": _core.PySplitHeuristic.SpreadStates,
}


def _merge_heuristic(name: str) -> Any:
    try:
        return _MERGE[name]
    except KeyError:
        raise ValueError(f"merge must be one of {sorted(_MERGE)}, got {name!r}") from None


def _split_heuristic(name: str) -> Any:
    try:
        return _SPLIT[name]
    except KeyError:
        raise ValueError(f"split must be one of {sorted(_SPLIT)}, got {name!r}") from None


def _ordering(order: Union[str, Sequence[Union[Var, int]]], model: Model) -> Any:
    if isinstance(order, str):
        if order != "auto":
            raise ValueError(f"order must be 'auto' or a sequence of variables, got {order!r}")
        return _core.PyOrderingHeuristic.MinDomMaxLinked()
    indices = [v.index if isinstance(v, Var) else operator.index(v) for v in order]
    if sorted(indices) != sorted(set(indices)) or any(
        not 0 <= i < model.num_vars for i in indices
    ):
        raise ModelError("order must list distinct variables of the model")
    return _core.PyOrderingHeuristic.Custom(indices)


def _passes(max_passes: Optional[int]) -> Optional[int]:
    """``max_passes`` checked: ``None`` (no limit) or an integer of at least 1."""
    if max_passes is None:
        return None
    max_passes = operator.index(max_passes)
    if max_passes < 1:
        raise ValueError(f"max_passes must be at least 1, got {max_passes}")
    return max_passes


@dataclass(frozen=True)
class CompileLimits:
    """Limits on one compilation or refinement: whichever is reached first stops it.

    Built from no limit, one limit at a time:

    >>> import aicad as ac
    >>> limits = ac.CompileLimits().with_time_limit(10).with_node_limit(100_000)
    >>> limits.time_limit, limits.node_limit
    (10.0, 100000)

    A compilation that reaches a limit stops and returns the diagram it has built so far. That
    diagram is a valid relaxation: every solution is still a path, but some paths may not be
    solutions, even without a ``width``. :attr:`MDD.is_exact` and :attr:`MDD.stop_reason` tell,
    and :meth:`MDD.refine` continues from it.

    The limits are checked between the steps of the compilation, which are never cut in the
    middle: the time can go over by the length of one step, and the number of nodes by what one
    step adds. Each call has its own limits: the time is counted from the start of the call.
    """

    time_limit: Optional[float] = None  #: wall-clock seconds
    node_limit: Optional[int] = None  #: nodes of the whole diagram, the root and the sink included

    def __post_init__(self) -> None:
        if self.time_limit is not None:
            time = float(self.time_limit)
            if not (time > 0 and math.isfinite(time)):
                raise ValueError(
                    f"the time limit must be a positive number of seconds, got {self.time_limit!r}"
                )
            object.__setattr__(self, "time_limit", time)
        if self.node_limit is not None:
            nodes = operator.index(self.node_limit)
            if nodes < 1:
                raise ValueError(f"the node limit must be at least 1, got {self.node_limit!r}")
            object.__setattr__(self, "node_limit", nodes)

    def with_time_limit(self, seconds: float) -> "CompileLimits":
        """The same limits, with at most ``seconds`` of wall-clock time."""
        return dataclasses.replace(self, time_limit=seconds)

    def with_node_limit(self, nodes: int) -> "CompileLimits":
        """The same limits, with at most ``nodes`` nodes in the diagram."""
        return dataclasses.replace(self, node_limit=nodes)


class StopReason(str, enum.Enum):
    """Why a compilation or a refinement stopped before its end (:attr:`MDD.stop_reason`)."""

    TIME_LIMIT = "time limit"  #: the time limit of its :class:`CompileLimits` was reached
    NODE_LIMIT = "node limit"  #: the diagram went over the node limit
    INTERRUPTED = "interrupted"  #: Ctrl-C during :meth:`MDD.refine`, which raised ``KeyboardInterrupt``


def _limit_arguments(limits: Optional[CompileLimits]) -> Any:
    """The keyword arguments of the native compilation for ``limits``."""
    if limits is None:
        return {}
    if not isinstance(limits, CompileLimits):
        raise TypeError(f"limits must be a CompileLimits, got {type(limits).__name__}")
    return {"time_limit": limits.time_limit, "node_limit": limits.node_limit}


class Compiler:
    """Compiles a model into decision diagrams.

    The compiler is made for a model and the heuristics that drive the compilation; it then hands
    out diagrams, as exact or as relaxed as asked: :meth:`compile`. It works on the model as it is
    when the compiler is created. Each diagram is independent of the others and can be refined
    further (:meth:`MDD.refine`) until it is frozen (:meth:`MDD.freeze`).

    >>> import aicad as ac
    >>> m = ac.Model()
    >>> x = m.int_vars(3, domain=range(3))
    >>> m.add(ac.all_different(x))
    >>> mdd = ac.Compiler(m).compile()
    >>> mdd.count()
    6

    Args:
        model: The model to compile.
        order: ``"auto"`` to let the compiler choose the order of the layers, or a sequence
            listing the variables from the first layer to the last.
        merge: How the nodes of a layer that is too wide are merged: ``"state_similarity"``
            (the default), ``"less_relaxed"`` or ``"most_likely"``. Only used by relaxed diagrams.
        split: How a node is split when its layer cannot hold a node for every class of its
            parent edges (the edges that bring the same states). ``"then_merge"`` (the default)
            gives every class a node, then merges the layer back to the width with ``merge``.
            ``"most_parents"`` and ``"spread_states"`` give a node only to as many classes as the
            layer has room for, and leave the others on the split node: the classes with the
            most parent edges, or classes spread over the range of states. They merge nothing,
            are faster on wide layers, and give a different diagram. Only used by relaxed
            diagrams.
        constraints: Compile only these constraints, given as positions in ``model.constraints``.
            By default all of them. Only the variables in their scope get a layer.
    """

    def __init__(
        self,
        model: Model,
        *,
        order: Union[str, Sequence[Union[Var, int]]] = "auto",
        merge: str = "state_similarity",
        split: str = "then_merge",
        constraints: Optional[Sequence[int]] = None,
    ) -> None:
        if constraints is not None:
            constraints = [operator.index(c) for c in constraints]
            if any(not 0 <= c < model.num_constraints for c in constraints):
                raise ModelError("constraints must be positions in model.constraints")
        self._model = model.copy()
        self._ordering = _ordering(order, model)
        self._merge = _merge_heuristic(merge)
        self._split = _split_heuristic(split)
        self._constraints = constraints
        self._native = _core.Compiler(model._native_problem())

    @property
    def model(self) -> Model:
        """The model this compiler was made for, as it was then."""
        return self._model

    def compile(
        self,
        width: Optional[int] = None,
        max_passes: Optional[int] = None,
        limits: Optional[CompileLimits] = None,
    ) -> "MDD":
        """A new diagram of the model.

        Without ``width`` the diagram is exact: its paths are exactly the solutions of the model.
        **An exact diagram can grow without bound and fill the memory**, so give a ``width`` for
        models whose size you do not know, or ``limits``.

        With ``width``, the diagram is relaxed: no layer has more than ``width`` nodes, and every
        solution of the model is still a path, but some paths are not solutions.

        ``max_passes`` is the most passes that the refinement makes (a pass visits every layer
        once); by default it goes on until nothing more can be split. The later passes tighten a
        diagram little for what they cost, so a limit trades a looser diagram, still a valid
        relaxation, for time. At least 1.

        ``limits`` bounds the time and the size of the compilation (see :class:`CompileLimits`).
        When one is reached, the diagram built so far is returned: a valid relaxation, which
        :attr:`MDD.stop_reason` explains and :meth:`MDD.refine` can continue.

        The compilation can be stopped with Ctrl-C, which raises ``KeyboardInterrupt``. It does
        not hold the GIL, so other threads run meanwhile; Python only handles Ctrl-C in the main
        thread, so a compilation in another thread is stopped by ``limits`` only.

        >>> import aicad as ac
        >>> m = ac.Model()
        >>> x = m.int_vars(8, domain=range(8))
        >>> m.add(ac.all_different(x))
        >>> mdd = ac.Compiler(m).compile(limits=ac.CompileLimits().with_node_limit(50))
        >>> mdd.is_exact, mdd.stop_reason
        (False, <StopReason.NODE_LIMIT: 'node limit'>)
        >>> mdd.refine()
        >>> mdd.is_exact, mdd.count()
        (True, 40320)
        """
        if width is not None:
            width = operator.index(width)
            if width < 1:
                raise ValueError(f"width must be at least 1, got {width}")
        max_passes = _passes(max_passes)
        native = self._native.compile(
            constraints=self._constraints,
            max_width=_USIZE_MAX if width is None else width,
            pyordering=self._ordering,
            pymerge=self._merge,
            pysplit=self._split,
            max_passes=max_passes,
            **_limit_arguments(limits),
        )
        return MDD(self._model, native, width)

    def __repr__(self) -> str:
        return f"Compiler({self._model!r})"


class MDD:
    """A compiled diagram. Returned by :meth:`Compiler.compile`.

    Each layer branches on one variable; a path from the root to the sink assigns every variable
    in the diagram. In an exact diagram the paths are the solutions, in a relaxed one they are a
    superset of them: use :meth:`Model.check` to know whether a path is a solution.
    """

    def __init__(self, model: Model, native: Any, width: Optional[int]) -> None:
        self._model = model
        self._native = native
        self._width = width

    @property
    def model(self) -> Model:
        """The model this diagram was compiled from, as it was when compiled."""
        return self._model

    @property
    def width(self) -> Optional[int]:
        """The width bound of its last compilation or refinement, ``None`` for none. A diagram
        without a width bound is exact unless a limit stopped it: see :attr:`is_exact`."""
        return self._width

    @property
    def is_unsat(self) -> bool:
        """Whether the model is proved to have no solution. A relaxed diagram can prove it too."""
        return bool(self._native.is_unsat())

    def refine(
        self,
        width: Optional[int] = None,
        max_passes: Optional[int] = None,
        limits: Optional[CompileLimits] = None,
    ) -> None:
        """Tightens the diagram in place, up to ``width`` nodes per layer (``None``: exact).

        A diagram compiled with a small width can be refined step by step, each step keeping the
        solutions and removing paths that are not. Refining to a width below the current one
        merges nodes again, giving a looser diagram. Fails on a frozen diagram.

        ``max_passes`` and ``limits`` bound this refinement, as in :meth:`Compiler.compile`,
        and are chosen at each call: many passes to a small width, then few to a large one.

        Ctrl-C stops the refinement and raises ``KeyboardInterrupt``. The diagram is then left as
        the refinement had made it, a valid relaxation, with :attr:`stop_reason`
        :attr:`StopReason.INTERRUPTED`, and can be refined again.
        """
        if self.is_frozen:
            raise RuntimeError("this diagram is frozen and cannot be refined")
        if width is not None:
            width = operator.index(width)
            if width < 1:
                raise ValueError(f"width must be at least 1, got {width}")
        arguments = _limit_arguments(limits)
        self._width = width
        self._native.refine(
            _USIZE_MAX if width is None else width,
            _USIZE_MAX if max_passes is None else _passes(max_passes),
            **arguments,
        )

    @property
    def is_exact(self) -> bool:
        """Whether the paths are exactly the solutions: no node of the diagram is relaxed.

        A diagram compiled without ``width`` is exact, unless a limit stopped its compilation (see
        :attr:`stop_reason`). One compiled with a ``width`` is usually not, but can be when the
        width was large enough.
        """
        return bool(self._native.is_exact())

    @property
    def stop_reason(self) -> Optional[StopReason]:
        """Why the last compilation or refinement of the diagram stopped before its end, or
        ``None`` if it ran to its end."""
        reason = self._native.stop_reason()
        return None if reason is None else StopReason(reason)

    def freeze(self) -> "MDD":
        """Drops what only refining needs and keeps the diagram. Returns the diagram itself.

        A diagram that can still be refined keeps its compilation alive: the constraints, their
        properties and the heuristics, which is often most of the memory. Freeze it once it is
        tight enough. Everything but :meth:`refine` keeps working, and freezing twice does nothing.
        """
        self._native.freeze()
        return self

    @property
    def is_frozen(self) -> bool:
        """Whether :meth:`freeze` was called: the diagram cannot be refined any more."""
        return bool(self._native.is_frozen())

    def count(self) -> int:
        """The number of paths. For an exact diagram, the number of solutions of the model.

        For a relaxed one it is an upper bound on that number. 0 when the model is unsatisfiable.
        """
        return int(self._native.count_solutions())

    @property
    def scope(self) -> List[Var]:
        """The variables the diagram branches on, in the order they were declared.

        All the variables of the model unless some are in no compiled constraint: they have no
        layer, and :meth:`solution` and :meth:`sample` give them the first value of their domain.
        """
        variables = self._model.variables
        return [variables[index] for index in self._native.scope()]

    def solution(self) -> Optional[List[int]]:
        """A solution read off the diagram, as one value per variable of the model, or ``None``.

        The solution is a path of exact nodes, so it satisfies the compiled constraints. An
        exact diagram has one whenever the model is satisfiable. A relaxed diagram may hold
        solutions that this does not find: ``None`` proves nothing unless :attr:`is_unsat`.
        """
        found = None if self.is_unsat else self._native.get_solution(False)
        return None if found is None else self._assignment(found)

    def sample(self, n: int = 1) -> List[List[int]]:
        """``n`` paths drawn at random, as one value per variable of the model.

        In an exact diagram every solution is equally likely to be drawn. A path of a relaxed
        diagram is not necessarily a solution: check it with :meth:`Model.check`. Call
        :func:`aicad.set_seed` first to make them reproducible. Empty if the model is
        unsatisfiable.
        """
        if self.is_unsat:
            return []
        return [
            self._assignment(self._native.get_solution(True)) for _ in range(operator.index(n))
        ]

    # --- optimisation --- #

    def _sign(self) -> int:
        """1 if the model minimises its objective, -1 if it maximises it."""
        objective = self._model._objective
        if objective is None:
            raise ModelError("the model has no objective: see Model.minimize")
        return objective[1]

    @property
    def bound(self) -> Optional[int]:
        """The bound on the objective: the diagram keeps the solutions at least as good. The value
        of the best solution found by the compilation (:meth:`best_solution`), or one given with
        :meth:`set_bound`; ``None`` before either. Fails on a frozen diagram.

        The bound is "at least as good", not "better": once an exact diagram is compiled, it
        holds exactly the optimal solutions.

        >>> import aicad as ac
        >>> m = ac.Model()
        >>> x = m.int_vars(5, domain=range(1, 4))
        >>> m.add(ac.not_equal(x[i], x[(i + 1) % 5]) for i in range(5))
        >>> m.minimize(sum(x))
        >>> mdd = ac.Compiler(m).compile()
        >>> mdd.bound, mdd.is_optimal, mdd.count()
        (9, True, 10)
        """
        sign = self._sign()
        bound = self._native.bound()
        return None if bound is None else sign * bound

    def set_bound(self, bound: int) -> None:
        """Tightens the bound on the objective to ``bound`` if it is better than the current one,
        and removes the paths it rules out. The bound never gets worse: what a tighter bound
        removed cannot come back. Use it to share a bound found elsewhere. If no solution is that
        good, the diagram becomes unsatisfiable."""
        self._native.set_bound(self._sign() * operator.index(bound))

    @property
    def dual_bound(self) -> Optional[int]:
        """A bound that no solution beats: the value of the best path of the diagram, whether it is
        a solution or not (a lower bound when minimising, an upper bound when maximising).
        ``None`` if the model is unsatisfiable."""
        sign = self._sign()
        bound = self._native.dual_bound()
        return None if bound is None else sign * bound

    def best_solution(self) -> Optional[Tuple[int, List[int]]]:
        """The best solution found by the compilation, as its value and one value per variable
        of the model, or ``None``."""
        sign = self._sign()
        found = self._native.best_solution()
        if found is None:
            return None
        value, assignment = found
        return sign * value, list(assignment)

    @property
    def is_optimal(self) -> bool:
        """Whether :meth:`best_solution` is proved optimal: its value is the :attr:`dual_bound`.
        Always the case once an exact diagram is compiled."""
        self._sign()
        return bool(self._native.is_optimal())

    def _assignment(self, found: Any) -> List[int]:
        """The assignment of the model for a path given as ``(values, variable indices)``."""
        values, indices = found
        assignment = [self._model.domain(v)[0] for v in self._model.variables]
        for index, value in zip(indices, values):
            assignment[index] = value
        return assignment

    @property
    def widths(self) -> List[int]:
        """The number of nodes of each layer, from the root to the sink (which is a layer)."""
        return [self._native.number_nodes_in_layer(i) for i in range(self._native.number_layers())]

    @property
    def num_layers(self) -> int:
        """The number of layers, the sink's included."""
        return int(self._native.number_layers())

    def to_dot(self) -> str:
        """The diagram in Graphviz's DOT format."""
        return str(self._native.as_graphviz())

    def __repr__(self) -> str:
        if self.is_exact:
            kind = "exact"
        elif self._width is None:
            kind = "relaxed"
        else:
            kind = f"relaxed, width {self._width}"
        reason = self.stop_reason
        stopped = "" if reason is None else f", stopped by {reason.value}"
        return f"MDD({kind}{stopped}, {self.num_layers} layers)"
