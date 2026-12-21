"""Modelling: variables, constraints and the :class:`Model` that holds them.

A model is plain Python data. It records the variables and constraints added to it and builds the
native problem only when something needs it (compiling, solving, training, checking an
assignment). The consequences are that a model can be extended after it has been compiled, copied,
and pickled, and that every mistake in it is reported as a :class:`~aicad.ModelError` when the
constraint is built, instead of as a failure somewhere in the native code.

Variables have no names: a :class:`Var` is a handle returned by the model, and an assignment is a
list of values in the order in which the variables were created.

>>> import aicad as ac
>>> m = ac.Model()
>>> x = m.int_vars(3, domain=range(1, 4))
>>> m.add(ac.all_different(x))
>>> m.check([1, 2, 3]), m.check([1, 1, 3])
(True, False)
"""

from __future__ import annotations

import itertools
import operator
from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from . import _core
from .errors import ModelError

__all__ = [
    "Model",
    "Var",
    "LinearExpr",
    "cost",
    "Constraint",
    "all_different",
    "not_equal",
    "equal",
    "among",
    "at_least",
    "sum_equals",
    "gcc",
    "regular",
    "table",
    "disjunctive",
]

_model_ids = itertools.count()


class Var:
    """A decision variable of a model. Created by :class:`Model`, never directly.

    ``var.index`` is its position in an assignment.
    """

    __slots__ = ("index", "_owner")

    def __init__(self, index: int, owner: int) -> None:
        self.index = index
        self._owner = owner

    def __repr__(self) -> str:
        return f"Var({self.index})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Var):
            return NotImplemented
        return self.index == other.index and self._owner == other._owner

    def __hash__(self) -> int:
        return hash((self.index, self._owner))

    def __getstate__(self) -> Tuple[int, int]:
        return (self.index, self._owner)

    def __setstate__(self, state: Tuple[int, int]) -> None:
        self.index, self._owner = state

    # Arithmetic builds a LinearExpr, for the objective (see Model.minimize).

    def _expr(self) -> "LinearExpr":
        return LinearExpr({self: 1})

    def __add__(self, other: Any) -> "LinearExpr":
        return self._expr() + other

    def __radd__(self, other: Any) -> "LinearExpr":
        return self._expr() + other

    def __sub__(self, other: Any) -> "LinearExpr":
        return self._expr() - other

    def __rsub__(self, other: Any) -> "LinearExpr":
        return other - self._expr()

    def __neg__(self) -> "LinearExpr":
        return -self._expr()

    def __mul__(self, other: Any) -> "LinearExpr":
        return self._expr() * other

    def __rmul__(self, other: Any) -> "LinearExpr":
        return self._expr() * other


# --------------------------------------------------------------------------------------------
# Objective expressions
# --------------------------------------------------------------------------------------------


class LinearExpr:
    """A separable expression: a constant plus one cost per variable, built with ``+``, ``-``,
    ``*`` by an integer, and :func:`cost`. The objective of :meth:`Model.minimize`.

    The cost of a variable is linear (``3 * x``), a table of one cost per value
    (``cost(x, {0: 5, 1: 2})``), or the sum of both. ``sum()`` works on variables and expressions.

    >>> import aicad as ac
    >>> m = ac.Model()
    >>> x = m.int_vars(3, domain=range(3))
    >>> obj = sum(w * v for w, v in zip([1, 2, 3], x)) + 5
    >>> obj.value([2, 1, 0])
    9
    """

    __slots__ = ("_linear", "_tables", "_constant")

    def __init__(
        self,
        linear: Optional[Mapping[Var, int]] = None,
        tables: Optional[Mapping[Var, Mapping[int, int]]] = None,
        constant: int = 0,
    ) -> None:
        self._linear: Dict[Var, int] = dict(linear or {})
        self._tables: Dict[Var, Dict[int, int]] = {v: dict(t) for v, t in (tables or {}).items()}
        self._constant = constant

    @staticmethod
    def _of(value: Any) -> Optional["LinearExpr"]:
        """``value`` as an expression, or ``None`` if it is not one."""
        if isinstance(value, LinearExpr):
            return value
        if isinstance(value, Var):
            return value._expr()
        try:
            return LinearExpr(constant=operator.index(value))
        except TypeError:
            return None

    def __add__(self, other: Any) -> "LinearExpr":
        right = LinearExpr._of(other)
        if right is None:
            return NotImplemented
        result = LinearExpr(self._linear, self._tables, self._constant + right._constant)
        for v, w in right._linear.items():
            result._linear[v] = result._linear.get(v, 0) + w
        for v, table in right._tables.items():
            mine = result._tables.setdefault(v, {})
            for value, c in table.items():
                mine[value] = mine.get(value, 0) + c
        return result

    def __radd__(self, other: Any) -> "LinearExpr":
        return self + other

    def __neg__(self) -> "LinearExpr":
        return self * -1

    def __sub__(self, other: Any) -> "LinearExpr":
        right = LinearExpr._of(other)
        if right is None:
            return NotImplemented
        return self + (-right)

    def __rsub__(self, other: Any) -> "LinearExpr":
        left = LinearExpr._of(other)
        if left is None:
            return NotImplemented
        return left + (-self)

    def __mul__(self, other: Any) -> "LinearExpr":
        if isinstance(other, (Var, LinearExpr)):
            raise TypeError(
                "an objective is a sum of costs of one variable each: variables cannot be multiplied"
            )
        try:
            k = operator.index(other)
        except TypeError:
            return NotImplemented
        return LinearExpr(
            {v: k * w for v, w in self._linear.items()},
            {v: {value: k * c for value, c in t.items()} for v, t in self._tables.items()},
            k * self._constant,
        )

    def __rmul__(self, other: Any) -> "LinearExpr":
        return self * other

    @property
    def variables(self) -> List[Var]:
        """The variables with a cost, in the order of the model."""
        return sorted(set(self._linear) | set(self._tables), key=lambda v: v.index)

    @property
    def constant(self) -> int:
        return self._constant

    def value(self, assignment: Sequence[int]) -> int:
        """The value of the expression for ``assignment``, one value per variable of the model."""
        total = self._constant
        for v, w in self._linear.items():
            total += w * assignment[v.index]
        for v, table in self._tables.items():
            value = assignment[v.index]
            if value not in table:
                raise ModelError(f"the cost of {v} has no entry for the value {value}")
            total += table[value]
        return total

    def __repr__(self) -> str:
        terms = [f"{w}*{v}" for v, w in self._linear.items()]
        terms += [f"cost({v}, {t})" for v, t in self._tables.items()]
        return " + ".join(terms + [str(self._constant)])


def cost(var: Var, costs: Mapping[int, int]) -> LinearExpr:
    """The cost ``costs[value]`` of the value taken by ``var``: a term of an objective that is
    not linear. ``costs`` must give a cost for every value of the domain of ``var``.

    >>> import aicad as ac
    >>> m = ac.Model()
    >>> x = m.int_var(range(3))
    >>> ac.cost(x, {0: 4, 1: 0, 2: 9}).value([1])
    0
    """
    if not isinstance(var, Var):
        raise ModelError(f"cost: expected a variable created by a Model, got {var!r}")
    table = {operator.index(value): operator.index(c) for value, c in costs.items()}
    return LinearExpr(tables={var: table})


# --------------------------------------------------------------------------------------------
# Constraints
# --------------------------------------------------------------------------------------------


class Constraint:
    """A constraint, built by one of the functions below and added with :meth:`Model.add`.

    ``scope`` is the tuple of variables it constrains.
    """

    scope: Tuple[Var, ...]

    def _apply(self, native: Any) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


def _variables(variables: Iterable[Var], what: str, *, distinct: bool = False) -> Tuple[Var, ...]:
    scope = tuple(variables)
    for v in scope:
        if not isinstance(v, Var):
            raise ModelError(f"{what}: expected variables created by a Model, got {v!r}")
    if len({v._owner for v in scope}) > 1:
        raise ModelError(f"{what}: the variables come from different models")
    if distinct and len(set(scope)) != len(scope):
        raise ModelError(f"{what}: a variable appears more than once in the scope")
    return scope


def _ints(values: Iterable[Any], what: str) -> Tuple[int, ...]:
    try:
        return tuple(operator.index(v) for v in values)
    except TypeError:
        raise ModelError(f"{what}: values must be integers") from None


def _count(value: Any, what: str) -> int:
    try:
        n = operator.index(value)
    except TypeError:
        raise ModelError(f"{what} must be an integer, got {value!r}") from None
    if n < 0:
        raise ModelError(f"{what} must be non-negative, got {n}")
    return n


def _idx(scope: Sequence[Var]) -> List[int]:
    return [v.index for v in scope]


@dataclass(frozen=True)
class _AllDifferent(Constraint):
    scope: Tuple[Var, ...]

    def _apply(self, native: Any) -> None:
        native.add_all_different(_idx(self.scope))


@dataclass(frozen=True)
class _NotEqual(Constraint):
    x: Var
    y: Var

    @property
    def scope(self) -> Tuple[Var, ...]:  # type: ignore[override]
        return (self.x, self.y)

    def _apply(self, native: Any) -> None:
        native.add_not_equals(self.x.index, self.y.index)


@dataclass(frozen=True)
class _Equal(Constraint):
    x: Var
    value: int

    @property
    def scope(self) -> Tuple[Var, ...]:  # type: ignore[override]
        return (self.x,)

    def _apply(self, native: Any) -> None:
        native.add_equal(self.x.index, self.value)


@dataclass(frozen=True)
class _Among(Constraint):
    scope: Tuple[Var, ...]
    values: Tuple[int, ...]
    lb: int
    ub: int

    def _apply(self, native: Any) -> None:
        native.add_among(_idx(self.scope), list(self.values), self.lb, self.ub)


@dataclass(frozen=True)
class _AtLeast(Constraint):
    scope: Tuple[Var, ...]
    values: Tuple[int, ...]
    lb: int

    def _apply(self, native: Any) -> None:
        native.add_at_least(_idx(self.scope), list(self.values), self.lb)


@dataclass(frozen=True)
class _SumEquals(Constraint):
    scope: Tuple[Var, ...]
    target: int

    def _apply(self, native: Any) -> None:
        native.add_sum(_idx(self.scope), self.target)


@dataclass(frozen=True)
class _Gcc(Constraint):
    scope: Tuple[Var, ...]
    bounds: Tuple[Tuple[int, int, int], ...]

    def _apply(self, native: Any) -> None:
        native.add_gcc(_idx(self.scope), list(self.bounds))


@dataclass(frozen=True)
class _Regular(Constraint):
    scope: Tuple[Var, ...]
    transitions: Tuple[Tuple[Optional[int], ...], ...]
    initial_state: int
    accepting_states: Tuple[int, ...]

    def _apply(self, native: Any) -> None:
        native.add_regular(
            _idx(self.scope),
            [list(row) for row in self.transitions],
            self.initial_state,
            list(self.accepting_states),
        )


@dataclass(frozen=True)
class _Table(Constraint):
    scope: Tuple[Var, ...]
    tuples: Tuple[Tuple[int, ...], ...]

    def _apply(self, native: Any) -> None:
        native.add_table(_idx(self.scope), [list(t) for t in self.tuples])


@dataclass(frozen=True)
class _Disjunctive(Constraint):
    scope: Tuple[Var, ...]
    release: Tuple[int, ...]
    deadline: Tuple[int, ...]
    duration: Tuple[int, ...]
    precedences: Tuple[Tuple[int, int], ...]
    setup_times: Optional[Tuple[Tuple[int, ...], ...]]
    setup_relaxation: str = "last_job"
    padding: bool = False

    def _apply(self, native: Any) -> None:
        native.add_disjunctive(
            _idx(self.scope),
            list(self.release),
            list(self.deadline),
            list(self.duration),
            list(self.precedences),
            None
            if self.setup_times is None
            else ([list(row) for row in self.setup_times], self.setup_relaxation),
            self.padding,
        )


def all_different(variables: Iterable[Var]) -> Constraint:
    """The variables take pairwise different values."""
    return _AllDifferent(_variables(variables, "all_different", distinct=True))


def not_equal(x: Var, y: Var) -> Constraint:
    """``x`` and ``y`` take different values."""
    scope = _variables([x, y], "not_equal")
    return _NotEqual(*scope)


def equal(x: Var, value: int) -> Constraint:
    """``x`` takes ``value``. Adding it to a model shrinks the domain of ``x`` to that value."""
    (x,) = _variables([x], "equal")
    return _Equal(x, operator.index(value))


def among(variables: Iterable[Var], values: Iterable[int], lb: int, ub: int) -> Constraint:
    """Between ``lb`` and ``ub`` of the variables take a value in ``values``."""
    scope = _variables(variables, "among")
    lb, ub = _count(lb, "among: lb"), _count(ub, "among: ub")
    if lb > ub:
        raise ModelError(f"among: lb ({lb}) is greater than ub ({ub})")
    return _Among(scope, _ints(values, "among"), lb, ub)


def at_least(variables: Iterable[Var], values: Iterable[int], lb: int) -> Constraint:
    """At least ``lb`` of the variables take a value in ``values``."""
    scope = _variables(variables, "at_least")
    return _AtLeast(scope, _ints(values, "at_least"), _count(lb, "at_least: lb"))


def sum_equals(variables: Iterable[Var], target: int) -> Constraint:
    """The variables add up to ``target``. Values may be negative."""
    scope = _variables(variables, "sum_equals", distinct=True)
    return _SumEquals(scope, operator.index(target))


def gcc(
    variables: Iterable[Var],
    bounds: Union[Mapping[int, Tuple[int, int]], Iterable[Tuple[int, int, int]]],
) -> Constraint:
    """Global cardinality: each value of ``bounds`` occurs between its ``lo`` and ``hi`` times.

    ``bounds`` is either a mapping ``{value: (lo, hi)}`` or an iterable of ``(value, lo, hi)``.
    A value that is not in ``bounds`` is unconstrained.
    """
    scope = _variables(variables, "gcc", distinct=True)
    if isinstance(bounds, Mapping):
        triples = [(value, lo, hi) for value, (lo, hi) in bounds.items()]
    else:
        triples = [tuple(t) for t in bounds]  # type: ignore[misc]
    cleaned: List[Tuple[int, int, int]] = []
    for t in triples:
        if len(t) != 3:
            raise ModelError(f"gcc: expected (value, lo, hi), got {t!r}")
        value = operator.index(t[0])
        lo, hi = _count(t[1], "gcc: lo"), _count(t[2], "gcc: hi")
        if lo > hi:
            raise ModelError(f"gcc: lo ({lo}) is greater than hi ({hi}) for value {value}")
        cleaned.append((value, lo, hi))
    if len({value for value, _, _ in cleaned}) != len(cleaned):
        raise ModelError("gcc: a value appears more than once in bounds")
    return _Gcc(scope, tuple(cleaned))


def regular(
    variables: Iterable[Var],
    transitions: Sequence[Sequence[Optional[int]]],
    initial_state: int,
    accepting_states: Iterable[int],
) -> Constraint:
    """The variables, read in order, form a word accepted by an automaton.

    ``transitions[state][symbol]`` is the state reached from ``state`` on a symbol, or ``None`` if
    there is no transition. The columns are the *sorted* values found in the domains of the
    variables at the time the constraint is added to the model.
    """
    scope = _variables(variables, "regular", distinct=True)
    table = tuple(tuple(None if t is None else operator.index(t) for t in row) for row in transitions)
    states = len(table)
    if states == 0:
        raise ModelError("regular: the transition table is empty")
    initial_state = operator.index(initial_state)
    accepting = _ints(accepting_states, "regular")
    if not 0 <= initial_state < states:
        raise ModelError(f"regular: initial state {initial_state} is not a state of the table")
    for s in accepting:
        if not 0 <= s < states:
            raise ModelError(f"regular: accepting state {s} is not a state of the table")
    for row in table:
        for t in row:
            if t is not None and not 0 <= t < states:
                raise ModelError(f"regular: a transition leads to {t}, which is not a state")
    return _Regular(scope, table, initial_state, accepting)


def table(variables: Iterable[Var], tuples: Iterable[Iterable[int]]) -> Constraint:
    """The variables take the values of one of the ``tuples``.

    Column ``j`` of a tuple is the value of the ``j``-th variable. Duplicate tuples are ignored,
    and a tuple with a value that is not in the domain of its variable is never used. With no
    tuple at all the constraint cannot be satisfied.

    >>> import aicad as ac
    >>> m = ac.Model()
    >>> x, y = m.int_vars(2, domain=range(3))
    >>> m.add(ac.table([x, y], [(0, 1), (1, 2), (2, 0)]))
    >>> m.check([1, 2]), m.check([1, 1])
    (True, False)
    """
    scope = _variables(variables, "table", distinct=True)
    rows = []
    for row in tuples:
        values = _ints(row, "table")
        if len(values) != len(scope):
            raise ModelError(
                f"table: a tuple has {len(values)} values for a scope of {len(scope)} variables"
            )
        rows.append(values)
    return _Table(scope, tuple(sorted(set(rows))))


def disjunctive(
    variables: Iterable[Var],
    release: Iterable[int],
    deadline: Iterable[int],
    duration: Iterable[int],
    precedences: Optional[Iterable[Tuple[int, int]]] = None,
    setup_times: Optional[Iterable[Iterable[int]]] = None,
    setup_relaxation: str = "last_job",
    padding: bool = False,
) -> Constraint:
    """The variables are a sequence of all the jobs, processed one at a time (a unary resource).

    ``variables[k]`` is the job processed in position ``k``: its value is a job number ``0..n-1``,
    where ``n`` is the number of variables, so the values are a permutation of the jobs. Job ``j``
    has release date ``release[j]``, deadline ``deadline[j]`` (the latest time at which it may be
    completed) and duration ``duration[j]``. Each job starts as soon as the machine is free and the
    job is released, and runs without interruption.

    ``precedences`` is an optional list of pairs ``(i, j)`` of job numbers: job ``i`` is processed
    before job ``j`` (not necessarily right before). The precedences must not form a cycle.

    ``setup_times`` is an optional ``n`` by ``n`` matrix: ``setup_times[i][j]`` is the time that has
    to pass between the end of job ``i`` and the start of job ``j`` when ``j`` follows ``i``. The
    first job needs no setup, the diagonal is ignored, and no entry may be negative.

    ``setup_relaxation`` says what a node of a relaxed diagram remembers about the job that the next
    setup depends on, and only matters with ``setup_times``. It does not change the solutions, only
    how many nodes the compilation needs and how well a relaxed diagram prunes. ``"last_job"``
    (the default) keeps one job number per node, the cheapest. ``"last_set"`` keeps the set of
    these jobs, which gives tighter bounds when nodes are merged. ``"arc_times"`` keeps one time
    per job, the tightest and the most expensive (``O(n)`` numbers per node and per edge).

    With ``padding=True`` the value ``n`` (one more than the last job number) is a dummy job that
    fills the end of the sequence, and the number of variables is free: the sequence has the
    jobs that the machine processes, each at most once and in order, followed by dummies. Dummies
    take no time and no setup, and cannot be followed by a job. The domains must contain ``n``.
    Not every job has to appear (another constraint decides on which machine each one runs), a
    precedence only binds the jobs that appear, and the lists still have one entry per job.

    >>> import aicad as ac
    >>> m = ac.Model()
    >>> x = m.int_vars(3, domain=range(3))
    >>> # Job 1 has to be over by time 4: it cannot come after job 0.
    >>> m.add(ac.disjunctive(x, release=[0, 0, 0], deadline=[10, 4, 10], duration=[3, 2, 2]))
    >>> m.check([1, 0, 2]), m.check([0, 1, 2])
    (True, False)

    >>> m = ac.Model()
    >>> x = m.int_vars(3, domain=range(3))
    >>> m.add(ac.disjunctive(x, [0, 0, 0], [10, 4, 10], [3, 2, 2], precedences=[(2, 1)]))
    >>> m.check([2, 1, 0]), m.check([1, 0, 2])
    (True, False)

    >>> # Two slots for three jobs: the machine runs two of them, or only one and a dummy (3).
    >>> m = ac.Model()
    >>> x = m.int_vars(2, domain=range(4))
    >>> m.add(ac.disjunctive(x, [0, 0, 0], [5, 5, 5], [2, 2, 2], padding=True))
    >>> m.check([0, 2]), m.check([1, 3]), m.check([3, 3]), m.check([3, 1]), m.check([0, 0])
    (True, True, True, False, False)
    """
    scope = _variables(variables, "disjunctive", distinct=True)
    lists = {
        "release": _ints(release, "disjunctive"),
        "deadline": _ints(deadline, "disjunctive"),
        "duration": _ints(duration, "disjunctive"),
    }
    # The number of jobs: the scope, in a permutation, and the lists, with padding.
    jobs = len(lists["release"]) if padding else len(scope)
    for name, values in lists.items():
        if len(values) != jobs:
            raise ModelError(
                f"disjunctive: {name} has {len(values)} values for "
                + (
                    f"{jobs} jobs (the length of release)"
                    if padding
                    else f"a scope of {len(scope)} variables"
                )
            )
    if any(p < 0 for p in lists["duration"]):
        raise ModelError("disjunctive: a duration is negative")
    pairs = []
    for pair in precedences if precedences is not None else ():
        values = _ints(pair, "disjunctive")
        if len(values) != 2:
            raise ModelError("disjunctive: a precedence is a pair of job numbers")
        before, after = values
        if not (0 <= before < jobs and 0 <= after < jobs):
            raise ModelError(
                f"disjunctive: the precedence ({before}, {after}) names a job that is not in "
                f"0..{jobs}"
            )
        if before == after:
            raise ModelError(f"disjunctive: job {before} cannot precede itself")
        pairs.append((before, after))
    if _has_cycle(jobs, pairs):
        raise ModelError("disjunctive: the precedences contain a cycle")
    if setup_relaxation not in ("last_job", "last_set", "arc_times"):
        raise ModelError(
            f"disjunctive: unknown setup_relaxation {setup_relaxation!r}, expected 'last_job', "
            "'last_set' or 'arc_times'"
        )
    matrix = None
    if setup_times is not None:
        matrix = tuple(_ints(row, "disjunctive") for row in setup_times)
        if len(matrix) != jobs or any(len(row) != jobs for row in matrix):
            raise ModelError(f"disjunctive: setup_times must be a {jobs} by {jobs} matrix")
        if any(t < 0 for i, row in enumerate(matrix) for j, t in enumerate(row) if i != j):
            raise ModelError("disjunctive: a setup time is negative")
    return _Disjunctive(
        scope,
        lists["release"],
        lists["deadline"],
        lists["duration"],
        tuple(sorted(set(pairs))),
        matrix,
        setup_relaxation,
        padding,
    )


def _has_cycle(n: int, pairs: Sequence[Tuple[int, int]]) -> bool:
    """Whether the directed graph on ``0..n`` with the edges ``pairs`` has a cycle."""
    missing = [0] * n
    successors: List[List[int]] = [[] for _ in range(n)]
    for before, after in pairs:
        missing[after] += 1
        successors[before].append(after)
    ready = [job for job in range(n) if missing[job] == 0]
    done = 0
    while ready:
        job = ready.pop()
        done += 1
        for nxt in successors[job]:
            missing[nxt] -= 1
            if missing[nxt] == 0:
                ready.append(nxt)
    return done < n


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------

Shape = Union[int, Tuple[int, ...]]


def _grid(shape: Shape, make: Any) -> Any:
    """Calls ``make()`` once per cell of ``shape`` and nests the results as lists."""
    if isinstance(shape, tuple):
        if not shape:
            raise ModelError("the shape must not be empty")
        head, rest = shape[0], shape[1:]
        return [_grid(rest, make) if rest else make() for _ in range(_count(head, "shape"))]
    return [make() for _ in range(_count(shape, "shape"))]


def _domain(domain: Iterable[int]) -> Tuple[int, ...]:
    values = _ints(domain, "domain")
    if not values:
        raise ModelError("a domain must contain at least one value")
    if len(set(values)) != len(values):
        raise ModelError("a domain must not contain the same value twice")
    return values


class Model:
    """A constraint satisfaction problem: variables with finite integer domains and constraints.

    >>> m = Model()
    >>> grid = m.int_vars((2, 2), domain=range(1, 3))   # a 2 x 2 grid of variables
    >>> m.add(all_different(grid[0]), all_different([row[0] for row in grid]))
    """

    def __init__(self) -> None:
        self._id = next(_model_ids)
        self._domains: List[Tuple[int, ...]] = []  # current domains
        self._created: List[Tuple[int, ...]] = []  # domains at creation, before any `equal`
        # What the model is made of, in the order it was built: ("var", index), ("constraint",
        # Constraint), ("position", index, position) or ("unit", indices). Replaying it builds
        # the native problem.
        self._ops: List[Tuple[Any, ...]] = []
        self._constraints: List[Constraint] = []
        # The objective in its minimised form, and 1 to minimise or -1 to maximise.
        self._objective: Optional[Tuple[LinearExpr, int]] = None
        self._native: Optional[Any] = None

    # --- variables --- #

    def int_var(self, domain: Iterable[int]) -> Var:
        """A variable taking one of the integer values of ``domain``."""
        values = _domain(domain)
        var = Var(len(self._domains), self._id)
        self._domains.append(values)
        self._created.append(values)
        self._ops.append(("var", var.index))
        self._native = None
        return var

    def bool_var(self) -> Var:
        """A variable taking the value 0 or 1."""
        return self.int_var((0, 1))

    def int_vars(self, shape: Shape, domain: Iterable[int]) -> Any:
        """Variables sharing a domain.

        ``shape`` is a number ``n``, giving a list of ``n`` variables, or a tuple, giving nested
        lists: ``(9, 9)`` is a list of 9 rows of 9 variables.
        """
        values = _domain(domain)
        return _grid(shape, lambda: self.int_var(values))

    def bool_vars(self, shape: Shape) -> Any:
        """Boolean variables, shaped like :meth:`int_vars`."""
        return _grid(shape, self.bool_var)

    def set_position(self, var: Var, position: Iterable[int]) -> None:
        """Attaches coordinates to a variable (a cell's row and column, say).

        Learned models can use them as positional information; they have no meaning for the
        constraints.
        """
        self._own(var)
        self._ops.append(("position", var.index, tuple(_count(p, "position") for p in position)))
        self._native = None

    def add_destroy_unit(self, variables: Iterable[Var]) -> None:
        """Declares variables that the ``"unit"`` destroy operator frees together.

        A destroy unit is the modeller's knowledge of which variables a repair should change at
        once: the shifts of one nurse, the jobs of one machine. At each iteration, the ``"unit"``
        operator frees whole units, those with a variable in a violated constraint more often,
        until the destroy fraction is reached (the last unit can overshoot it). Units may overlap; a
        variable in no unit is a unit of its own. Without any unit, that operator uses the scopes
        of the constraints that fit in the destroy fraction. Units have no meaning for the
        constraints or for learned models.

        >>> import aicad as ac
        >>> m = ac.Model()
        >>> x = m.int_vars((2, 3), domain=range(3))
        >>> for row in x:
        ...     m.add_destroy_unit(row)
        """
        unit = list(variables)
        if not unit:
            raise ModelError("a destroy unit needs at least one variable")
        for var in unit:
            self._own(var)
        self._ops.append(("unit", tuple(sorted({v.index for v in unit}))))
        self._native = None

    # --- constraints --- #

    def add(self, *constraints: Union[Constraint, Iterable[Constraint]]) -> None:
        """Adds constraints. Each argument is a constraint or an iterable of constraints."""
        flat: List[Constraint] = []
        for c in constraints:
            if isinstance(c, Constraint):
                flat.append(c)
            else:
                try:
                    flat.extend(c)
                except TypeError:
                    raise ModelError(f"cannot add {c!r}: it is not a constraint") from None
        for c in flat:
            if not isinstance(c, Constraint):
                raise ModelError(f"cannot add {c!r}: it is not a constraint")
            for v in c.scope:
                self._own(v)
        # Validate everything before changing anything, so a bad argument leaves no trace.
        for c in flat:
            if isinstance(c, _Equal):
                if c.value not in self._domains[c.x.index]:
                    raise ModelError(f"equal: {c.value} is not in the domain of {c.x}")
        for c in flat:
            self._constraints.append(c)
            self._ops.append(("constraint", c))
            if isinstance(c, _Equal):
                self._domains[c.x.index] = (c.value,)
        self._native = None

    # --- objective --- #

    def minimize(self, objective: Union[LinearExpr, Var, int]) -> None:
        """Makes the model an optimisation problem: minimise ``objective``, a separable expression
        (see :class:`LinearExpr`). Replaces the objective set before, if any.

        A compiled diagram then keeps a bound on it and the best solution it finds: see
        :attr:`MDD.bound`.

        >>> import aicad as ac
        >>> m = ac.Model()
        >>> x = m.int_vars(3, domain=range(1, 4))
        >>> m.add(ac.all_different(x))
        >>> m.minimize(sum(w * v for w, v in zip([3, 2, 1], x)))
        >>> m.objective_value([1, 2, 3])
        10
        """
        self._set_objective(objective, 1, "minimize")

    def maximize(self, objective: Union[LinearExpr, Var, int]) -> None:
        """Makes the model an optimisation problem: maximise ``objective`` (see :meth:`minimize`)."""
        self._set_objective(objective, -1, "maximize")

    @property
    def has_objective(self) -> bool:
        """Whether the model has an objective."""
        return self._objective is not None

    def objective_value(self, assignment: Sequence[int]) -> Optional[int]:
        """The value of the objective for ``assignment`` (one value per variable), or ``None``
        without an objective. Whether it satisfies the constraints is not checked."""
        if self._objective is None:
            return None
        expr, sign = self._objective
        return sign * expr.value(self._assignment(assignment))

    def _set_objective(self, objective: Any, sign: int, what: str) -> None:
        expr = LinearExpr._of(objective)
        if expr is None:
            raise ModelError(f"{what}: expected an expression of the variables, got {objective!r}")
        for v in expr.variables:
            self._own(v)
        for v, table in expr._tables.items():
            missing = [value for value in self._domains[v.index] if value not in table]
            if missing:
                raise ModelError(f"{what}: the cost of {v} has no entry for the value {missing[0]}")
        self._objective = (expr * sign, sign)
        self._native = None

    # --- inspection --- #

    @property
    def variables(self) -> List[Var]:
        """All the variables, in the order of an assignment."""
        return [Var(i, self._id) for i in range(len(self._domains))]

    @property
    def constraints(self) -> Tuple[Constraint, ...]:
        """All the constraints, in the order they were added."""
        return tuple(self._constraints)

    @property
    def num_vars(self) -> int:
        return len(self._domains)

    @property
    def num_constraints(self) -> int:
        return len(self._constraints)

    def domain(self, var: Var) -> Tuple[int, ...]:
        """The current domain of a variable."""
        self._own(var)
        return self._domains[var.index]

    # --- checking --- #

    def check(self, assignment: Sequence[int]) -> bool:
        """Whether ``assignment`` (one value per variable) satisfies the model."""
        return self._native_problem().is_solution(self._assignment(assignment))

    def is_constraint_satisfied(self, constraint: Constraint, assignment: Sequence[int]) -> bool:
        """Whether ``assignment`` (one value per variable) satisfies one constraint of the model.

        Iterate over :attr:`constraints` to find which ones an assignment violates.
        """
        values = self._assignment(assignment)
        for position, c in enumerate(self._constraints):
            if c is constraint:
                break
        else:
            raise ModelError(f"{constraint!r} is not a constraint of this model")
        if isinstance(c, _Equal):  # a restriction of the domain, not a native constraint
            return values[c.x.index] == c.value
        native_index = sum(not isinstance(k, _Equal) for k in self._constraints[:position])
        return self._native_problem().is_constraint_satisfied(native_index, values)

    # --- copying and pickling --- #

    def copy(self) -> "Model":
        """An independent copy: later changes to one do not affect the other.

        The variables of the original are valid in the copy, so a constraint built on them can be
        added to either.
        """
        other = Model()
        other._id = self._id
        other._domains = list(self._domains)
        other._created = list(self._created)
        other._ops = list(self._ops)
        other._constraints = list(self._constraints)
        other._objective = self._objective
        return other

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_native"] = None  # rebuilt on demand
        return state

    def __repr__(self) -> str:
        return f"Model({self.num_vars} variables, {self.num_constraints} constraints)"

    # --- internals --- #

    def _own(self, var: Var) -> None:
        if not isinstance(var, Var):
            raise ModelError(f"expected a variable created by this model, got {var!r}")
        if var._owner != self._id or var.index >= len(self._domains):
            raise ModelError(f"{var} does not belong to this model")

    def _assignment(self, assignment: Sequence[int]) -> List[int]:
        values = _ints(assignment, "assignment")
        if len(values) != self.num_vars:
            raise ModelError(
                f"an assignment needs {self.num_vars} values (one per variable), got {len(values)}"
            )
        return list(values)

    def _native_problem(self) -> Any:
        """The native problem, built on first use and rebuilt after any change."""
        if self._native is None:
            native = _core.PyProblem()
            for op in self._ops:
                kind = op[0]
                if kind == "var":
                    native.add_int_var(list(self._created[op[1]]))
                elif kind == "constraint":
                    op[1]._apply(native)
                elif kind == "unit":
                    native.add_destroy_unit(list(op[1]))
                else:  # "position"
                    native.set_variable_position(op[1], list(op[2]))
            if self._objective is not None:
                expr = self._objective[0]
                native.set_objective(
                    expr.constant,
                    [(v.index, w) for v, w in expr._linear.items()],
                    [(v.index, list(t.items())) for v, t in expr._tables.items()],
                )
            self._native = native
        return self._native
