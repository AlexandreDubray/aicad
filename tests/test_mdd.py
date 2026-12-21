import pytest

import aicad as ac
from oracle import solutions


def all_different_4():
    m = ac.Model()
    x = m.int_vars(4, domain=range(4))
    m.add(ac.all_different(x))
    return m


def chain_not_equal():
    m = ac.Model()
    x = m.int_vars(5, domain=range(3))
    m.add(ac.not_equal(a, b) for a, b in zip(x, x[1:]))
    return m


def among_():
    m = ac.Model()
    x = m.int_vars(5, domain=range(3))
    m.add(ac.among(x, [0, 1], 1, 3))
    return m


def at_least_():
    m = ac.Model()
    x = m.int_vars(5, domain=range(3))
    m.add(ac.at_least(x, [2], 2))
    return m


def sum_():
    m = ac.Model()
    x = m.int_vars(4, domain=[-1, 0, 1, 2])
    m.add(ac.sum_equals(x, 2))
    return m


def gcc_():
    m = ac.Model()
    x = m.int_vars(5, domain=range(3))
    m.add(ac.gcc(x, {0: (1, 2), 1: (0, 3)}))
    return m


def equal_and_all_different():
    m = ac.Model()
    x = m.int_vars(4, domain=range(4))
    m.add(ac.all_different(x), ac.equal(x[2], 3))
    return m


def overlapping():
    m = ac.Model()
    x = m.int_vars(5, domain=range(3))
    m.add(
        ac.all_different(x[:3]),
        ac.all_different(x[2:]),
        ac.among(x, [0], 1, 2),
    )
    return m


def latin_3x3():
    m = ac.Model()
    g = m.int_vars((3, 3), domain=range(3))
    m.add(ac.all_different(r) for r in g)
    m.add(ac.all_different([g[i][j] for i in range(3)]) for j in range(3))
    return m


MODELS = [
    all_different_4,
    chain_not_equal,
    among_,
    at_least_,
    sum_,
    gcc_,
    equal_and_all_different,
    overlapping,
    latin_3x3,
]


SETUP_RELAXATIONS = ("last_job", "last_set", "arc_times")


@pytest.mark.parametrize("relaxation", SETUP_RELAXATIONS)
def test_disjunctive_with_setup_times_count_matches_enumeration(relaxation):
    setup = [[0, 2, 1, 0], [1, 0, 3, 2], [0, 1, 0, 2], [2, 0, 1, 0]]
    m = ac.Model()
    x = m.int_vars(4, domain=range(4))
    m.add(
        ac.disjunctive(
            x,
            [0, 1, 0, 3],
            [14, 14, 14, 16],
            [3, 2, 4, 2],
            precedences=[(2, 0)],
            setup_times=setup,
            setup_relaxation=relaxation,
        )
    )
    with_setup = solutions(m)
    plain = ac.Model()
    y = plain.int_vars(4, domain=range(4))
    plain.add(ac.disjunctive(y, [0, 1, 0, 3], [14, 14, 14, 16], [3, 2, 4, 2], precedences=[(2, 0)]))
    assert 0 < len(with_setup) < len(solutions(plain))
    assert ac.Compiler(m).compile().count() == len(with_setup)
    for width in (1, 2):
        assert ac.Compiler(m).compile(width=width).count() >= len(with_setup)


def test_the_relaxations_of_the_setup_times_agree_on_the_solutions():
    setup = [[0, 2, 1, 0], [1, 0, 3, 2], [0, 1, 0, 2], [2, 0, 1, 0]]
    counts = set()
    for relaxation in SETUP_RELAXATIONS:
        m = ac.Model()
        x = m.int_vars(4, domain=range(4))
        m.add(
            ac.disjunctive(
                x,
                [0, 1, 0, 3],
                [14, 14, 14, 16],
                [3, 2, 4, 2],
                setup_times=setup,
                setup_relaxation=relaxation,
            )
        )
        counts.add(ac.Compiler(m).compile().count())
    assert len(counts) == 1


@pytest.mark.parametrize("relaxation", SETUP_RELAXATIONS)
def test_padded_disjunctive_count_matches_enumeration(relaxation):
    # Three jobs on two slots and on a fourth one: the dummy is 3, the jobs do not all appear.
    setup = [[0, 2, 1], [1, 0, 3], [0, 1, 0]]
    for slots in (2, 4):
        m = ac.Model()
        x = m.int_vars(slots, domain=range(4))
        m.add(
            ac.disjunctive(
                x,
                [0, 1, 0],
                [8, 7, 9],
                [3, 2, 4],
                precedences=[(2, 1)],
                setup_times=setup,
                setup_relaxation=relaxation,
                padding=True,
            )
        )
        expected = solutions(m)
        assert 0 < len(expected) < 4**slots
        assert ac.Compiler(m).compile().count() == len(expected)
        for width in (1, 2):
            assert ac.Compiler(m).compile(width=width).count() >= len(expected)


def test_jobs_split_between_two_padded_resources():
    # Every job runs on exactly one of the two machines, which are two padded sequences.
    m = ac.Model()
    machines = [m.int_vars(3, domain=range(4)) for _ in range(2)]
    release, deadline, duration = [0, 0, 1], [4, 5, 7], [2, 2, 3]
    for machine in machines:
        m.add(ac.disjunctive(machine, release, deadline, duration, padding=True))
    m.add(ac.gcc(machines[0] + machines[1], {0: (1, 1), 1: (1, 1), 2: (1, 1)}))
    expected = solutions(m)
    assert expected
    assert ac.Compiler(m).compile().count() == len(expected)
    # No machine has a job twice, and a job is on one machine only.
    for a in expected:
        assert sorted(v for v in a if v != 3) == [0, 1, 2]


def test_a_matrix_of_zeros_is_no_setup():
    m = ac.Model()
    x = m.int_vars(3, domain=range(3))
    m.add(ac.disjunctive(x, [0] * 3, [6] * 3, [2] * 3, setup_times=[[0] * 3] * 3))
    assert ac.Compiler(m).compile().count() == 6


@pytest.mark.parametrize("build", MODELS)
def test_exact_count_matches_enumeration(build):
    m = build()
    mdd = ac.Compiler(m).compile()
    expected = solutions(m)
    assert mdd.count() == len(expected)
    sol = mdd.solution()
    assert sol is not None and sol in expected
    ac.set_seed(1)
    for s in mdd.sample(20):
        assert s in expected


def test_regular_count_matches_enumeration():
    # no two consecutive ones
    m = ac.Model()
    x = m.int_vars(6, domain=[0, 1])
    m.add(ac.regular(x, [[0, 1], [0, None]], 0, [0, 1]))
    expected = solutions(m, regular_symbols=[0, 1])
    assert len(expected) == 21
    assert ac.Compiler(m).compile().count() == 21


def test_table_count_matches_enumeration():
    m = ac.Model()
    x = m.int_vars(4, domain=range(3))
    m.add(ac.table([x[2], x[0], x[3]], [(0, 1, 2), (1, 1, 0), (2, 0, 2), (2, 0, 1), (0, 1, 2)]))
    m.add(ac.not_equal(x[1], x[0]))
    expected = solutions(m)
    assert len(expected) > 0
    assert ac.Compiler(m).compile().count() == len(expected)
    for width in (1, 2):
        assert ac.Compiler(m).compile(width=width).count() >= len(expected)


def test_disjunctive_count_matches_enumeration():
    m = ac.Model()
    x = m.int_vars(4, domain=range(4))
    m.add(ac.disjunctive(x, [0, 1, 0, 3], [9, 6, 12, 14], [3, 2, 4, 2]))
    expected = solutions(m)
    assert 0 < len(expected) < 24
    assert ac.Compiler(m).compile().count() == len(expected)
    for width in (1, 2):
        assert ac.Compiler(m).compile(width=width).count() >= len(expected)


def test_disjunctive_with_precedences_count_matches_enumeration():
    m = ac.Model()
    x = m.int_vars(4, domain=range(4))
    m.add(
        ac.disjunctive(
            x, [0, 1, 0, 3], [12, 12, 12, 14], [3, 2, 4, 2], precedences=[(2, 0), (1, 3), (1, 3)]
        )
    )
    with_precedences = solutions(m)
    plain = ac.Model()
    y = plain.int_vars(4, domain=range(4))
    plain.add(ac.disjunctive(y, [0, 1, 0, 3], [12, 12, 12, 14], [3, 2, 4, 2]))
    assert 0 < len(with_precedences) < len(solutions(plain))
    assert ac.Compiler(m).compile().count() == len(with_precedences)


@pytest.mark.parametrize("build", MODELS)
def test_relaxed_diagram_is_a_superset(build):
    m = build()
    exact = ac.Compiler(m).compile().count()
    relaxed = ac.Compiler(m).compile(width=2)
    assert relaxed.count() >= exact
    assert max(relaxed.widths) <= 2
    assert relaxed.width == 2


def test_unsat():
    m = ac.Model()
    x = m.int_vars(3, domain=range(2))
    m.add(ac.all_different(x))
    mdd = ac.Compiler(m).compile()
    assert mdd.is_unsat
    assert mdd.count() == 0
    assert mdd.solution() is None
    assert mdd.sample(3) == []


def test_structure_is_consistent_with_count():
    m = latin_3x3()
    mdd = ac.Compiler(m).compile()
    widths = mdd.widths
    assert len(widths) == mdd.num_layers and widths[0] == 1 and widths[-1] == 1
    assert mdd.count() == 12
    assert mdd.to_dot().lstrip().startswith(("digraph", "strict digraph"))


def test_subset_of_constraints_and_custom_order():
    m = ac.Model()
    x = m.int_vars(4, domain=range(2))
    m.add(ac.not_equal(x[0], x[1]), ac.not_equal(x[2], x[3]))
    first_only = ac.Compiler(m, constraints=[0]).compile()
    assert first_only.num_layers == 3  # two variables and the sink
    assert first_only.count() == 2
    ordered = ac.Compiler(m, order=[x[3], x[2], x[1], x[0]]).compile()
    assert ordered.count() == 4


def test_compile_argument_errors():
    m = all_different_4()
    with pytest.raises(ValueError):
        ac.Compiler(m).compile(width=0)
    with pytest.raises(ValueError):
        ac.Compiler(m, merge="nope")
    with pytest.raises(ValueError, match="then_merge"):
        ac.Compiler(m, split="nope")
    with pytest.raises(ValueError):
        ac.Compiler(m, order="nope")
    with pytest.raises(ac.ModelError):
        ac.Compiler(m, constraints=[3])
    with pytest.raises(ac.ModelError):
        ac.Compiler(m, order=[0, 0, 1, 2])


@pytest.mark.parametrize("merge", ["less_relaxed", "most_likely", "state_similarity"])
def test_merge_heuristics_run(merge):
    m = latin_3x3()
    assert ac.Compiler(m, merge=merge).compile(width=2).count() >= 12


@pytest.mark.parametrize("split", ["then_merge", "most_parents", "spread_states"])
def test_split_heuristics_are_sound_and_exact_without_a_width(split):
    m = latin_3x3()
    compiler = ac.Compiler(m, split=split)
    relaxed = compiler.compile(width=2)
    assert relaxed.count() >= 12
    assert max(relaxed.widths) <= 2
    relaxed.refine()
    assert relaxed.is_exact and relaxed.count() == 12
    assert compiler.compile().count() == 12


def two_of_four_constrained():
    m = ac.Model()
    x = m.int_vars(4, domain=range(3))
    m.add(ac.not_equal(x[3], x[1]))
    return m, x


def test_a_diagram_of_some_variables_gives_values_for_its_scope():
    m, x = two_of_four_constrained()
    mdd = ac.Compiler(m).compile()
    assert mdd.scope == [x[1], x[3]]
    assert mdd.count() == 6
    for values in [mdd.solution()] + mdd.sample(10):
        # One value per variable of the model; the two outside every constraint take the first
        # value of their domain.
        assert len(values) == 4 and values[1] != values[3]
        assert m.check(values)


def test_a_diagram_of_the_whole_model_has_every_variable_in_its_scope():
    m = all_different_4()
    assert ac.Compiler(m).compile().scope == m.variables


def test_a_relaxed_diagram_may_find_no_solution_without_being_unsatisfiable():
    m = ac.Model()
    grid = m.int_vars((4, 4), domain=range(4))
    m.add(ac.all_different(row) for row in grid)
    m.add(ac.all_different([grid[i][j] for i in range(4)]) for j in range(4))
    mdd = ac.Compiler(m).compile(width=2)
    assert not mdd.is_unsat
    found = mdd.solution()
    assert found is None or m.check(found)
    assert m.check(ac.Compiler(m).compile().solution())


def test_refine_tightens_a_relaxed_diagram_step_by_step_to_the_exact_one():
    model = ac.Model()
    grid = model.int_vars((4, 4), domain=range(4))
    model.add(ac.all_different(row) for row in grid)
    model.add(ac.all_different([grid[i][j] for i in range(4)]) for j in range(4))
    exact = ac.Compiler(model).compile().count()
    mdd = ac.Compiler(model).compile(width=2)
    counts = [mdd.count()]
    for width in (4, 8, 32, None):
        mdd.refine(width)
        assert mdd.width == width
        counts.append(mdd.count())
    assert counts == sorted(counts, reverse=True)
    assert counts[-1] == exact == 576


def test_refine_refuses_a_width_below_one():
    model = ac.Model()
    model.add(ac.all_different(model.int_vars(2, domain=range(2))))
    with pytest.raises(ValueError, match="at least 1"):
        ac.Compiler(model).compile().refine(0)


def test_a_compiler_hands_out_independent_diagrams_of_the_model_it_was_made_for():
    model = ac.Model()
    x = model.int_vars(3, domain=range(3))
    model.add(ac.all_different(x))
    compiler = ac.Compiler(model)
    exact, relaxed = compiler.compile(), compiler.compile(width=1)
    relaxed.refine()
    assert exact.count() == relaxed.count() == 6
    # Later changes to the model do not reach the compiler.
    model.add(ac.equal(x[0], 0))
    assert compiler.compile().count() == 6 and compiler.model.num_constraints == 1
    assert ac.Compiler(model).compile().count() == 2


def test_a_frozen_diagram_answers_but_cannot_be_refined():
    m = ac.Model()
    x = m.int_vars(4, domain=range(4))
    m.add(ac.all_different(x))
    mdd = ac.Compiler(m).compile(width=2)
    mdd.refine()
    assert not mdd.is_frozen
    before = (mdd.count(), mdd.widths, mdd.scope)
    assert mdd.freeze() is mdd
    assert mdd.is_frozen
    assert (mdd.count(), mdd.widths, mdd.scope) == before
    assert mdd.freeze().is_frozen  # idempotent
    assert m.check(mdd.sample(1)[0])
    with pytest.raises(RuntimeError, match="frozen"):
        mdd.refine(8)


def test_a_pass_limit_gives_a_looser_but_sound_diagram():
    # A 5 x 5 latin square at width 16. A single all-different reaches its fix point in one
    # settled pass, so the example needs constraints that tighten each other over the passes.
    model = ac.Model()
    x = model.int_vars((5, 5), domain=range(5))
    model.add(ac.all_different(row) for row in x)
    model.add(ac.all_different(col) for col in zip(*x))
    compiler = ac.Compiler(model)
    full = compiler.compile(width=16).count()
    limited = compiler.compile(width=16, max_passes=1).count()
    # Every one of the 161280 solutions stays a path; the later passes remove other paths.
    assert limited > full >= 161280
    # A limit that is never reached changes nothing.
    assert compiler.compile(width=16, max_passes=1000).count() == full


def test_the_pass_limit_is_chosen_at_each_call():
    model = ac.Model()
    model.add(ac.all_different(model.int_vars(7, domain=range(7))))
    mdd = ac.Compiler(model).compile(width=6, max_passes=1)
    once = mdd.count()
    mdd.refine(6)  # no limit this time
    # The refinement ran again, had the limit of 1 been kept it would have done nothing. It does
    # not always tighten: with split-then-merge, the merges of a pass can loosen more than its
    # splits tighten, so only the change is checked.
    assert mdd.count() != once


@pytest.mark.parametrize("bad", [0, -1])
def test_an_iteration_limit_below_one_is_refused(bad):
    model = ac.Model()
    model.add(ac.all_different(model.int_vars(2, domain=range(2))))
    with pytest.raises(ValueError, match="at least 1"):
        ac.Compiler(model).compile(max_passes=bad)
    with pytest.raises(ValueError, match="at least 1"):
        ac.Compiler(model).compile().refine(max_passes=bad)


# --- limits and interruption --- #


def all_different(n):
    m = ac.Model()
    x = m.int_vars(n, domain=range(n))
    m.add(ac.all_different(x))
    return m


def test_limits_are_built_one_at_a_time():
    limits = ac.CompileLimits()
    assert (limits.time_limit, limits.node_limit) == (None, None)
    both = limits.with_time_limit(2).with_node_limit(10)
    assert (both.time_limit, both.node_limit) == (2.0, 10)
    # Each builder returns new limits; the old ones are unchanged.
    assert limits == ac.CompileLimits()
    assert both.with_node_limit(20) == ac.CompileLimits(time_limit=2, node_limit=20)


@pytest.mark.parametrize(
    "build",
    [
        lambda: ac.CompileLimits().with_time_limit(0),
        lambda: ac.CompileLimits().with_time_limit(-1),
        lambda: ac.CompileLimits().with_time_limit(float("inf")),
        lambda: ac.CompileLimits().with_node_limit(0),
    ],
)
def test_invalid_limits_are_refused(build):
    with pytest.raises(ValueError):
        build()


def test_limits_must_be_compile_limits():
    with pytest.raises(TypeError):
        ac.Compiler(all_different(3)).compile(limits=ac.Limits(time=1))


def test_a_compilation_without_limits_runs_to_its_end():
    mdd = ac.Compiler(all_different(5)).compile(limits=ac.CompileLimits().with_node_limit(10_000))
    assert mdd.is_exact
    assert mdd.stop_reason is None
    assert mdd.count() == 120
    assert repr(mdd).startswith("MDD(exact")


def test_the_node_limit_returns_a_relaxation_that_refine_continues():
    model = all_different(8)
    mdd = ac.Compiler(model).compile(limits=ac.CompileLimits().with_node_limit(50))
    assert mdd.stop_reason is ac.StopReason.NODE_LIMIT
    assert not mdd.is_exact
    assert sum(mdd.widths) < 256  # the exact diagram has 2^8 nodes
    assert mdd.count() > 40320  # a relaxation: more paths than solutions
    assert "stopped by node limit" in repr(mdd)
    mdd.refine()
    assert mdd.stop_reason is None
    assert mdd.is_exact
    assert mdd.count() == 40320


def test_a_relaxed_compilation_can_be_limited_too():
    model = all_different(8)
    mdd = ac.Compiler(model).compile(width=20, limits=ac.CompileLimits().with_node_limit(30))
    assert mdd.stop_reason is ac.StopReason.NODE_LIMIT
    assert max(mdd.widths) <= 20
    assert mdd.count() >= 40320


def test_the_time_limit_stops_a_long_compilation():
    import time

    start = time.monotonic()
    mdd = ac.Compiler(all_different(16)).compile(limits=ac.CompileLimits().with_time_limit(0.2))
    elapsed = time.monotonic() - start
    assert mdd.stop_reason is ac.StopReason.TIME_LIMIT
    assert not mdd.is_exact
    assert elapsed < 5  # the exact diagram, 2^16 nodes deep in splits, takes far longer


def test_ctrl_c_stops_a_compilation():
    import signal
    import threading
    import time

    if threading.current_thread() is not threading.main_thread():
        pytest.skip("Python only handles signals in the main thread")
    timer = threading.Timer(0.3, signal.raise_signal, args=(signal.SIGINT,))
    start = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            ac.Compiler(all_different(18)).compile()
    finally:
        timer.cancel()
    assert time.monotonic() - start < 3


def test_ctrl_c_during_refine_leaves_a_valid_diagram():
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        pytest.skip("Python only handles signals in the main thread")
    model = all_different(18)
    mdd = ac.Compiler(model).compile(width=1)
    timer = threading.Timer(0.3, signal.raise_signal, args=(signal.SIGINT,))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            mdd.refine()
    finally:
        timer.cancel()
    assert mdd.stop_reason is ac.StopReason.INTERRUPTED
    assert not mdd.is_exact
    # Still a sound diagram: every solution is a path, so it counts at least 18! paths.
    import math

    assert mdd.count() >= math.factorial(18)
    # Refining on works as for any diagram: here, up to a few more nodes.
    nodes = sum(mdd.widths)
    mdd.refine(limits=ac.CompileLimits().with_node_limit(nodes + 100))
    assert mdd.stop_reason is ac.StopReason.NODE_LIMIT
    assert sum(mdd.widths) > nodes


def test_a_compilation_does_not_hold_the_gil():
    import threading
    import time

    ticks = []
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            ticks.append(time.monotonic())
            time.sleep(0.01)

    thread = threading.Thread(target=ticker)
    thread.start()
    try:
        # Far too large to finish in half a second on any machine (the exact diagram takes
        # seconds), so the compilation runs until the time limit.
        start = time.monotonic()
        mdd = ac.Compiler(all_different(20)).compile(limits=ac.CompileLimits().with_time_limit(0.5))
        end = time.monotonic()
    finally:
        stop.set()
        thread.join()
    assert mdd.stop_reason is ac.StopReason.TIME_LIMIT
    # The other thread kept running during the compilation: no gap between two of its ticks comes
    # near the half second a held GIL would leave. Gaps rather than a count of ticks, since a
    # loaded machine can sleep much longer than the 10 ms asked for.
    during = [t for t in ticks if start <= t <= end]
    assert len(during) >= 3, ticks
    gaps = [b - a for a, b in zip([start] + during, during + [end])]
    assert max(gaps) < 0.25, gaps


# --- optimisation --- #


def coloured_cycle(sense="minimize"):
    """The colours 1 to 3 of a cycle of 5 nodes; their sum is the objective."""
    m = ac.Model()
    x = m.int_vars(5, domain=range(1, 4))
    m.add(ac.not_equal(x[i], x[(i + 1) % 5]) for i in range(5))
    getattr(m, sense)(sum(x))
    return m


def test_an_exact_diagram_holds_exactly_the_optimal_solutions():
    m = coloured_cycle()
    mdd = ac.Compiler(m).compile()
    optimal = [s for s in solutions(m) if m.objective_value(s) == 9]
    assert (mdd.bound, mdd.dual_bound, mdd.is_optimal) == (9, 9, True)
    assert mdd.count() == len(optimal) == 10
    value, best = mdd.best_solution()
    assert value == 9 and best in optimal


def test_maximising_gives_values_in_the_sense_of_the_model():
    mdd = ac.Compiler(coloured_cycle("maximize")).compile()
    assert (mdd.bound, mdd.dual_bound, mdd.is_optimal) == (11, 11, True)
    assert mdd.best_solution()[0] == 11


def test_a_relaxed_diagram_bounds_the_optimum():
    m = coloured_cycle()
    for width in (1, 2, 4):
        mdd = ac.Compiler(m).compile(width=width)
        assert mdd.dual_bound <= 9
        assert mdd.bound is None or mdd.bound >= 9


def test_set_bound_only_tightens_and_can_empty_the_diagram():
    m = coloured_cycle()
    mdd = ac.Compiler(m).compile(width=1)
    mdd.set_bound(10)
    assert mdd.bound == 10
    mdd.set_bound(12)
    assert mdd.bound == 10
    mdd.refine()
    assert mdd.bound == 9 and mdd.is_optimal
    mdd.set_bound(8)
    assert mdd.is_unsat


def test_the_bound_needs_an_objective_and_a_diagram_that_is_not_frozen():
    mdd = ac.Compiler(chain_not_equal()).compile()
    with pytest.raises(ac.ModelError):
        mdd.bound
    frozen = ac.Compiler(coloured_cycle()).compile().freeze()
    with pytest.raises(RuntimeError):
        frozen.bound
