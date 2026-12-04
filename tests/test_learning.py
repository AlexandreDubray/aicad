import pytest
from conftest import needs_learning

import aicad as ac
from aicad import CheckpointError, learning
from aicad.learning import SGD, Adam, AdamW, Dataset, Recipe


def latin_with_hint(n, hint):
    m = ac.Model()
    g = m.int_vars((n, n), domain=range(n))
    m.add(ac.all_different(r) for r in g)
    m.add(ac.all_different([g[i][j] for i in range(n)]) for j in range(n))
    m.add(ac.equal(g[0][0], hint))
    return m


def problems(count=8, n=3):
    return [latin_with_hint(n, i % n) for i in range(count)]


def test_split_is_reproducible_and_complete():
    ps = problems(10)
    a, b = Dataset.split(ps, seed=3), Dataset.split(ps, seed=3)
    assert [id(m) for m in a.train] == [id(m) for m in b.train]
    assert (len(a.train), len(a.validation)) == (8, 2)
    assert {id(m) for m in a} == {id(m) for m in ps}
    assert not {id(m) for m in a.train} & {id(m) for m in a.validation}
    more = Dataset.split(ps, 0.3, seed=0)
    assert (len(more.train), len(more.validation)) == (7, 3)


def test_split_keeps_both_sets_non_empty_and_refuses_nonsense():
    two = Dataset.split(problems(2), 0.01)
    assert (len(two.train), len(two.validation)) == (1, 1)
    nearly_all = Dataset.split(problems(5), 0.99)
    assert (len(nearly_all.train), len(nearly_all.validation)) == (1, 4)
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="strictly between"):
            Dataset.split(problems(4), bad)
    with pytest.raises(ValueError, match="at least two"):
        Dataset.split(problems(1))


def test_a_dataset_has_no_test_set():
    assert not hasattr(Dataset.split(problems(4)), "test")


def test_dataset_needs_training_and_validation_problems():
    with pytest.raises(ValueError):
        Dataset(train=[], validation=problems(1))
    with pytest.raises(ValueError):
        Dataset(train=problems(1), validation=[])


def test_recipe_replace_routes_names():
    r = Recipe.named("consformer-mdd")
    s = r.replace(epochs=3, embedding_size=16, order=(1, 0))
    assert (s.training.epochs, s.network.embedding_size, s.order) == (3, 16, (1, 0))
    assert r.training.epochs == 10  # the original is untouched
    with pytest.raises(TypeError):
        r.replace(epoch=3)
    with pytest.raises(ValueError):
        Recipe.named("nope")


def test_bp_rounds_is_a_recipe_setting_of_the_mdd_loss():
    r = Recipe.named("consformer-mdd")
    assert r.bp_rounds == 0
    assert r.replace(bp_rounds=1).bp_rounds == 1
    assert r.replace(bp_rounds=7).bp_rounds == 7
    assert r.bp_rounds == 0  # the original is untouched
    for bad in (-1, 1.5, "2", True):
        with pytest.raises(ValueError):
            r.replace(bp_rounds=bad)


def test_gumbel_scale_is_a_recipe_setting_of_the_mdd_loss():
    r = Recipe.named("consformer-mdd")
    assert r.gumbel_scale == 1.0
    assert r.replace(gumbel_scale=0.0).gumbel_scale == 0.0
    assert r.replace(gumbel_scale=0.5).gumbel_scale == 0.5
    assert r.gumbel_scale == 1.0  # the original is untouched
    for bad in (-1.0, float("nan"), float("inf"), "1", True):
        with pytest.raises(ValueError):
            r.replace(gumbel_scale=bad)


def test_the_default_optimiser_is_adam_and_its_settings_can_be_replaced():
    r = Recipe.named("consformer")
    assert r.training.optimiser == Adam()
    s = r.replace(lr=1e-3, beta_1=0.8)
    assert s.training.optimiser == Adam(lr=1e-3, beta_1=0.8)
    assert r.training.optimiser.lr == 3e-4  # the original is untouched


def test_replacing_the_optimiser_changes_which_settings_exist():
    r = Recipe.named("consformer")
    with pytest.raises(TypeError):
        r.replace(momentum=0.9)  # Adam has no momentum
    s = r.replace(optimiser=SGD(), momentum=0.9, lr=0.1)
    assert s.training.optimiser == SGD(lr=0.1, momentum=0.9)
    with pytest.raises(TypeError):
        s.replace(beta_1=0.8)
    with pytest.raises(TypeError):
        r.replace(optimiser="adam")


def test_optimiser_settings_are_checked():
    with pytest.raises(ValueError):
        Adam(lr=0)
    with pytest.raises(ValueError, match="not both"):
        Adam(grad_clip_norm=1.0, grad_clip_value=1.0)
    with pytest.raises(ValueError):
        Adam(beta_1=1.0)
    with pytest.raises(ValueError, match="need a momentum"):
        SGD(nesterov=True)
    with pytest.raises(ValueError):
        AdamW(weight_decay=-1.0)


@pytest.mark.parametrize(
    "optimiser",
    [
        Adam(lr=1e-2, weight_decay=1e-3, grad_clip_norm=1.0),
        AdamW(lr=1e-2, grad_clip_value=1.0),
        SGD(lr=1e-2, momentum=0.9, nesterov=True, grad_clip_norm=5.0),
    ],
)
@needs_learning
def test_every_optimiser_trains(tmp_path, optimiser):
    ckpt = learning.fit(
        problems(6),
        "consformer",
        checkpoint_dir=tmp_path / type(optimiser).__name__,
        seed=0,
        optimiser=optimiser,
        epochs=2,
        validation_interval=1,
        batch_size=2,
        embedding_size=8,
        hidden_size=8,
        expand_size=8,
    )
    assert ckpt.domain_size == 3


def test_destroy_is_a_training_setting():
    r = Recipe.named("consformer")
    assert r.training.destroy == "random"
    assert r.replace(destroy="worst").training.destroy == "worst"
    with pytest.raises(ValueError):
        r.replace(destroy="nope")


def test_load_checks_the_checkpoint(tmp_path):
    with pytest.raises(CheckpointError):
        learning.load(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "weights.mpk").write_bytes(b"")
    with pytest.raises(CheckpointError):
        learning.load(tmp_path)  # no domain_size


@needs_learning
@pytest.mark.parametrize("bp_rounds", [0, 1, 3])
def test_fit_with_the_mdd_loss_for_any_number_of_bp_rounds(tmp_path, bp_rounds):
    ckpt = learning.fit(
        Dataset.split(problems(8), 0.25, seed=0),
        "consformer-mdd",
        checkpoint_dir=tmp_path / "ckpt",
        seed=0,
        epochs=2,
        batch_size=2,
        validation_interval=1,
        embedding_size=16,
        hidden_size=16,
        expand_size=16,
        bp_rounds=bp_rounds,
    )
    assert ckpt.domain_size == 3


def test_bp_tolerance_is_a_recipe_setting_of_the_mdd_loss():
    r = Recipe.named("consformer-mdd")
    assert r.bp_tolerance == 0.0
    assert r.replace(bp_tolerance=1e-3).bp_tolerance == 1e-3
    for bad in (-1e-3, float("nan"), float("inf"), "1", True):
        with pytest.raises(ValueError):
            r.replace(bp_tolerance=bad)


@needs_learning
def test_fit_with_the_mdd_loss_and_a_bp_tolerance(tmp_path):
    ckpt = learning.fit(
        Dataset.split(problems(8), 0.25, seed=0),
        "consformer-mdd",
        checkpoint_dir=tmp_path / "ckpt",
        seed=0,
        epochs=2,
        batch_size=2,
        validation_interval=1,
        embedding_size=16,
        hidden_size=16,
        expand_size=16,
        bp_rounds=20,
        bp_tolerance=1e-3,
    )
    assert ckpt.domain_size == 3


@needs_learning
@pytest.mark.parametrize("destroy", ["related", "unit"])
@pytest.mark.parametrize("bp_rounds", [0, 2])
def test_fit_with_the_mdd_loss_and_a_destroy_operator(tmp_path, bp_rounds, destroy):
    ckpt = learning.fit(
        Dataset.split(problems(8), 0.25, seed=0),
        "consformer-mdd",
        checkpoint_dir=tmp_path / "ckpt",
        seed=0,
        epochs=2,
        batch_size=2,
        validation_interval=1,
        embedding_size=16,
        hidden_size=16,
        expand_size=16,
        destroy=destroy,
        mask_fraction=0.5,
        bp_rounds=bp_rounds,
    )
    assert ckpt.domain_size == 3


@needs_learning
@pytest.mark.parametrize("gumbel_scale", [0.0, 0.5, 1.0])
def test_fit_with_the_mdd_loss_for_any_gumbel_scale(tmp_path, gumbel_scale):
    ckpt = learning.fit(
        Dataset.split(problems(8), 0.25, seed=0),
        "consformer-mdd",
        checkpoint_dir=tmp_path / "ckpt",
        seed=0,
        epochs=2,
        batch_size=2,
        validation_interval=1,
        embedding_size=16,
        hidden_size=16,
        expand_size=16,
        bp_rounds=1,
        gumbel_scale=gumbel_scale,
    )
    assert ckpt.domain_size == 3


@needs_learning
@pytest.mark.parametrize("recipe", ["consformer", "consformer-mdd"])
def test_fit_then_solve_with_the_checkpoint(tmp_path, recipe):
    data = Dataset.split(problems(8), 0.25, seed=0)
    ckpt = learning.fit(
        data,
        recipe,
        checkpoint_dir=tmp_path / recipe,
        seed=0,
        epochs=2,
        batch_size=2,
        validation_interval=1,
        embedding_size=16,
        hidden_size=16,
        expand_size=16,
    )
    assert ckpt.domain_size == 3  # 'auto': covers the values 0..2
    assert learning.load(ckpt.path).config == ckpt.config
    test = problems(3)
    for method in (
        ac.NeuralPriorSearch(ckpt),
        ac.NeuralPriorBPSearch(ckpt.path),
        ac.NeuralRelaxedMddSearch(ckpt, width=2, max_passes=1, temperature=2.0),
        ac.NeuralRelaxedMddSearch(ckpt, width=2, split="most_parents"),
        ac.NeuralRelaxedMddSearch(ckpt, width=2, split="spread_states"),
    ):
        results = ac.local_search(test, method, ac.Limits(iterations=30), seed=0)
        assert len(results) == 3
        for m, r in zip(test, results):
            if r.found:
                assert m.check(r.assignment)


def impossible_latin(n=3):
    """A latin square with two equal cells in its first row: no solution."""
    m = ac.Model()
    g = m.int_vars((n, n), domain=range(n))
    m.add(ac.all_different(r) for r in g)
    m.add(ac.all_different([g[i][j] for i in range(n)]) for j in range(n))
    m.add(ac.equal(g[0][0], 0))
    m.add(ac.equal(g[0][1], 0))
    return m


@needs_learning
def test_the_relaxed_mdd_search_settles_what_its_diagrams_prove(tmp_path):
    ckpt = learning.fit(
        Dataset.split(problems(8), 0.25, seed=0),
        "consformer",
        checkpoint_dir=tmp_path / "ckpt",
        seed=0,
        epochs=1,
        batch_size=2,
        validation_interval=1,
        embedding_size=8,
        hidden_size=8,
        expand_size=8,
    )
    test = [latin_with_hint(3, 0), impossible_latin()]
    # Wide enough to be exact: the first has a path of exact nodes, the second no path at all.
    exact = ac.local_search(test, ac.NeuralRelaxedMddSearch(ckpt, width=100), ac.Limits(iterations=5))
    assert exact[0].status is ac.Status.FEASIBLE and test[0].check(exact[0].assignment)
    assert exact[1].status is ac.Status.INFEASIBLE and exact[1].assignment is None
    assert exact[0].iterations == 0 and exact[1].iterations == 0
    # A node limit stops the compilation of the first early: it is then searched, and found
    # (or not) by the steps, never proved infeasible.
    limited = ac.NeuralRelaxedMddSearch(
        ckpt, width=100, compile_limits=ac.CompileLimits().with_node_limit(3)
    )
    first = ac.local_search(test[0], limited, ac.Limits(iterations=50), seed=0)
    assert first.status is not ac.Status.INFEASIBLE
    if first.found:
        assert test[0].check(first.assignment)
    # The same seed gives the same run.
    again = ac.local_search(test[0], limited, ac.Limits(iterations=50), seed=0)
    assert (again.status, again.assignment, again.iterations) == (
        first.status,
        first.assignment,
        first.iterations,
    )


@needs_learning
def test_the_relaxed_mdd_search_takes_an_order(tmp_path):
    ckpt = learning.fit(
        problems(6),
        "consformer",
        checkpoint_dir=tmp_path / "order",
        seed=0,
        epochs=1,
        batch_size=2,
        validation_interval=1,
        embedding_size=8,
        hidden_size=8,
        expand_size=8,
    )
    test = latin_with_hint(3, 0)
    # Column by column, as variables or as indices: wide enough to be exact, so settled at once.
    by_columns = [test.variables[3 * row + col] for col in range(3) for row in range(3)]
    for order in (by_columns, [v.index for v in by_columns]):
        search = ac.NeuralRelaxedMddSearch(ckpt, width=100, order=order)
        result = ac.local_search(test, search, ac.Limits(iterations=5))
        assert result.status is ac.Status.FEASIBLE and result.iterations == 0
    # An order that does not list every variable of the problem is refused when the search starts.
    for order, message in ((range(8), "does not list variable 8"), (range(10), "has 9 variables")):
        search = ac.NeuralRelaxedMddSearch(ckpt, width=4, order=list(order))
        with pytest.raises(ValueError, match=message):
            ac.local_search(test, search, ac.Limits(iterations=1))


def rostering(seed):
    """3 nurses on 2 days, 0 off and 1, 2 the shifts: each nurse works one day (among), takes
    shift 2 at most once (gcc), and each day has a nurse on shift 1 (at_least)."""
    m = ac.Model()
    x = m.int_vars((3, 2), domain=range(3))
    for nurse in x:
        m.add(ac.among(nurse, [1, 2], 1, 1))
        m.add(ac.gcc(nurse, [(2, 0, 1)]))
    for day in range(2):
        m.add(ac.at_least([x[nurse][day] for nurse in range(3)], [1], 1 + seed % 2))
    return m


@needs_learning
def test_the_consformer_loss_trains_on_counting_constraints(tmp_path):
    ckpt = learning.fit(
        [rostering(i) for i in range(6)],
        "consformer",
        checkpoint_dir=tmp_path / "counting",
        seed=0,
        epochs=2,
        validation_interval=1,
        batch_size=2,
        embedding_size=8,
        hidden_size=8,
        expand_size=8,
    )
    assert ckpt.domain_size == 3


@needs_learning
def test_fit_takes_a_plain_list_and_a_domain_size(tmp_path):
    ckpt = learning.fit(
        problems(6),
        "consformer",
        checkpoint_dir=tmp_path / "plain",
        seed=1,
        epochs=1,
        validation_interval=1,
        batch_size=2,
        domain_size=5,
        embedding_size=8,
        hidden_size=8,
        expand_size=8,
    )
    assert ckpt.domain_size == 5


@needs_learning
def test_fit_rejects_unknown_settings(tmp_path):
    with pytest.raises(TypeError):
        learning.fit(problems(4), checkpoint_dir=tmp_path, epoch=1)


@needs_learning
def test_fit_refuses_a_run_that_would_never_validate(tmp_path):
    with pytest.raises(ValueError, match="never be validated"):
        learning.fit(problems(4), checkpoint_dir=tmp_path, epochs=2, validation_interval=10)


@needs_learning
def test_training_can_start_from_the_weights_of_an_earlier_checkpoint(tmp_path):
    settings = dict(
        epochs=1,
        validation_interval=1,
        batch_size=2,
        embedding_size=8,
        hidden_size=8,
        expand_size=8,
    )
    first = tmp_path / "first"
    learning.fit(problems(6), "consformer", checkpoint_dir=first, seed=0, **settings)
    resumed = learning.fit(
        problems(6),
        "consformer",
        checkpoint_dir=tmp_path / "resumed",
        seed=0,
        initial_weights=first,
        **settings,
    )
    assert (resumed.path / "weights.mpk").is_file()


@needs_learning
def test_missing_initial_weights_are_an_error(tmp_path):
    with pytest.raises(CheckpointError, match="nowhere"):
        learning.fit(
            problems(6),
            "consformer",
            checkpoint_dir=tmp_path / "out",
            initial_weights=tmp_path / "nowhere",
            epochs=1,
            validation_interval=1,
            embedding_size=8,
            hidden_size=8,
            expand_size=8,
        )


@pytest.mark.skipif(ac.HAS_LEARNING, reason="checks the build without the learning feature")
def test_a_build_without_learning_refuses_training_and_neural_searches_clearly(tmp_path):
    with pytest.raises(ac.FeatureUnavailableError, match="learning"):
        learning.fit(problems(4), checkpoint_dir=tmp_path, epochs=1, validation_interval=1)
    with pytest.raises(ac.FeatureUnavailableError, match="NeuralPriorSearch"):
        ac.NeuralPriorSearch(tmp_path)
    with pytest.raises(ac.FeatureUnavailableError, match="NeuralPriorBPSearch"):
        ac.NeuralPriorBPSearch(tmp_path)
    with pytest.raises(ac.FeatureUnavailableError, match="NeuralRelaxedMddSearch"):
        ac.NeuralRelaxedMddSearch(tmp_path)
