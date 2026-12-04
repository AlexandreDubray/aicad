---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Local search

A compiled diagram answers questions about a model; a **local search** finds solutions to problems
that are too large to compile. Every search of `aicad` runs the same loop. It starts from a random
assignment, and at each iteration *destroys* some variables (frees them) and *repairs* them (picks
new values that satisfy the constraints as well as it can), until it finds a solution or reaches
a limit. The searches differ only in how they repair:

- {class}`~aicad.BeliefPropagationSearch` repairs with belief propagation on the diagrams of the
  constraints, from uniform probabilities. It needs nothing but the problem.
- {class}`~aicad.NeuralPriorSearch` and {class}`~aicad.NeuralPriorBPSearch` start from the
  predictions of a trained network (see [](learning.md); `aicad-learning`).
- {class}`~aicad.NeuralRelaxedMddSearch` also starts from a trained network, and repairs along a
  path of a relaxed diagram of the whole model, of at most `width` nodes per layer, sampled with
  the network's probabilities (`aicad-learning`). Its `order` sets the order of the layers, as the
  `order` of {class}`~aicad.Compiler`: it decides what a narrow diagram can hold, so when the
  constraints follow a structure (one count per row of a grid, say), an order that finishes each
  row before the next can remove far more assignments than the automatic one.

A local search finds solutions but cannot prove that there are none, with one exception: the
relaxed diagram of {class}`~aicad.NeuralRelaxedMddSearch` holds every solution, so a diagram
without any path proves the model infeasible (`Status.INFEASIBLE`), and a path of exact nodes is a
solution found before the first step. Otherwise, to prove that a model has no solution, compile it.

## A problem family

The examples use random graph colourings: a graph with 30 nodes and 3 colours, drawn so that a
colouring is known to exist. Generating problems is up to you; the library only sees the models.

```{code-cell} python
import random
import aicad as ac

def coloring(rng, nodes, colours, degree):
    """A random feasible graph colouring: hide a colouring, draw edges between nodes of other colours."""
    hidden = [rng.randrange(colours) for _ in range(nodes)]
    model = ac.Model()
    colour = model.int_vars(nodes, domain=range(colours))
    pairs = [(i, j) for i in range(nodes) for j in range(i + 1, nodes) if hidden[i] != hidden[j]]
    probability = min(1.0, degree * nodes / 2 / len(pairs))
    for i, j in pairs:
        if rng.random() < probability:
            model.add(ac.not_equal(colour[i], colour[j]))
    return model

rng = random.Random(0)
problems = [coloring(rng, nodes=30, colours=3, degree=4.0) for _ in range(20)]
print(problems[0])
```

## Running a search

`local_search` takes a problem (or a list of problems, stepped together as one batch), a search and
its limits. A {class}`~aicad.Limits` applies to each problem separately; whichever limit is
reached first stops the search.

```{code-cell} python
limits = ac.Limits(time=5, iterations=300)

search = ac.BeliefPropagationSearch()
results = ac.local_search(problems, search, limits, seed=0)
print(f"destroy everything: solved {sum(r.found for r in results)} of {len(problems)}")
```

The default search destroys every variable at each iteration, which is a restart from scratch.
`with_` makes a copy of a search with some options changed. Destroying only a fraction of the
variables makes it a real local search; `destroy` chooses which ones: at `"random"`, where the
constraints are violated (`"worst"`), or around a variable (`"related"`).

```{code-cell} python
for destroy in ("random", "worst", "related"):
    variant = search.with_(destroy=destroy, destroy_fraction=0.2)
    results = ac.local_search(problems, variant, limits, seed=0)
    solved = [r for r in results if r.found]
    print(f"destroy {destroy:>8} 20%: solved {len(solved):>2} of {len(problems)}")
```

Problem knowledge enters through *destroy units*: groups of variables that a repair should change
together, declared on the model with {meth}`~aicad.Model.add_destroy_unit`. The `"unit"` operator
frees whole units, those with a variable in a violated constraint more often, until the destroy
fraction is reached; without declared units, it uses the scopes of the constraints that fit in the
fraction, so that a constraint over most of the variables never turns a repair into a restart.

## Results

A {class}`~aicad.Result` carries the assignment when one was found, and how the search went.

```{code-cell} python
best = search.with_(destroy="worst", destroy_fraction=0.2)
result = ac.local_search(problems[0], best, limits, seed=0)
print(result.status.value, "after", result.iterations, "iterations")
if result.found:
    assert problems[0].check(result.assignment)
```
