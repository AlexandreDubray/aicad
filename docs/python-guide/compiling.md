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

# Compiling a model

A {class}`~aicad.Compiler` turns a model into a decision diagram, an {class}`~aicad.MDD`. In
an **exact** diagram every path from the root to the sink is one solution of the model, so
questions about the solutions are answered by reading the diagram instead of searching: how many
there are, a random one, whether there is any.

```{code-cell} python
import aicad as ac

# A 4 x 4 latin square: every row and every column holds each of 0..3 once.
n = 4
model = ac.Model()
grid = model.int_vars((n, n), domain=range(n))
model.add(ac.all_different(row) for row in grid)
model.add(ac.all_different([grid[i][j] for i in range(n)]) for j in range(n))

compiler = ac.Compiler(model)
mdd = compiler.compile()
print(mdd)
print("solutions:", mdd.count())
```

A compiler is made for a model as it is at that moment. If you add constraints afterwards, make a
new compiler.

## Heuristics

Two heuristics drive the compilation. They decide how large the diagram gets, never what it
contains.

`order`
: the variable of each layer, from the root to the sink. `"auto"`, the default, is the
  min-dom-max-linked heuristic: it starts with the variable of smallest domain, then takes the one
  most linked to those already placed. A list of variables gives your own order.

`merge`
: which nodes are joined when a layer is full, so it only matters for relaxed diagrams (next
  chapter). The default is `"state_similarity"`.

```{code-cell} python
auto = ac.Compiler(model, order="auto").compile()
print("nodes per layer, auto order:", auto.widths)

row_by_row = [grid[i][j] for i in range(n) for j in range(n)]
by_rows = ac.Compiler(model, order=row_by_row).compile()
print("nodes per layer, row by row:", by_rows.widths)

assert by_rows.count() == auto.count()   # same solutions, other shape
```

## Reading the diagram

```{code-cell} python
ac.set_seed(0)
for values in mdd.sample(3):             # in an exact diagram, every solution is equally likely
    assert model.check(values)
    print(values)

print("one solution:", mdd.solution())
```

A solution is a list of values in the order of `model.variables`, like any assignment.

## Unsatisfiable models

Contradictory constraints are detected during compilation, and an exact diagram is then a proof.

```{code-cell} python
model.add(ac.equal(grid[0][0], 2))
model.add(ac.equal(grid[0][1], 2))       # the same value twice in the first row
impossible = ac.Compiler(model).compile()
print("unsatisfiable:", impossible.is_unsat, "- solutions:", impossible.count(), "-", impossible.solution())
```

## Drawing

`to_dot` returns a [Graphviz](https://graphviz.org) description (`dot -Tpdf`) of a diagram,
practical for small ones.

```{code-cell} python
small = ac.Model()
x = small.int_vars(3, domain=range(3))
small.add(ac.all_different(x))
print(ac.Compiler(small).compile().to_dot()[:200], "...")
```

## Limits and Ctrl-C

An exact diagram can be too large to build: nothing else bounds the time and the memory of an
exact compilation. {class}`~aicad.CompileLimits` bounds them, by a number of seconds and by a
number of nodes. When a limit is reached, the compilation returns the diagram it has built so
far: a valid relaxation, in which every solution is still a path but some paths are not solutions.
{attr}`~aicad.MDD.is_exact` and {attr}`~aicad.MDD.stop_reason` tell, and
{meth}`~aicad.MDD.refine` continues from it.

```{code-cell} python
permutations = ac.Model()
x = permutations.int_vars(10, domain=range(10))
permutations.add(ac.all_different(x))
limited = ac.Compiler(permutations).compile(limits=ac.CompileLimits().with_node_limit(500))
print(limited, "- exact:", limited.is_exact, "- stopped by:", limited.stop_reason)

limited.refine()                          # no limit this time: on to the exact diagram
print(limited, "- solutions:", limited.count())
```

A compilation or a refinement can also be stopped with Ctrl-C, which raises `KeyboardInterrupt`.
They run without holding the GIL, so other Python threads keep running meanwhile; Python only
handles Ctrl-C in its main thread, so a compilation run from another thread can only be stopped by
its limits. The next chapter shows how to bound the width of the diagram instead.
