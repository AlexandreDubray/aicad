# Adding a constraint

A constraint is a Rust type that tells the MDD compiler what it forbids. The contract, the
protocol the compiler follows and the laws an implementation must obey are written once, in the
module documentation of `aicad::constraints` (the Rust documentation). This page lists the places
a constraint touches, in order, including the Python side. Start from `src/constraints/among.rs`,
the shortest constraint.

The set of constraints is **closed**: the compiler shares compiled structures between constraints of
the same shape through an enum (`ConstraintShapeKey`) that rebuilds each constraint. A constraint
therefore has to be added to this crate; it cannot be plugged in from another one.

## Steps

1. **Write the module** `src/constraints/<name>.rs`, with the `//!` header sections of the
   existing ones: meaning, how it compiles (property update, node merging, edge filtering), design
   notes, example. Say what an empty scope, a repeated variable and a changed domain do.
2. **Implement `Constraint` and `Propagator`**, and a property type implementing `Property` (the
   `Propagator::Property` associated type). The property is plain data: every operation on it
   (folding an edge, merging, filtering) is a method of `Propagator`, and the value of an edge reaches
   them as a `Propagator::Symbol`, computed once per value by `Propagator::symbol`. Keep the
   property small, since the compiler stores millions of them. The
   constructor should panic, with a clear message, on input that cannot mean anything.
   `is_satisfied` is the specification: everything else is an implementation of it that can be wrong.
3. **Declare it** in `src/constraints/mod.rs` (module, re-exports, and the `sealed::Sealed` impls
   of the constraint and of its property) and add a builder in `builders.rs` that creates the
   constraint and adds it to a `Problem`.
4. **Add a variant to `ConstraintShapeKey`** (in `src/modelling/constraint.rs`) and to `arity`, and
   return it from `structural_key`. The key must hold everything the compiled structure depends on
   and nothing else, in a canonical form: sort sets, so that two declarations in a different order
   share a structure.
5. **Rebuild it in the arena**: add the case to `instantiate_constraint` in `src/mdd/arena.rs`. The
   match is exhaustive, so the compiler points at it.
6. **Wire it into the compiler**: add the name of its type to the list of `for_each_kind!` in
   `src/mdd/compiler/kinds.rs`. Everything the compiler needs per kind (the variant of `Kind`, the arms
   of `group!`, the downcast that sorts constraints into groups) is generated from that list.
   The property type must be `Clone + PartialEq + Eq + Hash + Debug`; equality and hashing compare
   the state, and the property holds nothing else.
7. **Expose it to Python**:
   - a method on `PyProblem` in `src/bindings/problem.rs` that checks its arguments and calls the
     builder (errors are `PyValueError`s with a message that names the argument);
   - a constraint class and a function in `python/aicad/model.py`, validating the arguments
     with the helpers there and calling the native method in `_apply`;
   - an export in `python/aicad/__init__.py`, an entry in `python/aicad/_core.pyi`, and a line
     in `docs/api.md`.
8. **Document it** where users look: the docstring of the Python function (with a small doctest)
   and, if it opens a new kind of model, a sentence in the modelling chapter of the Python and Rust guides.

## Binary constraints

A constraint on two variables `x` and `y` (with `x` first in the order) can only hold, between
their layers, the values of `x` going down and the values of `y` going up. Those properties do
not depend on the other variable, so every binary constraint on `x` computes the same top-down
property, and the compiler can store it once for all of them. A graph colouring has tens of
`NotEquals` per variable, and stores about ten times fewer properties this way.

To get this, a binary constraint implements `Propagator::shared_summary`. `NotEquals`
(`src/constraints/not_equals.rs`) is the model to follow. The requirements are listed in the
"Binary constraints" section of the `aicad::constraints` module documentation:

- number the values of each variable on their own, the same in every constraint on it;
- use both bits of a value as its symbol, one per numbering;
- fold top-down with the first variable's bit and bottom-up with the second's;
- filter against the other side.

They come with a law (law 8) and two tests to extend: `constraints_that_share_a_summary_compute_the_same_property`
in `src/constraints/test_contract.rs`, and `shared_properties_give_the_diagram_of_properties_of_their_own`
in `src/mdd/compiler/test_mdd.rs`. A constraint on more than two variables keeps the default,
`None`. How the compiler stores shared properties is in [](data-structures.md), "Shared properties".

## Worked example: `Sum`

`Sum` ($\sum_i x_i = t$) is the smallest constraint that needs a real summary, so every step above can be
read on it. All the Rust below is pulled from the source, not retyped.

**The idea.** A node of the diagram has to remember, for the paths that reach it, what the rest of
the diagram needs to know about the sum so far. Remembering every possible partial sum would give as
many nodes as sums. `Sum` keeps only the smallest and the largest, an interval, which is cheap and
lets the compiler discard an edge whose paths cannot reach the target.

**The property** (step 2) holds that interval. `isize::MAX` and `isize::MIN` are the sentinels of
"no path yet", which is the identity of the fold:

```{literalinclude} ../../src/constraints/sum.rs
:language: rust
:start-at: struct SumProperty {
:end-at: }
```

**Folding and merging** are the two operations the compiler uses to build and shrink properties. An
edge of value `v` in the scope shifts the interval of its parent by `v` (the symbol of a value is the
value itself); an edge out of the scope adds nothing, and its parent's interval is merged as it is.
Several parents are combined by widening; merging two nodes does the same.

The compiler only stores a constraint's properties between the first and the last layer of its
scope: above, no path has assigned any of its variables and the top-down property is the same on
every node; below, its edges have all been filtered and only the bottom-up property, the same on
every node, would still be read. Those two constants stand in where the properties are not stored,
and nodes are never told apart by a constraint outside its scope.

```{literalinclude} ../../src/constraints/sum.rs
:language: rust
:start-at: fn update(&self, property: &mut SumProperty, parent: &SumProperty, delta: isize) {
:end-before: fn push_order_key
:dedent: 4
```

**Filtering** is what makes the diagram smaller. An edge between a parent whose sums lie in
$[m_p, M_p]$ and a child in $[m_c, M_c]$ lies on paths whose total is somewhere in
$[m_p + v + m_c,\ M_p + v + M_c]$; if the target is outside, the edge goes:

```{literalinclude} ../../src/constraints/sum.rs
:language: rust
:start-at: // A node without any path (the sentinels)
:end-at: local_min > self.target || local_max < self.target
:dedent: 8
```

This is bounds reasoning: a total inside the interval that no path reaches is not detected, so a
compiled diagram may keep paths that do not sum to the target until nodes are split enough for the
intervals to become points. That is why the tests compare with `is_satisfied` and a brute-force
count, and why the module header says it.

**The key** (step 4) holds the arity and the target, and nothing else:

```{literalinclude} ../../src/constraints/sum.rs
:language: rust
:start-at: fn structural_key(&self, _problem: &Problem) -> ConstraintShapeKey {
:end-before: fn update_variable_ordering
:dedent: 4
```

and the arena rebuilds a `Sum` from it on a synthetic problem (step 5):

```{literalinclude} ../../src/mdd/arena.rs
:language: rust
:start-at: ConstraintShapeKey::Sum { arity: _, target } => {
:end-at: synthetic_problem))
:dedent: 8
:append: "}"
```

The constructor refuses a repeated variable, because the property cannot tell how many times a layer
counts:

```{literalinclude} ../../src/constraints/sum.rs
:language: rust
:start-at: let distinct: FxHashSet<VariableIndex> = variables.iter().copied().collect();
:end-before: Self {
:dedent: 8
```

**The builder and the Python side** (steps 3 and 7) are a few lines each:

```rust
// src/constraints/builders.rs
pub fn sum(problem: &mut Problem, variables: Vec<VariableIndex>, target: isize) -> ConstraintIndex {
    problem.add_constraint(Sum::new(variables, target, problem))
}

// src/bindings/problem.rs, a method of PyProblem
fn add_sum(&mut self, scope: Vec<usize>, target: isize) -> PyResult<()> {
    let vars = scope.into_iter().map(VariableIndex).collect();
    sum(self.mutate()?, vars, target);
    Ok(())
}
```

```python
# python/aicad/model.py
@dataclass(frozen=True)
class _SumEquals(Constraint):
    scope: Tuple[Var, ...]
    target: int

    def _apply(self, native: Any) -> None:
        native.add_sum(_idx(self.scope), self.target)


def sum_equals(variables: Iterable[Var], target: int) -> Constraint:
    """The variables add up to ``target``. Values may be negative."""
    scope = _variables(variables, "sum_equals", distinct=True)
    return _SumEquals(scope, operator.index(target))
```

Python validates the shape of the input (`distinct=True` rejects a repeated variable with a
`ModelError` that names the function); Rust owns what the constraint means.

## Tests

- The compiled MDD must contain every solution at every width and be exact once fully refined,
  compared with `is_satisfied` and a brute-force enumeration on small instances. Add the
  constraint to `tests/brute_force.rs` (a variant of `Kind` and its generator in `Builder::add`,
  and a test of its own), which checks this under every ordering, merge heuristic, width and
  number of passes. `cargo test` runs 30 problems per family; for a longer search run
  `AICAD_BRUTE_SEEDS=1000 cargo test --release --test brute_force`.
- Add an instance of the constraint to `test_contract` (`src/constraints/test_contract.rs`),
  which checks the laws of the contract (identity, merge, update direction).
- Add it to the oracle in `tests/oracle.py`, so that the Python tests compare compiled solution
  counts with a brute-force count, and add a Python test for the argument validation.
