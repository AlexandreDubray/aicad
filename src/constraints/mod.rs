//! Constraints, and the contract that lets the MDD compiler use them.
//!
//! This page is the reference for anyone who uses a constraint through its traits or adds a new
//! one. The meaning of each constraint and the way it is compiled are in its own module:
//! [`AllDifferent`], [`NotEquals`], [`Sum`], [`Among`], [`AtLeast`], [`Gcc`], [`Regular`],
//! [`Table`] and [`Disjunctive`].
//!
//! # Meaning
//!
//! A constraint restricts the values taken by the variables of its *scope*. It is made of two
//! parts, one trait each:
//!
//! - [`Constraint`] is the constraint itself: its scope, the test
//!   [`is_satisfied`](Constraint::is_satisfied) that defines what it means, its structural key,
//!   and the filtering of the edges of an MDD.
//! - [`Property`] and [`Propagator`] (see the [`propagator`] module) are the state that the
//!   compiler attaches to every node of the MDD for this constraint (plain data), and the
//!   operations the compiler runs on it (methods of the constraint). A property summarises the partial assignments (restricted to the scope)
//!   of the paths that reach the node, or that leave it. What is summarised, and how coarsely, is
//!   the whole design of a constraint: see the table [below](#the-constraints).
//!
//! [`is_satisfied`](Constraint::is_satisfied) is the specification. Everything else is an
//! implementation of it that can be wrong, and the tests of every constraint compare the compiled
//! MDD with it on small instances.
//!
//! # How a constraint is compiled
//!
//! ## Setup
//!
//! [`Compiler::new`](crate::mdd::Compiler::new) receives the constraints to compile.
//!
//! 1. The variables of the MDD are the union of the scopes. A variable that is in no scope has no
//!    layer, and a constraint with an empty scope is never seen by the compilation.
//! 2. The ordering heuristic chooses the order of the layers. It is then repaired so that every
//!    pair of [`precedence_edges`](Constraint::precedence_edges) holds, which is how
//!    [`Regular`] gets its variables in the order of its automaton.
//! 3. [`update_variable_ordering`](Constraint::update_variable_ordering) is called once on every
//!    constraint with the final order, before any property is created. This is when a constraint
//!    learns which layers are its own ([`is_layer_in_scope`](Constraint::is_layer_in_scope) is
//!    meaningless before), and when it can build what depends on the order, as [`Table`] does with
//!    its MDD.
//!
//! ## Properties
//!
//! Every node has, for every constraint, a *top-down* property that summarises the paths from the
//! root to the node and a *bottom-up* one for the paths from the node to the sink. Only the
//! layers in the scope of the constraint count; the others copy the property.
//!
//! - The top-down property of the root is [`empty_property`](Propagator::empty_property), and the
//!   bottom-up property of the sink is
//!   [`empty_property_backward`](Propagator::empty_property_backward): the summary of the empty
//!   path.
//! - Every other property is computed as a **fold**. It starts from
//!   [`identity_property`](Propagator::identity_property), the summary of no path at all, and
//!   absorbs one incident edge at a time: [`update`](Propagator::update) with the parent's
//!   property for the edges above a node, and
//!   [`update_backward`](Propagator::update_backward) with the child's for the edges
//!   below, when the layer of the edge is in the scope; otherwise the edge adds nothing, and the
//!   neighbour's property is absorbed as it is with [`absorb`](Propagator::absorb) (or
//!   [`absorb_backward`](Propagator::absorb_backward)), which is [`merge`](Propagator::merge)
//!   unless the property has parts that only one direction folds. A fold accumulates; it never
//!   overwrites.
//! - The value of an edge reaches a constraint as a *symbol*, what the constraint reads of it (a
//!   bit, a letter of an automaton, whether it is counted), computed once per value of each layer
//!   of the scope with [`symbol`](Propagator::symbol).
//!
//! ## Merging and collapsing
//!
//! To keep a layer under the width limit, the compiler merges two nodes: their properties are
//! combined with [`merge`](Propagator::merge), and the merged node keeps the edges of
//! both. The merged property must describe at least the paths of both, so a merged node accepts
//! more than the nodes it replaces: this is a relaxation.
//!
//! Two nodes whose top-down and bottom-up properties are equal for every constraint (compared
//! with the standard [`PartialEq`] and [`Hash`] of the property types) are collapsed into
//! one without any loss. [`push_order_key`](Propagator::push_order_key) gives the coordinates used
//! by the similarity-based merge heuristic to decide which nodes to merge.
//!
//! ## Edge filtering
//!
//! Once the properties of a layer are up to date, every edge of a layer in the scope of the
//! constraint is given to
//! [`is_assignment_invalid`](Propagator::is_assignment_invalid), with the top-down property of its
//! parent, the bottom-up property of its child and its symbol. If the answer is true the edge is
//! removed, and so are the nodes that this leaves without parent or child.
//!
//! # Laws
//!
//! A constraint is correct if its properties obey the following. They are checked on every
//! constraint by the tests of this module, with no MDD involved.
//!
//! 1. **Merge is a join.** `merge` is idempotent, commutative and associative, and
//!    [`identity_property`](Propagator::identity_property) is neutral for it.
//! 2. **A fold is a merge.** Absorbing two edges with `update` (or `update_backward`) gives the
//!    same property, whatever the order, as merging the properties obtained from each edge alone.
//! 3. **Equality is faithful.** Equal properties have equal hashes, and filter the same edges, so
//!    collapsing them loses nothing. Equality may be finer than the filtering needs, never
//!    coarser.
//! 4. **Filtering is sound.** For an assignment that satisfies the constraint,
//!    [`is_assignment_invalid`](Propagator::is_assignment_invalid) is never true on its edges,
//!    whether the properties come from that single path or from nodes obtained by merging any
//!    number of paths. It may be false on an edge that no solution uses: that is incompleteness,
//!    and the price of a relaxation.
//! 5. **Order keys have a fixed length** and hold finite numbers.
//! 6. **A single path is a single state.** The property of one path, and the empty property of
//!    the root, answer true to [`is_single_state`](Propagator::is_single_state). Merging
//!    two paths in different states gives a property that answers false, unless the constraint
//!    has nothing left to decide (see each module).
//! 7. **Absorbing is a join.** [`absorb`](Propagator::absorb) and
//!    [`absorb_backward`](Propagator::absorb_backward) are idempotent and commutative in the
//!    property absorbed: absorbing the same neighbour twice, or two neighbours in either order,
//!    gives the same property. The compiler relies on it to absorb each neighbour of a node once,
//!    however many edges lead to it.
//! 8. **A shared summary is the same property.** Two constraints of a kind that return the same
//!    [`shared_summary`](Propagator::shared_summary) for a direction compute equal properties in
//!    that direction, for every path and every merge of paths, at every layer where both store
//!    them, and give them equal order keys (see [Binary constraints](#binary-constraints)).
//!
//! A merged node can remove an edge that one of the nodes it replaces keeps, when that node holds
//! no solution at all: soundness is about solutions, not about every path. The tests also check
//! that, on the properties of a single path, every constraint removes an assignment that violates
//! it.
//!
//! # The constraints
//!
//! | Constraint | State of a node | Merge | Edge removed when | Single state when |
//! |---|---|---|---|---|
//! | [`AllDifferent`] | two bitsets of values: taken on all paths, taken on some path | intersection, union | the value is taken on all paths; too few values on some path for the variables above, below, or of the whole scope (pigeonhole, Hall sets) | the two sets are equal |
//! | [`NotEquals`] | bitset of the values of the first variable (top-down) or of the second (bottom-up), shared by every `NotEquals` on that variable | union | the other side holds only that value | `x` has one value, or `y` is assigned |
//! | [`Sum`] | interval of the sums | smallest min, largest max | the target is out of the interval (bounds only) | the interval is a point |
//! | [`Among`] | interval of the counts of values of a set | smallest min, largest max | the bounds are out of the interval (bounds only) | the interval is a point |
//! | [`AtLeast`] | the same, capped at the lower bound | smallest min, largest max | the largest count cannot reach the lower bound | the interval is a point |
//! | [`Gcc`] | one interval per bounded value, capped at its lower bound when its upper bound cannot bind | per value | a bound is out of its interval (bounds only) | every interval is a point |
//! | [`Regular`] | bitset of automaton states | union | no state of the parent leads into the child | at most one state |
//! | [`Table`] | sorted set of nodes of the reduced MDD of the tuples | union | no node of the parent leads into a node of the child | at most one node |
//! | [`ObjectiveBound`] | the cheapest partial cost of the objective | smallest | even the cheapest path through the edge exceeds the bound | always (it does not tell nodes apart, see [`Propagator::SHAPES_NODES`]) |
//! | [`Disjunctive`] | the two sets of [`AllDifferent`], plus the earliest completion time (top-down) or the latest start time (bottom-up), each as a best and a worst case | as [`AllDifferent`]; smallest best case, largest worst case (reversed bottom-up) | the job is placed already, a job cannot be placed anywhere, or it cannot end in its window | the sets are equal and each time has one case |
//!
//! "Bounds only" means that a count that is inside the interval but not reachable is not
//! detected: a compiled MDD can keep violating paths until nodes are split enough for the
//! intervals to shrink to single values.
//!
//! # Binary constraints
//!
//! A constraint on two variables `x` and `y`, with `x` before `y` in the order, stores its
//! properties at the layers between them (see "Live properties" in
//! [`mdd::compiler`](crate::mdd::Compiler)). There, no path has assigned `y` yet, so the top-down
//! property can only be about `x`; and the bottom-up property can only be about `y`. The most it
//! can hold is the set of values that `x` takes on the paths that reach the node (and that `y`
//! takes on the paths that leave it): that is the exact state of the constraint, and it does not
//! depend on the other variable. Every binary constraint on `x` therefore stores the same top-down
//! property, and in a graph colouring a variable has tens of `NotEquals`.
//!
//! The compiler stores such a property once, if the constraints say so with
//! [`shared_summary`](Propagator::shared_summary): the variable the property is about, and an
//! identifier of how its values are written. All the constraints that return the same summary
//! read one column (see "Shared properties" in the compiler's module documentation). On graph
//! colourings this stores about ten times fewer properties, and compiles 2.4 to 3.3 times faster
//! (gcol100-10 at widths 100 and 1000, gcol200-10 at width 100), for the same diagram.
//!
//! [`NotEquals`] is the one that does it today, and the model to follow. A binary constraint that
//! shares its properties must:
//!
//! 1. **Write the values of each variable in a numbering of that variable alone**, the same in
//!    every constraint on it: `NotEquals` numbers the sorted domain, and identifies the numbering
//!    by a hash of it ([`SharedSummary::numbering`]). A numbering over the union of the two
//!    domains would differ from one constraint to the next.
//! 2. **Give each value both of its bits as its symbol**: the compiler asks for the symbol of a
//!    value without saying whose layer it is, and the value is folded in the numbering of its own
//!    variable and filtered in the numbering of the other one. A value that is not in a
//!    variable's domain has no bit there, and conflicts with nothing of that variable.
//! 3. **Fold top-down with the first variable's bit and bottom-up with the second's**
//!    ([`update`](Propagator::update) and [`update_backward`](Propagator::update_backward)),
//!    which needs the order: [`update_variable_ordering`](Constraint::update_variable_ordering)
//!    records which variable comes first, before any symbol is asked for.
//! 4. **Filter against the other side**: an edge of the first variable reads the child's
//!    bottom-up set, an edge of the second the parent's top-down set.
//! 5. **Return the summaries**: the first variable for [`Direction::TopDown`], the second for
//!    [`Direction::BottomUp`], with the identifiers of their numberings; `None` on a repeated
//!    variable, which has no other side.
//! 6. **Test it**: add it to `constraints_that_share_a_summary_compute_the_same_property`
//!    (`test_contract.rs`), which checks law 8, and to the problems of
//!    `shared_properties_give_the_diagram_of_properties_of_their_own` (`mdd/compiler/test_mdd.rs`),
//!    which compiles them with and without sharing and compares the diagrams.
//!
//! The compiler folds a shared property with one of its constraints, at the layer of its variable
//! only, and absorbs everywhere else; it also starts, resets and merges it with that one. So
//! everything the constraints do to a property in that direction must be the same: the identity,
//! the empty properties, `merge` and `absorb`, and the order keys of a property. Each constraint
//! still filters and tells a single state from the shared property itself; the order keys are
//! given once, since a repetition never changes the ranking of the merge heuristic. Constraints on more than two
//! variables keep `None`: their properties depend on several variables, and two constraints
//! rarely summarise the same ones.
//!
//! # Design notes
//!
//! - **Properties are plain data.** A property holds its state and nothing else; the data needed
//!   to fold it (a value map, a transition table, a bound) stays in its constraint, whose methods
//!   do every operation. The compiler stores one property per node, per constraint and per
//!   direction (per variable, for the binary constraints that share it), so the size of a property
//!   is the size of the diagram in memory: the counts are
//!   `u32`, the bitsets two words, and no property holds a shared pointer, whose copy would
//!   also cost an atomic operation.
//! - **Domains are read at construction, or not at all.** [`AllDifferent`], [`NotEquals`] and
//!   [`Regular`] number the values of the domains of their scope when they are built; shrinking a
//!   domain afterwards is fine, growing one is not (see each module). The other constraints do not
//!   read domains.
//! - **Constructors panic on a malformed constraint** (a repeated variable, an automaton that
//!   leaves its own states), except [`AllDifferent`] and [`NotEquals`] on a repeated variable,
//!   which are accepted with a warning and have no solution: this lets a learned constraint on an
//!   UNSAT problem be added on the fly and make the compilation conclude.
//! - **[`name`](Constraint::name) is a label** of the logs and metrics: renaming a constraint
//!   changes them. [`as_any`](Constraint::as_any) exists so that code specialised to a kind of
//!   constraint can downcast.
//! - **The set of constraints is closed.** [`ConstraintShapeKey`] is an enum that the arena
//!   matches exhaustively to rebuild a constraint from its key, so a constraint cannot be added
//!   from outside the crate: adding one means editing it, which the checklist below describes.
//!
//! # References
//!
//! The scheme above, a relaxed MDD that is refined by splitting nodes and filtered with local
//! information kept on its nodes, comes from the literature on MDD-based constraint programming.
//! The references that are specific to a constraint are in its module.
//!
//! - H. R. Andersen, T. Hadzic, J. N. Hooker and P. Tiedemann. *A constraint store based on
//!   multivalued decision diagrams.* CP 2007, LNCS 4741, pp. 118-132. The MDD as a relaxed
//!   constraint store of limited width, which is a domain store when the width is one, and the
//!   first propagators on it.
//! - T. Hadzic, J. N. Hooker, B. O'Sullivan and P. Tiedemann. *Approximate compilation of
//!   constraints into multivalued decision diagrams.* CP 2008, LNCS 5202, pp. 448-462. Node
//!   splitting driven by an equivalence test of the partial assignments, which gives the exact
//!   diagram, and its relaxation by a distance between them.
//! - S. Hoda, W.-J. van Hoeve and J. N. Hooker. *A systematic approach to MDD-based constraint
//!   programming.* CP 2010, LNCS 6308, pp. 266-280. Propagators written as a top-down and a
//!   bottom-up information on the nodes, combined along the edges, which is the shape of a
//!   [`Property`].
//! - R. Gentzel, L. Michel and W.-J. van Hoeve. *HADDOCK: a language and architecture for decision
//!   diagram compilation.* CP 2020. The same scheme made generic: states, forward and reverse
//!   transitions, relaxation and transition existence functions as the specification of a
//!   constraint, and construction by a width-one diagram that is split and filtered.
//!
//! # Adding a constraint
//!
//! 1. **Write the module** `src/constraints/<name>.rs`, with the `//!` sections of the existing
//!    ones: *Meaning*, *How it compiles* (*Property update*, *Node merging*, *Edge filtering*),
//!    *Design notes*, *Example*. [`among`](mod@among) is the shortest model to follow. Say what an empty
//!    scope, a repeated variable and a changed domain do.
//! 2. **Implement [`Constraint`] and [`Propagator`]**: the constraint names its property type,
//!    which implements [`Property`], and its symbol type, and implements every operation on the
//!    property. See the [`propagator`] module for the division of work between the two traits. Let the constructor panic on input that cannot mean anything.
//! 3. **Declare it** here (`pub mod` and `pub use`, and the `sealed::Sealed` impls of the
//!    constraint and of its property).
//! 4. **Add a variant to [`ConstraintShapeKey`]** and to [`arity`](ConstraintShapeKey::arity), and
//!    return it from `structural_key`. The key must hold everything the compiled structure
//!    depends on and nothing else, in a canonical form (sort the sets).
//! 5. **Rebuild it in the arena**: add the case to `instantiate_constraint` in `mdd/arena.rs`;
//!    the compiler points at it, since the match is exhaustive.
//! 6. **Wire it into the compiler**: its type in the list of `for_each_kind!` in
//!    `mdd/compiler/kinds.rs`, from which the compiler's `Kind` variants and dispatch are generated.
//! 7. **Expose it**: a function in `modelling`, and the Python binding in `aicad` if it is
//!    part of the Python model.
//! 8. **Test it** against `is_satisfied` and a brute-force oracle: the compiled MDD must contain
//!    every solution at every width, and be exact once it is fully refined and propagated. Add
//!    an instance to `test_contract` (`constraints/test_contract.rs`), which checks the laws above.
//! 9. **If it is binary**, let it share its properties: see
//!    [Binary constraints](#binary-constraints).
//!
//! # Example
//!
//! The compiler's walk can be done by hand. Between two and three of three binary variables must
//! take the value 1; after `x1 = 1` and before `x3 = 0`, the middle variable must be 1.
//!
//! ```
//! use aicad::constraints::{Among, Constraint, Propagator};
//! use aicad::modelling::*;
//! use rustc_hash::FxHashSet;
//!
//! let mut problem = Problem::default();
//! let vars = problem.add_variables(3, vec![0, 1]);
//! let mut among = Among::new(vars.clone(), FxHashSet::from_iter([1]), 2, 3);
//! // The layers are in the order of the variables, so all three are in the scope.
//! among.update_variable_ordering(&vars);
//!
//! // The node reached by x1 = 1, from the root.
//! let mut above = among.identity_property();
//! among.update(&mut above, &among.empty_property(), among.symbol(1));
//!
//! // The node left by x3 = 0, towards the sink.
//! let mut below = among.identity_property();
//! among.update_backward(&mut below, &among.empty_property_backward(), among.symbol(0));
//!
//! // At layer 1, x2 = 0 would leave a single 1, x2 = 1 makes two.
//! assert!(among.is_assignment_invalid(&above, &below, 1, among.symbol(0)));
//! assert!(!among.is_assignment_invalid(&above, &below, 1, among.symbol(1)));
//! ```
#![deny(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]

pub mod all_different;
pub mod among;
pub mod at_least;
mod builders;
pub mod disjunctive;
pub mod gcc;
pub mod not_equals;
pub mod objective;
pub mod propagator;
pub mod regular;
pub mod sum;
pub mod table;

use std::any::Any;

use crate::modelling::*;

pub use all_different::{AllDifferent, AllDifferentProperty};
pub use among::{Among, AmongProperty};
pub use at_least::{AtLeast, AtLeastProperty};
pub use disjunctive::{Disjunctive, DisjunctiveProperty, DisjunctiveSymbol, SetupTimes};
pub use gcc::{Gcc, GccProperty};
pub use not_equals::{NotEquals, NotEqualsProperty, NotEqualsSymbol};
pub use objective::{ObjectiveBound, ObjectiveProperty};
pub use regular::{Regular, RegularProperty};
pub use sum::{Sum, SumProperty};
pub use table::{Table, TableProperty};

#[doc(inline)]
pub use propagator::{Direction, Propagator, Property, SharedSummary};

/// The fold of one edge as the tests write it: by its value, and whether its layer is in the scope
/// (folded with the value's symbol) or not (absorbed). The compiler never needs it: it computes
/// the symbols once and knows the scope of each layer.
#[cfg(test)]
pub(crate) trait TestFolds: Propagator {
    /// Folds into `property` the edge of value `value` above the node, whose parent holds `other`.
    fn fold(
        &self,
        property: &mut Self::Property,
        other: &Self::Property,
        value: isize,
        in_scope: bool,
    ) {
        if in_scope {
            self.update(property, other, self.symbol(value));
        } else {
            self.absorb(property, other);
        }
    }

    /// Folds into `property` the edge of value `value` below the node, whose child holds `other`.
    fn fold_backward(
        &self,
        property: &mut Self::Property,
        other: &Self::Property,
        value: isize,
        in_scope: bool,
    ) {
        if in_scope {
            self.update_backward(property, other, self.symbol(value));
        } else {
            self.absorb_backward(property, other);
        }
    }
}

#[cfg(test)]
impl<C: Propagator> TestFolds for C {}

#[doc(inline)]
pub use crate::modelling::{Constraint, ConstraintShapeKey, SetupRelaxation};
pub use builders::*;

/// Marks the types that may implement [`Property`] and [`Propagator`]: the set of constraints is
/// closed (see [`ConstraintShapeKey`]), and this keeps their property machinery an internal
/// contract that the compiler can rely on.
pub(crate) mod sealed {
    /// Implemented for the constraints of the crate and for their property types.
    pub trait Sealed {}
}

impl sealed::Sealed for AllDifferent {}
impl sealed::Sealed for Among {}
impl sealed::Sealed for AtLeast {}
impl sealed::Sealed for Disjunctive {}
impl sealed::Sealed for Gcc {}
impl sealed::Sealed for NotEquals {}
impl sealed::Sealed for ObjectiveBound {}
impl sealed::Sealed for Regular {}
impl sealed::Sealed for Sum {}
impl sealed::Sealed for Table {}

impl sealed::Sealed for all_different::AllDifferentProperty {}
impl sealed::Sealed for among::AmongProperty {}
impl sealed::Sealed for at_least::AtLeastProperty {}
impl sealed::Sealed for disjunctive::DisjunctiveProperty {}
impl sealed::Sealed for gcc::GccProperty {}
impl sealed::Sealed for not_equals::NotEqualsProperty {}
impl sealed::Sealed for objective::ObjectiveProperty {}
impl sealed::Sealed for regular::RegularProperty {}
impl sealed::Sealed for sum::SumProperty {}
impl sealed::Sealed for table::TableProperty {}

#[cfg(test)]
mod test_contract;
