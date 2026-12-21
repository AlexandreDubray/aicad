//! The typed contract between a constraint and the compiler: how the compiler stores and folds
//! the properties of a constraint without dynamic dispatch.
//!
//! [`Constraint`] is the public, object-safe face of a constraint:
//! a [`Problem`](crate::modelling::Problem) stores constraints as `Box<dyn Constraint>`, so its methods take and return
//! trait objects. The compiler, which folds and merges a property for every node and every edge,
//! cannot afford that: a boxed property is one heap allocation per fold, and every `update`,
//! `merge` or comparison pays a vtable call and a downcast. This module is the second half of the
//! contract, used only by the compiler: a constraint that implements [`Propagator`] names its own
//! [`Property`] type, and every operation on it is a direct call on the concrete type.
//!
//! # The contract
//!
//! - [`Property`] is the state itself, and nothing else: plain data, compared with the standard
//!   [`PartialEq`] and hashed with the standard [`Hash`] (which also lets properties be
//!   deduplicated in hash-based collections). It holds no data of its constraint: the compiler
//!   stores one property per node, per constraint and per direction (fewer for the binary
//!   constraints, which share theirs: see [`Propagator::shared_summary`]), often millions of them, so
//!   every byte counts, and a shared pointer would also cost an atomic operation per copy.
//! - [`Propagator`] is implemented by a constraint and names `type Property` and `type Symbol`.
//!   It holds every operation on the properties, since they need the constraint's own data (a
//!   value numbering, an automaton, a table): the constructors (identity and empty), the fold of
//!   one edge ([`update`](Propagator::update)), the join ([`merge`](Propagator::merge)) and the
//!   edge test ([`is_assignment_invalid`](Propagator::is_assignment_invalid)). Every method that
//!   changes a property does it in place, so the compiler folds into a scratch property and swaps
//!   it into place without allocating.
//! - A [`Symbol`](Propagator::Symbol) is an edge value as the constraint reads it (a bit, a
//!   letter of an automaton, a flag "is counted"). The compiler asks for the symbol of every value
//!   of every layer of the scope once, with [`symbol`](Propagator::symbol), and from then on
//!   passes symbols: no value is looked up in a map during a fold.
//!
//! An edge of a layer outside the scope adds nothing to a summary: the property it carries is
//! absorbed as it is, with [`absorb`](Propagator::absorb), which is the join
//! [`merge`](Propagator::merge) unless the property keeps parts that only one direction folds.
//!
//! The laws both must obey (merge is a join, folds are merges, equality is faithful, filtering is
//! sound, ...) are checked by the tests of [`constraints`](crate::constraints): they are stated
//! there, and everything below refers to them. The traits are sealed: the set of constraints is
//! closed (see [`ConstraintShapeKey`](crate::modelling::ConstraintShapeKey)), so no one outside the
//! crate implements them.
//!
//! # Example
//!
//! The property of [`Sum`](crate::constraints::Sum) is an interval `[min, max]`:
//!
//! ```
//! use aicad::constraints::{Propagator, Sum};
//! use aicad::modelling::*;
//!
//! let mut problem = Problem::default();
//! let vars = problem.add_variables(2, vec![0, 1, 2]);
//! let mut sum = Sum::new(vars.clone(), 2, &problem);
//! sum.update_variable_ordering(&vars);
//!
//! // The property of the path x = 1, folded from the empty property of the root.
//! let root = sum.empty_property();
//! let mut node = sum.identity_property();
//! sum.update(&mut node, &root, sum.symbol(1));
//! // Merging a property with itself changes nothing: merge is idempotent.
//! let mut merged = node.clone();
//! sum.merge(&mut merged, &node);
//! assert_eq!(merged, node);
//! ```
use std::hash::Hash;

use crate::modelling::Constraint;

use super::sealed;

/// The state the compiler keeps on a node of the MDD for one constraint: a summary of the
/// partial assignments of the paths that reach the node (top-down) or leave it (bottom-up),
/// restricted to the scope of the constraint.
///
/// Plain data: every operation is a method of its constraint, [`Propagator`]. Equality and
/// hashing are the standard [`PartialEq`] and [`Hash`]; equal properties must hash equally, and
/// nodes that hold equal properties for every constraint are collapsed into one (this loses
/// nothing only if equality is faithful, see the laws in the
/// [module documentation](crate::constraints)).
pub trait Property:
    Clone + Eq + Hash + std::fmt::Debug + deepsize::DeepSizeOf + Send + Sync + sealed::Sealed
{
}

/// The direction of a property: summarising the paths that reach a node (top-down) or the
/// paths that leave it (bottom-up). See [`Propagator::shared_summary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    /// The top-down property, folded from the parents.
    TopDown,
    /// The bottom-up property, folded from the children.
    BottomUp,
}

/// What a property shared by several constraints summarises: the values that one variable takes
/// on the paths, written in one numbering of its values. See [`Propagator::shared_summary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SharedSummary {
    /// The variable whose values the property holds.
    pub variable: crate::modelling::VariableIndex,
    /// An identifier of the numbering of the variable's values in the property (for instance a
    /// hash of the domain it was built from): two constraints share a property only if they write
    /// it the same way.
    pub numbering: u64,
}

/// A constraint seen by the compiler: the typed half of [`Constraint`], which names the property
/// it computes and holds every operation on it.
///
/// The compiler downcasts each constraint once, when the compilation starts, and from then on
/// calls the concrete methods: no trait object is involved in the folds, merges and comparisons
/// of the properties. See the [module documentation](self).
///
/// Implementors must obey the laws of the contract, stated in the
/// [module documentation](crate::constraints) and checked by its tests.
pub trait Propagator: Constraint + sealed::Sealed {
    /// The property type this constraint folds on its nodes.
    type Property: Property;

    /// An edge value as the constraint reads it. See the [module documentation](self).
    type Symbol: Copy + std::fmt::Debug + Send + Sync;

    /// The symbol of `value`, a value of a variable of the scope. Called once per value of each
    /// layer of the scope, before any fold.
    fn symbol(&self, value: isize) -> Self::Symbol;

    /// The symbol of `value` as a value of `variable`, a variable of the scope: what the compiler
    /// asks for. Defaults to [`symbol`](Propagator::symbol), which is right for every constraint
    /// that reads a value the same way whichever variable takes it. The objective
    /// ([`ObjectiveBound`](crate::constraints::ObjectiveBound)) is the exception: a value costs
    /// what the cost of its variable says.
    fn symbol_at(&self, variable: crate::modelling::VariableIndex, value: isize) -> Self::Symbol {
        let _ = variable;
        self.symbol(value)
    }

    /// True if the property tells nodes apart: the compiler collapses only the nodes whose
    /// properties are equal, splits a node only if its parent edges bring different properties,
    /// and ranks nodes for merging by their order keys. False for a property that loses nothing
    /// when nodes are merged (its merge of two nodes is exactly its property of the union of their
    /// paths), so that telling nodes apart by it would only add nodes: the compiler then leaves it
    /// out of the row hashes, of the comparisons of `collapse` and of the split classes, and it
    /// still folds it, merges it and filters with it. Its
    /// [`is_single_state`](Propagator::is_single_state) must then be always true. Only
    /// [`ObjectiveBound`](crate::constraints::ObjectiveBound) sets it to false.
    const SHAPES_NODES: bool = true;

    /// The summary of no path at all: the start of a fold, and the neutral element of
    /// [`merge`](Propagator::merge).
    fn identity_property(&self) -> Self::Property;

    /// Resets `property` to [`identity_property`](Propagator::identity_property) in place,
    /// keeping any allocated buffer it holds when it fits. Called before every fold, on a scratch
    /// property that may come from another constraint of the same kind (with, say, another number
    /// of values): the result must be this constraint's identity all the same.
    fn set_identity(&self, property: &mut Self::Property);

    /// The summary of the empty path, which is the top-down property of the root. Defaults to the
    /// identity, which is right when the empty path summarises to nothing.
    fn empty_property(&self) -> Self::Property {
        self.identity_property()
    }

    /// The summary of the empty path read from the sink, which is the bottom-up property of the
    /// sink. Defaults to [`empty_property`](Propagator::empty_property), which is right when the
    /// two directions are symmetric.
    fn empty_property_backward(&self) -> Self::Property {
        self.empty_property()
    }

    /// Absorbs into `property` one edge of the scope above the node: `parent` is the top-down
    /// property of the parent and `symbol` the value of the edge. Accumulates, never overwrites.
    fn update(&self, property: &mut Self::Property, parent: &Self::Property, symbol: Self::Symbol);

    /// Absorbs into `property` one edge of the scope below the node: `child` is the bottom-up
    /// property of the child. Defaults to [`update`](Propagator::update), which is right when
    /// the summary does not depend on the direction.
    fn update_backward(
        &self,
        property: &mut Self::Property,
        child: &Self::Property,
        symbol: Self::Symbol,
    ) {
        self.update(property, child, symbol);
    }

    /// Replaces `property` by a property that describes at least the paths of both. A join:
    /// idempotent, commutative, associative, and neutral on the identity.
    fn merge(&self, property: &mut Self::Property, other: &Self::Property);

    /// True if absorbing a single property into the identity gives that very property, so that
    /// the compiler can copy the property of a node's only parent instead of folding it. True
    /// whenever [`absorb`](Propagator::absorb) is the join, since the identity is neutral for it.
    const ABSORB_COPIES: bool = true;

    /// Absorbs into `property` one edge outside the scope above the node, whose parent holds the
    /// top-down property `parent`: the edge adds nothing, so the parent's paths are absorbed as
    /// they are. Defaults to [`merge`](Propagator::merge); a property with parts that only the
    /// bottom-up direction folds leaves them alone here. Must be idempotent and commutative in
    /// `parent` (law 7 of [`constraints`](crate::constraints)): the compiler absorbs each parent
    /// once, however many edges come from it.
    fn absorb(&self, property: &mut Self::Property, parent: &Self::Property) {
        self.merge(property, parent);
    }

    /// Absorbs into `property` one edge outside the scope below the node, whose child holds the
    /// bottom-up property `child`. Defaults to [`absorb`](Propagator::absorb).
    fn absorb_backward(&self, property: &mut Self::Property, child: &Self::Property) {
        self.absorb(property, child);
    }

    /// Appends to `out` the coordinates that place `property` in the state space of the
    /// constraint, used by `MergeHeuristic::StateSimilarity` to merge the nodes that are closest.
    /// Finite numbers, and always the same count for a given constraint. Properties that are
    /// close must be similar; equal ones do not reach the heuristic, since `collapse` merges them
    /// first.
    fn push_order_key(&self, property: &Self::Property, out: &mut Vec<f64>);

    /// True if `property`, the top-down property of a node of `layer`, describes a single state
    /// of the constraint: all the paths it summarises lead to the same state. A property in a
    /// node resulting from non-interchangeable paths must return false.
    fn is_single_state(&self, property: &Self::Property, layer: usize) -> bool;

    /// True if the edge of symbol `symbol` at `layer` can be removed, given the top-down
    /// property of its `parent` and the bottom-up property of its `child`. Only called for the
    /// layers in the scope. Must be sound; see the laws in the
    /// [module documentation](crate::constraints).
    fn is_assignment_invalid(
        &self,
        parent: &Self::Property,
        child: &Self::Property,
        layer: usize,
        symbol: Self::Symbol,
    ) -> bool;

    /// What the property stored in `direction` summarises, if it is the same for other
    /// constraints of this kind: then the compiler stores it once and lets all of them read it.
    /// `None` (the default) if the property depends on the constraint. Called after
    /// [`update_variable_ordering`](Constraint::update_variable_ordering), since it may depend on
    /// the order.
    ///
    /// The point is the binary constraints (see "Binary constraints" in the
    /// [module documentation](crate::constraints)): between the layers of its two variables, the
    /// top-down property of `x ≠ y` is the set of values of `x`, the same for every `x ≠ ·`.
    ///
    /// Returning `Some(s)` is a promise (law 8 of [`constraints`](crate::constraints)): two
    /// constraints of this kind that return the same `s` for `direction` compute the same
    /// property in that direction at every layer where both store it, on any diagram. For that,
    /// the variable of `s` must be the only one whose edges they fold in that direction while the
    /// property is stored, with the same symbols for its values, and they absorb everything else
    /// the same way; and they must give equal properties equal order keys. The compiler then folds
    /// the shared property with one of them, at the layer of the variable only, and absorbs at the
    /// other layers; it merges it, resets it and starts it with that same constraint, and every
    /// constraint reads it to filter and to tell a single state. Its order keys are given once, by
    /// the first constraint that reads it.
    fn shared_summary(&self, direction: Direction) -> Option<SharedSummary> {
        let _ = direction;
        None
    }
}
