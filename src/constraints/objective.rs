//! `ObjectiveBound`: the objective of a problem kept under a bound, $f(x) \le B$.
//!
//! # Meaning
//!
//! For the separable objective $f(x) = k + \sum_i c_i(x_i)$ of a problem (see [`Objective`]) and
//! a bound $B$, the constraint holds when $f(x) \le B$. Without a bound it always holds. The scope
//! is the variables with a term.
//!
//! It is not a constraint of a [`Problem`]: the compiler adds it when it compiles a problem
//! that has an objective ([`Compiler::with_objective`](crate::mdd::Compiler::with_objective)), and
//! tightens the bound as it finds solutions. The bound is "at most $B$", not "less than $B$": with
//! $B$ the optimum, an exact diagram keeps every optimal solution.
//!
//! # How it compiles
//!
//! A node carries one number: the cheapest partial cost $\sum c_i(x_i)$ of the paths that reach it
//! (top-down, written $g^\downarrow$) or leave it (bottom-up, $g^\uparrow$), with $+\infty$
//! (`isize::MAX`) for no path. The constant $k$ is not in the properties.
//!
//! ## Property update
//!
//! The symbol of a value $v$ of $x_i$ is its cost $c_i(v)$, which depends on the variable: the
//! compiler asks for it with [`symbol_at`](Propagator::symbol_at). An edge of the scope adds its
//! cost to the property of its parent (or child), and a node keeps the smallest result over its
//! edges. Out of scope layers copy it.
//!
//! ## Node merging
//!
//! The smallest of the two numbers. This loses nothing: the cheapest path of a union of two sets
//! of paths is the cheaper of the two cheapest paths, so the merged property is exactly the
//! property of the merged node's paths. The property therefore does not tell nodes apart
//! ([`Propagator::SHAPES_NODES`] is false): splitting a node by the cost of its paths would only
//! help to remove every path over the bound, at the price of one node per distinct partial cost.
//! The compiler folds it, merges it and filters with it, but neither collapses, splits nor ranks
//! nodes by it, and [`is_single_state`](Propagator::is_single_state) is always true.
//!
//! ## Edge filtering
//!
//! An edge $u \to v$ of cost $c$ is removed when one of its ends has no path, or when
//! $k + g^\downarrow(u) + c + g^\uparrow(v) > B$: even the cheapest path through it exceeds the
//! bound. This is sound on a relaxed diagram: the prefix and the suffix of a solution through the
//! edge reach $u$ and leave $v$, so the cheapest ones cost at most as much, and the sum is at most
//! $f$ of that solution.
//!
//! On an exact diagram whose properties are settled, with $B$ the optimum, every path left is
//! optimal: the proof is in "Optimisation" in the documentation of the compiler's module
//! (`mdd/compiler/mod.rs`).
//! With a larger $B$, every edge left is on a path of cost at most $B$, but a path left can cost
//! more.
//!
//! # Design notes
//!
//! - **No overflow.** The additions saturate, and $+\infty$ is never added to.
//! - **No structural key.** The arena shares the compiled structures of the constraints of a
//!   problem, and this one is never one: [`structural_key`](Constraint::structural_key) panics.
//! - **Not in the contract tests.** Their walks read symbols with [`symbol`](Propagator::symbol),
//!   which this constraint cannot answer without the variable; its laws are tested here.
//!
//! # Example
//!
//! ```
//! use aicad::constraints::{Constraint, ObjectiveBound, Propagator};
//! use aicad::modelling::*;
//!
//! let mut problem = Problem::default();
//! let x = problem.add_variables(2, vec![0, 1]);
//! let mut objective = Objective::new(0);
//! objective.add_linear(x[0], 2);
//! objective.add_linear(x[1], 3);
//! let mut bound = ObjectiveBound::new(&objective);
//! bound.set_bound(Some(3));
//! bound.update_variable_ordering(&x);
//!
//! // Above layer 1: x0 = 1, which costs 2. Below it: the sink.
//! let mut above = bound.identity_property();
//! bound.update(&mut above, &bound.empty_property(), bound.symbol_at(x[0], 1));
//! let below = bound.empty_property_backward();
//! // x1 = 1 would make 5 > 3, x1 = 0 makes 2.
//! assert!(bound.is_assignment_invalid(&above, &below, 1, bound.symbol_at(x[1], 1)));
//! assert!(!bound.is_assignment_invalid(&above, &below, 1, bound.symbol_at(x[1], 0)));
//! ```
use super::*;
use crate::modelling::*;

/// Per-node state of [`ObjectiveBound`]: the cheapest partial cost of the paths that reach the
/// node (top-down) or leave it (bottom-up), `isize::MAX` if there is none.
#[derive(Clone, Debug, PartialEq, Eq, Hash, deepsize::DeepSizeOf)]
pub struct ObjectiveProperty {
    /// The cheapest cost, without the constant of the objective.
    cost: isize,
}

impl ObjectiveProperty {
    /// The cheapest cost of the paths summarised, `None` if there is none.
    pub fn cost(&self) -> Option<isize> {
        (self.cost != isize::MAX).then_some(self.cost)
    }
}

/// The constraint $f(x) \le B$ on the objective of a problem. See the
/// [module documentation](self).
#[derive(Clone, deepsize::DeepSizeOf)]
pub struct ObjectiveBound {
    /// The objective.
    objective: Objective,
    /// The variables with a term, in increasing order.
    variables: Vec<VariableIndex>,
    /// The bound $B$ on $f$, constant included, or `None` for no bound.
    bound: Option<isize>,
    /// Bitset telling if a layer is in the scope of the constraint. Empty until
    /// `update_variable_ordering` is called.
    layer_in_scope: Vec<u64>,
}

impl ObjectiveBound {
    /// The constraint on `objective`, without a bound.
    pub fn new(objective: &Objective) -> Self {
        Self {
            objective: objective.clone(),
            variables: objective.variables().collect(),
            bound: None,
            layer_in_scope: vec![],
        }
    }

    /// Sets the bound $B$ (`None` for none). The compiler calls it when the bound changes, and
    /// filters again.
    pub fn set_bound(&mut self, bound: Option<isize>) {
        self.bound = bound;
    }

    /// The bound $B$, or `None`.
    pub fn bound(&self) -> Option<isize> {
        self.bound
    }

    /// The objective.
    pub fn objective(&self) -> &Objective {
        &self.objective
    }
}

impl Constraint for ObjectiveBound {
    /// Panics: the objective is never shared through the arena (see the module documentation).
    fn structural_key(&self, _problem: &Problem) -> ConstraintShapeKey {
        panic!("the objective has no structural key: it is not compiled through the arena")
    }

    fn update_variable_ordering(&mut self, order: &[VariableIndex]) {
        self.layer_in_scope = vec![0; order.len() / 64 + 1];
        for (layer, variable) in order.iter().enumerate() {
            if self.variables.binary_search(variable).is_ok() {
                self.layer_in_scope[layer / 64] |= 1 << (layer % 64);
            }
        }
    }

    fn is_layer_in_scope(&self, layer: usize) -> bool {
        debug_assert!(
            !self.layer_in_scope.is_empty(),
            "update_variable_ordering has not been called"
        );
        self.layer_in_scope[layer / 64] & (1 << (layer % 64)) != 0
    }

    fn scope(&self) -> &[VariableIndex] {
        &self.variables
    }

    fn is_satisfied(&self, assignment: &[isize]) -> bool {
        self.bound
            .is_none_or(|bound| self.objective.value(assignment) <= bound)
    }

    fn name(&self) -> &'static str {
        "ObjectiveBound"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Propagator for ObjectiveBound {
    type Property = ObjectiveProperty;
    /// The cost of the value.
    type Symbol = isize;

    const SHAPES_NODES: bool = false;

    /// Panics: the cost of a value depends on its variable, see
    /// [`symbol_at`](Propagator::symbol_at).
    fn symbol(&self, _value: isize) -> isize {
        panic!("the symbol of an objective depends on the variable: use symbol_at")
    }

    fn symbol_at(&self, variable: VariableIndex, value: isize) -> isize {
        self.objective.cost(variable, value)
    }

    fn identity_property(&self) -> ObjectiveProperty {
        ObjectiveProperty { cost: isize::MAX }
    }

    fn set_identity(&self, property: &mut ObjectiveProperty) {
        property.cost = isize::MAX;
    }

    fn empty_property(&self) -> ObjectiveProperty {
        ObjectiveProperty { cost: 0 }
    }

    fn update(&self, property: &mut ObjectiveProperty, parent: &ObjectiveProperty, cost: isize) {
        if parent.cost != isize::MAX {
            property.cost = property.cost.min(parent.cost.saturating_add(cost));
        }
    }

    fn merge(&self, property: &mut ObjectiveProperty, other: &ObjectiveProperty) {
        property.cost = property.cost.min(other.cost);
    }

    fn push_order_key(&self, _property: &ObjectiveProperty, _out: &mut Vec<f64>) {}

    fn is_single_state(&self, _property: &ObjectiveProperty, _layer: usize) -> bool {
        true
    }

    fn is_assignment_invalid(
        &self,
        parent: &ObjectiveProperty,
        child: &ObjectiveProperty,
        _layer: usize,
        cost: isize,
    ) -> bool {
        if parent.cost == isize::MAX || child.cost == isize::MAX {
            return true;
        }
        self.bound.is_some_and(|bound| {
            let cheapest = self
                .objective
                .constant()
                .saturating_add(parent.cost)
                .saturating_add(cost)
                .saturating_add(child.cost);
            cheapest > bound
        })
    }
}

impl Property for ObjectiveProperty {}

#[cfg(test)]
mod test_objective_bound {
    use super::*;

    /// Two variables of domain {0, 1, 2}, costs `x0` and `2 * x1 + 1`, constant 1.
    fn instance() -> (Vec<VariableIndex>, ObjectiveBound) {
        let mut problem = Problem::default();
        let x = problem.add_variables(2, vec![0, 1, 2]);
        let mut objective = Objective::new(1);
        objective.add_linear(x[0], 1);
        objective.add_table(x[1], [(0, 1), (1, 3), (2, 5)]);
        let mut constraint = ObjectiveBound::new(&objective);
        constraint.update_variable_ordering(&x);
        (x, constraint)
    }

    /// The top-down property of the root, folded through `x0 = value`.
    fn after(c: &ObjectiveBound, x: &[VariableIndex], value: isize) -> ObjectiveProperty {
        let mut p = c.identity_property();
        c.update(&mut p, &c.empty_property(), c.symbol_at(x[0], value));
        p
    }

    #[test]
    fn merging_is_a_join_that_keeps_the_cheapest_path() {
        let (x, c) = instance();
        let (a, b) = (after(&c, &x, 0), after(&c, &x, 2));
        let mut ab = a.clone();
        c.merge(&mut ab, &b);
        let mut ba = b.clone();
        c.merge(&mut ba, &a);
        assert_eq!(ab, ba);
        assert_eq!(ab.cost(), Some(0));
        let mut aa = a.clone();
        c.merge(&mut aa, &a);
        assert_eq!(aa, a);
        let mut identity = c.identity_property();
        c.merge(&mut identity, &a);
        assert_eq!(identity, a);
    }

    #[test]
    fn folding_two_parents_is_merging_the_two_folds() {
        let (x, c) = instance();
        let mut both = c.identity_property();
        for value in [2, 1] {
            c.update(&mut both, &c.empty_property(), c.symbol_at(x[0], value));
        }
        let mut merged = after(&c, &x, 2);
        c.merge(&mut merged, &after(&c, &x, 1));
        assert_eq!(both, merged);
    }

    #[test]
    fn filtering_keeps_exactly_the_edges_under_the_bound_on_single_paths() {
        let (x, mut c) = instance();
        let sink = c.empty_property_backward();
        for bound in -1..=9 {
            c.set_bound(Some(bound));
            for a in 0..3 {
                let above = after(&c, &x, a);
                for b in 0..3 {
                    let removed = c.is_assignment_invalid(&above, &sink, 1, c.symbol_at(x[1], b));
                    assert_eq!(
                        removed,
                        !c.is_satisfied(&[a, b]),
                        "bound {bound}, ({a}, {b})"
                    );
                }
            }
        }
    }

    #[test]
    fn a_merged_node_never_removes_a_path_under_the_bound() {
        let (x, mut c) = instance();
        c.set_bound(Some(4));
        let sink = c.empty_property_backward();
        // Every pair of first values merged into one node.
        for (a, a2) in [(0, 1), (0, 2), (1, 2)] {
            let mut node = after(&c, &x, a);
            c.merge(&mut node, &after(&c, &x, a2));
            for b in 0..3 {
                if c.is_satisfied(&[a, b]) || c.is_satisfied(&[a2, b]) {
                    assert!(!c.is_assignment_invalid(&node, &sink, 1, c.symbol_at(x[1], b)));
                }
            }
        }
    }

    #[test]
    fn without_a_bound_only_the_ends_without_paths_filter() {
        let (x, c) = instance();
        let sink = c.empty_property_backward();
        let above = after(&c, &x, 2);
        assert!(!c.is_assignment_invalid(&above, &sink, 1, 1000));
        assert!(c.is_assignment_invalid(&c.identity_property(), &sink, 1, 0));
        assert!(c.is_assignment_invalid(&above, &c.identity_property(), 1, 0));
        assert!(c.is_satisfied(&[2, 2]));
    }

    #[test]
    fn the_scope_is_the_variables_with_a_term() {
        let (x, c) = instance();
        assert_eq!(c.scope(), &x[..]);
        assert!(c.is_layer_in_scope(0) && c.is_layer_in_scope(1));
        assert!(c.is_single_state(&after(&c, &x, 1), 1));
    }

    #[test]
    #[should_panic(expected = "use symbol_at")]
    fn a_symbol_needs_its_variable() {
        let (_, c) = instance();
        c.symbol(0);
    }
}
