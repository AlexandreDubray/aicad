//! `Gcc`: global cardinality, each value of a given set occurs a bounded number of times.
//!
//! # Meaning
//!
//! Given a list of values $v$ with bounds $lo_v \leq hi_v$, constrains $x_1, \dots, x_n$ so that
//!
//! $$\forall v: \quad lo_v \leq |\{ i \mid x_i = v \}| \leq hi_v.$$
//!
//! Values that are not in the list are free: they may occur any number of times. A value that is
//! in no domain occurs 0 times, so a bound with $lo_v > 0$ on it has no solution. With
//! $lo_v > hi_v$, or $lo_v > n$, the constraint has no solution either; the MDD detects it only
//! once its intervals are single values, as for [`Among`]. An empty scope counts 0 for every
//! value, so it is satisfied exactly when no $lo_v$ is positive; as for [`Sum`], the MDD has no
//! layer at which to filter anything, so an empty `Gcc` is not seen by the compilation.
//!
//! This generalises [`Among`], which bounds the *total* count of a set of values: a `Gcc` with
//! the single bound $(v, lo, hi)$ is the same constraint as `Among` on $\{v\}$. With $hi_v = 1$
//! for every value of the domains it is an [`AllDifferent`].
//!
//! A variable may appear only once in the scope, and a value may have only one bound. The
//! compiled property cannot know how many times a layer is counted, and two bounds on one value
//! would have to be intersected, so [`Gcc::new`] panics on either instead of compiling something
//! different from [`is_satisfied`](Constraint::is_satisfied).
//!
//! # How it compiles
//!
//! A node carries, for every bounded value $v$, the interval $[m_v, M_v]$ of the number of scope
//! variables that take the value $v$ on the paths that reach it (top-down) or leave it
//! (bottom-up). $m_v$ is the smallest such count and $M_v$ the largest. Both are replaced by
//! $lo_v$ when they exceed it if the bound $hi_v$ can never be reached, that is if
//! $hi_v \geq n$ (see below). A node with no path at all holds the sentinel $[+\infty, 0]$ for
//! every value, recognised by $m_v > M_v$.
//!
//! ## Property update
//!
//! On an edge of the scope with a bounded value $v$, the interval of $v$ of the parent (or
//! child) is shifted by 1; the intervals of the other values, and all of them on an edge with an
//! unbounded value or on an out of scope layer, are copied. When a node has several parents, the
//! results are combined value by value, taking the smallest $m_v$ and the largest $M_v$. A
//! parent with no path is ignored.
//!
//! When $hi_v \geq n$ the upper bound can never bind, and once $lo_v$ variables are counted
//! nothing that happens later can matter. The counts of $v$ are then capped at $lo_v$. This is an
//! exact reduction of the state space, not a relaxation, and it is the same idea as for
//! [`AtLeast`].
//!
//! ## Node merging
//!
//! Merging two nodes takes, for every value, the smallest $m_v$ and the largest $M_v$. The merged
//! intervals contain the counts of both nodes, so the merged node over-approximates them.
//!
//! ## Edge filtering
//!
//! An edge with value $w$ between a parent and a child lies, for each bounded value $v$, on paths
//! whose count of $v$ is somewhere in $[m_p + m_c + \delta, M_p + M_c + \delta]$, with
//! $\delta = 1$ if $v = w$ and 0 otherwise. The edge is removed as soon as one value $v$ has
//! $m_p + m_c + \delta > hi_v$ or $M_p + M_c + \delta < lo_v$. This includes an edge with an
//! unbounded value: it adds nothing to any count, but it can still be the one that leaves too few
//! variables to reach some $lo_v$. An edge next to a node with no path at all is removed too.
//!
//! This is bounds reasoning on each value on its own, as for `Among`: a count that is inside an
//! interval but not reachable is not detected, and neither is a combination of values that no
//! path realises (two values that must each occur twice among three variables, for example). A
//! compiled MDD may keep paths that violate the constraint until nodes are split enough for the
//! intervals to become single values.
//!
//! ## Single state
//!
//! A node is a single state when the interval of every bounded value is a point,
//! `min == max` for each slot: every path has counted each value the same number of times. The
//! counts that the upper bound cannot bind are capped, so they are the same state from the lower
//! bound on. A property that summarises no path is not.
//!
//! # Design notes
//!
//! - **The state grows with the number of bounded values.** A node holds one interval per bounded
//!   value, so the number of distinct states can grow exponentially with that number. This is why
//!   a `Gcc` can compile to a much larger diagram than an `Among` or an `AtLeast`.
//! - **Values and bounds are kept by the constraint**, which gives the symbol of an edge as the
//!   slot of its value; the property holds the counts alone, as `u32`. No domain is read, so
//!   domains may change freely after construction.
//! - **The structural key is self-contained**: it holds the arity and the bounds sorted by value.
//!   The compiled structure does not depend on the order in which the bounds were declared (the
//!   order only permutes the slots of the property), so two `Gcc` declared in a different order
//!   get the same key.
//!
//! # Example
//!
//! ```
//! use aicad::constraints::{Constraint, Gcc};
//! use aicad::modelling::*;
//!
//! let mut problem = Problem::default();
//! let vars = problem.add_variables(4, vec![0, 1, 2]);
//! // The value 1 occurs exactly once, the value 2 occurs at most once; the value 0 is free.
//! let gcc = Gcc::new(vars, vec![(1, 1, 1), (2, 0, 1)]);
//!
//! assert!(gcc.is_satisfied(&[0, 1, 2, 0]));
//! assert!(gcc.is_satisfied(&[0, 0, 1, 0]));
//! assert!(!gcc.is_satisfied(&[1, 1, 0, 0]));
//! assert!(!gcc.is_satisfied(&[2, 2, 1, 0]));
//! ```
use super::*;
use crate::modelling::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

/// Per-node state of [`Gcc`]: for every bounded value, the smallest and the largest number of
/// scope variables that take it along the paths that reach the node (top-down) or leave it
/// (bottom-up).
///
/// The vectors have one slot per bounded value. `(u32::MAX, 0)` in every slot means that no
/// path has been folded in yet, which is the identity of `merge`; it is recognised by
/// `min > max`. `merge` takes the smallest minimum and the largest maximum of each slot, so a
/// merged node over-approximates both parents. See the [module documentation](self).
#[derive(Debug, PartialEq, Eq, Hash, deepsize::DeepSizeOf)]
pub struct GccProperty {
    /// Smallest count of each value, by slot
    min: Box<[u32]>,
    /// Largest count of each value, by slot
    max: Box<[u32]>,
}

/// `clone_from` reuses the two slices when they have the right length, which is always the case
/// between properties of one constraint: the compiler copies properties into rows that already
/// hold one, and the derived version would free and allocate both slices each time.
impl Clone for GccProperty {
    fn clone(&self) -> Self {
        Self {
            min: self.min.clone(),
            max: self.max.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        if self.min.len() == source.min.len() {
            self.min.copy_from_slice(&source.min);
            self.max.copy_from_slice(&source.max);
        } else {
            *self = source.clone();
        }
    }
}

impl GccProperty {
    /// The summary for `n` bounded values whose smallest counts are `min_seed` and largest ones 0.
    fn new(n: usize, min_seed: u32) -> Self {
        Self {
            min: vec![min_seed; n].into_boxed_slice(),
            max: vec![0; n].into_boxed_slice(),
        }
    }

    /// True if no path has been folded into this property. A property without any slot (a `Gcc`
    /// with no bound) never has a path to tell apart, and filters nothing.
    fn has_no_path(&self) -> bool {
        self.min.iter().zip(&self.max).any(|(min, max)| min > max)
    }
}

/// The constraint that each of a list of values occurs a bounded number of times. See the
/// [module documentation](self) for the semantics and for how it is compiled into an MDD.
#[derive(Clone, deepsize::DeepSizeOf)]
pub struct Gcc {
    /// Scope of the constraint, without repetition.
    variables: Vec<VariableIndex>,
    /// The bounds `(value, lo, hi)`, one per value, in the order given to [`Gcc::new`]. The slot of
    /// a value in the properties is its position in this list.
    bounds: Vec<(isize, usize, usize)>,
    /// Maps each bounded value to its slot in the properties' vectors
    val_to_bit: Arc<FxHashMap<isize, usize>>,
    /// The required lower occurrence bound of each value, by slot
    lo: Arc<Vec<usize>>,
    /// Whether the upper occurrence bound of each value, by slot, can never be reached
    /// (`hi >= |variables|`)
    saturates: Arc<Vec<bool>>,
    /// Bitset telling if a layer is in the scope of the constraint. Empty until
    /// `update_variable_ordering` is called, which is how a missing ordering is detected.
    layer_in_scope: Vec<u64>,
}

impl Gcc {
    /// Builds the constraint that every value of `bounds`, a list of `(value, lo, hi)`, occurs
    /// between `lo` and `hi` times among `variables`. A value that is not in `bounds` is
    /// unconstrained.
    ///
    /// # Panics
    ///
    /// If a variable appears more than once in `variables`, or a value more than once in
    /// `bounds`.
    pub fn new(variables: Vec<VariableIndex>, bounds: Vec<(isize, usize, usize)>) -> Self {
        let distinct: FxHashSet<VariableIndex> = variables.iter().copied().collect();
        if distinct.len() != variables.len() {
            panic!("Gcc does not support a variable repeated in its scope");
        }
        let values: FxHashSet<isize> = bounds.iter().map(|&(value, _, _)| value).collect();
        if values.len() != bounds.len() {
            panic!("Gcc does not support two bounds for the same value");
        }

        let val_to_bit = Arc::new(
            bounds
                .iter()
                .copied()
                .enumerate()
                .map(|(bit, (value, _, _))| (value, bit))
                .collect(),
        );
        let lo: Vec<usize> = bounds.iter().copied().map(|(_, lo, _)| lo).collect();
        let saturates: Vec<bool> = bounds
            .iter()
            .map(|&(_, _, hi)| hi >= variables.len())
            .collect();
        Self {
            variables,
            bounds,
            val_to_bit,
            lo: Arc::new(lo),
            saturates: Arc::new(saturates),
            layer_in_scope: vec![],
        }
    }

    /// The bounds `(value, lo, hi)`, one per bounded value, in the order given to [`Gcc::new`].
    pub fn bounds(&self) -> &[(isize, usize, usize)] {
        &self.bounds
    }
}

impl Constraint for Gcc {
    fn structural_key(&self, _problem: &Problem) -> ConstraintShapeKey {
        let mut bounds = self.bounds.clone();
        bounds.sort_unstable_by_key(|&(value, _, _)| value);
        ConstraintShapeKey::Gcc {
            arity: self.variables.len(),
            bounds,
        }
    }

    fn update_variable_ordering(&mut self, order: &[VariableIndex]) {
        let scope: FxHashSet<VariableIndex> = self.variables.iter().copied().collect();
        let mut found = 0;
        self.layer_in_scope = vec![0; order.len() / 64 + 1];
        for (layer, variable) in order.iter().enumerate() {
            if scope.contains(variable) {
                // Sets the bit of the layer to 1
                self.layer_in_scope[layer / 64] |= 1 << (layer % 64);
                found += 1;
            }
        }
        debug_assert_eq!(
            found,
            scope.len(),
            "a variable of the scope is missing from the ordering"
        );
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
        // `assignment` is indexed by variable index and must cover the scope, otherwise this
        // panics on the out-of-range index.
        self.bounds.iter().all(|&(value, lo, hi)| {
            let count = self
                .variables
                .iter()
                .filter(|variable| assignment[variable.0] == value)
                .count();
            lo <= count && count <= hi
        })
    }

    fn name(&self) -> &'static str {
        "GCC"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Propagator for Gcc {
    type Property = GccProperty;
    /// The slot of the value, or the number of slots for a value without bounds.
    type Symbol = u32;

    fn symbol(&self, value: isize) -> u32 {
        self.val_to_bit
            .get(&value)
            .copied()
            .unwrap_or(self.bounds.len()) as u32
    }

    fn identity_property(&self) -> GccProperty {
        GccProperty::new(self.bounds.len(), u32::MAX)
    }

    fn set_identity(&self, property: &mut GccProperty) {
        if property.min.len() != self.bounds.len() {
            *property = self.identity_property();
            return;
        }
        property.min.fill(u32::MAX);
        property.max.fill(0);
    }

    fn empty_property(&self) -> GccProperty {
        GccProperty::new(self.bounds.len(), 0)
    }

    fn update(&self, property: &mut GccProperty, parent: &GccProperty, slot: u32) {
        // A parent without paths adds none: shifting its sentinels would overflow `min` and
        // would turn the sentinel `max` of 0 into a real count.
        if parent.has_no_path() {
            return;
        }
        // For a value whose upper bound can never bind (`saturates[slot]`), cap the tracked
        // count at its lower bound once reached: every count >= lo is then behaviorally
        // identical for every future decision, so collapsing them is exact, not a relaxation.
        let target = slot as usize;
        for bit in 0..property.min.len() {
            if bit == target {
                let mut new_min = parent.min[bit] + 1;
                let mut new_max = parent.max[bit] + 1;
                if self.saturates[bit] {
                    new_min = new_min.min(self.lo[bit] as u32);
                    new_max = new_max.min(self.lo[bit] as u32);
                }
                property.min[bit] = property.min[bit].min(new_min);
                property.max[bit] = property.max[bit].max(new_max);
            } else {
                property.min[bit] = property.min[bit].min(parent.min[bit]);
                property.max[bit] = property.max[bit].max(parent.max[bit]);
            }
        }
    }

    fn merge(&self, property: &mut GccProperty, other: &GccProperty) {
        for bit in 0..property.min.len() {
            property.min[bit] = property.min[bit].min(other.min[bit]);
            property.max[bit] = property.max[bit].max(other.max[bit]);
        }
    }

    fn push_order_key(&self, property: &GccProperty, out: &mut Vec<f64>) {
        // One axis per bounded value's min, then one axis per bounded value's max: Gcc's bounds
        // are genuinely separate dimensions of state, so they aren't collapsed to one number.
        out.extend(property.min.iter().map(|&x| x as f64));
        out.extend(property.max.iter().map(|&x| x as f64));
    }

    fn is_single_state(&self, property: &GccProperty, _layer: usize) -> bool {
        !property.has_no_path() && property.min == property.max
    }

    fn is_assignment_invalid(
        &self,
        parent: &GccProperty,
        child: &GccProperty,
        _layer: usize,
        slot: u32,
    ) -> bool {
        // A node without any path cannot be crossed by an edge. This also keeps the additions
        // below away from the sentinel `u32::MAX`, which would overflow.
        if parent.has_no_path() || child.has_no_path() {
            return true;
        }

        // `slot` is the number of slots when the value isn't itself one of the bounded values -
        // in that case this edge contributes `delta = 0` to every bounded value's count, but the
        // bound check below must still run: an edge to an *unbounded* value can still be the one
        // that makes some other bounded value's count infeasible to complete (not enough
        // variables left to reach its lower bound, or already past its upper bound).
        for (bit, (_, lb, ub)) in self.bounds.iter().copied().enumerate() {
            let delta = u32::from(bit == slot as usize);
            let min = (parent.min[bit] + child.min[bit] + delta) as usize;
            if min > ub {
                return true;
            }
            let max = (parent.max[bit] + child.max[bit] + delta) as usize;
            if max < lb {
                return true;
            }
        }
        false
    }
}

impl Property for GccProperty {}

#[cfg(test)]
mod test_gcc {
    use super::GccProperty;
    use crate::constraints::*;
    use crate::constraints::{Constraint, ConstraintShapeKey, Gcc};
    use crate::mdd::compiler::test_mdd::*;
    use crate::mdd::*;
    use crate::modelling::*;
    use rustc_hash::FxHasher;
    use std::hash::Hasher;

    #[test]
    fn clone_from_copies_whatever_the_number_of_slots() {
        let source = GccProperty {
            min: vec![1, 2].into_boxed_slice(),
            max: vec![3, 4].into_boxed_slice(),
        };
        // Same number of slots: the slices are reused.
        let mut same = GccProperty::new(2, 0);
        same.clone_from(&source);
        assert_eq!(same, source);
        // Another number of slots: replaced.
        let mut other = GccProperty::new(5, 0);
        other.clone_from(&source);
        assert_eq!(other, source);
        assert_eq!(source.clone(), source);
    }

    // ----------------------------------------------------------------------------------------
    // Helpers
    // ----------------------------------------------------------------------------------------

    fn dom(n: isize) -> Vec<isize> {
        (0..n).collect()
    }

    /// One variable per domain, and a Gcc over the variables listed in `scope`.
    fn scoped(
        domains: &[Vec<isize>],
        scope: &[usize],
        bounds: &[(isize, usize, usize)],
    ) -> (Problem, Vec<VariableIndex>) {
        let mut problem = Problem::default();
        let vars: Vec<VariableIndex> = domains
            .iter()
            .map(|d| problem.add_variable(d.clone()))
            .collect();
        gcc(
            &mut problem,
            scope.iter().map(|&i| vars[i]).collect(),
            bounds.to_vec(),
        );
        (problem, vars)
    }

    /// One variable per domain, all in the scope.
    fn full(
        domains: &[Vec<isize>],
        bounds: &[(isize, usize, usize)],
    ) -> (Problem, Vec<VariableIndex>) {
        scoped(domains, &(0..domains.len()).collect::<Vec<_>>(), bounds)
    }

    /// The constraint over variables `0..n` with the identity ordering already set.
    fn gcc_of(n: usize, bounds: &[(isize, usize, usize)]) -> Gcc {
        let mut problem = Problem::default();
        let vars = problem.add_variables(n, dom(3));
        let mut constraint = Gcc::new(vars.clone(), bounds.to_vec());
        constraint.update_variable_ordering(&vars);
        constraint
    }

    /// One test case: domains and bounds.
    type Case = (Vec<Vec<isize>>, Vec<(isize, usize, usize)>);

    /// One Gcc of the oracle: scope positions and bounds.
    type Spec<'a> = (&'a [usize], &'a [(isize, usize, usize)]);

    /// The expected solutions, written independently of `Gcc`: the cartesian product of the
    /// domains, keeping the tuples that satisfy every spec.
    fn expected(domains: &[Vec<isize>], specs: &[Spec]) -> Vec<Vec<isize>> {
        let mut tuples: Vec<Vec<isize>> = vec![vec![]];
        for domain in domains {
            let mut next = vec![];
            for prefix in &tuples {
                for &value in domain {
                    let mut tuple = prefix.clone();
                    tuple.push(value);
                    next.push(tuple);
                }
            }
            tuples = next;
        }
        tuples.retain(|t| {
            specs.iter().all(|(scope, bounds)| {
                bounds.iter().all(|&(value, lo, hi)| {
                    let mut count = 0;
                    for &position in scope.iter() {
                        if t[position] == value {
                            count += 1;
                        }
                    }
                    lo <= count && count <= hi
                })
            })
        });
        tuples.sort();
        tuples
    }

    /// The property of a single path that assigns `values`, built the way the compiler builds
    /// it: one in-scope `update` per edge.
    fn path_property(constraint: &Gcc, values: &[isize]) -> GccProperty {
        let mut property = constraint.empty_property();
        for &value in values {
            let mut next = constraint.identity_property();
            constraint.fold(&mut next, &property, value, true);
            property = next;
        }
        property
    }

    /// A property whose interval of `value` is exactly `[lo, hi]` and whose other intervals are
    /// `[0, 0]`. The constraint must not saturate `value`, otherwise the counts are capped.
    fn interval(constraint: &Gcc, value: isize, lo: usize, hi: usize) -> GccProperty {
        let mut property = path_property(constraint, &vec![value; lo]);
        constraint.merge(&mut property, &path_property(constraint, &vec![value; hi]));
        property
    }

    /// A constraint of ten variables with the bounds `(1, 0, 3)` and `(2, 0, 3)`, which saturate
    /// nothing: the properties it builds are the ones used to probe other constraints that have
    /// the same two values in the same order.
    fn helper() -> Gcc {
        gcc_of(10, &[(1, 0, 3), (2, 0, 3)])
    }

    /// The `(min, max)` of the interval of `value` in a property.
    fn bounds_of(constraint: &Gcc, property: &GccProperty, value: isize) -> (usize, usize) {
        let slot = constraint.val_to_bit[&value];
        (property.min[slot] as usize, property.max[slot] as usize)
    }

    fn hash_of(property: &GccProperty) -> u64 {
        use std::hash::Hash as _;
        let mut hasher = FxHasher::default();
        property.hash(&mut hasher);
        hasher.finish()
    }

    /// The order key of a property, collected into a vector so the tests can compare it.
    fn order_key(constraint: &Gcc, property: &GccProperty) -> Vec<f64> {
        let mut key = Vec::new();
        constraint.push_order_key(property, &mut key);
        key
    }

    // ----------------------------------------------------------------------------------------
    // is_satisfied: the specification, with no MDD involved
    // ----------------------------------------------------------------------------------------

    #[test]
    fn is_satisfied_agrees_with_the_definition() {
        // Every assignment over {0, 1, 2}, for several lists of bounds.
        let lists: Vec<Vec<(isize, usize, usize)>> = vec![
            vec![(1, 1, 2)],
            vec![(0, 0, 1), (1, 1, 1)],
            vec![(2, 2, 3), (0, 0, 0)],
            vec![(1, 3, 4)],
            vec![(0, 1, 2), (1, 1, 2), (2, 1, 2)],
        ];
        for bounds in lists {
            let constraint = gcc_of(3, &bounds);
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        let tuple = [a, b, c];
                        let holds = bounds.iter().all(|&(value, lo, hi)| {
                            let count = tuple.iter().filter(|&&v| v == value).count();
                            lo <= count && count <= hi
                        });
                        assert_eq!(
                            constraint.is_satisfied(&tuple),
                            holds,
                            "{tuple:?} with {bounds:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn is_satisfied_on_hand_written_cases() {
        // The value 1 occurs exactly once, the value 2 at most once, the value 0 is free.
        let constraint = gcc_of(4, &[(1, 1, 1), (2, 0, 1)]);
        assert!(constraint.is_satisfied(&[0, 1, 2, 0]));
        assert!(constraint.is_satisfied(&[0, 0, 1, 0]));
        assert!(!constraint.is_satisfied(&[1, 1, 0, 0]));
        assert!(!constraint.is_satisfied(&[2, 2, 1, 0]));
        assert!(!constraint.is_satisfied(&[0, 0, 2, 0]));
    }

    #[test]
    fn an_unbounded_value_is_free() {
        // Only the value 0 is constrained; the value 3 may occur any number of times.
        let constraint = gcc_of(2, &[(0, 1, 1)]);
        assert!(constraint.is_satisfied(&[0, 3]));
        assert!(constraint.is_satisfied(&[3, 0]));
        assert!(!constraint.is_satisfied(&[3, 3]));
        assert!(!constraint.is_satisfied(&[0, 0]));
    }

    #[test]
    fn a_value_that_never_occurs_counts_zero() {
        let must_occur = gcc_of(2, &[(9, 1, 2)]);
        let may_not_occur = gcc_of(2, &[(9, 0, 2)]);
        for a in 0..2 {
            for b in 0..2 {
                assert!(!must_occur.is_satisfied(&[a, b]));
                assert!(may_not_occur.is_satisfied(&[a, b]));
            }
        }
    }

    #[test]
    fn no_bound_accepts_everything() {
        let constraint = gcc_of(2, &[]);
        assert!(constraint.is_satisfied(&[0, 0]));
        assert!(constraint.is_satisfied(&[1, 2]));
    }

    #[test]
    fn empty_scope_counts_zero() {
        assert!(Gcc::new(vec![], vec![]).is_satisfied(&[]));
        assert!(Gcc::new(vec![], vec![(1, 0, 2)]).is_satisfied(&[]));
        assert!(!Gcc::new(vec![], vec![(1, 1, 2)]).is_satisfied(&[]));
    }

    #[test]
    fn bounds_that_cannot_be_met_are_never_satisfied() {
        // lo > hi, and lo above the number of variables.
        let crossed = gcc_of(3, &[(1, 2, 1)]);
        let too_many = gcc_of(3, &[(1, 4, 5)]);
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    assert!(!crossed.is_satisfied(&[a, b, c]));
                    assert!(!too_many.is_satisfied(&[a, b, c]));
                }
            }
        }
    }

    #[test]
    fn is_satisfied_ignores_out_of_scope_variables() {
        // Only variables 0 and 2 are in scope.
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, dom(2));
        let constraint = Gcc::new(vec![vars[0], vars[2]], vec![(1, 2, 2)]);
        assert!(constraint.is_satisfied(&[1, 0, 1]));
        assert!(!constraint.is_satisfied(&[1, 1, 0]));
    }

    #[test]
    #[should_panic]
    fn is_satisfied_panics_on_an_assignment_that_is_too_short() {
        gcc_of(3, &[(1, 0, 3)]).is_satisfied(&[0, 1]);
    }

    #[test]
    #[should_panic(expected = "repeated")]
    fn a_repeated_variable_is_rejected() {
        let mut problem = Problem::default();
        let x = problem.add_variable(dom(3));
        let y = problem.add_variable(dom(3));
        Gcc::new(vec![x, y, x], vec![(1, 0, 2)]);
    }

    #[test]
    #[should_panic(expected = "two bounds")]
    fn two_bounds_for_one_value_are_rejected() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, dom(3));
        Gcc::new(vars, vec![(1, 0, 2), (2, 0, 1), (1, 1, 3)]);
    }

    // ----------------------------------------------------------------------------------------
    // Scope and ordering
    // ----------------------------------------------------------------------------------------

    #[test]
    fn scope_name_and_structural_key() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, dom(5));
        // Declared out of order: the key sorts them by value.
        let constraint = Gcc::new(vars.clone(), vec![(2, 0, 1), (0, 1, 1)]);
        assert_eq!(constraint.scope().to_vec(), vars);
        assert_eq!(constraint.name(), "GCC");
        assert_eq!(
            constraint.structural_key(&problem),
            ConstraintShapeKey::Gcc {
                arity: 3,
                bounds: vec![(0, 1, 1), (2, 0, 1)]
            }
        );
    }

    #[test]
    fn the_structural_key_does_not_depend_on_the_order_of_the_bounds() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, dom(5));
        let a = Gcc::new(vars.clone(), vec![(0, 1, 1), (2, 0, 1), (4, 0, 2)]);
        let b = Gcc::new(vars.clone(), vec![(4, 0, 2), (0, 1, 1), (2, 0, 1)]);
        let different_bound = Gcc::new(vars.clone(), vec![(0, 1, 1), (2, 0, 1), (4, 0, 3)]);
        let different_value = Gcc::new(vars, vec![(0, 1, 1), (2, 0, 1), (3, 0, 2)]);
        assert_eq!(a.structural_key(&problem), b.structural_key(&problem));
        assert_ne!(
            a.structural_key(&problem),
            different_bound.structural_key(&problem)
        );
        assert_ne!(
            a.structural_key(&problem),
            different_value.structural_key(&problem)
        );
    }

    #[test]
    fn layers_in_scope_follow_the_variable_ordering() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(4, dom(2));
        let mut constraint = Gcc::new(vec![vars[0], vars[2], vars[3]], vec![(1, 0, 1)]);
        // Layer order: v3, v1, v0, v2.
        constraint.update_variable_ordering(&[vars[3], vars[1], vars[0], vars[2]]);
        assert!(constraint.is_layer_in_scope(0));
        assert!(!constraint.is_layer_in_scope(1));
        assert!(constraint.is_layer_in_scope(2));
        assert!(constraint.is_layer_in_scope(3));
    }

    #[test]
    fn layers_beyond_the_first_word_are_tracked() {
        // 130 variables, the scope is at layers 0, 63, 64, 65 and 129.
        let mut problem = Problem::default();
        let vars = problem.add_variables(130, dom(2));
        let scope_layers = [0usize, 63, 64, 65, 129];
        let scope: Vec<VariableIndex> = scope_layers.iter().map(|&l| vars[l]).collect();
        let mut constraint = Gcc::new(scope, vec![(1, 0, 2)]);
        constraint.update_variable_ordering(&vars);
        for layer in 0..130 {
            assert_eq!(
                constraint.is_layer_in_scope(layer),
                scope_layers.contains(&layer),
                "layer {layer}"
            );
        }
    }

    #[test]
    fn a_new_ordering_replaces_the_previous_one() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, dom(2));
        let mut constraint = Gcc::new(vec![vars[0], vars[1]], vec![(1, 0, 1)]);
        constraint.update_variable_ordering(&[vars[0], vars[1], vars[2]]);
        assert!(
            constraint.is_layer_in_scope(0)
                && constraint.is_layer_in_scope(1)
                && !constraint.is_layer_in_scope(2)
        );
        constraint.update_variable_ordering(&[vars[2], vars[0], vars[1]]);
        assert!(
            !constraint.is_layer_in_scope(0)
                && constraint.is_layer_in_scope(1)
                && constraint.is_layer_in_scope(2)
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic]
    fn is_layer_in_scope_panics_before_the_ordering_is_set() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(2, dom(2));
        Gcc::new(vars, vec![(1, 0, 1)]).is_layer_in_scope(0);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic]
    fn update_variable_ordering_panics_when_a_scope_variable_is_missing() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(2, dom(2));
        let mut constraint = Gcc::new(vars.clone(), vec![(1, 0, 1)]);
        // `vars[1]` does not appear in the order.
        constraint.update_variable_ordering(&[vars[0]]);
    }

    // ----------------------------------------------------------------------------------------
    // The property: the state carried by each MDD node, tested without any MDD
    // ----------------------------------------------------------------------------------------

    #[test]
    fn empty_property_is_the_zero_interval_of_every_value() {
        let constraint = gcc_of(4, &[(1, 0, 2), (2, 1, 3)]);
        let empty = constraint.empty_property();
        assert_eq!(bounds_of(&constraint, &empty, 1), (0, 0));
        assert_eq!(bounds_of(&constraint, &empty, 2), (0, 0));
        // The key lists the minima of all the values, then their maxima.
        assert_eq!(order_key(&constraint, &empty), vec![0.0; 4]);
    }

    #[test]
    fn identity_property_holds_the_no_path_sentinels() {
        let constraint = gcc_of(4, &[(1, 0, 2), (2, 1, 3)]);
        let identity = constraint.identity_property();
        assert_eq!(bounds_of(&constraint, &identity, 1), (u32::MAX as usize, 0));
        assert_eq!(bounds_of(&constraint, &identity, 2), (u32::MAX as usize, 0));
        assert_ne!(identity, constraint.empty_property());
    }

    #[test]
    fn update_counts_only_the_slot_of_the_value() {
        let constraint = gcc_of(6, &[(1, 0, 3), (2, 0, 3)]);
        let one = path_property(&constraint, &[1]);
        assert_eq!(bounds_of(&constraint, &one, 1), (1, 1));
        assert_eq!(bounds_of(&constraint, &one, 2), (0, 0));
        let mixed = path_property(&constraint, &[1, 2, 2]);
        assert_eq!(bounds_of(&constraint, &mixed, 1), (1, 1));
        assert_eq!(bounds_of(&constraint, &mixed, 2), (2, 2));
    }

    #[test]
    fn update_with_an_unbounded_value_copies_the_parent() {
        let constraint = gcc_of(6, &[(1, 0, 3), (2, 0, 3)]);
        let parent = path_property(&constraint, &[1, 2]);
        let mut child = constraint.identity_property();
        constraint.fold(&mut child, &parent, 0, true);
        assert_eq!(child, parent);
    }

    #[test]
    fn update_out_of_scope_copies_the_parent() {
        let constraint = gcc_of(6, &[(1, 0, 3), (2, 0, 3)]);
        let parent = path_property(&constraint, &[1, 2]);
        let mut child = constraint.identity_property();
        // The value 1 is bounded but the layer is out of scope: nothing is counted.
        constraint.fold(&mut child, &parent, 1, false);
        assert_eq!(child, parent);
    }

    #[test]
    fn a_value_whose_upper_bound_can_be_reached_keeps_exact_counts() {
        // Four variables, `hi` 3 < 4: every count up to 3 is kept.
        let constraint = gcc_of(4, &[(1, 2, 3)]);
        assert_eq!(
            bounds_of(&constraint, &path_property(&constraint, &[1; 3]), 1),
            (3, 3)
        );
    }

    #[test]
    fn a_value_whose_upper_bound_can_never_be_reached_is_capped_at_its_lower_bound() {
        // Three variables, `hi` 3 >= 3: the upper bound can never bind, counts stop at `lo` = 2.
        let constraint = gcc_of(3, &[(1, 2, 3)]);
        assert_eq!(
            bounds_of(&constraint, &path_property(&constraint, &[1]), 1),
            (1, 1)
        );
        assert_eq!(
            bounds_of(&constraint, &path_property(&constraint, &[1, 1]), 1),
            (2, 2)
        );
        assert_eq!(
            bounds_of(&constraint, &path_property(&constraint, &[1, 1, 1]), 1),
            (2, 2)
        );
    }

    #[test]
    fn the_cap_applies_to_each_value_on_its_own() {
        // Value 1 saturates (hi 3 >= 3), value 2 does not (hi 1 < 3).
        let constraint = gcc_of(3, &[(1, 1, 3), (2, 0, 1)]);
        let property = path_property(&constraint, &[1, 1, 2, 2]);
        assert_eq!(bounds_of(&constraint, &property, 1), (1, 1));
        assert_eq!(bounds_of(&constraint, &property, 2), (2, 2));
    }

    #[test]
    fn folding_two_parents_takes_the_extreme_counts_of_each_value() {
        let constraint = helper();
        // Parent A has seen one 1, parent B one 2; both reach the node with an edge of value 1.
        let mut node = constraint.identity_property();
        constraint.fold(&mut node, &path_property(&constraint, &[1]), 1, true);
        constraint.fold(&mut node, &path_property(&constraint, &[2]), 1, true);
        assert_eq!(bounds_of(&constraint, &node, 1), (1, 2));
        assert_eq!(bounds_of(&constraint, &node, 2), (0, 1));
    }

    #[test]
    fn folding_a_wide_interval_shifts_both_ends() {
        let constraint = helper();
        let mut node = constraint.identity_property();
        constraint.fold(&mut node, &interval(&constraint, 1, 0, 1), 1, true);
        constraint.fold(&mut node, &interval(&constraint, 1, 2, 3), 1, true);
        assert_eq!(bounds_of(&constraint, &node, 1), (1, 4));
    }

    #[test]
    fn folding_does_not_depend_on_the_order_of_the_parents() {
        let constraint = helper();
        let left = path_property(&constraint, &[1, 1]);
        let right = path_property(&constraint, &[2]);
        let mut lr = constraint.identity_property();
        constraint.fold(&mut lr, &left, 2, true);
        constraint.fold(&mut lr, &right, 2, true);
        let mut rl = constraint.identity_property();
        constraint.fold(&mut rl, &right, 2, true);
        constraint.fold(&mut rl, &left, 2, true);
        assert_eq!(lr, rl);
    }

    #[test]
    fn a_parent_without_paths_stays_without_paths() {
        // Folding the identity must neither overflow nor turn the sentinel maximum 0 into a count.
        let constraint = helper();
        let mut node = constraint.identity_property();
        constraint.fold(&mut node, &constraint.identity_property(), 1, true);
        assert_eq!(node, constraint.identity_property());
        // And it does not disturb a real parent folded in afterwards.
        constraint.fold(&mut node, &path_property(&constraint, &[2]), 1, true);
        assert_eq!(bounds_of(&constraint, &node, 1), (1, 1));
        assert_eq!(bounds_of(&constraint, &node, 2), (1, 1));
    }

    #[test]
    fn merge_takes_the_smallest_min_and_the_largest_max_of_each_value() {
        let constraint = helper();
        let mut a = path_property(&constraint, &[1, 1, 2]);
        constraint.merge(&mut a, &path_property(&constraint, &[1, 2, 2]));
        assert_eq!(bounds_of(&constraint, &a, 1), (1, 2));
        assert_eq!(bounds_of(&constraint, &a, 2), (1, 2));
        assert_eq!(order_key(&constraint, &a), vec![1.0, 1.0, 2.0, 2.0]);
    }

    #[test]
    fn merge_is_idempotent_commutative_and_has_the_identity_as_neutral() {
        let constraint = helper();
        let a = path_property(&constraint, &[1, 2]);
        let b = interval(&constraint, 2, 0, 3);

        let mut twice = a.clone();
        constraint.merge(&mut twice, &a);
        assert_eq!(twice, a);

        let mut ab = a.clone();
        constraint.merge(&mut ab, &b);
        let mut ba = b.clone();
        constraint.merge(&mut ba, &a);
        assert_eq!(ab, ba);

        let mut with_identity = a.clone();
        constraint.merge(&mut with_identity, &constraint.identity_property());
        assert_eq!(with_identity, a);
    }

    #[test]
    fn eq_and_hash_compare_every_value() {
        let constraint = helper();
        let a = path_property(&constraint, &[1, 2]);
        assert_eq!(a, path_property(&constraint, &[2, 1]));
        assert_eq!(hash_of(&a), hash_of(&path_property(&constraint, &[2, 1])));
        // One interval differs, in either value, at either end.
        for other in [
            path_property(&constraint, &[1]),
            path_property(&constraint, &[2]),
            interval(&constraint, 1, 1, 2),
            {
                let mut p = path_property(&constraint, &[1, 2]);
                constraint.merge(&mut p, &path_property(&constraint, &[1, 2, 2]));
                p
            },
        ] {
            assert_ne!(a, other);
            assert_ne!(hash_of(&a), hash_of(&other));
        }
    }

    #[test]
    fn a_gcc_without_bounds_has_a_single_state() {
        let constraint = gcc_of(3, &[]);
        let identity = constraint.identity_property();
        let empty = constraint.empty_property();
        assert_eq!(identity, empty);
        let mut node = constraint.identity_property();
        constraint.fold(&mut node, &empty, 1, true);
        assert_eq!(node, empty);
        for value in 0..3 {
            assert!(!constraint.is_assignment_invalid(&empty, &empty, 1, constraint.symbol(value)));
        }
    }

    // ----------------------------------------------------------------------------------------
    // is_assignment_invalid called directly on properties
    // ----------------------------------------------------------------------------------------

    #[test]
    fn the_bounds_of_a_value_are_inclusive() {
        // Value 1 on a parent [1, 2] and a child [0, 1]: an edge of value 1 gives the counts
        // [2, 4], an edge of another value gives [1, 3]. The second bounded value, 2, stays at 0.
        let helper = helper();
        let parent = interval(&helper, 1, 1, 2);
        let child = interval(&helper, 1, 0, 1);
        // (lo, hi, edge value, invalid?)
        let cases = [
            (5, 5, 1, true),  // max 4 < lo 5
            (4, 4, 1, false), // max 4 == lo 4
            (0, 2, 1, false), // min 2 == hi 2
            (0, 1, 1, true),  // min 2 > hi 1
            (4, 4, 0, true),  // max 3 < lo 4
            (3, 3, 0, false), // max 3 == lo 3
            (0, 1, 0, false), // min 1 == hi 1
            (0, 0, 0, true),  // min 1 > hi 0
        ];
        for (lo, hi, value, invalid) in cases {
            let constraint = gcc_of(10, &[(1, lo, hi), (2, 0, 3)]);
            assert_eq!(
                constraint.is_assignment_invalid(&parent, &child, 1, constraint.symbol(value)),
                invalid,
                "bounds [{lo}, {hi}] edge value {value}"
            );
        }
    }

    #[test]
    fn every_bounded_value_is_checked() {
        let helper = helper();
        let nothing = helper.empty_property();
        // Value 1 is fine (lo 0), value 2 needs 3 occurrences that no path brings.
        let needs_two = gcc_of(10, &[(1, 0, 3), (2, 3, 3)]);
        assert!(needs_two.is_assignment_invalid(&nothing, &nothing, 1, needs_two.symbol(1)));
        // Swapped roles.
        let needs_one = gcc_of(10, &[(1, 3, 3), (2, 0, 3)]);
        assert!(needs_one.is_assignment_invalid(&nothing, &nothing, 1, needs_one.symbol(2)));
        // Both are met.
        let fine = gcc_of(10, &[(1, 0, 3), (2, 0, 3)]);
        assert!(!fine.is_assignment_invalid(&nothing, &nothing, 1, fine.symbol(1)));
    }

    #[test]
    fn an_edge_with_an_unbounded_value_can_be_invalid() {
        // The edge adds nothing to the count of 1, which is still short of its lower bound.
        let constraint = gcc_of(10, &[(1, 2, 3), (2, 0, 3)]);
        let nothing = constraint.empty_property();
        assert!(constraint.is_assignment_invalid(&nothing, &nothing, 1, constraint.symbol(0)));
        // With one 1 on each side the same edge is fine.
        let one = path_property(&constraint, &[1]);
        assert!(!constraint.is_assignment_invalid(&one, &one, 1, constraint.symbol(0)));
    }

    #[test]
    fn only_the_value_of_the_edge_is_shifted() {
        // Each of 1 and 2 occurs at most once; the parent has already seen one 1.
        let constraint = gcc_of(10, &[(1, 0, 1), (2, 0, 1)]);
        let parent = path_property(&constraint, &[1]);
        let child = constraint.empty_property();
        // A second 1 is too many, a 2 is fine, an unbounded value is fine.
        assert!(constraint.is_assignment_invalid(&parent, &child, 1, constraint.symbol(1)));
        assert!(!constraint.is_assignment_invalid(&parent, &child, 1, constraint.symbol(2)));
        assert!(!constraint.is_assignment_invalid(&parent, &child, 1, constraint.symbol(0)));
    }

    #[test]
    fn the_parent_and_the_child_both_count() {
        let constraint = gcc_of(10, &[(1, 2, 2), (2, 0, 3)]);
        let one = path_property(&constraint, &[1]);
        let none = constraint.empty_property();
        // Parent only: 1 + 1 = 2 with an edge of value 1. Child only: the same.
        assert!(!constraint.is_assignment_invalid(&one, &none, 1, constraint.symbol(1)));
        assert!(!constraint.is_assignment_invalid(&none, &one, 1, constraint.symbol(1)));
        // Both: 1 + 1 + 1 = 3 > hi.
        assert!(constraint.is_assignment_invalid(&one, &one, 1, constraint.symbol(1)));
    }

    #[test]
    fn an_edge_next_to_a_node_without_paths_is_invalid() {
        // Such a node is about to be removed; the sentinels must not be added to anything.
        let constraint = helper();
        let identity = constraint.identity_property();
        let real = path_property(&constraint, &[1]);
        assert!(constraint.is_assignment_invalid(&identity, &identity, 0, constraint.symbol(0)));
        assert!(constraint.is_assignment_invalid(&identity, &real, 0, constraint.symbol(1)));
        assert!(constraint.is_assignment_invalid(&real, &identity, 0, constraint.symbol(1)));
    }

    // ----------------------------------------------------------------------------------------
    // Compiled MDDs against a brute-force oracle
    // ----------------------------------------------------------------------------------------

    fn permutations(n: usize) -> Vec<Vec<usize>> {
        if n == 0 {
            return vec![vec![]];
        }
        let mut result = vec![];
        for rest in permutations(n - 1) {
            for position in 0..=rest.len() {
                let mut order = rest.clone();
                order.insert(position, n - 1);
                result.push(order);
            }
        }
        result
    }

    #[test]
    fn exact_mdd_for_small_cases_and_every_ordering() {
        let cases: Vec<Case> = vec![
            // All different, with three values.
            (
                vec![dom(3), dom(3), dom(3)],
                vec![(0, 0, 1), (1, 0, 1), (2, 0, 1)],
            ),
            // Exactly twice.
            (vec![dom(2); 4], vec![(1, 2, 2)]),
            // A range and an upper bound.
            (vec![dom(3), dom(3), dom(3)], vec![(0, 1, 2), (2, 0, 1)]),
            // Nothing binds.
            (vec![dom(2), dom(2), dom(2)], vec![(1, 0, 3)]),
            // Two values exactly once, the others free.
            (
                vec![dom(3), dom(3), dom(3), dom(3)],
                vec![(0, 1, 1), (1, 1, 1)],
            ),
            // Negative values and domains that differ.
            (
                vec![vec![-1, 4], vec![4, 7], vec![-1, 7]],
                vec![(4, 1, 1), (-1, 0, 1)],
            ),
            (vec![dom(3), vec![5, 6], dom(3)], vec![(5, 1, 2), (0, 1, 1)]),
            // Lower bounds only, so that every count saturates.
            (vec![dom(3); 4], vec![(0, 1, 4), (1, 1, 4)]),
        ];
        for (domains, bounds) in cases {
            let n = domains.len();
            let scope: Vec<usize> = (0..n).collect();
            for order in permutations(n) {
                let (problem, _) = full(&domains, &bounds);
                let mdd = compile(problem, order.clone(), usize::MAX);
                assert_eq!(
                    accepted(&mdd),
                    expected(&domains, &[(&scope, &bounds)]),
                    "domains {domains:?} bounds {bounds:?} order {order:?}"
                );
            }
        }
    }

    #[test]
    fn unreachable_bounds_are_unsat() {
        let cases: Vec<Case> = vec![
            // A value that no domain contains must occur.
            (vec![vec![0], vec![0]], vec![(1, 1, 2)]),
            // Both variables are forced to 1, which may occur once.
            (vec![vec![1], vec![1]], vec![(1, 0, 1)]),
            // Two values must each occur twice among three variables: this one is only seen
            // once the MDD is refined, because the values are bounded on their own.
            (vec![dom(2); 3], vec![(0, 2, 3), (1, 2, 3)]),
            // lo above hi.
            (vec![dom(2); 2], vec![(1, 2, 1)]),
        ];
        for (domains, bounds) in cases {
            let (problem, _) = full(&domains, &bounds);
            let mdd = compile(problem, (0..domains.len()).collect(), usize::MAX);
            assert!(accepted(&mdd).is_empty(), "{domains:?} {bounds:?}");
        }
    }

    #[test]
    fn a_value_that_cannot_occur_may_still_be_capped_at_zero() {
        let domains = [dom(2), dom(2)];
        let (problem, _) = full(&domains, &[(9, 0, 0)]);
        assert_eq!(accepted(&compile(problem, vec![0, 1], usize::MAX)).len(), 4);
    }

    #[test]
    fn no_bound_accepts_every_tuple() {
        let domains = [dom(2), dom(3)];
        let (problem, _) = full(&domains, &[]);
        assert_eq!(accepted(&compile(problem, vec![0, 1], usize::MAX)).len(), 6);
    }

    #[test]
    fn a_single_bound_is_an_among_on_that_value() {
        let cases: Vec<(Vec<Vec<isize>>, isize, usize, usize)> = vec![
            (vec![dom(3); 3], 1, 1, 2),
            (vec![dom(2); 4], 1, 2, 2),
            (vec![dom(3); 3], 2, 0, 1),
            (vec![dom(3); 3], 0, 2, 3),
        ];
        for (domains, value, lo, hi) in cases {
            let (problem, _) = full(&domains, &[(value, lo, hi)]);
            let from_gcc = accepted(&compile(problem, (0..domains.len()).collect(), usize::MAX));

            let mut problem = Problem::default();
            let vars: Vec<VariableIndex> = domains
                .iter()
                .map(|d| problem.add_variable(d.clone()))
                .collect();
            among(&mut problem, vars, vec![value], lo, hi);
            let from_among = accepted(&compile(problem, (0..domains.len()).collect(), usize::MAX));

            assert_eq!(from_gcc, from_among, "value {value} in [{lo}, {hi}]");
        }
    }

    #[test]
    fn at_most_one_of_each_value_is_all_different() {
        let domains = [dom(4), dom(4), dom(4)];
        let bounds: Vec<(isize, usize, usize)> = (0..4).map(|v| (v, 0, 1)).collect();
        let (problem, _) = full(&domains, &bounds);
        let from_gcc = accepted(&compile(problem, vec![0, 1, 2], usize::MAX));

        let mut problem = Problem::default();
        let vars: Vec<VariableIndex> = domains
            .iter()
            .map(|d| problem.add_variable(d.clone()))
            .collect();
        all_different(&mut problem, vars);
        let from_all_different = accepted(&compile(problem, vec![0, 1, 2], usize::MAX));

        assert_eq!(from_gcc.len(), 24);
        assert_eq!(from_gcc, from_all_different);
    }

    /// Two Gcc constraints on one variable per domain.
    fn two_scopes(domains: &[Vec<isize>], first: Spec, second: Spec) -> Problem {
        let (mut problem, vars) = scoped(domains, first.0, first.1);
        gcc(
            &mut problem,
            second.0.iter().map(|&i| vars[i]).collect(),
            second.1.to_vec(),
        );
        problem
    }

    #[test]
    fn a_constraint_ignores_the_layers_of_the_other_one() {
        let domains = [dom(3), dom(3), dom(3), dom(3)];
        let first: Spec = (&[0, 2], &[(1, 1, 1)]);
        let second: Spec = (&[1, 3], &[(2, 1, 2), (0, 0, 1)]);
        for order in [vec![0, 1, 2, 3], vec![3, 1, 2, 0], vec![1, 3, 0, 2]] {
            let problem = two_scopes(&domains, first, second);
            let mdd = compile(problem, order.clone(), usize::MAX);
            assert_eq!(
                accepted(&mdd),
                expected(&domains, &[first, second]),
                "order {order:?}"
            );
        }
    }

    #[test]
    fn overlapping_scopes_are_exact() {
        let domains = [dom(3), dom(3), dom(3)];
        let first: Spec = (&[0, 1], &[(1, 1, 1), (2, 0, 1)]);
        let second: Spec = (&[1, 2], &[(0, 1, 2)]);
        let problem = two_scopes(&domains, first, second);
        let mdd = compile(problem, vec![0, 1, 2], usize::MAX);
        let want = expected(&domains, &[first, second]);
        assert_eq!(accepted(&mdd), want);
        assert!(!want.is_empty());
    }

    #[test]
    fn combined_with_not_equals_is_exact() {
        let domains = [dom(3), dom(3), dom(3)];
        let bounds = [(2, 1, 1)];
        let (mut problem, vars) = full(&domains, &bounds);
        not_equals(&mut problem, vars[0], vars[1]);
        let mdd = compile(problem, vec![0, 1, 2], usize::MAX);
        let want: Vec<Vec<isize>> = expected(&domains, &[(&[0, 1, 2], &bounds)])
            .into_iter()
            .filter(|t| t[0] != t[1])
            .collect();
        assert_eq!(accepted(&mdd), want);
        assert!(!want.is_empty());
    }

    #[test]
    fn a_shift_cover_like_the_one_of_the_nurse_models_is_exact() {
        // Five days, the shifts 1 to 3 and 0 for a day off: each shift is bounded, the day off is
        // free.
        let domains = vec![dom(4); 5];
        let bounds = [(1, 1, 2), (2, 0, 2), (3, 1, 3)];
        let (problem, _) = full(&domains, &bounds);
        let mdd = compile(problem, (0..5).collect(), usize::MAX);
        let scope: Vec<usize> = (0..5).collect();
        assert_eq!(accepted(&mdd), expected(&domains, &[(&scope, &bounds)]));
    }

    #[test]
    fn a_saturated_value_needs_at_most_lo_plus_one_nodes_per_layer() {
        // Six binary variables, the value 1 occurs at least twice: its upper bound is 6, which can
        // never bind, so a layer only needs the counts 0, 1 and "2 or more".
        let domains = vec![dom(2); 6];
        let (problem, _) = full(&domains, &[(1, 2, 6)]);
        let mdd = compile(problem, (0..6).collect(), usize::MAX);
        let sizes: Vec<usize> = (0..=6).map(|l| mdd.number_nodes_in_layer(l)).collect();
        assert_eq!(sizes, vec![1, 2, 3, 3, 3, 2, 1]);
    }

    #[test]
    fn a_value_whose_upper_bound_can_bind_keeps_every_count() {
        // The same six variables with the value 1 at most three times: the counts 0 to 3 all
        // matter.
        let domains = vec![dom(2); 6];
        let (problem, _) = full(&domains, &[(1, 0, 3)]);
        let mdd = compile(problem, (0..6).collect(), usize::MAX);
        let widest = (0..=6).map(|l| mdd.number_nodes_in_layer(l)).max().unwrap();
        assert_eq!(widest, 4);
    }

    #[test]
    fn a_saturated_lower_bound_compiles_smaller_than_the_same_among() {
        let domains = vec![dom(2); 6];
        let (problem, _) = full(&domains, &[(1, 2, 6)]);
        let compact = compile(problem, (0..6).collect(), usize::MAX);

        let mut problem = Problem::default();
        let vars: Vec<VariableIndex> = domains
            .iter()
            .map(|d| problem.add_variable(d.clone()))
            .collect();
        // An Among with a lower bound only is a Gcc with that bound, uncapped.
        among(&mut problem, vars, vec![1], 2, 7);
        let verbose = compile(problem, (0..6).collect(), usize::MAX);

        assert_eq!(accepted(&compact), accepted(&verbose));
        let nodes = |mdd: &Mdd| -> usize { (0..=6).map(|l| mdd.number_nodes_in_layer(l)).sum() };
        assert!(nodes(&compact) < nodes(&verbose));
    }

    /// The tiny deterministic generator used for the random instances below.
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, bound: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % bound
        }
    }

    /// A random instance: domains over {0, ..., 3} and, for about half of the four values, a
    /// bound whose upper end may exceed the number of variables (so that saturating and
    /// binding bounds both show up) and whose lower end may be unreachable.
    fn random_instance(rng: &mut Lcg) -> Case {
        let n = 2 + rng.below(4) as usize;
        let domains: Vec<Vec<isize>> = (0..n)
            .map(|_| {
                let mut d: Vec<isize> = (0..4).filter(|_| rng.below(2) == 1).collect();
                if d.is_empty() {
                    d.push(rng.below(4) as isize);
                }
                d
            })
            .collect();
        let mut bounds = vec![];
        for value in 0..4isize {
            if rng.below(2) == 1 {
                let lo = rng.below(n as u64 + 1) as usize;
                let hi = lo + rng.below((n + 2 - lo) as u64) as usize;
                bounds.push((value, lo, hi));
            }
        }
        // Declaration order does not matter, so shuffle it.
        for i in (1..bounds.len()).rev() {
            bounds.swap(i, rng.below(i as u64 + 1) as usize);
        }
        (domains, bounds)
    }

    #[test]
    fn random_instances_are_exact_once_settled() {
        let mut rng = Lcg(2024);
        for _ in 0..200 {
            let (domains, bounds) = random_instance(&mut rng);
            let n = domains.len();
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                order.swap(i, rng.below(i as u64 + 1) as usize);
            }
            let scope: Vec<usize> = (0..n).collect();
            let (problem, _) = full(&domains, &bounds);
            let mdd = compile(problem, order.clone(), usize::MAX);
            assert_eq!(
                accepted(&mdd),
                expected(&domains, &[(&scope, &bounds)]),
                "domains {domains:?} bounds {bounds:?} order {order:?}"
            );
        }
    }

    #[test]
    fn the_initial_relaxation_never_loses_a_solution() {
        // Width 1 keeps the first relaxation, with no splitting and no merging.
        let mut rng = Lcg(77);
        for _ in 0..200 {
            let (domains, bounds) = random_instance(&mut rng);
            let n = domains.len();
            let scope: Vec<usize> = (0..n).collect();
            let want = expected(&domains, &[(&scope, &bounds)]);
            let (problem, _) = full(&domains, &bounds);
            let got = accepted(&compile(problem, (0..n).collect(), 1));
            for solution in &want {
                assert!(
                    got.contains(solution),
                    "lost {solution:?}: domains {domains:?} bounds {bounds:?}"
                );
            }
        }
    }

    #[test]
    fn relaxed_mdds_never_lose_a_solution() {
        // For random instances and several width budgets, every solution of the oracle must be
        // accepted: a relaxation may accept more, never less.
        let mut rng = Lcg(77);
        for _ in 0..200 {
            let (domains, bounds) = random_instance(&mut rng);
            let n = domains.len();
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                order.swap(i, rng.below(i as u64 + 1) as usize);
            }
            let scope: Vec<usize> = (0..n).collect();
            let want = expected(&domains, &[(&scope, &bounds)]);
            for width in [1usize, 2, 3, usize::MAX] {
                let (problem, _) = full(&domains, &bounds);
                let mdd = compile(problem, order.clone(), width);
                let got = accepted(&mdd);
                for solution in &want {
                    assert!(
                        got.contains(solution),
                        "lost {solution:?}: domains {domains:?} bounds {bounds:?} order {order:?} width {width}"
                    );
                }
            }
        }
    }

    // ----------------------------------------------------------------------------------------
    // Domains that change after construction
    // ----------------------------------------------------------------------------------------

    #[test]
    fn a_domain_that_shrinks_after_construction_is_fine() {
        let (mut problem, vars) = full(&[dom(3), dom(3)], &[(1, 1, 1)]);
        problem[vars[0]].set_domain(vec![1]);
        let mdd = compile(problem, vec![0, 1], usize::MAX);
        assert_eq!(accepted(&mdd), vec![vec![1, 0], vec![1, 2]]);
    }

    #[test]
    fn a_domain_that_grows_after_construction_is_fine() {
        // Only the bounds are stored, so a new value is simply counted.
        let (mut problem, vars) = full(&[dom(2), dom(2)], &[(9, 1, 1)]);
        problem[vars[0]].set_domain(vec![0, 9]);
        let mdd = compile(problem, vec![0, 1], usize::MAX);
        assert_eq!(accepted(&mdd), vec![vec![9, 0], vec![9, 1]]);
    }

    #[test]
    fn a_property_is_a_single_state_when_every_path_has_the_same_counts() {
        let constraint = gcc_of(3, &[(1, 0, 2), (2, 0, 2)]);
        assert!(constraint.is_single_state(&constraint.empty_property(), 0));
        assert!(constraint.is_single_state(&path_property(&constraint, &[1, 2]), 0));
        // The same counts in another order.
        let mut same_counts = path_property(&constraint, &[1, 2]);
        constraint.merge(&mut same_counts, &path_property(&constraint, &[2, 1]));
        assert!(constraint.is_single_state(&same_counts, 0));
        // One value counted differently: a slot is no longer a single count.
        assert!(!constraint.is_single_state(&interval(&constraint, 1, 0, 2), 0));
        let mut other_counts = path_property(&constraint, &[1, 2]);
        constraint.merge(&mut other_counts, &path_property(&constraint, &[1, 1]));
        assert!(!constraint.is_single_state(&other_counts, 0));
        assert!(!constraint.is_single_state(&constraint.identity_property(), 0));
    }
}
