//! `AllDifferent`: the variables of the scope must take pairwise different values.
//!
//! # Meaning
//!
//! Constrains $x_1, \dots, x_n$ so that $x_i \neq x_j$ for every $i \neq j$. An empty scope or a
//! scope with a single variable is always satisfied.
//!
//! A variable that appears twice in the scope can never differ from itself, so such a constraint
//! has no solution. As for [`NotEquals`] with `x == y`, it is accepted with a
//! warning: it is useful to be able to add it on the fly (for instance when learning constraints
//! on an UNSAT problem) and let the compilation conclude that the problem is UNSAT.
//!
//! # How it compiles
//!
//! A node carries a pair of sets of values, $(A, S)$, stored as bitsets (one bit per value of the
//! union of the domains of the scope). They describe the paths that reach the node (top-down) or
//! leave it (bottom-up), counting only the assignments of variables of the scope:
//!
//! - $A$ holds the values taken on *every* such path;
//! - $S$ holds the values taken on *some* such path.
//!
//! The same property is used in both directions. For a single path, $A = S$ is the set of its
//! values.
//!
//! ## Property update
//!
//! A node folds the properties of its parents (top-down) or children (bottom-up), each extended
//! with the value of the edge when the layer is in scope:
//!
//! $$(A, S) \otimes v = (A \cup \{v\}, S \cup \{v\})$$
//!
//! The results of the different edges are combined with $A \leftarrow A \cap A'$ and
//! $S \leftarrow S \cup S'$. Out of scope layers copy the property unchanged.
//!
//! ## Node merging
//!
//! Merging two nodes combines their properties the same way,
//! $(A, S) \oplus (A', S') = (A \cap A', S \cup S')$. A value is on all the paths of the merged
//! node only if it was on all the paths of both nodes, and on some path if it was on some path of
//! either, so the merged node over-approximates both.
//!
//! ## Edge filtering
//!
//! An edge with value $v$ at a layer of the scope, between a parent with property $(A_p, S_p)$ and
//! a child with property $(A_c, S_c)$, is removed in two situations:
//!
//! 1. $v \in A_p \cup A_c$: $v$ is taken on every path above, or on every path below, so no
//!    assignment going through this edge can take it again.
//! 2. **Too few values** (pigeonhole, which includes the Hall sets): let $u$ and $d$ be the numbers
//!    of scope variables above and below the layer. The edge is removed if
//!
//!    $$|S_p \cup \{v\}| \le u, \quad |S_c \cup \{v\}| \le d, \quad \text{or} \quad
//!    |S_p \cup S_c \cup \{v\}| \le u + d.$$
//!
//! Why rule 2 is sound, for its first inequality:
//!
//! - $S_p$ holds every value taken above the node on some path. A solution through the edge takes
//!   its $u$ values above the layer in $S_p$, and they are pairwise different.
//! - With $v$ at the edge, the $u + 1$ variables of the scope from its top down to this layer take
//!   $u + 1$ different values, all in $S_p \cup \{v\}$.
//! - So a solution through the edge needs $|S_p \cup \{v\}| \ge u + 1$: when
//!   $|S_p \cup \{v\}| \le u$ there is none.
//!
//! The second inequality is the same argument below the layer, with $S_c$ and $d$. The third is the
//! whole scope: its $u + d + 1$ variables take different values in $S_p \cup S_c \cup \{v\}$.
//!
//! Rule 2 contains the Hall sets: if $v \in S_p$ and $|S_p| = u$, the $u$ variables above use up the
//! values of $S_p$, and indeed $|S_p \cup \{v\}| = u$; likewise below, and for the other $u + d$
//! variables of the scope when $v \in S_p \cup S_c$ and $|S_p \cup S_c| = u + d$. It also removes every
//! edge of a node whose sets are already too small ($|S_p| < u$, say). The one-sided inequalities
//! matter in a relaxed diagram: a merged node can have $|S_p| = u$ while $A_p \neq S_p$ (the merge
//! kept paths that repeat a value, which no solution follows), and the values below can make
//! $|S_p \cup S_c|$ larger than $u + d$, so that neither rule 1 nor the whole scope sees what the side
//! alone shows. With width 1, where $S$ is the union of the domains, the one-sided inequalities are
//! the Hall sets of a prefix or a suffix of the scope in the order of the layers. The same three
//! rules are in the AllDifferent of MiniCPP's MDD compiler (`allDiffMDD`; Gentzel, Michel and van
//! Hoeve, *HADDOCK: A Language and Architecture for Decision Diagram Compilation*, CP 2020).
//!
//! ## Single state
//!
//! A node is a single state, in the sense of [`Propagator::is_single_state`], when
//! $A = S$. Every path $P_i$ to the node has $A \subseteq P_i \subseteq S$, so if the two sets are
//! equal all the paths take the same set of values, and the future of the node does not depend on
//! which path was followed. If two paths differ, a value is in $S$ and not in $A$.
//!
//! # Design notes
//!
//! - **One bit per value of the union of the domains of the scope**, numbered by the constraint,
//!   which also gives the bit of an edge as its symbol. Bit numbers are arbitrary and only
//!   meaningful inside one constraint. The property holds the two bitsets alone.
//! - **Domains are read once, in [`AllDifferent::new`].** Shrinking a domain afterwards is fine;
//!   adding a value that was not there at construction time makes compilation panic, because
//!   that value has no bit.
//! - **Two neutral properties.** [`identity_property`](Propagator::identity_property) is the seed
//!   of a fold: $A$ is full (the neutral element of the intersection), $S$ is empty.
//!   [`empty_property`](Propagator::empty_property) is the property of the root and of the sink:
//!   no path has assigned anything, so both sets are empty.
//! - **Layers that are not in the scope are ignored.** The counts $u$ and $d$ are only about the
//!   variables of the scope, whatever their position in the order.
//! - **Rule 2 turns off with zero counts.** A constraint built without Hall sets (embedded in one
//!   that lets a value repeat) stores $u = d = 0$ at every layer: a set with $v$ added holds at least
//!   one value, so no inequality of rule 2 can hold, and the filter needs no branch for it.
//!
//! # Example
//!
//! ```
//! use aicad::constraints::{AllDifferent, Constraint};
//! use aicad::modelling::*;
//!
//! let mut problem = Problem::default();
//! let vars = problem.add_variables(3, vec![0, 1, 2]);
//! let all_diff = AllDifferent::new(vars, &problem);
//!
//! assert!(all_diff.is_satisfied(&[2, 0, 1]));
//! assert!(!all_diff.is_satisfied(&[2, 0, 2]));
//! ```
//!
//! # References
//!
//! - Hoda, van Hoeve and Hooker, *A systematic approach to MDD-based constraint programming*, CP 2010.
//!
use super::*;
use crate::modelling::VariableIndex;
use crate::utils::Bitset;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

/// Per-node state of [`AllDifferent`]: the pair $(A, S)$ of the values taken on all, respectively
/// on some, of the paths that reach the node (top-down) or leave it (bottom-up).
///
/// Bit `b` is set when `map` sends a value to `b` that satisfies the condition. `merge` is
/// $A \cap A'$ and $S \cup S'$, so a merged node over-approximates both parents. See the
/// [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, deepsize::DeepSizeOf)]
pub struct AllDifferentProperty {
    /// $A$: values taken on all paths.
    value_all_path: Bitset,
    /// $S$: values taken on some path.
    value_some_path: Bitset,
}

impl std::hash::Hash for AllDifferentProperty {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        for word in self.value_all_path.iter() {
            state.write_u64(word);
        }
        for word in self.value_some_path.iter() {
            state.write_u64(word);
        }
    }
}

impl AllDifferentProperty {
    /// Creates a property whose bitsets have room for `n` bits. `all_path_reset` is the starting
    /// word of `value_all_path`: `!0` (all ones, the identity of the intersection) for the seed of
    /// a fold, `0` (empty) for the property of an empty path. See
    /// `Propagator::identity_property` and `Propagator::empty_property`.
    fn new(n: usize, all_path_reset: u64) -> Self {
        let mut value_all_path = Bitset::new(n);
        value_all_path.reset(all_path_reset);
        let value_some_path = Bitset::new(n);
        Self {
            value_all_path,
            value_some_path,
        }
    }

    /// True if the value with this bit (see [`AllDifferent::bit_of`]) is on some path, that is in
    /// $S$. A value that has no bit is on no path.
    pub(super) fn is_some_bit(&self, bit: Option<usize>) -> bool {
        bit.is_some_and(|bit| self.value_some_path.contains(bit))
    }

    /// True if the value with this bit is on every path, that is in $A$. A value that has no bit
    /// is on no path.
    pub(super) fn is_all_bit(&self, bit: Option<usize>) -> bool {
        bit.is_some_and(|bit| self.value_all_path.contains(bit))
    }

    /// True if some value other than the one with this bit (if any) is on every path, that is if
    /// $A \setminus \{v\}$ is not empty.
    pub(super) fn has_all_besides(&self, bit: Option<usize>) -> bool {
        self.value_all_path.size() > usize::from(self.is_all_bit(bit))
    }

    /// The two numbers that order properties: $|A|$ and $|S|$.
    pub(super) fn order_key_parts(&self) -> [f64; 2] {
        [
            self.value_all_path.size() as f64,
            self.value_some_path.size() as f64,
        ]
    }
}

/// The constraint that the variables of its scope take pairwise different values. See the
/// [module documentation](self) for the semantics and for how it is compiled into an MDD.
#[derive(Clone, deepsize::DeepSizeOf)]
pub struct AllDifferent {
    /// Scope of the constraint.
    variables: Vec<VariableIndex>,
    /// Union of the domains of the variables in the scope, read at construction time.
    domain: FxHashSet<isize>,
    /// Map each value of the joint domains to a bit in the properties' bitsets.
    val_to_bit: Arc<FxHashMap<isize, usize>>,
    /// For each layer of the scope, the numbers of scope variables above and below it, $(u, d)$ of
    /// rule 2, or `(0, 0)` when that rule is off (`hall_sets` false). Layers out of the scope hold
    /// `(0, 0)` and are never read. Empty until `update_variable_ordering`.
    hall_set_bounds: Vec<(usize, usize)>,
    /// Bitset telling if a layer is in the scope of the constraint. Empty until
    /// `update_variable_ordering` is called, which is how a missing ordering is detected.
    layer_in_scope: Vec<u64>,
    /// True if a variable appears more than once in the scope: no assignment is accepted.
    has_duplicate: bool,
    /// False when the constraint is embedded in one that lets some value repeat, which makes rule 2
    /// (too few values) meaningless: its counts are then all zero, so that it never applies.
    hall_sets: bool,
}

impl AllDifferent {
    /// Builds the constraint over `variables`.
    ///
    /// The bit numbering is taken from the values in the domains of the variables *at this
    /// point*; see the module notes about domains that change later. A variable repeated in the
    /// scope is accepted: a warning is emitted and the constraint has no satisfying assignment.
    pub fn new(variables: Vec<VariableIndex>, problem: &Problem) -> Self {
        let distinct: FxHashSet<VariableIndex> = variables.iter().copied().collect();
        let has_duplicate = distinct.len() != variables.len();
        if has_duplicate {
            log::warn!(
                "Building the constraint AllDifferent with a variable repeated in its scope."
            );
        }
        let mut domain = FxHashSet::<isize>::default();
        for variable in variables.iter().copied() {
            domain.extend(problem[variable].iter_domain());
        }
        let val_to_bit: Arc<FxHashMap<isize, usize>> = Arc::new(
            domain
                .iter()
                .copied()
                .enumerate()
                .map(|(bit, val)| (val, bit))
                .collect(),
        );
        Self {
            variables,
            domain,
            val_to_bit,
            hall_set_bounds: vec![],
            layer_in_scope: vec![],
            has_duplicate,
            hall_sets: true,
        }
    }

    /// The same constraint with rule 2 (too few values: pigeonhole and Hall sets, see the module
    /// documentation) turned off. For constraints that embed an
    /// `AllDifferent` where one value may be taken any number of times (a dummy value), so that
    /// the variables of the scope do not need to take as many different values as they are.
    pub(super) fn without_hall_sets(mut self) -> Self {
        self.hall_sets = false;
        self
    }
}

impl AllDifferent {
    /// The bit that stands for `value` in the bitsets of the properties, if the value is in the
    /// domain of a variable of the scope. Constraints that embed an `AllDifferent` use it to read
    /// a property without a hash lookup per test.
    pub(super) fn bit_of(&self, value: isize) -> Option<usize> {
        self.val_to_bit.get(&value).copied()
    }

    /// The test of [`Propagator::is_assignment_invalid`], on concrete properties, plus one more
    /// rule for constraints that embed an `AllDifferent` and know that every one of `must_cover`
    /// values has to be taken: the edge is also invalid if fewer than `must_cover` values are on
    /// some path through it, that is if $|S_{parent} \cup S_{child} \cup \{v\}| < $ `must_cover`.
    /// It reads the same union as the whole-scope inequality of rule 2, which is why they are one
    /// function.
    ///
    /// The whole-scope test is repeated here, and not shared with the plain test, so that the
    /// plain test costs exactly what it would alone.
    pub(super) fn is_assignment_invalid_covering(
        &self,
        parent: &AllDifferentProperty,
        child: &AllDifferentProperty,
        layer: usize,
        bit: u32,
        must_cover: usize,
    ) -> bool {
        if self.has_duplicate {
            return true;
        }
        let bit = bit as usize;
        if parent.value_all_path.contains(bit) || child.value_all_path.contains(bit) {
            return true;
        }
        let (above, below) = self.hall_set_bounds[layer];
        let in_parent = parent.value_some_path.contains(bit);
        let in_child = child.value_some_path.contains(bit);
        if too_few_values_on_a_side(parent, child, above, below, in_parent, in_child) {
            return true;
        }
        // |S_p ∪ S_c ∪ {v}|, against the whole scope and against the values to cover.
        let values = parent.value_some_path.size_union(&child.value_some_path)
            + usize::from(!(in_parent || in_child));
        values <= above + below || values < must_cover
    }

    /// The seed of a fold, as a concrete property (see `identity_property`).
    pub(super) fn identity(&self) -> AllDifferentProperty {
        AllDifferentProperty::new(self.domain.len(), !0)
    }

    /// The property of the empty path, as a concrete property (see `empty_property`).
    pub(super) fn empty(&self) -> AllDifferentProperty {
        AllDifferentProperty::new(self.domain.len(), 0)
    }
}

impl Constraint for AllDifferent {
    fn structural_key(&self, _problem: &Problem) -> ConstraintShapeKey {
        ConstraintShapeKey::AllDifferent {
            arity: self.variables.len(),
        }
    }

    fn update_variable_ordering(&mut self, order: &[VariableIndex]) {
        let scope: FxHashSet<VariableIndex> = self.variables.iter().copied().collect();
        let mut scope_layers = Vec::with_capacity(scope.len());
        self.layer_in_scope = vec![0; order.len() / 64 + 1];
        for (layer, &variable) in order.iter().enumerate() {
            if scope.contains(&variable) {
                // Sets the bit of the layer to 1
                self.layer_in_scope[layer / 64] |= 1 << (layer % 64);
                scope_layers.push(layer);
            }
        }
        debug_assert_eq!(
            scope_layers.len(),
            scope.len(),
            "a variable of the scope is missing from the ordering"
        );

        // The i-th variable of the scope (by layer) has i variables above and n - 1 - i below.
        self.hall_set_bounds = vec![(0, 0); order.len()];
        let n = scope_layers.len();
        for (pos, layer) in scope_layers.into_iter().enumerate() {
            self.hall_set_bounds[layer] = if self.hall_sets {
                (pos, n - 1 - pos)
            } else {
                // A set with the value added holds at least one value: with zero counts, no
                // inequality of rule 2 holds.
                (0, 0)
            };
        }
    }

    /// Returns true if the layer is constrained by self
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
        // panics on the out-of-range index. A repeated variable repeats its value: not satisfied.
        let mut set = FxHashSet::<isize>::default();
        for variable in self.variables.iter().copied() {
            let value = assignment[*variable];
            if !set.insert(value) {
                return false;
            }
        }
        true
    }

    fn name(&self) -> &'static str {
        "AllDifferent"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Propagator for AllDifferent {
    type Property = AllDifferentProperty;
    /// The bit of the value.
    type Symbol = u32;

    fn symbol(&self, value: isize) -> u32 {
        *self
            .val_to_bit
            .get(&value)
            .unwrap_or_else(|| panic!("{value} is in no domain of the AllDifferent")) as u32
    }

    fn identity_property(&self) -> AllDifferentProperty {
        self.identity()
    }

    fn set_identity(&self, property: &mut AllDifferentProperty) {
        property.value_all_path.reset_for(self.domain.len(), !0);
        property.value_some_path.reset_for(self.domain.len(), 0);
    }

    fn empty_property(&self) -> AllDifferentProperty {
        self.empty()
    }

    fn is_assignment_invalid(
        &self,
        parent: &AllDifferentProperty,
        child: &AllDifferentProperty,
        layer: usize,
        bit: u32,
    ) -> bool {
        // A repeated variable has no solution: every edge of its layer is invalid. The sets
        // cannot see this, since they only record values.
        if self.has_duplicate {
            return true;
        }
        let bit = bit as usize;

        // The value is already forced on every path up to the parent, or forced on every path
        // from the child down to the sink; can not use this value for the variable
        if parent.value_all_path.contains(bit) || child.value_all_path.contains(bit) {
            return true;
        }

        // Too few values (rule 2): the variables of the scope from its top down to this layer,
        // from this layer down to its bottom, or all of them, need more different values than the
        // sets and the edge hold together.
        let (above, below) = self.hall_set_bounds[layer];
        let in_parent = parent.value_some_path.contains(bit);
        let in_child = child.value_some_path.contains(bit);
        too_few_values_on_a_side(parent, child, above, below, in_parent, in_child)
            || parent.value_some_path.size_union(&child.value_some_path)
                + usize::from(!(in_parent || in_child))
                <= above + below
    }

    fn update(&self, property: &mut AllDifferentProperty, parent: &AllDifferentProperty, bit: u32) {
        property
            .value_some_path
            .union_with_and_bit(&parent.value_some_path, bit as usize);
        property
            .value_all_path
            .intersect_with_and_bit(&parent.value_all_path, bit as usize);
    }

    fn merge(&self, property: &mut AllDifferentProperty, other: &AllDifferentProperty) {
        property.value_some_path.union(&other.value_some_path);
        property.value_all_path.intersect(&other.value_all_path);
    }

    fn push_order_key(&self, property: &AllDifferentProperty, out: &mut Vec<f64>) {
        out.extend(property.order_key_parts());
    }

    /// `A == S`: every path takes the same set of values (see the module documentation).
    fn is_single_state(&self, property: &AllDifferentProperty, _layer: usize) -> bool {
        property.value_all_path == property.value_some_path
    }
}

impl Property for AllDifferentProperty {}

/// The one-sided inequalities of rule 2 (see the module documentation):
/// $|S_p \cup \{v\}| \le u$ or $|S_c \cup \{v\}| \le d$, with `above` $= u$, `below` $= d$, and
/// `in_parent`, `in_child` telling whether $v$ is already in $S_p$, in $S_c$.
#[inline]
fn too_few_values_on_a_side(
    parent: &AllDifferentProperty,
    child: &AllDifferentProperty,
    above: usize,
    below: usize,
    in_parent: bool,
    in_child: bool,
) -> bool {
    parent.value_some_path.size() + usize::from(!in_parent) <= above
        || child.value_some_path.size() + usize::from(!in_child) <= below
}

#[cfg(test)]
mod test_all_diff {
    use super::AllDifferentProperty;
    use crate::constraints::*;
    use crate::constraints::{AllDifferent, Constraint, ConstraintShapeKey};
    use crate::mdd::compiler::test_mdd::*;
    use crate::modelling::*;
    use rustc_hash::FxHasher;
    use std::hash::Hasher;

    // ----------------------------------------------------------------------------------------
    // Helpers
    // ----------------------------------------------------------------------------------------

    #[test]
    fn the_covering_rule_asks_for_enough_values_on_some_path() {
        // Three jobs: value 1 is placed at the first layer, value 2 at the last one, and the edge
        // under test is at the middle layer.
        let domains = vec![vec![0, 1, 2]; 3];
        let constraint = ad(&domains);
        let mut parent = constraint.identity();
        constraint.fold(&mut parent, &constraint.empty(), 1, true);
        let mut child = constraint.identity();
        constraint.fold_backward(&mut child, &constraint.empty(), 2, true);
        let invalid = |value: isize, must_cover: usize| {
            constraint.is_assignment_invalid_covering(
                &parent,
                &child,
                1,
                constraint.symbol(value),
                must_cover,
            )
        };
        // Without a coverage requirement, it is the test of the constraint itself.
        for value in 0..3 {
            let plain =
                constraint.is_assignment_invalid(&parent, &child, 1, constraint.symbol(value));
            assert_eq!(invalid(value, 0), plain, "value {value}");
        }
        // Value 0 is new: the values on some path are 1, 0 and 2, so three are covered.
        assert!(!invalid(0, 3));
        assert!(invalid(0, 4));
        // Value 1 is already placed above: invalid whatever is asked.
        assert!(invalid(1, 0));
        assert!(invalid(1, 3));
        // The property of a path reads the bit of a value, and a value with no bit is on no path.
        assert!(parent.is_some_bit(constraint.bit_of(1)));
        assert!(!parent.is_some_bit(constraint.bit_of(0)));
        assert_eq!(constraint.bit_of(7), None);
        assert!(!parent.is_some_bit(None));
    }

    /// One variable per domain, and an AllDifferent over the variables listed in `scope`.
    fn scoped(domains: &[Vec<isize>], scope: &[usize]) -> (Problem, Vec<VariableIndex>) {
        let mut problem = Problem::default();
        let vars: Vec<VariableIndex> = domains
            .iter()
            .map(|d| problem.add_variable(d.clone()))
            .collect();
        all_different(&mut problem, scope.iter().map(|&i| vars[i]).collect());
        (problem, vars)
    }

    /// One variable per domain, all in the scope.
    fn full(domains: &[Vec<isize>]) -> (Problem, Vec<VariableIndex>) {
        scoped(domains, &(0..domains.len()).collect::<Vec<_>>())
    }

    /// The constraint over variables `0..domains.len()` with the identity ordering already set.
    fn ad(domains: &[Vec<isize>]) -> AllDifferent {
        let (problem, vars) = full(domains);
        let mut ad = AllDifferent::new(vars.clone(), &problem);
        ad.update_variable_ordering(&vars);
        ad
    }

    /// The expected solutions, written independently of `AllDifferent`: the cartesian product of
    /// the domains, keeping the tuples whose entries at the `scope` positions are pairwise
    /// different (compared two by two, not through a set).
    fn expected(domains: &[Vec<isize>], scope: &[usize]) -> Vec<Vec<isize>> {
        expected_all(domains, &[scope])
    }

    /// Same as `expected`, for several AllDifferent constraints at once.
    fn expected_all(domains: &[Vec<isize>], scopes: &[&[usize]]) -> Vec<Vec<isize>> {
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
            scopes.iter().all(|scope| {
                (0..scope.len()).all(|i| (i + 1..scope.len()).all(|j| t[scope[i]] != t[scope[j]]))
            })
        });
        tuples.sort();
        tuples
    }

    /// The property of a single path that assigns `values` in this order, built the way the
    /// compiler builds it: one in-scope `update` per edge.
    fn path_property(ad: &AllDifferent, values: &[isize]) -> AllDifferentProperty {
        let mut property = ad.empty_property();
        for &value in values {
            let mut next = ad.identity_property();
            ad.fold(&mut next, &property, value, true);
            property = next;
        }
        property
    }

    /// Merge of several properties, starting from the first.
    fn merged(
        constraint: &AllDifferent,
        properties: &[AllDifferentProperty],
    ) -> AllDifferentProperty {
        let mut result = properties[0].clone();
        for other in &properties[1..] {
            constraint.merge(&mut result, other);
        }
        result
    }

    /// The values (not the bits) of $A$ and of $S$, sorted.
    fn sets_of(
        constraint: &AllDifferent,
        property: &AllDifferentProperty,
    ) -> (Vec<isize>, Vec<isize>) {
        let mut all: Vec<isize> = vec![];
        let mut some: Vec<isize> = vec![];
        for (&value, &bit) in constraint.val_to_bit.iter() {
            if property.value_all_path.contains(bit) {
                all.push(value);
            }
            if property.value_some_path.contains(bit) {
                some.push(value);
            }
        }
        all.sort();
        some.sort();
        (all, some)
    }

    fn hash_of(property: &AllDifferentProperty) -> u64 {
        use std::hash::Hash as _;
        let mut hasher = FxHasher::default();
        property.hash(&mut hasher);
        hasher.finish()
    }

    /// The order key of a property, collected into a vector so the tests can compare it.
    fn order_key(constraint: &AllDifferent, property: &AllDifferentProperty) -> Vec<f64> {
        let mut key = Vec::new();
        constraint.push_order_key(property, &mut key);
        key
    }

    fn dom(n: isize) -> Vec<isize> {
        (0..n).collect()
    }

    // ----------------------------------------------------------------------------------------
    // is_satisfied: the specification, with no MDD involved
    // ----------------------------------------------------------------------------------------

    #[test]
    fn is_satisfied_agrees_with_the_pairwise_definition() {
        // Every assignment over a domain with a negative and a non-contiguous value.
        let values = [-1, 0, 5];
        let ad = ad(&[values.to_vec(), values.to_vec(), values.to_vec()]);
        for a in values {
            for b in values {
                for c in values {
                    let want = a != b && a != c && b != c;
                    assert_eq!(ad.is_satisfied(&[a, b, c]), want, "{:?}", [a, b, c]);
                }
            }
        }
    }

    #[test]
    fn is_satisfied_on_hand_written_cases() {
        let ad = ad(&[dom(3), dom(3), dom(3)]);
        assert!(ad.is_satisfied(&[0, 1, 2]));
        assert!(ad.is_satisfied(&[2, 0, 1]));
        assert!(!ad.is_satisfied(&[0, 1, 0]));
        assert!(!ad.is_satisfied(&[1, 1, 2]));
        assert!(!ad.is_satisfied(&[2, 2, 2]));
    }

    #[test]
    fn is_satisfied_ignores_out_of_scope_variables() {
        // Only variables 0 and 2 are in scope; variable 1 can repeat any value.
        let (problem, vars) = scoped(&[dom(2), dom(2), dom(2)], &[0, 2]);
        let ad = AllDifferent::new(vec![vars[0], vars[2]], &problem);
        assert!(ad.is_satisfied(&[0, 0, 1]));
        assert!(ad.is_satisfied(&[1, 1, 0]));
        assert!(!ad.is_satisfied(&[1, 0, 1]));
    }

    #[test]
    fn empty_and_single_scopes_are_always_satisfied() {
        let problem = Problem::default();
        assert!(AllDifferent::new(vec![], &problem).is_satisfied(&[]));
        let ad = ad(&[dom(3)]);
        assert!(ad.is_satisfied(&[0]));
        assert!(ad.is_satisfied(&[2]));
    }

    #[test]
    fn a_repeated_variable_is_never_satisfied() {
        let mut problem = Problem::default();
        let x = problem.add_variable(dom(3));
        let y = problem.add_variable(dom(3));
        let ad = AllDifferent::new(vec![x, y, x], &problem);
        for a in 0..3 {
            for b in 0..3 {
                assert!(!ad.is_satisfied(&[a, b]));
            }
        }
    }

    #[test]
    #[should_panic]
    fn is_satisfied_panics_on_an_assignment_that_is_too_short() {
        ad(&[dom(2), dom(2), dom(2)]).is_satisfied(&[0, 1]);
    }

    // ----------------------------------------------------------------------------------------
    // Scope and ordering
    // ----------------------------------------------------------------------------------------

    #[test]
    fn scope_name_and_structural_key() {
        let (problem, vars) = full(&[dom(2), dom(2), dom(2)]);
        let ad = AllDifferent::new(vars.clone(), &problem);
        assert_eq!(ad.scope().to_vec(), vars);
        assert_eq!(ad.name(), "AllDifferent");
        assert_eq!(
            ad.structural_key(&problem),
            ConstraintShapeKey::AllDifferent { arity: 3 }
        );
    }

    #[test]
    fn layers_in_scope_follow_the_variable_ordering() {
        let (problem, vars) = scoped(&[dom(2), dom(2), dom(2), dom(2)], &[0, 2, 3]);
        let mut ad = AllDifferent::new(vec![vars[0], vars[2], vars[3]], &problem);
        // Layer order: v3, v1, v0, v2.
        ad.update_variable_ordering(&[vars[3], vars[1], vars[0], vars[2]]);
        assert!(ad.is_layer_in_scope(0));
        assert!(!ad.is_layer_in_scope(1));
        assert!(ad.is_layer_in_scope(2));
        assert!(ad.is_layer_in_scope(3));
    }

    #[test]
    fn hall_set_bounds_count_scope_variables_above_and_below() {
        let (problem, vars) = scoped(&[dom(2), dom(2), dom(2), dom(2)], &[0, 2, 3]);
        let mut ad = AllDifferent::new(vec![vars[0], vars[2], vars[3]], &problem);
        ad.update_variable_ordering(&[vars[3], vars[1], vars[0], vars[2]]);
        // Scope layers are 0, 2 and 3.
        assert_eq!(ad.hall_set_bounds[0], (0, 2));
        assert_eq!(ad.hall_set_bounds[2], (1, 1));
        assert_eq!(ad.hall_set_bounds[3], (2, 0));
    }

    #[test]
    fn layers_beyond_the_first_word_are_tracked() {
        // 130 variables, the scope is at layers 0, 63, 64, 65 and 129: it crosses the 64 and the
        // 128 bit boundaries of the layer bitset.
        let mut problem = Problem::default();
        let vars = problem.add_variables(130, dom(2));
        let scope_layers = [0usize, 63, 64, 65, 129];
        let scope: Vec<VariableIndex> = scope_layers.iter().map(|&l| vars[l]).collect();
        let mut ad = AllDifferent::new(scope, &problem);
        ad.update_variable_ordering(&vars);
        for layer in 0..130 {
            assert_eq!(
                ad.is_layer_in_scope(layer),
                scope_layers.contains(&layer),
                "layer {layer}"
            );
        }
        assert_eq!(ad.hall_set_bounds[64], (2, 2));
        assert_eq!(ad.hall_set_bounds[129], (4, 0));
    }

    #[test]
    fn a_new_ordering_replaces_the_previous_one() {
        let (problem, vars) = scoped(&[dom(2), dom(2), dom(2)], &[0, 1]);
        let mut ad = AllDifferent::new(vec![vars[0], vars[1]], &problem);
        ad.update_variable_ordering(&[vars[0], vars[1], vars[2]]);
        assert!(ad.is_layer_in_scope(0) && ad.is_layer_in_scope(1) && !ad.is_layer_in_scope(2));
        ad.update_variable_ordering(&[vars[2], vars[0], vars[1]]);
        assert!(!ad.is_layer_in_scope(0) && ad.is_layer_in_scope(1) && ad.is_layer_in_scope(2));
        assert_eq!(ad.hall_set_bounds[1], (0, 1));
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic]
    fn is_layer_in_scope_panics_before_the_ordering_is_set() {
        let (problem, vars) = full(&[dom(2), dom(2)]);
        AllDifferent::new(vars, &problem).is_layer_in_scope(0);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic]
    fn update_variable_ordering_panics_when_a_scope_variable_is_missing() {
        let (problem, vars) = full(&[dom(2), dom(2)]);
        let mut ad = AllDifferent::new(vars.clone(), &problem);
        // `vars[1]` does not appear in the order.
        ad.update_variable_ordering(&[vars[0]]);
    }

    // ----------------------------------------------------------------------------------------
    // The property: the state carried by each MDD node, tested without any MDD
    // ----------------------------------------------------------------------------------------

    #[test]
    fn empty_property_has_both_sets_empty() {
        let ad = ad(&[dom(3), dom(3)]);
        let empty = ad.empty_property();
        assert_eq!(sets_of(&ad, &empty), (vec![], vec![]));
        assert_eq!(order_key(&ad, &empty), vec![0.0, 0.0]);
        assert_eq!(empty, ad.empty_property());
    }

    #[test]
    fn identity_property_is_not_the_empty_property() {
        // A is full in the identity, so that the first intersection keeps the other operand.
        let ad = ad(&[dom(3), dom(3)]);
        assert_ne!(ad.identity_property(), ad.empty_property());
        assert_eq!(sets_of(&ad, &ad.identity_property()).1, Vec::<isize>::new());
        assert_eq!(sets_of(&ad, &ad.identity_property()).0, vec![0, 1, 2]);
    }

    #[test]
    fn update_in_scope_from_the_empty_property_gives_the_value() {
        let ad = ad(&[dom(3), dom(3)]);
        let property = path_property(&ad, &[1]);
        assert_eq!(sets_of(&ad, &property), (vec![1], vec![1]));
    }

    #[test]
    fn a_path_accumulates_its_values() {
        let ad = ad(&[dom(4), dom(4), dom(4)]);
        let property = path_property(&ad, &[2, 0, 3]);
        assert_eq!(sets_of(&ad, &property), (vec![0, 2, 3], vec![0, 2, 3]));
        assert_eq!(order_key(&ad, &property), vec![3.0, 3.0]);
    }

    #[test]
    fn update_out_of_scope_copies_the_parent() {
        let ad = ad(&[dom(4), dom(4)]);
        let parent = path_property(&ad, &[1, 3]);
        let mut child = ad.identity_property();
        // The value 99 is not in any domain: it must not even be looked up.
        ad.fold(&mut child, &parent, 99, false);
        assert_eq!(child, parent);
    }

    #[test]
    fn folding_two_parents_intersects_a_and_unions_s() {
        let ad = ad(&[dom(4), dom(4), dom(4)]);
        let left = path_property(&ad, &[0, 1]);
        let right = path_property(&ad, &[0, 2]);
        let mut node = ad.identity_property();
        ad.fold(&mut node, &left, 3, true);
        ad.fold(&mut node, &right, 3, true);
        // 0 and 3 are on both paths; 1 and 2 on one of them each.
        assert_eq!(sets_of(&ad, &node), (vec![0, 3], vec![0, 1, 2, 3]));
    }

    #[test]
    fn folding_does_not_depend_on_the_order_of_the_parents() {
        let ad = ad(&[dom(4), dom(4), dom(4)]);
        let left = path_property(&ad, &[0, 1]);
        let right = path_property(&ad, &[2]);
        let mut ab = ad.identity_property();
        ad.fold(&mut ab, &left, 3, true);
        ad.fold(&mut ab, &right, 3, true);
        let mut ba = ad.identity_property();
        ad.fold(&mut ba, &right, 3, true);
        ad.fold(&mut ba, &left, 3, true);
        assert_eq!(ab, ba);
    }

    #[test]
    fn merge_intersects_a_and_unions_s() {
        let ad = ad(&[dom(5), dom(5)]);
        let a = path_property(&ad, &[0, 1]);
        let b = path_property(&ad, &[1, 4]);
        let m = merged(&ad, &[a, b]);
        assert_eq!(sets_of(&ad, &m), (vec![1], vec![0, 1, 4]));
        assert_eq!(order_key(&ad, &m), vec![1.0, 3.0]);
    }

    #[test]
    fn merge_is_idempotent_commutative_and_has_the_identity_as_neutral() {
        let ad = ad(&[dom(5), dom(5)]);
        let a = path_property(&ad, &[0, 1]);
        let b = path_property(&ad, &[1, 4]);

        let mut twice = a.clone();
        ad.merge(&mut twice, &a);
        assert_eq!(twice, a);

        let mut ab = a.clone();
        ad.merge(&mut ab, &b);
        let mut ba = b.clone();
        ad.merge(&mut ba, &a);
        assert_eq!(ab, ba);

        let mut with_identity = a.clone();
        ad.merge(&mut with_identity, &ad.identity_property());
        assert_eq!(with_identity, a);
    }

    #[test]
    fn eq_and_hash_compare_both_sets() {
        let ad = ad(&[dom(3), dom(3)]);
        let p01 = path_property(&ad, &[0, 1]);
        let p10 = path_property(&ad, &[1, 0]);
        // Same set of values in a different order: the same property, the same hash.
        assert_eq!(p01, p10);
        assert_eq!(hash_of(&p01), hash_of(&p10));

        // Same S = {0, 1}, different A.
        let a0 = merged(
            &ad,
            &[path_property(&ad, &[0]), path_property(&ad, &[0, 1])],
        );
        let a1 = merged(
            &ad,
            &[path_property(&ad, &[1]), path_property(&ad, &[0, 1])],
        );
        assert_eq!(sets_of(&ad, &a0).1, sets_of(&ad, &a1).1);
        assert_ne!(a0, a1);
        assert_ne!(hash_of(&a0), hash_of(&a1));

        // Same A = {}, different S.
        let s01 = merged(&ad, &[path_property(&ad, &[0]), path_property(&ad, &[1])]);
        let s02 = merged(&ad, &[path_property(&ad, &[0]), path_property(&ad, &[2])]);
        assert_eq!(sets_of(&ad, &s01).0, sets_of(&ad, &s02).0);
        assert_ne!(s01, s02);
        assert_ne!(hash_of(&s01), hash_of(&s02));
    }

    #[test]
    fn a_domain_wider_than_one_word_works() {
        // 70 values need more than the 64 bits of the inline bitset.
        let ad = ad(&[dom(70), dom(70)]);
        let low_high = path_property(&ad, &[3, 69]);
        assert_eq!(sets_of(&ad, &low_high), (vec![3, 69], vec![3, 69]));
        let other = path_property(&ad, &[3, 64]);
        let m = merged(&ad, &[low_high, other]);
        assert_eq!(sets_of(&ad, &m), (vec![3], vec![3, 64, 69]));
        assert_eq!(order_key(&ad, &m), vec![1.0, 3.0]);
    }

    // ----------------------------------------------------------------------------------------
    // is_assignment_invalid called directly on properties
    // ----------------------------------------------------------------------------------------

    /// Three variables over 0..4, ordered 0, 1, 2. The probed layer is 1 (one variable above,
    /// one below).
    fn probe() -> AllDifferent {
        ad(&[dom(4), dom(4), dom(4)])
    }

    /// Five variables over 0..5, ordered 0..4. The probed layer is 2 (two variables above, two
    /// below), so the whole scope needs 5 values and the others 4.
    fn wide_probe() -> AllDifferent {
        ad(&[dom(5), dom(5), dom(5), dom(5), dom(5)])
    }

    /// The property of a node reached by each of `paths` (merged), with nothing on every path
    /// unless all of them share it.
    fn paths(constraint: &AllDifferent, paths: &[&[isize]]) -> AllDifferentProperty {
        let properties: Vec<AllDifferentProperty> = paths
            .iter()
            .map(|path| path_property(constraint, path))
            .collect();
        merged(constraint, &properties)
    }

    /// The values of `0..domain` that `constraint` accepts at `layer` between the two properties.
    fn accepted_values(
        constraint: &AllDifferent,
        parent: &AllDifferentProperty,
        child: &AllDifferentProperty,
        layer: usize,
        domain: isize,
    ) -> Vec<isize> {
        (0..domain)
            .filter(|&value| {
                !constraint.is_assignment_invalid(parent, child, layer, constraint.symbol(value))
            })
            .collect()
    }

    #[test]
    fn a_value_on_every_path_above_is_invalid() {
        let ad = probe();
        let parent = path_property(&ad, &[2]);
        // Below: any one value.
        let child = paths(&ad, &[&[0], &[1], &[2], &[3]]);
        assert_eq!(accepted_values(&ad, &parent, &child, 1, 4), vec![0, 1, 3]);
    }

    #[test]
    fn a_value_on_every_path_below_is_invalid() {
        let ad = probe();
        let parent = paths(&ad, &[&[0], &[1], &[2], &[3]]);
        let child = path_property(&ad, &[1]);
        assert_eq!(accepted_values(&ad, &parent, &child, 1, 4), vec![0, 2, 3]);
    }

    #[test]
    fn a_value_on_some_paths_only_is_valid_when_there_are_values_enough() {
        let ad = probe();
        // A = {}, S = {0, 1} above and below: two values for one variable on each side, three
        // with the edge for the three variables.
        let parent = paths(&ad, &[&[0], &[1]]);
        let child = paths(&ad, &[&[1], &[2]]);
        assert_eq!(
            accepted_values(&ad, &parent, &child, 1, 4),
            vec![0, 1, 2, 3]
        );
    }

    #[test]
    fn the_values_above_that_fill_their_variables_are_invalid() {
        // Two variables above have used 0 and 1 between them, on paths that do not all take
        // both (a merge kept [1, 1]): A = {1}, S = {0, 1}. Below, any values: the whole scope
        // has enough of them, and only the side above shows that 0 is used up.
        let ad = ad(&[dom(4), dom(4), dom(4), dom(4)]);
        let parent = paths(&ad, &[&[0, 1], &[1, 1]]);
        assert_eq!(sets_of(&ad, &parent), (vec![1], vec![0, 1]));
        let child = paths(&ad, &[&[0], &[1], &[2], &[3]]);
        assert_eq!(accepted_values(&ad, &parent, &child, 2, 4), vec![2, 3]);
    }

    #[test]
    fn the_values_below_that_fill_their_variables_are_invalid() {
        // The mirror image: one variable above (any value), two below that use 2 and 3.
        let ad = ad(&[dom(4), dom(4), dom(4), dom(4)]);
        let parent = paths(&ad, &[&[0], &[1], &[2], &[3]]);
        let child = paths(&ad, &[&[2, 3], &[3, 3]]);
        assert_eq!(accepted_values(&ad, &parent, &child, 1, 4), vec![0, 1]);
    }

    #[test]
    fn a_side_with_fewer_values_than_variables_has_no_valid_edge() {
        // Two variables above, and only the value 0 on the paths above (a merge kept [0, 0]).
        let ad = ad(&[dom(4), dom(4), dom(4), dom(4)]);
        let parent = paths(&ad, &[&[0, 0]]);
        let child = paths(&ad, &[&[0], &[1], &[2], &[3]]);
        assert_eq!(
            accepted_values(&ad, &parent, &child, 2, 4),
            Vec::<isize>::new()
        );
    }

    #[test]
    fn the_hall_set_of_the_other_variables_adds_up_the_parent_and_the_child() {
        // Neither side is full on its own (three values for two variables), but together they
        // have 4 values for the 4 other variables: those values are used up, 4 is free.
        let ad = wide_probe();
        let parent = paths(&ad, &[&[0, 1], &[1, 2], &[2, 0]]);
        let child = paths(&ad, &[&[2, 3], &[3, 0], &[0, 2]]);
        assert_eq!(sets_of(&ad, &parent), (vec![], vec![0, 1, 2]));
        assert_eq!(sets_of(&ad, &child), (vec![], vec![0, 2, 3]));
        assert_eq!(accepted_values(&ad, &parent, &child, 2, 5), vec![4]);
    }

    #[test]
    fn the_whole_scope_counts_a_value_shared_by_both_sides_once() {
        // The same three values on both sides: 3 for the 4 other variables, or 4 with the edge
        // for the 5 of the scope. No edge is valid. Counted twice, they would have been enough.
        let ad = wide_probe();
        let side = paths(&ad, &[&[0, 1], &[1, 2], &[2, 0]]);
        assert_eq!(
            accepted_values(&ad, &side, &side, 2, 5),
            Vec::<isize>::new()
        );
    }

    #[test]
    fn values_enough_on_each_side_and_in_the_whole_scope_keep_every_edge() {
        let ad = wide_probe();
        let parent = paths(&ad, &[&[0, 1], &[1, 2], &[2, 0]]);
        let child = paths(&ad, &[&[3, 4], &[4, 0], &[0, 3]]);
        assert_eq!(
            accepted_values(&ad, &parent, &child, 2, 5),
            vec![0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn without_hall_sets_only_the_values_on_every_path_are_invalid() {
        // The case where the side above is full, and the one where it is too small: without
        // Hall sets, only A filters.
        let (problem, vars) = full(&[dom(4), dom(4), dom(4), dom(4)]);
        let mut ad = AllDifferent::new(vars.clone(), &problem).without_hall_sets();
        ad.update_variable_ordering(&vars);
        let child = paths(&ad, &[&[0], &[1], &[2], &[3]]);
        let full_above = paths(&ad, &[&[0, 1], &[1, 1]]);
        assert_eq!(
            accepted_values(&ad, &full_above, &child, 2, 4),
            vec![0, 2, 3]
        );
        let short_above = paths(&ad, &[&[0, 0]]);
        assert_eq!(
            accepted_values(&ad, &short_above, &child, 2, 4),
            vec![1, 2, 3]
        );
        assert!(ad.hall_set_bounds.iter().all(|&bounds| bounds == (0, 0)));
    }

    #[test]
    fn the_hall_condition_looks_at_either_side_not_both() {
        // Scope v0..v3 decided in that order; we probe v2 (two variables above, one below). The
        // value 1 is only in S of the parent, not in the child, and the capacity 3 is reached.
        let ad = ad(&[dom(3), dom(3), dom(3), dom(3)]);
        let td1 = path_property(&ad, &[0]);
        let mut td2 = ad.identity_property();
        ad.fold(&mut td2, &td1, 1, true); // constituent A: v1 = 1
        ad.fold(&mut td2, &td1, 2, true); // constituent B: v1 = 2
        let bu3 = path_property(&ad, &[2]); // v3 = 2
        assert_eq!(sets_of(&ad, &td2), (vec![0], vec![0, 1, 2]));
        assert!(ad.is_assignment_invalid(&td2, &bu3, 2, ad.symbol(1)));
    }

    #[test]
    fn a_repeated_variable_invalidates_every_edge() {
        let mut problem = Problem::default();
        let x = problem.add_variable(dom(3));
        let y = problem.add_variable(dom(3));
        let mut ad = AllDifferent::new(vec![x, y, x], &problem);
        ad.update_variable_ordering(&[x, y]);
        let empty = ad.empty_property();
        for value in 0..3 {
            assert!(ad.is_assignment_invalid(&empty, &empty, 0, ad.symbol(value)));
        }
    }

    // ----------------------------------------------------------------------------------------
    // Compiled MDDs against a brute-force oracle
    // ----------------------------------------------------------------------------------------

    #[test]
    fn exact_mdd_for_small_cases_and_every_ordering() {
        let cases: Vec<Vec<Vec<isize>>> = vec![
            vec![vec![0, 1], vec![0, 1]],
            vec![vec![0], vec![0, 1]],
            vec![vec![0, 1], vec![0, 1], vec![0, 1, 2]],
            vec![vec![0, 1, 2], vec![0, 1], vec![0, 1]],
            vec![vec![0, 1], vec![0, 1, 2], vec![0, 1]],
            vec![vec![-1, 4], vec![4, 7], vec![-1, 7]],
            vec![dom(3), dom(3), dom(3)],
        ];
        for domains in cases {
            let n = domains.len();
            let scope: Vec<usize> = (0..n).collect();
            for order in permutations(n) {
                let (problem, _) = full(&domains);
                let mdd = compile(problem, order.clone(), usize::MAX);
                assert_eq!(
                    accepted(&mdd),
                    expected(&domains, &scope),
                    "domains {domains:?} order {order:?}"
                );
            }
        }
    }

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
    fn the_hall_set_prunes_without_any_search() {
        // The two binary variables use up 0 and 1, so z = 2 on every solution. The initial MDD,
        // before any refinement, already shows it.
        for order in [vec![0, 1, 2], vec![2, 0, 1], vec![0, 2, 1]] {
            let (problem, _) = full(&[vec![0, 1], vec![0, 1], vec![0, 1, 2]]);
            let mdd = compile(problem, order.clone(), 1);
            for solution in accepted(&mdd) {
                assert_eq!(solution[2], 2, "order {order:?}");
            }
        }
    }

    #[test]
    fn a_full_prefix_of_the_scope_prunes_at_width_one() {
        // x0 and x1 take 0 and 1 between them, so x2 and x3 take 2 and 3. At width 1, below x2,
        // every value 0..4 is on some path, so the whole scope is not short of values: only the
        // two variables above x2 show that 0 and 1 are used up.
        let (problem, _) = full(&[dom(2), dom(2), dom(4), dom(4)]);
        let mdd = compile(problem, vec![0, 1, 2, 3], 1);
        let values_of_x2: std::collections::BTreeSet<isize> =
            accepted(&mdd).iter().map(|path| path[2]).collect();
        assert_eq!(values_of_x2, [2, 3].into_iter().collect());
    }

    #[test]
    fn overlapping_scopes_lose_no_solution_and_compile_exactly() {
        // Random problems with two or three AllDifferent over overlapping scopes and holes in
        // the domains: every relaxed diagram keeps every solution, the exact one has exactly the
        // solutions.
        let mut rng = Lcg(2027);
        for _ in 0..150 {
            let n = 3 + rng.below(3) as usize;
            let domains: Vec<Vec<isize>> = (0..n)
                .map(|_| {
                    let mut d: Vec<isize> = (0..5).filter(|_| rng.below(3) != 0).collect();
                    if d.is_empty() {
                        d.push(rng.below(5) as isize);
                    }
                    d
                })
                .collect();
            let mut scopes: Vec<Vec<usize>> = vec![];
            for _ in 0..2 + rng.below(2) {
                let scope: Vec<usize> = (0..n).filter(|_| rng.below(3) != 0).collect();
                if scope.len() >= 2 {
                    scopes.push(scope);
                }
            }
            // Every variable in some scope, so that every one has a layer.
            if scopes.is_empty() {
                scopes.push((0..n).collect());
            }
            for variable in 0..n {
                if !scopes.iter().any(|scope| scope.contains(&variable)) {
                    let k = rng.below(scopes.len() as u64) as usize;
                    scopes[k].push(variable);
                }
            }
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                order.swap(i, rng.below(i as u64 + 1) as usize);
            }
            let scope_refs: Vec<&[usize]> = scopes.iter().map(|s| s.as_slice()).collect();
            let want = expected_all(&domains, &scope_refs);
            let build = || {
                let mut problem = Problem::default();
                let vars: Vec<VariableIndex> = domains
                    .iter()
                    .map(|d| problem.add_variable(d.clone()))
                    .collect();
                for scope in &scopes {
                    all_different(&mut problem, scope.iter().map(|&i| vars[i]).collect());
                }
                problem
            };
            for width in [1usize, 2, 3] {
                let got = accepted(&compile(build(), order.clone(), width));
                for solution in &want {
                    assert!(
                        got.contains(solution),
                        "lost {solution:?}: {domains:?} {scopes:?} order {order:?} width {width}"
                    );
                }
            }
            let exact = compile(build(), order.clone(), usize::MAX);
            assert_eq!(
                accepted(&exact),
                want,
                "{domains:?} {scopes:?} order {order:?}"
            );
        }
    }

    /// Two AllDifferent constraints, over `first` and `second`, on one variable per domain.
    fn two_scopes(domains: &[Vec<isize>], first: &[usize], second: &[usize]) -> Problem {
        let (mut problem, vars) = scoped(domains, first);
        all_different(&mut problem, second.iter().map(|&i| vars[i]).collect());
        problem
    }

    #[test]
    fn a_constraint_ignores_the_layers_of_the_other_one() {
        // Variable 1 is not in the first scope: its layer is out of scope for that constraint.
        let domains = [dom(2), dom(2), dom(2), dom(2)];
        let problem = two_scopes(&domains, &[0, 2], &[1, 3]);
        let mdd = compile(problem, vec![0, 1, 2, 3], usize::MAX);
        assert_eq!(accepted(&mdd), expected_all(&domains, &[&[0, 2], &[1, 3]]));
        assert_eq!(accepted(&mdd).len(), 4);
    }

    #[test]
    fn a_scope_spread_over_the_order_is_exact() {
        let domains = [dom(3), dom(2), dom(3), dom(2), dom(3)];
        for order in [
            vec![0, 1, 2, 3, 4],
            vec![3, 4, 1, 2, 0],
            vec![1, 3, 2, 0, 4],
        ] {
            let problem = two_scopes(&domains, &[0, 2, 4], &[1, 3]);
            let mdd = compile(problem, order.clone(), usize::MAX);
            assert_eq!(
                accepted(&mdd),
                expected_all(&domains, &[&[0, 2, 4], &[1, 3]]),
                "order {order:?}"
            );
        }
    }

    #[test]
    fn too_few_values_is_unsat() {
        let (problem, _) = full(&[dom(2), dom(2), dom(2)]);
        let mdd = compile(problem, vec![0, 1, 2], usize::MAX);
        assert!(mdd.is_unsat());
        assert_eq!(mdd.get_solution(), None);
    }

    #[test]
    fn forced_values_propagate_through_the_whole_scope() {
        // Three variables fixed to 0, 1 and 2 leave only 3 for the last one.
        let (mut problem, vars) = full(&[dom(4), dom(4), dom(4), dom(4)]);
        equal(&mut problem, vars[1], 2);
        equal(&mut problem, vars[2], 0);
        let mdd = compile(problem, vec![0, 1, 2, 3], usize::MAX);
        assert_eq!(accepted(&mdd), vec![vec![1, 2, 0, 3], vec![3, 2, 0, 1]]);
    }

    #[test]
    fn a_single_variable_keeps_its_whole_domain() {
        let (problem, _) = full(&[dom(3)]);
        let mdd = compile(problem, vec![0], usize::MAX);
        assert_eq!(accepted(&mdd), vec![vec![0], vec![1], vec![2]]);
    }

    #[test]
    fn a_repeated_variable_makes_the_problem_unsat() {
        let mut problem = Problem::default();
        let x = problem.add_variable(dom(2));
        let y = problem.add_variable(dom(3));
        all_different(&mut problem, vec![x, x, y]);
        let mdd = compile(problem, vec![0, 1], usize::MAX);
        assert!(mdd.is_unsat());
    }

    #[test]
    fn a_wide_domain_is_exact() {
        // 70 values in the joint domain: the bitsets use two words.
        let domains = [vec![0, 64, 69], vec![64, 69], vec![0, 64, 69]];
        let (problem, _) = full(&domains);
        let mdd = compile(problem, vec![0, 1, 2], usize::MAX);
        assert_eq!(accepted(&mdd), expected(&domains, &[0, 1, 2]));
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

    #[test]
    fn relaxed_mdds_never_lose_a_solution() {
        // For random instances and several width budgets, every solution of the oracle must be
        // accepted: a relaxation may accept more, never less.
        let mut rng = Lcg(12345);
        for _ in 0..200 {
            let n = 2 + rng.below(4) as usize;
            let domains: Vec<Vec<isize>> = (0..n)
                .map(|_| {
                    let mut d: Vec<isize> = (0..5).filter(|_| rng.below(2) == 1).collect();
                    if d.is_empty() {
                        d.push(rng.below(5) as isize);
                    }
                    d
                })
                .collect();
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                order.swap(i, rng.below(i as u64 + 1) as usize);
            }
            let scope: Vec<usize> = (0..n).collect();
            let want = expected(&domains, &scope);
            for width in [1usize, 2, 3, usize::MAX] {
                let (problem, _) = full(&domains);
                let mdd = compile(problem, order.clone(), width);
                let got = accepted(&mdd);
                for solution in &want {
                    assert!(
                        got.contains(solution),
                        "lost {solution:?}: domains {domains:?} order {order:?} width {width}"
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
        let (mut problem, vars) = full(&[dom(3), dom(3)]);
        problem[vars[0]].set_domain(vec![1]);
        let mdd = compile(problem, vec![0, 1], usize::MAX);
        assert_eq!(accepted(&mdd), vec![vec![1, 0], vec![1, 2]]);
    }

    #[test]
    fn domains_of_a_whole_number_of_words_count_every_solution() {
        use num_bigint::BigUint;
        for size in [63u32, 64, 65, 128] {
            let (problem, _) = full(&[dom(size as isize), dom(size as isize)]);
            let mdd = compile(problem, vec![0, 1], usize::MAX);
            let expected = BigUint::from(size) * BigUint::from(size - 1);
            assert_eq!(mdd.count_solutions(), expected, "domain size {size}");
        }
    }

    #[test]
    #[should_panic]
    fn a_value_added_after_construction_panics() {
        // Documented limitation: the value 9 has no bit.
        let (mut problem, vars) = full(&[dom(2), dom(2)]);
        problem[vars[0]].set_domain(vec![0, 1, 9]);
        let mdd = compile(problem, vec![0, 1], usize::MAX);
        drop(mdd);
    }

    #[test]
    fn a_property_is_a_single_state_when_every_path_takes_the_same_values() {
        let ad = ad(&[dom(4), dom(4), dom(4)]);
        assert!(ad.is_single_state(&ad.empty_property(), 0));
        assert!(ad.is_single_state(&path_property(&ad, &[1, 2]), 0));
        // The same values in another order are the same state.
        let same_values = merged(
            &ad,
            &[path_property(&ad, &[1, 2]), path_property(&ad, &[2, 1])],
        );
        assert!(ad.is_single_state(&same_values, 0));
        // A value taken on some paths only: $A \neq S$.
        let mixed = merged(
            &ad,
            &[path_property(&ad, &[1, 2]), path_property(&ad, &[1, 3])],
        );
        assert!(!ad.is_single_state(&mixed, 0));
    }
}
