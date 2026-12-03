//! Tests of the contract itself, run on every constraint. No MDD is
//! built: the properties are walked by hand, the way the compiler walks them, on a few tiny
//! instances. What is specific to one constraint is tested in its own module.
//!
//! The traits are typed, so the tests dispatch on a small enum that pairs each constraint of
//! the crate with its property. It is the test-side mirror of what the compiler does with its
//! `Kind` variants.

use super::*;
use deepsize::DeepSizeOf;
use rustc_hash::{FxHashSet, FxHasher};
use std::any::TypeId;
use std::hash::Hash;

// ----------------------------------------------------------------------------------------
// The test shim: one property type for all the constraints
// ----------------------------------------------------------------------------------------

/// A property of any constraint of the crate, for the tests that walk every constraint
/// through the same code.
#[derive(Clone, Debug)]
enum AnyProperty {
    AllDifferent(AllDifferentProperty),
    Among(AmongProperty),
    AtLeast(AtLeastProperty),
    Disjunctive(DisjunctiveProperty),
    Gcc(GccProperty),
    NotEquals(NotEqualsProperty),
    Regular(RegularProperty),
    Sum(SumProperty),
    Table(TableProperty),
}

/// Turns the concrete property of a constraint into an [`AnyProperty`].
trait IntoAnyProperty {
    fn into_any_property(self) -> AnyProperty;
}

macro_rules! into_any_property {
    ($($variant:ident => $ty:ty),* $(,)?) => {
        $(impl IntoAnyProperty for $ty {
            fn into_any_property(self) -> AnyProperty {
                AnyProperty::$variant(self)
            }
        })*
    };
}

into_any_property!(
    AllDifferent => AllDifferentProperty,
    Among => AmongProperty,
    AtLeast => AtLeastProperty,
    Disjunctive => DisjunctiveProperty,
    Gcc => GccProperty,
    NotEquals => NotEqualsProperty,
    Regular => RegularProperty,
    Sum => SumProperty,
    Table => TableProperty,
);

impl AnyProperty {
    fn new<P: Property + IntoAnyProperty>(property: P) -> Self {
        property.into_any_property()
    }
}

/// Runs `$body` with `$c` bound to the concrete constraint behind `$constraint` and `$p`
/// (and `$q`) to the concrete properties: the operations on properties are methods of their
/// constraint.
macro_rules! with_constraint {
    ($constraint:expr, $a:expr, |$c:ident, $p:ident| $body:expr) => {{
        let any = $constraint.as_any();
        match $a {
            AnyProperty::AllDifferent($p) => {
                let $c = any.downcast_ref::<AllDifferent>().unwrap();
                $body
            }
            AnyProperty::Among($p) => {
                let $c = any.downcast_ref::<Among>().unwrap();
                $body
            }
            AnyProperty::AtLeast($p) => {
                let $c = any.downcast_ref::<AtLeast>().unwrap();
                $body
            }
            AnyProperty::Disjunctive($p) => {
                let $c = any.downcast_ref::<Disjunctive>().unwrap();
                $body
            }
            AnyProperty::Gcc($p) => {
                let $c = any.downcast_ref::<Gcc>().unwrap();
                $body
            }
            AnyProperty::NotEquals($p) => {
                let $c = any.downcast_ref::<NotEquals>().unwrap();
                $body
            }
            AnyProperty::Regular($p) => {
                let $c = any.downcast_ref::<Regular>().unwrap();
                $body
            }
            AnyProperty::Sum($p) => {
                let $c = any.downcast_ref::<Sum>().unwrap();
                $body
            }
            AnyProperty::Table($p) => {
                let $c = any.downcast_ref::<Table>().unwrap();
                $body
            }
        }
    }};
    ($constraint:expr, $a:expr, $b:expr, |$c:ident, $p:ident, $q:ident| $body:expr) => {{
        let any = $constraint.as_any();
        match ($a, $b) {
            (AnyProperty::AllDifferent($p), AnyProperty::AllDifferent($q)) => {
                let $c = any.downcast_ref::<AllDifferent>().unwrap();
                $body
            }
            (AnyProperty::Among($p), AnyProperty::Among($q)) => {
                let $c = any.downcast_ref::<Among>().unwrap();
                $body
            }
            (AnyProperty::AtLeast($p), AnyProperty::AtLeast($q)) => {
                let $c = any.downcast_ref::<AtLeast>().unwrap();
                $body
            }
            (AnyProperty::Disjunctive($p), AnyProperty::Disjunctive($q)) => {
                let $c = any.downcast_ref::<Disjunctive>().unwrap();
                $body
            }
            (AnyProperty::Gcc($p), AnyProperty::Gcc($q)) => {
                let $c = any.downcast_ref::<Gcc>().unwrap();
                $body
            }
            (AnyProperty::NotEquals($p), AnyProperty::NotEquals($q)) => {
                let $c = any.downcast_ref::<NotEquals>().unwrap();
                $body
            }
            (AnyProperty::Regular($p), AnyProperty::Regular($q)) => {
                let $c = any.downcast_ref::<Regular>().unwrap();
                $body
            }
            (AnyProperty::Sum($p), AnyProperty::Sum($q)) => {
                let $c = any.downcast_ref::<Sum>().unwrap();
                $body
            }
            (AnyProperty::Table($p), AnyProperty::Table($q)) => {
                let $c = any.downcast_ref::<Table>().unwrap();
                $body
            }
            _ => unreachable!("properties of two different constraints"),
        }
    }};
}

/// Builds a property with the `Propagator` method of the same name on the concrete
/// constraint, wrapped into an [`AnyProperty`].
macro_rules! new_property {
    ($constraint:expr, $method:ident($($args:expr),*)) => {
        {
            let constraint: &dyn Constraint = $constraint;
            let constraint = constraint.as_any();
            if let Some(c) = constraint.downcast_ref::<AllDifferent>() {
                AnyProperty::new(Propagator::$method(c, $($args),*))
            } else if let Some(c) = constraint.downcast_ref::<Among>() {
                AnyProperty::new(Propagator::$method(c, $($args),*))
            } else if let Some(c) = constraint.downcast_ref::<AtLeast>() {
                AnyProperty::new(Propagator::$method(c, $($args),*))
            } else if let Some(c) = constraint.downcast_ref::<Disjunctive>() {
                AnyProperty::new(Propagator::$method(c, $($args),*))
            } else if let Some(c) = constraint.downcast_ref::<Gcc>() {
                AnyProperty::new(Propagator::$method(c, $($args),*))
            } else if let Some(c) = constraint.downcast_ref::<NotEquals>() {
                AnyProperty::new(Propagator::$method(c, $($args),*))
            } else if let Some(c) = constraint.downcast_ref::<Regular>() {
                AnyProperty::new(Propagator::$method(c, $($args),*))
            } else if let Some(c) = constraint.downcast_ref::<Sum>() {
                AnyProperty::new(Propagator::$method(c, $($args),*))
            } else if let Some(c) = constraint.downcast_ref::<Table>() {
                AnyProperty::new(Propagator::$method(c, $($args),*))
            } else {
                unreachable!("unknown constraint kind")
            }
        }
    };
}

/// Calls [`Propagator::is_assignment_invalid`] on the concrete constraint and properties.
macro_rules! invalid {
    ($constraint:expr, $parent:expr, $child:expr, $layer:expr, $assignment:expr) => {{
        let constraint: &dyn Constraint = $constraint;
        let constraint = constraint.as_any();
        let parent = $parent;
        let child = $child;
        if let Some(c) = constraint.downcast_ref::<AllDifferent>() {
            if let (AnyProperty::AllDifferent(p), AnyProperty::AllDifferent(ch)) = (parent, child) {
                Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
            } else {
                unreachable!("properties of two different constraints")
            }
        } else if let Some(c) = constraint.downcast_ref::<Among>() {
            if let (AnyProperty::Among(p), AnyProperty::Among(ch)) = (parent, child) {
                Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
            } else {
                unreachable!("properties of two different constraints")
            }
        } else if let Some(c) = constraint.downcast_ref::<AtLeast>() {
            if let (AnyProperty::AtLeast(p), AnyProperty::AtLeast(ch)) = (parent, child) {
                Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
            } else {
                unreachable!("properties of two different constraints")
            }
        } else if let Some(c) = constraint.downcast_ref::<Disjunctive>() {
            if let (AnyProperty::Disjunctive(p), AnyProperty::Disjunctive(ch)) = (parent, child) {
                Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
            } else {
                unreachable!("properties of two different constraints")
            }
        } else if let Some(c) = constraint.downcast_ref::<Gcc>() {
            if let (AnyProperty::Gcc(p), AnyProperty::Gcc(ch)) = (parent, child) {
                Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
            } else {
                unreachable!("properties of two different constraints")
            }
        } else if let Some(c) = constraint.downcast_ref::<NotEquals>() {
            if let (AnyProperty::NotEquals(p), AnyProperty::NotEquals(ch)) = (parent, child) {
                Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
            } else {
                unreachable!("properties of two different constraints")
            }
        } else if let Some(c) = constraint.downcast_ref::<Regular>() {
            if let (AnyProperty::Regular(p), AnyProperty::Regular(ch)) = (parent, child) {
                Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
            } else {
                unreachable!("properties of two different constraints")
            }
        } else if let Some(c) = constraint.downcast_ref::<Sum>() {
            if let (AnyProperty::Sum(p), AnyProperty::Sum(ch)) = (parent, child) {
                Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
            } else {
                unreachable!("properties of two different constraints")
            }
        } else if let Some(c) = constraint.downcast_ref::<Table>() {
            if let (AnyProperty::Table(p), AnyProperty::Table(ch)) = (parent, child) {
                Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
            } else {
                unreachable!("properties of two different constraints")
            }
        } else {
            unreachable!("unknown constraint kind")
        }
    }};
}

impl AnyProperty {
    /// The fold of one edge above the node (see `TestFolds::fold`).
    fn update(&mut self, c: &dyn Constraint, other: &Self, value: isize, in_scope: bool) {
        with_constraint!(c, self, other, |c, p, q| c.fold(p, q, value, in_scope));
    }

    /// The fold of one edge below the node (see `TestFolds::fold_backward`).
    fn update_backward(&mut self, c: &dyn Constraint, other: &Self, value: isize, in_scope: bool) {
        with_constraint!(c, self, other, |c, p, q| c
            .fold_backward(p, q, value, in_scope));
    }

    /// [`Propagator::merge`]
    fn merge(&mut self, c: &dyn Constraint, other: &Self) {
        with_constraint!(c, self, other, |c, p, q| c.merge(p, q));
    }

    /// [`Propagator::push_order_key`]
    fn order_key(&self, c: &dyn Constraint) -> Vec<f64> {
        let mut key = Vec::new();
        with_constraint!(c, self, |c, p| c.push_order_key(p, &mut key));
        key
    }

    /// [`Propagator::is_single_state`], for the top-down property of a node of `layer`.
    fn is_single_state(&self, c: &dyn Constraint, layer: usize) -> bool {
        with_constraint!(c, self, |c, p| c.is_single_state(p, layer))
    }

    /// The size of the concrete property, as `deep_size_of` reports it.
    fn deep_size(&self) -> usize {
        match self {
            AnyProperty::AllDifferent(p) => p.deep_size_of(),
            AnyProperty::Among(p) => p.deep_size_of(),
            AnyProperty::AtLeast(p) => p.deep_size_of(),
            AnyProperty::Disjunctive(p) => p.deep_size_of(),
            AnyProperty::Gcc(p) => p.deep_size_of(),
            AnyProperty::NotEquals(p) => p.deep_size_of(),
            AnyProperty::Regular(p) => p.deep_size_of(),
            AnyProperty::Sum(p) => p.deep_size_of(),
            AnyProperty::Table(p) => p.deep_size_of(),
        }
    }

    fn hash_of(&self) -> u64 {
        use std::hash::Hasher;
        let mut hasher = FxHasher::default();
        Hash::hash(self, &mut hasher);
        hasher.finish()
    }
}

impl PartialEq for AnyProperty {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::AllDifferent(a), Self::AllDifferent(b)) => a == b,
            (Self::Among(a), Self::Among(b)) => a == b,
            (Self::AtLeast(a), Self::AtLeast(b)) => a == b,
            (Self::Disjunctive(a), Self::Disjunctive(b)) => a == b,
            (Self::Gcc(a), Self::Gcc(b)) => a == b,
            (Self::NotEquals(a), Self::NotEquals(b)) => a == b,
            (Self::Regular(a), Self::Regular(b)) => a == b,
            (Self::Sum(a), Self::Sum(b)) => a == b,
            (Self::Table(a), Self::Table(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for AnyProperty {}

impl std::hash::Hash for AnyProperty {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            AnyProperty::AllDifferent(p) => p.hash(state),
            AnyProperty::Among(p) => p.hash(state),
            AnyProperty::AtLeast(p) => p.hash(state),
            AnyProperty::Disjunctive(p) => p.hash(state),
            AnyProperty::Gcc(p) => p.hash(state),
            AnyProperty::NotEquals(p) => p.hash(state),
            AnyProperty::Regular(p) => p.hash(state),
            AnyProperty::Sum(p) => p.hash(state),
            AnyProperty::Table(p) => p.hash(state),
        }
    }
}

// ----------------------------------------------------------------------------------------
// Instances
// ----------------------------------------------------------------------------------------

/// A constraint on variables `0..domains.len()`, branched in this order (the variable `i` is
/// at layer `i`), with its ordering already set.
struct Instance {
    name: &'static str,
    domains: Vec<Vec<isize>>,
    constraint: Box<dyn Constraint>,
    /// `TypeId` of the concrete constraint, which `as_any` must give back.
    type_id: TypeId,
    /// Number of variables in the scope.
    scope_len: usize,
    /// Whether an assignment that violates the constraint is always removed somewhere along
    /// its path when the properties are exact (those of a single path).
    complete: bool,
}

impl Instance {
    fn new<C: Constraint + 'static>(
        name: &'static str,
        domains: Vec<Vec<isize>>,
        scope: &[usize],
        make: impl FnOnce(Vec<VariableIndex>, &Problem) -> C,
        complete: bool,
    ) -> Self {
        let mut problem = Problem::default();
        let vars: Vec<VariableIndex> = domains
            .iter()
            .map(|d| problem.add_variable(d.clone()))
            .collect();
        let mut constraint = make(scope.iter().map(|&i| vars[i]).collect(), &problem);
        constraint.update_variable_ordering(&vars);
        Self {
            name,
            domains,
            constraint: Box::new(constraint),
            type_id: TypeId::of::<C>(),
            scope_len: scope.len(),
            complete,
        }
    }

    fn layers(&self) -> usize {
        self.domains.len()
    }
}

fn doms(n: usize, d: isize) -> Vec<Vec<isize>> {
    vec![(0..d).collect(); n]
}

fn set(values: &[isize]) -> FxHashSet<isize> {
    values.iter().copied().collect()
}

/// The automaton "a 1 is never followed by a 0" over {0, 1, 2}.
fn no_one_then_zero() -> Vec<Vec<Option<usize>>> {
    vec![
        vec![Some(1), Some(2), Some(3)],
        vec![Some(1), Some(2), Some(3)],
        vec![None, Some(2), Some(3)],
        vec![Some(1), Some(2), Some(3)],
    ]
}

/// `count` distinct tuples of `arity` values below `values`, drawn with a fixed seed.
fn table_tuples(arity: usize, values: usize, count: usize, seed: u64) -> Vec<Vec<isize>> {
    let mut rng = Lcg(seed);
    let mut tuples: Vec<Vec<isize>> = vec![];
    while tuples.len() < count {
        let tuple: Vec<isize> = (0..arity).map(|_| rng.below(values) as isize).collect();
        if !tuples.contains(&tuple) {
            tuples.push(tuple);
        }
    }
    tuples
}

/// One or two instances of each constraint, some with layers out of their scope.
fn instances() -> Vec<Instance> {
    let mut instances = vec![
        Instance::new(
            "AllDifferent",
            doms(4, 4),
            &[0, 1, 2, 3],
            AllDifferent::new,
            true,
        ),
        Instance::new(
            "AllDifferent, partial scope",
            doms(5, 3),
            &[0, 1, 3],
            AllDifferent::new,
            true,
        ),
        Instance::new(
            "NotEquals",
            doms(4, 3),
            &[1, 3],
            |v, p| NotEquals::new(v[0], v[1], p),
            true,
        ),
        Instance::new(
            "Among",
            doms(4, 3),
            &[0, 1, 2, 3],
            |v, _| Among::new(v, set(&[1, 2]), 1, 2),
            true,
        ),
        Instance::new(
            "Among, partial scope",
            doms(5, 3),
            &[0, 2, 3, 4],
            |v, _| Among::new(v, set(&[1, 2]), 1, 2),
            true,
        ),
        Instance::new(
            "AtLeast",
            doms(4, 3),
            &[0, 1, 2, 3],
            |v, _| AtLeast::new(v, set(&[1]), 2),
            true,
        ),
        Instance::new(
            "AtLeast, partial scope",
            doms(5, 3),
            &[1, 2, 4],
            |v, _| AtLeast::new(v, set(&[0, 2]), 2),
            true,
        ),
        Instance::new(
            "Gcc",
            doms(4, 3),
            &[0, 1, 2, 3],
            |v, _| Gcc::new(v, vec![(0, 1, 2), (1, 0, 1), (2, 1, 3)]),
            true,
        ),
        Instance::new(
            "Gcc, saturating bounds",
            doms(4, 3),
            &[0, 1, 2, 3],
            |v, _| Gcc::new(v, vec![(0, 1, 4), (1, 0, 4)]),
            true,
        ),
        Instance::new(
            "Gcc, partial scope",
            doms(5, 3),
            &[0, 1, 3, 4],
            |v, _| Gcc::new(v, vec![(0, 1, 2), (1, 1, 1)]),
            true,
        ),
        Instance::new(
            "Sum",
            doms(4, 3),
            &[0, 1, 2, 3],
            |v, p| Sum::new(v, 4, p),
            true,
        ),
        Instance::new(
            "Sum, partial scope",
            doms(5, 3),
            &[0, 1, 3],
            |v, p| Sum::new(v, 3, p),
            true,
        ),
        Instance::new(
            "Regular",
            doms(4, 3),
            &[0, 1, 2, 3],
            |v, p| Regular::new(v, no_one_then_zero(), 0, FxHashSet::from_iter([0, 1, 2]), p),
            true,
        ),
        Instance::new(
            "Table",
            doms(4, 3),
            &[0, 1, 2, 3],
            |v, _| Table::new(v, table_tuples(4, 3, 20, 11)),
            true,
        ),
        Instance::new(
            "Table, partial scope, scope out of order",
            doms(5, 3),
            &[3, 0, 2],
            |v, _| Table::new(v, table_tuples(3, 3, 9, 12)),
            true,
        ),
        Instance::new(
            "Table, one column",
            doms(3, 3),
            &[1],
            |v, _| Table::new(v, vec![vec![0], vec![2]]),
            true,
        ),
        Instance::new(
            "Disjunctive",
            doms(4, 4),
            &[0, 1, 2, 3],
            |v, p| {
                Disjunctive::new(
                    v,
                    vec![0, 1, 0, 3],
                    vec![9, 6, 12, 14],
                    vec![3, 2, 4, 2],
                    None,
                    None,
                    false,
                    p,
                )
            },
            true,
        ),
        Instance::new(
            "Disjunctive, with precedences",
            doms(4, 4),
            &[0, 1, 2, 3],
            |v, p| {
                Disjunctive::new(
                    v,
                    vec![0, 0, 0, 2],
                    vec![12, 12, 12, 14],
                    vec![3, 2, 4, 2],
                    Some(vec![(2, 0), (1, 3)]),
                    None,
                    false,
                    p,
                )
            },
            true,
        ),
        Instance::new(
            "Disjunctive, padded",
            doms(4, 4),
            &[0, 1, 2, 3],
            |v, p| {
                Disjunctive::new(
                    v,
                    vec![0, 1, 0],
                    vec![9, 6, 12],
                    vec![3, 2, 4],
                    None,
                    None,
                    true,
                    p,
                )
            },
            true,
        ),
        Instance::new(
            "Disjunctive, padded, with precedences, partial scope",
            doms(5, 4),
            &[0, 2, 3, 4],
            |v, p| {
                Disjunctive::new(
                    v,
                    vec![0, 0, 0],
                    vec![9, 7, 9],
                    vec![2, 2, 2],
                    Some(vec![(0, 2)]),
                    None,
                    true,
                    p,
                )
            },
            true,
        ),
        Instance::new(
            "Disjunctive, partial scope",
            doms(5, 3),
            &[0, 2, 3],
            |v, p| {
                Disjunctive::new(
                    v,
                    vec![2, 0, 1],
                    vec![9, 5, 6],
                    vec![3, 2, 2],
                    None,
                    None,
                    false,
                    p,
                )
            },
            true,
        ),
        Instance::new(
            "Regular, partial scope",
            doms(5, 3),
            &[0, 2, 3],
            |v, p| Regular::new(v, no_one_then_zero(), 0, FxHashSet::from_iter([1, 2, 3]), p),
            true,
        ),
    ];
    for relaxation in SetupRelaxation::ALL {
        instances.extend(disjunctive_setup_instances(relaxation));
    }
    instances
}

/// The instances of `Disjunctive` with setup times, for one relaxation.
fn disjunctive_setup_instances(relaxation: SetupRelaxation) -> Vec<Instance> {
    let (full, partial, padded) = match relaxation {
        SetupRelaxation::LastJob => (
            "Disjunctive, with setup times, last job",
            "Disjunctive, with setup times and precedences, partial scope, last job",
            "Disjunctive, padded, with setup times, last job",
        ),
        SetupRelaxation::LastSet => (
            "Disjunctive, with setup times, last set",
            "Disjunctive, with setup times and precedences, partial scope, last set",
            "Disjunctive, padded, with setup times, last set",
        ),
        SetupRelaxation::ArcTimes => (
            "Disjunctive, with setup times, arc times",
            "Disjunctive, with setup times and precedences, partial scope, arc times",
            "Disjunctive, padded, with setup times, arc times",
        ),
    };
    vec![
        Instance::new(
            full,
            doms(4, 4),
            &[0, 1, 2, 3],
            |v, p| {
                Disjunctive::new(
                    v,
                    vec![0, 0, 1, 2],
                    vec![14, 12, 16, 18],
                    vec![3, 2, 4, 2],
                    None,
                    Some(
                        SetupTimes::new(vec![
                            vec![0, 2, 1, 3],
                            vec![1, 0, 3, 0],
                            vec![2, 1, 0, 2],
                            vec![0, 2, 1, 0],
                        ])
                        .with_relaxation(relaxation),
                    ),
                    false,
                    p,
                )
            },
            true,
        ),
        Instance::new(
            partial,
            doms(5, 3),
            &[0, 2, 3],
            |v, p| {
                Disjunctive::new(
                    v,
                    vec![0, 0, 0],
                    vec![9, 7, 9],
                    vec![2, 2, 2],
                    Some(vec![(0, 2)]),
                    Some(
                        SetupTimes::new(vec![vec![0, 1, 2], vec![2, 0, 1], vec![1, 3, 0]])
                            .with_relaxation(relaxation),
                    ),
                    false,
                    p,
                )
            },
            true,
        ),
        Instance::new(
            padded,
            doms(4, 4),
            &[0, 1, 2],
            |v, p| {
                Disjunctive::new(
                    v,
                    vec![0, 0, 1],
                    vec![9, 8, 12],
                    vec![2, 2, 3],
                    Some(vec![(1, 2)]),
                    Some(
                        SetupTimes::new(vec![vec![0, 2, 1], vec![1, 0, 3], vec![2, 1, 0]])
                            .with_relaxation(relaxation),
                    ),
                    true,
                    p,
                )
            },
            true,
        ),
    ]
}

// ----------------------------------------------------------------------------------------
// Walking the properties by hand
// ----------------------------------------------------------------------------------------

/// All the assignments of the instance.
fn assignments(instance: &Instance) -> Vec<Vec<isize>> {
    let mut all: Vec<Vec<isize>> = vec![vec![]];
    for domain in &instance.domains {
        all = all
            .into_iter()
            .flat_map(|prefix| {
                domain.iter().map(move |&v| {
                    let mut t = prefix.clone();
                    t.push(v);
                    t
                })
            })
            .collect();
    }
    all
}

/// The top-down property of a node reached by the path `prefix`, from the root.
fn top_down(constraint: &dyn Constraint, prefix: &[isize]) -> AnyProperty {
    let mut property = new_property!(constraint, empty_property());
    for (layer, &value) in prefix.iter().enumerate() {
        let mut next = new_property!(constraint, identity_property());
        next.update(
            constraint,
            &property,
            value,
            constraint.is_layer_in_scope(layer),
        );
        property = next;
    }
    property
}

/// The bottom-up property of the node at layer `from`, left by the path `t[from..]`, down to
/// the sink of an MDD of `t.len()` layers.
fn bottom_up(constraint: &dyn Constraint, from: usize, t: &[isize]) -> AnyProperty {
    let mut property = new_property!(constraint, empty_property_backward());
    for layer in (from..t.len()).rev() {
        let mut next = new_property!(constraint, identity_property());
        next.update_backward(
            constraint,
            &property,
            t[layer],
            constraint.is_layer_in_scope(layer),
        );
        property = next;
    }
    property
}

/// Whether the edge of value `t[layer]` is removed on the path `t`, with exact properties.
fn removed_at(constraint: &dyn Constraint, t: &[isize], layer: usize) -> bool {
    let parent = top_down(constraint, &t[..layer]);
    let child = bottom_up(constraint, layer + 1, t);
    invalid!(constraint, &parent, &child, layer, t[layer])
}

/// A small deterministic generator, to sample the pairs and triples of properties.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % bound
    }
}

/// For each layer `l`, the top-down properties of every prefix of length `l`, plus a few
/// merges of two of them (relaxed nodes).
fn top_down_pool(instance: &Instance, rng: &mut Lcg) -> Vec<Vec<AnyProperty>> {
    let c = instance.constraint.as_ref();
    let all = assignments(instance);
    (0..instance.layers())
        .map(|l| {
            let mut pool: Vec<AnyProperty> = all.iter().map(|t| top_down(c, &t[..l])).collect();
            for _ in 0..20 {
                let mut merged = pool[rng.below(pool.len())].clone();
                merged.merge(c, &pool[rng.below(pool.len())]);
                pool.push(merged);
            }
            pool
        })
        .collect()
}

/// For each layer `l`, the bottom-up properties of every suffix starting at `l`, plus merges.
fn bottom_up_pool(instance: &Instance, rng: &mut Lcg) -> Vec<Vec<AnyProperty>> {
    let c = instance.constraint.as_ref();
    let all = assignments(instance);
    (0..=instance.layers())
        .map(|l| {
            let mut pool: Vec<AnyProperty> = all.iter().map(|t| bottom_up(c, l, t)).collect();
            for _ in 0..20 {
                let mut merged = pool[rng.below(pool.len())].clone();
                merged.merge(c, &pool[rng.below(pool.len())]);
                pool.push(merged);
            }
            pool
        })
        .collect()
}

/// The merge of two properties, starting from a copy of `a`.
fn merged(c: &dyn Constraint, a: &AnyProperty, b: &AnyProperty) -> AnyProperty {
    let mut m = a.clone();
    m.merge(c, b);
    m
}

// ----------------------------------------------------------------------------------------
// Filtering is sound, and complete on exact properties
// ----------------------------------------------------------------------------------------

#[test]
fn an_assignment_that_satisfies_the_constraint_is_never_removed() {
    for instance in instances() {
        let c = instance.constraint.as_ref();
        for t in assignments(&instance) {
            if !c.is_satisfied(&t) {
                continue;
            }
            for layer in (0..instance.layers()).filter(|&l| c.is_layer_in_scope(l)) {
                assert!(
                    !removed_at(c, &t, layer),
                    "{}: {t:?} satisfies the constraint but its edge at layer {layer} is removed",
                    instance.name
                );
            }
        }
    }
}

#[test]
fn an_assignment_that_violates_the_constraint_is_removed_somewhere() {
    for instance in instances().into_iter().filter(|i| i.complete) {
        let c = instance.constraint.as_ref();
        let mut violating = 0;
        for t in assignments(&instance) {
            if c.is_satisfied(&t) {
                continue;
            }
            violating += 1;
            let removed = (0..instance.layers())
                .filter(|&l| c.is_layer_in_scope(l))
                .any(|l| removed_at(c, &t, l));
            assert!(
                removed,
                "{}: {t:?} violates the constraint and no edge of its path is removed",
                instance.name
            );
        }
        assert!(violating > 0, "{}: nothing is violated", instance.name);
    }
}

#[test]
fn the_instances_have_both_solutions_and_violations() {
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let all = assignments(&instance);
        let sat = all.iter().filter(|t| c.is_satisfied(t)).count();
        assert!(
            sat > 0 && sat < all.len(),
            "{}: {sat}/{}",
            instance.name,
            all.len()
        );
    }
}

// ----------------------------------------------------------------------------------------
// Merging
// ----------------------------------------------------------------------------------------

#[test]
fn merge_is_a_join() {
    let mut rng = Lcg(1);
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let identity = new_property!(c, identity_property());
        for pool in top_down_pool(&instance, &mut rng)
            .into_iter()
            .chain(bottom_up_pool(&instance, &mut rng))
        {
            for _ in 0..200 {
                let a = &pool[rng.below(pool.len())];
                let b = &pool[rng.below(pool.len())];
                let d = &pool[rng.below(pool.len())];
                let name = instance.name;
                assert_eq!(merged(c, a, a), *a, "{name}: not idempotent");
                assert_eq!(merged(c, a, b), merged(c, b, a), "{name}: not commutative");
                assert_eq!(
                    merged(c, &merged(c, a, b), d),
                    merged(c, a, &merged(c, b, d)),
                    "{name}: not associative"
                );
                assert_eq!(
                    merged(c, a, &identity),
                    *a,
                    "{name}: the identity is not neutral on the right"
                );
                assert_eq!(
                    merged(c, &identity, a),
                    *a,
                    "{name}: the identity is not neutral on the left"
                );
            }
        }
    }
}

#[test]
fn absorbing_is_a_join() {
    let mut rng = Lcg(7);
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let name = instance.name;
        for (pools, backward) in [
            (top_down_pool(&instance, &mut rng), false),
            (bottom_up_pool(&instance, &mut rng), true),
        ] {
            for pool in pools {
                for _ in 0..200 {
                    let a = &pool[rng.below(pool.len())];
                    let b = &pool[rng.below(pool.len())];
                    let d = &pool[rng.below(pool.len())];
                    // Absorbing is the fold of an edge out of the scope: the value is unused.
                    let absorb = |x: &AnyProperty, y: &AnyProperty| {
                        let mut x = x.clone();
                        if backward {
                            x.update_backward(c, y, 0, false);
                        } else {
                            x.update(c, y, 0, false);
                        }
                        x
                    };
                    assert_eq!(
                        absorb(&absorb(a, b), b),
                        absorb(a, b),
                        "{name}: not idempotent"
                    );
                    assert_eq!(
                        absorb(&absorb(a, b), d),
                        absorb(&absorb(a, d), b),
                        "{name}: not commutative"
                    );
                }
            }
        }
    }
}

#[test]
fn folding_two_parents_is_merging_the_two_folds() {
    let mut rng = Lcg(2);
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let td = top_down_pool(&instance, &mut rng);
        let bu = bottom_up_pool(&instance, &mut rng);
        for layer in 0..instance.layers() {
            for &value in &instance.domains[layer] {
                for in_scope in [true, false] {
                    for (pool, backward) in [(&td[layer], false), (&bu[layer + 1], true)] {
                        for _ in 0..100 {
                            let a = &pool[rng.below(pool.len())];
                            let b = &pool[rng.below(pool.len())];
                            let fold = |others: &[&AnyProperty]| {
                                let mut p = new_property!(c, identity_property());
                                for other in others {
                                    if backward {
                                        p.update_backward(c, other, value, in_scope);
                                    } else {
                                        p.update(c, other, value, in_scope);
                                    }
                                }
                                p
                            };
                            let both = fold(&[a, b]);
                            let reversed = fold(&[b, a]);
                            let apart = merged(c, &fold(&[a]), &fold(&[b]));
                            let name = instance.name;
                            assert_eq!(
                                both, apart,
                                "{name}: folding two parents differs from merging the folds (layer {layer}, value {value}, in scope {in_scope}, backward {backward})"
                            );
                            assert_eq!(
                                both, reversed,
                                "{name}: the fold depends on the order of the parents"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_merged_node_never_removes_an_edge_of_a_satisfying_assignment() {
    // A merged node stands for several prefixes (top-down) and several suffixes (bottom-up).
    // Every satisfying assignment made of one of the prefixes, an edge and one of the
    // suffixes must keep that edge, whatever the number of nodes merged.
    let mut rng = Lcg(3);
    let mut checked = 0;
    let mut removed = 0;
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let all = assignments(&instance);
        for layer in (0..instance.layers()).filter(|&l| c.is_layer_in_scope(l)) {
            for _ in 0..400 {
                let prefixes: Vec<&Vec<isize>> = (0..1 + rng.below(4))
                    .map(|_| &all[rng.below(all.len())])
                    .collect();
                let suffixes: Vec<&Vec<isize>> = (0..1 + rng.below(4))
                    .map(|_| &all[rng.below(all.len())])
                    .collect();
                let mut parent = top_down(c, &prefixes[0][..layer]);
                for p in &prefixes[1..] {
                    parent.merge(c, &top_down(c, &p[..layer]));
                }
                let mut child = bottom_up(c, layer + 1, suffixes[0]);
                for s in &suffixes[1..] {
                    child.merge(c, &bottom_up(c, layer + 1, s));
                }
                for &value in &instance.domains[layer] {
                    let invalid = invalid!(c, &parent, &child, layer, value);
                    removed += usize::from(invalid);
                    for p in &prefixes {
                        for s in &suffixes {
                            let mut t = p[..layer].to_vec();
                            t.push(value);
                            t.extend_from_slice(&s[layer + 1..]);
                            if c.is_satisfied(&t) {
                                checked += 1;
                                assert!(
                                    !invalid,
                                    "{}: merging {} prefixes and {} suffixes removes the edge {value} of {t:?} at layer {layer}",
                                    instance.name,
                                    prefixes.len(),
                                    suffixes.len()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 0 && removed > 0, "the law was never exercised");
}

// ----------------------------------------------------------------------------------------
// Equality and hashing
// ----------------------------------------------------------------------------------------

#[test]
fn equality_is_an_equivalence_and_agrees_with_the_hash() {
    let mut rng = Lcg(4);
    for instance in instances() {
        let pools = top_down_pool(&instance, &mut rng);
        for pool in pools {
            for a in &pool {
                assert_eq!(a, a, "{}: eq is not reflexive", instance.name);
                let copy = a.clone();
                assert_eq!(copy, *a);
                assert_eq!(copy.hash_of(), a.hash_of());
            }
            for _ in 0..300 {
                let a = &pool[rng.below(pool.len())];
                let b = &pool[rng.below(pool.len())];
                assert_eq!(a == b, b == a, "{}: eq is not symmetric", instance.name);
                if a == b {
                    assert_eq!(
                        a.hash_of(),
                        b.hash_of(),
                        "{}: equal properties hash differently",
                        instance.name
                    );
                }
            }
        }
    }
}

#[test]
fn properties_can_be_deduplicated_in_a_hash_set() {
    let mut rng = Lcg(5);
    for instance in instances() {
        let pool = &top_down_pool(&instance, &mut rng)[instance.layers() - 1];
        let mut classes: Vec<&AnyProperty> = vec![];
        for p in pool {
            if !classes.iter().any(|q| **q == *p) {
                classes.push(p);
            }
        }
        let hashed: std::collections::HashSet<AnyProperty> = pool.iter().cloned().collect();
        assert_eq!(hashed.len(), classes.len(), "{}", instance.name);
    }
}

#[test]
fn equal_properties_filter_alike() {
    // `collapse` replaces nodes with equal properties by one, which is only sound if the
    // properties tell everything the filtering reads.
    let mut rng = Lcg(6);
    let mut pairs = 0;
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let td = top_down_pool(&instance, &mut rng);
        let bu = bottom_up_pool(&instance, &mut rng);
        for layer in (0..instance.layers()).filter(|&l| c.is_layer_in_scope(l)) {
            for (side, pool, other) in [
                ("parent", &td[layer], &bu[layer + 1]),
                ("child", &bu[layer + 1], &td[layer]),
            ] {
                for (i, a) in pool.iter().enumerate() {
                    let Some(b) = pool[..i].iter().find(|b| **b == *a) else {
                        continue;
                    };
                    pairs += 1;
                    for o in other.iter() {
                        for &value in &instance.domains[layer] {
                            let (ra, rb) = if side == "parent" {
                                (
                                    invalid!(c, a, o, layer, value),
                                    invalid!(c, b, o, layer, value),
                                )
                            } else {
                                (
                                    invalid!(c, o, a, layer, value),
                                    invalid!(c, o, b, layer, value),
                                )
                            };
                            assert_eq!(
                                ra, rb,
                                "{}: equal {side} properties filter differently (layer {layer}, value {value})",
                                instance.name
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(pairs > 0);
}

#[test]
fn a_clone_is_independent_of_the_original() {
    let mut rng = Lcg(7);
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let pool = &top_down_pool(&instance, &mut rng)[instance.layers() / 2];
        for _ in 0..100 {
            let a = &pool[rng.below(pool.len())];
            let b = &pool[rng.below(pool.len())];
            let snapshot = a.clone();
            let mut copy = a.clone();
            copy.merge(c, b);
            copy.update(c, b, instance.domains[0][0], true);
            assert_eq!(
                *a, snapshot,
                "{}: changing a clone changed the original",
                instance.name
            );
        }
    }
}

#[test]
fn order_keys_are_finite_and_have_a_fixed_length() {
    let mut rng = Lcg(8);
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let length = new_property!(c, empty_property()).order_key(c).len();
        for pool in top_down_pool(&instance, &mut rng)
            .into_iter()
            .chain(bottom_up_pool(&instance, &mut rng))
        {
            for p in pool {
                let key = p.order_key(c);
                assert_eq!(key.len(), length, "{}", instance.name);
                assert!(
                    key.iter().all(|x| x.is_finite()),
                    "{}: {key:?}",
                    instance.name
                );
            }
        }
        assert_eq!(
            new_property!(c, identity_property()).order_key(c).len(),
            length,
            "{}",
            instance.name
        );
    }
}

// ----------------------------------------------------------------------------------------
// The constraint itself
// ----------------------------------------------------------------------------------------

#[test]
fn the_key_has_the_arity_of_the_scope() {
    let mut problem = Problem::default();
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let key = c.structural_key(&problem);
        assert_eq!(key.arity(), instance.scope_len, "{}", instance.name);
        assert_eq!(key.arity(), c.scope().len(), "{}", instance.name);
        // The key of a clone is the same key.
        assert_eq!(dyn_clone::clone_box(c).structural_key(&problem), key);
    }
    // `structural_key` receives a problem but these constraints do not need it to be filled.
    problem.add_variable(vec![0]);
}

#[test]
fn as_any_gives_back_the_concrete_constraint() {
    for instance in instances() {
        assert_eq!(
            instance.constraint.as_any().type_id(),
            instance.type_id,
            "{}",
            instance.name
        );
    }
}

#[test]
fn every_kind_of_constraint_has_its_own_name() {
    let mut names: Vec<&'static str> = instances().iter().map(|i| i.constraint.name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(
        names,
        vec![
            "AllDifferent",
            "Among",
            "AtLeast",
            "Disjunctive",
            "GCC",
            "Not Equals",
            "Regular",
            "Sum",
            "Table"
        ]
    );
}

#[test]
fn the_scope_is_what_is_satisfied_reads() {
    // Changing a variable outside the scope never changes the answer.
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let scope: Vec<usize> = c.scope().iter().copied().map(|v| v.0).collect();
        for t in assignments(&instance) {
            for outside in (0..instance.layers()).filter(|i| !scope.contains(i)) {
                for &other in &instance.domains[outside] {
                    let mut u = t.clone();
                    u[outside] = other;
                    assert_eq!(c.is_satisfied(&t), c.is_satisfied(&u), "{}", instance.name);
                }
            }
        }
    }
}

#[test]
fn layers_in_scope_are_the_layers_of_the_scope_variables() {
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let scope: Vec<usize> = c.scope().iter().copied().map(|v| v.0).collect();
        for layer in 0..instance.layers() {
            assert_eq!(
                c.is_layer_in_scope(layer),
                scope.contains(&layer),
                "{}",
                instance.name
            );
        }
    }
}

#[test]
fn the_size_of_a_property_is_reported() {
    for instance in instances() {
        assert!(
            new_property!(instance.constraint.as_ref(), identity_property()).deep_size() > 0,
            "{}",
            instance.name
        );
    }
}

// ----------------------------------------------------------------------------------------
// Defaults of the traits
// ----------------------------------------------------------------------------------------

/// A property that counts the calls to `update`, to see which method a default calls.
#[derive(Clone, Debug, deepsize::DeepSizeOf)]
struct Counter(usize);

impl super::sealed::Sealed for Counter {}

impl Property for Counter {}

impl PartialEq for Counter {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for Counter {}

impl std::hash::Hash for Counter {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.0);
    }
}

macro_rules! constraint_with_defaults {
    ($name:ident, { $($extra:item)* }) => {
        #[derive(Clone, deepsize::DeepSizeOf)]
        struct $name;

        impl Constraint for $name {
            fn update_variable_ordering(&mut self, _: &[VariableIndex]) {}
            fn structural_key(&self, _: &Problem) -> ConstraintShapeKey {
                ConstraintShapeKey::NotEquals
            }
            fn is_layer_in_scope(&self, _: usize) -> bool {
                true
            }
            fn scope(&self) -> &[VariableIndex] {
                &[]
            }
            fn is_satisfied(&self, _: &[isize]) -> bool {
                true
            }
            fn name(&self) -> &'static str {
                stringify!($name)
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
        }

        impl super::sealed::Sealed for $name {}

        impl Propagator for $name {
            type Property = Counter;
            type Symbol = isize;

            fn symbol(&self, value: isize) -> isize {
                value
            }
            fn update(&self, property: &mut Counter, _: &Counter, _: isize) {
                property.0 += 1;
            }
            fn merge(&self, _: &mut Counter, _: &Counter) {}
            fn push_order_key(&self, property: &Counter, out: &mut Vec<f64>) {
                out.push(property.0 as f64);
            }
            fn is_single_state(&self, _: &Counter, _: usize) -> bool {
                true
            }

            fn identity_property(&self) -> Counter {
                Counter(7)
            }
            fn set_identity(&self, property: &mut Counter) {
                property.0 = 7;
            }
            $($extra)*
            fn is_assignment_invalid(
                &self,
                _: &Counter,
                _: &Counter,
                _: usize,
                _: isize,
            ) -> bool {
                false
            }
        }
    };
}

constraint_with_defaults!(OnlyRequired, {});
constraint_with_defaults!(WithEmpty, {
    fn empty_property(&self) -> Counter {
        Counter(9)
    }
});

#[test]
fn by_default_there_is_no_precedence_requirement() {
    assert!(OnlyRequired.precedence_edges().is_empty());
}

#[test]
fn by_default_the_root_and_the_sink_hold_the_identity() {
    assert_eq!(OnlyRequired.empty_property().0, 7);
    assert_eq!(OnlyRequired.empty_property_backward().0, 7);
}

#[test]
fn by_default_the_sink_holds_the_property_of_the_root() {
    assert_eq!(WithEmpty.empty_property().0, 9);
    assert_eq!(WithEmpty.empty_property_backward().0, 9);
}

#[test]
fn by_default_the_backward_update_is_the_update() {
    let mut property = Counter(0);
    OnlyRequired.update_backward(&mut property, &Counter(0), 3);
    assert_eq!(property.0, 1);
}

// ----------------------------------------------------------------------------------------
// The shape keys
// ----------------------------------------------------------------------------------------

#[test]
fn the_arity_of_every_kind_of_key() {
    let keys = [
        (ConstraintShapeKey::AllDifferent { arity: 5 }, 5),
        (ConstraintShapeKey::NotEquals, 2),
        (
            ConstraintShapeKey::Among {
                arity: 4,
                values: vec![1],
                lb: 0,
                ub: 2,
            },
            4,
        ),
        (
            ConstraintShapeKey::AtLeast {
                arity: 3,
                values: vec![1],
                lb: 1,
            },
            3,
        ),
        (
            ConstraintShapeKey::Gcc {
                arity: 6,
                bounds: vec![(1, 0, 2)],
            },
            6,
        ),
        (
            ConstraintShapeKey::Regular {
                arity: 7,
                transitions: vec![vec![Some(0)]],
                initial_state: 0,
                accepting_states: vec![0],
            },
            7,
        ),
        (
            ConstraintShapeKey::Sum {
                arity: 8,
                target: 3,
            },
            8,
        ),
        (
            ConstraintShapeKey::Disjunctive {
                arity: 3,
                release: vec![0, 0, 0],
                deadline: vec![5, 5, 5],
                duration: vec![1, 1, 1],
                precedences: vec![(0, 2)],
                setup_times: None,
                setup_relaxation: SetupRelaxation::LastJob,
                padding: false,
            },
            3,
        ),
        (
            ConstraintShapeKey::Table {
                arity: 2,
                tuples: std::sync::Arc::new(vec![vec![0, 1].into_boxed_slice()]),
            },
            2,
        ),
    ];
    for (key, arity) in keys {
        assert_eq!(key.arity(), arity, "{key:?}");
    }
}

#[test]
fn keys_of_different_kinds_are_never_equal() {
    let a = ConstraintShapeKey::AllDifferent { arity: 2 };
    let b = ConstraintShapeKey::Sum {
        arity: 2,
        target: 0,
    };
    assert_ne!(a, b);
    assert_ne!(a, ConstraintShapeKey::NotEquals);
}

#[test]
fn the_property_of_a_single_path_is_a_single_state() {
    for instance in instances() {
        let c = instance.constraint.as_ref();
        assert!(
            new_property!(c, empty_property()).is_single_state(c, 0),
            "{}",
            instance.name
        );
        for tuple in assignments(&instance) {
            for layer in 0..=instance.layers() {
                assert!(
                    top_down(c, &tuple[..layer]).is_single_state(c, layer),
                    "{}: prefix {:?}",
                    instance.name,
                    &tuple[..layer]
                );
            }
        }
    }
}

// ----------------------------------------------------------------------------------------
// Shared summaries (law 8)
// ----------------------------------------------------------------------------------------

/// The summary `constraint` shares in `direction`, if any.
fn shared_summary_of(constraint: &dyn Constraint, direction: Direction) -> Option<SharedSummary> {
    let any = top_down(constraint, &[]);
    with_constraint!(constraint, &any, |c, _p| c.shared_summary(direction))
}

#[test]
fn only_the_binary_constraints_share_a_summary() {
    for instance in instances() {
        let c = instance.constraint.as_ref();
        let shares = c.as_any().is::<NotEquals>() && c.scope()[0] != c.scope()[1];
        for direction in [Direction::TopDown, Direction::BottomUp] {
            assert_eq!(
                shared_summary_of(c, direction).is_some(),
                shares,
                "{}, {direction:?}",
                instance.name
            );
        }
    }
}

#[test]
fn constraints_that_share_a_summary_compute_the_same_property() {
    // Four variables with overlapping, shifted and disjoint domains, and every NotEquals between
    // them, in every order: wherever two constraints declare the same summary and both store their
    // properties, the properties of every path, and their merges, must be equal.
    let domains: Vec<Vec<isize>> = vec![vec![0, 1, 2], vec![1, 2, 3, 4], vec![0, 2], vec![5, 6]];
    let mut problem = Problem::default();
    let vars: Vec<VariableIndex> = domains
        .iter()
        .map(|d| problem.add_variable(d.clone()))
        .collect();
    let pairs: Vec<(usize, usize)> = (0..4)
        .flat_map(|i| (0..4).filter(move |&j| j != i).map(move |j| (i, j)))
        .collect();
    let mut orders: Vec<Vec<usize>> = vec![vec![]];
    for _ in 0..4 {
        let mut longer = vec![];
        for order in &orders {
            for v in (0..4).filter(|v| !order.contains(v)) {
                let mut next = order.clone();
                next.push(v);
                longer.push(next);
            }
        }
        orders = longer;
    }
    let mut compared = 0;
    for order in &orders {
        let ordered: Vec<VariableIndex> = order.iter().map(|&v| vars[v]).collect();
        let layer_domains: Vec<Vec<isize>> = order.iter().map(|&v| domains[v].clone()).collect();
        let constraints: Vec<NotEquals> = pairs
            .iter()
            .map(|&(i, j)| {
                let mut ne = NotEquals::new(vars[i], vars[j], &problem);
                ne.update_variable_ordering(&ordered);
                ne
            })
            .collect();
        // The layers where a constraint stores its properties: after its first layer, down to
        // its last one.
        let span = |c: &NotEquals| {
            let layers: Vec<usize> = (0..4).filter(|&l| c.is_layer_in_scope(l)).collect();
            (layers[0], layers[layers.len() - 1])
        };
        let paths = assignments(&Instance {
            name: "four variables",
            domains: layer_domains.clone(),
            constraint: Box::new(constraints[0].clone()),
            type_id: TypeId::of::<NotEquals>(),
            scope_len: 2,
            complete: true,
        });
        for (a, b) in constraints
            .iter()
            .flat_map(|a| constraints.iter().map(move |b| (a, b)))
        {
            for direction in [Direction::TopDown, Direction::BottomUp] {
                let (Some(sa), Some(sb)) =
                    (a.shared_summary(direction), b.shared_summary(direction))
                else {
                    continue;
                };
                if sa != sb {
                    continue;
                }
                let ((first_a, last_a), (first_b, last_b)) = (span(a), span(b));
                for layer in first_a.max(first_b) + 1..=last_a.min(last_b) {
                    let property = |c: &NotEquals, t: &[isize]| match direction {
                        Direction::TopDown => top_down(c, &t[..layer]),
                        Direction::BottomUp => bottom_up(c, layer, t),
                    };
                    for (k, t) in paths.iter().enumerate() {
                        let (pa, pb) = (property(a, t), property(b, t));
                        assert!(
                            pa == pb,
                            "{order:?}, layer {layer}, {t:?}: {pa:?} != {pb:?}"
                        );
                        assert_eq!(pa.order_key(a), pb.order_key(b), "{order:?}, layer {layer}");
                        let u = &paths[(k * 7 + 3) % paths.len()];
                        let (ma, mb) = (
                            merged(a, &pa, &property(a, u)),
                            merged(b, &pb, &property(b, u)),
                        );
                        assert!(ma == mb, "{order:?}, layer {layer}, {t:?} and {u:?}");
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 0, "the law was never exercised");
}
