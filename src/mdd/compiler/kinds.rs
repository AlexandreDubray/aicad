//! The single list of the kinds of constraint the compiler knows, and what is generated from it:
//! the `Kind` enum, the `group!` macro, and the sorting of constraints into groups.

use super::group::Direction::{self, Down, Up};
use super::*;
use rustc_hash::FxHashSet;

/// The kinds of constraint the compiler knows, as the names of their types. This is the only
/// list of them in the compiler: [`Kind`], the `group!` macro, [`kind_number`] and
/// [`new_group`] are generated from it. Compiling a new kind of constraint means adding its type
/// here, and implementing [`Propagator`] for it.
///
/// `for_each_kind!(callback)` expands to `callback! { AllDifferent, Among, ... }`. Tokens given
/// after the callback are passed before the list: `group!` needs a `$` that way, since a macro
/// cannot write one in the macro it defines.
macro_rules! for_each_kind {
    ($callback:ident $(, $before:tt)*) => {
        $callback! {
            $($before)*
            AllDifferent,
            Among,
            AtLeast,
            Disjunctive,
            Gcc,
            NotEquals,
            ObjectiveBound,
            Regular,
            Sum,
            Table,
        }
    };
}

/// Defines [`Kind`], [`NUMBER_KINDS`], [`kind_number`] and [`new_group`] from the list of
/// `for_each_kind!`.
macro_rules! define_kinds {
    ($($kind:ident),* $(,)?) => {
        /// The constraints of one kind compiled into a diagram, with their properties: one
        /// variant per kind of constraint (see `for_each_kind!`), named after its type.
        #[derive(Clone)]
        pub(super) enum Kind {
            $(
                #[doc = concat!("[`", stringify!($kind), "`] constraints and their properties.")]
                $kind(Group<$kind>),
            )*
        }

        /// The number of kinds of constraint the compiler knows.
        pub(super) const NUMBER_KINDS: usize = [$(stringify!($kind)),*].len();

        /// The position of the kind of `constraint` in the list of `for_each_kind!`, or `None`
        /// if the compiler does not know it.
        pub(super) fn kind_number(constraint: &dyn Constraint) -> Option<usize> {
            let any = constraint.as_any();
            [$(any.is::<$kind>()),*].iter().position(|&is| is)
        }

        /// The group of the kind at position `number` of the list of `for_each_kind!`, made of
        /// `constraints`, which must all be of that kind. The other arguments are those of
        /// [`Group::new`].
        pub(super) fn new_group(
            number: usize,
            constraints: &[Box<dyn Constraint>],
            spans: &[Span],
            layer_values: &[Vec<isize>],
            layer_of: &[usize],
            number_layers: usize,
            share: bool,
        ) -> Kind {
            // Downcasts once, here: from now on every member's kind is static.
            let mut position = 0;
            $(
                if number == position {
                    let members = constraints
                        .iter()
                        .map(|c| {
                            c.as_any()
                                .downcast_ref::<$kind>()
                                .expect("a group holds constraints of a single kind")
                                .clone()
                        })
                        .collect();
                    return Kind::$kind(Group::new(
                        members,
                        spans,
                        layer_values,
                        layer_of,
                        number_layers,
                        share,
                    ));
                }
                position += 1;
            )*
            unreachable!("kind number {number} of {position} kinds")
        }
    };
}

for_each_kind!(define_kinds);

/// Defines `group!` from the list of `for_each_kind!`; `$d` is the `$` of the macro it
/// defines.
macro_rules! define_group_macro {
    ($d:tt $($kind:ident),* $(,)?) => {
        /// Runs `$body` with `$group` bound to the typed group of `$kind`, a [`Kind`]. With
        /// `mut`, the group can be changed; without, it is only read. One arm per kind, all with
        /// the same body: each is compiled for the concrete type of its group, so the body calls
        /// the concrete [`Propagator`] with no dynamic dispatch.
        macro_rules! group {
            (mut $d kind:expr, |$d group:ident| $d body:expr) => {
                match $d kind {
                    $(crate::mdd::compiler::Kind::$kind($d group) => $d body,)*
                }
            };
            ($d kind:expr, |$d group:ident| $d body:expr) => {
                match $d kind {
                    $(crate::mdd::compiler::Kind::$kind($d group) => $d body,)*
                }
            };
        }
    };
}

for_each_kind!(define_group_macro, $);

/// Builds the groups of `constraints` (copies of a problem's constraints, whose variable order has
/// been set): one per kind, in the order the kinds first appear, each with its members in the
/// order of `constraints`. `spans` gives the first and last layer of each constraint's scope, and
/// `layer_values` the values of the variable of each layer, by value index. Returns the groups
/// with, for each constraint, its group and its position in the group, and for each layer, the
/// properties the merge heuristic sorts on (see `order_keys`). `layer_of` gives the layer of each variable, and `share` whether
/// members may share their properties (see "Shared properties" in the module documentation).
///
/// # Panics
///
/// If a constraint's kind is none of the kinds the compiler knows, which cannot happen for the
/// constraints of a [`Problem`].
pub(super) fn build_groups(
    constraints: Vec<Box<dyn Constraint>>,
    spans: &[Span],
    layer_values: &[Vec<isize>],
    layer_of: &[usize],
    number_layers: usize,
    share: bool,
) -> Groups {
    // The kind of each constraint, as its position in the list of `for_each_kind!`.
    let kind_of = |constraint: &dyn Constraint| -> usize {
        kind_number(constraint).unwrap_or_else(|| {
            panic!(
                "cannot compile a `{}` into an MDD: unknown kind of constraint",
                constraint.name()
            )
        })
    };
    let kinds: Vec<usize> = constraints.iter().map(|c| kind_of(c.as_ref())).collect();
    // Groups in order of first appearance; each constraint's (group, member).
    let mut group_of_kind = [usize::MAX; NUMBER_KINDS];
    let mut sizes: Vec<usize> = vec![];
    let mut kind_of_group: Vec<usize> = vec![];
    let mut locate = Vec::with_capacity(constraints.len());
    for &kind in &kinds {
        if group_of_kind[kind] == usize::MAX {
            group_of_kind[kind] = sizes.len();
            sizes.push(0);
            kind_of_group.push(kind);
        }
        let group = group_of_kind[kind];
        locate.push((group, sizes[group]));
        sizes[group] += 1;
    }
    let mut members: Vec<Vec<Box<dyn Constraint>>> = (0..sizes.len()).map(|_| vec![]).collect();
    let mut member_spans: Vec<Vec<Span>> = vec![vec![]; sizes.len()];
    for (index, constraint) in constraints.into_iter().enumerate() {
        let group = locate[index].0;
        members[group].push(constraint);
        member_spans[group].push(spans[index]);
    }
    let groups: Vec<Kind> = members
        .iter()
        .enumerate()
        .map(|(group, constraints)| {
            new_group(
                kind_of_group[group],
                constraints,
                &member_spans[group],
                layer_values,
                layer_of,
                number_layers,
                share,
            )
        })
        .collect();
    let order_keys = order_keys(&groups, &locate, spans, number_layers);
    (groups, locate, order_keys)
}

/// Per layer, the properties whose keys `MergeHeuristic::StateSimilarity` sorts on, in the order
/// of the constraints, top-down before bottom-up: for each constraint live at the layer, its group,
/// its position among the live members of the group (`Group::live_members`), and the direction.
/// A property shared by several constraints is listed once, at the first of them.
///
/// The ranking is the same as with one top-down and one bottom-up key per constraint: a shared
/// property gives the same keys to every constraint that reads it (law 8 of
/// [`constraints`](crate::constraints)), and a lexicographic comparison is decided at the first
/// position where two nodes differ, which is never a repetition of an earlier entry. On a graph
/// colouring this shortens the keys about tenfold.
fn order_keys(
    groups: &[Kind],
    locate: &[(usize, usize)],
    spans: &[Span],
    number_layers: usize,
) -> PerLayer<OrderKey> {
    (0..=number_layers)
        .map(|layer| {
            // A constraint's position is the number of live members of its group before it.
            let mut positions = vec![0; groups.len()];
            let mut seen = FxHashSet::<(usize, Direction, u32)>::default();
            let mut keys = vec![];
            for (index, &(group, _)) in locate.iter().enumerate() {
                if !is_live(spans[index], layer) {
                    continue;
                }
                let live = positions[group];
                positions[group] += 1;
                let member = group!(&groups[group], |g| g.live_members[layer][live]);
                let top_down = seen.insert((group, Down, member.top_down));
                let bottom_up = seen.insert((group, Up, member.bottom_up));
                let properties = match (top_down, bottom_up) {
                    (true, true) => KeyedProperties::Both,
                    (true, false) => KeyedProperties::TopDown,
                    (false, true) => KeyedProperties::BottomUp,
                    (false, false) => continue,
                };
                keys.push(OrderKey {
                    group,
                    live,
                    properties,
                });
            }
            keys
        })
        .collect()
}

/// Properties that `MergeHeuristic::StateSimilarity` sorts on: the top-down or bottom-up property,
/// or both, of the `live`-th member of `live_members` at the layer, in the group `group`.
#[derive(Clone, Copy, Debug)]
pub(super) struct OrderKey {
    /// The group.
    pub(super) group: usize,
    /// The position of the member in the group's `live_members` at the layer.
    pub(super) live: usize,
    /// Which of its properties.
    pub(super) properties: KeyedProperties,
}

/// Which properties of a constraint give keys to the merge heuristic: both, unless one of them is
/// a shared column that an earlier constraint already gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KeyedProperties {
    /// The top-down property, then the bottom-up one.
    Both,
    /// The top-down property only.
    TopDown,
    /// The bottom-up property only.
    BottomUp,
}

/// What `build_groups` returns: the groups, the group and position of each constraint, and per
/// layer the properties the merge heuristic sorts on (see `order_keys`).
pub(super) type Groups = (Vec<Kind>, Vec<(usize, usize)>, PerLayer<OrderKey>);
