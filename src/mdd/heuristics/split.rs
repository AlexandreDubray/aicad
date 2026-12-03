//! How refinement splits a node: every class of its parent edges into a node of its own, then a
//! merge back to the width; or only as many classes as the layer has room for.
//!
//! # Purpose
//!
//! Splitting a node groups its parent edges into *classes*, by the properties they bring (see
//! "Refinement" in the compiler's module documentation). [`SplitHeuristic`] decides what becomes
//! of the classes when the layer cannot hold them all:
//!
//! - [`SplitHeuristic::ThenMerge`] gives every class a node, then merges the layer back to the
//!   width with the [`MergeHeuristic`](super::MergeHeuristic). On a wide problem a split can make
//!   hundreds of nodes that are merged straight back.
//! - [`SplitHeuristic::UpToWidth`] gives a node only to as many classes as the layer has room
//!   for, chosen by a [`KeepHeuristic`]; the other classes stay on the split node, which becomes
//!   their relaxed remainder. Nothing is merged. While the layer still has room, the next
//!   splittable node of the layer is split too. This is how MiniCPP's HADDOCK implementation
//!   splits (Gentzel, Michel and van Hoeve, *Heuristics for MDD propagation in HADDOCK*, CP 2022).
//!
//! The two give different diagrams. With room for every class they split alike, and an
//! unbounded width gives the exact diagram either way.
//!
//! # Design notes
//!
//! - **A layer wider than the width.** Refining a diagram to a smaller width than it was built
//!   with leaves layers wider than allowed, which splitting cannot shrink: `UpToWidth` merges them
//!   with the merge heuristic first, as `ThenMerge` would. This is allowed, but nothing is promised
//!   about the quality of what it gives.

/// What refinement does with the classes of parent edges of a node it splits. See the
/// [module documentation](self).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplitHeuristic {
    /// Every class gets a node, then the layer is merged back to the width.
    #[default]
    ThenMerge,
    /// Only as many classes as the layer has room for get a node, chosen by the [`KeepHeuristic`];
    /// the others stay on the split node.
    UpToWidth(KeepHeuristic),
}

/// Which classes of parent edges get a node of their own when the layer has no room for all of
/// them ([`SplitHeuristic::UpToWidth`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeepHeuristic {
    /// The classes with the most parent edges, the earlier one first on a tie. More paths then go
    /// through nodes that hold a single class, which are exact if their parents are.
    MostParents,
    /// Classes spread over the ranking of
    /// [`MergeHeuristic::StateSimilarity`](super::MergeHeuristic::StateSimilarity): with `m`
    /// classes and room for `r`, those at the ranks `⌊(i + ½)·m / r⌋` for `i` from 0 to `r − 1`.
    /// The kept nodes cover the range of states rather than one end of it, so the diagram keeps
    /// more diverse solutions. The ranking reads the top-down properties the classes bring; their
    /// bottom-up ones are those of the split node for all of them.
    SpreadStates,
}

/// The ranks kept by [`KeepHeuristic::SpreadStates`] among `classes` ranked classes, with room for
/// `room` of them (`room < classes`): `⌊(i + ½)·classes / room⌋` for `i` in `0..room`, increasing
/// and distinct.
pub(crate) fn spread_ranks(classes: usize, room: usize) -> Vec<usize> {
    debug_assert!(room < classes);
    (0..room)
        .map(|i| ((2 * i + 1) * classes) / (2 * room))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_ranks_are_distinct_increasing_and_centred() {
        assert_eq!(spread_ranks(10, 1), vec![5]);
        assert_eq!(spread_ranks(10, 2), vec![2, 7]);
        assert_eq!(spread_ranks(10, 5), vec![1, 3, 5, 7, 9]);
        assert_eq!(spread_ranks(4, 3), vec![0, 2, 3]);
        for classes in 2..40 {
            for room in 1..classes {
                let ranks = spread_ranks(classes, room);
                assert_eq!(ranks.len(), room);
                assert!(ranks.windows(2).all(|w| w[0] < w[1]), "{classes} {room}");
                assert!(*ranks.last().unwrap() < classes);
            }
        }
    }
}
