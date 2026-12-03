//! How to choose the nodes that are merged when a layer is wider than allowed.
//!
//! # Purpose
//!
//! Refinement splits nodes until the layer holds the width it is allowed; whenever it goes over,
//! the nodes of the layer are ranked and the surplus is merged away. Merging two nodes keeps
//! every path of both, so the diagram only ever gains paths: it stays a relaxation. The heuristic
//! decides which nodes go together; `Mdd` performs the merges.
//!
//! # How it works
//!
//! `MergeHeuristic::group_nodes` returns the groups of nodes to merge, as many as the layer may
//! have nodes. Each group becomes one node, so any grouping is allowed: all the surplus nodes into
//! one, a few big groups next to singletons, or nodes clustered by similarity. The heuristics of
//! this module rank the nodes of the layer, most mergeable first, and cut the ranking into
//! `max_width` runs of consecutive nodes whose sizes differ by at most one: nodes that the
//! ranking finds alike end up in the same node, and the relaxation is spread over the layer
//! instead of piled into a single node.

use crate::mdd::{Compiler, EdgeIndex, NodeIndex};
use crate::modelling::{Problem, VariableIndex};

/// The probability, in `probabilities`, of the value that `edge` assigns to the variable of its
/// layer in `compiler`.
fn edge_probability(compiler: &Compiler, probabilities: &[Vec<f64>], edge: EdgeIndex) -> f64 {
    let mdd = compiler.layered();
    let variable = mdd.decision_at_layer(edge.layer());
    probabilities[variable.0][mdd[edge].assignment().0]
}

/// The strategy used to rank and merge the nodes of a layer that is too wide.
#[derive(Clone, Debug)]
pub enum MergeHeuristic {
    /// Merges nodes that are alike in how relaxed they are. Nodes are ranked by the share of their
    /// parents that are not relaxed, lowest first.
    LessRelaxed,
    /// Merges nodes that are alike in how likely they are. Nodes are ranked by the mean
    /// probability of their incoming edges, lowest first. The probability of a value is read in
    /// the table the variant holds, `probabilities[variable][value]` with one row per variable of
    /// the problem and one entry per value of its domain.
    MostLikely(Vec<Vec<f64>>),
    /// Merges nodes whose constraint properties are close. Nodes are sorted by the keys of their
    /// properties, constraint by constraint, so that similar states are neighbours.
    StateSimilarity,
}

impl Default for MergeHeuristic {
    /// [`MergeHeuristic::StateSimilarity`], the heuristic every default configuration uses.
    fn default() -> Self {
        Self::StateSimilarity
    }
}

/// How far from 1 the sum of a probability distribution may be. It absorbs the rounding of
/// distributions computed in single precision, and nothing more.
const PROBABILITY_SUM_TOLERANCE: f64 = 1e-6;

/// Panics unless `probabilities` has one entry per value of a domain of `domain_size` values, each
/// finite and non-negative, and they sum to 1 within `PROBABILITY_SUM_TOLERANCE`.
fn check_probabilities(domain_size: usize, probabilities: &[f64]) {
    if probabilities.len() != domain_size {
        panic!(
            "invalid probabilities: {} probabilities were given for a domain of {domain_size} values",
            probabilities.len()
        );
    }
    for (index, &p) in probabilities.iter().enumerate() {
        if !p.is_finite() || p < 0.0 {
            panic!(
                "invalid probabilities: the probability of the value at index {index} is {p}, but probabilities must be finite and non-negative"
            );
        }
    }
    let sum: f64 = probabilities.iter().sum();
    if (sum - 1.0).abs() > PROBABILITY_SUM_TOLERANCE {
        panic!("invalid probabilities: they sum to {sum}, but they must sum to 1");
    }
}

impl MergeHeuristic {
    /// Panics unless the heuristic can be used on `problem`: the probabilities of
    /// [`MergeHeuristic::MostLikely`] need one row per variable of the problem, each a
    /// distribution over its domain.
    pub(crate) fn check(&self, problem: &Problem) {
        let Self::MostLikely(probabilities) = self else {
            return;
        };
        assert_eq!(
            probabilities.len(),
            problem.number_variables(),
            "MostLikely needs one row of probabilities per variable of the problem"
        );
        for (variable, row) in probabilities.iter().enumerate() {
            check_probabilities(problem[VariableIndex(variable)].domain_size(), row);
        }
    }

    /// The active nodes of `layer`, ordered as described on each variant.
    fn rank_nodes(&self, compiler: &Compiler, layer: usize) -> Vec<NodeIndex> {
        let mdd = compiler.layered();
        let active_nodes = || {
            (0..mdd.number_nodes_in_layer(layer))
                .map(move |position| NodeIndex(layer, position))
                .filter(|&node| mdd[node].is_active())
        };
        match self {
            Self::LessRelaxed => rank_by_score(active_nodes().map(|node| {
                let parents = mdd[node].number_parents() as f64;
                let exact_parents = mdd[node]
                    .iter_parents()
                    .filter(|&edge| mdd[edge].is_active())
                    .map(|edge| mdd[edge].from())
                    .filter(|&parent| !mdd[parent].is_relaxed())
                    .count() as f64;
                (exact_parents / parents, node)
            })),
            Self::MostLikely(probabilities) => rank_by_score(active_nodes().map(|node| {
                let parents = mdd[node].number_parents() as f64;
                let probability_mass: f64 = mdd[node]
                    .iter_parents()
                    .filter(|&edge| mdd[edge].is_active())
                    .map(|edge| edge_probability(compiler, probabilities, edge))
                    .sum();
                (probability_mass / parents, node)
            })),
            Self::StateSimilarity => {
                // One composite key per node: every constraint's top-down order key then its
                // bottom-up one, in the MDD's own constraint order. Sorting
                // lexicographically, rather than collapsing the keys to one weighted scalar,
                // keeps one constraint's scale (a Gcc key in the hundreds) from drowning
                // another's (a Regular popcount in the single digits): nodes that agree on more
                // constraints end up adjacent.
                let nodes: Vec<NodeIndex> = active_nodes().collect();
                let keys = StateKeys::new(compiler, &nodes);
                let mut order: Vec<usize> = (0..nodes.len()).collect();
                // Equal keys keep the order of the layer.
                order.sort_unstable_by(|&a, &b| keys.key(a).cmp(keys.key(b)).then(a.cmp(&b)));
                order.into_iter().map(|i| nodes[i]).collect()
            }
        }
    }

    /// The groups of nodes of `layer` to merge so that `max_width` nodes remain: exactly
    /// `max_width` groups that partition the active nodes of the layer. Each group is merged into
    /// its first node. Only to be called on a layer that has more active nodes than `max_width`;
    /// the nodes are not even ranked otherwise.
    ///
    /// # Panics
    ///
    /// Panics if `max_width` is 0, since a layer cannot be merged into no node, or if the layer
    /// has no more than `max_width` active nodes.
    pub(crate) fn group_nodes(
        &self,
        compiler: &Compiler,
        layer: usize,
        max_width: usize,
    ) -> Vec<Vec<NodeIndex>> {
        let mdd = compiler.layered();
        assert!(
            max_width >= 1,
            "a layer cannot be merged down to a width of 0 nodes"
        );
        let active_nodes = mdd
            .nodes_in_layer(layer)
            .filter(|&node| mdd[node].is_active())
            .count();
        assert!(
            active_nodes > max_width,
            "layer {layer} has {active_nodes} active nodes, which fits the width of {max_width}: \
             there is nothing to merge"
        );
        consecutive_runs(&self.rank_nodes(compiler, layer), max_width)
    }
}

/// The keys of `StateSimilarity` for the nodes of a layer, stored flat: the key of the `i`-th
/// node is `keys[i * width..(i + 1) * width]`.
///
/// Two transformations make the sort cheaper and leave the order it computes unchanged:
///
/// - **Integers.** Each `f64` is mapped to a `u64` in the same order as `f64::total_cmp`, so two
///   keys compare as two slices of integers.
/// - **No constant column.** A column that holds the same value for every node is dropped. A
///   lexicographic comparison is decided by the first column where the two keys differ, and a
///   constant column is never that column: every comparison gives the same result without it.
///   On wide layers most columns are constant (the constraints that every node agrees on).
///
/// The compiler makes a third one before (`Compiler::push_order_keys`): a property shared by
/// several constraints gives its keys once, at its first constraint. A repetition of an earlier
/// entry is never where two keys first differ, so it never decides a comparison either.
struct StateKeys {
    /// The keys, one after the other, without the constant columns.
    keys: Vec<u64>,
    /// The length of one key.
    width: usize,
}

impl StateKeys {
    /// The keys of `nodes`, the active nodes of one layer, in their order.
    fn new(compiler: &Compiler, nodes: &[NodeIndex]) -> Self {
        let mut raw: Vec<f64> = Vec::new();
        let mut full_width = 0;
        for (i, &node) in nodes.iter().enumerate() {
            compiler.push_order_keys(node, &mut raw);
            if i == 0 {
                // Every node of the layer has a key of the same length: the same live
                // constraints, each with a key of fixed length.
                full_width = raw.len();
                raw.reserve_exact(full_width * nodes.len().saturating_sub(1));
            }
            debug_assert_eq!(
                raw.len(),
                full_width * (i + 1),
                "order keys of unequal lengths"
            );
        }
        let varying: Vec<usize> = (0..full_width)
            .filter(|&column| (1..nodes.len()).any(|i| raw[i * full_width + column] != raw[column]))
            .collect();
        let width = varying.len();
        // In place: the integers reuse the allocation of the floats (same size), and the kept
        // columns move to the front, each key at or before where it was read.
        let mut keys: Vec<u64> = raw.into_iter().map(ordered_bits).collect();
        for i in 0..nodes.len() {
            for (k, &column) in varying.iter().enumerate() {
                keys[i * width + k] = keys[i * full_width + column];
            }
        }
        keys.truncate(width * nodes.len());
        Self { keys, width }
    }

    /// The key of the `i`-th node.
    fn key(&self, i: usize) -> &[u64] {
        &self.keys[i * self.width..(i + 1) * self.width]
    }
}

/// The bits of `x`, as an integer in the order of `f64::total_cmp`: negative numbers have their
/// bits flipped (a larger magnitude is smaller), non-negative ones get the sign bit set (above
/// every negative).
fn ordered_bits(x: f64) -> u64 {
    let bits = x.to_bits();
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | 1 << 63
    }
}

/// Cuts `ranking`, which has more than `max_width` nodes, into `max_width` runs of consecutive
/// nodes, the first ones holding one node less than the last ones when the sizes cannot be equal.
fn consecutive_runs(ranking: &[NodeIndex], max_width: usize) -> Vec<Vec<NodeIndex>> {
    let nodes = ranking.len();
    debug_assert!(nodes > max_width && max_width >= 1);
    let (size, larger) = (nodes / max_width, nodes % max_width);
    let mut groups = Vec::with_capacity(max_width);
    let mut start = 0;
    for run in 0..max_width {
        // `max_width - larger` runs of `size` nodes, then `larger` runs of `size + 1`.
        let end = start + size + usize::from(run >= max_width - larger);
        groups.push(ranking[start..end].to_vec());
        start = end;
    }
    groups
}

/// Orders nodes by increasing score.
fn rank_by_score(scored: impl Iterator<Item = (f64, NodeIndex)>) -> Vec<NodeIndex> {
    let mut scored: Vec<(f64, NodeIndex)> = scored.collect();
    scored.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    scored.into_iter().map(|(_, node)| node).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::{all_different, gcc};
    use crate::mdd::Compiler;
    use crate::mdd::heuristics::{CompilationHeuristic, OrderingHeuristic, SelectHeuristic};
    use crate::modelling::Problem;
    use std::sync::Arc;

    /// Every heuristic, for the problem of `exact_mdd` (5 variables of 5 values).
    fn all() -> [MergeHeuristic; 3] {
        [
            MergeHeuristic::LessRelaxed,
            MergeHeuristic::MostLikely(vec![vec![0.1, 0.2, 0.3, 0.1, 0.3]; 5]),
            MergeHeuristic::StateSimilarity,
        ]
    }

    fn nodes(count: usize) -> Vec<NodeIndex> {
        (0..count).map(|i| NodeIndex(1, i)).collect()
    }

    #[test]
    #[should_panic(expected = "there is nothing to merge")]
    fn a_layer_that_fits_is_not_ranked() {
        let compiler = exact_mdd(MergeHeuristic::LessRelaxed);
        let mdd = compiler.layered();
        let active = mdd
            .nodes_in_layer(2)
            .filter(|&n| mdd[n].is_active())
            .count();
        MergeHeuristic::LessRelaxed.group_nodes(&compiler, 2, active);
    }

    #[test]
    fn ordered_bits_follow_total_cmp() {
        let values = [
            f64::NEG_INFINITY,
            -1e300,
            -2.5,
            -1.0,
            -f64::MIN_POSITIVE,
            -0.0,
            0.0,
            f64::MIN_POSITIVE,
            1.0,
            2.5,
            1e300,
            f64::INFINITY,
        ];
        for a in values {
            for b in values {
                assert_eq!(
                    ordered_bits(a).cmp(&ordered_bits(b)),
                    a.total_cmp(&b),
                    "{a} {b}"
                );
            }
        }
    }

    #[test]
    fn dropping_the_constant_columns_keeps_the_ranking() {
        // The ranking of StateSimilarity, by sorting the raw keys, against the one from the
        // compacted keys: on every layer of a diagram with several nodes per layer.
        let compiler = exact_mdd(MergeHeuristic::StateSimilarity);
        let mdd = compiler.layered();
        for layer in 0..mdd.number_layers() {
            let nodes: Vec<NodeIndex> = mdd
                .nodes_in_layer(layer)
                .filter(|&n| mdd[n].is_active())
                .collect();
            let raw: Vec<Vec<f64>> = nodes
                .iter()
                .map(|&node| {
                    let mut key = vec![];
                    compiler.push_order_keys(node, &mut key);
                    key
                })
                .collect();
            let mut expected: Vec<usize> = (0..nodes.len()).collect();
            expected.sort_by(|&a, &b| {
                raw[a]
                    .iter()
                    .zip(&raw[b])
                    .map(|(x, y)| x.total_cmp(y))
                    .find(|o| o.is_ne())
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            let expected: Vec<NodeIndex> = expected.into_iter().map(|i| nodes[i]).collect();
            assert_eq!(
                MergeHeuristic::StateSimilarity.rank_nodes(&compiler, layer),
                expected,
                "layer {layer}"
            );
        }
    }

    #[test]
    fn runs_are_consecutive_and_the_larger_ones_come_last() {
        let ranking = nodes(7);
        assert_eq!(
            consecutive_runs(&ranking, 3),
            vec![
                vec![ranking[0], ranking[1]],
                vec![ranking[2], ranking[3]],
                vec![ranking[4], ranking[5], ranking[6]],
            ]
        );
    }

    #[test]
    fn a_width_of_one_merges_everything_into_one_node() {
        let ranking = nodes(5);
        assert_eq!(consecutive_runs(&ranking, 1), vec![ranking]);
    }

    #[test]
    fn the_runs_partition_the_ranking_in_order_and_differ_by_at_most_one() {
        for count in 2..=14 {
            for width in 1..count {
                let ranking = nodes(count);
                let runs = consecutive_runs(&ranking, width);
                assert_eq!(runs.len(), width, "{count}/{width}");
                assert_eq!(runs.concat(), ranking, "{count}/{width}");
                let (smallest, largest) = runs
                    .iter()
                    .map(Vec::len)
                    .fold((usize::MAX, 0), |(lo, hi), len| (lo.min(len), hi.max(len)));
                assert!(largest - smallest <= 1, "{count}/{width}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "width of 0 nodes")]
    fn merging_down_to_no_node_is_refused() {
        let compiler = exact_mdd(MergeHeuristic::LessRelaxed);
        MergeHeuristic::LessRelaxed.group_nodes(&compiler, 1, 0);
    }

    /// A diagram that has not been refined yet.
    fn exact_mdd_unrefined(heuristic: MergeHeuristic) -> Compiler {
        let mut problem = Problem::default();
        let vars = problem.add_variables(5, vec![0, 1, 2, 3, 4]);
        let all_different = all_different(&mut problem, vars.clone());
        let counted = gcc(&mut problem, vars, vec![(0, 0, 2), (1, 0, 2)]);
        Compiler::new(
            Arc::new(problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: heuristic,
                selection: SelectHeuristic::Greedy,
                ..CompilationHeuristic::default()
            },
            &[all_different, counted],
        )
    }

    /// An exact diagram: layers with several nodes to rank.
    fn exact_mdd(heuristic: MergeHeuristic) -> Compiler {
        let mut compiler = exact_mdd_unrefined(heuristic.clone());
        compiler.refine(usize::MAX, usize::MAX);
        let mdd = compiler.mdd();
        assert!(!mdd.is_unsat() && mdd.count_solutions() > 0u32.into());
        compiler
    }

    #[test]
    fn the_groups_partition_the_active_nodes_of_the_layer() {
        for heuristic in all() {
            let compiler = exact_mdd(heuristic.clone());
            let mdd = compiler.layered();
            for layer in 1..mdd.number_layers() - 1 {
                let active: Vec<_> = mdd
                    .nodes_in_layer(layer)
                    .filter(|&n| mdd[n].is_active())
                    .collect();
                for width in [1, 2, active.len().saturating_sub(1).max(1)] {
                    if active.len() <= width {
                        continue;
                    }
                    let groups = heuristic.group_nodes(&compiler, layer, width);
                    assert_eq!(groups.len(), width, "{heuristic:?} layer {layer}");
                    let mut merged = groups.concat();
                    merged.sort();
                    assert_eq!(merged, active, "{heuristic:?} layer {layer} width {width}");
                }
            }
        }
    }

    #[test]
    fn a_relaxation_keeps_the_width_and_every_solution_whatever_the_heuristic() {
        let exact: u64 = exact_mdd(MergeHeuristic::LessRelaxed)
            .mdd()
            .count_solutions()
            .try_into()
            .unwrap();
        for heuristic in all() {
            for width in [1, 2, 3, 6] {
                let mut compiler = exact_mdd_unrefined(heuristic.clone());
                compiler.refine(width, usize::MAX);
                let mdd = compiler.mdd();
                assert!(
                    (0..mdd.number_layers()).all(|l| mdd.number_nodes_in_layer(l) <= width),
                    "{heuristic:?} width {width}"
                );
                let relaxed: u64 = mdd.count_solutions().try_into().unwrap();
                assert!(relaxed >= exact, "{heuristic:?} width {width}");
            }
        }
    }

    #[test]
    fn a_ranking_lists_each_active_node_of_the_layer_once() {
        for heuristic in all() {
            let compiler = exact_mdd(heuristic.clone());
            let mdd = compiler.layered();
            for layer in 0..mdd.number_layers() {
                let mut ranking = heuristic.rank_nodes(&compiler, layer);
                ranking.sort();
                let active: Vec<_> = mdd
                    .nodes_in_layer(layer)
                    .filter(|&n| mdd[n].is_active())
                    .collect();
                assert_eq!(ranking, active, "{heuristic:?} layer {layer}");
            }
        }
    }
}
