//! `Compiler::refine`: the sweeps that split nodes, the settling, and the exactness flags.

use super::*;
use crate::mdd::heuristics::split::spread_ranks;

/// What one sweep of `refine` did: whether it split a node, and whether it had to merge nodes
/// that were not equivalent.
pub(super) struct Sweep {
    /// A node was split in some layer.
    pub(super) split: bool,
    /// A layer had to be merged down to the width with a loss.
    pub(super) merged_lossily: bool,
    /// The budget ran out after a layer: the sweep stopped there.
    pub(super) stopped: Option<StopReason>,
}

/// What `refine` does after a sweep (see `Compiler::after_sweep`).
pub(super) enum AfterSweep {
    /// Another sweep, without settling first.
    Continue,
    /// Another sweep: the diagram was settled, and settling changed it.
    Settled,
    /// Nothing more to do: hand the diagram over.
    Stop,
    /// The budget ran out while settling: hand the diagram over.
    Stopped(StopReason),
    /// The constraints have no solution: the diagram has been cleared.
    Unsat,
}

impl Compiler {
    /// Tightens the diagram by splitting the nodes that mix paths of different states, with at
    /// most `max_width` nodes per layer and in at most `max_passes` passes of the fix-point
    /// loop (a pass visits every layer once, see "Refinement" in the module documentation).
    /// `usize::MAX` for `max_passes` runs the loop until nothing more can be split.
    ///
    /// The later passes tighten the diagram little for what they cost, so a limit trades a looser
    /// diagram, still a valid relaxation, for time. It is chosen at each call: a solver can refine
    /// to a small width with many passes, then to a large one with a few. A refinement that
    /// reaches the limit settles the diagram before returning, as one that reaches its fix point
    /// does (see "Refinement" in the module documentation), so the relaxed flags of the diagram
    /// follow its paths when it returns, whatever the limit: a diagram whose only path is a
    /// solution is exact after a single pass.
    ///
    /// [`refine_with`](Self::refine_with) also bounds the time and the size of the diagram.
    ///
    /// # Panics
    ///
    /// - If `max_passes` is 0, which would make the call do nothing: do not call it instead.
    /// - If `max_width` is 0: a layer cannot be merged down to no node.
    pub fn refine(&mut self, max_width: usize, max_passes: usize) {
        self.refine_until(max_width, max_passes, &CompileLimits::new(), || false);
    }

    /// [`refine`](Self::refine) within `limits`: stops as soon as one is reached, and returns
    /// which one, or `None` if the refinement ran to its end. Stopped or not, the diagram is a
    /// valid relaxation, cleaned and with its relaxed flags up to date, and refining it again
    /// continues from there. See [`CompileLimits`].
    ///
    /// # Panics
    ///
    /// As [`refine`](Self::refine).
    pub fn refine_with(
        &mut self,
        max_width: usize,
        max_passes: usize,
        limits: &CompileLimits,
    ) -> Option<StopReason> {
        self.refine_until(max_width, max_passes, limits, || false)
    }

    /// [`refine_with`](Self::refine_with), which also stops, with [`StopReason::Interrupted`], as
    /// soon as `interrupt` returns `true`. It is called between the same steps as the limits are
    /// checked, so it should be cheap: a flag set by another thread, say. The Python bindings use
    /// it to stop on Ctrl-C.
    ///
    /// # Panics
    ///
    /// As [`refine`](Self::refine).
    pub fn refine_until(
        &mut self,
        max_width: usize,
        max_passes: usize,
        limits: &CompileLimits,
        mut interrupt: impl FnMut() -> bool,
    ) -> Option<StopReason> {
        assert!(
            max_passes >= 1,
            "max_passes must be at least 1: with 0 passes `refine` would do nothing"
        );
        assert!(
            max_width >= 1,
            "max_width must be at least 1: a layer cannot have no node"
        );
        // The diagram lent out describes the diagram as it is now, not as it is about to be.
        self.snapshot.take();
        if self.mdd.is_unsat() {
            return None;
        }
        let mut budget = Budget::start(limits, &mut interrupt);
        let mut stopped = None;
        let mut merged_lossily = false;
        let mut seen_fingerprints: HashSet<u64> = HashSet::default();
        seen_fingerprints.insert(self.fingerprint());
        // Whether the diagram was settled since its last sweep: its properties, and so its
        // relaxed flags, then describe its paths.
        let mut settled = false;
        for _ in 0..max_passes {
            let Some(sweep) = self.sweep(max_width, &mut budget) else {
                return None; // Unsatisfiable: the diagram has been cleared.
            };
            if sweep.stopped.is_some() {
                stopped = sweep.stopped;
                break;
            }
            merged_lossily |= sweep.merged_lossily;
            // A better solution in the diagram tightens the bound, once per sweep (see
            // "Optimisation" in the module documentation).
            if self.improve_bound() {
                stopped = self.settle(&mut budget);
                if self.mdd.is_unsat() {
                    return None;
                }
                if stopped.is_some() {
                    break;
                }
            }
            match self.after_sweep(
                sweep.split,
                merged_lossily,
                &mut seen_fingerprints,
                &mut budget,
            ) {
                AfterSweep::Continue => settled = false,
                AfterSweep::Settled => settled = true,
                AfterSweep::Stop => {
                    settled = true;
                    break;
                }
                AfterSweep::Stopped(reason) => {
                    stopped = Some(reason);
                    break;
                }
                AfterSweep::Unsat => return None,
            }
        }
        // The pass limit ended the loop between two sweeps, before the diagram was settled: the
        // incremental updates of the sweeps leave properties coarser than the paths they
        // summarise, and with them relaxed flags on nodes whose paths all lead to the same state
        // (a diagram whose only path is a solution would not be seen as exact). Settling once
        // makes them follow the paths, as at the end of an unlimited refinement. A refinement
        // stopped by a limit does not settle: it stops.
        if !settled && stopped.is_none() {
            stopped = self.settle(&mut budget);
            if self.mdd.is_unsat() {
                return None;
            }
        }
        // The settled diagram may hold a better solution, whose bound removes more; on an exact
        // diagram, the first one is optimal and this ends after a single round.
        while stopped.is_none() && self.improve_bound() {
            stopped = self.settle(&mut budget);
            if self.mdd.is_unsat() {
                return None;
            }
        }
        // Handover: the readers of a finished diagram walk its listed nodes and edges. A stopped
        // refinement hands over the same way: its diagram is as valid as any other.
        self.force_clean();
        #[cfg(debug_assertions)]
        self.check_invariants();
        stopped
    }

    /// One pass of `refine` over the layers between the root and the sink, from the top: in each
    /// layer that is not full, splits one node, propagates, merges back to `max_width` and
    /// compacts (see [`Compiler::refine_layer`]); then updates the relaxed flags of the layer,
    /// which the next layers read. Checks `budget` after each layer, and stops there if it ran
    /// out. Returns what the pass did, or `None` if the diagram turned out to be unsatisfiable (it
    /// is then cleared).
    pub(super) fn sweep<F: FnMut() -> bool>(
        &mut self,
        max_width: usize,
        budget: &mut Budget<'_, F>,
    ) -> Option<Sweep> {
        let mut sweep = Sweep {
            split: false,
            merged_lossily: false,
            stopped: None,
        };
        let select_heuristic = self.select_heuristic;
        let last = self.mdd.nodes.len() - 1;
        for layer in 1..last {
            let mut stopped_in_layer = None;
            match self.split_heuristic {
                SplitHeuristic::ThenMerge => {
                    // Inactive nodes of previous splits are dropped once per sweep, so the width
                    // check counts the active ones.
                    if self.mdd.number_active_nodes_in_layer(layer) != max_width
                        && let Some(node) = select_heuristic.select_node(self, layer)
                    {
                        sweep.split = true;
                        sweep.merged_lossily |= self.refine_layer(node, max_width)?;
                    }
                }
                SplitHeuristic::UpToWidth(keep) => {
                    // A layer wider than the width (a refinement to a smaller width than before)
                    // cannot be shrunk by splitting: it is merged down first.
                    if self.mdd.number_active_nodes_in_layer(layer) > max_width {
                        sweep.merged_lossily |= self.merge_down(layer, max_width)?;
                    }
                    // Split while the layer has room. A split that adds no node (its new nodes
                    // removed or collapsed by the propagation) ends the layer for this sweep.
                    loop {
                        let active = self.mdd.number_active_nodes_in_layer(layer);
                        if active >= max_width {
                            break;
                        }
                        let Some(node) = select_heuristic.select_node(self, layer) else {
                            break;
                        };
                        sweep.split = true;
                        self.split_up_to_width(node, max_width - active, keep)?;
                        // Between two splits the diagram is consistent too.
                        stopped_in_layer = budget.exceeded(self.mdd.active_nodes);
                        if stopped_in_layer.is_some()
                            || self.mdd.number_active_nodes_in_layer(layer) <= active
                        {
                            break;
                        }
                    }
                }
            }
            self.update_exactness(layer);
            // Between two layers the diagram is consistent: the place to stop. The flags of the
            // layers below are then brought up to date as the rest of the sweep would have.
            if let Some(reason) =
                stopped_in_layer.or_else(|| budget.exceeded(self.mdd.active_nodes))
            {
                sweep.stopped = Some(reason);
                for below in layer + 1..last {
                    self.update_exactness(below);
                }
                break;
            }
        }
        self.update_exactness(last);
        // The split layers were compacted as they went; what filtering and merging left
        // elsewhere is collected here once it is a sizeable part of the diagram.
        self.clean();
        Some(sweep)
    }

    /// Splits `node`, propagates the change, collapses its layer and merges it back to at most
    /// `max_width` nodes, then compacts the layer. Returns whether a lossy merge was needed, or
    /// `None` if the diagram turned out to be unsatisfiable (it is then cleared).
    pub(super) fn refine_layer(&mut self, node: NodeIndex, max_width: usize) -> Option<bool> {
        let layer = node.layer();
        let new_nodes = self.split_node(node);
        for &new_node in &new_nodes {
            self.mdd[new_node].set_property_flag();
        }
        let deepest_touched = self.update_top_down(layer);
        for &new_node in &new_nodes {
            self.mdd[new_node].set_property_flag();
        }
        self.update_bottom_up(deepest_touched);
        if self.lost_root_or_sink() {
            self.unsat();
            return None;
        }
        // Merge the equivalent nodes, then the others down to the width.
        let merged = self.collapse(layer);
        self.repair_after_merges(&merged);
        let merged = self.merge_layer(layer, max_width);
        let merged_lossily = !merged.is_empty();
        self.repair_after_merges(&merged);
        if self.lost_root_or_sink() {
            self.unsat();
            return None;
        }
        // The split pushed one row per new node into every property table of the layer: compact
        // the layer now and give that memory back.
        self.compact_around(layer);
        Some(merged_lossily)
    }

    /// Merges `layer` down to `max_width` nodes with the merge heuristic, repairs and compacts it.
    /// Returns whether it merged anything, or `None` if the diagram turned out to be
    /// unsatisfiable (it is then cleared).
    pub(super) fn merge_down(&mut self, layer: usize, max_width: usize) -> Option<bool> {
        let merged = self.merge_layer(layer, max_width);
        let merged_lossily = !merged.is_empty();
        self.repair_after_merges(&merged);
        if self.lost_root_or_sink() {
            self.unsat();
            return None;
        }
        self.compact_around(layer);
        Some(merged_lossily)
    }

    /// The split of [`SplitHeuristic::UpToWidth`]: splits `node` with room for `room` more nodes
    /// in its layer (see [`Compiler::split_node_up_to`]), propagates the change, collapses the
    /// layer and compacts it. Returns `None` if the diagram turned out to be unsatisfiable (it is
    /// then cleared).
    pub(super) fn split_up_to_width(
        &mut self,
        node: NodeIndex,
        room: usize,
        keep: KeepHeuristic,
    ) -> Option<()> {
        let layer = node.layer();
        let nodes = self.split_node_up_to(node, room, keep);
        for &node in &nodes {
            self.mdd[node].set_property_flag();
        }
        let deepest_touched = self.update_top_down(layer);
        for &node in &nodes {
            self.mdd[node].set_property_flag();
        }
        self.update_bottom_up(deepest_touched);
        if self.lost_root_or_sink() {
            self.unsat();
            return None;
        }
        let merged = self.collapse(layer);
        self.repair_after_merges(&merged);
        if self.lost_root_or_sink() {
            self.unsat();
            return None;
        }
        self.compact_around(layer);
        Some(())
    }

    /// Splits `node` with room for `room` more nodes in its layer, and returns the nodes it leaves
    /// (the original first). Its parent edges are grouped into classes by the properties they
    /// bring, as [`Compiler::split_node`] does. If every class but the first fits in the room,
    /// each of them gets a new node, as in `split_node`. Otherwise `room` classes, chosen by
    /// `keep`, get a new node, and the others stay on `node`, which becomes their relaxed
    /// remainder. A new node gets a copy of every active child edge of `node`; the parent edges of
    /// its class are moved onto it. The properties of the new nodes and of `node` are not
    /// recomputed here: the caller flags them and propagates.
    pub(super) fn split_node_up_to(
        &mut self,
        node: NodeIndex,
        room: usize,
        keep: KeepHeuristic,
    ) -> Vec<NodeIndex> {
        let layer = node.layer();
        let parent_edges: Vec<EdgeIndex> = self.mdd.active_parents(node).collect();
        // The classes, in the order of their first edge, each with its edges in order.
        let mut classes: Vec<Vec<EdgeIndex>> = vec![];
        let mut by_hash = FxHashMap::<u64, Vec<usize>>::default();
        for &edge in &parent_edges {
            let hash = self.through_edge_hash(edge, layer);
            let candidates = by_hash.get(&hash).cloned().unwrap_or_default();
            let existing = candidates
                .into_iter()
                .find(|&class| self.same_through_edge(classes[class][0], edge, layer));
            match existing {
                Some(class) => classes[class].push(edge),
                None => {
                    by_hash.entry(hash).or_default().push(classes.len());
                    classes.push(vec![edge]);
                }
            }
        }
        let mut nodes = vec![node];
        if classes.len() < 2 || room == 0 {
            return nodes;
        }
        let moved: Vec<usize> = if classes.len() - 1 <= room {
            (1..classes.len()).collect()
        } else {
            let mut chosen = match keep {
                KeepHeuristic::MostParents => {
                    let mut order: Vec<usize> = (0..classes.len()).collect();
                    // Stable: the earlier class first on a tie.
                    order.sort_by_key(|&class| std::cmp::Reverse(classes[class].len()));
                    order.truncate(room);
                    order
                }
                KeepHeuristic::SpreadStates => {
                    let ranking = self.rank_classes(&classes, layer);
                    spread_ranks(classes.len(), room)
                        .into_iter()
                        .map(|rank| ranking[rank])
                        .collect()
                }
            };
            chosen.sort_unstable();
            chosen
        };
        let outgoing: Vec<(NodeIndex, ValueIndex)> = self
            .mdd
            .active_children(node)
            .map(|edge| (self.mdd[edge].to(), self.mdd[edge].assignment()))
            .collect();
        for class in moved {
            let new_node = self.add_node(layer);
            nodes.push(new_node);
            for &(child, value) in &outgoing {
                self.add_edge(layer, new_node, child, value);
            }
            for &edge in &classes[class] {
                let from = self.mdd[edge].from();
                let value = self.mdd[edge].assignment();
                self.add_edge(layer - 1, from, new_node, value);
                self.mdd.deactivate_edge(edge);
            }
        }
        let kept: Vec<EdgeIndex> = self.mdd.active_parents(node).collect();
        self.mdd[node].keep_only_parent_edges(&kept);
        nodes
    }

    /// The classes of parent edges of a node of `layer` (each given by its edges, the first
    /// standing for all), ranked as [`MergeHeuristic::StateSimilarity`] ranks nodes: by the keys
    /// of the top-down properties they bring, lexicographically, the earlier class first on a tie.
    /// Their bottom-up properties are left out: they are those of the node for every class.
    fn rank_classes(&mut self, classes: &[Vec<EdgeIndex>], layer: usize) -> Vec<usize> {
        let keys: Vec<Vec<f64>> = classes
            .iter()
            .map(|class| {
                let mut key = vec![];
                self.through_edge_keys(class[0], layer, &mut key);
                key
            })
            .collect();
        let mut ranking: Vec<usize> = (0..classes.len()).collect();
        ranking.sort_by(|&a, &b| {
            keys[a]
                .iter()
                .zip(&keys[b])
                .map(|(x, y)| x.total_cmp(y))
                .find(|order| order.is_ne())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ranking
    }

    /// Appends to `out` the keys of the merge heuristic of the top-down properties that the parent
    /// edge `edge` brings to a node of `layer`, in the order of `order_keys` (a shared property
    /// once).
    fn through_edge_keys(&mut self, edge: EdgeIndex, layer: usize, out: &mut Vec<f64>) {
        for kind in &mut self.groups {
            group!(mut kind, |group| group
                .through_edge(&self.mdd, edge, layer, false));
        }
        for key in &self.order_keys[layer] {
            if key.properties == KeyedProperties::BottomUp {
                continue;
            }
            group!(&self.groups[key.group], |group| group
                .push_scratch_order_key(layer, key.live, out));
        }
    }

    /// Decides whether `refine` goes on after a sweep that split something (`split`), given
    /// whether a lossy merge happened during this call and the fingerprints seen so far.
    ///
    /// While nodes are split and the diagram is new, it goes on. When nothing more is split, or
    /// the diagram comes back to one seen before (going in circles), it settles: settling tightens
    /// what the incremental updates left coarse, and finer properties can allow more splits. So
    /// it goes on if settling gave a new diagram, which the fingerprint detects even when only
    /// properties changed, unless it was going in circles or a lossy merge happened (the diagram
    /// then keeps moving without settling).
    pub(super) fn after_sweep<F: FnMut() -> bool>(
        &mut self,
        split: bool,
        merged_lossily: bool,
        seen_fingerprints: &mut HashSet<u64>,
        budget: &mut Budget<'_, F>,
    ) -> AfterSweep {
        let cycled = split && !seen_fingerprints.insert(self.fingerprint());
        if split && !cycled {
            return AfterSweep::Continue;
        }
        let stopped = self.settle(budget);
        if self.mdd.is_unsat() {
            return AfterSweep::Unsat;
        }
        if let Some(reason) = stopped {
            return AfterSweep::Stopped(reason);
        }
        if cycled || merged_lossily || !seen_fingerprints.insert(self.fingerprint()) {
            AfterSweep::Stop
        } else {
            AfterSweep::Settled
        }
    }

    /// Recomputes every property from the paths the diagram holds now, removes the edges they
    /// invalidate, until no more is removed, and collapses the nodes that became alike. If the
    /// diagram turns out to be unsatisfiable, clears it.
    ///
    /// The incremental updates of `refine` do not follow every change: an edge removed above a
    /// node, for instance, does not make the properties below it recomputed, so they can stay
    /// coarser than the paths they summarise (never finer, which would lose solutions). The
    /// diagram is then still a valid relaxation, but a looser one than its properties allow:
    /// settling makes them exact again.
    ///
    /// It may tighten properties without removing a node or an edge, and tighter properties can
    /// make a node splittable again; so `refine` does not judge by the size of the diagram whether
    /// settling changed something, but by its fingerprint, which hashes the properties too.
    ///
    /// `budget` is checked after each propagation pass: if it ran out, the passes stop there and
    /// the rest (collapsing, cleaning, the flags) is done all the same, and the reason is
    /// returned.
    pub(super) fn settle<F: FnMut() -> bool>(
        &mut self,
        budget: &mut Budget<'_, F>,
    ) -> Option<StopReason> {
        let mut stopped = None;
        let active_edges = |compiler: &Self| -> usize {
            compiler
                .mdd
                .edges
                .iter()
                .flatten()
                .filter(|edge| edge.is_active())
                .count()
        };
        loop {
            let edges = active_edges(self);
            self.propagate_constraints();
            if self.lost_root_or_sink() {
                self.unsat();
                return None;
            }
            if active_edges(self) == edges {
                break;
            }
            // Between two passes the diagram is consistent, only looser than the fix point.
            stopped = budget.exceeded(self.mdd.active_nodes);
            if stopped.is_some() {
                break;
            }
        }
        self.clean();
        for layer in 1..self.mdd.nodes.len() - 1 {
            let merged = self.collapse(layer);
            self.repair_after_merges(&merged);
        }
        if self.lost_root_or_sink() {
            self.unsat();
            return None;
        }
        self.clean();
        for layer in 0..self.mdd.nodes.len() {
            self.update_exactness(layer);
        }
        stopped
    }

    /// Sets the relaxed flag of the nodes of `layer` from their top-down properties and the flags
    /// of their parents, which must be up to date.
    pub(super) fn update_exactness(&mut self, layer: usize) {
        for index in 0..self.mdd.nodes[layer].len() {
            let node = NodeIndex(layer, index);
            if !self.mdd[node].is_active() {
                continue;
            }
            // Nothing is decided after the sink, so the states of its paths do not matter.
            let is_sink = layer == self.mdd.nodes.len() - 1;
            let single_state = self
                .groups
                .iter()
                .all(|kind| group!(kind, |group| group.single_state(layer, index)));
            let relaxed = layer != 0
                && (self
                    .mdd
                    .active_parents(node)
                    .any(|edge| self.mdd[self.mdd[edge].from()].is_relaxed())
                    || (!is_sink && !single_state));
            self.mdd[node].set_relaxed(relaxed);
        }
    }

    /// True if splitting `node` would separate paths that its properties mix: it has at least two
    /// parent edges and, for some constraint, they do not all bring the same top-down property.
    /// The heuristic that selects the node to split only chooses among these. A node whose
    /// parents agree, or that has a single parent, gains nothing from a split: its copies would
    /// have the same properties, and `collapse` would merge them back.
    pub(crate) fn is_splittable(&mut self, node: NodeIndex) -> bool {
        if self.mdd[node].number_parents() < 2 {
            return false;
        }
        // Only the live properties count (see "Live properties"). The
        // first active parent seeds the constraint's comparison buffer, the others are compared
        // against it through the tables' two scratch properties: this allocates nothing.
        let mut seeded = false;
        for i in 0..self.mdd[node].number_listed_parents() {
            let edge = self.mdd[node].parent_edge_at(i);
            if !self.mdd[edge].is_active() {
                continue;
            }
            let mut differs = false;
            for kind in &mut self.groups {
                group!(mut kind, |group| {
                    if !seeded {
                        group.through_edge(&self.mdd, edge, node.layer(), true);
                    } else {
                        group.through_edge(&self.mdd, edge, node.layer(), false);
                        differs |= !group.scratches_agree(node.layer());
                    }
                });
            }
            if seeded && differs {
                return true;
            }
            seeded = true;
        }
        false
    }

    /// Splits `node` by the top-down property its parent edges bring, and returns the nodes it
    /// leaves (the original first). Parent edges that bring the same property, for every
    /// constraint live at the node's layer, form a class; the class of the first active
    /// parent edge stays on the original node, and every other class gets one new node with a copy
    /// of every active child edge of the original. Each parent edge but the first is deactivated
    /// and replaced by a new edge, with the same value, into its class's node. The properties of
    /// the new nodes are not computed here: they start at the identity, and the caller must flag
    /// them and propagate.
    ///
    /// One node per class rather than per parent edge: the copies of a class would get equal
    /// top-down properties, and the same children so equal bottom-up ones, so `collapse` would
    /// merge them right back, but only after each had been pushed into the table of every
    /// constraint, propagated and merged. The diagram is the same as with one copy per parent
    /// edge followed by `collapse`: the class nodes come in the order the first copy of each
    /// class would have, and every node lists its edges in the order the merges would have
    /// left them (see "Refinement" in the module documentation). This follows the refinement of
    /// Hadžić et al. (CP 2008), which splits a node by the equivalence classes of its incoming
    /// partial assignments.
    pub(super) fn split_node(&mut self, node: NodeIndex) -> Vec<NodeIndex> {
        let mut nodes = vec![node];
        let NodeIndex(layer, _) = node;
        // Snapshot the active parent edges: the list also holds deactivated ones waiting for
        // `clean`, and it is rewritten below.
        let parent_edges: Vec<EdgeIndex> = self.mdd.active_parents(node).collect();
        let Some(&first) = parent_edges.first() else {
            return nodes;
        };
        let outgoing_assignments = self
            .mdd
            .active_children(node)
            .map(|edge| (self.mdd[edge].to(), self.mdd[edge].assignment()))
            .collect::<Vec<(NodeIndex, ValueIndex)>>();
        // The classes found so far: the hash of the property their edges bring, an edge of the
        // class to compare with, and the node that receives them. The first is the original's.
        let mut classes: Vec<(u64, EdgeIndex, NodeIndex)> =
            vec![(self.through_edge_hash(first, layer), first, node)];
        let mut by_hash = FxHashMap::<u64, Vec<usize>>::default();
        by_hash.entry(classes[0].0).or_default().push(0);
        // Same order as one copy per edge: from the last parent edge to the second.
        for &edge in parent_edges.iter().skip(1).rev() {
            let hash = self.through_edge_hash(edge, layer);
            let candidates = by_hash.get(&hash).cloned().unwrap_or_default();
            let existing = candidates
                .into_iter()
                .find(|&class| self.same_through_edge(classes[class].1, edge, layer));
            let target = match existing {
                Some(class) => classes[class].2,
                None => {
                    let new_node = self.add_node(layer);
                    nodes.push(new_node);
                    for (child, outgoing_assignment) in outgoing_assignments.iter().copied() {
                        self.add_edge(layer, new_node, child, outgoing_assignment);
                    }
                    by_hash.entry(hash).or_default().push(classes.len());
                    classes.push((hash, edge, new_node));
                    new_node
                }
            };
            let from = self.mdd[edge].from();
            let assignment = self.mdd[edge].assignment();
            self.add_edge(layer - 1, from, target, assignment);
            self.mdd.deactivate_edge(edge);
        }
        // The original keeps its first parent edge, then the new edges of its class in the order
        // they were made (the deactivated ones are dropped from its list).
        let kept: Vec<EdgeIndex> = self.mdd.active_parents(node).collect();
        debug_assert_eq!(kept.first(), Some(&first));
        self.mdd[node].keep_only_parent_edges(&kept);
        nodes
    }

    /// Writes into the scratch property of each constraint live at `layer` the
    /// property that the parent edge `edge` (into `layer`) brings to its child, and returns a hash
    /// of them all. Two edges that bring equal properties have equal hashes.
    pub(super) fn through_edge_hash(&mut self, edge: EdgeIndex, layer: usize) -> u64 {
        // Only a bucket: the class is confirmed by `same_through_edge`, so a fast hash is enough.
        let mut hasher = FxHasher::default();
        for kind in &mut self.groups {
            group!(mut kind, |group| {
                group.through_edge(&self.mdd, edge, layer, false);
                group.hash_scratch(layer, &mut hasher);
            });
        }
        hasher.finish()
    }

    /// True if the parent edges `a` and `b` (into `layer`) bring equal properties for every
    /// constraint live at `layer`, as `collapse` compares them.
    pub(super) fn same_through_edge(&mut self, a: EdgeIndex, b: EdgeIndex, layer: usize) -> bool {
        self.groups.iter_mut().all(|kind| {
            group!(mut kind, |group| {
                group.through_edge(&self.mdd, a, layer, true);
                group.through_edge(&self.mdd, b, layer, false);
                group.scratches_agree(layer)
            })
        })
    }
}
