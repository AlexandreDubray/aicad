//! Merging nodes: the exact merge of equivalent nodes (`collapse`) and the lossy merge down to the
//! width (`merge_layer`).

use super::*;

impl Compiler {
    /// Merges, in `layer`, the nodes whose top-down and bottom-up properties are all equal. The
    /// merge loses nothing: the nodes are interchangeable for every constraint. Returns the nodes
    /// that took over others, see [`Compiler::merge_nodes`].
    pub(super) fn collapse(&mut self, layer: usize) -> Vec<NodeIndex> {
        self.refresh_row_hashes(layer);
        let active = self.mdd.number_active_nodes_in_layer(layer);
        // The primaries found so far, chained by hash in position order: `first[hash]` is the
        // earliest, `next[k]` the one after `primaries[k]` with the same hash.
        let mut first =
            FxHashMap::<u64, usize>::with_capacity_and_hasher(active, Default::default());
        let mut last: Vec<usize> = Vec::with_capacity(active);
        let mut primaries: Vec<usize> = Vec::with_capacity(active);
        let mut next: Vec<usize> = Vec::with_capacity(active);
        let mut merges: Vec<(NodeIndex, NodeIndex)> = vec![];
        for index in 0..self.mdd.nodes[layer].len() {
            if !self.mdd.nodes[layer][index].is_active() {
                continue;
            }
            let hash = self.row_hashes[layer][index];
            let head = first.get(&hash).copied();
            // The first primary with equal properties, as the first node seen with them.
            let mut candidate = head;
            let mut found = None;
            while let Some(k) = candidate {
                if self.same_nodes(layer, primaries[k], index) {
                    found = Some(primaries[k]);
                    break;
                }
                candidate = (next[k] != usize::MAX).then_some(next[k]);
            }
            match found {
                Some(primary) => merges.push((NodeIndex(layer, index), NodeIndex(layer, primary))),
                None => {
                    let k = primaries.len();
                    primaries.push(index);
                    next.push(usize::MAX);
                    match head {
                        // Append at the end of the chain, so that it stays in position order.
                        Some(h) => {
                            let tail = last[h];
                            next[tail] = k;
                            last[h] = k;
                            last.push(k);
                        }
                        None => {
                            first.insert(hash, k);
                            last.push(k);
                        }
                    }
                }
            }
        }
        let mut merged = vec![];
        for (node, primary_node) in merges {
            merged.extend(self.merge_nodes(node, primary_node));
        }
        merged
    }

    /// True if the nodes at positions `a` and `b` of `layer` have equal live properties in every
    /// group, both directions: they are interchangeable for every constraint.
    pub(super) fn same_nodes(&self, layer: usize, a: usize, b: usize) -> bool {
        self.groups
            .iter()
            .all(|kind| group!(kind, |group| group.same_nodes(layer, a, b)))
    }

    /// Merges the nodes of `layer` that the merge heuristic picks until at most `max_width` remain.
    /// The heuristic is only consulted when the layer has more active nodes than that. Returns the
    /// nodes that took over others, see [`Compiler::merge_nodes`].
    pub(super) fn merge_layer(&mut self, layer: usize, max_width: usize) -> Vec<NodeIndex> {
        let active_nodes = self.mdd.number_active_nodes_in_layer(layer);
        if active_nodes <= max_width {
            return vec![];
        }
        let groups = self.merge_heuristic.group_nodes(self, layer, max_width);
        let mut merged = vec![];
        for group in groups {
            if let Some((&into, froms)) = group.split_first() {
                for &from in froms {
                    merged.extend(self.merge_nodes(from, into));
                }
            }
        }
        merged
    }

    /// Merges `from` into `into`: the parent edges of `from` now enter `into`, its child edges are
    /// moved, dropped or, where `into` has an edge of the same value towards another child, cause
    /// those two children to be merged in turn. The properties are joined and `from` is
    /// deactivated. Whether the result is relaxed is not decided here: see
    /// [`Compiler::update_exactness`]. See the module documentation.
    ///
    /// Returns the nodes that took over others (`into`, and the children merged in turn), which
    /// may have been merged away since: the properties of what lies above and below them are
    /// to be repaired by [`Compiler::repair_after_merges`].
    pub(super) fn merge_nodes(&mut self, from: NodeIndex, into: NodeIndex) -> Vec<NodeIndex> {
        let mut worklist = vec![(from, into)];
        let mut took_over = vec![];
        // Nodes merged away so far, with the node that took them over. An entry of the worklist
        // can name a node that an earlier entry has already absorbed: it is followed to the node
        // that holds its paths now, since merging into a deactivated node would lose them.
        let mut absorbed = FxHashMap::<NodeIndex, NodeIndex>::default();
        while let Some((from, into)) = worklist.pop() {
            let resolve = |mut node: NodeIndex| {
                while let Some(&next) = absorbed.get(&node) {
                    node = next;
                }
                node
            };
            let (from, into) = (resolve(from), resolve(into));
            if from == into {
                continue;
            }
            took_over.push(into);
            for i in 0..self.mdd[from].number_listed_parents() {
                let edge = self.mdd[from].parent_edge_at(i);
                if !self.mdd[edge].is_active() {
                    continue;
                }
                self.mdd[edge].set_to(into);
                self.mdd[into].add_parent_edge(edge);
            }

            let mut existing_children = FxHashMap::<ValueIndex, NodeIndex>::default();
            for i in 0..self.mdd[into].number_listed_children() {
                let edge = self.mdd[into].child_edge_at(i);
                if !self.mdd[edge].is_active() {
                    continue;
                }
                existing_children.insert(self.mdd[edge].assignment(), self.mdd[edge].to());
            }

            for i in 0..self.mdd[from].number_listed_children() {
                let edge = self.mdd[from].child_edge_at(i);
                if !self.mdd[edge].is_active() {
                    continue;
                }
                let assignment = self.mdd[edge].assignment();
                let child = self.mdd[edge].to();
                match existing_children.get(&assignment).copied() {
                    None => {
                        self.mdd[edge].set_from(into);
                        self.mdd[into].add_child_edge(edge);
                        existing_children.insert(assignment, child);
                    }
                    Some(existing_child) if existing_child == child => {
                        self.mdd.deactivate_edge(edge);
                    }
                    Some(existing_child) => {
                        self.mdd.deactivate_edge(edge);
                        worklist.push((child, existing_child));
                    }
                }
            }
            for kind in &mut self.groups {
                group!(mut kind, |group| group.merge_nodes(
                    from.layer(),
                    from.position(),
                    into.position()
                ));
            }
            self.row_hashes[into.layer()][into.position()] = UNKNOWN_HASH;
            self.mdd.deactivate_node(from);
            absorbed.insert(from, into);
        }
        took_over
    }

    /// Appends to `out` the coordinates that place the properties of `node` in the state space
    /// of each compiled constraint: constraint by constraint, the keys of its top-down property,
    /// then of its bottom-up one, a shared property only the first time (see `order_keys` in
    /// `kinds.rs`). Used by `MergeHeuristic::StateSimilarity`.
    pub(crate) fn push_order_keys(&self, node: NodeIndex, out: &mut Vec<f64>) {
        // In the order of the constraints, which is the order the merge heuristic sorts on.
        for key in &self.order_keys[node.layer()] {
            group!(&self.groups[key.group], |group| group.push_order_key(
                node.layer(),
                node.position(),
                key.live,
                key.properties,
                out
            ));
        }
    }
}
