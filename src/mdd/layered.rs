//! [`LayeredMdd`]: the diagram as the [`Compiler`] builds and changes it.
//!
//! # Meaning
//!
//! While it compiles, the compiler splits, merges and filters nodes and edges, and needs to reach
//! the parents and the children of any node in O(1), to delete in O(1) and to renumber a layer
//! now and then. A [`LayeredMdd`] stores the diagram for that. Once the compilation is done, the
//! compiler turns it into an [`Mdd`], laid out for reading (see [`Mdd`]), and drops it: nothing
//! outside the compiler reads a [`LayeredMdd`].
//!
//! # How it works
//!
//! `nodes[l]` holds the nodes of layer `l` and `edges[l]` the edges from layer `l` to layer
//! `l + 1`, each labelled with a value of the variable `order[l]`. The last layer holds the sink.
//! Each node lists the edges that enter it and those that leave it. The fields are visible to the
//! rest of the `mdd` module, which builds and reads them.
//!
//! A diagram has these properties, which the compiler relies on:
//!
//! - the layers are numbered from the root's (0) to the sink's, and `number_layers` counts the
//!   sink's layer (one more than the number of variables);
//! - the root is the only node of layer 0 and the sink the only node of the last layer, so they
//!   are always `NodeIndex(0, 0)` and `NodeIndex(last_layer, 0)`;
//! - an unsatisfiable diagram holds nothing: it has no layer at all, and has neither root nor sink;
//! - while the compiler works, deactivated nodes and edges may wait for `clean` (see
//!   `Compiler::clean`); the compiler cleans before it makes an [`Mdd`] of the diagram, whose
//!   nodes and edges are then all active, each edge going from a layer to the next one.

use super::*;
use crate::modelling::*;

use std::sync::Arc;

/// A decision diagram of the solutions of some constraints of a problem, as the [`Compiler`]
/// builds and refines it. See the [module documentation](self).
pub(crate) struct LayeredMdd {
    /// The problem whose variables and values the diagram speaks about.
    pub(super) problem: Arc<Problem>,
    /// Nodes of the diagram.
    pub(super) nodes: Vec<Vec<Node>>,
    /// Edges of the diagram.
    pub(super) edges: Vec<Vec<Edge>>,
    /// Variable branched on at each layer.
    pub(super) order: Vec<VariableIndex>,
    /// Active and stale (deactivated, waiting for `clean`) nodes. The compiler compacts only
    /// when the stale ones pay for it; see `Compiler::clean`.
    pub(super) active_nodes: usize,
    /// Deactivated nodes not yet dropped by a clean.
    pub(super) stale_nodes: usize,
    /// Active edges; same purpose as the node counters.
    pub(super) active_edges: usize,
    /// Deactivated edges not yet dropped by a clean; the walks of the folds pay for these.
    pub(super) stale_edges: usize,
}

impl LayeredMdd {
    /// A diagram of `number_layers` variables with every layer empty, and one more (the sink's).
    /// The order is empty: the builder sets it before it adds any edge.
    pub(super) fn with_layers(problem: Arc<Problem>, number_layers: usize) -> Self {
        Self {
            problem,
            nodes: vec![vec![]; number_layers + 1],
            edges: vec![vec![]; number_layers],
            order: vec![],
            active_nodes: 0,
            stale_nodes: 0,
            active_edges: 0,
            stale_edges: 0,
        }
    }

    /// A diagram made of the given nodes and edges, with no order and an empty problem, to test
    /// the code that reads diagrams on shapes that the compiler never produces.
    #[cfg(test)]
    pub(crate) fn from_parts(nodes: Vec<Vec<Node>>, edges: Vec<Vec<Edge>>) -> Self {
        let active_nodes = nodes.iter().map(|layer| layer.len()).sum();
        let active_edges = edges.iter().map(|layer| layer.len()).sum();
        Self {
            problem: Arc::new(Problem::default()),
            nodes,
            edges,
            order: vec![],
            active_nodes,
            stale_nodes: 0,
            active_edges,
            stale_edges: 0,
        }
    }

    /// Turns the diagram into the unsatisfiable one: no layer, no node, no edge and no order.
    pub(super) fn clear(&mut self) {
        self.nodes.clear();
        self.edges.clear();
        self.order.clear();
        self.active_nodes = 0;
        self.stale_nodes = 0;
        self.active_edges = 0;
        self.stale_edges = 0;
    }

    /// Number of layers, the sink's included; 0 for an unsatisfiable diagram.
    pub(crate) fn number_layers(&self) -> usize {
        self.nodes.len()
    }

    /// Number of nodes in `layer`.
    pub(crate) fn number_nodes_in_layer(&self, layer: usize) -> usize {
        self.nodes[layer].len()
    }

    /// `true` if the MDD is unsat. An unsat MDD has been cleared, so it has no nodes.
    pub(crate) fn is_unsat(&self) -> bool {
        self.number_layers() == 0
    }

    /// Returns the root of the MDD. Panics if the MDD is unsat.
    pub(crate) fn root(&self) -> NodeIndex {
        assert!(!self.is_unsat(), "an unsatisfiable diagram has no root");
        NodeIndex(0, 0)
    }

    /// Returns the sink of the MDD. Panics if the MDD is unsat.
    pub(crate) fn sink(&self) -> NodeIndex {
        assert!(!self.is_unsat(), "an unsatisfiable diagram has no sink");
        NodeIndex(self.number_layers() - 1, 0)
    }

    /// Iterates over the nodes of `layer`.
    pub(crate) fn nodes_in_layer(&self, layer: usize) -> impl Iterator<Item = NodeIndex> + '_ {
        (0..self.number_nodes_in_layer(layer)).map(move |index| NodeIndex(layer, index))
    }

    /// Number of variables branched on, which is the number of layers but the sink's.
    #[cfg(test)]
    pub(crate) fn number_decisions(&self) -> usize {
        self.order.len()
    }

    /// The problem this diagram was compiled from.
    #[cfg(test)]
    pub(crate) fn problem(&self) -> &Problem {
        &self.problem
    }

    /// The variable branched on at `layer`. Panics if `layer` is the sink's layer or beyond, or if
    /// the diagram is unsatisfiable (it then has no layers).
    pub(crate) fn decision_at_layer(&self, layer: usize) -> VariableIndex {
        self.order[layer]
    }

    /// The number of active nodes of `layer`: those it lists, but the ones removed since the last
    /// compaction.
    pub(crate) fn number_active_nodes_in_layer(&self, layer: usize) -> usize {
        self.nodes[layer]
            .iter()
            .filter(|node| node.is_active())
            .count()
    }

    /// The active edges entering `node`, in the order it lists them.
    pub(crate) fn active_parents(&self, node: NodeIndex) -> impl Iterator<Item = EdgeIndex> + '_ {
        self[node]
            .iter_parents()
            .filter(move |&edge| self[edge].is_active())
    }

    /// The active edges leaving `node`, in the order it lists them.
    pub(crate) fn active_children(&self, node: NodeIndex) -> impl Iterator<Item = EdgeIndex> + '_ {
        self[node]
            .iter_children()
            .filter(move |&edge| self[edge].is_active())
    }

    /// Deactivates `edge`: updates the active-edge counts of both of its endpoints and moves one
    /// edge from the active to the stale counter. The edge stays listed by its endpoints until the
    /// next compaction drops it, so unlinking costs O(1); traversals that must see only live edges
    /// filter on `is_active`. Does nothing if the edge is already deactivated.
    pub(crate) fn deactivate_edge(&mut self, edge: EdgeIndex) {
        if !self[edge].is_active() {
            return;
        }
        let (from, to) = (self[edge].from(), self[edge].to());
        self[edge].deactivate();
        self[from].lose_child_edge();
        self[to].lose_parent_edge();
        self.active_edges -= 1;
        self.stale_edges += 1;
    }

    /// Deactivates `node`, moving one node from the active to the stale counter.
    pub(crate) fn deactivate_node(&mut self, node: NodeIndex) {
        if !self[node].is_active() {
            return;
        }
        self[node].deactivate();
        self.active_nodes -= 1;
        self.stale_nodes += 1;
    }
}

impl std::ops::Index<EdgeIndex> for LayeredMdd {
    type Output = Edge;

    fn index(&self, index: EdgeIndex) -> &Self::Output {
        &self.edges[index.layer()][index.position()]
    }
}

impl std::ops::IndexMut<EdgeIndex> for LayeredMdd {
    fn index_mut(&mut self, index: EdgeIndex) -> &mut Self::Output {
        &mut self.edges[index.layer()][index.position()]
    }
}

impl std::ops::Index<NodeIndex> for LayeredMdd {
    type Output = Node;

    fn index(&self, index: NodeIndex) -> &Self::Output {
        &self.nodes[index.layer()][index.position()]
    }
}

impl std::ops::IndexMut<NodeIndex> for LayeredMdd {
    fn index_mut(&mut self, index: NodeIndex) -> &mut Self::Output {
        &mut self.nodes[index.layer()][index.position()]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::constraints::all_different;
    use crate::mdd::heuristics::*;
    use crate::mdd::{Compiler, Node};
    use crate::modelling::Problem;
    use std::sync::Arc;

    #[test]
    fn deactivating_an_edge_updates_the_counts_of_both_endpoints_and_is_idempotent() {
        let mut mdd = compiled(false);
        // The root of the all-different chain has one edge per value; take the first.
        let root = mdd.root();
        let edge = mdd[root].iter_children().next().unwrap();
        let child = mdd[edge].to();
        let (parents_before, children_before) =
            (mdd[child].number_parents(), mdd[root].number_children());
        mdd.deactivate_edge(edge);
        assert_eq!(mdd[root].number_children(), children_before - 1);
        assert_eq!(mdd[child].number_parents(), parents_before - 1);
        // The edge is still listed, but no longer active or counted twice.
        assert!(!mdd[edge].is_active());
        assert_eq!(mdd[root].number_listed_children(), children_before);
        mdd.deactivate_edge(edge);
        assert_eq!(mdd[root].number_children(), children_before - 1);
        assert_eq!(mdd[child].number_parents(), parents_before - 1);
    }

    fn compiled(unsat: bool) -> LayeredMdd {
        let mut problem = Problem::default();
        let domain = if unsat { vec![0] } else { vec![0, 1, 2] };
        let vars = problem.add_variables(3, domain);
        let c = all_different(&mut problem, vars);
        let mut compiler = Compiler::new(
            Arc::new(problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
                ..CompilationHeuristic::default()
            },
            &[c],
        );
        compiler.refine(usize::MAX, usize::MAX);
        compiler.into_layered()
    }

    /// A diagram of one variable with two values, with `roots` nodes in the first layer.
    pub(crate) fn structure_with_roots(roots: usize) -> LayeredMdd {
        let mut nodes: Vec<Vec<Node>> = vec![(0..roots).map(|_| Node::new(0, false)).collect()];
        nodes.push(vec![Node::new(1, true)]);
        LayeredMdd::from_parts(nodes, vec![vec![]])
    }

    /// A diagram of two variables whose nodes are given by `relaxed` (`[layer 1, layer 2]`, two
    /// nodes in each) and whose edges are `R -> Z (0), R -> W (1)` in the first layer,
    /// `Z -> C (0), W -> E (0)` in the second and `C -> sink (0), E -> sink (1)` in the third,
    /// where `Z`, `W` are the nodes of layer 1 and `C`, `E` those of layer 2. The sink lists `C`
    /// first.
    pub(crate) fn fork(relaxed: [[bool; 2]; 2]) -> LayeredMdd {
        let node = |layer: usize, _index: usize, relaxed: bool| Node::new(layer, relaxed);
        let mut nodes = vec![
            vec![node(0, 0, false)],
            vec![node(1, 0, relaxed[0][0]), node(1, 1, relaxed[0][1])],
            vec![node(2, 0, relaxed[1][0]), node(2, 1, relaxed[1][1])],
            vec![node(3, 0, true)],
        ];
        let links = [
            (NodeIndex(0, 0), NodeIndex(1, 0), 0),
            (NodeIndex(0, 0), NodeIndex(1, 1), 1),
            (NodeIndex(1, 0), NodeIndex(2, 0), 0),
            (NodeIndex(1, 1), NodeIndex(2, 1), 0),
            (NodeIndex(2, 0), NodeIndex(3, 0), 0),
            (NodeIndex(2, 1), NodeIndex(3, 0), 1),
        ];
        let mut edges: Vec<Vec<Edge>> = vec![vec![]; 3];
        for (from, to, value) in links {
            let edge_index = EdgeIndex(from.layer(), edges[from.layer()].len());
            nodes[from.layer()][from.position()].add_child_edge(edge_index);
            nodes[to.layer()][to.position()].add_parent_edge(edge_index);
            edges[from.layer()].push(Edge::new(from, to, ValueIndex(value)));
        }
        LayeredMdd::from_parts(nodes, edges)
    }

    #[test]
    fn the_counters_follow_the_deactivations() {
        let mut mdd = fork([[false; 2]; 2]);
        assert_eq!((mdd.active_nodes, mdd.stale_nodes), (6, 0));
        assert_eq!((mdd.active_edges, mdd.stale_edges), (6, 0));
        mdd.deactivate_edge(EdgeIndex(0, 0));
        mdd.deactivate_edge(EdgeIndex(0, 0)); // idempotent
        assert_eq!((mdd.active_nodes, mdd.stale_nodes), (6, 0));
        assert_eq!((mdd.active_edges, mdd.stale_edges), (5, 1));
        mdd.deactivate_node(NodeIndex(1, 0));
        assert_eq!((mdd.active_nodes, mdd.stale_nodes), (5, 1));
        assert_eq!((mdd.active_edges, mdd.stale_edges), (5, 1));
    }
}
