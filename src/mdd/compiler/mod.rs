//! The compiler of decision diagrams: every algorithm that builds one and changes it.
//!
//! # How it works.
//!
//! A [`Compiler`] starts from the fully relaxed universe MDD (one node per layer) and tighten it with
//! [`Compiler::refine`] up to a given maximum width.
//! To tighten it, we leverage constraint propagation on the MDD. Each constraint keeps a summary
//! (a [`Property`](crate::constraints::Property)) of the paths that reach a node from the root (top-down properties) and
//! the paths that leave that node to the sink (bottom-up properties).
//! An edge leaving a node can be filtered when the node's properties prove that no feasible path
//! use that edge. For a complete description of the constraints' propagator, see the
//! [`constraint`](crate::constraints) module.
//!
//! The compilation starts from a fully relaxed mdd, with one node per layer, and apply constraint
//! propagation. Then, during refinement, a node is selected for splitting (i.e., it is duplicated
//! and its incoming edges are splited among the copies). Modifying the MDD's topology this way
//! results in modified properties; and constraint propagation can be reapplied once the properties
//! have been updated.
//! If after this split operation the number of nodes in a layer exceed the maximum width, the
//! merge heuristic is applied.
//! This split-and-refine procedure is applied until a fixed point is reached, or the MDD is proven
//! to be unsat.
//!
//! The compiler owns the MDD during compilation. It can be moved out the compiler when compilation
//! is done, and the compiler is then dropped and its memory freed.
//!
//! ## Properties and filtering
//!
//! A property is a small summary that a constraint keeps of a set of paths. The
//! top-down property of a node summarises the paths from the root to it, the bottom-up property
//! the paths from it to the sink. Each is built by folding over the edges around the node:
//! starting from the constraint's identity property, `update` absorbs a parent's top-down
//! property through the edge's value, and `update_backward` a child's bottom-up property. The root
//! starts from the constraint's `empty_property`, the sink from `empty_property_backward`. An
//! edge leaving a node `u` into a node `v` is deactivated as soon as the constraint's
//! `is_assignment_invalid` says, from the top-down property of `u` and the bottom-up property of
//! `v`, that no solution goes through it; the deactivated edges wait, still listed, for the next
//! `clean`. A layer outside the scope of a constraint leaves its
//! properties unchanged.
//!
//! Merging two nodes joins their properties (`merge`): the result describes at least the paths of
//! both, so it accepts more, never less. This is what keeps the diagram a relaxation: a solution
//! is a path that no sound constraint ever removes, and merging only adds paths.
//!
//! ### Live properties
//!
//! A constraint whose scope spans the layers `first` to `last` of the branching order only needs
//! its properties in between: they are *live* at the layers `l` with `first < l <= last`, and
//! stored nowhere else.
//!
//! - Above, at `l <= first`, no path has assigned a variable of the scope yet: the top-down
//!   property is the same on every node (the empty path's at the root, the identity that absorbed
//!   it below), so it is a constant of the constraint, its *entry*. The bottom-up property there
//!   is never read: it would only filter edges above the scope.
//! - Below, at `l > last`, every path has assigned the whole scope, and the edges of the scope have
//!   all been filtered: the top-down property is never read again, and the bottom-up property is
//!   the same on every node (the empty path's at the sink, the identity that absorbed it above),
//!   the constraint's *exit*.
//!
//! Filtering the edges of a scope layer reads the parent's top-down property and the child's
//! bottom-up one; at the first and the last scope layer, the entry and the exit stand in for them.
//!
//! Not storing the properties that are never read also means that the nodes are not told apart by
//! them: two nodes of a layer that differ only in the state of a constraint already settled above,
//! or not started yet, are collapsed, are not split apart, and count as exact. This loses nothing.
//! Merging such nodes only recombines prefixes and suffixes, and the constraint's verdict depends
//! on the prefix alone (settled above) or on the suffix alone (not started), which the merge does
//! not change; every other constraint sees equal properties, which is the condition `collapse`
//! has always used. So a fully refined diagram is still exact, and has fewer nodes; a relaxed one
//! keeps its width for the states that still matter.
//!
//! Only the constraints whose scope contains a layer can filter its edges: a handful against the
//! constraints live there. Each layer keeps the list of those, so the filtering does not walk the
//! row.
//!
//! ### Property layout
//!
//! The properties are grouped by kind of constraint: all the `NotEquals` of the diagram form one
//! group, all its `Regular` another, and so on (a `Group`, at most one per kind). In a group, a
//! layer's properties are one flat vector per direction, with one *row* per node and one entry, a
//! *column*, per constraint of the group live at the layer, or per property that several of them
//! share (see "Shared properties" below); the columns are in the order of the constraints in
//! [`Compiler::new`], a shared one at the place of its first constraint. So everything the compiler does to a node (fold its parents, compare it with
//! another, merge two nodes, copy it in a split) reads and writes rows, in memory order, and a fold
//! over the parents reads each parent's row in order: the diagram's working set stays in the cache.
//! The kind is dispatched once per group, so the loops over a row are monomorphic.
//!
//! The layout does not change the diagram. The folds of different constraints are independent;
//! filtering decides on properties that it does not change, so the set of edges it removes from a
//! node does not depend on the order of the constraints; and the hashes of a node's properties are
//! only compared for equality. The one pass where the order matters, the full bottom-up pass that
//! filters each constraint right after folding it (so the next one folds over fewer children),
//! keeps the order of the constraints, as do the keys of the merge heuristic.
//!
//! ### Shared properties
//!
//! Constraints of a kind that declare the same [`Propagator::shared_summary`] for a direction
//! compute the same property in that direction wherever both store it (law 8 of
//! [`constraints`](crate::constraints)). Their properties in that direction are one column. This
//! is for the binary constraints (see "Binary constraints" in [`constraints`](crate::constraints)):
//! the top-down property of every `NotEquals` on `x`, below the layer of `x`, is the set of values
//! of `x`. On a graph colouring, a layer then stores one property per variable instead of one per
//! edge, about ten times fewer.
//!
//! - **Columns per direction.** A constraint shares its top-down property with the constraints on
//!   its first variable, and its bottom-up one with those on its second, so a row has its own
//!   columns in each direction: `live_down` and `live_up`. Each column is named by its
//!   *representative*, the first constraint that reads it; a shared column is stored at the
//!   layers where one of its constraints is.
//! - **The representative writes, every constraint reads.** The representative starts, resets,
//!   folds and merges the column. A shared column folds the edges of its variable's layer only, and
//!   absorbs elsewhere: at the layer of another constraint's second variable, that constraint
//!   would fold the edge, but its property is no longer stored below that layer, while the shared
//!   one still is for the others. Each constraint filters with the columns it reads (its `Filter`
//!   holds them), tells a single state, and gives its order keys from them (`live_members`).
//! - **The merge heuristic ranks the nodes as without sharing**, with shorter keys. Its keys go
//!   constraint by constraint, top-down then bottom-up; a shared column gives its keys once, at
//!   its first constraint. Every constraint reading it would give the same keys (law 8), and a
//!   lexicographic comparison is decided at the first position where two nodes differ, which is
//!   never the repetition of an earlier entry: the ranking, the merges and the diagram are those
//!   of properties of their own. The tests compile the same problems both ways
//!   (`Compiler::new_without_sharing`) and compare the diagrams.
//! - **The full bottom-up pass folds a shared column once**, at the turn of the first constraint
//!   that reads it. The constraints after it filter with a property folded over children that the
//!   filters in between may have removed since: it can only be looser, so the filtering is sound,
//!   and `settle` repeats the passes until nothing is removed.
//!
//! ## Refinement
//!
//! [`Compiler::refine`] splits nodes whose parents bring different properties (see "Exact and
//! relaxed nodes" below) until none is left or the layers are full. For a fixed `max_width` it is
//! a fix-point loop; one run of its body is a *pass* (a sweep over the layers), and `max_passes`
//! bounds their number:
//!
//! ```text
//! repeat
//!     for each layer 1 .. last - 1 that has fewer than max_width nodes
//!         pick a splittable node of the layer with the select heuristic; skip the layer if none
//!         split it                          (one node per class of incoming edges)
//!         propagate the change              (update_top_down, then update_bottom_up)
//!         collapse                          (exact merge of identical nodes)
//!         merge_layer                       (lossy merge down to max_width nodes)
//!         repair_after_merges               (the nodes around a merge)
//!         update the relaxed flags of the layer
//!     clean                              (once per sweep)
//! until a whole sweep splits nothing, or the diagram repeats an earlier one, or max_passes
//! settle                                    (recompute all properties, tighten)
//! ```
//!
//! With `max_width = usize::MAX` nothing is ever merged lossily and the loop runs until no
//! splittable node is left: the diagram is as exact as the properties allow. With a smaller width the
//! loop stops when every layer is as full as allowed and the nodes left cannot be split without
//! going over it. Splitting then merging can rebuild a diagram that was seen before, which would
//! loop forever; `fingerprint` is a hash of the nodes of each layer (their states and where their
//! edges lead), and the loop stops when one comes back. Then `settle` recomputes every property
//! from scratch, removes the edges they invalidate and collapses the nodes that became alike; if
//! that changed the diagram and no lossy merge was made in this call, the loop starts again, since
//! finer properties can allow more splits. Refining
//! again with a larger width continues from the diagram left by the previous call, so
//! refining with growing widths and ending with `usize::MAX` gives an exact diagram.
//!
//! A refinement stopped by `max_passes` settles too before handing the diagram over. The sweeps
//! update the properties incrementally, which leaves them coarser than the paths they summarise,
//! and the relaxed flags computed from them with them: without settling, a diagram whose only path
//! is a solution could keep relaxed nodes, and its exact path would not be found.
//!
//! ### Splitting up to the width
//!
//! The loop above is [`SplitHeuristic::ThenMerge`], the default. With
//! [`SplitHeuristic::UpToWidth`], a split gives a node only to as many classes of incoming edges
//! as the layer has room for, chosen by the [`KeepHeuristic`]; the other classes stay on the split
//! node, which becomes their relaxed remainder (`split_node_up_to`). Nothing is merged, so the
//! body of the loop becomes:
//!
//! ```text
//!     for each layer 1 .. last - 1
//!         if the layer has more than max_width nodes (a smaller width than before): merge_layer
//!         while the layer has fewer than max_width nodes and a splittable node
//!             split it up to the room of the layer
//!             propagate the change, collapse, repair
//!             stop the layer if the split added no node
//!         update the relaxed flags of the layer
//! ```
//!
//! A new node holds one class, so it is not splittable: each split either fills the layer or
//! leaves the split node with fewer classes, and the inner loop ends. On wide layers this avoids
//! making hundreds of nodes that `merge_layer` would fold straight back (on gcol200-10 at width
//! 100, about 930 per split), and it gives a different diagram. With room for every class it
//! splits as `ThenMerge` does, and with `max_width = usize::MAX` both give the exact diagram.
//!
//! [`Compiler::refine_with`] and [`Compiler::refine_until`] also take limits on time and on the
//! number of nodes, and a function asked whether to stop (see [`CompileLimits`]). They are
//! checked after each layer of a sweep (and after each split of a layer, with `UpToWidth`) and
//! after each propagation pass of `settle`, the points where the diagram is consistent. A refinement that stops there updates the relaxed flags of
//! the layers it did not reach, then hands the diagram over as one that ran to its end would: a
//! valid relaxation, cleaned.
//!
//! ## Exact and relaxed nodes
//!
//! A node is *exact* if every path that reaches it leads to the same state of the constraints
//! and its parents are exact : a node below a relaxed one is reached by paths that the
//! relaxed node mixes. A node that is not exact is *relaxed*, and the diagram is exact if no node
//! is. The state of a node is the top-down property of each constraint live at its layer (see
//! "Live properties"), and "the paths lead to the same state" is
//! [`Propagator::is_single_state`] for each of them.
//! `update_exactness` computes the flag of a layer from the flags of the layer above and from the
//! properties, once the propagation of the layer is done; the root is exact.
//!
//! The node to split is not chosen by this flag. Splitting a node gives each parent edge its own
//! copy, which helps only if the properties that the parents bring differ; a node with a relaxed
//! parent and a single parent edge stays relaxed whatever is done to it. `is_splittable` is true
//! for the nodes whose parents do not all bring the same property.
//!
//! ## Incremental propagation
//!
//! After a split only the neighbourhood of the new nodes can change, so the properties are not
//! recomputed everywhere. The *property flag* of a node says that its properties are out of date.
//! `update_top_down` sweeps the layers downwards from the split layer: in each layer it recomputes
//! the top-down property of the flagged nodes by folding over their parents. If a node did not
//! change it is left alone, and its children are not flagged. If it did, it filters its outgoing
//! edges with the new property (an edge removed may remove nodes in turn, see `remove_node`),
//! flags its children for the next layer and flags itself for the upward pass. The sweep stops at
//! the first layer where nothing changed and returns the deepest layer that did.
//! `update_bottom_up` then sweeps upwards from that layer in the same way: it recomputes the
//! bottom-up property of the flagged nodes from their children, filters their outgoing edges, and
//! flags the parents of a node that changed or was removed. It also stops at the first layer where
//! nothing changed and no node of the next layer is flagged. A property left out of date by this
//! is coarser than the paths it stands for (an edge removed above a node, for instance, is not
//! followed by a recomputation below it).`settle` recomputes everything at the end of `refine`
//! because property finer than its paths would lose solutions: see `repair_after_merges`.
//!
//! ## Merging
//!
//! `collapse` merges, in each layer, the nodes whose top-down and bottom-up properties are all
//! equal. They are interchangeable for every constraint, so the merge loses nothing. Each node
//! is merged into the first node of the layer with the same properties; candidates are found
//! through the row hashes (below) and confirmed by comparing the rows. `merge_layer` is the lossy merge: if the layer has more than `max_width` nodes it
//! asks the merge heuristic for `max_width` groups of nodes and merges each group into its first
//! node. Whether the result is relaxed depends on the states it joins, see below. A merge joins
//! the properties of the nodes it merges, but the nodes below them now hold more paths than their
//! properties say, and the nodes above have a child that holds more: `repair_after_merges`
//! recomputes them, downwards then upwards, before anything is filtered against them.
//!
//! ## Row hashes
//!
//! `collapse` and `fingerprint` need a hash of each node's properties, and a node's properties
//! change far less often than they are hashed. `row_hashes` keeps one per node, next to
//! `mdd.nodes`: the Fx hash of the node's rows in every group, both directions, or
//! `UNKNOWN_HASH` once they may have changed. Every place that writes a row resets it: a fold that
//! reports a change, `merge_nodes`, `add_node`, and the full passes of `propagate_constraints`
//! (which reset them all). The compactions move it with the node. `refresh_row_hashes` computes
//! the unknown ones before they are read, and in debug builds checks the known ones against a
//! fresh computation, so a write that forgets to reset one fails the tests. The hash only picks
//! candidates: `collapse` still compares the rows, so a collision costs a comparison, not a
//! wrong merge.
//!
//! ## Cleaning
//!
//! Nothing is ever deleted while the diagram changes: nodes and edges are deactivated, so that the
//! indices held by the propagation and by the worklists stay valid. Every split adds nodes and
//! edges and every merge or filter leaves dead ones behind, so without care the vectors keep
//! growing. `clean` drops the inactive ones: in each layer between the root and the sink it moves
//! the active nodes to the front, keeping their order, and truncates the vector, doing the same for
//! the properties and the edges, then rewrites every `NodeIndex` and `EdgeIndex` stored in
//! nodes and edges with the new positions.
//!
//! `clean` runs on pressure, not on a schedule: it compacts only once the stale nodes or edges
//! exceed a fraction of the active ones (`CLEAN_FRACTION`, as CUDD collects only past a dead
//! fraction of its node table). Everything skips the stale entries, so leaving them costs walks,
//! not correctness. The points that hand a diagram to readers that walk the listed nodes and
//! edges (`Compiler::new`, the end of `refine`) compact unconditionally.
//!
//! The layer that `refine` has just split and merged is compacted at once by `compact_around`,
//! together with the edges on both sides of it. A split pushes one new node per class of parent
//! edges (up to the width times the domain size) into the layer, and one row per new node into the
//! layer's vectors of every group, and the merges bring the layer back to the width. The
//! vectors are then moved into allocations sized for what is left: truncating keeps the capacity,
//! and shrinking in place leaves holes that the next, larger split cannot reuse, so either way
//! the memory would grow with the largest split each layer ever saw rather than with the live
//! diagram. Compaction keeps the order of nodes and edges, so the compiled diagram does not
//! depend on when it runs.
//!
//! ## Optimisation
//!
//! [`Compiler::with_objective`] compiles the separable objective $f(x) = k + \sum_i c_i(x_i)$ of a
//! problem (see [`Objective`]) with its constraints, as one more constraint, $f(x) \le B$
//! ([`ObjectiveBound`]). Its property is the cheapest partial cost of the paths that reach a node
//! ($g^\downarrow$) or leave it ($g^\uparrow$), and an edge $u \to v$ of cost $c$ is removed when
//! $k + g^\downarrow(u) + c + g^\uparrow(v) > B$. Merging keeps the smaller cost, which is exactly
//! the cheapest cost of the union of the paths, so the property loses nothing in a merge: it
//! does not tell nodes apart ([`Propagator::SHAPES_NODES`]), and the diagram has the nodes it
//! would have without the objective, with fewer edges.
//!
//! **The bound.** $B$ starts unknown (`None`: nothing is filtered). Once per sweep of `refine`,
//! and after its final `settle`, `improve_bound` computes in one pass over the edges the
//! cheapest path of the diagram and the cheapest path of exact nodes (an exact node's parents are
//! exact, so the second stays inside exact nodes), from the edges rather than the properties,
//! which the incremental updates can leave out of date. Each one that satisfies the compiled
//! constraints is a solution; the best becomes the incumbent, and if it costs less than $B$, $B$
//! becomes its cost and the diagram is settled, which filters every edge against the new bound.
//! [`Compiler::set_bound`] lowers $B$ from outside (another solver) the same way. $B$ never goes
//! up, since what a tighter bound removed cannot come back.
//!
//! $B$ is always the cost of a solution (or a bound given from outside), never below the optimum,
//! and the filtering is sound on a relaxed diagram: for a solution $P$ of cost at most $B$ through
//! $u \to v$, the prefix of $P$ reaches $u$ and its suffix leaves $v$, so
//! $g^\downarrow(u) \le$ cost(prefix) and $g^\uparrow(v) \le$ cost(suffix), and the edge's test gives
//! at most $f(P) \le B$. So no optimal solution is ever removed, and the cheapest path of any
//! diagram is a lower bound ([`Compiler::dual_bound`]).
//!
//! **An exact diagram with $B$ the optimum holds exactly the optimal solutions.** Let the diagram
//! be exact (its paths are the solutions) and settled ($g^\downarrow$, $g^\uparrow$ are the exact
//! cheapest costs), with $B = k + $ opt, writing opt for the optimum of $\sum_i c_i$ alone. Every
//! node $w$ is on a solution, so $g^\downarrow(w) + g^\uparrow(w) \ge$ opt. Take a path
//! $r = v_0, e_1, v_1, \dots, e_n, v_n$ = sink of the diagram, and show by induction that
//! $g^\downarrow(v_j) = c(e_1) + \dots + c(e_j)$:
//!
//! 1. $g^\downarrow(v_0) = 0$.
//! 2. $g^\downarrow(v_j) \le g^\downarrow(v_{j-1}) + c(e_j)$: the path through $e_j$ is one of those
//!    the minimum runs over.
//! 3. $e_j$ was kept, so $g^\downarrow(v_{j-1}) + c(e_j) + g^\uparrow(v_j) \le$ opt, and with
//!    $g^\downarrow(v_j) + g^\uparrow(v_j) \ge$ opt this gives
//!    $g^\downarrow(v_j) \ge$ opt $- g^\uparrow(v_j) \ge g^\downarrow(v_{j-1}) + c(e_j)$.
//! 4. 2 and 3 give the equality, and the induction hypothesis the sum.
//!
//! At the sink, the path costs $g^\downarrow(\text{sink})$, the cheapest cost of all, opt: every
//! path left is optimal, and soundness keeps every optimal one. On an exact diagram the cheapest
//! path is a solution, so the first round of `improve_bound` after the refinement sets $B$ to the
//! optimum, and the next settle leaves exactly the optimal solutions. With a larger $B$, every
//! edge left lies on a path of cost at most $B$, but a path left can cost more.
//!
//! The local search does not use any of this: its decomposed diagrams are compiled with
//! [`Compiler::new`], which ignores the objective.
//!
//! ## Unsatisfiability
//!
//! If propagation removes the root or the sink, the constraints have no solution. `Compiler::unsat`
//! then clears every structure, so that an unsatisfiable diagram has no layer at all and
//! `is_unsat` is `number_layers() == 0`.
//!
//! # Layout of the module
//!
//! | File | What it holds |
//! |---|---|
//! | `mod.rs` | this documentation, [`Compiler`], its construction (`new`) and the small accessors |
//! | `kinds.rs` | `for_each_kind!`, from which the `Kind` enum and the `group!` dispatch are generated |
//! | `group.rs` | `Group`: the rows of one kind of constraint, the folds and the filters |
//! | `refinement.rs` | `refine` and its sweeps, splitting, the exactness flags |
//! | `propagation.rs` | the incremental propagation and the full passes |
//! | `merging.rs` | `collapse` and `merge_layer` |
//! | `hashes.rs` | the row hashes and the fingerprint of the diagram |
//! | `compaction.rs` | `clean`, `compact_around`, and the renumbering they share |
//! | `objective.rs` | the bound on the objective, the best solution, the cheapest paths |
//! | `order.rs` | the repair of the branching order for `Regular` |
//! | `check.rs` | `check_invariants`, run after `new` and `refine` in debug builds |
//! | `test_mdd.rs` | the tests of the compiler |
//!
//! The memory these algorithms work on (the nodes and edges, the rows of the groups, the per-layer
//! tables), with figures and a glossary of the words used here (pass, member, column, live,
//! scope, position), is described in the contributors' chapter
//! `docs/contributing/data-structures.md`.
//!
//! # Design notes
//!
//! - **The constraints are copies.** Each constraint keeps state that depends on the branching
//!   order of the diagram it is compiled into (which layers are in its scope), so [`Compiler::new`]
//!   clones the constraints of the problem and gives the clone the order.
//! - **The root and the sink are not stored.** They are the first node of the first layer and of
//!   the last layer; [`Mdd::debug_assert_root_and_sink`] checks that those layers have a single
//!   node.
//! - **The heuristics only choose.** They name the node to split and the groups to merge, and
//!   never change the diagram themselves, so no choice can make it unsound.
//! - **The branching order is repaired, not trusted.** Heuristics know nothing of constraints that
//!   need a specific sequence of variables (`Regular`); `Compiler::new` reorders for them and panics
//!   if two constraints ask for contradictory sequences.
//! - **A diagram is only as exact as its constraints' filtering.** Each constraint documents
//!   what its properties can and cannot detect.
//! - **Two structures for the diagram.** The compiler works on a [`LayeredMdd`], made to be
//!   changed: each node lists its parents and its children, and nodes and edges are deactivated
//!   and compacted. What it hands out ([`Compiler::into_mdd`], and [`Compiler::mdd`] between
//!   two refinements) is an [`Mdd`], made to be read: the children of each node in compressed
//!   sparse rows, and none of what only the compilation needs (the constraints, their
//!   properties, the parents). Counting, sampling, weighted counting, belief propagation and the
//!   loss of the network read the diagram many times and never change it. Keeping the compiler
//!   apart still lets a diagram be refined several times (e.g., with growing widths).

use super::heuristics::*;
use super::*;
use crate::modelling::*;

use rustc_hash::{FxHashMap, FxHasher};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

use crate::constraints::{
    AllDifferent, Among, AtLeast, Disjunctive, Gcc, NotEquals, ObjectiveBound, Propagator, Regular,
    Sum, Table,
};

#[macro_use]
mod kinds;
mod check;
mod compaction;
mod group;
mod hashes;
mod merging;
mod objective;
mod order;
mod propagation;
mod refinement;
#[cfg(test)]
pub mod test_mdd;

use compaction::*;
use group::*;
use hashes::*;
use kinds::*;
use objective::*;
use propagation::*;

pub(crate) use order::enforce_precedence_order;

/// The compilation of some constraints of a problem into a decision diagram, and the state it
/// needs to go on.
pub struct Compiler {
    /// The diagram being built, in the structure that the compilation changes.
    mdd: LayeredMdd,
    /// The diagram as [`Compiler::mdd`] lends it out, laid out for reading: made from `mdd` on
    /// the first call, and dropped by [`Compiler::refine`], which changes `mdd`.
    snapshot: OnceLock<Mdd>,
    /// The constraints compiled in this diagram, grouped by kind, with the properties they keep on
    /// the nodes. They are copies of the problem's constraints: each one keeps the state that
    /// depends on this diagram's variable order (which layers it is in the scope of).
    groups: Vec<Kind>,
    /// For each constraint, in the order given to [`Compiler::new`]: its group in `groups` and its
    /// position in the group.
    locate: Vec<(usize, usize)>,
    /// Per layer, the constraints that the full bottom-up pass visits, in their order: those live
    /// at the layer (whose bottom-up property is folded) and those whose scope contains it (which
    /// filter its edges).
    full_pass: Vec<Vec<ConstraintIndex>>,
    /// Per layer, the properties whose keys the merge heuristic sorts on, in the order of the
    /// constraints (see `order_keys` in `kinds.rs`).
    order_keys: Vec<Vec<OrderKey>>,
    /// Per layer and per node position, the hash of the node's live properties in every group
    /// (both directions), or `UNKNOWN_HASH` if the properties changed since it was computed. Kept
    /// in step with `mdd.nodes`: see "Row hashes" in the module documentation.
    row_hashes: Vec<Vec<u64>>,
    /// The neighbours of the node being propagated, to flag once its edges are filtered. Reused
    /// from node to node, so that the propagation allocates nothing per node.
    neighbours: Vec<NodeIndex>,
    /// Heuristic used to score nodes during merging operation
    merge_heuristic: MergeHeuristic,
    /// Heuristic to select nodes to split
    select_heuristic: SelectHeuristic,
    /// How a node is split: every class then a merge, or up to the room of the layer
    split_heuristic: SplitHeuristic,
    /// The constraints of the problem compiled in this diagram, by index, the objective aside:
    /// a path is a solution if it satisfies them.
    constraints: Vec<ConstraintIndex>,
    /// The bound on the objective and the best solution found, if the objective is compiled (see
    /// [`Compiler::with_objective`]).
    optimisation: Option<Optimisation>,
}

/// A list per layer of the diagram.
type PerLayer<T> = Vec<Vec<T>>;

/// The first and the last layer of the scope of a constraint, or `None` for an empty scope.
type Span = Option<(usize, usize)>;

/// True if a constraint whose scope spans `span` has its properties stored at `layer`: there is a
/// layer of its scope above `layer`, and one at or below it (see "Live properties" in the module
/// documentation).
fn is_live(span: Span, layer: usize) -> bool {
    matches!(span, Some((first, last)) if first < layer && layer <= last)
}

impl Compiler {
    /// Creates the diagram of `constraints` (indices into `problem`) and propagates them once.
    ///
    /// # Panics
    ///
    /// - If a constraint is of a kind the compiler does not know (see `for_each_kind!`), which
    ///   cannot happen for the constraints of this crate.
    /// - If two constraints ask for contradictory sequences of their variables (two `Regular`
    ///   over the same variables in different orders, say): no branching order satisfies both.
    /// - If the heuristic is invalid for `problem`: a `Custom` order that is not a permutation of
    ///   the variables in the scope of `constraints`, or `MostLikely` probabilities that are not a
    ///   distribution over each domain.
    pub fn new(
        problem: Arc<Problem>,
        heuristic: CompilationHeuristic,
        constraints: &[ConstraintIndex],
    ) -> Self {
        Self::build(problem, heuristic, constraints, true, false)
    }

    /// [`Compiler::new`], plus the objective of `problem` if it has one: the diagram then also
    /// keeps the bound $f(x) \le B$ on it, as the constraint [`ObjectiveBound`], and tightens $B$
    /// as it finds solutions (see "Optimisation" in the module documentation). Without an
    /// objective, this is [`Compiler::new`].
    ///
    /// # Panics
    ///
    /// As [`Compiler::new`].
    pub fn with_objective(
        problem: Arc<Problem>,
        heuristic: CompilationHeuristic,
        constraints: &[ConstraintIndex],
    ) -> Self {
        Self::build(problem, heuristic, constraints, true, true)
    }

    /// [`Compiler::new`] with every constraint keeping properties of its own: the reference the
    /// tests compare the shared properties with.
    #[cfg(test)]
    pub(crate) fn new_without_sharing(
        problem: Arc<Problem>,
        heuristic: CompilationHeuristic,
        constraints: &[ConstraintIndex],
    ) -> Self {
        Self::build(problem, heuristic, constraints, false, false)
    }

    /// [`Compiler::new`], with shared properties if `share` is true, and with the objective of
    /// the problem, if it has one, if `objective` is true.
    fn build(
        problem: Arc<Problem>,
        heuristic: CompilationHeuristic,
        constraint_indices: &[ConstraintIndex],
        share: bool,
        objective: bool,
    ) -> Self {
        let CompilationHeuristic {
            ordering,
            merge: merge_heuristic,
            selection: select_heuristic,
            split: split_heuristic,
        } = heuristic;
        merge_heuristic.check(&problem);
        let mut constraints = constraint_indices
            .iter()
            .map(|&constraint| problem[constraint].clone() as Box<dyn Constraint>)
            .collect::<Vec<Box<dyn Constraint>>>();
        // The objective is the last constraint, in a group of its own.
        let objective = problem.objective().filter(|_| objective).cloned();
        if let Some(objective) = &objective {
            constraints.push(Box::new(ObjectiveBound::new(objective)));
        }
        let order = Self::branching_order(&problem, &constraints, &ordering);
        let number_layers = order.len();
        // The constraints learn the order before the first property is created: the properties
        // of some of them (e.g., Table) are built from it.
        for constraint in constraints.iter_mut() {
            constraint.update_variable_ordering(&order);
        }
        // Where each constraint's properties are live, then its group: the kind is known from
        // here on, and the compiler never downcasts again.
        let (spans, full_pass) = Self::spans(&constraints, &order, number_layers);
        let layer_values: Vec<Vec<isize>> = order
            .iter()
            .map(|&variable| problem[variable].iter_domain().collect())
            .collect();
        let mut layer_of = vec![usize::MAX; problem.number_variables()];
        for (layer, &variable) in order.iter().enumerate() {
            layer_of[*variable] = layer;
        }
        let (groups, locate, order_keys) = build_groups(
            constraints,
            &spans,
            &layer_values,
            &layer_of,
            number_layers,
            share,
        );
        let optimisation = objective.map(|objective| {
            let group = locate.last().expect("the objective is a constraint").0;
            Optimisation::new(&problem, &objective, &order, group)
        });
        let mut compiler = Self {
            mdd: LayeredMdd::with_layers(problem, number_layers),
            snapshot: OnceLock::new(),
            groups,
            locate,
            full_pass,
            order_keys,
            row_hashes: vec![Vec::new(); number_layers + 1],
            neighbours: Vec::new(),
            merge_heuristic,
            select_heuristic,
            split_heuristic,
            constraints: constraint_indices.to_vec(),
            optimisation,
        };
        compiler.mdd.order = order;
        compiler.build_width_one_diagram();
        compiler.propagate_constraints();
        if compiler.lost_root_or_sink() {
            compiler.unsat();
            return compiler;
        }
        compiler.force_clean();
        for layer in 0..compiler.mdd.number_layers() {
            compiler.update_exactness(layer);
        }
        #[cfg(debug_assertions)]
        compiler.check_invariants();
        compiler
    }

    /// The variables of the diagram in branching order: those in the scope of some of
    /// `constraints`, ordered by `ordering`, then repaired so that the constraints that need
    /// their variables in a given sequence (`Regular`, `Disjunctive`) get it.
    fn branching_order(
        problem: &Problem,
        constraints: &[Box<dyn Constraint>],
        ordering: &OrderingHeuristic,
    ) -> Vec<VariableIndex> {
        // The union of the scopes, in the order the variables are first met.
        let mut in_scope = vec![false; problem.number_variables()];
        let mut scope = vec![];
        for constraint in constraints {
            for &variable in constraint.scope() {
                if !in_scope[*variable] {
                    scope.push(variable);
                    in_scope[*variable] = true;
                }
            }
        }
        let order = ordering.get_order(problem, &scope);
        enforce_precedence_order(order, constraints)
    }

    /// Fills the empty layers of the diagram with the diagram of width 1: one node per layer, and
    /// an edge for every value of each layer's variable between consecutive nodes. It holds every
    /// assignment, and the first propagation removes what the constraints rule out.
    fn build_width_one_diagram(&mut self) {
        for layer in 0..self.mdd.number_layers() {
            self.add_node(layer);
        }
        for layer in 0..self.mdd.number_layers() - 1 {
            let (source, target) = (NodeIndex(layer, 0), NodeIndex(layer + 1, 0));
            let variable = self.mdd.order[layer];
            for value in (0..self.mdd.problem[variable].domain_size()).map(ValueIndex) {
                self.add_edge(layer, source, target, value);
            }
        }
    }

    /// The constraints whose properties are stored at `layer`, in their order: the live ones
    /// (see "Live properties" in the module documentation).
    #[cfg(test)]
    fn live_constraints(&self, layer: usize) -> Vec<ConstraintIndex> {
        (0..self.locate.len())
            .filter(|&c| {
                let (group, member) = self.locate[c];
                group!(&self.groups[group], |group| group.live_members[layer]
                    .iter()
                    .any(|live| live.member == member as u32))
            })
            .map(ConstraintIndex)
            .collect()
    }

    /// The diagram as it is now. It is a relaxation of the constraints' solutions, tighter after
    /// each [`Compiler::refine`].
    ///
    /// The compiler works on a structure made to be changed; the diagram lent out is laid out for
    /// reading (see [`Mdd`]). It is made on the first call after [`Compiler::new`] or a refinement,
    /// in O(nodes + edges), and kept until the next refinement.
    pub fn mdd(&self) -> &Mdd {
        self.snapshot.get_or_init(|| Mdd::from_layered(&self.mdd))
    }

    /// Gives the diagram away and drops everything that only the compilation needed: the
    /// constraints, their properties, the heuristics and the structure the compilation worked on.
    /// The diagram cannot be refined any more.
    pub fn into_mdd(mut self) -> Mdd {
        match self.snapshot.take() {
            Some(mdd) => mdd,
            None => Mdd::from_layered(&self.mdd),
        }
    }

    /// The diagram in the structure that the compilation changes, for the heuristics and the
    /// tests that look at it.
    pub(crate) fn layered(&self) -> &LayeredMdd {
        &self.mdd
    }

    /// The structure that the compilation worked on, without the compiler, for the tests that
    /// look at it.
    #[cfg(test)]
    pub(crate) fn into_layered(self) -> LayeredMdd {
        self.mdd
    }

    /// Turns the diagram into the unsatisfiable one: nothing is kept, no layer, no node, no edge,
    /// no order and no property, so that [`Mdd::is_unsat`] holds. This is the only place that
    /// decides what an unsatisfiable diagram looks like; call it as soon as the constraints are
    /// found to have no solution.
    fn unsat(&mut self) {
        self.mdd.clear();
        self.row_hashes.clear();
        for kind in &mut self.groups {
            group!(mut kind, |group| group.clear());
        }
    }

    /// Adds a node to `layer` and returns its index. Its properties start at the identity of the
    /// constraints, except those of the root (top-down) and of the sink (bottom-up), which start
    /// at the empty property: the empty path.
    fn add_node(&mut self, layer: usize) -> NodeIndex {
        let index = NodeIndex(layer, self.mdd.nodes[layer].len());
        let node = Node::new(layer, false);
        self.mdd.nodes[layer].push(node);
        self.row_hashes[layer].push(UNKNOWN_HASH);
        self.mdd.active_nodes += 1;

        for kind in &mut self.groups {
            group!(mut kind, |group| group.push_node(layer));
        }
        index
    }

    /// Adds an edge from `from` (in `layer`) to `to` (in the next layer) labelled with the value
    /// `assignment` of the variable of `layer`, and registers it on both endpoints.
    fn add_edge(&mut self, layer: usize, from: NodeIndex, to: NodeIndex, assignment: ValueIndex) {
        let edge_index = EdgeIndex(layer, self.mdd.edges[layer].len());
        self.mdd[from].add_child_edge(edge_index);
        self.mdd[to].add_parent_edge(edge_index);
        let edge = Edge::new(from, to, assignment);
        self.mdd.edges[layer].push(edge);
        self.mdd.active_edges += 1;
    }

    /// True if propagation removed the root or the sink: no path is left, the constraints have
    /// no solution, and the caller must call [`Compiler::unsat`].
    fn lost_root_or_sink(&self) -> bool {
        !self.mdd[self.mdd.root()].is_active() || !self.mdd[self.mdd.sink()].is_active()
    }

    /// Number of constraints compiled in this diagram.
    pub fn number_constraints(&self) -> usize {
        self.locate.len()
    }
}
