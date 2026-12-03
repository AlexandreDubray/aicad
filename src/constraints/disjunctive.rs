//! `Disjunctive`: a unary resource. The jobs are processed one at a time, in the order given by
//! the scope, and each must respect its release date and its deadline.
//!
//! # Meaning
//!
//! There are $n$ jobs, numbered $0, \dots, n-1$, each with a release date $r_j$, a deadline $d_j$
//! and a duration $p_j \ge 0$. The scope is $x_1, \dots, x_n$, and $x_k$ is the job processed in
//! the $k$-th position. The constraint holds when:
//!
//! - $(x_1, \dots, x_n)$ is a permutation of the jobs, and
//! - processing the jobs in this order, each as early as possible and without interruption,
//!   every job $j$ starts at $s_j = \max(r_j, c_{prev})$ and ends at $c_j = s_j + p_j \le d_j$,
//!   where $c_{prev}$ is the end of the previous job (the first job starts at its release date).
//!
//! This is the permutation model of a unary resource, and it is the natural one for decision
//! diagrams: a layer is a position of the sequence, and an edge is a job. The start times are not
//! variables: they follow from the order. A deadline is a bound on the *completion* time.
//!
//! Optionally, a set of *precedences* $(i, j)$, written $i \ll j$: job $i$ is processed before
//! job $j$ (not necessarily right before). The constraint then also requires that $i$ comes
//! earlier than $j$ in the sequence.
//!
//! Unless there is padding (below), the scope must have exactly one variable per job, and the
//! values of the domains are job numbers. A value that is not a job number $0..n$ is never allowed. A variable may appear only
//! once in the scope, and the three lists must have one entry per variable: [`Disjunctive::new`]
//! panics otherwise, as for a negative duration, and as for a precedence that is not between two
//! different jobs, or that is part of a cycle (a cycle is a mistake of the model, not a
//! constraint to detect). Duplicate precedences are stored once. An empty scope is always
//! satisfied.
//!
//! Optionally, *setup times* $t_{i,j} \ge 0$: when job $j$ is processed right after job $i$, it
//! cannot start before $t_{i,j}$ time units after the end of $i$, so
//! $s_j = \max(r_j, c_i + t_{i,j})$. The first job has no setup. The matrix is given as `n` rows of
//! `n` entries, the diagonal is ignored, and a matrix with no positive entry is the same as none.
//!
//! Optionally, *padding*: the value $n$ is a *dummy job* that fills the end of the sequence, and
//! the scope has any number of variables $k$ (the three lists still have one entry per job). The
//! constraint then holds when:
//!
//! - the sequence is some real jobs, each at most once, followed by dummies (so a dummy is never
//!   followed by a job);
//! - the real jobs, in this order, meet their release dates and deadlines (and setup times), the
//!   dummies taking no time and no setup, so the setup between two real jobs is the one between
//!   them even if they are far apart in the scope; and
//! - each precedence $i \ll j$ holds *if both jobs are in the sequence*.
//!
//! The jobs do not all have to be there: this is a resource that processes some of them, and the
//! other jobs are somewhere else. Which ones are where is up to the other constraints of the
//! model (for instance a [`Gcc`] over the scopes of several resources). A scope longer than the
//! number of jobs is fine and ends with dummies, and one that is shorter is a resource that
//! processes fewer jobs than there are. Without padding, the constraint is the permutation of
//! all the jobs described above, which is stronger and is kept for sequences that contain every
//! job, as in a single resource that must process all of them.
//!
//! # How it compiles
//!
//! A node carries two things, computed top-down (the paths from the root) and bottom-up (the
//! paths to the sink):
//!
//! - **The permutation state**, the pair of sets $(A, S)$ of [`AllDifferent`]: the jobs taken on
//!   all the paths and on some path.
//! - **A time bound**, which differs in the two directions. Top-down, the *earliest completion
//!   time* $e$ of the jobs placed so far, over the paths that reach the node. Bottom-up, the
//!   *latest start time* $l$ of the jobs that remain, over the paths that leave the node. Both are
//!   kept as a pair, the best case (smallest $e$, largest $l$) used to filter, and the worst case
//!   (largest $e$, smallest $l$), which is what tells that all the paths agree.
//! - **With setup times, what is known of the job at the open end of the paths**: the last job
//!   placed (top-down) or the first job still to place (bottom-up). The setup that comes next
//!   depends on it. How much of it a property keeps is the choice of a [`SetupRelaxation`], see
//!   below. Nothing is kept when there is no setup time.
//!
//! ## Property update
//!
//! (Padding is described in its own section below.)
//!
//! Top-down, a node folds its parents: an edge with the job $j$ from a parent whose earliest
//! completion is $e$ gives
//!
//! $$e \otimes j = \max(e, r_j) + p_j$$
//!
//! for the best case and for the worst case, and the node keeps the smallest best case and the
//! largest worst case over its parents. The root has no job yet, $e = -\infty$.
//!
//! Bottom-up, an edge with the job $j$ towards a child whose latest start is $l$ gives
//!
//! $$l \otimes j = \min(l, d_j) - p_j$$
//!
//! and the node keeps the largest best case and the smallest worst case. The sink has no job to
//! place, $l = +\infty$. Out of scope layers copy the property. The sets $(A, S)$ are updated as
//! in [`AllDifferent`].
//!
//! With setup times, the job $i$ at the open end is read to add the setup between it and $j$:
//! $e \otimes j = \max(e + t_{i,j}, r_j) + p_j$ top-down, and
//! $l \otimes j = \min(l - t_{j,k}, d_j) - p_j$ bottom-up, where $k$ is the job at the open end of
//! the child. The root and the sink have no job, so no setup. The job of the child is $j$ itself:
//! the paths that leave an edge with the job $j$ all end with $j$. What happens when the paths of a
//! node do not agree on $i$ or $k$ is the subject of the next section.
//!
//! ## Setup times: the three relaxations
//!
//! When a node merges paths that end with different jobs, its state cannot give *the* setup that
//! comes next. A [`SetupRelaxation`] says what the state keeps instead, from the cheapest and the
//! weakest to the most expensive and the strongest. All of them are exact on a single path, they
//! all keep every solution, and a node is a single state in all of them only if its paths agree
//! on the job at the open end (and on the time), so the true setup of every edge is used in a
//! fully refined diagram: the choice only matters for the nodes of a relaxed diagram, and for the
//! work that the compilation spends on a node.
//!
//! - [`SetupRelaxation::LastJob`] (the default). One integer: the job, or a marker if the paths
//!   disagree. When they disagree, the best case uses the smallest setup that could come after
//!   (or before) $j$ and the worst case the largest, over all the other jobs; they are computed
//!   once, at construction. Merging, hashing and comparing a state is one integer, and the filter
//!   reads one setup in a table. A node that merges two last jobs forgets which ones.
//! - [`SetupRelaxation::LastSet`]. The set of the jobs, one bit each (plus one for the empty
//!   path). When the paths disagree the best case uses the smallest setup over *the jobs of the
//!   set*, and the worst case the largest. Merging is an `or` of $\lceil (n+1)/64 \rceil$ words,
//!   like the permutation state, and the filter walks the set bits, $O(n)$ in the worst case. It
//!   is never weaker than `LastJob`.
//! - [`SetupRelaxation::ArcTimes`]. One time bound per job at the open end (the arc states
//!   $ect_a$ and $lst_a$ of Cire and van Hoeve, sections 4 and 6.3): the best and the worst
//!   completion time of the paths top-down (the best and the worst latest start bottom-up) that
//!   end with each job. The edge test is
//!   $\max(r_j, \min_{i \neq j} (e_i + t_{i,j})) + p_j > \min(d_j, \max_{k \neq j} (l_k - t_{j,k}))$,
//!   which pairs every last job with its own time and not with the best time of the node. It is
//!   never weaker than `LastSet`. A state holds $4(n+1)$ integers, and an update or a test is
//!   $O(n)$. The scalar bounds are kept as well, as the best and the worst of the slots.
//!
//! A node is a single state, in all the relaxations, only when the paths agree on the job. The
//! recommendation is `LastJob` while the diagrams are exact, since nothing weaker or cheaper is
//! lost; `LastSet` or `ArcTimes` pay off when the width is limited and the setups differ a lot
//! between the jobs that a node merges. Nothing is kept, and no instruction of the setup times is
//! executed, when there are no setup times.
//!
//! ## Padding
//!
//! The dummy job is a value of the permutation state like any other, but it may be taken several
//! times: it enters $(A, S)$ as a bit, which then says whether the dummy is on all or on some of
//! the paths, and nothing else of the state changes. Folding an edge with the dummy copies the
//! time bounds and the job at the open end of the parent (the dummy is as if the layer were out of
//! scope) and adds the bit. The filtering of an edge becomes:
//!
//! - **a real job $j$** is removed if it is in $A$ above or below (as before), if the dummy is in
//!   $A$ above (every path above is already padded, and a job cannot follow a dummy), or if
//!   a precedence $i \ll j$ has $i$ in $A$ below (it would come after $j$) or $j \ll k$ has $k$
//!   in $A$ above. The time rule is unchanged;
//! - **the dummy** is removed if some real job is in $A$ below, which would then follow it.
//!
//! The rule on the number of jobs ($|S_{parent} \cup S_{child} \cup \{j\}| < n$) and the Hall sets
//! are turned off, since neither the jobs nor the values of the scope are all different any more.
//! Both are for permutations, and the model has to supply the equivalent: a resource does not
//! know which jobs are on it. A node is a single state when $A = S$, which includes the dummy
//! bit, so two paths that differ by a dummy do not make one state.
//!
//! ## Node merging
//!
//! Merging two nodes merges the sets as in [`AllDifferent`] (intersection of $A$, union of $S$) and
//! takes, for each time bound, the smallest best case and the largest worst case in the top-down
//! direction (resp. the largest and the smallest in the bottom-up one). The part that stands for
//! the job at the open end is merged as its relaxation says (the marker of disagreement, the union
//! of the sets, the slot-wise bounds). The merged node can only be more permissive than each of
//! them, so this is a relaxation.
//!
//! ## Edge filtering
//!
//! An edge with job $j$, between a parent with earliest completion $e$ and a child with latest
//! start $l$, is removed in three cases:
//!
//! 1. the [`AllDifferent`] test says so: $j$ is on all the paths above or below, or there are
//!    too few jobs on some path above, below, or through the edge for the positions of the
//!    sequence (pigeonhole and Hall sets);
//! 2. the jobs that could still be placed are not enough: $|S_{parent} \cup S_{child} \cup \{j\}| < n$,
//!    so some job is on no path through the edge, while every job has to be placed;
//! 3. the time windows cannot be met: the job ends, at best, after the latest moment it may end:
//!
//!    $$\max(e, r_j) + p_j > \min(l, d_j)$$
//!
//!    With setup times, $e$ is replaced by $e + t_{i,j}$ and $l$ by $l - t_{j,k}$, where $i$ and
//!    $k$ are the jobs at the open end of the parent and of the child (the smallest setup that
//!    the relaxation allows if they are not known; with `ArcTimes`, the best pairing of a last
//!    job with its own time).
//!
//! 4. a precedence is broken: some job $i \ll j$ is in no set $S$ of the parent, so no path above
//!    has placed it, or some job $j \ll k$ is in no set $S$ of the child, so no path below will.
//!
//! Rule 3 is exact on a single path, and on an exact node: it is the schedule that is built, and
//! the deadlines of the jobs after the edge are taken into account through $l$. With merged
//! nodes it is a necessary condition only (with setup times, the more so when the jobs at the
//! open ends are not known). Rule 4 is exact as well: on a single path, a job placed
//! before one of its predecessors is caught at the edge that places it. It needs no state of its
//! own, the sets $S$ that the permutation already carries are enough.
//!
//! ## Single state
//!
//! A node is a single state when $A = S$ (all the paths place the same jobs) and each time bound
//! has its best and worst case equal (all the paths give the same time, so the future of the
//! node does not depend on the path). Two paths that place the same jobs in different orders
//! usually end at different times, so this is stricter than for [`AllDifferent`]. With setup
//! times the paths must also agree on the job at the open end: two paths that end at the same
//! time with different last jobs have different futures.
//!
//! # Design notes
//!
//! - **The permutation is embedded, not posted aside.** The time bounds are only meaningful if
//!   the jobs are all different, and the two tests (rule 1 and 2) are what makes the diagram
//!   small. The constraint owns an [`AllDifferent`] over the same scope and delegates to it.
//! - **The scope is read as a sequence.** Like [`Regular`], the variables are branched in the
//!   declared order, which `precedence_edges` forces. A shared structure of the arena therefore
//!   serves any scope with the same jobs.
//! - **Precedences are read from the permutation state.** They cost nothing in the property, so
//!   they do not make nodes harder to merge: they only remove edges, and the structural key holds
//!   them (sorted) next to the jobs. They do not tighten the time bounds, which could use them
//!   (a job cannot start before the end of its predecessors).
//! - **The filtering rules are tried by increasing cost, and share their work.** The time rule
//!   (3) is a few integer operations and comes first. The two permutation rules (1 and 2) read the
//!   same bit and the same union of sets, so [`AllDifferent`] evaluates them in one call. The
//!   precedence rule (4) reads the sets through the bits of the predecessors and successors,
//!   found once at construction, and is skipped when there is no precedence. The order does not
//!   change which edges are removed: an edge goes if any rule says so.
//! - **Time bounds are a single number per node**, not one per job. This is the recurrence of
//!   Hoda et al. and of Cire and van Hoeve without setup times, where the extra condition on the
//!   previous job (the arc rule $val(a) \neq val(a')$) is already implied by the permutation
//!   state.
//! - **Setup times are optional, and so is what they cost.** Everything that they add is behind
//!   one test of an `Option` in the constraint, as for the precedences, so the plain constraint
//!   executes the same instructions as before. The state of a property then holds the part that
//!   its [`SetupRelaxation`] asks for, as an enum whose cheapest case is nothing.
//! - **The relaxation is a parameter, not a decision.** An exact diagram needs none of it: a node
//!   is a single state only if its paths agree on the job at the open end, so the true setup of
//!   every edge is used. What the relaxations differ in is what a node that *merges* last jobs
//!   knows: the cheapest forgets which jobs were merged, the set remembers which, the arcs
//!   remember the time of each. The first costs an integer, the second $O(n/64)$ words to merge
//!   and $O(n)$ to filter, the third $O(n)$ for both. The enum of the state is matched once per
//!   operation, on a variant that is the same for the whole constraint, and the choice is part of
//!   the structural key so that the arena does not share a structure between two relaxations.
//! - **Padding is a flag, so that the permutation model stays what it is.** A sequence that has to
//!   contain every job (a single resource) is a permutation, and its covering rule and Hall sets
//!   are what keep the diagram small. With padding, those rules are not valid, so the flag turns
//!   them off, at construction: the embedded [`AllDifferent`] is built without Hall sets, and the
//!   number of jobs that must be covered is 0, so the same call of the filter serves both models
//!   with no extra branch. The dummy edge is handled in the branch that rejects every value that is
//!   not a job, so it costs nothing to a constraint without padding, and the rules that only padding
//!   and precedences have share the one test that the plain constraint already did for
//!   precedences. The symmetry of dummies is broken by requiring them at the end: free dummies
//!   would make a diagram as many times larger as there are ways to place them.
//! - **The value of the dummy is $n$, not a parameter**, which keeps it out of the key and out of
//!   the domains of the real jobs. The domains of the scope must contain it, and the arena's
//!   nominal domain must have $n + 1$ values.
//! - **Time is an `isize`** and sentinels saturate, so a huge release date or deadline does not
//!   overflow.
//! - **Domains are read once**, by the embedded [`AllDifferent`], so the remarks of that module
//!   apply: shrinking a domain afterwards is fine.
//!
//! # Example
//!
//! ```
//! use aicad::constraints::{Constraint, Disjunctive};
//! use aicad::modelling::*;
//!
//! let mut problem = Problem::default();
//! let vars = problem.add_variables(3, vec![0, 1, 2]);
//! // Job 1 has to end before time 4, so it goes first or second.
//! let disjunctive = Disjunctive::new(
//!     vars.clone(),
//!     vec![0, 0, 0],
//!     vec![10, 4, 10],
//!     vec![3, 2, 2],
//!     None,
//!     None, false,
//!     &problem,
//! );
//!
//! assert!(disjunctive.is_satisfied(&[1, 0, 2]));
//! assert!(!disjunctive.is_satisfied(&[0, 1, 2]));
//!
//! // With the precedence "job 2 before job 1", only [2, 1, 0] is left.
//! let ordered = Disjunctive::new(
//!     vars,
//!     vec![0, 0, 0],
//!     vec![10, 4, 10],
//!     vec![3, 2, 2],
//!     Some(vec![(2, 1)]),
//!     None, false,
//!     &problem,
//! );
//! assert!(!ordered.is_satisfied(&[1, 0, 2]));
//! assert!(ordered.is_satisfied(&[2, 1, 0]));
//! ```
//!
//! # References
//!
//! - A. A. Cire and W.-J. van Hoeve. *Multivalued decision diagrams for sequencing problems.*
//!   Operations Research 61(6), 2013, pp. 1411-1428. The permutation model, the states $All$ and
//!   $Some$, the earliest completion and latest start times and the filtering of precedences
//!   (sections 4, 6.1, 6.2 and 6.3).
//! - S. Hoda, W.-J. van Hoeve and J. N. Hooker. *A systematic approach to MDD-based constraint
//!   programming.* CP 2010, pp. 266-280. The unary resource constraint (section 4.7), from which
//!   the two time bounds are taken.
use super::all_different::{AllDifferent, AllDifferentProperty};
use super::*;
use crate::modelling::VariableIndex;
use rustc_hash::FxHashSet;
use std::sync::Arc;

/// No path has reached the property yet, the neutral element of [`join_job`].
const NO_JOB: u32 = u32::MAX;
/// The empty path: the root (top-down) and the sink (bottom-up). No job, so no setup.
const START: u32 = u32::MAX - 1;
/// The paths of the property do not agree on the job at the open end.
const MANY: u32 = u32::MAX - 2;

/// The job at the open end of the paths of a node that two sets of paths agree on: the common job
/// if they have the same one, and `MANY` if not. `NO_JOB` is neutral. A join, so that merging
/// stays one.
fn join_job(a: u32, b: u32) -> u32 {
    if a == b || b == NO_JOB {
        a
    } else if a == NO_JOB {
        b
    } else {
        MANY
    }
}

/// The setup times of a [`Disjunctive`] and how their relaxation is represented, to give to
/// [`Disjunctive::new`].
///
/// ```
/// use aicad::constraints::{SetupRelaxation, SetupTimes};
///
/// let times = SetupTimes::new(vec![vec![0, 2], vec![1, 0]]);
/// assert_eq!(times.relaxation, SetupRelaxation::LastJob);
/// let times = times.with_relaxation(SetupRelaxation::ArcTimes);
/// assert_eq!(times.relaxation, SetupRelaxation::ArcTimes);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetupTimes {
    /// `matrix[i][j]` is the time that has to pass between the end of job `i` and the start of job
    /// `j` when `j` follows `i`. The diagonal is ignored.
    pub matrix: Vec<Vec<isize>>,
    /// What the states remember about the job at the open end; see [`SetupRelaxation`].
    pub relaxation: SetupRelaxation,
}

impl SetupTimes {
    /// The setup times `matrix`, with the default relaxation ([`SetupRelaxation::LastJob`]).
    pub fn new(matrix: Vec<Vec<isize>>) -> Self {
        Self {
            matrix,
            relaxation: SetupRelaxation::default(),
        }
    }

    /// The same setup times with another relaxation.
    pub fn with_relaxation(mut self, relaxation: SetupRelaxation) -> Self {
        self.relaxation = relaxation;
        self
    }
}

/// The jobs at the open end of the paths of a property, as a bitset over `n + 1` bits: bit `j` for
/// the job `j`, and bit `n` for the empty path. A node with no path has the empty set.
type JobSet = Vec<u64>;

/// Number of words of a [`JobSet`] for `n` jobs.
fn job_set_len(n: usize) -> usize {
    (n + 1).div_ceil(64)
}

/// The slots of the time bounds of [`SetupRelaxation::ArcTimes`], one per job at the open end and
/// one (the last, `n`) for the empty path. A slot that no path reaches holds the neutral element
/// of its merge: best case `isize::MAX` and worst case `isize::MIN` top-down, the reverse
/// bottom-up. A slot is therefore *populated* when its best and worst case are in the order of a
/// real value (`best <= worst` top-down, `best >= worst` bottom-up).
#[derive(Clone, Debug, deepsize::DeepSizeOf)]
struct Arcs {
    /// Top-down, for each last job: the smallest earliest completion time over the paths.
    ect_best: Vec<isize>,
    /// Top-down, for each last job: the largest earliest completion time over the paths.
    ect_worst: Vec<isize>,
    /// Bottom-up, for each first job: the largest latest start time over the paths.
    lst_best: Vec<isize>,
    /// Bottom-up, for each first job: the smallest latest start time over the paths.
    lst_worst: Vec<isize>,
}

impl Arcs {
    /// No path anywhere.
    fn identity(n: usize) -> Self {
        Self {
            ect_best: vec![isize::MAX; n + 1],
            ect_worst: vec![isize::MIN; n + 1],
            lst_best: vec![isize::MIN; n + 1],
            lst_worst: vec![isize::MAX; n + 1],
        }
    }

    /// The empty path, from the root ($-\infty$) and from the sink ($+\infty$).
    fn empty(n: usize) -> Self {
        let mut arcs = Self::identity(n);
        arcs.ect_best[n] = isize::MIN;
        arcs.ect_worst[n] = isize::MIN;
        arcs.lst_best[n] = isize::MAX;
        arcs.lst_worst[n] = isize::MAX;
        arcs
    }

    /// Slot-wise merge, which is a join like the scalar bounds.
    fn merge(&mut self, other: &Self) {
        for (mine, theirs) in self.ect_best.iter_mut().zip(&other.ect_best) {
            *mine = (*mine).min(*theirs);
        }
        for (mine, theirs) in self.ect_worst.iter_mut().zip(&other.ect_worst) {
            *mine = (*mine).max(*theirs);
        }
        for (mine, theirs) in self.lst_best.iter_mut().zip(&other.lst_best) {
            *mine = (*mine).max(*theirs);
        }
        for (mine, theirs) in self.lst_worst.iter_mut().zip(&other.lst_worst) {
            *mine = (*mine).min(*theirs);
        }
    }

    /// Number of slots reached by some path, top-down.
    fn populated_ect(&self) -> usize {
        self.ect_best
            .iter()
            .zip(&self.ect_worst)
            .filter(|(best, worst)| best <= worst)
            .count()
    }

    /// Number of slots reached by some path, bottom-up.
    fn populated_lst(&self) -> usize {
        self.lst_best
            .iter()
            .zip(&self.lst_worst)
            .filter(|(best, worst)| best >= worst)
            .count()
    }

    /// The smallest and the largest time at which `job` can start after the paths of this
    /// top-down state (the completion time of a path plus the setup after its last job), or
    /// `None` if no path can be followed by `job`.
    fn ready(&self, setup: &Setup, job: usize) -> Option<(isize, isize)> {
        let n = setup.n;
        let mut found: Option<(isize, isize)> = None;
        for last in 0..=n {
            let (best, worst) = (self.ect_best[last], self.ect_worst[last]);
            if best > worst || last == job {
                continue;
            }
            let time = if last == n {
                0
            } else {
                setup.times[last * n + job]
            };
            let (best, worst) = (best.saturating_add(time), worst.saturating_add(time));
            found = Some(match found {
                None => (best, worst),
                Some((min, max)) => (min.min(best), max.max(worst)),
            });
        }
        found
    }

    /// The largest and the smallest time at which `job` can end for the paths of this bottom-up
    /// state (the latest start of a path minus the setup before its first job), or `None` if
    /// `job` cannot be followed by any path.
    fn due(&self, setup: &Setup, job: usize) -> Option<(isize, isize)> {
        let n = setup.n;
        let mut found: Option<(isize, isize)> = None;
        for first in 0..=n {
            let (best, worst) = (self.lst_best[first], self.lst_worst[first]);
            if best < worst || first == job {
                continue;
            }
            let time = if first == n {
                0
            } else {
                setup.times[job * n + first]
            };
            let (best, worst) = (best.saturating_sub(time), worst.saturating_sub(time));
            found = Some(match found {
                None => (best, worst),
                Some((max, min)) => (max.max(best), min.min(worst)),
            });
        }
        found
    }
}

/// What a property remembers about the job at the open end of its paths, for the setup time that
/// comes next: nothing without setup times, and otherwise what the [`SetupRelaxation`] says. The
/// variant is the same for all the properties of a constraint.
#[derive(Clone, Debug, deepsize::DeepSizeOf)]
enum Open {
    /// No setup times.
    Nothing,
    /// [`SetupRelaxation::LastJob`]: a job, or one of `NO_JOB`, `START` and `MANY`.
    Job(u32),
    /// [`SetupRelaxation::LastSet`]: the jobs, as bits.
    Set(JobSet),
    /// [`SetupRelaxation::ArcTimes`]: the times of each job.
    Arcs(Box<Arcs>),
}

impl Open {
    /// The state of a property that no path has reached.
    fn identity(setup: &Option<Setup>) -> Self {
        match setup {
            None => Self::Nothing,
            Some(setup) => match setup.relaxation {
                SetupRelaxation::LastJob => Self::Job(NO_JOB),
                SetupRelaxation::LastSet => Self::Set(vec![0; job_set_len(setup.n)]),
                SetupRelaxation::ArcTimes => Self::Arcs(Box::new(Arcs::identity(setup.n))),
            },
        }
    }

    /// The state of the empty path: no job, so no setup.
    fn empty(setup: &Option<Setup>) -> Self {
        match setup {
            None => Self::Nothing,
            Some(setup) => match setup.relaxation {
                SetupRelaxation::LastJob => Self::Job(START),
                SetupRelaxation::LastSet => {
                    let mut set = vec![0; job_set_len(setup.n)];
                    set[setup.n / 64] |= 1 << (setup.n % 64);
                    Self::Set(set)
                }
                SetupRelaxation::ArcTimes => Self::Arcs(Box::new(Arcs::empty(setup.n))),
            },
        }
    }

    /// The two variants are not the same: a bug, since a constraint has a single relaxation.
    fn mismatch() -> ! {
        panic!("Disjunctive: properties with different setup relaxations")
    }

    /// Joins `other` into `self`, which is what merging does.
    fn merge(&mut self, other: &Self) {
        match (self, other) {
            (Self::Nothing, Self::Nothing) => {}
            (Self::Job(mine), Self::Job(theirs)) => *mine = join_job(*mine, *theirs),
            (Self::Set(mine), Self::Set(theirs)) => {
                for (mine, theirs) in mine.iter_mut().zip(theirs) {
                    *mine |= *theirs;
                }
            }
            (Self::Arcs(mine), Self::Arcs(theirs)) => mine.merge(theirs),
            _ => Self::mismatch(),
        }
    }

    /// Whether the paths agree on the job at the open end (and, for the arcs, on the time).
    fn is_single_state(&self) -> bool {
        match self {
            Self::Nothing => true,
            Self::Job(job) => *job != MANY,
            Self::Set(set) => set.iter().map(|word| word.count_ones()).sum::<u32>() <= 1,
            Self::Arcs(arcs) => arcs.populated_ect() <= 1 && arcs.populated_lst() <= 1,
        }
    }

    /// Feeds the state to `hasher`.
    fn hash<H: std::hash::Hasher>(&self, hasher: &mut H) {
        match self {
            Self::Nothing => {}
            Self::Job(job) => hasher.write_u32(*job),
            Self::Set(set) => set.iter().for_each(|word| hasher.write_u64(*word)),
            Self::Arcs(arcs) => {
                for slots in [
                    &arcs.ect_best,
                    &arcs.ect_worst,
                    &arcs.lst_best,
                    &arcs.lst_worst,
                ] {
                    slots.iter().for_each(|time| hasher.write_isize(*time));
                }
            }
        }
    }

    /// Whether the two states are the same.
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Nothing, Self::Nothing) => true,
            (Self::Job(mine), Self::Job(theirs)) => mine == theirs,
            (Self::Set(mine), Self::Set(theirs)) => mine == theirs,
            (Self::Arcs(mine), Self::Arcs(theirs)) => {
                mine.ect_best == theirs.ect_best
                    && mine.ect_worst == theirs.ect_worst
                    && mine.lst_best == theirs.lst_best
                    && mine.lst_worst == theirs.lst_worst
            }
            _ => Self::mismatch(),
        }
    }

    /// Adds to `key` the numbers that describe this state, a fixed count for a constraint.
    fn push_order_key(&self, n: usize, key: &mut Vec<f64>) {
        match self {
            Self::Nothing => {}
            // The jobs are numbered below `n`, and every marker is put after them.
            Self::Job(job) => key.push((*job).min(n as u32) as f64),
            Self::Set(set) => {
                key.push(set.iter().map(|word| word.count_ones()).sum::<u32>() as f64)
            }
            Self::Arcs(arcs) => {
                key.push(arcs.populated_ect() as f64);
                key.push(arcs.populated_lst() as f64);
            }
        }
    }
}

/// Sets the bit `bit` of `set`.
fn set_bit(set: &mut [u64], bit: usize) {
    set[bit / 64] |= 1 << (bit % 64);
}

/// The setup times, and the numbers that the filtering needs when the job at the open end is not
/// known. Built once, shared through [`Jobs`].
#[derive(Clone, Debug, deepsize::DeepSizeOf)]
struct Setup {
    /// How the open end of the paths is represented in the properties.
    relaxation: SetupRelaxation,
    /// Number of jobs.
    n: usize,
    /// `times[i * n + j]` is the setup between `i` and `j` when `j` follows `i`. The diagonal is
    /// 0 and never read in a way that matters (a job is never next to itself).
    times: Vec<isize>,
    /// For each job `j`, the smallest setup that can come right before it.
    min_into: Vec<isize>,
    /// For each job `j`, the largest setup that can come right before it.
    max_into: Vec<isize>,
    /// For each job `j`, the smallest setup that can come right after it.
    min_from: Vec<isize>,
    /// For each job `j`, the largest setup that can come right after it.
    max_from: Vec<isize>,
}

impl Setup {
    /// `times` is the matrix, `n` rows of `n` entries, flattened row by row, with a zero diagonal.
    fn new(n: usize, times: Vec<isize>, relaxation: SetupRelaxation) -> Self {
        let others = |job: usize, of_row: bool| -> Vec<isize> {
            (0..n)
                .filter(|&other| other != job)
                .map(|other| {
                    if of_row {
                        times[job * n + other]
                    } else {
                        times[other * n + job]
                    }
                })
                .collect()
        };
        let extreme = |values: Vec<isize>, largest: bool| -> isize {
            let found = if largest {
                values.into_iter().max()
            } else {
                values.into_iter().min()
            };
            found.unwrap_or(0)
        };
        let min_into = (0..n).map(|j| extreme(others(j, false), false)).collect();
        let max_into = (0..n).map(|j| extreme(others(j, false), true)).collect();
        let min_from = (0..n).map(|j| extreme(others(j, true), false)).collect();
        let max_from = (0..n).map(|j| extreme(others(j, true), true)).collect();
        Self {
            relaxation,
            n,
            times,
            min_into,
            max_into,
            min_from,
            max_from,
        }
    }

    /// The smallest setup before `job`, given the job at the open end of the paths above it.
    fn before_min(&self, last: u32, job: usize) -> isize {
        match last {
            NO_JOB | START => 0,
            MANY => self.min_into[job],
            last => self.times[last as usize * self.n + job],
        }
    }

    /// The largest setup before `job`, given the job at the open end of the paths above it.
    fn before_max(&self, last: u32, job: usize) -> isize {
        match last {
            NO_JOB | START => 0,
            MANY => self.max_into[job],
            last => self.times[last as usize * self.n + job],
        }
    }

    /// The smallest setup after `job`, given the job at the open end of the paths below it.
    fn after_min(&self, job: usize, first: u32) -> isize {
        match first {
            NO_JOB | START => 0,
            MANY => self.min_from[job],
            first => self.times[job * self.n + first as usize],
        }
    }

    /// The largest setup after `job`, given the job at the open end of the paths below it.
    fn after_max(&self, job: usize, first: u32) -> isize {
        match first {
            NO_JOB | START => 0,
            MANY => self.max_from[job],
            first => self.times[job * self.n + first as usize],
        }
    }

    /// The smallest (or the largest) of the values `time(i)` over the jobs `i` of `set` other
    /// than `job`, where the bit `n` is the empty path, whose setup is 0. A set with no such job
    /// gives 0: no setup is assumed, which keeps every bound safe.
    fn over_set(
        &self,
        set: &[u64],
        job: usize,
        largest: bool,
        time: impl Fn(usize) -> isize,
    ) -> isize {
        let mut found: Option<isize> = None;
        for (index, &word) in set.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let other = index * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if other == job {
                    continue;
                }
                let value = if other == self.n { 0 } else { time(other) };
                found = Some(match found {
                    None => value,
                    Some(best) if largest => best.max(value),
                    Some(best) => best.min(value),
                });
            }
        }
        found.unwrap_or(0)
    }

    /// The smallest (or the largest) setup before `job`, given the set of the jobs at the open
    /// end of the paths above it.
    fn set_before(&self, set: &[u64], job: usize, largest: bool) -> isize {
        self.over_set(set, job, largest, |last| self.times[last * self.n + job])
    }

    /// The smallest (or the largest) setup after `job`, given the set of the jobs at the open end
    /// of the paths below it.
    fn set_after(&self, set: &[u64], job: usize, largest: bool) -> isize {
        self.over_set(set, job, largest, |first| self.times[job * self.n + first])
    }
}

/// The data of the jobs, shared by the constraint and by all of its properties.
#[derive(Clone, Debug, deepsize::DeepSizeOf)]
struct Jobs {
    /// Release date of each job.
    release: Vec<isize>,
    /// Deadline (latest completion time) of each job.
    deadline: Vec<isize>,
    /// Duration of each job.
    duration: Vec<isize>,
    /// The precedences `(i, j)` (`i` before `j`), sorted and without duplicates.
    precedences: Vec<(usize, usize)>,
    /// For each job, the jobs that have to come before it.
    predecessors: Vec<Vec<usize>>,
    /// For each job, the jobs that have to come after it.
    successors: Vec<Vec<usize>>,
    /// `predecessors`, as the bits that stand for the jobs in the permutation state (see
    /// `AllDifferent::bit_of`), so that the filtering reads a state without a hash lookup per job.
    predecessor_bits: Vec<Vec<Option<usize>>>,
    /// `successors`, as bits.
    successor_bits: Vec<Vec<Option<usize>>>,
    /// The setup times, if some is positive.
    setup: Option<Setup>,
    /// Whether the value `n` is a dummy job that pads the end of the sequence.
    padding: bool,
    /// The bit of the dummy value in the permutation state, if the dummy is in a domain.
    dummy_bit: Option<usize>,
    /// How many different jobs the filtering may ask for: `n`, or 0 with padding, where the jobs
    /// of the scope are not all placed.
    cover: usize,
    /// Whether the filtering has rules beyond the time windows and the permutation: precedences
    /// or padding. Tested once, at the end, so that the plain constraint stops there.
    extra_rules: bool,
}

/// Per-node state of [`Disjunctive`]: the permutation state of [`AllDifferent`] and the time
/// bounds of the paths that reach the node (top-down, the `ect` fields) or leave it (bottom-up,
/// the `lst` fields). See the [module documentation](self).
///
/// One struct serves both directions, each one touching its own fields only. The fields of the
/// other direction hold the neutral element of their merge, so that merging stays a join.
#[derive(Clone, Debug, deepsize::DeepSizeOf)]
pub struct DisjunctiveProperty {
    /// $(A, S)$: the jobs placed on all, respectively on some, of the paths.
    permutation: AllDifferentProperty,
    /// Top-down: the smallest earliest completion time over the paths (best case).
    ect_best: isize,
    /// Top-down: the largest earliest completion time over the paths (worst case).
    ect_worst: isize,
    /// Bottom-up: the largest latest start time over the paths (best case).
    lst_best: isize,
    /// Bottom-up: the smallest latest start time over the paths (worst case).
    lst_worst: isize,
    /// With setup times only: what is known of the job at the open end of the paths, which is the
    /// last job placed (top-down) or the first job to place (bottom-up).
    open: Open,
}

/// Two properties of the same `Disjunctive` are equal when their permutation state and their time
/// bounds are.
impl PartialEq for DisjunctiveProperty {
    fn eq(&self, other: &Self) -> bool {
        self.permutation == other.permutation
            && self.ect_best == other.ect_best
            && self.ect_worst == other.ect_worst
            && self.lst_best == other.lst_best
            && self.lst_worst == other.lst_worst
            && self.open.eq(&other.open)
    }
}

impl Eq for DisjunctiveProperty {}

impl std::hash::Hash for DisjunctiveProperty {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.permutation, state);
        state.write_isize(self.ect_best);
        state.write_isize(self.ect_worst);
        state.write_isize(self.lst_best);
        state.write_isize(self.lst_worst);
        self.open.hash(state);
    }
}

impl DisjunctiveProperty {
    /// True if no path has contributed to the top-down bounds (the sentinels of the identity).
    fn has_no_ect(&self) -> bool {
        self.ect_best > self.ect_worst
    }

    /// True if no path has contributed to the bottom-up bounds.
    fn has_no_lst(&self) -> bool {
        self.lst_best < self.lst_worst
    }
}

/// The job of an assignment, or `None` if the value is not one of the `n` jobs.
fn job_of(assignment: isize, n: usize) -> Option<usize> {
    usize::try_from(assignment).ok().filter(|&job| job < n)
}

/// The constraint that the scope is a sequence of all the jobs that respects their time windows.
/// See the [module documentation](self) for the semantics and for how it is compiled.
#[derive(Clone, deepsize::DeepSizeOf)]
pub struct Disjunctive {
    /// Scope of the constraint: the variable at position `k` holds the job processed `k`-th.
    variables: Vec<VariableIndex>,
    /// The jobs.
    jobs: Arc<Jobs>,
    /// The permutation part, over the same scope.
    all_different: AllDifferent,
    /// Bitset telling if a layer is in the scope of the constraint. Empty until
    /// `update_variable_ordering` is called, which is how a missing ordering is detected.
    layer_in_scope: Vec<u64>,
}

impl Disjunctive {
    /// Builds the constraint over `variables`, one per job. Job $j$ has release date
    /// `release[j]`, deadline `deadline[j]` (latest completion time) and duration `duration[j]`.
    ///
    /// `precedences` lists pairs `(i, j)` of jobs, `i` having to come before `j`; `None` is no
    /// precedence at all.
    ///
    /// `setup_times` holds the matrix of the setup times, `matrix[i][j]` being the time that has
    /// to pass between the end of `i` and the start of `j` when `j` follows `i`, and the
    /// [`SetupRelaxation`] that tells how the states keep track of the job that the setup depends
    /// on; `None` is no setup time. The diagonal is ignored.
    ///
    /// With `padding`, the value `n` (the number of jobs) is a dummy job that fills the end of the
    /// sequence, and the scope may have any number of variables; without it, the scope has one
    /// variable per job and the sequence is a permutation.
    ///
    /// `problem` is read for the domains of the variables, as in [`AllDifferent::new`].
    ///
    /// # Panics
    ///
    /// If a variable is repeated, if the three lists do not have one entry per job (and, without
    /// padding, per variable), if a duration is negative, if the precedences are not valid (see
    /// [`check_precedences`](Self::check_precedences)), or if the setup times are not valid (see
    /// [`check_setup_times`](Self::check_setup_times)).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        variables: Vec<VariableIndex>,
        release: Vec<isize>,
        deadline: Vec<isize>,
        duration: Vec<isize>,
        precedences: Option<Vec<(usize, usize)>>,
        setup_times: Option<SetupTimes>,
        padding: bool,
        problem: &Problem,
    ) -> Self {
        let distinct: FxHashSet<VariableIndex> = variables.iter().copied().collect();
        if distinct.len() != variables.len() {
            panic!("Disjunctive does not support a variable repeated in its scope");
        }
        // The number of jobs: the scope, in a permutation, and the lists, with padding.
        let n = if padding {
            release.len()
        } else {
            variables.len()
        };
        for (name, list) in [
            ("release", &release),
            ("deadline", &deadline),
            ("duration", &duration),
        ] {
            if list.len() != n {
                if padding {
                    panic!(
                        "Disjunctive: {name} has {} entries for {n} jobs (the length of release)",
                        list.len()
                    );
                }
                panic!(
                    "Disjunctive: {name} has {} entries for a scope of {n} variables",
                    list.len()
                );
            }
        }
        if let Some(job) = duration.iter().position(|&p| p < 0) {
            panic!("Disjunctive: job {job} has a negative duration");
        }
        let mut precedences = precedences.unwrap_or_default();
        if let Err(crate::Error::InvalidArgument(message)) =
            Self::check_precedences(n, &precedences)
        {
            panic!("Disjunctive: {message}");
        }
        precedences.sort_unstable();
        precedences.dedup();
        let setup = setup_times.and_then(
            |SetupTimes {
                 matrix: rows,
                 relaxation,
             }| {
                if let Err(crate::Error::InvalidArgument(message)) =
                    Self::check_setup_times(n, &rows)
                {
                    panic!("Disjunctive: {message}");
                }
                // The matrix without its diagonal, flattened. A matrix with no positive entry is no
                // setup time at all.
                let times: Vec<isize> = (0..n * n)
                    .map(|cell| {
                        if cell / n == cell % n {
                            0
                        } else {
                            rows[cell / n][cell % n]
                        }
                    })
                    .collect();
                times
                    .iter()
                    .any(|&t| t > 0)
                    .then(|| Setup::new(n, times, relaxation))
            },
        );
        let mut all_different = AllDifferent::new(variables.clone(), problem);
        if padding {
            // A value that repeats breaks the Hall sets.
            all_different = all_different.without_hall_sets();
        }
        let dummy_bit = if padding {
            all_different.bit_of(n as isize)
        } else {
            None
        };
        let extra_rules = padding || !precedences.is_empty();
        let mut predecessors = vec![vec![]; n];
        let mut successors = vec![vec![]; n];
        let mut predecessor_bits = vec![vec![]; n];
        let mut successor_bits = vec![vec![]; n];
        for &(before, after) in precedences.iter() {
            predecessors[after].push(before);
            successors[before].push(after);
            predecessor_bits[after].push(all_different.bit_of(before as isize));
            successor_bits[before].push(all_different.bit_of(after as isize));
        }
        Self {
            variables,
            jobs: Arc::new(Jobs {
                release,
                deadline,
                duration,
                precedences,
                predecessors,
                successors,
                predecessor_bits,
                successor_bits,
                setup,
                padding,
                dummy_bit,
                cover: if padding { 0 } else { n },
                extra_rules,
            }),
            all_different,
            layer_in_scope: vec![],
        }
    }

    /// Checks that `precedences` are a valid set of precedences between `n` jobs: each one is
    /// between two different jobs of `0..n`, and together they have no cycle (which no sequence
    /// could respect).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`](crate::Error::InvalidArgument), saying which precedence is wrong.
    pub fn check_precedences(n: usize, precedences: &[(usize, usize)]) -> crate::Result<()> {
        for &(before, after) in precedences {
            if before >= n || after >= n {
                return Err(crate::Error::invalid_argument(format!(
                    "precedences: the precedence ({before}, {after}) names a job that is not in 0..{n}"
                )));
            }
            if before == after {
                return Err(crate::Error::invalid_argument(format!(
                    "job {before} cannot precede itself"
                )));
            }
        }
        // Kahn's algorithm: a cycle is what stays when no job without predecessor is left.
        let mut missing = vec![0usize; n];
        let mut successors = vec![vec![]; n];
        for &(before, after) in precedences {
            missing[after] += 1;
            successors[before].push(after);
        }
        let mut ready: Vec<usize> = (0..n).filter(|&job| missing[job] == 0).collect();
        let mut done = 0;
        while let Some(job) = ready.pop() {
            done += 1;
            for &next in &successors[job] {
                missing[next] -= 1;
                if missing[next] == 0 {
                    ready.push(next);
                }
            }
        }
        if done < n {
            return Err(crate::Error::invalid_argument(
                "the precedences contain a cycle".to_string(),
            ));
        }
        Ok(())
    }

    /// Checks that `setup_times` is a valid matrix of setup times between `n` jobs: `n` rows of
    /// `n` entries, none negative outside of the diagonal (which is ignored).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`](crate::Error::InvalidArgument), saying which entry is wrong.
    pub fn check_setup_times(n: usize, setup_times: &[Vec<isize>]) -> crate::Result<()> {
        if setup_times.len() != n {
            return Err(crate::Error::invalid_argument(format!(
                "setup_times: the setup times have {} rows for {n} jobs",
                setup_times.len()
            )));
        }
        for (i, row) in setup_times.iter().enumerate() {
            if row.len() != n {
                return Err(crate::Error::invalid_argument(format!(
                    "setup_times: row {i} of the setup times has {} entries for {n} jobs",
                    row.len()
                )));
            }
            if let Some(j) = (0..n).find(|&j| j != i && row[j] < 0) {
                return Err(crate::Error::invalid_argument(format!(
                    "setup_times: the setup time from job {i} to job {j} is negative"
                )));
            }
        }
        Ok(())
    }

    /// Number of variables of the scope, which is the number of jobs unless there is padding.
    fn len(&self) -> usize {
        self.variables.len()
    }

    /// Number of jobs.
    fn jobs_count(&self) -> usize {
        self.jobs.release.len()
    }

    /// With padding, the edge of the dummy job: invalid if every path below places a real job,
    /// which would then come after a dummy.
    fn is_dummy_invalid(&self, child: &DisjunctiveProperty) -> bool {
        child.permutation.has_all_besides(self.jobs.dummy_bit)
    }

    /// With padding, the rules of an edge of a real job `job` after the time and the "already
    /// placed" rules: it cannot come after a dummy, and a precedence only binds the jobs that are
    /// placed, so `job` is invalid if a predecessor is placed on every path below it (it would
    /// come after it) or a successor on every path above it.
    fn is_padded_job_invalid(
        &self,
        job: usize,
        parent: &DisjunctiveProperty,
        child: &DisjunctiveProperty,
    ) -> bool {
        parent.permutation.is_all_bit(self.jobs.dummy_bit)
            || self.jobs.predecessor_bits[job]
                .iter()
                .any(|&before| child.permutation.is_all_bit(before))
            || self.jobs.successor_bits[job]
                .iter()
                .any(|&after| parent.permutation.is_all_bit(after))
    }

    /// With setup times, the earliest time at which `job` can start after the paths above (setup
    /// included, but not the release date) and the latest time at which it can end given the
    /// paths below (setup included, but not the deadline). The best case of each relaxation.
    fn setup_window(
        setup: &Setup,
        parent: &DisjunctiveProperty,
        child: &DisjunctiveProperty,
        job: usize,
    ) -> (isize, isize) {
        match (&parent.open, &child.open) {
            (Open::Job(last), Open::Job(first)) => (
                parent.ect_best.saturating_add(setup.before_min(*last, job)),
                child.lst_best.saturating_sub(setup.after_min(job, *first)),
            ),
            (Open::Set(last), Open::Set(first)) => (
                parent
                    .ect_best
                    .saturating_add(setup.set_before(last, job, false)),
                child
                    .lst_best
                    .saturating_sub(setup.set_after(first, job, false)),
            ),
            // A node that no path can follow with this job gets the values that make the edge
            // invalid, as the sentinels of an empty node do.
            (Open::Arcs(last), Open::Arcs(first)) => (
                last.ready(setup, job).map_or(isize::MAX, |(best, _)| best),
                first.due(setup, job).map_or(isize::MIN, |(best, _)| best),
            ),
            _ => Open::mismatch(),
        }
    }
}

impl Constraint for Disjunctive {
    fn structural_key(&self, _problem: &Problem) -> ConstraintShapeKey {
        ConstraintShapeKey::Disjunctive {
            arity: self.len(),
            release: self.jobs.release.clone(),
            deadline: self.jobs.deadline.clone(),
            duration: self.jobs.duration.clone(),
            precedences: self.jobs.precedences.clone(),
            setup_times: self.jobs.setup.as_ref().map(|setup| setup.times.clone()),
            setup_relaxation: self
                .jobs
                .setup
                .as_ref()
                .map(|setup| setup.relaxation)
                .unwrap_or_default(),
            padding: self.jobs.padding,
        }
    }

    fn update_variable_ordering(&mut self, order: &[VariableIndex]) {
        let scope: FxHashSet<VariableIndex> = self.variables.iter().copied().collect();
        self.layer_in_scope = vec![0; order.len() / 64 + 1];
        let mut observed_order: Vec<VariableIndex> = Vec::with_capacity(self.variables.len());
        for (layer, &variable) in order.iter().enumerate() {
            if scope.contains(&variable) {
                // Sets the bit of the layer to 1
                self.layer_in_scope[layer / 64] |= 1 << (layer % 64);
                observed_order.push(variable);
            }
        }
        // `Mdd::new` repairs the heuristic's order to satisfy `precedence_edges` (below) before
        // calling this, so this should be unreachable in practice: it is a safety net.
        if observed_order != self.variables {
            panic!(
                "Disjunctive constraint's variables must keep their declared relative order in the chosen variable ordering"
            );
        }
        self.all_different.update_variable_ordering(order);
    }

    /// The position of a job is the position of its variable in the scope, so the variables must
    /// be branched in the order they were declared in: variable `k` before variable `k+1`.
    fn precedence_edges(&self) -> Vec<(VariableIndex, VariableIndex)> {
        self.variables
            .windows(2)
            .map(|pair| (pair[0], pair[1]))
            .collect()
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
        // `assignment` is indexed by variable index and must cover the scope.
        let n = self.jobs_count();
        // The jobs placed so far, one bit each (on the stack up to 64 jobs). A job is placed
        // once, after its predecessors: that is the permutation and the precedences, checked in
        // one pass that stops at the first fault.
        let mut inline = [0u64; 1];
        let mut heap;
        let placed: &mut [u64] = if n <= 64 {
            &mut inline
        } else {
            heap = vec![0u64; n.div_ceil(64)];
            &mut heap
        };
        let is_placed = |placed: &[u64], job: usize| placed[job / 64] & (1 << (job % 64)) != 0;
        let padding = self.jobs.padding;
        // With padding, a precedence only binds the jobs that are placed, so it is checked on
        // the positions once the sequence is read.
        let has_precedences = !padding && !self.jobs.precedences.is_empty();
        let setup = self.jobs.setup.as_ref();
        let mut previous = None;
        let mut time = isize::MIN;
        let mut padded = false;
        for &variable in self.variables.iter() {
            let value = assignment[*variable];
            let Some(job) = job_of(value, n) else {
                // The dummy job pads the end of the sequence, and nothing else is a job.
                if padding && value == n as isize {
                    padded = true;
                    continue;
                }
                return false;
            };
            if padded
                || is_placed(placed, job)
                || (has_precedences
                    && self.jobs.predecessors[job]
                        .iter()
                        .any(|&before| !is_placed(placed, before)))
            {
                return false;
            }
            placed[job / 64] |= 1 << (job % 64);
            let mut ready = time;
            if let Some(setup) = setup {
                if let Some(previous) = previous {
                    ready = time.saturating_add(setup.times[previous * n + job]);
                }
                previous = Some(job);
            }
            let end = ready
                .max(self.jobs.release[job])
                .saturating_add(self.jobs.duration[job]);
            if end > self.jobs.deadline[job] {
                return false;
            }
            time = end;
        }
        if padding && !self.jobs.precedences.is_empty() {
            return self.jobs.precedences.iter().all(|&(before, after)| {
                // If both are placed, `before` comes first; the sequence has no repeated job.
                let position = |job: usize| {
                    self.variables
                        .iter()
                        .position(|&variable| assignment[*variable] == job as isize)
                };
                match (position(before), position(after)) {
                    (Some(first), Some(second)) => first < second,
                    _ => true,
                }
            });
        }
        true
    }

    fn name(&self) -> &'static str {
        "Disjunctive"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Propagator for Disjunctive {
    type Property = DisjunctiveProperty;
    type Symbol = DisjunctiveSymbol;

    fn symbol(&self, value: isize) -> DisjunctiveSymbol {
        // A value outside every domain is never on an edge of the diagram; it has no bit, and
        // the filtering removes it (it is not a job) before any bit is read.
        DisjunctiveSymbol {
            value,
            bit: self
                .all_different
                .bit_of(value)
                .map_or(u32::MAX, |bit| bit as u32),
        }
    }

    fn identity_property(&self) -> DisjunctiveProperty {
        DisjunctiveProperty {
            permutation: self.all_different.identity(),
            ect_best: isize::MAX,
            ect_worst: isize::MIN,
            lst_best: isize::MIN,
            lst_worst: isize::MAX,
            open: Open::identity(&self.jobs.setup),
        }
    }

    fn set_identity(&self, property: &mut DisjunctiveProperty) {
        self.all_different.set_identity(&mut property.permutation);
        property.ect_best = isize::MAX;
        property.ect_worst = isize::MIN;
        property.lst_best = isize::MIN;
        property.lst_worst = isize::MAX;
        property.open = Open::identity(&self.jobs.setup);
    }

    /// Nothing is placed at the root, which is not before any time ($-\infty$); and nothing
    /// remains at the sink, which is not after any time ($+\infty$). The two bounds that the
    /// other direction would read are not used.
    fn empty_property(&self) -> DisjunctiveProperty {
        DisjunctiveProperty {
            permutation: self.all_different.empty(),
            ect_best: isize::MIN,
            ect_worst: isize::MIN,
            lst_best: isize::MAX,
            lst_worst: isize::MAX,
            open: Open::empty(&self.jobs.setup),
        }
    }

    fn is_assignment_invalid(
        &self,
        parent: &DisjunctiveProperty,
        child: &DisjunctiveProperty,
        layer: usize,
        symbol: DisjunctiveSymbol,
    ) -> bool {
        // A value that is not a job is never allowed, except the dummy job of a padded sequence.
        let Some(job) = job_of(symbol.value, self.jobs_count()) else {
            return !self.jobs.padding || self.is_dummy_invalid(child);
        };

        // The rules are tried from the cheapest to the most expensive, which does not change the
        // answer: the edge is invalid if any of them says so.
        //
        // Rule 3: the job cannot end in time. A node with no path (the sentinels) fails here
        // too: its best end saturates to the largest value, or its latest start is the smallest.
        let mut from = parent.ect_best;
        let mut until = child.lst_best;
        if let Some(setup) = &self.jobs.setup {
            (from, until) = Self::setup_window(setup, parent, child, job);
        }
        let end = from
            .max(self.jobs.release[job])
            .saturating_add(self.jobs.duration[job]);
        if end > until.min(self.jobs.deadline[job]) {
            return true;
        }
        // Rule 1: the job is already placed, or the Hall sets are full.
        // Rule 2: some job would be on no path through the edge, and every job has to be placed.
        // Both read the same bit and the same union of the sets, so they are tested together.
        if self.all_different.is_assignment_invalid_covering(
            &parent.permutation,
            &child.permutation,
            layer,
            symbol.bit,
            self.jobs.cover,
        ) {
            return true;
        }
        // The rules that only some constraints have: padding and precedences.
        if !self.jobs.extra_rules {
            return false;
        }
        if self.jobs.padding {
            return self.is_padded_job_invalid(job, parent, child);
        }
        // Rule 4: a predecessor of the job is on no path above, or a successor is on no path
        // below.
        self.jobs.predecessor_bits[job]
            .iter()
            .any(|&before| !parent.permutation.is_some_bit(before))
            || self.jobs.successor_bits[job]
                .iter()
                .any(|&after| !child.permutation.is_some_bit(after))
    }
    fn update(
        &self,
        property: &mut DisjunctiveProperty,
        parent: &DisjunctiveProperty,
        symbol: DisjunctiveSymbol,
    ) {
        let assignment = symbol.value;
        // An edge that is not a job is removed by the filtering; it contributes nothing, unless
        // it is the dummy job, which takes no time: the bounds and the open job are the parent's.
        let Some(job) = job_of(assignment, self.jobs.release.len()) else {
            if self.jobs.padding && assignment == self.jobs.release.len() as isize {
                self.all_different.update(
                    &mut property.permutation,
                    &parent.permutation,
                    symbol.bit,
                );
                property.ect_best = property.ect_best.min(parent.ect_best);
                property.ect_worst = property.ect_worst.max(parent.ect_worst);
                property.open.merge(&parent.open);
            }
            return;
        };
        self.all_different
            .update(&mut property.permutation, &parent.permutation, symbol.bit);
        let mut best = parent.ect_best;
        let mut worst = parent.ect_worst;
        if let Some(setup) = &self.jobs.setup {
            match (&mut property.open, &parent.open) {
                (Open::Job(mine), Open::Job(last)) => {
                    *mine = join_job(*mine, job as u32);
                    best = best.saturating_add(setup.before_min(*last, job));
                    worst = worst.saturating_add(setup.before_max(*last, job));
                }
                (Open::Set(mine), Open::Set(last)) => {
                    set_bit(mine, job);
                    best = best.saturating_add(setup.set_before(last, job, false));
                    worst = worst.saturating_add(setup.set_before(last, job, true));
                }
                (Open::Arcs(mine), Open::Arcs(last)) => {
                    // The paths that end with `job` are all in its slot, whose bounds are the
                    // ones of the scalars, now computed from the slots of the parent.
                    if let Some((best, worst)) = last.ready(setup, job) {
                        let release = self.jobs.release[job];
                        let duration = self.jobs.duration[job];
                        let best = best.max(release).saturating_add(duration);
                        let worst = worst.max(release).saturating_add(duration);
                        mine.ect_best[job] = mine.ect_best[job].min(best);
                        mine.ect_worst[job] = mine.ect_worst[job].max(worst);
                        property.ect_best = property.ect_best.min(best);
                        property.ect_worst = property.ect_worst.max(worst);
                    }
                    return;
                }
                _ => Open::mismatch(),
            }
        }
        if !parent.has_no_ect() {
            let release = self.jobs.release[job];
            let duration = self.jobs.duration[job];
            property.ect_best = property
                .ect_best
                .min(best.max(release).saturating_add(duration));
            property.ect_worst = property
                .ect_worst
                .max(worst.max(release).saturating_add(duration));
        }
    }

    fn update_backward(
        &self,
        property: &mut DisjunctiveProperty,
        child: &DisjunctiveProperty,
        symbol: DisjunctiveSymbol,
    ) {
        let assignment = symbol.value;
        let Some(job) = job_of(assignment, self.jobs.release.len()) else {
            if self.jobs.padding && assignment == self.jobs.release.len() as isize {
                self.all_different.update_backward(
                    &mut property.permutation,
                    &child.permutation,
                    symbol.bit,
                );
                property.lst_best = property.lst_best.max(child.lst_best);
                property.lst_worst = property.lst_worst.min(child.lst_worst);
                property.open.merge(&child.open);
            }
            return;
        };
        self.all_different.update_backward(
            &mut property.permutation,
            &child.permutation,
            symbol.bit,
        );
        let mut best = child.lst_best;
        let mut worst = child.lst_worst;
        if let Some(setup) = &self.jobs.setup {
            match (&mut property.open, &child.open) {
                (Open::Job(mine), Open::Job(first)) => {
                    *mine = join_job(*mine, job as u32);
                    best = best.saturating_sub(setup.after_min(job, *first));
                    worst = worst.saturating_sub(setup.after_max(job, *first));
                }
                (Open::Set(mine), Open::Set(first)) => {
                    set_bit(mine, job);
                    best = best.saturating_sub(setup.set_after(first, job, false));
                    worst = worst.saturating_sub(setup.set_after(first, job, true));
                }
                (Open::Arcs(mine), Open::Arcs(first)) => {
                    if let Some((best, worst)) = first.due(setup, job) {
                        let deadline = self.jobs.deadline[job];
                        let duration = self.jobs.duration[job];
                        let best = best.min(deadline).saturating_sub(duration);
                        let worst = worst.min(deadline).saturating_sub(duration);
                        mine.lst_best[job] = mine.lst_best[job].max(best);
                        mine.lst_worst[job] = mine.lst_worst[job].min(worst);
                        property.lst_best = property.lst_best.max(best);
                        property.lst_worst = property.lst_worst.min(worst);
                    }
                    return;
                }
                _ => Open::mismatch(),
            }
        }
        if !child.has_no_lst() {
            let deadline = self.jobs.deadline[job];
            let duration = self.jobs.duration[job];
            property.lst_best = property
                .lst_best
                .max(best.min(deadline).saturating_sub(duration));
            property.lst_worst = property
                .lst_worst
                .min(worst.min(deadline).saturating_sub(duration));
        }
    }

    fn merge(&self, property: &mut DisjunctiveProperty, other: &DisjunctiveProperty) {
        self.all_different
            .merge(&mut property.permutation, &other.permutation);
        property.ect_best = property.ect_best.min(other.ect_best);
        property.ect_worst = property.ect_worst.max(other.ect_worst);
        property.lst_best = property.lst_best.max(other.lst_best);
        property.lst_worst = property.lst_worst.min(other.lst_worst);
        property.open.merge(&other.open);
    }

    fn push_order_key(&self, property: &DisjunctiveProperty, out: &mut Vec<f64>) {
        let [all, some] = property.permutation.order_key_parts();
        out.extend([
            all,
            some,
            property.ect_best as f64,
            property.ect_worst as f64,
            property.lst_best as f64,
            property.lst_worst as f64,
        ]);
        property.open.push_order_key(self.jobs.release.len(), out);
    }

    /// $A = S$ and each time bound that holds a value has its two cases equal (see the module
    /// documentation).
    fn is_single_state(&self, property: &DisjunctiveProperty, layer: usize) -> bool {
        self.all_different
            .is_single_state(&property.permutation, layer)
            && (property.has_no_ect() || property.ect_best == property.ect_worst)
            && (property.has_no_lst() || property.lst_best == property.lst_worst)
            && property.open.is_single_state()
    }

    /// The fold of an edge outside the scope leaves alone the bounds of the other direction, which
    /// the identity holds at their sentinels: absorbing into the identity is not a copy.
    const ABSORB_COPIES: bool = false;

    /// The forward fold of an edge outside the scope: the permutation state and the top-down
    /// bounds absorb the parent's, and the bottom-up bounds, which only the other direction
    /// folds, are left alone.
    fn absorb(&self, property: &mut DisjunctiveProperty, parent: &DisjunctiveProperty) {
        self.all_different
            .merge(&mut property.permutation, &parent.permutation);
        property.ect_best = property.ect_best.min(parent.ect_best);
        property.ect_worst = property.ect_worst.max(parent.ect_worst);
        property.open.merge(&parent.open);
    }

    /// The backward fold of an edge outside the scope; see [`Propagator::absorb`].
    fn absorb_backward(&self, property: &mut DisjunctiveProperty, child: &DisjunctiveProperty) {
        self.all_different
            .merge(&mut property.permutation, &child.permutation);
        property.lst_best = property.lst_best.max(child.lst_best);
        property.lst_worst = property.lst_worst.min(child.lst_worst);
        property.open.merge(&child.open);
    }
}

impl Property for DisjunctiveProperty {}

/// The symbol of an edge of a [`Disjunctive`]: its value (the job, or the dummy) and the bit of
/// the value in the permutation state.
#[derive(Clone, Copy, Debug)]
pub struct DisjunctiveSymbol {
    /// The value of the edge.
    value: isize,
    /// The bit of the value in the permutation state (see [`AllDifferent`]).
    bit: u32,
}

#[cfg(test)]
mod test_disjunctive;
