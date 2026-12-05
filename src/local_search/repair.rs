//! Repair of an assignment over MDDs: by belief propagation over the MDDs of the constraints, or
//! along a path of a relaxed MDD of the whole problem.
//!
//! # Meaning
//!
//! A search frees some variables of an assignment and asks for new values for them. [`MddRepair`]
//! gives them values that agree with the constraints: it combines a probability per value and
//! variable, whatever produced it (a trained network, a uniform guess), with belief propagation
//! over the decomposed MDDs of the problem, one per constraint, then takes the value of largest
//! marginal or samples one.
//!
//! [`RelaxedMddRepair`] instead samples the new assignment in a relaxed MDD of the whole problem,
//! of bounded width. The diagram is the sampling space: its paths are the assignments the search
//! may move to, every solution among them. The probabilities are the distribution over that
//! space: each edge weighs the probability of its value, and a path is drawn edge by edge in
//! proportion to those weights. A relaxed MDD without any path proves the problem
//! unsatisfiable.
//!
//! # How it works
//!
//! The decomposed MDDs depend on the problem alone, not on the iteration. [`MddRepair::prepare`]
//! compiles them once per problem before the search, and the search owns the result, a
//! [`Compiled`] per problem, which it hands back to [`MddRepair::repair`] and drops as soon as the
//! problem is solved. The memory of a finished problem is freed at once and the repair itself
//! keeps no state between runs.
//!
//! [`BatchRepair`] holds those for the rows of a batch and repairs all of them in parallel.
//!
//! The relaxed MDDs are prepared the same way, once per distinct problem and in parallel, by
//! [`RelaxedMddRepair::prepare`], and held for a batch by [`BatchRelaxedRepair`]. What a diagram
//! settles is reported by [`BatchRelaxedRepair::proved`] before the search steps the problem: no
//! solution when it has no path, a solution when it has a path of exact nodes. Otherwise each
//! repair weights the edges of each layer with the probabilities of the values of its variable,
//! samples a path and writes its values into the assignment in place.
//!
//! # Design notes
//!
//! - **Sampling follows the rng it is given.** [`MddRepair::repair`] runs for many rows in
//!   parallel, so each row gets its own generator, seeded beforehand; the process-wide one would
//!   make the result depend on the thread schedule. [`RelaxedMddRepair::repair`] samples its
//!   path with the generator of its row too.
//! - **A probability is never zero on the relaxed MDD.** A confident network gives some values a
//!   probability that rounds to 0 in `f32`, and a network may give the variables it was not asked
//!   to change a one-hot distribution on their current value; a node whose edges all lead to such
//!   values would leave nothing to draw, so each weight is at least a small floor. The draw is
//!   then uniform among the edges left.
//! - **The diagram defines the space, the probabilities the distribution.** The repair does not
//!   correct the probabilities, it only restricts them to the paths of the diagram: at each node,
//!   the next value is drawn among the edges that leave it, in proportion to their probabilities.
//!   How much the search explores is therefore set by the distribution: a softer one (a higher
//!   temperature of the network's softmax) spreads the draws over more paths. The wider the
//!   diagram, the fewer of its paths are not solutions.
//! - **A kept variable keeps its value if the path still allows it.** At the layer of a variable
//!   the destroy operator did not free, the path takes the edge of its current value when the
//!   node reached has one, and otherwise draws among the edges left by their probabilities, as
//!   for a free variable. The path is drawn from the root and not conditioned on the kept values,
//!   so a free variable above can lead to such a node. With everything freed, the default, every
//!   value is drawn.
//! - **A repair allocates nothing per row.** The probabilities and the weights of the edges are
//!   written into buffers kept per worker thread, and the path straight into the assignment. The
//!   rows with nothing freed are skipped.
//! - **Compiling a relaxed MDD is the costly part.** Its memory grows with the number of layers,
//!   the width and the number of constraints, and a whole batch is compiled at once: wide
//!   diagrams of large problems need small batches. [`RelaxedMddRepair`] bounds the number of
//!   passes of the refinement and takes [`CompileLimits`]: a compilation stopped by a limit keeps
//!   the diagram built so far, which is still a valid relaxation, so the search goes on with it.
//! - **The copies of a problem share one diagram.** A batch can hold the same problem several
//!   times (several searches on it): both repairs compile each distinct problem once.

use std::collections::HashMap;
use std::sync::Arc;

use indicatif::{ParallelProgressIterator, ProgressBar, ProgressStyle};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;

use super::Proved;

use crate::bp::{BpRounds, belief_propagation};
use crate::mdd::arena::{MddCompilationConfig, compile_constraints};
use crate::mdd::heuristics::{
    CompilationHeuristic, MergeHeuristic, OrderingHeuristic, SelectHeuristic, SplitHeuristic,
};
use crate::mdd::{CompileLimits, CompiledConstraint, Compiler, Mdd, MddArena};
use crate::modelling::{ConstraintIndex, Problem, ValueIndex, VariableIndex};
use crate::sampling::{DecodeMode, argmax, sample_categorical_with};

/// The decomposed MDDs of a problem, one compiled constraint per constraint. The `Arc` is shared
/// by the copies of the same problem in a batch.
pub type Compiled = Arc<Vec<CompiledConstraint>>;

/// Below this many distinct problems, preparing them shows no progress bar: it would finish
/// before it could be read.
const PROGRESS_BAR_MIN_PROBLEMS: usize = 4;

/// `prepare` applied once to each distinct problem of `problems`, in parallel on the worker pool,
/// and shared by every row of the same problem: the same problem can appear several times in a
/// batch, for instance to run several searches on it. Shows a progress bar from
/// [`PROGRESS_BAR_MIN_PROBLEMS`] distinct problems on.
fn prepare_distinct<T: Send + Sync>(
    problems: &[Arc<Problem>],
    prepare: impl Fn(&Arc<Problem>) -> T + Sync,
) -> Vec<Arc<T>> {
    let mut first_of: HashMap<usize, usize> = HashMap::new();
    let mut unique: Vec<&Arc<Problem>> = Vec::new();
    let slots: Vec<usize> = problems
        .iter()
        .map(|problem| {
            *first_of
                .entry(Arc::as_ptr(problem) as usize)
                .or_insert_with(|| {
                    unique.push(problem);
                    unique.len() - 1
                })
        })
        .collect();
    let prepare = |problem: &&Arc<Problem>| Arc::new(prepare(problem));
    let prepared: Vec<Arc<T>> = if unique.len() < PROGRESS_BAR_MIN_PROBLEMS {
        crate::utils::worker_pool().install(|| unique.par_iter().map(prepare).collect())
    } else {
        let progress = ProgressBar::new(unique.len() as u64);
        progress.set_style(
            ProgressStyle::with_template(
                "{msg} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})",
            )
            .expect("hard-coded progress bar template should always be valid"),
        );
        progress.set_message("Compiling MDDs");
        let prepared = crate::utils::worker_pool().install(|| {
            unique
                .par_iter()
                .progress_with(progress.clone())
                .map(prepare)
                .collect()
        });
        progress.finish_and_clear();
        prepared
    };
    slots
        .into_iter()
        .map(|slot| Arc::clone(&prepared[slot]))
        .collect()
}

/// The solution of its problem that a path of exact nodes of `mdd` gives, if it has one: the
/// variables branched on take the values of the path, the others (in no constraint of the
/// diagram) the first value of their domain.
fn exact_solution(mdd: &Mdd) -> Option<Vec<isize>> {
    let (values, variables) = mdd.get_solution()?;
    let problem = mdd.problem();
    let mut solution: Vec<isize> = problem
        .iter_variables()
        .map(|variable| {
            problem[variable]
                .iter_domain()
                .next()
                .expect("a variable has a non-empty domain")
        })
        .collect();
    for (value, variable) in values.into_iter().zip(variables) {
        solution[variable.0] = value;
    }
    Some(solution)
}

/// Repairs assignments along the paths of a relaxed MDD of the whole problem, of at most `width`
/// nodes per layer, weighted by a probability per value and variable.
pub struct RelaxedMddRepair {
    /// The largest number of nodes of a layer of the relaxed MDD.
    pub width: usize,
    /// The most passes of the refinement that compiles it (see [`Compiler::refine`]); `usize::MAX`
    /// refines to the fix point.
    pub max_passes: usize,
    /// Bounds the compilation of each diagram. One that reaches a limit keeps the diagram built so
    /// far, a valid relaxation: see [`CompileLimits`].
    pub limits: CompileLimits,
    /// How the refinement splits nodes (see [`SplitHeuristic`]); [`SplitHeuristic::ThenMerge`]
    /// unless [`with_split`](Self::with_split) says otherwise.
    pub split: SplitHeuristic,
    /// The order of the layers: [`OrderingHeuristic::MinDomMaxLinked`] unless
    /// [`with_ordering`](Self::with_ordering) gives another. A [`OrderingHeuristic::Custom`]
    /// order lists every variable of each problem (see [`check_order`](Self::check_order)); the
    /// variables in no constraint, which have no layer, are skipped.
    pub ordering: OrderingHeuristic,
}

impl RelaxedMddRepair {
    /// The smallest weight a value gets, so that every edge of the relaxed MDD can still be
    /// drawn: a confident network gives some values a probability that rounds to exactly 0 in
    /// `f32`, and a network may give the variables it was not asked to change a one-hot
    /// distribution on their current value.
    pub const MIN_WEIGHT: f64 = 1e-12;

    /// A repair on relaxed MDDs of at most `width` nodes per layer, compiled in at most
    /// `max_passes` passes and within `limits`.
    ///
    /// # Panics
    ///
    /// If `width` or `max_passes` is 0.
    pub fn new(width: usize, max_passes: usize, limits: CompileLimits) -> Self {
        assert!(width >= 1, "the width of a relaxed MDD must be at least 1");
        assert!(max_passes >= 1, "max_passes must be at least 1");
        Self {
            width,
            max_passes,
            limits,
            split: SplitHeuristic::ThenMerge,
            ordering: OrderingHeuristic::MinDomMaxLinked,
        }
    }

    /// The same repair, compiling its diagrams with the split heuristic `split`.
    pub fn with_split(mut self, split: SplitHeuristic) -> Self {
        self.split = split;
        self
    }

    /// The same repair, ordering the layers of its diagrams with `ordering`.
    pub fn with_ordering(mut self, ordering: OrderingHeuristic) -> Self {
        self.ordering = ordering;
        self
    }

    /// Checks that the order of the layers suits `problem`: a [`OrderingHeuristic::Custom`] order
    /// must list each variable of the problem exactly once (`0..number_variables`).
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidArgument`] naming the first variable missing, repeated or out of
    /// range.
    pub fn check_order(&self, problem: &Problem) -> crate::Result<()> {
        let OrderingHeuristic::Custom(order) = &self.ordering else {
            return Ok(());
        };
        let n = problem.number_variables();
        let mut seen = vec![false; n];
        for &variable in order {
            if variable >= n {
                return Err(crate::Error::invalid_argument(format!(
                    "the order of the relaxed MDD lists variable {variable}, but the problem has \
                     {n} variables"
                )));
            }
            if std::mem::replace(&mut seen[variable], true) {
                return Err(crate::Error::invalid_argument(format!(
                    "the order of the relaxed MDD lists variable {variable} twice"
                )));
            }
        }
        if let Some(missing) = seen.iter().position(|&listed| !listed) {
            return Err(crate::Error::invalid_argument(format!(
                "the order of the relaxed MDD does not list variable {missing} (it must list each \
                 of the {n} variables of the problem once)"
            )));
        }
        Ok(())
    }

    /// The order of the layers of the diagram of `problem` over `constraints`: a custom order
    /// keeps only the variables in the scope of some constraint, which have a layer.
    fn ordering_of(&self, problem: &Problem, constraints: &[ConstraintIndex]) -> OrderingHeuristic {
        match &self.ordering {
            OrderingHeuristic::Custom(order) => {
                let mut in_scope = vec![false; problem.number_variables()];
                for &constraint in constraints {
                    for &variable in problem[constraint].scope() {
                        in_scope[variable.0] = true;
                    }
                }
                OrderingHeuristic::Custom(order.iter().copied().filter(|&v| in_scope[v]).collect())
            }
            ordering => ordering.clone(),
        }
    }

    /// The relaxed MDD of `problem`.
    fn compile(&self, problem: &Arc<Problem>) -> Mdd {
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::clone(problem),
            CompilationHeuristic {
                ordering: self.ordering_of(problem, &constraints),
                merge: MergeHeuristic::StateSimilarity,
                selection: SelectHeuristic::Greedy,
                split: self.split,
            },
            &constraints,
        );
        if let Some(reason) = compiler.refine_with(self.width, self.max_passes, &self.limits) {
            log::info!(
                "the relaxed MDD of a problem of {} variables stopped compiling ({reason}): the \
                 search uses the diagram built so far",
                problem.number_variables()
            );
        }
        compiler.into_mdd()
    }

    /// Compiles the relaxed MDD of each distinct problem of `problems` in parallel, one entry per
    /// problem in order; the copies of a problem share their diagram.
    pub fn prepare(&self, problems: &[Arc<Problem>]) -> Vec<Arc<Mdd>> {
        prepare_distinct(problems, |problem| self.compile(problem))
    }

    /// Repairs `assignment`, an assignment of `problem`, in place, with the values of a path of the
    /// relaxed MDD `mdd` of `problem`, sampled with `rng`. `probability(variable, value)` is the
    /// probability of a raw value for a variable, over `0..domain_size`.
    ///
    /// The path is drawn from the root, one layer at a time. At the layer of a variable of `free`,
    /// the edge is drawn among those leaving the node, in proportion to the probabilities of their
    /// values (each at least [`Self::MIN_WEIGHT`]). At the layer of a kept variable, the path takes
    /// the edge of its current value if the node has one, and draws as for a free variable
    /// otherwise.
    ///
    /// Does nothing when nothing is free or the diagram has no path.
    pub fn repair(
        &self,
        problem: &Problem,
        mdd: &Mdd,
        assignment: &mut [isize],
        free: &[usize],
        rng: &mut StdRng,
        probability: impl Fn(usize, usize) -> f64,
    ) {
        if free.is_empty() || mdd.is_unsat() {
            return;
        }
        RELAXED_SCRATCH.with_borrow_mut(|scratch| {
            let RelaxedScratch {
                is_free,
                weights,
                edge_weights,
            } = scratch;
            is_free.clear();
            is_free.resize(problem.number_variables(), false);
            for &variable in free {
                is_free[variable] = true;
            }
            // The probabilities of the values of the variable of each layer, by value index.
            let layers = mdd.number_layers() - 1;
            if weights.len() < layers {
                weights.resize_with(layers, Vec::new);
            }
            for (layer, row) in weights.iter_mut().enumerate().take(layers) {
                let variable = mdd.decision_at_layer(layer);
                row.clear();
                row.extend(
                    problem[variable]
                        .iter_domain()
                        .map(|value| probability(variable.0, value as usize).max(Self::MIN_WEIGHT)),
                );
            }
            let mut node = mdd.root();
            for (layer, row) in weights.iter().enumerate().take(layers) {
                let variable = mdd.decision_at_layer(layer);
                let current = assignment[variable.0];
                let kept = (!is_free[variable.0])
                    .then(|| {
                        mdd.children(node)
                            .find(|&(value, _)| problem[variable].value(value) == current)
                    })
                    .flatten();
                let (value, to) = match kept {
                    Some(edge) => edge,
                    None => {
                        edge_weights.clear();
                        edge_weights.extend(mdd.children(node).map(|(value, _)| row[value.0]));
                        let chosen = sample_categorical_with(edge_weights, rng);
                        mdd.children(node)
                            .nth(chosen)
                            .expect("the index of an edge of the node")
                    }
                };
                assignment[variable.0] = problem[variable].value(value);
                node = to;
            }
        });
    }
}

/// The buffers of [`RelaxedMddRepair::repair`], kept between the calls of a worker thread so that
/// a repair allocates nothing once they have grown.
#[derive(Default)]
struct RelaxedScratch {
    /// Whether each variable of the problem is free.
    is_free: Vec<bool>,
    /// The probabilities of the values of each layer.
    weights: Vec<Vec<f64>>,
    /// The weights of the edges leaving the node being drawn from.
    edge_weights: Vec<f64>,
}

thread_local! {
    /// The buffers of the relaxed repairs run on this thread.
    static RELAXED_SCRATCH: std::cell::RefCell<RelaxedScratch> =
        std::cell::RefCell::new(RelaxedScratch::default());
}

/// A [`RelaxedMddRepair`] prepared for the rows of a batch: it owns the relaxed MDDs of every row
/// and repairs all the rows at once.
pub struct BatchRelaxedRepair<'a> {
    /// Repairs one row.
    repair: &'a RelaxedMddRepair,
    /// What was compiled for each row, `None` once the row is solved. The rows of the same
    /// problem share it.
    prepared: Vec<Option<Arc<Mdd>>>,
}

impl<'a> BatchRelaxedRepair<'a> {
    /// Compiles the relaxed MDDs of `problems`, one row each.
    pub fn new(repair: &'a RelaxedMddRepair, problems: &[Arc<Problem>]) -> Self {
        let prepared = repair.prepare(problems).into_iter().map(Some).collect();
        Self { repair, prepared }
    }

    /// Repairs, in parallel and in place, the variables each row of `destroyed` frees, in
    /// `assignments`. A row with nothing freed (one that is not pending) is left untouched.
    /// `seeds` holds one seed per row for its sampling, and `probability(row, variable, value)`
    /// the probability of a raw value for a variable of a row.
    pub fn repair_rows(
        &self,
        problems: &[Arc<Problem>],
        assignments: &mut [Vec<isize>],
        destroyed: &[Vec<usize>],
        seeds: &[u64],
        probability: impl Fn(usize, usize, usize) -> f64 + Sync,
    ) {
        crate::utils::worker_pool().install(|| {
            assignments
                .par_iter_mut()
                .enumerate()
                .for_each(|(row, assignment)| {
                    let Some(mdd) = self.prepared[row].as_deref() else {
                        return;
                    };
                    if destroyed[row].is_empty() {
                        return;
                    }
                    let mut rng = StdRng::seed_from_u64(seeds[row]);
                    self.repair.repair(
                        &problems[row],
                        mdd,
                        assignment,
                        &destroyed[row],
                        &mut rng,
                        |variable, value| probability(row, variable, value),
                    );
                });
        });
    }

    /// What the relaxed MDD of `row` proves: no solution when it has no path from the root to the
    /// sink (a relaxed MDD holds every solution of its problem), or a solution when it has a path
    /// of exact nodes. `None` once the row is solved, as nothing is kept for it then.
    pub fn proved(&self, row: usize) -> Option<Proved> {
        let mdd = self.prepared[row].as_ref()?;
        if mdd.is_unsat() {
            return Some(Proved::Unsatisfiable);
        }
        exact_solution(mdd).map(Proved::Solution)
    }

    /// Frees what was compiled for the rows flagged in `solved`.
    pub fn solved(&mut self, solved: &[bool]) {
        for (prepared, &is_solved) in self.prepared.iter_mut().zip(solved) {
            if is_solved {
                *prepared = None;
            }
        }
    }

    /// Drops the rows not flagged in `keep`.
    pub fn retain(&mut self, keep: &[bool]) {
        self.prepared = super::filtered(std::mem::take(&mut self.prepared), keep);
    }
}

/// Repairs assignments with belief propagation over the decomposed MDDs of the problem (one per
/// constraint, not one diagram for the whole problem): the value of largest marginal, or a sample
/// of the marginal, according to `mode`.
pub struct MddRepair {
    /// How the constraints are compiled.
    compilation: MddCompilationConfig,
    /// Size of the nominal domain `0..domain_size` that the constraints are compiled over, which
    /// is the number of values the probabilities hold per variable, see `crate::mdd::arena`'s
    /// module doc.
    domain_size: usize,
    /// How a value is taken from a marginal.
    mode: DecodeMode,
    /// Rounds of belief propagation per repair.
    bp_rounds: BpRounds,
}

impl MddRepair {
    /// `domain_size` is the number of values per variable of the probabilities given to
    /// [`MddRepair::repair`]: the nominal alphabet every shared constraint structure is compiled
    /// against, see `crate::mdd::arena`'s module doc.
    pub fn new(
        compilation: MddCompilationConfig,
        domain_size: usize,
        mode: DecodeMode,
        bp_rounds: impl Into<BpRounds>,
    ) -> Self {
        Self {
            compilation,
            domain_size,
            mode,
            bp_rounds: bp_rounds.into(),
        }
    }

    /// Smallest alphabet that covers every value any variable of any of `problems` can take.
    pub fn domain_size_covering(problems: &[Arc<Problem>]) -> usize {
        problems
            .iter()
            .flat_map(|problem| {
                problem
                    .iter_variables()
                    .flat_map(|v| problem[v].iter_domain().collect::<Vec<_>>())
            })
            .map(|value| value as usize + 1)
            .max()
            .unwrap_or(1)
    }

    /// Compiles the constraints of every distinct problem of `problems` in parallel.
    ///
    /// The arena that shares the structures of the constraints is local to the call: it is
    /// dropped when `prepare` returns, and a diagram then lives exactly as long as the
    /// [`Compiled`] values that use it. A diagram that no other problem shares is therefore freed
    /// with its problem. An arena pays off when the constraints of the problems overlap a lot, as
    /// with one small diagram per constraint; with large grouped diagrams that nothing shares, it
    /// only adds a lookup, and the diagrams should be compiled directly into the list of the
    /// problem.
    pub fn prepare(&self, problems: &[Arc<Problem>]) -> Vec<Compiled> {
        let arena = MddArena::new();
        prepare_distinct(problems, |problem| {
            compile_constraints(problem, &arena, &self.compilation, self.domain_size)
        })
    }

    /// The next assignment of `problem`, given its `current` assignment and the `free` variables
    /// the search may change: the other values are kept. `probability(variable, value)` is the
    /// probability of a raw value for a variable, over `0..domain_size`.
    ///
    /// `rng` makes the sampling of a stochastic repair reproducible: each row should get its own,
    /// seeded before the rows are repaired in parallel.
    ///
    /// Returns `current` unchanged when nothing is free, which needs no `compiled`.
    pub fn repair(
        &self,
        problem: &Problem,
        compiled: Option<&Compiled>,
        current: &[isize],
        free: &[usize],
        rng: &mut StdRng,
        probability: impl Fn(usize, usize) -> f64,
    ) -> Vec<isize> {
        if free.is_empty() {
            return current.to_vec();
        }
        let compiled =
            compiled.expect("the MDD repair needs its problems prepared before it repairs them");
        let n = current.len();
        let domain_width = self.domain_size;

        let mut assignment = vec![ValueIndex(0); n];
        // The opposite of `free`: everything the destroy/repair loop is holding fixed this round.
        let mut decided = vec![true; n];
        for &v in free {
            decided[v] = false;
        }
        let mut probs: Vec<Vec<f64>> = Vec::with_capacity(n);
        for v in 0..n {
            let variable = VariableIndex(v);
            // `compiled`'s shared structures are compiled with no per-instance domain
            // restriction (see `crate::mdd::arena`'s module doc), so a `ValueIndex` in one of
            // their edges is exactly the raw domain value -- no translation through `problem`'s
            // own (possibly narrower) domain enumeration.
            assignment[v] = ValueIndex(current[v] as usize);
            // Masked the same way `layer_weights_from_probs` masks a training weight: a raw
            // value outside `problem`'s actual (possibly narrowed -- e.g. a fixed/given
            // position) domain gets zero weight, even though the shared structure has a real
            // edge for it -- see that function's doc.
            let probs_v: Vec<f64> = (0..domain_width)
                .map(|raw_value| {
                    if problem[variable].in_domain(raw_value as isize) {
                        probability(v, raw_value)
                    } else {
                        0.0
                    }
                })
                .collect();
            probs.push(probs_v);
        }

        let marginals = belief_propagation(compiled, &probs, &assignment, &decided, self.bp_rounds);

        let mut next = current.to_vec();
        for &v in free {
            // `marginals[v]` is indexed by raw domain value directly (see the masked `probs_v`
            // build above -- length `domain_width`, position == raw value), so `chosen` needs no
            // translation back through `problem`'s own domain enumeration.
            let chosen = match self.mode {
                DecodeMode::Greedy => argmax(&marginals[v]),
                DecodeMode::Sample => sample_categorical_with(&marginals[v], rng),
            };
            next[v] = chosen as isize;
        }
        // The distributions of the freed variables before and after belief propagation, rounded to
        // 4 decimals to keep the log small (see the `bp_repair` event in `crate::diagnostics`).
        let of_free = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
            free.iter()
                .map(|&v| rows[v].iter().map(|&p| (p * 1e4).round() / 1e4).collect())
                .collect()
        };
        crate::diagnostics::data_log!(
            "bp_repair",
            free = free,
            prior = of_free(&probs),
            marginals = of_free(&marginals),
            assignment = current,
            chosen = free.iter().map(|&v| next[v]).collect::<Vec<isize>>(),
        );
        next
    }
}

/// An [`MddRepair`] prepared for the rows of a batch: it owns the compiled MDDs of every row and
/// repairs all the rows at once.
pub struct BatchRepair {
    /// Repairs one row.
    repair: MddRepair,
    /// What was compiled for each row, `None` once the row is solved.
    compiled: Vec<Option<Compiled>>,
}

impl BatchRepair {
    /// Compiles the constraints of `problems`, one row each.
    pub fn new(repair: MddRepair, problems: &[Arc<Problem>]) -> Self {
        let compiled = repair.prepare(problems).into_iter().map(Some).collect();
        Self { repair, compiled }
    }

    /// Repairs, in parallel, the variables each row of `destroyed` frees, in `assignments`.
    /// `seeds` holds one seed per row for its sampling, and `probability(row, variable, value)`
    /// the probability of a raw value for a variable of a row.
    pub fn repair_rows(
        &self,
        problems: &[Arc<Problem>],
        assignments: &mut [Vec<isize>],
        destroyed: &[Vec<usize>],
        seeds: &[u64],
        probability: impl Fn(usize, usize, usize) -> f64 + Sync,
    ) {
        let next: Vec<Vec<isize>> = crate::utils::worker_pool().install(|| {
            (0..problems.len())
                .into_par_iter()
                .map(|row| {
                    let mut rng = StdRng::seed_from_u64(seeds[row]);
                    self.repair.repair(
                        &problems[row],
                        self.compiled[row].as_ref(),
                        &assignments[row],
                        &destroyed[row],
                        &mut rng,
                        |variable, value| probability(row, variable, value),
                    )
                })
                .collect()
        });
        for (row, values) in assignments.iter_mut().zip(next) {
            *row = values;
        }
    }

    /// Frees what was compiled for the rows flagged in `solved`.
    pub fn solved(&mut self, solved: &[bool]) {
        for (compiled, &is_solved) in self.compiled.iter_mut().zip(solved) {
            if is_solved {
                *compiled = None;
            }
        }
    }

    /// Drops the rows not flagged in `keep`.
    pub fn retain(&mut self, keep: &[bool]) {
        self.compiled = super::filtered(std::mem::take(&mut self.compiled), keep);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::all_different;
    use rand::SeedableRng;

    /// `size`-variable clique via a single `all_different` over `colours` values, compiled as its
    /// own diagram.
    fn clique_problem(size: usize, colours: usize) -> Arc<Problem> {
        let mut problem = Problem::default();
        let vars = problem.add_variables(size, (0..colours as isize).collect());
        all_different(&mut problem, vars);
        Arc::new(problem)
    }

    fn repairer(domain_size: usize) -> MddRepair {
        MddRepair::new(
            MddCompilationConfig::default(),
            domain_size,
            DecodeMode::Greedy,
            1,
        )
    }

    #[test]
    fn prepare_returns_one_state_per_problem_in_order() {
        let problems = vec![clique_problem(3, 3), clique_problem(4, 4)];
        let compiled = repairer(4).prepare(&problems);
        assert_eq!(compiled.len(), 2);
        assert_eq!(compiled[0].len(), 1);
        assert_eq!(compiled[1][0].number_decisions(), 4);
    }

    #[test]
    fn prepare_compiles_each_distinct_problem_once_even_with_duplicates() {
        let a = clique_problem(6, 5);
        let b = clique_problem(4, 4);

        // `a` repeated three times (several searches on the same problem) plus `b` once: the
        // copies of `a` share one compiled list.
        let compiled = repairer(5).prepare(&[a.clone(), a.clone(), a.clone(), b.clone()]);

        assert!(Arc::ptr_eq(&compiled[0], &compiled[1]));
        assert!(Arc::ptr_eq(&compiled[0], &compiled[2]));
        assert!(!Arc::ptr_eq(&compiled[0], &compiled[3]));
    }

    #[test]
    fn covering_domain_size_is_the_largest_value_plus_one() {
        let problems = vec![clique_problem(2, 2), clique_problem(2, 5)];
        assert_eq!(MddRepair::domain_size_covering(&problems), 5);
    }

    #[test]
    fn repair_changes_only_the_free_positions_and_stays_in_the_domain() {
        let problems = vec![clique_problem(3, 3)];
        let repairer = repairer(3);
        let compiled = repairer.prepare(&problems);

        let next = repairer.repair(
            &problems[0],
            Some(&compiled[0]),
            &[0, 1, 2],
            &[0],
            &mut StdRng::seed_from_u64(0),
            |_, _| 1.0 / 3.0,
        );
        assert_eq!(next[1..], [1, 2]);
        assert!((0..3).contains(&next[0]));
    }

    #[test]
    fn a_row_without_free_position_is_kept_and_needs_no_compiled_state() {
        let problem = clique_problem(3, 3);
        let next = repairer(3).repair(
            &problem,
            None,
            &[2, 1, 0],
            &[],
            &mut StdRng::seed_from_u64(0),
            |_, _| 0.0,
        );
        assert_eq!(next, [2, 1, 0]);
    }

    /// A relaxed repair of the given width, refined to the fix point without limits.
    fn relaxed(width: usize) -> RelaxedMddRepair {
        RelaxedMddRepair::new(width, usize::MAX, CompileLimits::new())
    }

    #[test]
    fn a_custom_order_must_list_every_variable_of_the_problem_once() {
        let problem = clique_problem(3, 3);
        assert!(relaxed(2).check_order(&problem).is_ok());
        let with = |order: Vec<usize>| {
            relaxed(2)
                .with_ordering(OrderingHeuristic::Custom(order))
                .check_order(&problem)
                .map_err(|error| error.to_string())
        };
        assert!(with(vec![2, 0, 1]).is_ok());
        assert!(
            with(vec![2, 0])
                .unwrap_err()
                .contains("does not list variable 1")
        );
        assert!(
            with(vec![2, 0, 2, 1])
                .unwrap_err()
                .contains("variable 2 twice")
        );
        assert!(with(vec![0, 1, 2, 3]).unwrap_err().contains("3 variables"));
    }

    #[test]
    fn a_custom_order_is_the_order_of_the_layers_without_the_variables_in_no_constraint() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(4, vec![0, 1, 2]);
        all_different(&mut problem, vec![vars[0], vars[1], vars[3]]);
        let repair = relaxed(2).with_ordering(OrderingHeuristic::Custom(vec![3, 2, 1, 0]));
        let mdd = &repair.prepare(&[Arc::new(problem)])[0];
        let layers: Vec<usize> = (0..mdd.number_layers() - 1)
            .map(|layer| mdd.decision_at_layer(layer).0)
            .collect();
        assert_eq!(layers, [3, 1, 0]);
    }

    #[test]
    fn the_order_decides_what_a_narrow_diagram_captures() {
        // Two rows of three binary variables, exactly one 1 per row: 3 x 3 = 9 solutions. Row by
        // row, a diagram of width 2 holds the count of the current row exactly; column by column it
        // would need the counts of both rows (4 states), and merging them lets more paths in.
        let mut problem = Problem::default();
        let vars = problem.add_variables(6, vec![0, 1]);
        for row in 0..2 {
            crate::constraints::among(
                &mut problem,
                vars[3 * row..3 * row + 3].to_vec(),
                vec![1],
                1,
                1,
            );
        }
        let problem = Arc::new(problem);
        let paths = |order: Vec<usize>| {
            relaxed(2)
                .with_ordering(OrderingHeuristic::Custom(order))
                .prepare(&[Arc::clone(&problem)])[0]
                .count_solutions()
        };
        assert_eq!(paths(vec![0, 1, 2, 3, 4, 5]), 9u32.into());
        assert!(paths(vec![0, 3, 1, 4, 2, 5]) > 9u32.into());
    }

    #[test]
    fn the_copies_of_a_problem_share_their_relaxed_mdd() {
        let a = clique_problem(5, 5);
        let b = clique_problem(5, 5);
        let prepared = relaxed(3).prepare(&[Arc::clone(&a), Arc::clone(&b), a]);
        assert!(Arc::ptr_eq(&prepared[0], &prepared[2]));
        assert!(!Arc::ptr_eq(&prepared[0], &prepared[1]));
    }

    #[test]
    fn the_compile_settings_of_the_relaxed_repair_are_followed() {
        // Six variables pairwise different over six values: the exact diagram has 2^6 nodes, so
        // a node limit of 20 stops the compilation early, and the diagram is left relaxed: no
        // exact path, nothing proved.
        let problem = clique_problem(6, 6);
        let limited = RelaxedMddRepair::new(
            usize::MAX,
            usize::MAX,
            CompileLimits::new().with_node_limit(20),
        );
        let prepared = limited.prepare(std::slice::from_ref(&problem));
        assert!(!prepared[0].is_exact());
        assert!(exact_solution(&prepared[0]).is_none());
        // Without the limit, the same width compiles the exact diagram.
        let prepared = relaxed(usize::MAX).prepare(std::slice::from_ref(&problem));
        assert!(prepared[0].is_exact());
        assert!(exact_solution(&prepared[0]).is_some_and(|s| problem.is_solution(&s)));
        // A single pass at a width that allows more leaves a looser diagram than the fix point.
        let one_pass = RelaxedMddRepair::new(4, 1, CompileLimits::new())
            .prepare(std::slice::from_ref(&problem));
        let fix_point = relaxed(4).prepare(&[problem]);
        assert!(one_pass[0].count_solutions() >= fix_point[0].count_solutions());
    }

    #[test]
    fn the_relaxed_repair_proves_what_its_diagrams_settle() {
        // Four variables pairwise different over three values have no solution; the width is
        // large enough for the diagrams to be exact, so the other two problems have an exact path.
        let problems = vec![clique_problem(3, 3), clique_problem(4, 3)];
        let repair = relaxed(100);
        let batch = BatchRelaxedRepair::new(&repair, &problems);
        match batch.proved(0) {
            Some(Proved::Solution(solution)) => assert!(problems[0].is_solution(&solution)),
            other => panic!("expected a solution, got {other:?}"),
        }
        assert_eq!(batch.proved(1), Some(Proved::Unsatisfiable));
        // A diagram of width 1 of a clique has no exact path, nor proves anything.
        let repair = relaxed(1);
        let batch = BatchRelaxedRepair::new(&repair, &problems[..1]);
        assert_eq!(batch.proved(0), None);
    }

    #[test]
    fn a_solved_row_proves_nothing_any_more() {
        let problems = vec![clique_problem(4, 3)];
        let repair = relaxed(100);
        let mut batch = BatchRelaxedRepair::new(&repair, &problems);
        batch.solved(&[true]);
        assert_eq!(batch.proved(0), None);
    }

    #[test]
    fn the_relaxed_repair_samples_even_when_the_network_gives_every_value_a_zero_probability() {
        let problem = clique_problem(3, 3);
        let repair = relaxed(100);
        let prepared = repair.prepare(std::slice::from_ref(&problem));

        let mut next = vec![0, 0, 0];
        repair.repair(
            &problem,
            &prepared[0],
            &mut next,
            &[0, 1, 2],
            &mut StdRng::seed_from_u64(0),
            |_, _| 0.0,
        );
        // The diagram is exact: whatever the weights, its paths are the solutions.
        assert!(problem.is_solution(&next));
    }

    #[test]
    fn a_kept_variable_without_an_edge_for_its_value_follows_its_probabilities() {
        // Two variables over {0, 1, 2} that must differ, both at 0. The first variable of the
        // diagram is freed, and its probabilities put it on 0: the second, kept, has no edge for
        // 0 at the node reached, and takes 1 or 2 by its probabilities, which put it on 2.
        let problem = clique_problem(2, 3);
        let repair = relaxed(100);
        let prepared = repair.prepare(std::slice::from_ref(&problem));
        let first = prepared[0].decision_at_layer(0).0;
        let second = 1 - first;
        for seed in 0..20 {
            let mut next = vec![0, 0];
            repair.repair(
                &problem,
                &prepared[0],
                &mut next,
                &[first],
                &mut StdRng::seed_from_u64(seed),
                |variable, value| match (variable == first, value) {
                    (true, 0) => 1.0,
                    (true, _) => 0.0,
                    (false, 2) => 0.999,
                    (false, _) => 0.0005,
                },
            );
            assert_eq!((next[first], next[second]), (0, 2), "seed {seed}");
        }
    }

    #[test]
    fn a_kept_variable_keeps_its_value_whenever_the_path_allows_it() {
        // The same two variables, now at 1 and 0, the first freed and put on 1 by its
        // probabilities: the second keeps 0, whatever its probabilities say, here one-hot on 2.
        let problem = clique_problem(2, 3);
        let repair = relaxed(100);
        let prepared = repair.prepare(std::slice::from_ref(&problem));
        let first = prepared[0].decision_at_layer(0).0;
        let second = 1 - first;
        for seed in 0..20 {
            let mut next = vec![0, 0];
            next[first] = 1;
            repair.repair(
                &problem,
                &prepared[0],
                &mut next,
                &[first],
                &mut StdRng::seed_from_u64(seed),
                |variable, value| {
                    f64::from(u8::from(value == if variable == first { 1 } else { 2 }))
                },
            );
            assert_eq!((next[first], next[second]), (1, 0), "seed {seed}");
        }
    }

    #[test]
    fn a_kept_variable_one_hot_on_a_value_the_path_forbids_is_drawn_uniformly() {
        // As in the first test, but the network gives the kept variable a one-hot distribution
        // on its current value, 0, which the node reached does not allow: the floor of the
        // weights leaves 1 and 2 equally likely, and both come up.
        let problem = clique_problem(2, 3);
        let repair = relaxed(100);
        let prepared = repair.prepare(std::slice::from_ref(&problem));
        let first = prepared[0].decision_at_layer(0).0;
        let second = 1 - first;
        let mut seen = [false; 3];
        for seed in 0..40 {
            let mut next = vec![0, 0];
            repair.repair(
                &problem,
                &prepared[0],
                &mut next,
                &[first],
                &mut StdRng::seed_from_u64(seed),
                |_, value| f64::from(u8::from(value == 0)),
            );
            assert_eq!(next[first], 0);
            seen[next[second] as usize] = true;
        }
        assert_eq!(seen, [false, true, true]);
    }

    #[test]
    fn a_row_with_nothing_freed_is_left_as_it_is() {
        let problems = vec![clique_problem(3, 3)];
        let repair = relaxed(1);
        let batch = BatchRelaxedRepair::new(&repair, &problems);
        let mut assignments = vec![vec![0, 0, 0]];
        batch.repair_rows(&problems, &mut assignments, &[vec![]], &[7], |_, _, _| 1.0);
        assert_eq!(assignments, vec![vec![0, 0, 0]]);
    }
}
