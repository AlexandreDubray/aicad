//! Compiles random small problems under many settings and checks every diagram against brute
//! force. Run through the public API only, like the other files of `tests/`.
//!
//! # What is checked
//!
//! For each problem, brute force lists the solutions: every assignment of the variables in the
//! scope of some constraint is tried with [`Problem::is_solution`] (the other variables are free
//! in a diagram and stay at their first value). Then, for each setting, the problem is compiled
//! and its diagram must:
//!
//! - **contain every solution** ([`Mdd::accepts`](aicad::mdd::Mdd::accepts)), exact or relaxed:
//!   a relaxation may add assignments but never lose one;
//! - **respect the width**: no layer wider than the maximum width, when it is bounded;
//! - **be exact** when the width is unbounded and the refinement runs to its fixpoint: as many
//!   paths as solutions (with the point above, the paths are then exactly the solutions), and
//!   unsatisfiable exactly when there is no solution.
//!
//! # Problems
//!
//! One test per family, so that a failure names the kind of constraint:
//!
//! - one family per kind (AllDifferent, NotEquals, Sum, Among, AtLeast, Gcc, Regular, Table):
//!   6 to 8 variables with 3 or 4 values, and 2 to 4 constraints of that kind on random scopes;
//! - `mixed`: the same, with a random kind for each constraint;
//! - `disjunctive`: one Disjunctive on 4 or 5 jobs with random release dates, deadlines and
//!   durations, sometimes with a precedence, setup times or padding;
//! - `disjunctive_mixed`: a Disjunctive on 4 of the variables and constraints of other kinds;
//! - `mixed_shapes`: constraints of one kind with different shapes (domains of different sizes,
//!   one of 70 values, wider than a machine word; automata with different numbers of states; Gcc
//!   with different numbers of bounds), since constraints of a kind share buffers in the compiler.
//!
//! The scopes of the constraints that fix the order of their variables (Regular, Disjunctive) all
//! follow one random order of the variables of the problem, so that they never conflict.
//!
//! # Settings
//!
//! Each problem is compiled with 2 orderings (`MinDomMaxLinked`, and a random `Custom` order) ×
//! 3 merge heuristics (`StateSimilarity`, `LessRelaxed`, `MostLikely` with random probabilities)
//! × 5 widths (1, 2, 3, 5, unbounded) × 3 numbers of passes (1, 2, until the fixpoint).
//!
//! The number of problems per family is 30 by default; set `AICAD_BRUTE_SEEDS` for more, e.g.
//! `AICAD_BRUTE_SEEDS=500 cargo test --release --test brute_force`. A failure prints the family,
//! seed and setting, which rebuild the same problem. The first failure of a problem is also
//! shrunk, in the spirit of delta debugging: constraints are removed one at a time as long as the
//! failure stays, and the report lists those that remain, each needed for the bug to show.

use std::sync::Arc;

use aicad::constraints::{
    SetupTimes, all_different, among, at_least, disjunctive, gcc, not_equals, regular, sum, table,
};
use aicad::mdd::Compiler;
use aicad::mdd::heuristics::{
    CompilationHeuristic, MergeHeuristic, OrderingHeuristic, SelectHeuristic,
};
use aicad::modelling::{ConstraintIndex, Problem, VariableIndex};

/// Problems per family unless `AICAD_BRUTE_SEEDS` says otherwise.
const DEFAULT_SEEDS: u64 = 30;
/// Maximum widths; `usize::MAX` is unbounded.
const WIDTHS: [usize; 5] = [1, 2, 3, 5, usize::MAX];
/// Numbers of refinement passes; `usize::MAX` runs to the fixpoint.
const PASSES: [usize; 3] = [1, 2, usize::MAX];
/// Failures printed when a test fails (all are counted).
const SHOWN_FAILURES: usize = 20;

/// A small xorshift generator: the tests need reproducible problems, not good randomness.
struct Rng(u64);

impl Rng {
    fn new(family: u64, seed: u64) -> Self {
        let mut rng = Rng((family << 32 ^ seed)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(12_345));
        for _ in 0..5 {
            rng.next();
        }
        rng
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A number in `0..n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// `true` once in `n` times.
    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    /// `k` distinct elements of `items`, in random order.
    fn pick<T: Copy>(&mut self, items: &[T], k: usize) -> Vec<T> {
        let mut items = items.to_vec();
        for i in 0..k {
            let j = i + self.below(items.len() - i);
            items.swap(i, j);
        }
        items.truncate(k);
        items
    }
}

/// A problem being built, with the random order that the order-sensitive scopes follow.
struct Builder {
    problem: Problem,
    rng: Rng,
    /// `rank[v]` is the position of variable `v` in the order of the order-sensitive scopes.
    rank: Vec<usize>,
}

/// The kinds of constraint that `Builder::add` draws from (Disjunctive is built apart: it needs
/// domains that are job numbers).
#[derive(Clone, Copy)]
enum Kind {
    AllDifferent,
    NotEquals,
    Sum,
    Among,
    AtLeast,
    Gcc,
    Regular,
    Table,
}

const KINDS: [Kind; 8] = [
    Kind::AllDifferent,
    Kind::NotEquals,
    Kind::Sum,
    Kind::Among,
    Kind::AtLeast,
    Kind::Gcc,
    Kind::Regular,
    Kind::Table,
];

impl Builder {
    fn new(rng: Rng) -> Self {
        Self {
            problem: Problem::default(),
            rng,
            rank: vec![],
        }
    }

    /// Adds a variable with the domain `values` and gives it a random rank.
    fn variable(&mut self, values: Vec<isize>) -> VariableIndex {
        let variable = self.problem.add_variable(values);
        let position = self.rng.below(self.rank.len() + 1);
        for rank in &mut self.rank {
            if *rank >= position {
                *rank += 1;
            }
        }
        self.rank.push(position);
        variable
    }

    fn variables(&mut self, n: usize, values: Vec<isize>) -> Vec<VariableIndex> {
        (0..n).map(|_| self.variable(values.clone())).collect()
    }

    /// `scope` sorted by rank, for a constraint that fixes the order of its variables.
    fn sequence(&self, mut scope: Vec<VariableIndex>) -> Vec<VariableIndex> {
        scope.sort_by_key(|v| self.rank[v.0]);
        scope
    }

    /// The sorted union of the domains of `scope`.
    fn values_of(&self, scope: &[VariableIndex]) -> Vec<isize> {
        let mut values: Vec<isize> = scope
            .iter()
            .flat_map(|&v| self.problem[v].iter_domain())
            .collect();
        values.sort_unstable();
        values.dedup();
        values
    }

    /// A random value of the domain of `variable`.
    fn value_of(&mut self, variable: VariableIndex) -> isize {
        let size = self.problem[variable].domain_size();
        let index = self.rng.below(size);
        self.problem[variable].iter_domain().nth(index).unwrap()
    }

    /// Adds a random constraint of `kind` on some of `variables` (at least 5 of them).
    fn add(&mut self, kind: Kind, variables: &[VariableIndex]) {
        let n = variables.len();
        match kind {
            Kind::AllDifferent => {
                // No more variables than values, or the constraint alone is unsatisfiable.
                let values = self.values_of(variables).len();
                let k = (3 + self.rng.below(2)).min(n).min(values);
                let scope = self.rng.pick(variables, k);
                all_different(&mut self.problem, scope);
            }
            Kind::NotEquals => {
                let scope = self.rng.pick(variables, 2);
                not_equals(&mut self.problem, scope[0], scope[1]);
            }
            Kind::Sum => {
                // A target near the mean of the sum, so that most problems have solutions.
                let scope = self.rng.pick(variables, 4);
                let mean: isize = scope
                    .iter()
                    .map(|&v| {
                        let values: Vec<isize> = self.problem[v].iter_domain().collect();
                        values.iter().sum::<isize>() / values.len() as isize
                    })
                    .sum();
                let target = mean - 2 + self.rng.below(5) as isize;
                sum(&mut self.problem, scope, target);
            }
            Kind::Among => {
                let scope = self.rng.pick(variables, 5);
                let values = self.values_of(&scope);
                let values = self.rng.pick(&values, 2);
                let lb = self.rng.below(3);
                among(&mut self.problem, scope, values, lb, lb + 1);
            }
            Kind::AtLeast => {
                let scope = self.rng.pick(variables, 5);
                let value = self.value_of(scope[0]);
                let lb = 2 + self.rng.below(2);
                at_least(&mut self.problem, scope, vec![value], lb);
            }
            Kind::Gcc => {
                let k = 3 + self.rng.below(3).min(n - 3);
                let scope = self.rng.pick(variables, k);
                let values = self.values_of(&scope);
                let bounded = (2 + self.rng.below(2)).min(values.len());
                let bounds = self
                    .rng
                    .pick(&values, bounded)
                    .into_iter()
                    .map(|value| {
                        let min = self.rng.below(2);
                        (value, min, min + self.rng.below(3))
                    })
                    .collect();
                gcc(&mut self.problem, scope, bounds);
            }
            Kind::Regular => {
                let k = 3 + self.rng.below(3).min(n - 3);
                let scope = self.rng.pick(variables, k);
                let scope = self.sequence(scope);
                // One column per value of the alphabet, the sorted union of the domains.
                let symbols = self.values_of(&scope).len();
                let states = 2 + self.rng.below(3);
                let transitions = (0..states)
                    .map(|_| {
                        (0..symbols)
                            .map(|_| (!self.rng.one_in(5)).then(|| self.rng.below(states)))
                            .collect()
                    })
                    .collect();
                let count = 1 + self.rng.below(2);
                let accepting = self.rng.pick(&(0..states).collect::<Vec<_>>(), count);
                regular(&mut self.problem, scope, transitions, 0, accepting);
            }
            Kind::Table => {
                let scope = self.rng.pick(variables, 3);
                let tuples = (0..6 + self.rng.below(8))
                    .map(|_| scope.iter().map(|&v| self.value_of(v)).collect())
                    .collect();
                table(&mut self.problem, scope, tuples);
            }
        }
    }

    /// Adds a random Disjunctive on `scope`, whose domains must be the job numbers (and the dummy
    /// job if `padding`). `jobs` jobs; without padding, `scope` has one variable per job.
    fn add_disjunctive(&mut self, scope: Vec<VariableIndex>, jobs: usize, padding: bool) {
        let scope = self.sequence(scope);
        let duration: Vec<isize> = (0..jobs).map(|_| 1 + self.rng.below(4) as isize).collect();
        let total: isize = duration.iter().sum();
        let release: Vec<isize> = (0..jobs)
            .map(|_| self.rng.below(total as usize / 2 + 1) as isize)
            .collect();
        let deadline: Vec<isize> = (0..jobs)
            .map(|j| release[j] + duration[j] + self.rng.below(total as usize) as isize + 2)
            .collect();
        let precedences = self.rng.one_in(3).then(|| {
            let pair = self.rng.pick(&(0..jobs).collect::<Vec<_>>(), 2);
            vec![(pair[0], pair[1])]
        });
        let setup_times = self.rng.one_in(3).then(|| {
            SetupTimes::new(
                (0..jobs)
                    .map(|_| (0..jobs).map(|_| self.rng.below(3) as isize).collect())
                    .collect(),
            )
        });
        disjunctive(
            &mut self.problem,
            scope,
            release,
            deadline,
            duration,
            precedences,
            setup_times,
            padding,
        );
    }
}

/// 6 to 8 variables with 3 or 4 values, and 2 to 4 constraints of `kind`, or of random kinds if
/// `kind` is `None`.
fn small(rng: Rng, kind: Option<Kind>) -> Problem {
    let mut b = Builder::new(rng);
    let n = 6 + b.rng.below(3);
    let d = 3 + b.rng.below(2) as isize;
    let variables = b.variables(n, (0..d).collect());
    for _ in 0..2 + b.rng.below(3) {
        let kind = kind.unwrap_or_else(|| KINDS[b.rng.below(KINDS.len())]);
        b.add(kind, &variables);
    }
    b.problem
}

/// One Disjunctive: 4 or 5 jobs in as many positions, or 3 jobs with padding in 4 or 5 positions.
fn one_disjunctive(rng: Rng) -> Problem {
    let mut b = Builder::new(rng);
    let positions = 4 + b.rng.below(2);
    if b.rng.one_in(3) {
        let jobs = 3;
        let variables = b.variables(positions, (0..=jobs as isize).collect());
        b.add_disjunctive(variables, jobs, true);
    } else {
        let variables = b.variables(positions, (0..positions as isize).collect());
        b.add_disjunctive(variables, positions, false);
    }
    b.problem
}

/// A Disjunctive on 4 of 6 or 7 variables with the values 0..4, and 2 or 3 constraints of
/// random kinds.
fn disjunctive_and_others(rng: Rng) -> Problem {
    let mut b = Builder::new(rng);
    let n = 6 + b.rng.below(2);
    let variables = b.variables(n, (0..4).collect());
    let scope = b.rng.pick(&variables, 4);
    b.add_disjunctive(scope, 4, false);
    for _ in 0..2 + b.rng.below(2) {
        let kind = KINDS[b.rng.below(KINDS.len())];
        b.add(kind, &variables);
    }
    b.problem
}

/// Constraints of one kind with different shapes: five variables with 2 to 4 values (shifted by
/// up to 2) and one with 70, and 2 to 4 constraints of one of NotEquals, AllDifferent, Gcc and
/// Regular.
fn mixed_shapes(rng: Rng) -> Problem {
    let mut b = Builder::new(rng);
    let mut small = vec![];
    for _ in 0..5 {
        let size = 2 + b.rng.below(3) as isize;
        let offset = b.rng.below(3) as isize;
        small.push(b.variable((offset..offset + size).collect()));
    }
    let wide = b.variable((0..70).collect());
    let kind = [
        Kind::NotEquals,
        Kind::AllDifferent,
        Kind::Gcc,
        Kind::Regular,
    ][b.rng.below(4)];
    for _ in 0..2 + b.rng.below(3) {
        match kind {
            Kind::NotEquals => {
                let x = b.rng.pick(&small, 1)[0];
                not_equals(&mut b.problem, x, wide);
            }
            Kind::AllDifferent => {
                let k = 2 + b.rng.below(2);
                let scope = b.rng.pick(&small, k);
                all_different(&mut b.problem, scope);
            }
            _ => b.add(kind, &small),
        }
    }
    b.problem
}

/// Every solution of the constraints `constraints` of `problem`, as full assignments (the
/// variables in the scope of none of them stay at their first value).
fn brute_force(problem: &Problem, constraints: &[ConstraintIndex]) -> Vec<Vec<isize>> {
    let domains: Vec<Vec<isize>> = problem
        .iter_variables()
        .map(|v| problem[v].iter_domain().collect())
        .collect();
    let free = scope_of(problem, constraints);
    let mut assignment: Vec<isize> = domains.iter().map(|d| d[0]).collect();
    let mut index = vec![0; free.len()];
    let mut solutions = vec![];
    loop {
        for (k, &v) in free.iter().enumerate() {
            assignment[v] = domains[v][index[k]];
        }
        if constraints
            .iter()
            .all(|&c| problem[c].is_satisfied(&assignment))
        {
            solutions.push(assignment.clone());
        }
        // Next assignment, as a counter in mixed radix.
        let mut k = 0;
        loop {
            if k == free.len() {
                return solutions;
            }
            index[k] += 1;
            if index[k] < domains[free[k]].len() {
                break;
            }
            index[k] = 0;
            k += 1;
        }
    }
}

/// The variables in the scope of some of `constraints`, sorted.
fn scope_of(problem: &Problem, constraints: &[ConstraintIndex]) -> Vec<usize> {
    let mut scope: Vec<usize> = constraints
        .iter()
        .flat_map(|&c| problem[c].scope().iter().copied().map(|v| v.0))
        .collect();
    scope.sort_unstable();
    scope.dedup();
    scope
}

/// One way to compile a problem.
#[derive(Clone)]
struct Setting {
    /// Its name in the reports, e.g. `(custom, similarity, width 2, passes inf)`.
    name: String,
    /// `None` for `MinDomMaxLinked`, otherwise a random order of all the variables, of which a
    /// compilation keeps those in its scope.
    order: Option<Vec<usize>>,
    merge: MergeHeuristic,
    width: usize,
    passes: usize,
}

/// What goes wrong when `constraints` of `problem` are compiled with `setting`, checked against
/// their `solutions` (from [`brute_force`]); empty if nothing does.
fn failures(
    problem: &Arc<Problem>,
    constraints: &[ConstraintIndex],
    solutions: &[Vec<isize>],
    setting: &Setting,
) -> Vec<String> {
    let scope = scope_of(problem, constraints);
    let ordering = match &setting.order {
        None => OrderingHeuristic::MinDomMaxLinked,
        Some(order) => OrderingHeuristic::Custom(
            order
                .iter()
                .copied()
                .filter(|v| scope.contains(v))
                .collect(),
        ),
    };
    let heuristic = CompilationHeuristic {
        ordering,
        merge: setting.merge.clone(),
        selection: SelectHeuristic::Greedy,
        ..CompilationHeuristic::default()
    };
    let mut compiler = Compiler::new(problem.clone(), heuristic, constraints);
    compiler.refine(setting.width, setting.passes);
    let mdd = compiler.mdd();
    let mut found = vec![];
    if let Some(missing) = solutions.iter().find(|s| !mdd.accepts(s)) {
        found.push(format!("loses the solution {missing:?}"));
    }
    if setting.width != usize::MAX {
        let widest = (0..mdd.number_layers())
            .map(|l| mdd.number_nodes_in_layer(l))
            .max()
            .unwrap_or(0);
        if widest > setting.width {
            found.push(format!("a layer has {widest} nodes"));
        }
    }
    if setting.width == usize::MAX && setting.passes == usize::MAX {
        let paths = mdd.count_solutions();
        if paths != solutions.len().into() {
            found.push(format!(
                "exact diagram with {paths} paths for {} solutions",
                solutions.len()
            ));
        }
        if mdd.is_unsat() != solutions.is_empty() {
            found.push(format!(
                "is_unsat() is {} with {} solutions",
                mdd.is_unsat(),
                solutions.len()
            ));
        }
    }
    found
}

/// The smallest subset of `constraints` that still fails with `setting`, found by removing one
/// constraint at a time and keeping the removal while the failure stays (the greedy step of
/// delta debugging). The constraints that remain all take part in the bug.
fn shrink(
    problem: &Arc<Problem>,
    constraints: &[ConstraintIndex],
    setting: &Setting,
) -> Vec<ConstraintIndex> {
    let mut kept = constraints.to_vec();
    let mut i = 0;
    while i < kept.len() {
        let mut without = kept.clone();
        without.remove(i);
        if !without.is_empty()
            && !failures(problem, &without, &brute_force(problem, &without), setting).is_empty()
        {
            kept = without;
        } else {
            i += 1;
        }
    }
    kept
}

/// A constraint as the reports show it: its kind and its scope.
fn describe(problem: &Problem, constraint: ConstraintIndex) -> String {
    let scope: Vec<usize> = problem[constraint]
        .scope()
        .iter()
        .copied()
        .map(|v| v.0)
        .collect();
    format!("{} on {scope:?}", problem[constraint].name())
}

/// The settings of one problem: 2 orderings × 3 merge heuristics × the widths × the passes. The
/// random parts (the custom order, the probabilities) come from `rng`.
fn settings(problem: &Problem, rng: &mut Rng) -> Vec<Setting> {
    let variables: Vec<usize> = (0..problem.number_variables()).collect();
    let custom = rng.pick(&variables, variables.len());
    let probabilities: Vec<Vec<f64>> = problem
        .iter_variables()
        .map(|v| {
            // Random weights, normalised: the heuristic wants a distribution per variable.
            let weights: Vec<f64> = (0..problem[v].domain_size())
                .map(|_| 1.0 + rng.below(1000) as f64)
                .collect();
            let total: f64 = weights.iter().sum();
            weights.iter().map(|w| w / total).collect()
        })
        .collect();
    let orderings = [("min-dom", None), ("custom", Some(custom))];
    let merges = [
        ("similarity", MergeHeuristic::StateSimilarity),
        ("less-relaxed", MergeHeuristic::LessRelaxed),
        ("most-likely", MergeHeuristic::MostLikely(probabilities)),
    ];
    let show = |n: usize| {
        if n == usize::MAX {
            "inf".to_string()
        } else {
            n.to_string()
        }
    };
    let mut all = vec![];
    for (ordering_name, order) in &orderings {
        for (merge_name, merge) in &merges {
            for width in WIDTHS {
                for passes in PASSES {
                    all.push(Setting {
                        name: format!(
                            "({ordering_name}, {merge_name}, width {}, passes {})",
                            show(width),
                            show(passes)
                        ),
                        order: order.clone(),
                        merge: merge.clone(),
                        width,
                        passes,
                    });
                }
            }
        }
    }
    all
}

/// Compiles the problems of one family with every setting and panics with the failures, if any.
/// The first failure of each problem is shrunk to the constraints that take part in it.
fn check(family: u64, name: &str, build: fn(Rng) -> Problem) {
    let seeds = std::env::var("AICAD_BRUTE_SEEDS")
        .ok()
        .map(|s| s.parse().expect("AICAD_BRUTE_SEEDS must be a number"))
        .unwrap_or(DEFAULT_SEEDS);
    let mut reports = vec![];
    let mut configurations = 0;
    for seed in 0..seeds {
        let problem = build(Rng::new(family, seed));
        let constraints: Vec<_> = problem.iter_constraints().collect();
        // Settings drawn from their own generator, so that they do not change the problem.
        let settings = settings(&problem, &mut Rng::new(family, seed ^ 0xdead_beef));
        let problem = Arc::new(problem);
        let solutions = brute_force(&problem, &constraints);
        let mut shrunk = false;
        for setting in &settings {
            configurations += 1;
            let found = failures(&problem, &constraints, &solutions, setting);
            if found.is_empty() {
                continue;
            }
            let mut report = format!("{name} seed {seed} {}: {}", setting.name, found.join("; "));
            if !shrunk {
                shrunk = true;
                let kept = shrink(&problem, &constraints, setting);
                let kept: Vec<String> = kept.iter().map(|&c| describe(&problem, c)).collect();
                report.push_str(&format!("\n    fails with only: {}", kept.join(", ")));
            }
            reports.push(report);
        }
    }
    assert!(
        reports.is_empty(),
        "{} failures in {configurations} configurations of {name}:\n{}",
        reports.len(),
        reports[..reports.len().min(SHOWN_FAILURES)].join("\n")
    );
}

#[test]
fn all_different_against_brute_force() {
    check(0, "all_different", |rng| {
        small(rng, Some(Kind::AllDifferent))
    });
}

#[test]
fn not_equals_against_brute_force() {
    check(1, "not_equals", |rng| small(rng, Some(Kind::NotEquals)));
}

#[test]
fn sum_against_brute_force() {
    check(2, "sum", |rng| small(rng, Some(Kind::Sum)));
}

#[test]
fn among_against_brute_force() {
    check(3, "among", |rng| small(rng, Some(Kind::Among)));
}

#[test]
fn at_least_against_brute_force() {
    check(4, "at_least", |rng| small(rng, Some(Kind::AtLeast)));
}

#[test]
fn gcc_against_brute_force() {
    check(5, "gcc", |rng| small(rng, Some(Kind::Gcc)));
}

#[test]
fn regular_against_brute_force() {
    check(6, "regular", |rng| small(rng, Some(Kind::Regular)));
}

#[test]
fn table_against_brute_force() {
    check(7, "table", |rng| small(rng, Some(Kind::Table)));
}

#[test]
fn mixed_against_brute_force() {
    check(8, "mixed", |rng| small(rng, None));
}

#[test]
fn disjunctive_against_brute_force() {
    check(9, "disjunctive", one_disjunctive);
}

#[test]
fn disjunctive_mixed_against_brute_force() {
    check(10, "disjunctive_mixed", disjunctive_and_others);
}

#[test]
fn mixed_shapes_against_brute_force() {
    check(11, "mixed_shapes", mixed_shapes);
}
