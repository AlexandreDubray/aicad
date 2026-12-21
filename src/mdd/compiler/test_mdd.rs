//! Helpers that compile and inspect diagrams in tests, here and in the constraints' modules,
//! and the tests of the compiler.

use crate::mdd::heuristics::*;
use crate::mdd::*;
use crate::modelling::*;
use num_bigint::BigUint;
use std::sync::Arc;

pub fn get_all_solutions(mdd: &Mdd) -> Vec<Vec<isize>> {
    let mut solutions: Vec<Vec<isize>> = vec![];
    let mut current_solution: Vec<isize> = vec![0; mdd.number_layers() - 1];
    let root = NodeIndex(0, 0);
    _get_all_solutions(mdd, root, &mut solutions, &mut current_solution);
    solutions
}

fn _get_all_solutions(
    mdd: &Mdd,
    node: NodeIndex,
    solutions: &mut Vec<Vec<isize>>,
    current_solution: &mut Vec<isize>,
) {
    let NodeIndex(layer, _) = node;
    if layer == mdd.number_layers() - 1 {
        solutions.push(current_solution.clone());
        return;
    }
    let variable = mdd.decision_at_layer(layer);
    for (value, child) in mdd.children(node) {
        current_solution[*variable] = mdd.problem()[variable].value(value);
        _get_all_solutions(mdd, child, solutions, current_solution);
    }
}

/// The compiler of every constraint of `problem`, branching as `ordering` says and merging with
/// `LessRelaxed`, refined to `width` nodes per layer: `usize::MAX` refines as far as possible, `1`
/// keeps the initial relaxation.
pub fn compile_with_ordering(
    problem: Problem,
    ordering: OrderingHeuristic,
    width: usize,
) -> Compiler {
    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    let mut compiler = Compiler::new(
        problem,
        CompilationHeuristic {
            ordering,
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    );
    if width > 1 {
        compiler.refine(width, usize::MAX);
    }
    compiler
}

/// [`compile_with_ordering`] with the variables branched in `order`.
pub fn compile_to_compiler(problem: Problem, order: Vec<usize>, width: usize) -> Compiler {
    compile_with_ordering(problem, OrderingHeuristic::Custom(order), width)
}

/// The diagram of [`compile_to_compiler`].
pub fn compile(problem: Problem, order: Vec<usize>, width: usize) -> Mdd {
    compile_to_compiler(problem, order, width).into_mdd()
}

/// All the assignments that the diagram accepts, sorted so that they can be compared as sets.
pub fn accepted(mdd: &Mdd) -> Vec<Vec<isize>> {
    if mdd.is_unsat() {
        return vec![];
    }
    let mut solutions = get_all_solutions(mdd);
    solutions.sort();
    solutions
}

pub fn is_solution(solution: Vec<isize>, all_solutions: &[Vec<isize>]) -> bool {
    for sol in all_solutions.iter() {
        let mut eq = true;
        for i in 0..sol.len() {
            if sol[i] != solution[i] {
                eq = false;
                break;
            }
        }
        if eq {
            return true;
        }
    }
    false
}

#[test]
pub fn mdd_creation() {
    let mut problem = Problem::default();
    let x = problem.add_variable(vec![0, 1]);
    let y = problem.add_variable(vec![0, 1]);
    let z = problem.add_variable(vec![0, 1, 2]);
    // Mdd::new's scope is the union of the *given* constraints' scopes, so an MDD covering
    // all 3 (otherwise free) variables needs a constraint that pulls them into scope. An
    // unbounded gcc (no value bounds at all) imposes no actual restriction - see
    // `test_no_bound_restriction` in gcc.rs for the same pattern - so it's a stand-in for
    // "no real constraint" that still lets every variable enumerate its full domain.
    gcc(&mut problem, vec![x, y, z], vec![]);

    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    let compiler = Compiler::new(
        problem,
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    );
    let solutions = get_all_solutions(compiler.mdd());
    assert_eq!(solutions.len(), 2 * 2 * 3);
    assert!(is_solution(vec![0, 0, 0], &solutions));
    assert!(is_solution(vec![0, 0, 1], &solutions));
    assert!(is_solution(vec![0, 0, 2], &solutions));
    assert!(is_solution(vec![0, 1, 0], &solutions));
    assert!(is_solution(vec![0, 1, 1], &solutions));
    assert!(is_solution(vec![0, 1, 2], &solutions));
    assert!(is_solution(vec![1, 0, 0], &solutions));
    assert!(is_solution(vec![1, 0, 1], &solutions));
    assert!(is_solution(vec![1, 0, 2], &solutions));
    assert!(is_solution(vec![1, 1, 0], &solutions));
    assert!(is_solution(vec![1, 1, 1], &solutions));
    assert!(is_solution(vec![1, 1, 2], &solutions));
}

/// Regression test for `enforce_precedence_order`: `MinDomMaxLinked` has no notion of
/// `Regular`'s required scope order, so without the repair pass in `Mdd::new`, a `Regular`
/// constraint whose scope isn't the one `MinDomMaxLinked` would naturally pick first panics
/// in `Regular::update_variable_ordering`. This inflates `vars[3]`'s constraint degree well
/// above `vars[0..3]`'s so `MinDomMaxLinked`'s greedy score/tie-break picks `vars[3]` FIRST
/// -- directly ahead of `vars[0]`, which the trivial automaton below requires to be branched
/// before `vars[1]`, `vars[2]`, and `vars[3]`.
#[test]
pub fn min_dom_max_linked_repairs_order_for_regular_constraints() {
    let mut problem = Problem::default();
    let vars: Vec<VariableIndex> = (0..4).map(|_| problem.add_variable(vec![0, 1])).collect();
    // One state, self-loop on every value, always accepting: imposes no restriction on
    // solutions, only exercises the ordering requirement (vars[0] < vars[1] < vars[2] <
    // vars[3]).
    regular(
        &mut problem,
        vars.clone(),
        vec![vec![Some(0), Some(0)]],
        0,
        vec![0],
    );
    for _ in 0..3 {
        let dummy = problem.add_variable(vec![0, 1]);
        not_equals(&mut problem, dummy, vars[3]);
    }

    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    // Should not panic -- see the doc above.
    let compiler = Compiler::new(
        problem,
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    );

    let positions: Vec<usize> = (0..compiler.layered().number_layers() - 1)
        .map(|layer| (compiler.layered().decision_at_layer(layer), layer))
        .filter(|(v, _)| vars.contains(v))
        .map(|(_, layer)| layer)
        .collect();
    assert_eq!(positions.len(), vars.len());
    assert!(
        positions.windows(2).all(|w| w[0] < w[1]),
        "Regular's declared scope order was not respected: layers {positions:?}"
    );
}

/// Two `Regular` constraints declaring contradictory sequences over the same 2 variables
/// (v0 before v1, and v1 before v0) is a genuine modelling conflict no variable ordering can
/// satisfy -- `enforce_precedence_order` should detect the cycle and panic with a clear
/// message rather than silently picking one order and violating the other constraint.
#[test]
#[should_panic(expected = "conflicting precedence requirements")]
pub fn conflicting_regular_orderings_panics_with_a_clear_message() {
    let mut problem = Problem::default();
    let v0 = problem.add_variable(vec![0, 1]);
    let v1 = problem.add_variable(vec![0, 1]);
    let trivial = vec![vec![Some(0), Some(0)]];
    regular(&mut problem, vec![v0, v1], trivial.clone(), 0, vec![0]);
    regular(&mut problem, vec![v1, v0], trivial, 0, vec![0]);

    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    let _ = Compiler::new(
        problem,
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    );
}

#[test]
pub fn merge_nodes_merges_children_that_collide_on_the_same_label() {
    let mut problem = Problem::default();
    let x = problem.add_variable(vec![0, 1]);
    let y = problem.add_variable(vec![0, 1]);
    gcc(&mut problem, vec![x, y], vec![]);

    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    let mut compiler = Compiler::new(
        problem,
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    );

    let into = NodeIndex(1, 0);
    let c1 = NodeIndex(2, 0);
    let from = compiler.add_node(1);
    let c2 = compiler.add_node(2);
    let shared_assignment = ValueIndex(0);
    compiler.add_edge(1, from, c2, shared_assignment);

    compiler.merge_nodes(from, into);

    assert!(!compiler.layered()[from].is_active());
    assert!(compiler.layered()[into].is_active());
    assert!(compiler.layered()[c1].is_active());
    assert!(!compiler.layered()[c2].is_active());

    let mut seen_assignments = std::collections::HashSet::new();
    for edge in compiler.layered()[into].iter_children() {
        if !compiler.layered()[edge].is_active() {
            continue;
        }
        assert!(seen_assignments.insert(compiler.layered()[edge].assignment()));
    }
    assert_eq!(seen_assignments.len(), 2);
}

#[test]
pub fn incremental_refine_matches_full_recompute_on_all_different() {
    for n in 3..=7 {
        let mut problem = Problem::default();
        let vars: Vec<_> = (0..n)
            .map(|_| problem.add_variable((0..n as isize).collect()))
            .collect();
        all_different(&mut problem, vars);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
                ..CompilationHeuristic::default()
            },
            &constraints,
        );
        compiler.refine(usize::MAX, usize::MAX);
        let solutions = get_all_solutions(compiler.mdd());
        let mut factorial = 1usize;
        for k in 1..=n {
            factorial *= k;
        }
        assert_eq!(
            solutions.len(),
            factorial,
            "n={} produced {} solutions, expected {} (all permutations)",
            n,
            solutions.len(),
            factorial
        );
        let mut seen = std::collections::HashSet::new();
        for s in &solutions {
            assert!(
                seen.insert(s.clone()),
                "duplicate solution {:?} for n={}",
                s,
                n
            );
        }
    }
}

/// Regression test: a merge cascade can name a node that an earlier entry of the same cascade
/// already absorbed. Merging into that dead node lost its paths: with `StateSimilarity`, six
/// `AllDifferent` variables of six values and a width of 4 kept only 289 of the 720 solutions.
#[test]
pub fn merging_follows_nodes_absorbed_earlier_in_the_same_cascade() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(6, (0..6).collect());
    all_different(&mut problem, vars);
    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    let mut compiler = Compiler::new(
        problem,
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge: MergeHeuristic::StateSimilarity,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    );
    compiler.refine(4, usize::MAX);
    assert!(compiler.mdd().count_solutions() >= BigUint::from(720u32));
}

fn permutations_of(n: usize) -> Vec<Vec<isize>> {
    fn go(n: usize, used: &mut Vec<bool>, current: &mut Vec<isize>, all: &mut Vec<Vec<isize>>) {
        if current.len() == n {
            all.push(current.clone());
            return;
        }
        for value in 0..n {
            if !used[value] {
                used[value] = true;
                current.push(value as isize);
                go(n, used, current, all);
                current.pop();
                used[value] = false;
            }
        }
    }
    let mut used = vec![false; n];
    let mut current = vec![];
    let mut all = vec![];
    go(n, &mut used, &mut current, &mut all);
    all
}

#[test]
pub fn merged_relaxed_mdd_still_contains_every_true_all_different_solution() {
    for n in 4..=6 {
        for max_width in [1usize, 2, 3] {
            let mut problem = Problem::default();
            let vars: Vec<_> = (0..n)
                .map(|_| problem.add_variable((0..n as isize).collect()))
                .collect();
            all_different(&mut problem, vars.clone());
            let problem = Arc::new(problem);
            let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
            let mut compiler = Compiler::new(
                problem,
                CompilationHeuristic {
                    ordering: OrderingHeuristic::MinDomMaxLinked,
                    merge: MergeHeuristic::LessRelaxed,
                    selection: SelectHeuristic::Greedy,
                    ..CompilationHeuristic::default()
                },
                &constraints,
            );
            compiler.refine(max_width, usize::MAX);
            let candidate_solutions = get_all_solutions(compiler.mdd());
            for solution in permutations_of(n) {
                assert!(
                    is_solution(solution.clone(), &candidate_solutions),
                    "n={} max_width={} true all-different solution {:?} missing from relaxed mdd -- unsound property merge",
                    n,
                    max_width,
                    solution
                );
            }
        }
    }
}

fn all_assignments(n: usize, domain_size: usize) -> Vec<Vec<isize>> {
    let mut all = vec![vec![]];
    for _ in 0..n {
        let mut next = vec![];
        for prefix in all.iter() {
            for v in 0..domain_size as isize {
                let mut extended = prefix.clone();
                extended.push(v);
                next.push(extended);
            }
        }
        all = next;
    }
    all
}

#[test]
pub fn state_similarity_merge_caps_width_and_stays_sound_for_gcc() {
    // Gcc's order_key is the richest of the six (one axis per bounded value), so it
    // exercises the lexicographic multi-key sort the most; forcing max_width well below the
    // natural node count means merge_layer's bucket path must actually run.
    let n = 5;
    let candidates = all_assignments(n, n);
    for max_width in [1usize, 2, 3] {
        let mut problem = Problem::default();
        let vars: Vec<_> = (0..n)
            .map(|_| problem.add_variable((0..n as isize).collect()))
            .collect();
        // Every value can appear at most twice among the 5 variables.
        let bounds: Vec<(isize, usize, usize)> = (0..n as isize).map(|v| (v, 0, 2)).collect();
        gcc(&mut problem, vars.clone(), bounds);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::clone(&problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::StateSimilarity,
                selection: SelectHeuristic::Greedy,
                ..CompilationHeuristic::default()
            },
            &constraints,
        );
        compiler.refine(max_width, usize::MAX);

        for layer in 1..compiler.layered().number_layers() {
            assert!(
                compiler.layered().number_nodes_in_layer(layer) <= max_width,
                "layer {} has {} nodes, exceeding max_width={}",
                layer,
                compiler.layered().number_nodes_in_layer(layer),
                max_width
            );
        }

        let candidate_solutions = get_all_solutions(compiler.mdd());
        for assignment in candidates.iter() {
            if problem.is_solution(assignment) {
                assert!(
                    is_solution(assignment.clone(), &candidate_solutions),
                    "max_width={} true gcc solution {:?} missing from relaxed mdd -- unsound state-similarity merge",
                    max_width,
                    assignment
                );
            }
        }
    }
}

#[test]
pub fn count_solutions_matches_brute_force_when_exact() {
    let n = 5;
    let candidates = all_assignments(n, n);
    let mut problem = Problem::default();
    let vars: Vec<_> = (0..n)
        .map(|_| problem.add_variable((0..n as isize).collect()))
        .collect();
    let bounds: Vec<(isize, usize, usize)> = (0..n as isize).map(|v| (v, 0, 2)).collect();
    gcc(&mut problem, vars.clone(), bounds);
    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    let mut compiler = Compiler::new(
        Arc::clone(&problem),
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    );
    compiler.refine(usize::MAX, usize::MAX);

    let true_count = candidates
        .iter()
        .filter(|assignment| problem.is_solution(assignment))
        .count();
    let path_count = get_all_solutions(compiler.mdd()).len();
    assert_eq!(
        path_count, true_count,
        "get_all_solutions found {} but brute force found {}",
        path_count, true_count
    );
    assert_eq!(
        compiler.mdd().count_solutions(),
        BigUint::from(true_count),
        "count_solutions() should exactly match the brute-force count once compiled exactly \
         (no merging means the diagram is tree-shaped: every path is a distinct assignment)"
    );
}

#[test]
pub fn count_solutions_is_zero_when_unsat() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![1]);
    gcc(&mut problem, vars, vec![(1, 0, 1)]); // both forced to 1, but at most one allowed
    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    let compiler = Compiler::new(
        problem,
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    );
    assert!(compiler.layered().is_unsat());
    assert_eq!(compiler.mdd().count_solutions(), BigUint::from(0u32));
}

#[test]
pub fn count_solutions_upper_bounds_the_true_count_under_relaxed_width() {
    // A relaxed diagram over-approximates: it should never encode *fewer* paths than there
    // are true solutions, since every true solution must still be present (soundness).
    let n = 5;
    let candidates = all_assignments(n, n);
    for max_width in [1usize, 2, 3] {
        let mut problem = Problem::default();
        let vars: Vec<_> = (0..n)
            .map(|_| problem.add_variable((0..n as isize).collect()))
            .collect();
        let bounds: Vec<(isize, usize, usize)> = (0..n as isize).map(|v| (v, 0, 2)).collect();
        gcc(&mut problem, vars.clone(), bounds);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::clone(&problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::StateSimilarity,
                selection: SelectHeuristic::Greedy,
                ..CompilationHeuristic::default()
            },
            &constraints,
        );
        compiler.refine(max_width, usize::MAX);
        let true_count = candidates
            .iter()
            .filter(|assignment| problem.is_solution(assignment))
            .count();
        assert!(
            compiler.mdd().count_solutions() >= BigUint::from(true_count),
            "max_width={} count_solutions()={} is less than the true count {} -- unsound relaxation",
            max_width,
            compiler.mdd().count_solutions(),
            true_count
        );
    }
}

/// The compiler of the tests of the pass limit of `refine`: an all-different of `n`
/// variables over `n` values.
fn all_different_compiler(n: usize) -> Compiler {
    let mut problem = Problem::default();
    let vars: Vec<_> = (0..n)
        .map(|_| problem.add_variable((0..n as isize).collect()))
        .collect();
    all_different(&mut problem, vars);
    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    Compiler::new(
        problem,
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge: MergeHeuristic::StateSimilarity,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    )
}

/// Paths of the all-different of 7 variables refined to `width` nodes per layer, with at most
/// `max_passes` passes.
fn paths_after(width: usize, max_passes: usize) -> BigUint {
    let mut compiler = all_different_compiler(7);
    compiler.refine(width, max_passes);
    compiler.mdd().count_solutions()
}

#[test]
fn a_generous_pass_limit_changes_nothing() {
    let mut unlimited = all_different_compiler(7);
    unlimited.refine(6, usize::MAX);
    let mut generous = all_different_compiler(7);
    generous.refine(6, 1_000_000);
    assert_eq!(unlimited.fingerprint(), generous.fingerprint());
}

#[test]
fn a_limited_refine_is_a_sound_diagram_that_more_passes_do_not_loosen() {
    // Every solution stays a path whatever the limit; on this problem the later passes remove
    // some of the other paths, never add any (a merge can add some in general).
    let solutions = BigUint::from(5040u32);
    let mut previous = None;
    for limit in [1, 2, 3, usize::MAX] {
        let paths = paths_after(6, limit);
        assert!(
            paths >= solutions,
            "limit {}: {} paths is fewer than the {} solutions: unsound",
            limit,
            paths,
            solutions
        );
        if let Some(previous) = &previous {
            assert!(
                paths <= *previous,
                "limit {}: more passes gave a looser diagram",
                limit
            );
        }
        previous = Some(paths);
    }
    // Here a single pass, settled at its end, already leaves the diagram of the fix point.
    assert_eq!(paths_after(6, 1), paths_after(6, usize::MAX));
}

/// A graph colouring of 16 nodes with 4 colours, each pair of nodes an edge with probability
/// 0.3 (drawn by a fixed generator): it has no solution, which width 16 proves only at the fix
/// point.
fn random_colouring() -> Compiler {
    let mut seed = 7u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed >> 33
    };
    let mut problem = Problem::default();
    let nodes = problem.add_variables(16, (0..4).collect());
    for i in 0..16 {
        for j in i + 1..16 {
            if next() % 100 < 30 {
                crate::constraints::not_equals(&mut problem, nodes[i], nodes[j]);
            }
        }
    }
    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    Compiler::new(problem, CompilationHeuristic::default(), &constraints)
}

#[test]
fn more_passes_can_tighten_a_relaxed_diagram() {
    let paths = |passes: usize| {
        let mut compiler = random_colouring();
        compiler.refine(16, passes);
        compiler.mdd().count_solutions()
    };
    let (one, fix_point) = (paths(1), paths(usize::MAX));
    assert!(
        one > BigUint::from(0u32),
        "a single pass already proves it unsatisfiable"
    );
    assert_eq!(fix_point, BigUint::from(0u32));
}

#[test]
fn the_limit_is_chosen_at_each_call() {
    // A few passes to a small width, then the rest without width limit: each call has its
    // own limit, and the second continues from the diagram the first one left. The limited
    // call leaves a relaxation (more paths than the 5040 solutions), which the unlimited
    // call then compiles exactly.
    let mut compiler = all_different_compiler(7);
    compiler.refine(6, 1);
    let after_one = compiler.mdd().count_solutions();
    compiler.refine(usize::MAX, usize::MAX);
    let after_all = compiler.mdd().count_solutions();
    assert!(after_one > BigUint::from(5040u32));
    assert_eq!(after_all, BigUint::from(5040u32));
}

/// A Sudoku with a single solution (an instance of the ConsFormer benchmark, -1 for an empty cell):
/// the hints, then the all-different of every row, column and box.
fn sudoku_with_a_single_solution() -> Problem {
    const GRID: [[isize; 9]; 9] = [
        [1, -1, 0, 8, -1, -1, -1, -1, 3],
        [-1, -1, 2, -1, -1, -1, 5, 8, -1],
        [-1, -1, -1, 4, -1, -1, -1, -1, -1],
        [0, -1, -1, 1, 3, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1, -1, 3, 6, -1],
        [-1, -1, -1, -1, -1, -1, 2, -1, -1],
        [8, 3, -1, -1, -1, -1, -1, -1, -1],
        [-1, -1, -1, 3, 5, -1, -1, 0, -1],
        [-1, -1, -1, -1, 2, 6, -1, -1, 5],
    ];
    let mut problem = Problem::default();
    let cells = problem.add_variables(81, (0..9).collect());
    for (r, row) in GRID.iter().enumerate() {
        for (c, &value) in row.iter().enumerate() {
            if value >= 0 {
                crate::modelling::equal(&mut problem, cells[9 * r + c], value);
            }
        }
    }
    for i in 0..9 {
        all_different(&mut problem, (0..9).map(|j| cells[9 * i + j]).collect());
        all_different(&mut problem, (0..9).map(|j| cells[9 * j + i]).collect());
        let (r, c) = (3 * (i / 3), 3 * (i % 3));
        all_different(
            &mut problem,
            (0..9).map(|k| cells[9 * (r + k / 3) + c + k % 3]).collect(),
        );
    }
    problem
}

#[test]
fn a_limited_refinement_flags_the_nodes_by_the_paths_they_hold() {
    // Whatever stops the refinement (the passes here, a limit elsewhere), the relaxed flags of
    // the diagram it hands over describe its paths: a diagram whose only path is the solution
    // is exact, and that path is found, after a single pass as after the fix point.
    let problem = Arc::new(sudoku_with_a_single_solution());
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    for (width, passes) in [(1, 1), (100, 1), (100, 2), (100, usize::MAX)] {
        let mut compiler = Compiler::new(
            Arc::clone(&problem),
            CompilationHeuristic::default(),
            &constraints,
        );
        compiler.refine(width, passes);
        let mdd = compiler.mdd();
        assert_eq!(
            mdd.count_solutions(),
            BigUint::from(1u32),
            "width {width}, {passes} passes"
        );
        assert!(
            mdd.is_exact(),
            "width {width}, {passes} passes: the diagram is flagged relaxed"
        );
        let (values, variables) = mdd.get_solution().expect("the only path is exact");
        let mut assignment = vec![0; 81];
        for (value, variable) in values.into_iter().zip(variables) {
            assignment[variable.0] = value;
        }
        assert!(
            problem.is_solution(&assignment),
            "width {width}, {passes} passes"
        );
    }
}

#[test]
#[should_panic(expected = "max_passes must be at least 1")]
fn a_zero_pass_limit_is_refused() {
    all_different_compiler(3).refine(usize::MAX, 0);
}

/// Tests of the limits of `refine` (`refine_with`, `refine_until`): a refinement may stop after
/// any of its checks, and must then leave a diagram that is sound, cleaned and flagged as a
/// finished one is.
mod limits {
    use super::*;
    use crate::constraints::{among, not_equals, sum};
    use std::time::Duration;

    /// The problems of these tests, with their solutions: `case` 0 mixes constraints of several
    /// kinds over five variables in `0..4`; 1 is a sum over irregular domains whose settling
    /// takes several propagation passes, so that a stop can happen inside it.
    fn problem(case: usize) -> (Problem, Vec<Vec<isize>>) {
        let mut problem = Problem::default();
        let domains: Vec<Vec<isize>> = if case == 0 {
            vec![(0..4).collect(); 5]
        } else {
            vec![
                vec![-1, 3],
                vec![-3, -2, -1, 0, 2, 3],
                vec![-3, -2, -1, 1, 2, 3],
            ]
        };
        let v: Vec<VariableIndex> = domains
            .iter()
            .map(|domain| problem.add_variable(domain.clone()))
            .collect();
        if case == 0 {
            all_different(&mut problem, v[..4].to_vec());
            not_equals(&mut problem, v[3], v[4]);
            among(&mut problem, v.clone(), vec![0, 1], 2, 3);
            sum(&mut problem, v[1..].to_vec(), 7);
        } else {
            sum(&mut problem, v, -5);
        }
        // Every assignment of the domains, by brute force.
        let mut assignments: Vec<Vec<isize>> = vec![vec![]];
        for domain in &domains {
            assignments = assignments
                .into_iter()
                .flat_map(|prefix| {
                    domain.iter().map(move |&value| {
                        let mut next = prefix.clone();
                        next.push(value);
                        next
                    })
                })
                .collect();
        }
        let solutions: Vec<Vec<isize>> = assignments
            .into_iter()
            .filter(|assignment| {
                problem
                    .iter_constraints()
                    .all(|c| problem[c].is_satisfied(assignment))
            })
            .collect();
        assert!(!solutions.is_empty());
        (problem, solutions)
    }

    /// The compiler of every constraint of `problem`, not refined yet.
    fn compiler_of(problem: Problem) -> Compiler {
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        Compiler::new(problem, CompilationHeuristic::default(), &constraints)
    }

    /// The checks a stopped refinement must pass: every solution is a path, nothing stale is
    /// left, and the relaxed flags are those that recomputing them gives.
    fn assert_handed_over(compiler: &mut Compiler, solutions: &[Vec<isize>], context: &str) {
        for solution in solutions {
            assert!(
                is_a_path(&compiler.mdd, solution),
                "{context}: the solution {solution:?} is not a path any more"
            );
        }
        assert_eq!(compiler.mdd.stale_nodes, 0, "{context}: stale nodes left");
        assert_eq!(compiler.mdd.stale_edges, 0, "{context}: stale edges left");
        let flags = |compiler: &Compiler| -> Vec<Vec<bool>> {
            compiler
                .mdd
                .nodes
                .iter()
                .map(|layer| layer.iter().map(|node| node.is_relaxed()).collect())
                .collect()
        };
        let before = flags(compiler);
        for layer in 0..compiler.mdd.nodes.len() {
            compiler.update_exactness(layer);
        }
        assert_eq!(flags(compiler), before, "{context}: stale relaxed flags");
    }

    #[test]
    fn without_limits_nothing_changes() {
        for width in [2, 3, usize::MAX] {
            let mut plain = compiler_of(problem(0).0);
            plain.refine(width, usize::MAX);
            let mut limited = compiler_of(problem(0).0);
            let stopped = limited.refine_until(width, usize::MAX, &CompileLimits::new(), || false);
            assert_eq!(stopped, None);
            assert_eq!(plain.fingerprint(), limited.fingerprint(), "width {width}");
            // Limits that are never reached change nothing either.
            let mut generous = compiler_of(problem(0).0);
            let limits = CompileLimits::new()
                .with_node_limit(1_000_000)
                .with_time_limit(Duration::from_secs(3600));
            assert_eq!(generous.refine_with(width, usize::MAX, &limits), None);
            assert_eq!(plain.fingerprint(), generous.fingerprint(), "width {width}");
        }
    }

    #[test]
    fn stopping_after_any_check_hands_over_a_sound_diagram_that_can_be_refined_on() {
        for case in 0..2 {
            let solutions = problem(case).1;
            for width in [2, 3, usize::MAX] {
                let mut stop_at = 1;
                loop {
                    let mut compiler = compiler_of(problem(case).0);
                    let mut checks = 0;
                    let stopped =
                        compiler.refine_until(width, usize::MAX, &CompileLimits::new(), || {
                            checks += 1;
                            checks == stop_at
                        });
                    let context = format!("case {case}, width {width}, stopped at check {stop_at}");
                    if stopped.is_none() {
                        // Past the last check: the refinement ran to its end.
                        assert!(stop_at > 1, "{context}: no check at all");
                        break;
                    }
                    assert_eq!(stopped, Some(StopReason::Interrupted), "{context}");
                    assert_handed_over(&mut compiler, &solutions, &context);
                    // Refining on reaches an end as sound as a refinement that never stopped.
                    compiler.refine(width, usize::MAX);
                    assert_handed_over(&mut compiler, &solutions, &context);
                    if width == usize::MAX {
                        assert!(compiler.mdd().is_exact(), "{context}");
                        assert_eq!(
                            compiler.mdd().count_solutions(),
                            BigUint::from(solutions.len()),
                            "{context}"
                        );
                    }
                    stop_at += 1;
                }
            }
        }
    }

    #[test]
    fn the_node_limit_stops_an_exact_refinement_early() {
        let mut compiler = all_different_compiler(8);
        let limits = CompileLimits::new().with_node_limit(50);
        let stopped = compiler.refine_with(usize::MAX, usize::MAX, &limits);
        assert_eq!(stopped, Some(StopReason::NodeLimit));
        // It stopped at the first check past the limit: one step over it at most, far from the
        // 2^8 nodes of the exact diagram.
        assert!(compiler.mdd.active_nodes > 50 && compiler.mdd.active_nodes < 256);
        assert!(!compiler.mdd().is_exact());
        assert!(compiler.mdd().count_solutions() > BigUint::from(40320u32));
        // A limit above the size of the exact diagram is never reached.
        let mut compiler = all_different_compiler(8);
        let limits = CompileLimits::new().with_node_limit(256);
        assert_eq!(compiler.refine_with(usize::MAX, usize::MAX, &limits), None);
        assert!(compiler.mdd().is_exact());
        assert_eq!(compiler.mdd().count_solutions(), BigUint::from(40320u32));
    }

    #[test]
    fn a_time_limit_of_zero_stops_at_the_first_check() {
        let mut compiler = all_different_compiler(6);
        let limits = CompileLimits::new().with_time_limit(Duration::ZERO);
        let stopped = compiler.refine_with(usize::MAX, usize::MAX, &limits);
        assert_eq!(stopped, Some(StopReason::TimeLimit));
        assert!(!compiler.mdd().is_exact());
        assert!(compiler.mdd().count_solutions() >= BigUint::from(720u32));
    }

    #[test]
    fn the_limits_are_checked_before_the_interrupt() {
        let mut compiler = all_different_compiler(6);
        let limits = CompileLimits::new().with_time_limit(Duration::ZERO);
        assert_eq!(
            compiler.refine_until(usize::MAX, usize::MAX, &limits, || true),
            Some(StopReason::TimeLimit)
        );
    }

    #[test]
    fn refining_an_unsatisfiable_diagram_stops_for_no_limit() {
        let mut compiler = unsatisfiable();
        let limits = CompileLimits::new().with_time_limit(Duration::ZERO);
        assert_eq!(compiler.refine_with(usize::MAX, usize::MAX, &limits), None);
        assert!(compiler.mdd().is_exact());
    }

    #[test]
    #[should_panic(expected = "the node limit must be at least 1")]
    fn a_node_limit_of_zero_is_refused() {
        let _ = CompileLimits::new().with_node_limit(0);
    }
}

#[test]
fn merging_does_not_read_removed_edges() {
    // Three variables with the domain {0, 1, 2}, and at least two of them take a value in
    // {0, 1}. With the order [2, 1, 0] and no width limit, `merge_nodes` used to
    // take the edges that a split had removed for live ones of the node it merged into,
    // and the solutions [2, 0, 0] and [2, 0, 1] disappeared from the MDD.
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    at_least(&mut problem, vars, vec![0, 1], 2);
    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    let mut compiler = Compiler::new(
        Arc::clone(&problem),
        CompilationHeuristic {
            ordering: OrderingHeuristic::Custom(vec![2, 1, 0]),
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    );
    compiler.refine(usize::MAX, usize::MAX);
    let solutions = get_all_solutions(compiler.mdd());
    for x in 0..3 {
        for y in 0..3 {
            for z in 0..3 {
                let assignment = vec![x, y, z];
                let satisfied = assignment.iter().filter(|&&v| v < 2).count() >= 2;
                assert_eq!(
                    is_solution(assignment.clone(), &solutions),
                    satisfied,
                    "{assignment:?}"
                );
            }
        }
    }
}

#[test]
fn refining_leaves_the_edge_counts_equal_to_the_listed_edges() {
    // Unlinking only deactivates edges and updates the active counts; `clean` drops the
    // deactivated entries. After `refine` (which ends on a clean), every node must count
    // exactly the active edges its lists hold: a drifted count would make the emptiness
    // cascades and the split heuristic read a diagram that is not there.
    for (max_width, passes) in [(1, 1), (3, 1), (usize::MAX, 1), (4, 3)] {
        let mut compiler = all_different_compiler(6);
        compiler.refine(max_width, passes);
        let mdd = compiler.layered();
        for layer in 0..mdd.number_layers() {
            for index in 0..mdd.number_nodes_in_layer(layer) {
                let node = NodeIndex(layer, index);
                assert_eq!(
                    mdd[node].number_parents(),
                    mdd[node]
                        .iter_parents()
                        .filter(|&edge| mdd[edge].is_active())
                        .count(),
                    "parents of {node:?} at width {max_width}"
                );
                assert_eq!(
                    mdd[node].number_children(),
                    mdd[node]
                        .iter_children()
                        .filter(|&edge| mdd[edge].is_active())
                        .count(),
                    "children of {node:?} at width {max_width}"
                );
            }
        }
    }
}

/// An all-different over three variables of two values: no solution.
fn unsatisfiable() -> Compiler {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1]);
    all_different(&mut problem, vars);
    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    Compiler::new(
        problem,
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    )
}

#[test]
fn an_unsatisfiable_diagram_holds_nothing() {
    let compiler = unsatisfiable();
    let mdd = compiler.layered();
    assert!(mdd.is_unsat());
    assert!(mdd.nodes.is_empty());
    assert!(mdd.edges.is_empty());
    assert!(mdd.order.is_empty());
    for kind in &compiler.groups {
        group!(kind, |group| {
            assert!(group.top_down.is_empty() && group.bottom_up.is_empty());
        });
    }
    assert_eq!(mdd.number_layers(), 0);
    let mdd = compiler.mdd();
    assert_eq!(mdd.get_solution(), None);
    assert_eq!(format!("{mdd:?}"), "UNSAT");
}

#[test]
fn refining_an_unsatisfiable_diagram_changes_nothing() {
    let mut compiler = unsatisfiable();
    compiler.refine(usize::MAX, usize::MAX);
    compiler.refine(2, usize::MAX);
    assert!(compiler.layered().is_unsat());
    assert!(compiler.layered().nodes.is_empty());
}

#[test]
fn the_root_and_the_sink_stay_alone_in_their_layer_at_every_width() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(4, vec![0, 1, 2, 3]);
    all_different(&mut problem, vars);
    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    for width in [1, 2, 3, usize::MAX] {
        let mut compiler = Compiler::new(
            Arc::clone(&problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
                ..CompilationHeuristic::default()
            },
            &constraints,
        );
        compiler.refine(width, usize::MAX);
        compiler.mdd().debug_assert_root_and_sink();
        let last_layer = compiler.layered().number_layers() - 1;
        assert_eq!(compiler.layered().root(), NodeIndex(0, 0), "width {width}");
        assert_eq!(
            compiler.layered().sink(),
            NodeIndex(last_layer, 0),
            "width {width}"
        );
        assert_eq!(
            compiler.layered().number_nodes_in_layer(0),
            1,
            "width {width}"
        );
        assert_eq!(
            compiler.layered().number_nodes_in_layer(last_layer),
            1,
            "width {width}"
        );
    }
}

/// Five variables that must all differ, compiled but not refined.
fn five_different_variables() -> Compiler {
    let mut problem = Problem::default();
    let vars = problem.add_variables(5, vec![0, 1, 2, 3, 4]);
    let constraint = crate::constraints::all_different(&mut problem, vars);
    Compiler::new(
        Arc::new(problem),
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &[constraint],
    )
}

#[test]
fn refining_with_growing_widths_keeps_every_solution_and_respects_the_width() {
    let mut compiler = five_different_variables();
    assert!(compiler.mdd().count_solutions() >= 120u32.into());
    for width in [1, 2, 4, 8, 16] {
        compiler.refine(width, usize::MAX);
        let mdd = compiler.mdd();
        let layers = mdd.number_layers();
        assert!((0..layers).all(|layer| mdd.number_nodes_in_layer(layer) <= width));
        // Relaxing never loses a solution: the 120 permutations stay in the diagram.
        assert!(mdd.count_solutions() >= 120u32.into());
    }
}

/// Whether `assignment` (one value per variable) is a path of `mdd`.
fn is_a_path(mdd: &LayeredMdd, assignment: &[isize]) -> bool {
    let mut node = mdd.root();
    for layer in 0..mdd.number_layers() - 1 {
        let variable = mdd.decision_at_layer(layer);
        let next = mdd[node].iter_children().find(|&edge| {
            mdd[edge].is_active()
                && mdd.problem()[variable].value(mdd[edge].assignment()) == assignment[variable.0]
        });
        match next {
            Some(edge) => node = mdd[edge].to(),
            None => return false,
        }
    }
    true
}

#[test]
fn a_solution_names_the_variables_in_the_branching_order() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(4, vec![0, 1, 2]);
    let constraint = not_equals(&mut problem, vars[3], vars[1]);
    let mut compiler = Compiler::new(
        Arc::new(problem),
        CompilationHeuristic {
            ordering: OrderingHeuristic::Custom(vec![3, 1]),
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &[constraint],
    );
    compiler.refine(usize::MAX, usize::MAX);
    let (values, variables) = compiler.mdd().get_solution().expect("satisfiable");
    assert_eq!(variables, vec![VariableIndex(3), VariableIndex(1)]);
    assert_eq!(values.len(), 2);
    assert_ne!(values[0], values[1]);
}

/// Checks that the stored properties describe at least the paths of the diagram: each one
/// joined with the property recomputed from the neighbouring nodes is itself. A property that
/// describes less would filter out solutions. With `same`, they must be equal, as when
/// nothing is left coarse. The stored properties are put back afterwards.
fn assert_properties_cover_the_paths(compiler: &mut Compiler, same: bool, context: &str) {
    let mdd = &compiler.mdd;
    for kind in &mut compiler.groups {
        group!(mut kind, |group| {
            let mut stored = group.clone();
            // Recompute the top-down properties of every active node but the root.
            for layer in 1..mdd.nodes.len() {
                for index in 0..mdd.nodes[layer].len() {
                    if !mdd.nodes[layer][index].is_active() {
                        continue;
                    }
                    group.fold_parents(mdd, NodeIndex(layer, index));
                }
            }
            // Recompute the bottom-up properties, from the sink upwards.
            for layer in (0..mdd.nodes.len() - 1).rev() {
                for index in 0..mdd.nodes[layer].len() {
                    if !mdd.nodes[layer][index].is_active() {
                        continue;
                    }
                    group.fold_children(mdd, NodeIndex(layer, index));
                }
            }
            // The root's top-down and the sink's bottom-up properties are fixed, and not
            // recomputed.
            let layers = stored.top_down.len();
            check_tables(
                mdd,
                (&stored.top_down, &group.top_down),
                &group.propagators,
                1..layers,
                same,
                context,
                "top-down",
            );
            check_tables(
                mdd,
                (&stored.bottom_up, &group.bottom_up),
                &group.propagators,
                0..layers - 1,
                same,
                context,
                "bottom-up",
            );
            std::mem::swap(group, &mut stored);
        });
    }
}

/// Checks one table of properties against a freshly recomputed one, active nodes only. Each
/// stored property, joined with the fresh one, must give itself back (the stored property
/// describes at least the paths of the node); with `same`, it must be the fresh one.
/// A table of properties, `[layer][slot]`.
type PropertyTable<'a, C> = &'a [Vec<<C as Propagator>::Property>];

fn check_tables<C: Propagator>(
    mdd: &LayeredMdd,
    (stored, fresh): (PropertyTable<'_, C>, PropertyTable<'_, C>),
    propagators: &[C],
    layers: std::ops::Range<usize>,
    same: bool,
    context: &str,
    direction: &str,
) {
    for layer in layers {
        for slot in 0..stored[layer].len() {
            let width = propagators.len();
            let index = slot / width;
            if !mdd[NodeIndex(layer, index)].is_active() {
                continue;
            }
            let (stored, fresh) = (&stored[layer][slot], &fresh[layer][slot]);
            let mut joined = stored.clone();
            propagators[slot % width].merge(&mut joined, fresh);
            assert!(
                joined == *stored,
                "{context}: a {direction} property of node ({layer}, {index}) \
                 describes fewer paths than the node holds"
            );
            assert!(
                !same || stored == fresh,
                "{context}: a {direction} property of node ({layer}, {index}) is \
                 coarser than the node's paths"
            );
        }
    }
}

#[test]
fn no_schedule_of_refinements_loses_a_solution() {
    use crate::constraints::{all_different, among, at_least, gcc, not_equals, sum};
    let variables = 5;
    let domain: Vec<isize> = (0..5).collect();
    for case in 0..5 {
        let mut problem = Problem::default();
        let vars = problem.add_variables(variables, domain.clone());
        let constraints = match case {
            0 => vec![gcc(
                &mut problem,
                vars,
                vec![(0, 1, 2), (1, 0, 2), (2, 1, 3)],
            )],
            1 => vec![sum(&mut problem, vars, 9)],
            2 => vec![all_different(&mut problem, vars)],
            3 => vec![
                all_different(&mut problem, vars[..3].to_vec()),
                not_equals(&mut problem, vars[3], vars[4]),
            ],
            _ => vec![
                at_least(&mut problem, vars.clone(), vec![2], 2),
                among(&mut problem, vars, vec![0, 1], 2, 4),
            ],
        };
        let problem = Arc::new(problem);
        // The solutions, by brute force.
        let mut solutions: Vec<Vec<isize>> = vec![];
        let mut assignment = vec![0isize; variables];
        loop {
            if constraints
                .iter()
                .all(|&constraint| problem[constraint].is_satisfied(&assignment))
            {
                solutions.push(assignment.clone());
            }
            let mut position = 0;
            while position < variables {
                assignment[position] += 1;
                if assignment[position] < 5 {
                    break;
                }
                assignment[position] = 0;
                position += 1;
            }
            if position == variables {
                break;
            }
        }
        let mut seed = 7u64;
        let mut next = |bound: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % bound
        };
        let mut schedules: Vec<Vec<usize>> =
            vec![vec![1, 10], vec![5, 9], vec![6, 9], vec![3, 3, 7, 7]];
        for _ in 0..25 {
            let calls = 2 + next(3) as usize;
            schedules.push((0..calls).map(|_| 1 + next(12) as usize).collect());
        }
        for merge in [MergeHeuristic::LessRelaxed, MergeHeuristic::StateSimilarity] {
            for schedule in &schedules {
                let mut compiler = Compiler::new(
                    Arc::clone(&problem),
                    CompilationHeuristic {
                        ordering: OrderingHeuristic::MinDomMaxLinked,
                        merge: merge.clone(),
                        selection: SelectHeuristic::Greedy,
                        ..CompilationHeuristic::default()
                    },
                    &constraints,
                );
                for &width in schedule.iter().chain(&[usize::MAX]) {
                    compiler.refine(width, usize::MAX);
                    let mdd = compiler.layered();
                    assert!(
                        solutions.iter().all(|solution| is_a_path(mdd, solution)),
                        "case {case}, {merge:?}, widths {schedule:?} then {width}: a solution was lost"
                    );
                    assert_properties_cover_the_paths(
                        &mut compiler,
                        width == usize::MAX,
                        &format!("case {case}, {merge:?}, widths {schedule:?} then {width}"),
                    );
                }
                assert_eq!(
                    compiler.mdd().count_solutions(),
                    solutions.len().into(),
                    "case {case}, {merge:?}, widths {schedule:?} then MAX: not exact"
                );
            }
        }
    }
}

#[test]
fn refining_in_several_calls_ends_as_exact_as_refining_once() {
    let exact = {
        let mut compiler = five_different_variables();
        compiler.refine(usize::MAX, usize::MAX);
        compiler.into_mdd()
    };
    let widths = |mdd: &Mdd| -> Vec<usize> {
        (0..mdd.number_layers())
            .map(|l| mdd.number_nodes_in_layer(l))
            .collect()
    };
    for schedule in [
        vec![1, usize::MAX],
        vec![2, usize::MAX],
        vec![4, usize::MAX],
        vec![1, 10, usize::MAX],
        vec![2, 4, 8, usize::MAX],
        vec![3, 3, 7, 7, usize::MAX],
        vec![2, usize::MAX, usize::MAX],
    ] {
        let mut compiler = five_different_variables();
        for &width in &schedule {
            compiler.refine(width, usize::MAX);
        }
        let mdd = compiler.into_mdd();
        assert_eq!(
            mdd.count_solutions(),
            120u32.into(),
            "schedule {schedule:?}"
        );
        assert!(
            (0..mdd.number_layers())
                .flat_map(|layer| mdd.nodes_in_layer(layer))
                .all(|node| !mdd.is_relaxed(node)),
            "schedule {schedule:?}"
        );
        assert!(
            widths(&mdd)
                .iter()
                .zip(widths(&exact))
                .all(|(w, e)| *w >= e)
        );
    }
}

#[test]
fn the_diagram_can_be_read_between_refinements_and_taken_at_the_end() {
    let mut compiler = five_different_variables();
    compiler.refine(16, usize::MAX);
    let coarse_layers = compiler.layered().number_layers();
    compiler.refine(usize::MAX, usize::MAX);
    let mdd = compiler.into_mdd();
    assert_eq!(mdd.number_layers(), coarse_layers);
    assert_eq!(mdd.count_solutions(), 120u32.into());
    let (mut solution, _) = mdd.get_solution().expect("the diagram is satisfiable");
    solution.sort();
    assert_eq!(solution, vec![0, 1, 2, 3, 4]);
}

#[test]
fn the_diagram_lent_between_refinements_follows_them() {
    let mut compiler = five_different_variables();
    compiler.refine(1, usize::MAX);
    let loose = compiler.mdd().count_solutions();
    assert!(loose > 120u32.into());
    // The diagram lent out is made once, then kept while nothing changes.
    assert!(std::ptr::eq(compiler.mdd(), compiler.mdd()));
    compiler.refine(usize::MAX, usize::MAX);
    assert_eq!(compiler.mdd().count_solutions(), 120u32.into());
    for layer in 0..compiler.layered().number_layers() {
        assert_eq!(
            compiler.mdd().number_nodes_in_layer(layer),
            compiler.layered().number_nodes_in_layer(layer)
        );
    }
    // Taken after a read, or without one, the diagram is the same.
    let read = compiler.mdd().count_solutions();
    assert_eq!(compiler.into_mdd().count_solutions(), read);
}

/// A compiler of two different variables, the merge heuristic being `merge`.
fn two_variables_with(merge: MergeHeuristic) -> Compiler {
    let mut problem = Problem::default();
    let x = problem.add_variable(vec![0, 1, 2]);
    let y = problem.add_variable(vec![0, 1, 2]);
    not_equals(&mut problem, x, y);
    let problem = Arc::new(problem);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    Compiler::new(
        problem,
        CompilationHeuristic {
            ordering: OrderingHeuristic::MinDomMaxLinked,
            merge,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &constraints,
    )
}

#[test]
fn most_likely_takes_the_probabilities_it_is_given() {
    let probabilities = vec![vec![0.2, 0.3, 0.5], vec![1.0, 0.0, 0.0]];
    let mut compiler = two_variables_with(MergeHeuristic::MostLikely(probabilities));
    compiler.refine(1, usize::MAX);
    assert!(!compiler.layered().is_unsat());
}

#[test]
#[should_panic(expected = "one row of probabilities per variable")]
fn most_likely_needs_a_row_per_variable() {
    two_variables_with(MergeHeuristic::MostLikely(vec![vec![0.2, 0.3, 0.5]]));
}

#[test]
#[should_panic(expected = "they sum to")]
fn most_likely_needs_distributions() {
    two_variables_with(MergeHeuristic::MostLikely(vec![
        vec![0.2, 0.3, 0.5],
        vec![0.5, 0.5, 0.5],
    ]));
}

#[test]
#[should_panic(expected = "2 probabilities were given for a domain of 3 values")]
fn most_likely_needs_a_probability_per_value() {
    two_variables_with(MergeHeuristic::MostLikely(vec![
        vec![0.5, 0.5],
        vec![0.2, 0.3, 0.5],
    ]));
}

#[test]
fn refining_in_several_calls_gives_the_solutions_of_a_single_refinement_for_every_constraint() {
    use crate::constraints::{among, at_least, gcc, not_equals, sum};
    for case in 0..4 {
        let build = || {
            let mut problem = Problem::default();
            let vars = problem.add_variables(6, vec![0, 1, 2, 3]);
            let constraints = match case {
                0 => vec![gcc(
                    &mut problem,
                    vars,
                    vec![(0, 1, 2), (1, 0, 2), (2, 1, 3)],
                )],
                1 => vec![sum(&mut problem, vars, 9)],
                2 => vec![
                    crate::constraints::all_different(&mut problem, vars[..4].to_vec()),
                    not_equals(&mut problem, vars[4], vars[5]),
                ],
                _ => vec![
                    at_least(&mut problem, vars.clone(), vec![2], 2),
                    among(&mut problem, vars, vec![0, 1], 2, 4),
                ],
            };
            Compiler::new(
                Arc::new(problem),
                CompilationHeuristic {
                    ordering: OrderingHeuristic::MinDomMaxLinked,
                    merge: MergeHeuristic::LessRelaxed,
                    selection: SelectHeuristic::Greedy,
                    ..CompilationHeuristic::default()
                },
                &constraints,
            )
        };
        let mut once = build();
        once.refine(usize::MAX, usize::MAX);
        let expected = once.mdd().count_solutions();
        for schedule in [
            vec![1, usize::MAX],
            vec![3, usize::MAX],
            vec![2, 5, usize::MAX],
        ] {
            let mut compiler = build();
            for &width in &schedule {
                compiler.refine(width, usize::MAX);
            }
            assert_eq!(
                compiler.mdd().count_solutions(),
                expected,
                "case {case}, schedule {schedule:?}"
            );
        }
    }
}

/// For each node, the distinct sets of values on the paths from the root to it.
fn value_sets_of_paths(mdd: &LayeredMdd) -> Vec<Vec<std::collections::BTreeSet<Vec<usize>>>> {
    let mut sets: Vec<Vec<std::collections::BTreeSet<Vec<usize>>>> = (0..mdd.number_layers())
        .map(|layer| vec![Default::default(); mdd.number_nodes_in_layer(layer)])
        .collect();
    sets[0][0].insert(vec![]);
    for layer in 0..mdd.number_layers() - 1 {
        for node in mdd.nodes_in_layer(layer) {
            let here = sets[layer][node.position()].clone();
            for edge in mdd[node].iter_children() {
                let NodeIndex(to_layer, to_position) = mdd[edge].to();
                for set in &here {
                    let mut set = set.clone();
                    set.push(mdd[edge].assignment().0);
                    set.sort();
                    sets[to_layer][to_position].insert(set);
                }
            }
        }
    }
    sets
}

#[test]
fn a_node_is_relaxed_exactly_when_its_paths_differ_or_a_parent_is_relaxed() {
    // The definition of an exact node: every path to it leads to the same state (for
    // `AllDifferent`, takes the same set of values) and its parents are exact.
    for width in [1, 2, 3, 4, 5, 6, 8, 12, 16, usize::MAX] {
        let mut compiler = five_different_variables();
        compiler.refine(width, usize::MAX);
        let mdd = compiler.layered();
        let sets = value_sets_of_paths(mdd);
        let mut expected: Vec<Vec<bool>> = vec![];
        for layer in 0..mdd.number_layers() {
            let relaxed = mdd
                .nodes_in_layer(layer)
                .map(|node| {
                    layer != 0
                        && (sets[layer][node.position()].len() > 1
                            || mdd[node]
                                .iter_parents()
                                .any(|edge| expected[layer - 1][mdd[edge].from().position()]))
                })
                .collect();
            expected.push(relaxed);
        }
        for (layer, expected_in_layer) in expected.iter().enumerate() {
            for node in mdd.nodes_in_layer(layer) {
                assert_eq!(
                    mdd[node].is_relaxed(),
                    expected_in_layer[node.position()],
                    "width {width}, node {node:?}"
                );
            }
        }
    }
}

#[test]
fn the_handed_over_diagram_is_compacted() {
    // The readers of a finished diagram walk the listed nodes and edges: whatever `clean`
    // skipped during the refinement, the end of it must compact everything.
    for width in [1, 3, usize::MAX] {
        let mut compiler = five_different_variables();
        compiler.refine(width, 2);
        let mdd = &compiler.mdd;
        assert_eq!(mdd.stale_nodes, 0, "width {width}");
        assert_eq!(mdd.stale_edges, 0, "width {width}");
        assert_eq!(
            mdd.active_nodes,
            mdd.nodes.iter().map(|layer| layer.len()).sum::<usize>()
        );
        assert_eq!(
            mdd.active_edges,
            mdd.edges.iter().map(|layer| layer.len()).sum::<usize>()
        );
    }
}

#[test]
fn an_exact_diagram_has_no_relaxed_node() {
    let mut compiler = five_different_variables();
    compiler.refine(usize::MAX, usize::MAX);
    let mdd = compiler.layered();
    assert!(
        (0..mdd.number_layers())
            .flat_map(|layer| mdd.nodes_in_layer(layer))
            .all(|node| !mdd[node].is_relaxed())
    );
}

/// A diagram of two `NotEquals`, refined: several nodes per layer.
fn small_compiler() -> Compiler {
    use crate::constraints::not_equals;
    let mut problem = Problem::default();
    let x = problem.add_variables(3, vec![0, 1, 2]);
    not_equals(&mut problem, x[0], x[1]);
    not_equals(&mut problem, x[1], x[2]);
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    let mut compiler = Compiler::new(
        Arc::new(problem),
        CompilationHeuristic::default(),
        &constraints,
    );
    compiler.refine(usize::MAX, usize::MAX);
    compiler
}

#[test]
fn the_invariants_hold_after_refining() {
    small_compiler().check_invariants();
}

#[test]
#[should_panic(expected = "node counters")]
fn the_invariant_check_notices_a_wrong_count() {
    let mut compiler = small_compiler();
    compiler.mdd.active_nodes += 1;
    compiler.check_invariants();
}

#[test]
#[should_panic(expected = "stale row hash")]
fn the_invariant_check_notices_a_stale_row_hash() {
    let mut compiler = small_compiler();
    compiler.row_hashes[1][0] = 12345;
    compiler.check_invariants();
}

#[test]
#[should_panic(expected = "max_width must be at least 1")]
fn refining_to_a_width_of_zero_is_refused() {
    small_compiler().refine(0, 1);
}

#[test]
fn every_kind_of_constraint_has_its_own_number() {
    use crate::constraints::*;
    // One constraint of each kind; `kind_number` must tell them all apart, and count them.
    let mut problem = Problem::default();
    let x = problem.add_variables(3, vec![0, 1, 2]);
    all_different(&mut problem, x.clone());
    among(&mut problem, x.clone(), vec![0], 0, 2);
    at_least(&mut problem, x.clone(), vec![0], 1);
    disjunctive(
        &mut problem,
        x.clone(),
        vec![0; 3],
        vec![9; 3],
        vec![1; 3],
        None,
        None,
        false,
    );
    gcc(&mut problem, x.clone(), vec![(0, 0, 1)]);
    not_equals(&mut problem, x[0], x[1]);
    regular(&mut problem, x.clone(), vec![vec![Some(0); 3]], 0, vec![0]);
    sum(&mut problem, x.clone(), 3);
    table(&mut problem, x.clone(), vec![vec![0, 1, 2]]);
    let mut numbers: Vec<usize> = problem
        .iter_constraints()
        .map(|c| super::kind_number(problem[c].as_ref()).expect("a known kind"))
        .collect();
    // The objective is no constraint of the problem: the compiler adds it.
    let mut objective = Objective::new(0);
    objective.add_linear(x[0], 1);
    numbers.push(super::kind_number(&ObjectiveBound::new(&objective)).expect("a known kind"));
    numbers.sort_unstable();
    assert_eq!(numbers, (0..super::NUMBER_KINDS).collect::<Vec<_>>());
}

#[test]
fn refining_goes_on_when_settling_only_tightens_properties() {
    // Found by `tests/brute_force.rs` (regular, seed 187); order [1, 3, 4, 5, 0, 6, 2]. Settling
    // tightened the properties without removing a node or an edge, so `refine` stopped,
    // leaving a node that mixes x4 = 0 and x4 = 1 although they allow different values of x2:
    // the exact diagram had 10 paths for 8 solutions.
    use crate::constraints::regular;
    let mut problem = Problem::default();
    let v = problem.add_variables(7, vec![0, 1, 2]);
    let automaton = vec![
        vec![Some(1), Some(0), Some(2)],
        vec![Some(1), None, Some(2)],
        vec![Some(3), None, Some(0)],
        vec![Some(0), Some(2), Some(3)],
    ];
    regular(&mut problem, vec![v[3], v[5], v[0]], automaton, 0, vec![0]);
    let automaton = vec![vec![Some(1), None, None], vec![Some(1), Some(0), Some(0)]];
    regular(
        &mut problem,
        vec![v[1], v[3], v[0], v[6], v[2]],
        automaton,
        0,
        vec![0],
    );
    let automaton = vec![
        vec![Some(1), Some(0), None],
        vec![Some(0), Some(1), Some(1)],
    ];
    regular(
        &mut problem,
        vec![v[1], v[4], v[6], v[2]],
        automaton,
        0,
        vec![0, 1],
    );
    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
    let mut compiler = Compiler::new(
        Arc::new(problem),
        CompilationHeuristic::default(),
        &constraints,
    );
    compiler.refine(usize::MAX, usize::MAX);
    assert_eq!(compiler.mdd().count_solutions(), BigUint::from(8u32));
}

#[test]
fn the_live_layers_follow_the_scope_layers_of_the_order() {
    // `NotEquals(vars[3], vars[1])`, branched in the order [3, 1]: the constraint is in scope
    // at layers 0 and 1, so its properties are live at layer 1 only (a scope layer above,
    // and one at or below), and the full bottom-up pass visits it at layers 0 and 1.
    let mut problem = Problem::default();
    let vars = problem.add_variables(4, vec![0, 1, 2]);
    let constraint = not_equals(&mut problem, vars[3], vars[1]);
    let compiler = Compiler::new(
        Arc::new(problem),
        CompilationHeuristic {
            ordering: OrderingHeuristic::Custom(vec![3, 1]),
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &[constraint],
    );
    let position = ConstraintIndex(0);
    let live: Vec<_> = (0..3)
        .map(|layer| compiler.live_constraints(layer))
        .collect();
    assert_eq!(live, vec![vec![], vec![position], vec![]]);
    assert_eq!(
        compiler.full_pass,
        vec![vec![position], vec![position], vec![]]
    );
}

#[test]
fn only_the_live_properties_are_stored() {
    // `AllDifferent` over all the variables (layers 0 to 5) and `NotEquals(vars[1],
    // vars[4])`. The latter is live at layers 2 to 4 only: above, nothing of it is assigned
    // yet; below, it is settled. Its rows are empty elsewhere, at every width, and the
    // diagram is still exact once fully refined.
    let mut problem = Problem::default();
    let vars = problem.add_variables(6, vec![0, 1, 2, 3, 4, 5]);
    let all_different_constraint = all_different(&mut problem, vars.clone());
    let not_equals_constraint = not_equals(&mut problem, vars[1], vars[4]);
    let mut compiler = Compiler::new(
        Arc::new(problem),
        CompilationHeuristic {
            ordering: OrderingHeuristic::Custom(vec![0, 1, 2, 3, 4, 5]),
            merge: MergeHeuristic::LessRelaxed,
            selection: SelectHeuristic::Greedy,
            ..CompilationHeuristic::default()
        },
        &[all_different_constraint, not_equals_constraint],
    );
    for width in [1, 2, 10, usize::MAX] {
        compiler.refine(width, usize::MAX);
        let (group_index, _) = compiler.locate[1];
        group!(&compiler.groups[group_index], |group| {
            for layer in 0..compiler.mdd.number_layers() {
                let live = (2..=4).contains(&layer);
                assert_eq!(group.width_down(layer), usize::from(live), "layer {layer}");
                assert_eq!(group.width_up(layer), usize::from(live), "layer {layer}");
                let stored = compiler.mdd.nodes[layer].len() * usize::from(live);
                assert_eq!(group.top_down[layer].len(), stored, "layer {layer}");
                assert_eq!(group.bottom_up[layer].len(), stored, "layer {layer}");
            }
        });
    }
    // 6! permutations, of which those with vars[1] != vars[4]: all of them.
    assert_eq!(compiler.mdd().count_solutions().to_string(), "720");
}

#[test]
fn splitting_does_not_leave_the_property_tables_oversized() {
    // A 6-colouring of a 12-cycle with chords: at width 3, nodes with up to 18 parent
    // edges are split, so every split pushes several copies into each table. Once a layer
    // is merged back, its vectors must not keep the capacity of the split (see
    // `compact_around`).
    let mut problem = Problem::default();
    let vars = problem.add_variables(12, (0..6).collect());
    for i in 0..12 {
        not_equals(&mut problem, vars[i], vars[(i + 1) % 12]);
        not_equals(&mut problem, vars[i], vars[(i + 5) % 12]);
    }
    let constraints: Vec<_> = problem.iter_constraints().collect();
    let mut compiler = Compiler::new(
        Arc::new(problem),
        CompilationHeuristic::default(),
        &constraints,
    );
    compiler.refine(3, usize::MAX);
    for kind in &compiler.groups {
        group!(kind, |group| {
            for (layer, vector) in group.top_down.iter().chain(&group.bottom_up).enumerate() {
                assert!(
                    vector.capacity()
                        <= 4 * vector
                            .len()
                            .max(4 * group.width_down(layer % group.top_down.len()).max(1))
                            .max(4 * group.width_up(layer % group.top_down.len()).max(1)),
                    "a vector of layer {} holds {} properties in a capacity of {}",
                    layer % group.top_down.len(),
                    vector.len(),
                    vector.capacity()
                );
            }
        });
    }
}

/// The running example of `docs/contributing/data-structures.md`: a, b, c, d over {0, 1, 2},
/// with c0 = NotEquals(a, b), c1 = AllDifferent(b, c, d) and c2 = NotEquals(a, d), refined to a
/// width of 2 in the branching order a, b, c, d.
fn running_example() -> Compiler {
    let mut problem = Problem::default();
    let x = problem.add_variables(4, vec![0, 1, 2]);
    not_equals(&mut problem, x[0], x[1]);
    all_different(&mut problem, vec![x[1], x[2], x[3]]);
    not_equals(&mut problem, x[0], x[3]);
    let constraints: Vec<_> = problem.iter_constraints().collect();
    let heuristic = CompilationHeuristic {
        ordering: OrderingHeuristic::Custom(vec![0, 1, 2, 3]),
        ..CompilationHeuristic::default()
    };
    let mut compiler = Compiler::new(Arc::new(problem), heuristic, &constraints);
    compiler.refine(2, usize::MAX);
    compiler
}

/// The literal assigned to `name` at the top level of a Python script, without whitespace or
/// comments: from `name = ` to the bracket that closes the value.
fn python_literal(script: &str, name: &str) -> String {
    let start = script
        .find(&format!("\n{name} = "))
        .unwrap_or_else(|| panic!("the figure script defines no {name}"))
        + name.len()
        + 4;
    let (mut out, mut depth, mut in_string, mut in_comment) = (String::new(), 0, false, false);
    for c in script[start..].chars() {
        if in_comment {
            in_comment = c != '\n';
            continue;
        }
        match c {
            '"' => in_string = !in_string,
            '#' if !in_string => {
                in_comment = true;
                continue;
            }
            '[' | '{' | '(' if !in_string => depth += 1,
            ']' | '}' | ')' if !in_string => depth -= 1,
            c if c.is_whitespace() && !in_string => continue,
            _ => {}
        }
        out.push(c);
        if depth == 0 && !in_string {
            return out;
        }
    }
    panic!("the value of {name} is not closed");
}

/// A property of the running example as the figures write it, read from its `Debug` text: a
/// `NotEquals` set as `{0,2}`, an `AllDifferent` pair (values on all paths | on some path) as
/// `∅ | 12`.
fn figure_property(debug: &str) -> String {
    let words: Vec<u64> = debug
        .split("Inline(")
        .skip(1)
        .map(|rest| rest[..rest.find(')').unwrap()].parse().unwrap())
        .collect();
    let bits = |word: u64| (0..64).filter(move |b| word >> b & 1 == 1);
    if debug.starts_with("NotEqualsProperty") {
        let values: Vec<String> = bits(words[0]).map(|b| b.to_string()).collect();
        format!("{{{}}}", values.join(","))
    } else if debug.starts_with("AllDifferentProperty") {
        let digits = |word: u64| match bits(word).map(|b| b.to_string()).collect::<String>() {
            empty if empty.is_empty() => "∅".to_string(),
            digits => digits,
        };
        format!("{} | {}", digits(words[0]), digits(words[1]))
    } else {
        panic!("no figure notation for {debug}")
    }
}

/// The figures of the data-structure chapter draw the running example as the compiler holds it.
/// If this fails after a change to the compiler, update the constants of the figure script with
/// the values in the message, run the script, and check the text of the chapter.
#[test]
fn the_figures_of_the_data_structure_chapter_match_the_compiler() {
    let script = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/docs/contributing/figures/data_structures.py"
    ));
    let compiler = running_example();
    let mdd = compiler.layered();
    let layers = 0..mdd.number_layers();

    let nodes: Vec<String> = layers
        .clone()
        .map(|layer| mdd.number_nodes_in_layer(layer).to_string())
        .collect();
    let nodes = format!("[{}]", nodes.join(","));
    let edges: String = (0..mdd.number_layers() - 1)
        .map(|layer| {
            let edges: Vec<String> = (0..mdd.edges[layer].len())
                .map(|position| {
                    let edge = &mdd[EdgeIndex(layer, position)];
                    let value =
                        mdd.problem()[mdd.decision_at_layer(layer)].value(edge.assignment());
                    format!(
                        "({},{},{value})",
                        edge.from().position(),
                        edge.to().position()
                    )
                })
                .collect();
            format!("[{}],", edges.join(","))
        })
        .collect();
    let edges = format!("[{edges}]");

    // Each group's members are named after the constraint they are, `c0` to `c2`.
    let mut names = vec![vec![]; compiler.groups.len()];
    for (constraint, &(group, member)) in compiler.locate.iter().enumerate() {
        names[group].push((member, format!("\"c{constraint}\"")));
    }
    let mut rows = std::collections::BTreeMap::new();
    for (index, kind) in compiler.groups.iter().enumerate() {
        names[index].sort();
        let (name, literal) = group!(kind, |group| {
            let name = if format!("{:?}", group.entry[0]).starts_with("NotEquals") {
                "NE_ROWS"
            } else {
                "AD_ROWS"
            };
            // One entry per live member, as the figures draw them: a shared property is drawn
            // once per member that reads it.
            let table = |properties: &[_], layer: usize, down: bool| {
                let width = if down {
                    group.width_down(layer)
                } else {
                    group.width_up(layer)
                };
                let rows: Vec<String> = (0..mdd.number_nodes_in_layer(layer))
                    .map(|position| {
                        let row = super::row_of(properties, position, width);
                        let row: Vec<String> = group.live_members[layer]
                            .iter()
                            .map(|live| {
                                let column = if down { live.top_down } else { live.bottom_up };
                                let p = &row[column as usize];
                                format!("\"{}\"", figure_property(&format!("{p:?}")))
                            })
                            .collect();
                        format!("[{}]", row.join(","))
                    })
                    .collect();
                format!("[{}]", rows.join(","))
            };
            let literal: String = (1..mdd.number_layers() - 1)
                .map(|layer| {
                    let live: Vec<&str> = group.live_members[layer]
                        .iter()
                        .map(|live| names[index][live.member as usize].1.as_str())
                        .collect();
                    format!(
                        "{layer}:([{}],{},{}),",
                        live.join(","),
                        table(&group.top_down[layer], layer, true),
                        table(&group.bottom_up[layer], layer, false)
                    )
                })
                .collect();
            (name, format!("{{{literal}}}"))
        });
        rows.insert(name, literal);
    }

    let expected = [("NODES", nodes), ("EDGES", edges)].into_iter().chain(rows);
    let stale: Vec<String> = expected
        .filter(|(name, compiled)| python_literal(script, name) != *compiled)
        .map(|(name, compiled)| format!("{name} = {compiled}"))
        .collect();
    assert!(
        stale.is_empty(),
        "docs/contributing/figures/data_structures.py does not hold what the compiler builds; \
         it should read (whitespace aside):\n{}",
        stale.join("\n")
    );
}

// ------------------------------------------------------------------------------------------------
// Shared properties: compiling with them gives the diagram compiling without them gives
// ------------------------------------------------------------------------------------------------

/// A small deterministic random generator for the tests below.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % bound
    }
}

/// A random problem of `NotEquals`, on variables with different domains (shifted, with gaps),
/// with a few constraints of other kinds mixed in when `mixed`. Returns it with the number of its
/// variables.
fn random_not_equals_problem(rng: &mut Lcg, mixed: bool) -> (Problem, usize) {
    let mut problem = Problem::default();
    let n = 5 + rng.next(5) as usize;
    let vars: Vec<VariableIndex> = (0..n)
        .map(|_| {
            let size = 2 + rng.next(4) as isize;
            let domain: Vec<isize> = match rng.next(3) {
                0 => (0..size).collect(),
                1 => (1..=size).collect(),
                _ => (0..size + 2).filter(|&v| v % 3 != 1 || v == 1).collect(),
            };
            problem.add_variable(domain)
        })
        .collect();
    for i in 0..n {
        for j in i + 1..n {
            if rng.next(100) < 45 {
                not_equals(&mut problem, vars[i], vars[j]);
            }
        }
    }
    if mixed {
        let a = rng.next(n as u64) as usize;
        let b = (a + 1 + rng.next(n as u64 - 1) as usize) % n;
        let c = (b + 1) % n;
        if a != c {
            all_different(&mut problem, vec![vars[a], vars[b], vars[c]]);
        }
        sum(&mut problem, vec![vars[0], vars[n - 1]], 3);
        // A repeated variable: no solution, and no property to share.
        if rng.next(4) == 0 {
            not_equals(&mut problem, vars[a], vars[a]);
        }
    }
    (problem, n)
}

/// What two compilations of the same problem must agree on (see [`shape`]).
type Shape = (
    Vec<Vec<(usize, usize, usize)>>,
    Vec<Vec<bool>>,
    bool,
    String,
);

/// What two compilations of the same problem must agree on: per layer, the edges (from, to,
/// value), and the relaxed flag of each node; then whether the diagram is exact, and its number of
/// paths.
fn shape(compiler: &Compiler) -> Shape {
    let mdd = &compiler.mdd;
    if mdd.is_unsat() {
        return (vec![], vec![], true, "0".into());
    }
    let edges = (0..mdd.edges.len())
        .map(|layer| {
            mdd.edges[layer]
                .iter()
                .map(|edge| {
                    (
                        edge.from().position(),
                        edge.to().position(),
                        edge.assignment().0,
                    )
                })
                .collect()
        })
        .collect();
    let relaxed = mdd
        .nodes
        .iter()
        .map(|layer| layer.iter().map(|node| node.is_relaxed()).collect())
        .collect();
    let diagram = compiler.mdd();
    (
        edges,
        relaxed,
        diagram.is_exact(),
        diagram.count_solutions().to_string(),
    )
}

/// True if some group of `compiler` stores fewer columns than live members at some layer.
fn shares_something(compiler: &Compiler) -> bool {
    compiler.groups.iter().any(|kind| {
        group!(kind, |group| (0..group.live_members.len()).any(|layer| {
            group.width_down(layer) < group.live_members[layer].len()
                || group.width_up(layer) < group.live_members[layer].len()
        }))
    })
}

#[test]
fn shared_properties_give_the_diagram_of_properties_of_their_own() {
    let mut rng = Lcg(2026);
    let mut shared_at_least_once = false;
    for case in 0..30 {
        let (problem, n) = random_not_equals_problem(&mut rng, case % 2 == 1);
        // A random order of the variables in the scope of some constraint.
        let mut in_scope = vec![false; n];
        for constraint in problem.iter_constraints() {
            for &variable in problem[constraint].scope() {
                in_scope[*variable] = true;
            }
        }
        let mut order: Vec<usize> = (0..n).filter(|&v| in_scope[v]).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.next(i as u64 + 1) as usize);
        }
        let probabilities: Vec<Vec<f64>> = (0..n)
            .map(|v| {
                let size = problem[VariableIndex(v)].domain_size();
                let raw: Vec<f64> = (0..size).map(|_| 1.0 + rng.next(9) as f64).collect();
                let total: f64 = raw.iter().sum();
                raw.iter().map(|p| p / total).collect()
            })
            .collect();
        let orderings = [
            OrderingHeuristic::MinDomMaxLinked,
            OrderingHeuristic::Custom(order.clone()),
        ];
        let merges = [
            MergeHeuristic::StateSimilarity,
            MergeHeuristic::LessRelaxed,
            MergeHeuristic::MostLikely(probabilities),
        ];
        let problem = Arc::new(problem);
        let constraints: Vec<_> = problem.iter_constraints().collect();
        for ordering in &orderings {
            for merge in &merges {
                let heuristic = || CompilationHeuristic {
                    ordering: ordering.clone(),
                    merge: merge.clone(),
                    selection: SelectHeuristic::Greedy,
                    ..CompilationHeuristic::default()
                };
                let mut shared = Compiler::new(Arc::clone(&problem), heuristic(), &constraints);
                let mut own =
                    Compiler::new_without_sharing(Arc::clone(&problem), heuristic(), &constraints);
                shared_at_least_once |= shares_something(&shared);
                assert!(!shares_something(&own));
                let label = format!("case {case}, {ordering:?}, {merge:?}");
                assert_eq!(shape(&shared), shape(&own), "{label}: width one");
                for (width, passes) in [(1, 1), (2, 1), (3, 2), (5, usize::MAX), (2, usize::MAX)] {
                    shared.refine(width, passes);
                    own.refine(width, passes);
                    assert_eq!(
                        shape(&shared),
                        shape(&own),
                        "{label}: width {width}, {passes} passes"
                    );
                }
                shared.refine(usize::MAX, usize::MAX);
                own.refine(usize::MAX, usize::MAX);
                assert_eq!(shape(&shared), shape(&own), "{label}: exact");
            }
        }
    }
    assert!(shared_at_least_once, "no case shared a property");
}

#[test]
fn not_equals_on_one_variable_share_their_columns() {
    // x before y, z and w, all three linked to x, and y linked to w: the top-down properties of
    // x != y, x != z and x != w are one column; the bottom-up ones of x != w and y != w too.
    let mut problem = Problem::default();
    let v = problem.add_variables(4, (0..3).collect());
    let (x, y, z, w) = (v[0], v[1], v[2], v[3]);
    let constraints = vec![
        not_equals(&mut problem, x, y),
        not_equals(&mut problem, x, z),
        not_equals(&mut problem, x, w),
        not_equals(&mut problem, y, w),
    ];
    let heuristic = CompilationHeuristic {
        ordering: OrderingHeuristic::Custom(vec![0, 1, 2, 3]),
        merge: MergeHeuristic::StateSimilarity,
        selection: SelectHeuristic::Greedy,
        ..CompilationHeuristic::default()
    };
    let compiler = Compiler::new(Arc::new(problem), heuristic, &constraints);
    let (group, _) = compiler.locate[0];
    group!(&compiler.groups[group], |group| {
        // Layer 2 (before z): x != y is settled, x != z, x != w and y != w are live. Top down,
        // the first two read x's column and y != w reads y's; bottom up, x != z reads z's and
        // x != w and y != w read w's.
        let members: Vec<u32> = group.live_members[2].iter().map(|m| m.member).collect();
        assert_eq!(members, vec![1, 2, 3]);
        assert_eq!(group.width_down(2), 2);
        assert_eq!(group.width_up(2), 2);
        // Layer 3 (before w): x != w and y != w, with the columns of x and y top down, and
        // the one of w bottom up.
        assert_eq!(group.width_down(3), 2);
        assert_eq!(group.width_up(3), 1);
    });
}

// ------------------------------------------------------------------------------------------------
// Splitting up to the width (SplitHeuristic::UpToWidth)
// ------------------------------------------------------------------------------------------------

/// The three ways to split, for the tests below.
fn split_heuristics() -> [SplitHeuristic; 3] {
    [
        SplitHeuristic::ThenMerge,
        SplitHeuristic::UpToWidth(KeepHeuristic::MostParents),
        SplitHeuristic::UpToWidth(KeepHeuristic::SpreadStates),
    ]
}

/// A random small problem mixing every kind of constraint the tests can brute-force: NotEquals,
/// AllDifferent, Sum, Among and Table, over at most 6 variables of at most 4 values.
fn random_mixed_problem(rng: &mut Lcg) -> Problem {
    let mut problem = Problem::default();
    let n = 4 + rng.next(3) as usize;
    let vars: Vec<VariableIndex> = (0..n)
        .map(|_| {
            let size = 2 + rng.next(3) as isize;
            let shift = rng.next(2) as isize;
            problem.add_variable((shift..shift + size).collect())
        })
        .collect();
    for i in 0..n {
        for j in i + 1..n {
            if rng.next(100) < 25 {
                not_equals(&mut problem, vars[i], vars[j]);
            }
        }
    }
    let pick = |rng: &mut Lcg, k: usize| -> Vec<VariableIndex> {
        let mut chosen: Vec<VariableIndex> = vec![];
        while chosen.len() < k {
            let v = vars[rng.next(n as u64) as usize];
            if !chosen.contains(&v) {
                chosen.push(v);
            }
        }
        chosen
    };
    if rng.next(2) == 0 {
        let scope = pick(rng, 3);
        all_different(&mut problem, scope);
    }
    let scope = pick(rng, 3);
    sum(&mut problem, scope, 3 + rng.next(3) as isize);
    let scope = pick(rng, 4);
    among(&mut problem, scope, vec![1, 2], 1, 3);
    let scope = pick(rng, 2);
    let tuples: Vec<Vec<isize>> = (0..4)
        .flat_map(|a| (0..4).map(move |b| vec![a, b]))
        .filter(|t| (t[0] + 2 * t[1]) % 3 != 0)
        .collect();
    table(&mut problem, scope, tuples);
    // Every variable in some scope, so that every one has a layer: a constraint that always holds.
    among(&mut problem, vars.clone(), vec![0], 0, n);
    problem
}

/// Every complete assignment of `problem` that satisfies it, sorted.
fn brute_force_solutions(problem: &Problem) -> Vec<Vec<isize>> {
    let mut all: Vec<Vec<isize>> = vec![vec![]];
    for variable in problem.iter_variables() {
        let domain: Vec<isize> = problem[variable].iter_domain().collect();
        all = all
            .into_iter()
            .flat_map(|prefix| {
                domain.iter().map(move |&v| {
                    let mut next = prefix.clone();
                    next.push(v);
                    next
                })
            })
            .collect();
    }
    let mut solutions: Vec<Vec<isize>> =
        all.into_iter().filter(|t| problem.is_solution(t)).collect();
    solutions.sort();
    solutions
}

#[test]
fn every_split_heuristic_keeps_every_solution_within_the_width() {
    let mut rng = Lcg(31);
    for case in 0..40 {
        let problem = random_mixed_problem(&mut rng);
        let solutions = brute_force_solutions(&problem);
        let problem = Arc::new(problem);
        let constraints: Vec<_> = problem.iter_constraints().collect();
        for split in split_heuristics() {
            for merge in [MergeHeuristic::StateSimilarity, MergeHeuristic::LessRelaxed] {
                let mut compiler = Compiler::new(
                    Arc::clone(&problem),
                    CompilationHeuristic {
                        merge: merge.clone(),
                        split,
                        ..CompilationHeuristic::default()
                    },
                    &constraints,
                );
                for (width, passes) in [(1, 1), (2, 1), (3, usize::MAX), (5, 2), (5, usize::MAX)] {
                    compiler.refine(width, passes);
                    let label = format!("case {case}, {split:?}, {merge:?}, width {width}");
                    let mdd = compiler.mdd();
                    if mdd.is_unsat() {
                        assert!(solutions.is_empty(), "{label}: unsat with solutions");
                        continue;
                    }
                    assert!(
                        (0..mdd.number_layers()).all(|l| mdd.number_nodes_in_layer(l) <= width),
                        "{label}: a layer is wider than the width"
                    );
                    let paths = accepted(mdd);
                    for solution in &solutions {
                        assert!(
                            paths.binary_search(solution).is_ok(),
                            "{label}: {solution:?} lost"
                        );
                    }
                }
                compiler.refine(usize::MAX, usize::MAX);
                let label = format!("case {case}, {split:?}, {merge:?}, exact");
                assert_eq!(accepted(compiler.mdd()), solutions, "{label}");
                assert!(
                    compiler.mdd().is_unsat() || compiler.mdd().is_exact(),
                    "{label}"
                );
            }
        }
    }
}

/// Two variables of domain 0..5 and two `Among`, counting {1, 2} and {2, 3}: at width one, the
/// node of layer 1 has five parent edges in four classes, by the counts they bring: value 0 and 4
/// (0, 0), then 1 (1, 0), 2 (1, 1) and 3 (0, 1).
fn four_classes() -> Compiler {
    let mut problem = Problem::default();
    let x = problem.add_variables(2, (0..5).collect());
    let constraints = vec![
        among(&mut problem, x.clone(), vec![1, 2], 0, 2),
        among(&mut problem, x, vec![2, 3], 0, 2),
    ];
    Compiler::new(
        Arc::new(problem),
        CompilationHeuristic {
            ordering: OrderingHeuristic::Custom(vec![0, 1]),
            ..CompilationHeuristic::default()
        },
        &constraints,
    )
}

/// The values of the parent edges of each active node of layer 1, the original node first.
fn parent_values(compiler: &Compiler, nodes: &[NodeIndex]) -> Vec<Vec<usize>> {
    nodes
        .iter()
        .map(|&node| {
            let mut values: Vec<usize> = compiler
                .mdd
                .active_parents(node)
                .map(|edge| compiler.mdd[edge].assignment().0)
                .collect();
            values.sort();
            values
        })
        .collect()
}

#[test]
fn with_room_for_every_class_each_gets_a_node() {
    for keep in [KeepHeuristic::MostParents, KeepHeuristic::SpreadStates] {
        let mut compiler = four_classes();
        let nodes = compiler.split_node_up_to(NodeIndex(1, 0), 3, keep);
        assert_eq!(
            parent_values(&compiler, &nodes),
            vec![vec![0, 4], vec![1], vec![2], vec![3]],
            "{keep:?}"
        );
    }
}

#[test]
fn most_parents_keeps_the_largest_classes_and_the_earlier_on_a_tie() {
    let mut compiler = four_classes();
    let nodes = compiler.split_node_up_to(NodeIndex(1, 0), 1, KeepHeuristic::MostParents);
    // The class of 0 and 4 moves out; the others stay on the original node.
    assert_eq!(
        parent_values(&compiler, &nodes),
        vec![vec![1, 2, 3], vec![0, 4]]
    );

    let mut compiler = four_classes();
    let nodes = compiler.split_node_up_to(NodeIndex(1, 0), 2, KeepHeuristic::MostParents);
    assert_eq!(
        parent_values(&compiler, &nodes),
        vec![vec![2, 3], vec![0, 4], vec![1]]
    );
}

#[test]
fn spread_states_keeps_classes_spread_over_the_ranking() {
    // Ranked by the counts they bring, (0, 0) < (0, 1) < (1, 0) < (1, 1): the classes of 0 and 4,
    // 3, 1 and 2. With room for one, the middle rank (2): the class of 1. With room for two,
    // ranks 1 and 3: the classes of 3 and of 2, made in class order (2 before 3).
    let mut compiler = four_classes();
    let nodes = compiler.split_node_up_to(NodeIndex(1, 0), 1, KeepHeuristic::SpreadStates);
    assert_eq!(
        parent_values(&compiler, &nodes),
        vec![vec![0, 2, 3, 4], vec![1]]
    );

    let mut compiler = four_classes();
    let nodes = compiler.split_node_up_to(NodeIndex(1, 0), 2, KeepHeuristic::SpreadStates);
    assert_eq!(
        parent_values(&compiler, &nodes),
        vec![vec![0, 1, 4], vec![2], vec![3]]
    );
}

#[test]
fn up_to_width_fills_a_layer_in_one_pass() {
    // All-different over six variables of six values, at width 4: one pass fills every layer
    // whose node has enough classes, with no merge.
    let mut problem = Problem::default();
    let vars = problem.add_variables(6, (0..6).collect());
    let constraint = all_different(&mut problem, vars);
    let problem = Arc::new(problem);
    for keep in [KeepHeuristic::MostParents, KeepHeuristic::SpreadStates] {
        let mut compiler = Compiler::new(
            Arc::clone(&problem),
            CompilationHeuristic {
                split: SplitHeuristic::UpToWidth(keep),
                ..CompilationHeuristic::default()
            },
            &[constraint],
        );
        compiler.refine(4, 1);
        let mdd = compiler.mdd();
        for layer in 2..5 {
            assert_eq!(
                mdd.number_nodes_in_layer(layer),
                4,
                "{keep:?}, layer {layer}"
            );
        }
    }
}

#[test]
fn up_to_width_merges_a_layer_refined_to_a_smaller_width() {
    let mut rng = Lcg(5);
    for _ in 0..10 {
        let problem = random_mixed_problem(&mut rng);
        let solutions = brute_force_solutions(&problem);
        let problem = Arc::new(problem);
        let constraints: Vec<_> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::clone(&problem),
            CompilationHeuristic {
                split: SplitHeuristic::UpToWidth(KeepHeuristic::MostParents),
                ..CompilationHeuristic::default()
            },
            &constraints,
        );
        compiler.refine(6, usize::MAX);
        compiler.refine(2, usize::MAX);
        let mdd = compiler.mdd();
        if mdd.is_unsat() {
            assert!(solutions.is_empty());
            continue;
        }
        assert!((0..mdd.number_layers()).all(|l| mdd.number_nodes_in_layer(l) <= 2));
        let paths = accepted(mdd);
        assert!(solutions.iter().all(|s| paths.binary_search(s).is_ok()));
    }
}

#[test]
fn a_node_limit_stops_up_to_width_between_two_splits() {
    // A colouring whose width-four diagram has far more than 40 nodes.
    let mut problem = Problem::default();
    let vars = problem.add_variables(12, (0..4).collect());
    for i in 0..12 {
        not_equals(&mut problem, vars[i], vars[(i + 1) % 12]);
        not_equals(&mut problem, vars[i], vars[(i + 5) % 12]);
    }
    let constraints: Vec<_> = problem.iter_constraints().collect();
    let mut compiler = Compiler::new(
        Arc::new(problem),
        CompilationHeuristic {
            split: SplitHeuristic::UpToWidth(KeepHeuristic::SpreadStates),
            ..CompilationHeuristic::default()
        },
        &constraints,
    );
    let limits = CompileLimits::new().with_node_limit(30);
    assert_eq!(
        compiler.refine_with(4, usize::MAX, &limits),
        Some(StopReason::NodeLimit)
    );
    // Stopped mid-way, the diagram is still checked (in debug builds) and refines on.
    compiler.refine(4, usize::MAX);
    assert!(compiler.mdd().number_nodes() > 30);
}
