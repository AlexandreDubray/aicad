use crate::constraints::*;
use crate::mdd::compiler::test_mdd::*;
use crate::modelling::*;
use rustc_hash::FxHasher;
use std::hash::Hasher;

// ----------------------------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------------------------

/// The jobs of a test: `(release, deadline, duration)` of each, in this order.
type Spec = Vec<(isize, isize, isize)>;

/// Two jobs that have to be first or second, and a free one; job 1 has to end before 4.
fn tight() -> Spec {
    vec![(0, 10, 3), (0, 4, 2), (0, 10, 2)]
}

fn lists(spec: &Spec) -> (Vec<isize>, Vec<isize>, Vec<isize>) {
    (
        spec.iter().map(|j| j.0).collect(),
        spec.iter().map(|j| j.1).collect(),
        spec.iter().map(|j| j.2).collect(),
    )
}

/// `n` variables over the jobs `0..n`, and the constraint over them with the identity
/// ordering already set.
fn disj(spec: &Spec) -> Disjunctive {
    let n = spec.len() as isize;
    let mut problem = Problem::default();
    let vars = problem.add_variables(spec.len(), (0..n).collect());
    let (r, d, p) = lists(spec);
    let mut c = Disjunctive::new(vars.clone(), r, d, p, None, None, false, &problem);
    c.update_variable_ordering(&vars);
    c
}

/// The problem with only the constraint over its `n` variables.
fn problem_of(spec: &Spec) -> Problem {
    let n = spec.len() as isize;
    let mut problem = Problem::default();
    let vars = problem.add_variables(spec.len(), (0..n).collect());
    let (r, d, p) = lists(spec);
    disjunctive(&mut problem, vars, r, d, p, None, None, false);
    problem
}

/// The permutations of `0..n` that can be scheduled, found by a search that does not use
/// the constraint: jobs are added one at a time, keeping the time at which the machine is
/// free.
fn expected(spec: &Spec) -> Vec<Vec<isize>> {
    fn extend(
        spec: &Spec,
        free_at: isize,
        used: &mut Vec<bool>,
        prefix: &mut Vec<isize>,
        out: &mut Vec<Vec<isize>>,
    ) {
        if prefix.len() == spec.len() {
            out.push(prefix.clone());
            return;
        }
        for job in 0..spec.len() {
            if used[job] {
                continue;
            }
            let (release, deadline, duration) = spec[job];
            let start = if free_at > release { free_at } else { release };
            if start + duration > deadline {
                continue;
            }
            used[job] = true;
            prefix.push(job as isize);
            extend(spec, start + duration, used, prefix, out);
            prefix.pop();
            used[job] = false;
        }
    }
    let mut out = vec![];
    extend(
        spec,
        isize::MIN / 2,
        &mut vec![false; spec.len()],
        &mut vec![],
        &mut out,
    );
    out.sort();
    out
}

/// The property of a single path that places `jobs` in this order, top-down, built the way the
/// compiler builds it.
fn top_down(c: &Disjunctive, jobs: &[isize]) -> DisjunctiveProperty {
    let mut property = c.empty_property();
    for &job in jobs {
        let mut next = c.identity_property();
        c.fold(&mut next, &property, job, true);
        property = next;
    }
    property
}

/// The property of a single path that places `jobs` in this order, read from the sink.
fn bottom_up(c: &Disjunctive, jobs: &[isize]) -> DisjunctiveProperty {
    let mut property = c.empty_property_backward();
    for &job in jobs.iter().rev() {
        let mut next = c.identity_property();
        c.fold_backward(&mut next, &property, job, true);
        property = next;
    }
    property
}

fn merged(constraint: &Disjunctive, properties: &[DisjunctiveProperty]) -> DisjunctiveProperty {
    let mut result = properties[0].clone();
    for other in &properties[1..] {
        constraint.merge(&mut result, other);
    }
    result
}

/// `[ect_best, ect_worst, lst_best, lst_worst]`, the last four numbers of the order key.
fn times(constraint: &Disjunctive, property: &DisjunctiveProperty) -> [isize; 4] {
    let mut key = Vec::with_capacity(8);
    constraint.push_order_key(property, &mut key);
    // With setup times the key ends with the job at the open end.
    let n = key.len().min(6);
    [
        key[n - 4] as isize,
        key[n - 3] as isize,
        key[n - 2] as isize,
        key[n - 1] as isize,
    ]
}

fn hash_of(property: &DisjunctiveProperty) -> u64 {
    use std::hash::Hash as _;
    let mut hasher = FxHasher::default();
    property.hash(&mut hasher);
    hasher.finish()
}

/// The order key of a property, collected into a vector so the tests can compare lengths.
fn order_key(constraint: &Disjunctive, property: &DisjunctiveProperty) -> Vec<f64> {
    let mut key = Vec::new();
    constraint.push_order_key(property, &mut key);
    key
}

struct Lcg(u64);

impl Lcg {
    fn below(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % bound
    }
}

/// `n` random jobs: small durations, windows that are sometimes tight.
fn random_spec(rng: &mut Lcg, n: usize) -> Spec {
    let total = 2 * n as u64;
    (0..n)
        .map(|_| {
            let release = rng.below(total) as isize;
            let duration = 1 + rng.below(4) as isize;
            let slack = rng.below(total + 2) as isize;
            (release, release + duration + slack, duration)
        })
        .collect()
}

fn all_tuples(n: usize, values: isize) -> Vec<Vec<isize>> {
    let mut all: Vec<Vec<isize>> = vec![vec![]];
    for _ in 0..n {
        all = all
            .into_iter()
            .flat_map(|prefix| {
                (0..values).map(move |v| {
                    let mut t = prefix.clone();
                    t.push(v);
                    t
                })
            })
            .collect();
    }
    all
}

// ----------------------------------------------------------------------------------------
// Construction, scope and key
// ----------------------------------------------------------------------------------------

#[test]
#[should_panic(expected = "repeated")]
fn a_repeated_variable_is_refused() {
    let mut problem = Problem::default();
    let x = problem.add_variable(vec![0, 1]);
    let y = problem.add_variable(vec![0, 1]);
    Disjunctive::new(
        vec![x, y, x],
        vec![0; 3],
        vec![9; 3],
        vec![1; 3],
        None,
        None,
        false,
        &problem,
    );
}

#[test]
#[should_panic(expected = "deadline has 1 entries for a scope of 2")]
fn a_list_of_the_wrong_length_is_refused() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![0, 1]);
    Disjunctive::new(
        vars,
        vec![0, 0],
        vec![9],
        vec![1, 1],
        None,
        None,
        false,
        &problem,
    );
}

#[test]
#[should_panic(expected = "job 1 has a negative duration")]
fn a_negative_duration_is_refused() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![0, 1]);
    Disjunctive::new(
        vars,
        vec![0, 0],
        vec![9, 9],
        vec![1, -1],
        None,
        None,
        false,
        &problem,
    );
}

#[test]
fn scope_name_and_structural_key() {
    let spec = tight();
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    let (r, d, p) = lists(&spec);
    let c = Disjunctive::new(
        vars.clone(),
        r.clone(),
        d.clone(),
        p.clone(),
        None,
        None,
        false,
        &problem,
    );
    assert_eq!(c.scope().to_vec(), vars);
    assert_eq!(c.name(), "Disjunctive");
    assert_eq!(
        c.structural_key(&problem),
        ConstraintShapeKey::Disjunctive {
            arity: 3,
            release: r,
            deadline: d,
            duration: p,
            precedences: vec![],
            setup_times: None,
            setup_relaxation: SetupRelaxation::LastJob,
            padding: false,
        }
    );
}

#[test]
fn the_scope_is_read_as_a_sequence() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    let c = Disjunctive::new(
        vars.clone(),
        vec![0; 3],
        vec![9; 3],
        vec![1; 3],
        None,
        None,
        false,
        &problem,
    );
    assert_eq!(
        c.precedence_edges(),
        vec![(vars[0], vars[1]), (vars[1], vars[2])]
    );
}

#[test]
fn layers_in_scope_follow_the_variable_ordering() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(4, vec![0, 1]);
    let mut c = Disjunctive::new(
        vec![vars[1], vars[3]],
        vec![0; 2],
        vec![9; 2],
        vec![1; 2],
        None,
        None,
        false,
        &problem,
    );
    c.update_variable_ordering(&[vars[0], vars[1], vars[2], vars[3]]);
    assert!(!c.is_layer_in_scope(0));
    assert!(c.is_layer_in_scope(1));
    assert!(!c.is_layer_in_scope(2));
    assert!(c.is_layer_in_scope(3));
}

#[test]
#[should_panic(expected = "declared relative order")]
fn an_ordering_that_swaps_the_scope_is_refused() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![0, 1]);
    let mut c = Disjunctive::new(
        vars.clone(),
        vec![0; 2],
        vec![9; 2],
        vec![1; 2],
        None,
        None,
        false,
        &problem,
    );
    c.update_variable_ordering(&[vars[1], vars[0]]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic]
fn is_layer_in_scope_panics_before_the_ordering_is_set() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![0, 1]);
    Disjunctive::new(
        vars,
        vec![0; 2],
        vec![9; 2],
        vec![1; 2],
        None,
        None,
        false,
        &problem,
    )
    .is_layer_in_scope(0);
}

// ----------------------------------------------------------------------------------------
// is_satisfied: the specification, with no MDD involved
// ----------------------------------------------------------------------------------------

#[test]
fn is_satisfied_agrees_with_the_search_on_every_tuple() {
    let mut rng = Lcg(2024);
    for _ in 0..60 {
        let n = 1 + rng.below(4) as usize;
        let spec = random_spec(&mut rng, n);
        let c = disj(&spec);
        let feasible = expected(&spec);
        // Values from -1 to n, so that values that are not jobs are covered.
        for tuple in all_tuples(n, n as isize + 2) {
            let tuple: Vec<isize> = tuple.iter().map(|v| v - 1).collect();
            assert_eq!(
                c.is_satisfied(&tuple),
                feasible.contains(&tuple),
                "{spec:?} on {tuple:?}"
            );
        }
    }
}

#[test]
fn is_satisfied_on_hand_written_cases() {
    // Job 1 ends before 4: only these three orders work (see `tight`).
    let c = disj(&tight());
    assert!(c.is_satisfied(&[1, 0, 2]));
    assert!(c.is_satisfied(&[1, 2, 0]));
    assert!(c.is_satisfied(&[2, 1, 0]));
    assert!(!c.is_satisfied(&[0, 1, 2])); // job 1 ends at 5
    assert!(!c.is_satisfied(&[2, 0, 1])); // job 1 ends at 7
    assert!(!c.is_satisfied(&[1, 1, 2])); // not a permutation
    assert!(!c.is_satisfied(&[1, 0, 3])); // not a job
    assert!(!c.is_satisfied(&[1, 0, -1]));
}

#[test]
fn a_job_waits_for_its_release_date() {
    // Job 0 is released at 5 and takes 2, job 1 has to end by 8.
    let spec = vec![(5, 20, 2), (0, 8, 2)];
    let c = disj(&spec);
    assert!(c.is_satisfied(&[1, 0])); // 0..2, then 5..7
    assert!(!c.is_satisfied(&[0, 1])); // 5..7, then 7..9: too late for job 1
    assert_eq!(expected(&spec), vec![vec![1, 0]]);
}

#[test]
fn a_zero_duration_job_needs_no_time() {
    let spec = vec![(0, 0, 0), (0, 2, 2)];
    let c = disj(&spec);
    assert!(c.is_satisfied(&[0, 1]));
    // Job 0 would start at 2, after its deadline, even though it takes no time.
    assert!(!c.is_satisfied(&[1, 0]));
}

#[test]
fn empty_and_single_scopes() {
    let problem = Problem::default();
    let empty = Disjunctive::new(vec![], vec![], vec![], vec![], None, None, false, &problem);
    assert!(empty.is_satisfied(&[]));
    let c = disj(&vec![(2, 5, 3)]);
    assert!(c.is_satisfied(&[0]));
    let late = disj(&vec![(2, 4, 3)]);
    assert!(!late.is_satisfied(&[0]));
}

#[test]
fn huge_dates_do_not_overflow() {
    // The end of the first job saturates instead of wrapping around, and is late.
    let spec = vec![(isize::MAX - 1, isize::MAX - 1, 5), (0, 3, 1)];
    let c = disj(&spec);
    assert!(!c.is_satisfied(&[0, 1]));
    assert!(!c.is_satisfied(&[1, 0]));
}

// ----------------------------------------------------------------------------------------
// The property, without any MDD
// ----------------------------------------------------------------------------------------

#[test]
fn the_earliest_completion_of_a_path_is_the_schedule() {
    // Jobs of `tight`, then job 0 released at 2: 3 + 2 ... checked by hand.
    let spec = vec![(2, 20, 3), (0, 14, 4), (1, 14, 2)];
    let c = disj(&spec);
    assert_eq!(
        times(&c, &top_down(&c, &[])),
        [isize::MIN, isize::MIN, isize::MAX, isize::MAX]
    );
    // Job 2 starts at 1, ends at 3. Then job 1 starts at 3, ends at 7. Then job 0 at 7..10.
    assert_eq!(times(&c, &top_down(&c, &[2]))[..2], [3, 3]);
    assert_eq!(times(&c, &top_down(&c, &[2, 1]))[..2], [7, 7]);
    assert_eq!(times(&c, &top_down(&c, &[2, 1, 0]))[..2], [10, 10]);
    // Job 0 first waits for its release date: 2..5.
    assert_eq!(times(&c, &top_down(&c, &[0]))[..2], [5, 5]);
}

#[test]
fn the_latest_start_of_a_path_is_the_schedule_read_backwards() {
    let spec = vec![(2, 20, 3), (0, 14, 4), (1, 14, 2)];
    let c = disj(&spec);
    // Nothing after: no limit.
    assert_eq!(
        times(&c, &bottom_up(&c, &[]))[2..],
        [isize::MAX, isize::MAX]
    );
    // Job 1 last: starts by 14 - 4 = 10. Job 2 before it: ends by 10, so starts by 8.
    assert_eq!(times(&c, &bottom_up(&c, &[1]))[2..], [10, 10]);
    assert_eq!(times(&c, &bottom_up(&c, &[2, 1]))[2..], [8, 8]);
    // Job 0 before them: ends by 8, starts by 5.
    assert_eq!(times(&c, &bottom_up(&c, &[0, 2, 1]))[2..], [5, 5]);
    // The deadline of the job itself can be the binding one.
    assert_eq!(times(&c, &bottom_up(&c, &[0]))[2..], [17, 17]);
}

#[test]
fn folding_two_parents_keeps_the_best_and_the_worst_case() {
    let spec = vec![(0, 50, 3), (0, 50, 5), (0, 50, 1)];
    let c = disj(&spec);
    // Jobs 0 and 1 in both orders end at 8; with job 2 after, 9. Job 0 alone ends at 3.
    let a = top_down(&c, &[0]);
    let b = top_down(&c, &[1]);
    let mut node = c.identity_property();
    c.fold(&mut node, &a, 2, true);
    c.fold(&mut node, &b, 2, true);
    // Through job 0: 3 + 1 = 4. Through job 1: 5 + 1 = 6.
    assert_eq!(times(&c, &node)[..2], [4, 6]);
    assert!(!c.is_single_state(&node, 0));
}

#[test]
fn the_same_jobs_in_two_orders_are_not_one_state() {
    let spec = vec![(0, 50, 3), (4, 50, 5), (0, 50, 1)];
    let c = disj(&spec);
    // Job 1 is released at 4: [0, 1] ends at 9, [1, 0] ends at 9 + 3 = 12.
    let m = merged(&c, &[top_down(&c, &[0, 1]), top_down(&c, &[1, 0])]);
    assert_eq!(times(&c, &m)[..2], [9, 12]);
    assert!(!c.is_single_state(&m, 0));
    // When the time agrees, it is one state.
    let spec = vec![(0, 50, 3), (0, 50, 5), (0, 50, 1)];
    let c = disj(&spec);
    let m = merged(&c, &[top_down(&c, &[0, 1]), top_down(&c, &[1, 0])]);
    assert_eq!(times(&c, &m)[..2], [8, 8]);
    assert!(c.is_single_state(&m, 0));
}

#[test]
fn the_empty_and_the_identity_properties() {
    let c = disj(&tight());
    assert!(c.is_single_state(&c.empty_property(), 0));
    assert!(c.is_single_state(&c.empty_property_backward(), 0));
    assert!(!c.is_single_state(&c.identity_property(), 0));
    assert_ne!(c.identity_property(), c.empty_property());
}

#[test]
fn identity_is_neutral_for_merge() {
    let c = disj(&tight());
    for property in [
        top_down(&c, &[1, 0]),
        bottom_up(&c, &[1, 0]),
        c.empty_property(),
    ] {
        let mut with_identity = property.clone();
        c.merge(&mut with_identity, &c.identity_property());
        assert!(with_identity == property);
    }
}

#[test]
fn eq_and_hash_see_the_sets_and_the_times() {
    let spec = vec![(0, 50, 3), (4, 50, 5), (0, 50, 1)];
    let c = disj(&spec);
    let p01 = top_down(&c, &[0, 1]);
    let p10 = top_down(&c, &[1, 0]);
    // The same jobs, a different time.
    assert_ne!(p01, p10);
    assert_ne!(hash_of(&p01), hash_of(&p10));
    assert!(p01 == top_down(&c, &[0, 1]));
    assert_eq!(hash_of(&p01), hash_of(&top_down(&c, &[0, 1])));
    // The same time, different jobs: [2, 0] ends at 4 (job 2: 0..1, job 0: 1..4),
    // [0, 2] ends at 4 as well (0..3, 3..4).
    let a = top_down(&c, &[2, 0]);
    let b = top_down(&c, &[0, 2]);
    assert_eq!(times(&c, &a)[..2], times(&c, &b)[..2]);
    assert!(a == b);
    let c2 = top_down(&c, &[2, 1]);
    assert_ne!(a, c2);
}

#[test]
fn out_of_scope_layers_copy_the_property() {
    let c = disj(&tight());
    let parent = top_down(&c, &[1, 0]);
    let mut child = c.identity_property();
    c.fold(&mut child, &parent, 99, false);
    assert!(child == parent);
    let below = bottom_up(&c, &[0, 2]);
    let mut above = c.identity_property();
    c.fold_backward(&mut above, &below, 99, false);
    assert!(above == below);
}

#[test]
fn an_edge_that_is_not_a_job_contributes_nothing() {
    let c = disj(&tight());
    let parent = top_down(&c, &[1]);
    let mut child = c.identity_property();
    c.fold(&mut child, &parent, 7, true);
    c.fold(&mut child, &parent, -2, true);
    assert!(child == c.identity_property());
}

#[test]
fn the_order_key_has_a_fixed_length_and_is_finite() {
    let c = disj(&tight());
    let length = order_key(&c, &c.empty_property()).len();
    for property in [
        c.identity_property(),
        c.empty_property(),
        top_down(&c, &[1, 2]),
        bottom_up(&c, &[1, 2]),
    ] {
        let key = order_key(&c, &property);
        assert_eq!(key.len(), length);
        assert!(key.iter().all(|x| x.is_finite()));
    }
}

// ----------------------------------------------------------------------------------------
// is_assignment_invalid called directly on properties
// ----------------------------------------------------------------------------------------

/// Is job `job` at layer `layer` removed, given the jobs `above` (before) and `below` (after)?
fn removed(c: &Disjunctive, above: &[isize], job: isize, below: &[isize]) -> bool {
    c.is_assignment_invalid(
        &top_down(c, above),
        &bottom_up(c, below),
        above.len(),
        c.symbol(job),
    )
}

#[test]
fn a_job_that_cannot_end_in_time_is_removed() {
    // `tight`: job 1 ends by 4. After job 0 (ends at 3) it would end at 5.
    let c = disj(&tight());
    assert!(removed(&c, &[0], 1, &[2]));
    assert!(!removed(&c, &[2], 1, &[0]));
    assert!(!removed(&c, &[], 1, &[0, 2]));
}

#[test]
fn a_job_that_makes_the_next_one_late_is_removed() {
    // Placing job 0 (3) first makes job 1 end at 5 > 4, which only the latest start of what
    // remains can tell: the edge of job 0 itself ends at 3 <= 10.
    let c = disj(&tight());
    assert!(removed(&c, &[], 0, &[1, 2]));
    assert!(removed(&c, &[], 0, &[2, 1]));
    // Job 1 first, then anything: fine.
    assert!(!removed(&c, &[], 1, &[0, 2]));
}

#[test]
fn a_job_that_waits_for_its_release_date_ends_late() {
    let spec = vec![(5, 6, 2), (0, 20, 1)];
    let c = disj(&spec);
    // Job 0 cannot end before 7, whatever comes before it.
    assert!(removed(&c, &[], 0, &[1]));
    assert!(removed(&c, &[1], 0, &[]));
}

#[test]
fn a_job_that_is_already_placed_is_removed() {
    let c = disj(&tight());
    assert!(removed(&c, &[1], 1, &[0]));
    assert!(removed(&c, &[2], 0, &[0]));
}

#[test]
fn a_value_that_is_not_a_job_is_removed() {
    let c = disj(&tight());
    for value in [-1, 3, 17] {
        assert!(c.is_assignment_invalid(
            &c.empty_property(),
            &c.empty_property_backward(),
            0,
            c.symbol(value)
        ));
    }
}

#[test]
fn a_job_that_would_be_placed_nowhere_is_removed() {
    // Rule 2 on merged nodes: above, the paths place job 0 or job 1, never job 2; below,
    // the paths place job 0 or job 1. Placing job 0 here leaves job 2 nowhere.
    let spec = vec![(0, 99, 1), (0, 99, 1), (0, 99, 1), (0, 99, 1)];
    let c = disj(&spec);
    let above = merged(&c, &[top_down(&c, &[0]), top_down(&c, &[1])]);
    let below = merged(&c, &[bottom_up(&c, &[0, 1]), bottom_up(&c, &[1, 0])]);
    // Layer 1 of 4. Some above: {0, 1}; some below: {0, 1}. Union with job 2: 3 < 4.
    assert!(c.is_assignment_invalid(&above, &below, 1, c.symbol(2)));
    // On the exact properties of the path 0, 1, 2, 3 the same edge is fine.
    assert!(!removed(&c, &[0], 1, &[2, 3]));
}

#[test]
fn a_node_with_no_path_has_no_valid_edge() {
    let c = disj(&tight());
    for job in 0..3 {
        assert!(c.is_assignment_invalid(
            &c.identity_property(),
            &c.empty_property_backward(),
            0,
            c.symbol(job)
        ));
        assert!(c.is_assignment_invalid(
            &c.empty_property(),
            &c.identity_property(),
            0,
            c.symbol(job)
        ));
    }
}

#[test]
fn a_single_path_is_removed_exactly_when_it_violates_the_constraint() {
    // On the exact properties of one path, the filtering removes some edge of every path
    // that is not a solution, and none of a solution.
    let mut rng = Lcg(77);
    for _ in 0..40 {
        let n = 2 + rng.below(3) as usize;
        let spec = random_spec(&mut rng, n);
        let c = disj(&spec);
        for tuple in all_tuples(n, n as isize) {
            let some_edge_removed = (0..n).any(|k| {
                c.is_assignment_invalid(
                    &top_down(&c, &tuple[..k]),
                    &bottom_up(&c, &tuple[k + 1..]),
                    k,
                    c.symbol(tuple[k]),
                )
            });
            assert_eq!(
                some_edge_removed,
                !c.is_satisfied(&tuple),
                "{spec:?} on {tuple:?}"
            );
        }
    }
}

// ----------------------------------------------------------------------------------------
// Compiled MDDs against the search
// ----------------------------------------------------------------------------------------

#[test]
fn the_exact_mdd_of_the_hand_made_case() {
    let mdd = compile(problem_of(&tight()), vec![0, 1, 2], usize::MAX);
    assert_eq!(
        accepted(&mdd),
        vec![vec![1, 0, 2], vec![1, 2, 0], vec![2, 1, 0]]
    );
}

#[test]
fn the_exact_mdd_agrees_with_the_search_on_random_instances() {
    let mut rng = Lcg(5150);
    for _ in 0..120 {
        let n = 1 + rng.below(5) as usize;
        let spec = random_spec(&mut rng, n);
        let mdd = compile(problem_of(&spec), (0..n).collect(), usize::MAX);
        assert_eq!(accepted(&mdd), expected(&spec), "{spec:?}");
    }
}

#[test]
fn the_order_of_the_heuristic_is_repaired_to_the_declared_one() {
    let spec = tight();
    for order in [vec![2, 1, 0], vec![1, 0, 2], vec![0, 2, 1]] {
        let mdd = compile(problem_of(&spec), order.clone(), usize::MAX);
        assert_eq!(accepted(&mdd), expected(&spec), "order {order:?}");
    }
}

#[test]
fn relaxed_mdds_never_lose_a_solution() {
    let mut rng = Lcg(31337);
    for _ in 0..80 {
        let n = 2 + rng.below(4) as usize;
        let spec = random_spec(&mut rng, n);
        let want = expected(&spec);
        for width in [1usize, 2, 3, usize::MAX] {
            let mdd = compile(problem_of(&spec), (0..n).collect(), width);
            let got = accepted(&mdd);
            for solution in &want {
                assert!(
                    got.contains(solution),
                    "lost {solution:?}: {spec:?} width {width}"
                );
            }
        }
    }
}

#[test]
fn an_unsatisfiable_instance_is_unsat() {
    // Both jobs have to end by 3 and take 2 each.
    let spec = vec![(0, 3, 2), (0, 3, 2)];
    let mdd = compile(problem_of(&spec), vec![0, 1], usize::MAX);
    assert!(mdd.is_unsat());
}

#[test]
fn the_time_windows_prune_without_any_search() {
    // Job 1 ends by 4 and the others need 3 and 2: it has to be placed first or second, so the
    // diagram, before any refinement, never puts it last.
    let mdd = compile(problem_of(&tight()), vec![0, 1, 2], 1);
    for solution in accepted(&mdd) {
        assert_ne!(solution[2], 1, "{solution:?}");
    }
}

#[test]
fn a_constraint_among_other_variables_ignores_their_layers() {
    // Other variables between the jobs: the layers of the scope are 0, 2 and 4.
    let spec = tight();
    let mut problem = Problem::default();
    let vars = problem.add_variables(5, vec![0, 1, 2]);
    let (r, d, p) = lists(&spec);
    disjunctive(
        &mut problem,
        vec![vars[0], vars[2], vars[4]],
        r,
        d,
        p,
        None,
        None,
        false,
    );
    // A constraint that holds always, so that the variables 1 and 3 are in the diagram.
    among(&mut problem, vars.clone(), vec![0, 1, 2], 0, 5);
    let mdd = compile(problem, vec![0, 1, 2, 3, 4], usize::MAX);
    let solutions = accepted(&mdd);
    let schedules = expected(&spec);
    assert_eq!(solutions.len(), schedules.len() * 9);
    for solution in solutions {
        assert!(schedules.contains(&vec![solution[0], solution[2], solution[4]]));
    }
}

#[test]
fn two_disjunctives_share_a_scope() {
    // Two machines on the same variables: both must accept the order.
    let a = vec![(0, 4, 2), (0, 9, 3), (0, 9, 2)];
    let b = vec![(0, 9, 2), (0, 9, 2), (0, 5, 2)];
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    let (r, d, p) = lists(&a);
    disjunctive(&mut problem, vars.clone(), r, d, p, None, None, false);
    let (r, d, p) = lists(&b);
    disjunctive(&mut problem, vars, r, d, p, None, None, false);
    let mdd = compile(problem, vec![0, 1, 2], usize::MAX);
    let want: Vec<Vec<isize>> = expected(&a)
        .into_iter()
        .filter(|t| expected(&b).contains(t))
        .collect();
    assert_eq!(accepted(&mdd), want);
}

#[test]
fn the_wide_domain_of_a_disjunctive_is_filtered() {
    // Domains larger than the number of jobs: the values that are not jobs are removed.
    let spec = tight();
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, (0..6).collect());
    let (r, d, p) = lists(&spec);
    disjunctive(&mut problem, vars, r, d, p, None, None, false);
    let mdd = compile(problem, vec![0, 1, 2], usize::MAX);
    assert_eq!(accepted(&mdd), expected(&spec));
}

// ----------------------------------------------------------------------------------------
// Precedences
// ----------------------------------------------------------------------------------------

type Pairs = Vec<(usize, usize)>;

/// Like `disj`, with precedences.
fn disj_prec(spec: &Spec, precedences: &Pairs) -> Disjunctive {
    let n = spec.len() as isize;
    let mut problem = Problem::default();
    let vars = problem.add_variables(spec.len(), (0..n).collect());
    let (r, d, p) = lists(spec);
    let mut c = Disjunctive::new(
        vars.clone(),
        r,
        d,
        p,
        Some(precedences.clone()),
        None,
        false,
        &problem,
    );
    c.update_variable_ordering(&vars);
    c
}

/// Like `problem_of`, with precedences.
fn problem_prec(spec: &Spec, precedences: &Pairs) -> Problem {
    let n = spec.len() as isize;
    let mut problem = Problem::default();
    let vars = problem.add_variables(spec.len(), (0..n).collect());
    let (r, d, p) = lists(spec);
    disjunctive(
        &mut problem,
        vars,
        r,
        d,
        p,
        Some(precedences.clone()),
        None,
        false,
    );
    problem
}

/// The feasible permutations that also respect the precedences, read off the positions.
fn expected_prec(spec: &Spec, precedences: &Pairs) -> Vec<Vec<isize>> {
    expected(spec)
        .into_iter()
        .filter(|order| {
            precedences.iter().all(|&(before, after)| {
                let at = |job: usize| order.iter().position(|&j| j as usize == job).unwrap();
                at(before) < at(after)
            })
        })
        .collect()
}

/// Random precedences without cycle: from a smaller to a larger number of a random relabelling.
fn random_precedences(rng: &mut Lcg, n: usize) -> Pairs {
    let mut label: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        label.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let mut pairs = vec![];
    for _ in 0..rng.below(n as u64 + 1) {
        let (a, b) = (rng.below(n as u64) as usize, rng.below(n as u64) as usize);
        if a < b {
            pairs.push((label[a], label[b]));
        }
    }
    pairs
}

#[test]
fn is_satisfied_works_beyond_one_word_of_jobs() {
    // 70 jobs: the set of placed jobs does not fit in one word.
    let n = 70;
    let mut problem = Problem::default();
    let vars = problem.add_variables(n, (0..n as isize).collect());
    let c = Disjunctive::new(
        vars,
        vec![0; n],
        vec![1000; n],
        vec![1; n],
        Some(vec![(0, n - 1)]),
        None,
        false,
        &problem,
    );
    let forward: Vec<isize> = (0..n as isize).collect();
    assert!(c.is_satisfied(&forward));
    // Job 69 before job 0.
    let backward: Vec<isize> = (0..n as isize).rev().collect();
    assert!(!c.is_satisfied(&backward));
    // A repeated job, and a value that is not a job.
    let mut repeated = forward.clone();
    repeated[65] = 64;
    assert!(!c.is_satisfied(&repeated));
    let mut unknown = forward.clone();
    unknown[3] = n as isize;
    assert!(!c.is_satisfied(&unknown));
}

#[test]
fn no_precedences_and_an_empty_list_are_the_same_constraint() {
    let spec = tight();
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    let (r, d, p) = lists(&spec);
    let none = Disjunctive::new(
        vars.clone(),
        r.clone(),
        d.clone(),
        p.clone(),
        None,
        None,
        false,
        &problem,
    );
    let empty = Disjunctive::new(vars, r, d, p, Some(vec![]), None, false, &problem);
    assert_eq!(
        none.structural_key(&problem),
        empty.structural_key(&problem)
    );
}

#[test]
fn the_key_holds_the_precedences_sorted_and_without_duplicates() {
    let spec = tight();
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    let (r, d, p) = lists(&spec);
    let a = Disjunctive::new(
        vars.clone(),
        r.clone(),
        d.clone(),
        p.clone(),
        Some(vec![(2, 1), (0, 2), (2, 1)]),
        None,
        false,
        &problem,
    );
    let b = Disjunctive::new(
        vars,
        r,
        d,
        p,
        Some(vec![(0, 2), (2, 1)]),
        None,
        false,
        &problem,
    );
    assert_eq!(a.structural_key(&problem), b.structural_key(&problem));
    let ConstraintShapeKey::Disjunctive { precedences, .. } = a.structural_key(&problem) else {
        panic!("not a disjunctive key");
    };
    assert_eq!(precedences, vec![(0, 2), (2, 1)]);
}

#[test]
#[should_panic(expected = "names a job that is not in 0..3")]
fn a_precedence_on_a_job_that_does_not_exist_is_refused() {
    disj_prec(&tight(), &vec![(0, 3)]);
}

#[test]
#[should_panic(expected = "job 1 cannot precede itself")]
fn a_precedence_of_a_job_on_itself_is_refused() {
    disj_prec(&tight(), &vec![(1, 1)]);
}

#[test]
#[should_panic(expected = "contain a cycle")]
fn a_cycle_of_precedences_is_refused() {
    disj_prec(&tight(), &vec![(0, 1), (1, 2), (2, 0)]);
}

#[test]
fn check_precedences_accepts_a_diamond_and_reports_the_reason() {
    assert!(Disjunctive::check_precedences(4, &[(0, 1), (0, 2), (1, 3), (2, 3)]).is_ok());
    assert!(Disjunctive::check_precedences(0, &[]).is_ok());
    assert!(
        Disjunctive::check_precedences(3, &[(0, 1), (1, 0)])
            .unwrap_err()
            .to_string()
            .contains("cycle")
    );
}

#[test]
fn is_satisfied_reads_the_precedences() {
    // `tight` has the solutions [1, 0, 2], [1, 2, 0] and [2, 1, 0]; "2 before 0" keeps the
    // last two, and "2 before 1" the last one only.
    let c = disj_prec(&tight(), &vec![(2, 0)]);
    assert!(!c.is_satisfied(&[1, 0, 2]));
    assert!(c.is_satisfied(&[1, 2, 0]));
    assert!(c.is_satisfied(&[2, 1, 0]));
    let c = disj_prec(&tight(), &vec![(2, 1)]);
    assert!(!c.is_satisfied(&[1, 2, 0]));
    assert!(c.is_satisfied(&[2, 1, 0]));
}

#[test]
fn a_precedence_is_not_adjacency() {
    // 0 before 2, with job 1 in between, is fine.
    let spec = vec![(0, 99, 1), (0, 99, 1), (0, 99, 1)];
    let c = disj_prec(&spec, &vec![(0, 2)]);
    assert!(c.is_satisfied(&[0, 1, 2]));
    assert!(c.is_satisfied(&[0, 2, 1]));
    assert!(!c.is_satisfied(&[2, 0, 1]));
}

#[test]
fn is_satisfied_agrees_with_the_search_and_the_precedences() {
    let mut rng = Lcg(808);
    for _ in 0..60 {
        let n = 1 + rng.below(4) as usize;
        let spec = random_spec(&mut rng, n);
        let precedences = random_precedences(&mut rng, n);
        let c = disj_prec(&spec, &precedences);
        let feasible = expected_prec(&spec, &precedences);
        for tuple in all_tuples(n, n as isize + 2) {
            let tuple: Vec<isize> = tuple.iter().map(|v| v - 1).collect();
            assert_eq!(
                c.is_satisfied(&tuple),
                feasible.contains(&tuple),
                "{spec:?} {precedences:?} on {tuple:?}"
            );
        }
    }
}

#[test]
fn a_job_whose_predecessor_was_not_placed_is_removed() {
    // 2 before 0: job 0 is removed at the root, and after 1 alone, but not after 2.
    let spec = vec![(0, 99, 1), (0, 99, 1), (0, 99, 1)];
    let c = disj_prec(&spec, &vec![(2, 0)]);
    assert!(removed(&c, &[], 0, &[1, 2]));
    assert!(removed(&c, &[1], 0, &[2]));
    assert!(!removed(&c, &[2], 0, &[1]));
    assert!(!removed(&c, &[1, 2], 0, &[]));
}

#[test]
fn a_job_whose_successor_cannot_follow_is_removed() {
    // 2 before 0: job 2 is removed when job 0, its successor, is on no path below it.
    let spec = vec![(0, 99, 1), (0, 99, 1), (0, 99, 1)];
    let c = disj_prec(&spec, &vec![(2, 0)]);
    // Job 2 at the last position has nothing below it.
    assert!(removed(&c, &[0, 1], 2, &[]));
    assert!(!removed(&c, &[1], 2, &[0]));
}

#[test]
fn the_precedences_of_a_merged_node_are_a_relaxation() {
    // One path above has placed 2 and the other has not: job 0, which has to come after 2,
    // is still possible, since some path above has placed 2.
    let spec = vec![(0, 99, 1), (0, 99, 1), (0, 99, 1), (0, 99, 1)];
    let c = disj_prec(&spec, &vec![(2, 0)]);
    let above = merged(&c, &[top_down(&c, &[2]), top_down(&c, &[1])]);
    // Two jobs below, as there are two layers below: one job would leave too few of them.
    let below = bottom_up(&c, &[3, 1]);
    assert!(!c.is_assignment_invalid(&above, &below, 1, c.symbol(0)));
}

#[test]
fn a_single_path_is_removed_exactly_when_it_violates_the_precedences_too() {
    let mut rng = Lcg(4242);
    for _ in 0..40 {
        let n = 2 + rng.below(3) as usize;
        let spec = random_spec(&mut rng, n);
        let precedences = random_precedences(&mut rng, n);
        let c = disj_prec(&spec, &precedences);
        for tuple in all_tuples(n, n as isize) {
            let some_edge_removed = (0..n).any(|k| {
                c.is_assignment_invalid(
                    &top_down(&c, &tuple[..k]),
                    &bottom_up(&c, &tuple[k + 1..]),
                    k,
                    c.symbol(tuple[k]),
                )
            });
            assert_eq!(
                some_edge_removed,
                !c.is_satisfied(&tuple),
                "{spec:?} {precedences:?} on {tuple:?}"
            );
        }
    }
}

#[test]
fn the_exact_mdd_with_precedences_agrees_with_the_search() {
    let mut rng = Lcg(99);
    for _ in 0..120 {
        let n = 1 + rng.below(5) as usize;
        let spec = random_spec(&mut rng, n);
        let precedences = random_precedences(&mut rng, n);
        let mdd = compile(
            problem_prec(&spec, &precedences),
            (0..n).collect(),
            usize::MAX,
        );
        assert_eq!(
            accepted(&mdd),
            expected_prec(&spec, &precedences),
            "{spec:?} {precedences:?}"
        );
    }
}

#[test]
fn precedences_alone_give_the_linear_extensions() {
    // No time pressure: the solutions are the orders that respect 0 < 1 and 2 < 1.
    let spec = vec![(0, 99, 1), (0, 99, 1), (0, 99, 1)];
    let mdd = compile(
        problem_prec(&spec, &vec![(0, 1), (2, 1)]),
        vec![0, 1, 2],
        usize::MAX,
    );
    assert_eq!(accepted(&mdd), vec![vec![0, 2, 1], vec![2, 0, 1]]);
}

#[test]
fn a_chain_of_precedences_fixes_the_order_without_search() {
    // Before any refinement, the first job has no predecessor to wait for and the last one
    // has no successor to precede, which is all that the sets can tell on a 1-width diagram.
    let spec = vec![(0, 99, 1); 4];
    let mdd = compile(
        problem_prec(&spec, &vec![(0, 1), (1, 2), (2, 3)]),
        vec![0, 1, 2, 3],
        1,
    );
    let got = accepted(&mdd);
    assert!(got.contains(&vec![0, 1, 2, 3]));
    for solution in &got {
        assert_eq!(solution[0], 0, "{solution:?}");
        assert_eq!(solution[3], 3, "{solution:?}");
    }
}

#[test]
fn relaxed_mdds_with_precedences_never_lose_a_solution() {
    let mut rng = Lcg(2718);
    for _ in 0..60 {
        let n = 2 + rng.below(4) as usize;
        let spec = random_spec(&mut rng, n);
        let precedences = random_precedences(&mut rng, n);
        let want = expected_prec(&spec, &precedences);
        for width in [1usize, 2, 3, usize::MAX] {
            let mdd = compile(problem_prec(&spec, &precedences), (0..n).collect(), width);
            let got = accepted(&mdd);
            for solution in &want {
                assert!(
                    got.contains(solution),
                    "lost {solution:?}: {spec:?} {precedences:?} width {width}"
                );
            }
        }
    }
}

#[test]
fn precedences_that_clash_with_the_windows_make_it_unsat() {
    // Job 1 has to end by 2 and job 0 takes 2: "0 before 1" cannot be met.
    let spec = vec![(0, 9, 2), (0, 2, 2)];
    let mdd = compile(problem_prec(&spec, &vec![(0, 1)]), vec![0, 1], usize::MAX);
    assert!(mdd.is_unsat());
}

// ----------------------------------------------------------------------------------------
// Setup times
// ----------------------------------------------------------------------------------------

type Matrix = Vec<Vec<isize>>;

/// The constraint with setup times, and precedences if any.
fn disj_setup(
    mode: SetupRelaxation,
    spec: &Spec,
    precedences: &Pairs,
    setup: &Matrix,
) -> Disjunctive {
    let n = spec.len() as isize;
    let mut problem = Problem::default();
    let vars = problem.add_variables(spec.len(), (0..n).collect());
    let (r, d, p) = lists(spec);
    let precedences = Some(precedences.clone()).filter(|p| !p.is_empty());
    let setup = SetupTimes::new(setup.clone()).with_relaxation(mode);
    let mut c = Disjunctive::new(
        vars.clone(),
        r,
        d,
        p,
        precedences,
        Some(setup),
        false,
        &problem,
    );
    c.update_variable_ordering(&vars);
    c
}

fn problem_setup(
    mode: SetupRelaxation,
    spec: &Spec,
    precedences: &Pairs,
    setup: &Matrix,
) -> Problem {
    let n = spec.len() as isize;
    let mut problem = Problem::default();
    let vars = problem.add_variables(spec.len(), (0..n).collect());
    let (r, d, p) = lists(spec);
    disjunctive(
        &mut problem,
        vars,
        r,
        d,
        p,
        Some(precedences.clone()),
        Some(SetupTimes::new(setup.clone()).with_relaxation(mode)),
        false,
    );
    problem
}

/// Declares, for a test function `$inner(mode)`, one test per relaxation.
macro_rules! each_relaxation {
    ($name:ident => $inner:ident) => {
        mod $name {
            use super::*;

            #[test]
            fn last_job() {
                $inner(SetupRelaxation::LastJob)
            }

            #[test]
            fn last_set() {
                $inner(SetupRelaxation::LastSet)
            }

            #[test]
            fn arc_times() {
                $inner(SetupRelaxation::ArcTimes)
            }
        }
    };
}

/// The feasible permutations with setup times and precedences, by a search that does not use
/// the constraint.
fn expected_setup(spec: &Spec, precedences: &Pairs, setup: &Matrix) -> Vec<Vec<isize>> {
    fn extend(
        spec: &Spec,
        setup: &Matrix,
        previous: Option<(usize, isize)>,
        used: &mut Vec<bool>,
        prefix: &mut Vec<isize>,
        out: &mut Vec<Vec<isize>>,
    ) {
        if prefix.len() == spec.len() {
            out.push(prefix.clone());
            return;
        }
        for job in 0..spec.len() {
            if used[job] {
                continue;
            }
            let (release, deadline, duration) = spec[job];
            let ready = match previous {
                Some((last, end)) => end + setup[last][job],
                None => release,
            };
            let start = ready.max(release);
            if start + duration > deadline {
                continue;
            }
            used[job] = true;
            prefix.push(job as isize);
            extend(
                spec,
                setup,
                Some((job, start + duration)),
                used,
                prefix,
                out,
            );
            prefix.pop();
            used[job] = false;
        }
    }
    let mut out = vec![];
    extend(
        spec,
        setup,
        None,
        &mut vec![false; spec.len()],
        &mut vec![],
        &mut out,
    );
    out.retain(|order| {
        precedences.iter().all(|&(before, after)| {
            let at = |job: usize| order.iter().position(|&j| j as usize == job).unwrap();
            at(before) < at(after)
        })
    });
    out.sort();
    out
}

fn random_setup(rng: &mut Lcg, n: usize) -> Matrix {
    (0..n)
        .map(|_| (0..n).map(|_| rng.below(4) as isize).collect())
        .collect()
}

#[test]
fn a_matrix_of_the_wrong_shape_is_refused() {
    assert!(Disjunctive::check_setup_times(2, &[vec![0, 1], vec![1, 0]]).is_ok());
    assert!(Disjunctive::check_setup_times(0, &[]).is_ok());
    let rows = Disjunctive::check_setup_times(3, &[vec![0; 3], vec![0; 3]])
        .unwrap_err()
        .to_string();
    assert!(rows.contains("2 rows for 3 jobs"), "{rows}");
    let row = Disjunctive::check_setup_times(2, &[vec![0, 1], vec![1]])
        .unwrap_err()
        .to_string();
    assert!(row.contains("row 1"), "{row}");
    let negative = Disjunctive::check_setup_times(2, &[vec![0, -1], vec![1, 0]])
        .unwrap_err()
        .to_string();
    assert!(
        negative.contains("from job 0 to job 1 is negative"),
        "{negative}"
    );
    // The diagonal is ignored, even when it is negative.
    assert!(Disjunctive::check_setup_times(2, &[vec![-4, 1], vec![1, -4]]).is_ok());
}

#[test]
#[should_panic(
    expected = "Disjunctive: setup_times: row 1 of the setup times has 1 entries for 2 jobs"
)]
fn the_constructor_refuses_a_ragged_matrix() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![0, 1]);
    Disjunctive::new(
        vars,
        vec![0; 2],
        vec![9; 2],
        vec![1; 2],
        None,
        Some(SetupTimes::new(vec![vec![0, 1], vec![1]])),
        false,
        &problem,
    );
}

#[test]
fn the_key_holds_the_matrix_without_its_diagonal_and_none_for_no_setup() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![0, 1]);
    let new = |setup: Option<Matrix>| {
        Disjunctive::new(
            vars.clone(),
            vec![0; 2],
            vec![9; 2],
            vec![1; 2],
            None,
            setup.map(SetupTimes::new),
            false,
            &problem,
        )
        .structural_key(&problem)
    };
    let none = new(None);
    // A matrix with no positive entry is no setup time at all.
    assert_eq!(new(Some(vec![vec![0, 0], vec![0, 0]])), none);
    assert_eq!(new(Some(vec![vec![5, 0], vec![0, 7]])), none);
    let with = new(Some(vec![vec![9, 2], vec![3, 9]]));
    assert_ne!(with, none);
    // The diagonal does not matter.
    assert_eq!(with, new(Some(vec![vec![0, 2], vec![3, 1]])));
    let ConstraintShapeKey::Disjunctive { setup_times, .. } = with else {
        panic!("not a disjunctive key");
    };
    assert_eq!(setup_times, Some(vec![0, 2, 3, 0]));
}

fn a_setup_is_between_consecutive_jobs_and_not_before_the_first(mode: SetupRelaxation) {
    // Both jobs last 2. Setup 3 from 0 to 1, none the other way.
    let spec = vec![(0, 20, 2), (0, 7, 2)];
    let setup = vec![vec![0, 3], vec![0, 0]];
    let c = disj_setup(mode, &spec, &vec![], &setup);
    // [0, 1]: job 0 is over at 2, job 1 starts at 5 and is over at 7: just in time.
    assert!(c.is_satisfied(&[0, 1]));
    // With one more unit of setup it would be late.
    let c = disj_setup(mode, &spec, &vec![], &vec![vec![0, 4], vec![0, 0]]);
    assert!(!c.is_satisfied(&[0, 1]));
    // [1, 0]: no setup is paid before the first job and the setup from 1 to 0 is 0.
    assert!(c.is_satisfied(&[1, 0]));
}

each_relaxation!(a_setup_is_between_consecutive_jobs_and_not_before_the_first_modes => a_setup_is_between_consecutive_jobs_and_not_before_the_first);

fn a_setup_does_not_add_to_a_wait_for_the_release_date(mode: SetupRelaxation) {
    // Job 1 is released at 10: the setup of 3 after job 0 (over at 2) is absorbed in the wait.
    let spec = vec![(0, 20, 2), (10, 12, 2)];
    let c = disj_setup(mode, &spec, &vec![], &vec![vec![0, 3], vec![0, 0]]);
    assert!(c.is_satisfied(&[0, 1]));
}

each_relaxation!(a_setup_does_not_add_to_a_wait_for_the_release_date_modes => a_setup_does_not_add_to_a_wait_for_the_release_date);

fn is_satisfied_agrees_with_the_search_and_the_setup_times(mode: SetupRelaxation) {
    let mut rng = Lcg(31);
    for _ in 0..60 {
        let n = 1 + rng.below(4) as usize;
        let spec = random_spec(&mut rng, n);
        let precedences = random_precedences(&mut rng, n);
        let setup = random_setup(&mut rng, n);
        let c = disj_setup(mode, &spec, &precedences, &setup);
        let feasible = expected_setup(&spec, &precedences, &setup);
        for tuple in all_tuples(n, n as isize + 2) {
            let tuple: Vec<isize> = tuple.iter().map(|v| v - 1).collect();
            assert_eq!(
                c.is_satisfied(&tuple),
                feasible.contains(&tuple),
                "{spec:?} {precedences:?} {setup:?} on {tuple:?}"
            );
        }
    }
}

each_relaxation!(is_satisfied_agrees_with_the_search_and_the_setup_times_modes => is_satisfied_agrees_with_the_search_and_the_setup_times);

fn the_completion_time_of_a_path_includes_the_setups(mode: SetupRelaxation) {
    // Jobs of 2 time units. Setups: 0 to 1 is 3, 1 to 2 is 1.
    let spec = vec![(0, 99, 2); 3];
    let setup = vec![vec![0, 3, 0], vec![0, 0, 1], vec![0, 0, 0]];
    let c = disj_setup(mode, &spec, &vec![], &setup);
    assert_eq!(times(&c, &top_down(&c, &[0]))[..2], [2, 2]);
    assert_eq!(times(&c, &top_down(&c, &[0, 1]))[..2], [7, 7]);
    assert_eq!(times(&c, &top_down(&c, &[0, 1, 2]))[..2], [10, 10]);
    // Read from the sink: job 2 starts by 97, job 1 by 97 - 1 - 2 = 94, job 0 by 94 - 3 - 2.
    assert_eq!(times(&c, &bottom_up(&c, &[2]))[2..], [97, 97]);
    assert_eq!(times(&c, &bottom_up(&c, &[1, 2]))[2..], [94, 94]);
    assert_eq!(times(&c, &bottom_up(&c, &[0, 1, 2]))[2..], [89, 89]);
}

each_relaxation!(the_completion_time_of_a_path_includes_the_setups_modes => the_completion_time_of_a_path_includes_the_setups);

fn paths_that_end_at_the_same_time_with_different_last_jobs_are_not_one_state(
    mode: SetupRelaxation,
) {
    // [0, 1] and [1, 0] both end at 3 (two jobs of 1, one setup of 1 whichever the order),
    // but the setup that follows depends on the last job.
    let spec = vec![(0, 99, 1); 3];
    let setup = vec![vec![0, 1, 1], vec![1, 0, 5], vec![1, 1, 0]];
    let c = disj_setup(mode, &spec, &vec![], &setup);
    let a = top_down(&c, &[0, 1]);
    let b = top_down(&c, &[1, 0]);
    assert_eq!(times(&c, &a)[..2], times(&c, &b)[..2]);
    let m = merged(&c, &[a, b]);
    assert_eq!(times(&c, &m)[..2], [3, 3]);
    assert!(!c.is_single_state(&m, 0));
    // Without setup times the same two paths are one state.
    let c = disj(&spec);
    let m = merged(&c, &[top_down(&c, &[0, 1]), top_down(&c, &[1, 0])]);
    assert!(c.is_single_state(&m, 0));
}

each_relaxation!(paths_that_end_at_the_same_time_with_different_last_jobs_are_not_one_state_modes => paths_that_end_at_the_same_time_with_different_last_jobs_are_not_one_state);

fn the_same_last_job_keeps_a_state_single(mode: SetupRelaxation) {
    // [0, 2, 1] and [2, 0, 1] end with job 1 at the same time when the setups into 1 agree.
    let spec = vec![(0, 99, 1); 3];
    let setup = vec![vec![0, 1, 1], vec![1, 0, 1], vec![1, 1, 0]];
    let c = disj_setup(mode, &spec, &vec![], &setup);
    let m = merged(&c, &[top_down(&c, &[0, 2, 1]), top_down(&c, &[2, 0, 1])]);
    assert!(c.is_single_state(&m, 0));
}

each_relaxation!(the_same_last_job_keeps_a_state_single_modes => the_same_last_job_keeps_a_state_single);

fn a_setup_can_make_an_edge_late_on_either_side(mode: SetupRelaxation) {
    // Job 1 has to end by 3, and takes 1. After job 0 there is a setup of 5.
    let spec = vec![(0, 99, 1), (0, 3, 1)];
    let setup = vec![vec![0, 5], vec![0, 0]];
    let c = disj_setup(mode, &spec, &vec![], &setup);
    // Seen from the job placed second: it would end at 1 + 5 + 1.
    assert!(removed(&c, &[0], 1, &[]));
    assert!(!removed(&c, &[], 1, &[0]));
    // Seen from the job placed first: the job after it has to start by 2.
    assert!(removed(&c, &[], 0, &[1]));
    assert!(!removed(&c, &[1], 0, &[]));
    // Without the setup the same edges are fine.
    let c = disj(&spec);
    assert!(!removed(&c, &[0], 1, &[]));
    assert!(!removed(&c, &[], 0, &[1]));
}

each_relaxation!(a_setup_can_make_an_edge_late_on_either_side_modes => a_setup_can_make_an_edge_late_on_either_side);

fn a_node_that_mixes_last_jobs_uses_the_smallest_setup(mode: SetupRelaxation) {
    // Above: job 0 or job 1 was placed last. The setup into job 2 is 6 after 0 and 2 after 1,
    // so the filtering has to assume 2. Job 2 ends by 4: 1 + 2 + 1 = 4 is just in time.
    let spec = vec![(0, 99, 1), (0, 99, 1), (0, 4, 1)];
    let setup = vec![vec![0, 0, 6], vec![0, 0, 2], vec![0, 0, 0]];
    let c = disj_setup(mode, &spec, &vec![], &setup);
    let above = merged(&c, &[top_down(&c, &[0]), top_down(&c, &[1])]);
    // Below: the job that was not placed above, 1 or 0.
    let below = merged(&c, &[bottom_up(&c, &[1]), bottom_up(&c, &[0])]);
    assert!(!c.is_assignment_invalid(&above, &below, 1, c.symbol(2)));
    // With the setup after 1 raised to 3, it would be late whatever came before.
    let setup = vec![vec![0, 0, 6], vec![0, 0, 3], vec![0, 0, 0]];
    let c = disj_setup(mode, &spec, &vec![], &setup);
    let above = merged(&c, &[top_down(&c, &[0]), top_down(&c, &[1])]);
    let below = merged(&c, &[bottom_up(&c, &[1]), bottom_up(&c, &[0])]);
    assert!(c.is_assignment_invalid(&above, &below, 1, c.symbol(2)));
    // The exact nodes know the setup: after job 0 it is late, after job 1 it is not.
    let c = disj_setup(
        mode,
        &spec,
        &vec![],
        &vec![vec![0, 0, 6], vec![0, 0, 2], vec![0, 0, 0]],
    );
    assert!(removed(&c, &[0], 2, &[1]));
    assert!(!removed(&c, &[1], 2, &[0]));
}

each_relaxation!(a_node_that_mixes_last_jobs_uses_the_smallest_setup_modes => a_node_that_mixes_last_jobs_uses_the_smallest_setup);

fn a_single_path_is_removed_exactly_when_it_violates_the_setup_times_too(mode: SetupRelaxation) {
    let mut rng = Lcg(606);
    for _ in 0..40 {
        let n = 2 + rng.below(3) as usize;
        let spec = random_spec(&mut rng, n);
        let precedences = random_precedences(&mut rng, n);
        let setup = random_setup(&mut rng, n);
        let c = disj_setup(mode, &spec, &precedences, &setup);
        for tuple in all_tuples(n, n as isize) {
            let some_edge_removed = (0..n).any(|k| {
                c.is_assignment_invalid(
                    &top_down(&c, &tuple[..k]),
                    &bottom_up(&c, &tuple[k + 1..]),
                    k,
                    c.symbol(tuple[k]),
                )
            });
            assert_eq!(
                some_edge_removed,
                !c.is_satisfied(&tuple),
                "{spec:?} {precedences:?} {setup:?} on {tuple:?}"
            );
        }
    }
}

each_relaxation!(a_single_path_is_removed_exactly_when_it_violates_the_setup_times_too_modes => a_single_path_is_removed_exactly_when_it_violates_the_setup_times_too);

fn the_exact_mdd_with_setup_times_agrees_with_the_search(mode: SetupRelaxation) {
    let mut rng = Lcg(1234);
    for _ in 0..120 {
        let n = 1 + rng.below(5) as usize;
        let spec = random_spec(&mut rng, n);
        let precedences = random_precedences(&mut rng, n);
        let setup = random_setup(&mut rng, n);
        let mdd = compile(
            problem_setup(mode, &spec, &precedences, &setup),
            (0..n).collect(),
            usize::MAX,
        );
        assert_eq!(
            accepted(&mdd),
            expected_setup(&spec, &precedences, &setup),
            "{spec:?} {precedences:?} {setup:?}"
        );
    }
}

each_relaxation!(the_exact_mdd_with_setup_times_agrees_with_the_search_modes => the_exact_mdd_with_setup_times_agrees_with_the_search);

fn relaxed_mdds_with_setup_times_never_lose_a_solution(mode: SetupRelaxation) {
    let mut rng = Lcg(8);
    for _ in 0..60 {
        let n = 2 + rng.below(4) as usize;
        let spec = random_spec(&mut rng, n);
        let precedences = random_precedences(&mut rng, n);
        let setup = random_setup(&mut rng, n);
        let want = expected_setup(&spec, &precedences, &setup);
        for width in [1usize, 2, 3, usize::MAX] {
            let mdd = compile(
                problem_setup(mode, &spec, &precedences, &setup),
                (0..n).collect(),
                width,
            );
            let got = accepted(&mdd);
            for solution in &want {
                assert!(
                    got.contains(solution),
                    "lost {solution:?}: {spec:?} {precedences:?} {setup:?} width {width}"
                );
            }
        }
    }
}

each_relaxation!(relaxed_mdds_with_setup_times_never_lose_a_solution_modes => relaxed_mdds_with_setup_times_never_lose_a_solution);

#[test]
fn setup_times_only_remove_solutions() {
    // Adding setup times to a constraint can only make the schedules longer.
    let mut rng = Lcg(77);
    for _ in 0..40 {
        let n = 2 + rng.below(3) as usize;
        let spec = random_spec(&mut rng, n);
        let setup = random_setup(&mut rng, n);
        let plain = expected(&spec);
        for solution in expected_setup(&spec, &vec![], &setup) {
            assert!(plain.contains(&solution), "{spec:?} {setup:?}");
        }
    }
}

fn a_matrix_of_zeros_compiles_to_the_same_diagram_as_no_matrix(mode: SetupRelaxation) {
    let spec = tight();
    let zeros = vec![vec![0; 3]; 3];
    let with = compile(
        problem_setup(mode, &spec, &vec![], &zeros),
        vec![0, 1, 2],
        usize::MAX,
    );
    let without = compile(problem_of(&spec), vec![0, 1, 2], usize::MAX);
    assert_eq!(accepted(&with), accepted(&without));
}

each_relaxation!(a_matrix_of_zeros_compiles_to_the_same_diagram_as_no_matrix_modes => a_matrix_of_zeros_compiles_to_the_same_diagram_as_no_matrix);

fn setup_times_make_a_tight_instance_unsat(mode: SetupRelaxation) {
    // Two jobs of 2 in [0, 5]: fine in either order, until a setup of 2 is needed.
    let spec = vec![(0, 5, 2), (0, 5, 2)];
    let setup = vec![vec![0, 2], vec![2, 0]];
    let mdd = compile(
        problem_setup(mode, &spec, &vec![], &setup),
        vec![0, 1],
        usize::MAX,
    );
    assert!(mdd.is_unsat());
}

each_relaxation!(setup_times_make_a_tight_instance_unsat_modes => setup_times_make_a_tight_instance_unsat);

fn the_order_key_has_more_numbers_with_setup_times_and_stays_finite(mode: SetupRelaxation) {
    let spec = vec![(0, 99, 1); 3];
    let setup = vec![vec![0, 1, 1], vec![1, 0, 5], vec![1, 1, 0]];
    let c = disj_setup(mode, &spec, &vec![], &setup);
    let plain = disj(&spec);
    // One number for the open job or the size of the set, two for the populated slots.
    let extra = if mode == SetupRelaxation::ArcTimes {
        2
    } else {
        1
    };
    assert_eq!(
        order_key(&c, &c.empty_property()).len(),
        order_key(&c, &plain.empty_property()).len() + extra
    );
    let length = order_key(&c, &c.empty_property()).len();
    for property in [
        c.identity_property(),
        c.empty_property(),
        top_down(&c, &[1, 2]),
        bottom_up(&c, &[1, 2]),
        merged(&c, &[top_down(&c, &[0, 1]), top_down(&c, &[1, 0])]),
    ] {
        let key = order_key(&c, &property);
        assert_eq!(key.len(), length);
        assert!(key.iter().all(|x| x.is_finite()));
    }
}

each_relaxation!(the_order_key_has_more_numbers_with_setup_times_and_stays_finite_modes => the_order_key_has_more_numbers_with_setup_times_and_stays_finite);

fn eq_and_hash_see_the_job_at_the_open_end(mode: SetupRelaxation) {
    let spec = vec![(0, 99, 1); 3];
    let setup = vec![vec![0, 1, 1], vec![1, 0, 5], vec![1, 1, 0]];
    let c = disj_setup(mode, &spec, &vec![], &setup);
    // Same jobs, same time, different last job.
    let a = top_down(&c, &[0, 1]);
    let b = top_down(&c, &[1, 0]);
    assert_eq!(times(&c, &a)[..2], times(&c, &b)[..2]);
    assert_ne!(a, b);
    assert_ne!(hash_of(&a), hash_of(&b));
    assert!(a == top_down(&c, &[0, 1]));
}

each_relaxation!(eq_and_hash_see_the_job_at_the_open_end_modes => eq_and_hash_see_the_job_at_the_open_end);

fn out_of_scope_layers_copy_the_job_at_the_open_end(mode: SetupRelaxation) {
    let spec = vec![(0, 99, 1); 2];
    let c = disj_setup(mode, &spec, &vec![], &vec![vec![0, 2], vec![2, 0]]);
    let parent = top_down(&c, &[1]);
    let mut child = c.identity_property();
    c.fold(&mut child, &parent, 99, false);
    assert!(child == parent);
    let below = bottom_up(&c, &[0]);
    let mut above = c.identity_property();
    c.fold_backward(&mut above, &below, 99, false);
    assert!(above == below);
}

each_relaxation!(out_of_scope_layers_copy_the_job_at_the_open_end_modes => out_of_scope_layers_copy_the_job_at_the_open_end);

fn identity_is_neutral_for_merge_with_setup_times(mode: SetupRelaxation) {
    let spec = vec![(0, 99, 1); 3];
    let setup = vec![vec![0, 1, 1], vec![1, 0, 5], vec![1, 1, 0]];
    let c = disj_setup(mode, &spec, &vec![], &setup);
    for property in [
        top_down(&c, &[1, 0]),
        bottom_up(&c, &[1, 0]),
        c.empty_property(),
    ] {
        let mut with_identity = property.clone();
        c.merge(&mut with_identity, &c.identity_property());
        assert!(with_identity == property);
    }
}

each_relaxation!(identity_is_neutral_for_merge_with_setup_times_modes => identity_is_neutral_for_merge_with_setup_times);

#[test]
fn a_setup_larger_than_one_word_of_jobs_works() {
    // 70 jobs in a row, a setup of 1 from each job to the next one only.
    let n = 70;
    let mut problem = Problem::default();
    let vars = problem.add_variables(n, (0..n as isize).collect());
    let mut setup = vec![vec![0; n]; n];
    for (job, row) in setup.iter_mut().enumerate().take(n - 1) {
        row[job + 1] = 1;
    }
    let c = Disjunctive::new(
        vars,
        vec![0; n],
        vec![2 * n as isize - 2; n],
        vec![1; n],
        None,
        Some(SetupTimes::new(setup)),
        false,
        &problem,
    );
    let forward: Vec<isize> = (0..n as isize).collect();
    // The last job ends at 70 + 69 setups = 139 = 2 * 70 - 1: one unit too late.
    assert!(!c.is_satisfied(&forward));
    let mut backward: Vec<isize> = forward.clone();
    backward.reverse();
    assert!(c.is_satisfied(&backward));
}

// ----------------------------------------------------------------------------------------
// The relaxations of the setup times
// ----------------------------------------------------------------------------------------

/// The constraint of `spec` with the setup times `setup`, for `mode`, on a scope of its own.
fn setup_constraint(mode: SetupRelaxation, spec: &Spec, setup: &Matrix) -> Disjunctive {
    disj_setup(mode, spec, &vec![], setup)
}

/// The edge of `job` between the merged states of `above` (a list of paths) and the path
/// `below`.
fn removed_above_merged(c: &Disjunctive, above: &[&[isize]], job: isize, below: &[isize]) -> bool {
    let parents: Vec<_> = above.iter().map(|path| top_down(c, path)).collect();
    let layer = above[0].len();
    c.is_assignment_invalid(
        &merged(c, &parents),
        &bottom_up(c, below),
        layer,
        c.symbol(job),
    )
}

#[test]
fn the_names_of_the_relaxations_round_trip() {
    for mode in SetupRelaxation::ALL {
        assert_eq!(SetupRelaxation::from_name(mode.name()), Some(mode));
    }
    assert_eq!(SetupRelaxation::from_name("everything"), None);
    assert_eq!(SetupRelaxation::default(), SetupRelaxation::LastJob);
}

#[test]
fn the_relaxation_is_in_the_key_only_when_there_are_setup_times() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![0, 1]);
    let key = |setup: Option<SetupTimes>| {
        Disjunctive::new(
            vars.clone(),
            vec![0; 2],
            vec![9; 2],
            vec![1; 2],
            None,
            setup,
            false,
            &problem,
        )
        .structural_key(&problem)
    };
    let relaxation_of = |key: &ConstraintShapeKey| match key {
        ConstraintShapeKey::Disjunctive {
            setup_relaxation, ..
        } => *setup_relaxation,
        _ => panic!("not a disjunctive key"),
    };
    let matrix = vec![vec![0, 2], vec![3, 0]];
    let zeros = vec![vec![0, 0], vec![0, 0]];
    let none = key(None);
    let mut keys = vec![];
    for mode in SetupRelaxation::ALL {
        let with = key(Some(SetupTimes::new(matrix.clone()).with_relaxation(mode)));
        assert_eq!(relaxation_of(&with), mode);
        // Without any positive setup, the choice is not a different constraint.
        let without = key(Some(SetupTimes::new(zeros.clone()).with_relaxation(mode)));
        assert_eq!(without, none);
        assert_eq!(relaxation_of(&without), SetupRelaxation::LastJob);
        keys.push(with);
    }
    assert_ne!(keys[0], keys[1]);
    assert_ne!(keys[1], keys[2]);
    assert_ne!(keys[0], keys[2]);
}

#[test]
fn the_properties_of_a_relaxation_hold_the_expected_state() {
    let spec = vec![(0, 99, 1); 3];
    let setup = vec![vec![0, 1, 1], vec![1, 0, 5], vec![1, 1, 0]];
    for mode in SetupRelaxation::ALL {
        let c = setup_constraint(mode, &spec, &setup);
        // The root and the sink are the empty path, which is a single state.
        assert!(c.is_single_state(&c.empty_property(), 0), "{mode:?}");
        let one = top_down(&c, &[0]);
        let two = top_down(&c, &[1]);
        assert!(c.is_single_state(&one, 0), "{mode:?}");
        assert!(!c.is_single_state(&merged(&c, &[one, two]), 0), "{mode:?}");
        let one = bottom_up(&c, &[0]);
        let two = bottom_up(&c, &[1]);
        assert!(c.is_single_state(&one, 0), "{mode:?}");
        assert!(!c.is_single_state(&merged(&c, &[one, two]), 0), "{mode:?}");
    }
}

#[test]
fn a_set_of_last_jobs_is_tighter_than_the_smallest_setup_of_all_jobs() {
    // Job 3 has to be over by 6. After job 0 the setup into job 3 is 5, after job 1 it is 6
    // and after job 2 it is 0. Two paths end with job 0 or job 1, both at time 1.
    let spec = vec![(0, 99, 1), (0, 99, 1), (0, 99, 1), (0, 6, 1)];
    let setup = vec![
        vec![0, 0, 0, 5],
        vec![0, 0, 0, 6],
        vec![0, 0, 0, 0],
        vec![0, 0, 0, 0],
    ];
    let removed_with = |mode| {
        let c = setup_constraint(mode, &spec, &setup);
        removed_above_merged(&c, &[&[0], &[1]], 3, &[2, 0])
    };
    // The last job is not known: the smallest setup of any job is 0, the edge looks fine.
    assert!(!removed_with(SetupRelaxation::LastJob));
    // But the last job is one of the two first jobs, and 1 + 5 + 1 is late.
    assert!(removed_with(SetupRelaxation::LastSet));
    assert!(removed_with(SetupRelaxation::ArcTimes));
    // The exact edges are removed by all of them.
    for mode in SetupRelaxation::ALL {
        let c = setup_constraint(mode, &spec, &setup);
        assert!(removed(&c, &[0], 3, &[1, 2]), "{mode:?}");
        assert!(removed(&c, &[1], 3, &[0, 2]), "{mode:?}");
        assert!(!removed(&c, &[2], 3, &[0, 1]), "{mode:?}");
    }
}

#[test]
fn the_same_for_the_jobs_after_the_edge() {
    // The mirror image: job 0 is followed by job 1 (setup 5) or job 2 (setup 6), which both
    // have to be over by 6, where job 3 would follow job 0 with a setup of 0.
    let spec = vec![(0, 99, 1), (0, 6, 1), (0, 6, 1), (0, 99, 1)];
    let setup = vec![
        vec![0, 5, 6, 0],
        vec![0, 0, 0, 0],
        vec![0, 0, 0, 0],
        vec![0, 0, 0, 0],
    ];
    let removed_with = |mode| {
        let c = setup_constraint(mode, &spec, &setup);
        let below: Vec<_> = [&[1, 3][..], &[2, 3][..]]
            .iter()
            .map(|path| bottom_up(&c, path))
            .collect();
        c.is_assignment_invalid(&top_down(&c, &[]), &merged(&c, &below), 0, c.symbol(0))
    };
    assert!(!removed_with(SetupRelaxation::LastJob));
    assert!(removed_with(SetupRelaxation::LastSet));
    assert!(removed_with(SetupRelaxation::ArcTimes));
}

#[test]
fn arc_times_keep_the_time_of_each_last_job() {
    // One path ends with job 0 at time 10, the other with job 1 at time 2. The setup into job
    // 2 is 0 after job 0 and 9 after job 1: the first path arrives at 10, the second at 11.
    // Job 2 has to be over by 10 and lasts 1, so neither can place it, but a state that keeps
    // the best time (2) and the best setup (0) does not see it.
    let spec = vec![(0, 99, 10), (0, 99, 2), (0, 10, 1)];
    let setup = vec![vec![0, 0, 0], vec![0, 0, 9], vec![0, 0, 0]];
    let removed_with = |mode| {
        let c = setup_constraint(mode, &spec, &setup);
        removed_above_merged(&c, &[&[0], &[1]], 2, &[1])
    };
    assert!(!removed_with(SetupRelaxation::LastJob));
    assert!(!removed_with(SetupRelaxation::LastSet));
    assert!(removed_with(SetupRelaxation::ArcTimes));
}

#[test]
fn arc_times_do_not_remove_an_edge_that_one_path_can_take() {
    // The same, but the setup after job 1 is 5 and the path of job 1 can place job 2.
    let spec = vec![(0, 99, 10), (0, 99, 2), (0, 10, 1)];
    let setup = vec![vec![0, 0, 0], vec![0, 0, 5], vec![0, 0, 0]];
    let c = setup_constraint(SetupRelaxation::ArcTimes, &spec, &setup);
    // 2 + 5 + 1 = 8 is in time, and 10 + 0 + 1 = 11 is not: the best of the two counts.
    assert!(!removed_above_merged(&c, &[&[0], &[1]], 2, &[1]));
}

#[test]
fn the_bounds_in_the_scalars_of_arc_times_are_the_best_and_worst_of_the_slots() {
    let spec = vec![(0, 99, 10), (0, 99, 2), (0, 99, 1)];
    let setup = vec![vec![0, 0, 0], vec![0, 0, 9], vec![0, 0, 0]];
    let c = setup_constraint(SetupRelaxation::ArcTimes, &spec, &setup);
    let m = merged(&c, &[top_down(&c, &[0]), top_down(&c, &[1])]);
    assert_eq!(times(&c, &m)[..2], [2, 10]);
    // After job 2, whose setup is 0 or 9: ends at 11 (from 0) or at 12 (from 1).
    let mut child = c.identity_property();
    c.fold(&mut child, &m, 2, true);
    assert_eq!(times(&c, &child)[..2], [11, 12]);
    // With the last job known, the setup is the one of the path.
    assert_eq!(times(&c, &top_down(&c, &[1, 2]))[..2], [12, 12]);
    assert_eq!(times(&c, &top_down(&c, &[0, 2]))[..2], [11, 11]);
}

#[test]
fn the_sets_and_slots_work_across_words() {
    // 70 jobs, so the set (with its bit for the empty path) has two words, and so do the
    // slots. A setup of 1 from each job to the next one only.
    let n = 70;
    let spec = vec![(0, 999, 1); n];
    let mut setup = vec![vec![0; n]; n];
    for (job, row) in setup.iter_mut().enumerate().take(n - 1) {
        row[job + 1] = 1;
    }
    for mode in SetupRelaxation::ALL {
        let c = setup_constraint(mode, &spec, &setup);
        // Job 66 ends at 1, then job 67 comes after a setup of 1: it ends at 3.
        assert_eq!(times(&c, &top_down(&c, &[66, 67]))[..2], [3, 3], "{mode:?}");
        // In the other order, job 66 comes after 67 without setup.
        assert_eq!(times(&c, &top_down(&c, &[67, 66]))[..2], [2, 2], "{mode:?}");
        assert_eq!(
            times(&c, &bottom_up(&c, &[65, 66]))[2..],
            [996, 996],
            "{mode:?}"
        );
        let m = merged(&c, &[top_down(&c, &[66]), top_down(&c, &[67])]);
        assert!(!c.is_single_state(&m, 0), "{mode:?}");
        assert!(c.is_single_state(&top_down(&c, &[69]), 0), "{mode:?}");
        // The first job of the path is on the other side of the word boundary.
        assert_eq!(
            times(&c, &top_down(&c, &[0, 1, 2]))[..2],
            [5, 5],
            "{mode:?}"
        );
    }
}

#[test]
fn a_relaxed_diagram_with_a_stronger_relaxation_has_no_more_paths() {
    // The three relaxations never lose a solution (tested above). A stronger one removes
    // more edges on the nodes it merges, so for the same merging it keeps no more paths.
    // Merging depends on the order of the states, so what is compared is the count of the
    // paths that are not solutions, for the width where all of them merge the same way:
    // width 1, one node per layer.
    let mut rng = Lcg(2026);
    for _ in 0..60 {
        let n = 2 + rng.below(4) as usize;
        let spec = random_spec(&mut rng, n);
        let setup = random_setup(&mut rng, n);
        let paths = |mode| {
            let mdd = compile(
                problem_setup(mode, &spec, &vec![], &setup),
                (0..n).collect(),
                1,
            );
            accepted(&mdd).len()
        };
        let last_job = paths(SetupRelaxation::LastJob);
        let last_set = paths(SetupRelaxation::LastSet);
        let arc_times = paths(SetupRelaxation::ArcTimes);
        assert!(last_set <= last_job, "{spec:?} {setup:?}");
        assert!(arc_times <= last_set, "{spec:?} {setup:?}");
    }
}

// ----------------------------------------------------------------------------------------
// Padding with a dummy job
// ----------------------------------------------------------------------------------------

/// `slots` variables over the jobs and the dummy (`0..=n`), and the padded constraint over
/// them with the identity ordering already set.
fn padded(
    mode: SetupRelaxation,
    spec: &Spec,
    precedences: &Pairs,
    setup: &Option<Matrix>,
    slots: usize,
) -> Disjunctive {
    let n = spec.len() as isize;
    let mut problem = Problem::default();
    let vars = problem.add_variables(slots, (0..=n).collect());
    let (r, d, p) = lists(spec);
    let precedences = Some(precedences.clone()).filter(|p| !p.is_empty());
    let setup = setup
        .clone()
        .map(|matrix| SetupTimes::new(matrix).with_relaxation(mode));
    let mut c = Disjunctive::new(vars.clone(), r, d, p, precedences, setup, true, &problem);
    c.update_variable_ordering(&vars);
    c
}

/// The problem with only the padded constraint.
fn padded_problem(
    mode: SetupRelaxation,
    spec: &Spec,
    precedences: &Pairs,
    setup: &Option<Matrix>,
    slots: usize,
) -> Problem {
    let n = spec.len() as isize;
    let mut problem = Problem::default();
    let vars = problem.add_variables(slots, (0..=n).collect());
    let (r, d, p) = lists(spec);
    let setup = setup
        .clone()
        .map(|matrix| SetupTimes::new(matrix).with_relaxation(mode));
    disjunctive(
        &mut problem,
        vars,
        r,
        d,
        p,
        Some(precedences.clone()),
        setup,
        true,
    );
    problem
}

/// Whether `sequence` is a valid padded sequence, by a definition that does not use the
/// constraint: real jobs once each and in time, then dummies; a precedence binds the jobs
/// that are in the sequence.
fn reference_padded(
    spec: &Spec,
    precedences: &Pairs,
    setup: &Option<Matrix>,
    sequence: &[isize],
) -> bool {
    let n = spec.len();
    let mut padded = false;
    let mut position: Vec<Option<usize>> = vec![None; n];
    let mut previous: Option<usize> = None;
    let mut free_at: Option<isize> = None;
    for (index, &value) in sequence.iter().enumerate() {
        if value == n as isize {
            padded = true;
            continue;
        }
        if value < 0 || value > n as isize || padded {
            return false;
        }
        let job = value as usize;
        if position[job].is_some() {
            return false;
        }
        position[job] = Some(index);
        let (release, deadline, duration) = spec[job];
        let ready = match (free_at, previous) {
            (Some(free), Some(last)) => free + setup.as_ref().map_or(0, |m| m[last][job]),
            (Some(free), None) => free,
            (None, _) => release,
        };
        let start = ready.max(release);
        if start + duration > deadline {
            return false;
        }
        free_at = Some(start + duration);
        previous = Some(job);
    }
    precedences.iter().all(
        |&(before, after)| match (position[before], position[after]) {
            (Some(first), Some(second)) => first < second,
            _ => true,
        },
    )
}

/// The valid padded sequences of `slots` positions.
fn expected_padded(
    spec: &Spec,
    precedences: &Pairs,
    setup: &Option<Matrix>,
    slots: usize,
) -> Vec<Vec<isize>> {
    all_tuples(slots, spec.len() as isize + 1)
        .into_iter()
        .filter(|sequence| reference_padded(spec, precedences, setup, sequence))
        .collect()
}

/// A random instance of padded jobs: jobs, precedences, maybe setup times, and a scope that
/// is shorter than, as long as, or longer than the number of jobs.
fn random_padded(rng: &mut Lcg) -> (Spec, Pairs, Option<Matrix>, usize) {
    let n = 1 + rng.below(3) as usize;
    let spec = random_spec(rng, n);
    let precedences = random_precedences(rng, n);
    let setup = (rng.below(2) == 0).then(|| random_setup(rng, n));
    let slots = 1 + rng.below(4) as usize;
    (spec, precedences, setup, slots)
}

#[test]
fn a_padded_sequence_ends_with_dummies_and_a_job_is_at_most_once() {
    // Three jobs of 2 in [0, 9]; the dummy is 3.
    let spec = vec![(0, 9, 2); 3];
    let c = padded(SetupRelaxation::LastJob, &spec, &vec![], &None, 4);
    assert!(c.is_satisfied(&[0, 1, 2, 3]));
    assert!(c.is_satisfied(&[2, 3, 3, 3]));
    assert!(c.is_satisfied(&[3, 3, 3, 3]));
    // A dummy cannot be followed by a job, a job cannot be repeated, 4 is nothing.
    assert!(!c.is_satisfied(&[0, 3, 1, 3]));
    assert!(!c.is_satisfied(&[3, 0, 3, 3]));
    assert!(!c.is_satisfied(&[0, 0, 3, 3]));
    assert!(!c.is_satisfied(&[0, 4, 3, 3]));
    // The jobs do not all have to be there.
    assert!(c.is_satisfied(&[1, 3, 3, 3]));
}

#[test]
fn a_dummy_takes_no_time_and_no_setup() {
    // Job 1 ends by 7: after job 0 (2) and a setup of 3 it starts at 5 and ends at 7, in
    // time, whether a dummy follows or not. Dummies do not delay anything.
    let spec = vec![(0, 20, 2), (0, 7, 2)];
    let setup = Some(vec![vec![0, 3], vec![0, 0]]);
    let c = padded(SetupRelaxation::LastJob, &spec, &vec![], &setup, 4);
    assert!(c.is_satisfied(&[0, 1, 2, 2]));
    assert!(c.is_satisfied(&[1, 0, 2, 2]));
    let tighter = Some(vec![vec![0, 4], vec![0, 0]]);
    let c = padded(SetupRelaxation::LastJob, &spec, &vec![], &tighter, 4);
    assert!(!c.is_satisfied(&[0, 1, 2, 2]));
}

#[test]
fn a_precedence_only_binds_the_jobs_that_are_in_the_sequence() {
    let spec = vec![(0, 99, 1); 3];
    let c = padded(SetupRelaxation::LastJob, &spec, &vec![(0, 2)], &None, 3);
    assert!(c.is_satisfied(&[0, 1, 2]));
    assert!(!c.is_satisfied(&[2, 1, 0]));
    // Job 0 is not on this machine: no constraint on job 2 from it.
    assert!(c.is_satisfied(&[2, 1, 3]));
    assert!(c.is_satisfied(&[1, 2, 3]));
    // Job 2 is not here either.
    assert!(c.is_satisfied(&[1, 0, 3]));
}

fn is_satisfied_with_padding_agrees_with_the_reference(mode: SetupRelaxation) {
    let mut rng = Lcg(5150);
    for _ in 0..60 {
        let (spec, precedences, setup, slots) = random_padded(&mut rng);
        let c = padded(mode, &spec, &precedences, &setup, slots);
        for sequence in all_tuples(slots, spec.len() as isize + 2) {
            // Values go one past the dummy, to check that they are refused.
            assert_eq!(
                c.is_satisfied(&sequence),
                reference_padded(&spec, &precedences, &setup, &sequence),
                "{spec:?} {precedences:?} {setup:?} on {sequence:?}"
            );
        }
    }
}

each_relaxation!(is_satisfied_with_padding_modes => is_satisfied_with_padding_agrees_with_the_reference);

fn the_exact_mdd_with_padding_agrees_with_the_reference(mode: SetupRelaxation) {
    let mut rng = Lcg(77);
    for _ in 0..100 {
        let (spec, precedences, setup, slots) = random_padded(&mut rng);
        let mdd = compile(
            padded_problem(mode, &spec, &precedences, &setup, slots),
            (0..slots).collect(),
            usize::MAX,
        );
        assert_eq!(
            accepted(&mdd),
            expected_padded(&spec, &precedences, &setup, slots),
            "{spec:?} {precedences:?} {setup:?} on {slots} slots"
        );
    }
}

each_relaxation!(exact_padding_modes => the_exact_mdd_with_padding_agrees_with_the_reference);

fn relaxed_mdds_with_padding_never_lose_a_solution(mode: SetupRelaxation) {
    let mut rng = Lcg(404);
    for _ in 0..60 {
        let (spec, precedences, setup, slots) = random_padded(&mut rng);
        let want = expected_padded(&spec, &precedences, &setup, slots);
        for width in [1usize, 2, 3, usize::MAX] {
            let mdd = compile(
                padded_problem(mode, &spec, &precedences, &setup, slots),
                (0..slots).collect(),
                width,
            );
            let got = accepted(&mdd);
            for solution in &want {
                assert!(
                    got.contains(solution),
                    "lost {solution:?}: {spec:?} {precedences:?} {setup:?} width {width}"
                );
            }
        }
    }
}

each_relaxation!(relaxed_padding_modes => relaxed_mdds_with_padding_never_lose_a_solution);

fn a_single_path_is_removed_exactly_when_it_violates_the_padded_constraint(mode: SetupRelaxation) {
    let mut rng = Lcg(31337);
    for _ in 0..40 {
        let (spec, precedences, setup, slots) = random_padded(&mut rng);
        let c = padded(mode, &spec, &precedences, &setup, slots);
        for sequence in all_tuples(slots, spec.len() as isize + 1) {
            let some_edge_removed = (0..slots).any(|k| {
                c.is_assignment_invalid(
                    &top_down(&c, &sequence[..k]),
                    &bottom_up(&c, &sequence[k + 1..]),
                    k,
                    c.symbol(sequence[k]),
                )
            });
            assert_eq!(
                some_edge_removed,
                !c.is_satisfied(&sequence),
                "{spec:?} {precedences:?} {setup:?} on {sequence:?}"
            );
        }
    }
}

each_relaxation!(single_path_padding_modes => a_single_path_is_removed_exactly_when_it_violates_the_padded_constraint);

#[test]
fn the_dummy_job_leaves_the_bounds_and_the_open_job_alone() {
    let spec = vec![(0, 99, 2); 3];
    let setup = Some(vec![vec![0, 1, 1], vec![1, 0, 5], vec![1, 1, 0]]);
    for mode in SetupRelaxation::ALL {
        let c = padded(mode, &spec, &vec![], &setup, 4);
        assert_eq!(
            times(&c, &top_down(&c, &[0, 3, 3])),
            times(&c, &top_down(&c, &[0])),
            "{mode:?}"
        );
        assert_eq!(
            times(&c, &bottom_up(&c, &[3, 3, 1])),
            times(&c, &bottom_up(&c, &[1])),
            "{mode:?}"
        );
        // A machine with only dummies has placed nothing: no time yet.
        assert_eq!(
            times(&c, &top_down(&c, &[3, 3]))[..2],
            times(&c, &top_down(&c, &[]))[..2],
            "{mode:?}"
        );
        // The dummy is part of the state: the same jobs with and without a dummy differ.
        assert!(top_down(&c, &[0, 3]) != top_down(&c, &[0]), "{mode:?}");
        // One path with a dummy is a single state, and merging it with a path that has none
        // is not.
        assert!(c.is_single_state(&top_down(&c, &[0, 3]), 0), "{mode:?}");
        assert!(
            !c.is_single_state(
                &merged(&c, &[top_down(&c, &[0, 3]), top_down(&c, &[0, 1])]),
                0
            ),
            "{mode:?}"
        );
    }
}

#[test]
fn a_job_cannot_follow_a_dummy_and_a_dummy_cannot_precede_a_job() {
    let spec = vec![(0, 99, 1); 3];
    let c = padded(SetupRelaxation::LastJob, &spec, &vec![], &None, 4);
    // After a dummy: only dummies.
    assert!(removed(&c, &[3], 0, &[3, 3]));
    assert!(!removed(&c, &[3], 3, &[3, 3]));
    // Before a job: no dummy.
    assert!(removed(&c, &[0], 3, &[1, 3]));
    assert!(!removed(&c, &[0], 3, &[3, 3]));
    // A job that is on every path above or below is not repeated.
    assert!(removed(&c, &[0], 0, &[1, 3]));
    assert!(removed(&c, &[1], 0, &[0, 3]));
    // The dummy value can be repeated.
    assert!(!removed(&c, &[0, 3], 3, &[3]));
}

#[test]
fn padding_does_not_ask_for_all_the_jobs_to_be_placed() {
    // The rule of the covering and the Hall sets are for permutations. With two slots and
    // three jobs they would remove every edge; with padding, none of these sequences is
    // refused for being incomplete.
    let spec = vec![(0, 99, 1); 3];
    let c = padded(SetupRelaxation::LastJob, &spec, &vec![], &None, 2);
    for sequence in [[0, 1], [2, 3], [3, 3], [1, 0]] {
        assert!(c.is_satisfied(&sequence));
        for k in 0..2 {
            assert!(
                !removed(&c, &sequence[..k], sequence[k], &sequence[k + 1..]),
                "{sequence:?} at {k}"
            );
        }
    }
}

#[test]
fn a_precedence_with_padding_is_filtered_on_both_sides_of_the_edge() {
    let spec = vec![(0, 99, 1); 3];
    let c = padded(SetupRelaxation::LastJob, &spec, &vec![(0, 2)], &None, 3);
    // Job 2 before job 0: seen at the edge of 2 (job 0 is on every path below) ...
    assert!(removed(&c, &[], 2, &[0, 1]));
    // ... and at the edge of 0 (job 2 is on every path above).
    assert!(removed(&c, &[2], 0, &[1]));
    // Job 0 absent: fine.
    assert!(!removed(&c, &[], 2, &[1, 3]));
    assert!(!removed(&c, &[1], 2, &[3]));
    // In order: fine.
    assert!(!removed(&c, &[0, 1], 2, &[]));
}

#[test]
fn the_scope_and_the_lists_may_differ_in_length_only_with_padding() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![0, 1, 2]);
    let make = |padding: bool, vars: Vec<VariableIndex>| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Disjunctive::new(
                vars,
                vec![0; 3],
                vec![9; 3],
                vec![1; 3],
                None,
                None,
                padding,
                &problem,
            )
        }))
    };
    assert!(make(true, vars.clone()).is_ok());
    assert!(make(false, vars.clone()).is_err());
    // Longer than the number of jobs is fine as well: the extra slots are dummies.
    let mut problem = Problem::default();
    let long = problem.add_variables(5, vec![0, 1, 2, 3]);
    let c = Disjunctive::new(
        long,
        vec![0; 3],
        vec![9; 3],
        vec![1; 3],
        None,
        None,
        true,
        &problem,
    );
    assert!(c.is_satisfied(&[0, 1, 2, 3, 3]));
    assert!(!c.is_satisfied(&[0, 1, 2, 3, 0]));
}

#[test]
#[should_panic(expected = "Disjunctive: deadline has 2 entries for 3 jobs")]
fn the_lists_of_a_padded_constraint_have_the_length_of_release() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![0, 1, 2]);
    Disjunctive::new(
        vars,
        vec![0; 3],
        vec![9; 2],
        vec![1; 3],
        None,
        None,
        true,
        &problem,
    );
}

#[test]
fn padding_is_in_the_key_and_the_arity_is_the_scope() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(2, vec![0, 1, 2]);
    let key = |padding: bool| {
        Disjunctive::new(
            vars.clone(),
            vec![0; 2],
            vec![9; 2],
            vec![1; 2],
            None,
            None,
            padding,
            &problem,
        )
        .structural_key(&problem)
    };
    assert_ne!(key(true), key(false));
    let ConstraintShapeKey::Disjunctive { arity, padding, .. } = key(true) else {
        panic!("not a disjunctive key");
    };
    assert!(padding);
    assert_eq!(arity, 2);
    // The key rebuilds an equivalent constraint through the arena.
    let c = Disjunctive::new(
        problem.add_variables(4, vec![0, 1, 2]),
        vec![0; 2],
        vec![9; 2],
        vec![1; 2],
        None,
        None,
        true,
        &problem,
    );
    let ConstraintShapeKey::Disjunctive { arity, padding, .. } = c.structural_key(&problem) else {
        panic!("not a disjunctive key");
    };
    assert_eq!((arity, padding), (4, true));
}

#[test]
fn without_padding_the_dummy_value_is_refused() {
    let spec = vec![(0, 99, 1); 2];
    let c = disj(&spec);
    assert!(!c.is_satisfied(&[0, 2]));
    assert!(removed(&c, &[0], 2, &[]));
}
