//! Optimisation: the bound on the objective, the best solution found, and the shortest paths
//! they come from. See "Optimisation" in the module documentation.

use super::*;

/// What the compiler keeps of the objective of the problem it compiles, when it has one.
#[derive(Clone)]
pub(super) struct Optimisation {
    /// The group of the [`ObjectiveBound`] (a group of its own: one objective per diagram).
    group: usize,
    /// Per layer, the cost of each value of the layer's variable, by value index.
    layer_costs: Vec<Vec<isize>>,
    /// The objective, for the value of a full assignment.
    objective: Objective,
    /// The bound $B$: the diagram keeps the solutions of cost at most $B$.
    pub(super) bound: Option<isize>,
    /// The best solution found by the compiler, with its cost, one value per variable of the
    /// problem (the variables out of the diagram take the first value of their domain).
    pub(super) incumbent: Option<(isize, Vec<isize>)>,
}

impl Optimisation {
    /// The optimisation of the diagram with branching order `order`, whose objective is the
    /// constraint in group `group`.
    pub(super) fn new(
        problem: &Problem,
        objective: &Objective,
        order: &[VariableIndex],
        group: usize,
    ) -> Self {
        let layer_costs = order
            .iter()
            .map(|&variable| {
                problem[variable]
                    .iter_domain()
                    .map(|value| objective.cost(variable, value))
                    .collect()
            })
            .collect();
        Self {
            group,
            layer_costs,
            objective: objective.clone(),
            bound: None,
            incumbent: None,
        }
    }
}

/// The cheapest paths from the root to every node: over all the nodes, and over the exact
/// nodes only. For each node, its cost and the parent edge it comes from (`None` for the root and
/// for the nodes no such path reaches).
struct ShortestPaths {
    /// Per layer and node position: the cheapest cost over all paths, and its last edge.
    all: PerLayer<Option<(isize, Option<EdgeIndex>)>>,
    /// The same over the paths of exact nodes only.
    exact: PerLayer<Option<(isize, Option<EdgeIndex>)>>,
}

impl Compiler {
    /// The cheapest paths of the diagram as it is now, computed from its edges in one pass over
    /// them (not from the properties, which the incremental updates can leave out of date).
    fn shortest_paths(&self, optimisation: &Optimisation) -> ShortestPaths {
        let layers = self.mdd.number_layers();
        let empty = |layer: usize| vec![None; self.mdd.nodes[layer].len()];
        let mut all: PerLayer<_> = (0..layers).map(empty).collect();
        let mut exact: PerLayer<_> = (0..layers).map(empty).collect();
        all[0][0] = Some((0, None));
        exact[0][0] = Some((0, None));
        type Best = Option<(isize, Option<EdgeIndex>)>;
        let relax = |best: &mut Best, cost: isize, edge: EdgeIndex| {
            if best.is_none_or(|(known, _)| cost < known) {
                *best = Some((cost, Some(edge)));
            }
        };
        for layer in 0..layers - 1 {
            for (index, edge) in self.mdd.edges[layer].iter().enumerate() {
                if !edge.is_active() {
                    continue;
                }
                let NodeIndex(_, from) = edge.from();
                let NodeIndex(_, to) = edge.to();
                let cost = optimisation.layer_costs[layer][edge.assignment().0];
                let index = EdgeIndex(layer, index);
                if let Some((above, _)) = all[layer][from] {
                    relax(&mut all[layer + 1][to], above.saturating_add(cost), index);
                }
                let exact_parent = !self.mdd[edge.from()].is_relaxed();
                if exact_parent && let Some((above, _)) = exact[layer][from] {
                    relax(&mut exact[layer + 1][to], above.saturating_add(cost), index);
                }
            }
        }
        ShortestPaths { all, exact }
    }

    /// The assignment of the path that ends at the sink in `best` (see [`ShortestPaths`]): one
    /// value per variable of the problem, the first value of its domain for a variable out of the
    /// diagram. `None` if no path reaches the sink.
    fn path_assignment(
        &self,
        best: &PerLayer<Option<(isize, Option<EdgeIndex>)>>,
    ) -> Option<Vec<isize>> {
        let problem = &self.mdd.problem;
        let mut assignment: Vec<isize> = problem
            .iter_variables()
            .map(|variable| problem[variable].value(ValueIndex(0)))
            .collect();
        let NodeIndex(mut layer, mut node) = self.mdd.sink();
        best[layer][node]?;
        while let Some((_, Some(edge))) = best[layer][node] {
            let edge = &self.mdd[edge];
            let variable = self.mdd.order[layer - 1];
            assignment[variable.0] = problem[variable].value(edge.assignment());
            NodeIndex(layer, node) = edge.from();
        }
        Some(assignment)
    }

    /// True if `assignment` satisfies every constraint compiled in the diagram but the objective.
    fn satisfies_constraints(&self, assignment: &[isize]) -> bool {
        let problem = &self.mdd.problem;
        self.constraints
            .iter()
            .all(|&constraint| problem[constraint].is_satisfied(assignment))
    }

    /// Looks for a better solution in the diagram: the cheapest path, then the cheapest path of
    /// exact nodes, each kept if it satisfies the constraints. Records the best one as the
    /// incumbent, and returns true if it lowered the bound, which the caller must then propagate
    /// (see "Optimisation" in the module documentation). Does nothing without an objective.
    pub(super) fn improve_bound(&mut self) -> bool {
        let Some(optimisation) = &self.optimisation else {
            return false;
        };
        if self.mdd.is_unsat() {
            return false;
        }
        let paths = self.shortest_paths(optimisation);
        let mut best: Option<(isize, Vec<isize>)> = None;
        for candidate in [&paths.all, &paths.exact] {
            let Some(assignment) = self.path_assignment(candidate) else {
                continue;
            };
            if !self.satisfies_constraints(&assignment) {
                continue;
            }
            let cost = optimisation.objective.value(&assignment);
            if best.as_ref().is_none_or(|(known, _)| cost < *known) {
                best = Some((cost, assignment));
            }
        }
        let Some((cost, assignment)) = best else {
            return false;
        };
        let optimisation = self.optimisation.as_mut().expect("checked above");
        if optimisation
            .incumbent
            .as_ref()
            .is_none_or(|(known, _)| cost < *known)
        {
            optimisation.incumbent = Some((cost, assignment));
        }
        if optimisation.bound.is_some_and(|bound| bound <= cost) {
            return false;
        }
        optimisation.bound = Some(cost);
        self.push_bound();
        true
    }

    /// Gives the bound to the objective's constraint, which filters with it.
    fn push_bound(&mut self) {
        let Some(optimisation) = &self.optimisation else {
            return;
        };
        let bound = optimisation.bound;
        match &mut self.groups[optimisation.group] {
            Kind::ObjectiveBound(group) => {
                for propagator in &mut group.propagators {
                    propagator.set_bound(bound);
                }
            }
            _ => unreachable!("the objective has a group of its own"),
        }
    }

    /// Tightens the bound on the objective to `bound` if it is lower than the current one, and
    /// removes what the new bound rules out (a full propagation, which may leave the diagram
    /// unsatisfiable if no solution costs `bound` or less). The bound never goes up: what a
    /// tighter bound removed cannot come back. Use it to share a bound found elsewhere (another
    /// solver, another process).
    ///
    /// # Panics
    ///
    /// If the problem compiled has no objective (see [`Compiler::with_objective`]).
    pub fn set_bound(&mut self, bound: isize) {
        let optimisation = self
            .optimisation
            .as_mut()
            .expect("set_bound needs a problem with an objective, compiled with `with_objective`");
        if optimisation.bound.is_some_and(|known| known <= bound) || self.mdd.is_unsat() {
            return;
        }
        optimisation.bound = Some(bound);
        self.push_bound();
        self.snapshot.take();
        let mut never = || false;
        let mut budget = Budget::start(&CompileLimits::new(), &mut never);
        self.settle(&mut budget);
        if !self.mdd.is_unsat() {
            self.force_clean();
        }
    }

    /// True if the objective is compiled in the diagram (see [`Compiler::with_objective`]).
    pub fn has_objective(&self) -> bool {
        self.optimisation.is_some()
    }

    /// The bound $B$ on the objective, constant included: the diagram keeps the solutions of cost
    /// at most $B$. `None` without an objective or before any bound is known.
    pub fn bound(&self) -> Option<isize> {
        self.optimisation.as_ref().and_then(|o| o.bound)
    }

    /// The best solution the compiler found, as its cost and one value per variable of the
    /// problem (the first value of its domain for the variables out of the diagram). `None`
    /// without an objective, or if none was found (the bound may then come from
    /// [`set_bound`](Self::set_bound)).
    pub fn best_solution(&self) -> Option<&(isize, Vec<isize>)> {
        self.optimisation
            .as_ref()
            .and_then(|o| o.incumbent.as_ref())
    }

    /// A lower bound on the objective of every solution: the cost of the cheapest path of the
    /// diagram, constant included. Computed in one pass over the diagram. `None` without an
    /// objective or on an unsatisfiable diagram.
    pub fn dual_bound(&self) -> Option<isize> {
        let optimisation = self.optimisation.as_ref()?;
        if self.mdd.is_unsat() {
            return None;
        }
        let NodeIndex(layer, node) = self.mdd.sink();
        let paths = self.shortest_paths(optimisation);
        let (cost, _) = paths.all[layer][node]?;
        Some(cost.saturating_add(optimisation.objective.constant()))
    }

    /// True if the best solution found is proved optimal: it costs the
    /// [`dual_bound`](Self::dual_bound), which no solution can beat. On an exact diagram this holds
    /// once refined, and the diagram then holds exactly the optimal solutions.
    pub fn is_optimal(&self) -> bool {
        match self.best_solution() {
            Some(&(cost, _)) => self.dual_bound() == Some(cost),
            None => false,
        }
    }
}

#[cfg(test)]
mod test_optimisation {
    use super::*;
    use crate::constraints::{all_different, not_equals, regular, sum};

    /// A small random generator, for the random instances.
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

    /// Every path of the diagram, as one value per variable of the problem (the first value of
    /// its domain out of the diagram), sorted.
    fn paths(mdd: &Mdd) -> Vec<Vec<isize>> {
        if mdd.is_unsat() {
            return vec![];
        }
        let problem = mdd.problem();
        let start: Vec<isize> = problem
            .iter_variables()
            .map(|v| problem[v].value(ValueIndex(0)))
            .collect();
        let mut done = vec![];
        let mut stack = vec![(mdd.root(), start)];
        while let Some((node, assignment)) = stack.pop() {
            if node == mdd.sink() {
                done.push(assignment);
                continue;
            }
            let variable = mdd.decision_at_layer(node.layer());
            for (value, child) in mdd.children(node) {
                let mut next = assignment.clone();
                next[variable.0] = problem[variable].value(value);
                stack.push((child, next));
            }
        }
        done.sort();
        done
    }

    /// The solutions of `problem`, sorted, by brute force.
    fn solutions(problem: &Problem) -> Vec<Vec<isize>> {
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
        all.retain(|t| problem.is_solution(t));
        all.sort();
        all
    }

    /// The optimum of `problem` and its optimal solutions, sorted, by brute force.
    fn optimal_solutions(problem: &Problem) -> (isize, Vec<Vec<isize>>) {
        let all = solutions(problem);
        let value = |t: &Vec<isize>| problem.objective_value(t).unwrap();
        let optimum = all.iter().map(value).min().expect("a feasible instance");
        (
            optimum,
            all.into_iter().filter(|t| value(t) == optimum).collect(),
        )
    }

    fn compiler(problem: &Arc<Problem>) -> Compiler {
        let constraints: Vec<_> = problem.iter_constraints().collect();
        Compiler::with_objective(
            Arc::clone(problem),
            CompilationHeuristic::default(),
            &constraints,
        )
    }

    /// A 3 x 3 assignment: worker `i` takes task `x_i`, all different, at the cost of the matrix.
    fn assignment() -> Problem {
        let costs = [[4, 1, 3], [2, 0, 5], [3, 2, 2]];
        let mut problem = Problem::default();
        let x = problem.add_variables(3, vec![0, 1, 2]);
        all_different(&mut problem, x.clone());
        let mut objective = Objective::new(0);
        for (i, row) in costs.iter().enumerate() {
            objective.add_table(x[i], (0..3).map(|task| (task as isize, row[task])));
        }
        problem.set_objective(objective);
        problem
    }

    /// The colours 1 to 3 of a cycle of 5 nodes, of the smallest sum.
    fn coloured_cycle() -> Problem {
        let mut problem = Problem::default();
        let x = problem.add_variables(5, vec![1, 2, 3]);
        let mut objective = Objective::new(0);
        for i in 0..5 {
            not_equals(&mut problem, x[i], x[(i + 1) % 5]);
            objective.add_linear(x[i], 1);
        }
        problem.set_objective(objective);
        problem
    }

    /// Four binary variables that never take two 1 in a row (an automaton), with a cost table
    /// that rewards the 1s unequally, and a constant.
    fn sequence() -> Problem {
        let mut problem = Problem::default();
        let x = problem.add_variables(4, vec![0, 1]);
        // State 0: last value 0; state 1: last value 1, which cannot be followed by a 1.
        let transitions = vec![vec![Some(0), Some(1)], vec![Some(0), None]];
        regular(&mut problem, x.clone(), transitions, 0, vec![0, 1]);
        let mut objective = Objective::new(10);
        for (i, reward) in [-3, -5, -4, -1].into_iter().enumerate() {
            objective.add_table(x[i], [(0, 0), (1, reward)]);
        }
        problem.set_objective(objective);
        problem
    }

    /// Random problems of 4 variables of domain 0..3, an all-different and a sum, with random
    /// costs, some negative.
    fn random_problem(rng: &mut Lcg) -> Problem {
        let mut problem = Problem::default();
        let x = problem.add_variables(4, vec![0, 1, 2, 3]);
        all_different(&mut problem, x[..3].to_vec());
        sum(&mut problem, x[1..].to_vec(), 3 + rng.below(4) as isize);
        let mut objective = Objective::new(rng.below(5) as isize);
        for &variable in &x {
            let costs: Vec<(isize, isize)> =
                (0..4).map(|v| (v, rng.below(9) as isize - 3)).collect();
            objective.add_table(variable, costs);
        }
        problem.set_objective(objective);
        problem
    }

    fn toys() -> Vec<(&'static str, Problem)> {
        let mut rng = Lcg(7);
        let mut toys = vec![
            ("assignment", assignment()),
            ("cycle", coloured_cycle()),
            ("sequence", sequence()),
        ];
        while toys.len() < 23 {
            let problem = random_problem(&mut rng);
            if !solutions(&problem).is_empty() {
                toys.push(("random", problem));
            }
        }
        toys
    }

    #[test]
    fn an_exact_diagram_holds_exactly_the_optimal_solutions() {
        for (name, problem) in toys() {
            let (optimum, optimal) = optimal_solutions(&problem);
            let problem = Arc::new(problem);
            let mut compiler = compiler(&problem);
            compiler.refine(usize::MAX, usize::MAX);
            assert!(compiler.mdd().is_exact(), "{name}");
            assert_eq!(compiler.bound(), Some(optimum), "{name}");
            assert_eq!(compiler.dual_bound(), Some(optimum), "{name}");
            assert!(compiler.is_optimal(), "{name}");
            let (cost, best) = compiler.best_solution().unwrap().clone();
            assert_eq!(cost, optimum, "{name}");
            assert!(optimal.contains(&best), "{name}");
            assert_eq!(paths(compiler.mdd()), optimal, "{name}");
        }
    }

    #[test]
    fn the_known_optima_of_the_toys() {
        let optimum = |problem: Problem| {
            let problem = Arc::new(problem);
            let mut compiler = compiler(&problem);
            compiler.refine(usize::MAX, usize::MAX);
            compiler.bound()
        };
        // 1 + 2 + 2 (worker 0 on task 1, 1 on 0, 2 on 2).
        assert_eq!(optimum(assignment()), Some(5));
        // 1, 2, 1, 2, 3.
        assert_eq!(optimum(coloured_cycle()), Some(9));
        // 10 - 3 - 4 (x0 and x2), better than 10 - 5 - 1.
        assert_eq!(optimum(sequence()), Some(3));
    }

    #[test]
    fn a_relaxed_diagram_keeps_every_optimal_solution_and_bounds_the_optimum() {
        for (name, problem) in toys() {
            let (optimum, optimal) = optimal_solutions(&problem);
            let problem = Arc::new(problem);
            for (width, passes) in [(1, 1), (2, 1), (2, usize::MAX), (3, 2)] {
                let label = format!("{name}, width {width}, {passes} passes");
                let mut compiler = compiler(&problem);
                compiler.refine(width, passes);
                assert!(compiler.dual_bound().unwrap() <= optimum, "{label}");
                if let Some(bound) = compiler.bound() {
                    assert!(bound >= optimum, "{label}");
                    let (cost, best) = compiler.best_solution().unwrap();
                    assert_eq!(*cost, bound, "{label}");
                    assert!(problem.is_solution(best), "{label}");
                    assert_eq!(problem.objective_value(best), Some(*cost), "{label}");
                }
                let kept = paths(compiler.mdd());
                for solution in &optimal {
                    assert!(kept.contains(solution), "{label}: lost {solution:?}");
                }
            }
        }
    }

    #[test]
    fn the_bound_only_tightens() {
        let problem = Arc::new(assignment());
        let mut compiler = compiler(&problem);
        assert!(compiler.has_objective());
        assert_eq!(compiler.bound(), None);
        compiler.set_bound(7);
        assert_eq!(compiler.bound(), Some(7));
        compiler.set_bound(9);
        assert_eq!(compiler.bound(), Some(7));
        let costs = |compiler: &Compiler| -> Vec<isize> {
            paths(compiler.mdd())
                .iter()
                .filter(|t| problem.is_solution(t))
                .map(|t| problem.objective_value(t).unwrap())
                .collect()
        };
        assert!(costs(&compiler).iter().all(|&cost| cost <= 7));
        // The optimum is 5: a bound below it leaves no solution.
        compiler.set_bound(4);
        assert!(compiler.mdd().is_unsat());
        assert!(!compiler.is_optimal());
    }

    #[test]
    fn an_external_bound_above_the_optimum_is_improved_by_the_refinement() {
        let problem = Arc::new(coloured_cycle());
        let mut compiler = compiler(&problem);
        compiler.set_bound(12);
        compiler.refine(usize::MAX, usize::MAX);
        assert_eq!(compiler.bound(), Some(9));
        assert!(compiler.is_optimal());
    }

    #[test]
    fn maximising_is_minimising_the_negated_objective() {
        let mut problem = assignment();
        let negated = problem.objective().unwrap().negated();
        problem.set_objective(negated);
        let problem = Arc::new(problem);
        let mut compiler = compiler(&problem);
        compiler.refine(usize::MAX, usize::MAX);
        // The most expensive assignment: 4 + 5 + 2 (tasks 0, 2, 1).
        assert_eq!(compiler.bound(), Some(-11));
        assert_eq!(compiler.best_solution().unwrap().1, vec![0, 2, 1]);
    }

    #[test]
    fn without_with_objective_the_objective_is_ignored() {
        let problem = Arc::new(assignment());
        let constraints: Vec<_> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::clone(&problem),
            CompilationHeuristic::default(),
            &constraints,
        );
        compiler.refine(usize::MAX, usize::MAX);
        assert!(!compiler.has_objective());
        assert_eq!(compiler.bound(), None);
        assert_eq!(compiler.dual_bound(), None);
        assert_eq!(compiler.number_constraints(), 1);
        // All six permutations are left.
        assert_eq!(paths(compiler.mdd()).len(), 6);
    }

    #[test]
    fn the_objective_does_not_add_nodes_to_an_exact_diagram() {
        // The costs differ on every path, so a property that told nodes apart would split the
        // diagram into a tree; this one leaves the diagram of the constraints alone.
        let mut problem = Problem::default();
        let x = problem.add_variables(6, vec![0, 1]);
        let mut objective = Objective::new(0);
        for (i, &variable) in x.iter().enumerate() {
            objective.add_linear(variable, 1 << i);
        }
        sum(&mut problem, x.clone(), 3);
        problem.set_objective(objective);
        let problem = Arc::new(problem);
        let constraints: Vec<_> = problem.iter_constraints().collect();
        let mut plain = Compiler::new(
            Arc::clone(&problem),
            CompilationHeuristic::default(),
            &constraints,
        );
        plain.refine(usize::MAX, usize::MAX);
        let mut optimised = compiler(&problem);
        optimised.refine(usize::MAX, usize::MAX);
        // The optimum 1 + 2 + 4 is the only path left, and no layer is wider than without the
        // objective.
        assert_eq!(optimised.bound(), Some(7));
        assert_eq!(paths(optimised.mdd()), vec![vec![1, 1, 1, 0, 0, 0]]);
        for layer in 0..plain.mdd().number_layers() {
            assert!(
                optimised.mdd().number_nodes_in_layer(layer)
                    <= plain.mdd().number_nodes_in_layer(layer)
            );
        }
    }
}
