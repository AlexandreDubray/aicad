//! The objective function of a problem: a separable sum to minimise. See [`Objective`].

use super::*;
use std::collections::BTreeMap;

/// The costs of one variable: `weight * value`, plus the table entry of the value if there is a
/// table (an empty table adds nothing).
#[derive(Clone, Debug, Default, PartialEq, Eq, deepsize::DeepSizeOf)]
struct Term {
    /// The linear coefficient.
    weight: isize,
    /// The cost of each value, added to the linear part. Empty if none was given.
    table: BTreeMap<isize, isize>,
}

/// A separable objective $k + \sum_i c_i(x_i)$, to minimise.
///
/// # Meaning
///
/// An [`Objective`] is $f(x) = k + \sum_i c_i(x_i)$: a constant $k$ plus one cost per variable that
/// depends on the value of that variable alone. A cost is a linear term $w \cdot x_i$, a table of
/// one cost per value, or the sum of both. Adding terms on a variable that already has some adds
/// them up, so `2x + 3x` is `5x`.
///
/// The objective is always minimised: to maximise $g$, minimise $-g$ ([`Objective::negated`]).
///
/// A problem holds at most one objective ([`Problem::set_objective`]); the constraints are unchanged
/// by it. The compiler turns it into the constraint $f(x) \le B$ for a bound $B$ that it tightens
/// as it finds solutions: see [`ObjectiveBound`](crate::constraints::ObjectiveBound).
///
/// # Example
///
/// ```
/// use aicad::modelling::*;
///
/// let mut problem = Problem::default();
/// let x = problem.add_variables(2, vec![0, 1, 2]);
/// let mut objective = Objective::new(10);
/// objective.add_linear(x[0], 3);
/// objective.add_table(x[1], [(0, 5), (1, 0), (2, 1)]);
/// problem.set_objective(objective);
///
/// // 10 + 3 * 2 + 0
/// assert_eq!(problem.objective_value(&[2, 1]), Some(16));
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, deepsize::DeepSizeOf)]
pub struct Objective {
    /// The costs of each variable that has a term, by variable.
    terms: BTreeMap<VariableIndex, Term>,
    /// The constant $k$.
    constant: isize,
}

impl Objective {
    /// The objective that is the constant `constant`, with no term yet.
    pub fn new(constant: isize) -> Self {
        Self {
            terms: BTreeMap::new(),
            constant,
        }
    }

    /// Adds `constant` to the constant.
    pub fn add_constant(&mut self, constant: isize) {
        self.constant += constant;
    }

    /// Adds the term `weight * variable`.
    pub fn add_linear(&mut self, variable: VariableIndex, weight: isize) {
        self.terms.entry(variable).or_default().weight += weight;
    }

    /// Adds the cost `cost` to each value `value` of `variable`, for the pairs `(value, cost)` of
    /// `costs`. Once the objective is set on a problem, every variable with a table must have a
    /// cost for each value of its domain (see [`Objective::check`]).
    pub fn add_table(
        &mut self,
        variable: VariableIndex,
        costs: impl IntoIterator<Item = (isize, isize)>,
    ) {
        let table = &mut self.terms.entry(variable).or_default().table;
        for (value, cost) in costs {
            *table.entry(value).or_insert(0) += cost;
        }
    }

    /// The objective to minimise in order to maximise this one: every cost and the constant
    /// negated.
    pub fn negated(&self) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|(&variable, term)| {
                    let table = term.table.iter().map(|(&v, &c)| (v, -c)).collect();
                    let negated = Term {
                        weight: -term.weight,
                        table,
                    };
                    (variable, negated)
                })
                .collect(),
            constant: -self.constant,
        }
    }

    /// The constant $k$.
    pub fn constant(&self) -> isize {
        self.constant
    }

    /// The variables that have a term, in increasing order.
    pub fn variables(&self) -> impl Iterator<Item = VariableIndex> + '_ {
        self.terms.keys().copied()
    }

    /// The cost $c_i(v)$ of `value` for `variable`: 0 for a variable without a term.
    ///
    /// # Panics
    ///
    /// If `variable` has a table without an entry for `value`.
    pub fn cost(&self, variable: VariableIndex, value: isize) -> isize {
        let Some(term) = self.terms.get(&variable) else {
            return 0;
        };
        let tabled = if term.table.is_empty() {
            0
        } else {
            *term.table.get(&value).unwrap_or_else(|| {
                panic!(
                    "the cost table of variable {} has no entry for the value {value}",
                    variable.0
                )
            })
        };
        term.weight * value + tabled
    }

    /// The value $f(x)$ of `assignment`, which gives a value for every variable of the problem,
    /// indexed by variable.
    pub fn value(&self, assignment: &[isize]) -> isize {
        self.constant
            + self
                .terms
                .keys()
                .map(|&variable| self.cost(variable, assignment[variable.0]))
                .sum::<isize>()
    }

    /// Checks that the objective fits `problem`: every variable with a term is in the problem,
    /// and every table gives a cost for each value of its variable's domain. Returns the first
    /// problem found otherwise.
    pub fn check(&self, problem: &Problem) -> Result<(), String> {
        for (&variable, term) in &self.terms {
            if variable.0 >= problem.number_variables() {
                return Err(format!(
                    "the objective has a term on variable {}, but the problem has only {} variables",
                    variable.0,
                    problem.number_variables()
                ));
            }
            if term.table.is_empty() {
                continue;
            }
            if let Some(value) = problem[variable]
                .iter_domain()
                .find(|value| !term.table.contains_key(value))
            {
                return Err(format!(
                    "the cost table of variable {} has no entry for the value {value} of its domain",
                    variable.0
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod test_objective {
    use super::*;

    #[test]
    fn terms_on_a_variable_add_up() {
        let mut objective = Objective::new(1);
        objective.add_linear(VariableIndex(0), 2);
        objective.add_linear(VariableIndex(0), 3);
        objective.add_table(VariableIndex(0), [(0, 1), (1, 1)]);
        objective.add_table(VariableIndex(0), [(1, 4)]);
        objective.add_constant(2);
        assert_eq!(objective.cost(VariableIndex(0), 1), 5 + 1 + 4);
        assert_eq!(objective.value(&[1]), 3 + 10);
        assert_eq!(
            objective.variables().collect::<Vec<_>>(),
            [VariableIndex(0)]
        );
    }

    #[test]
    fn a_variable_without_a_term_costs_nothing() {
        let objective = Objective::new(0);
        assert_eq!(objective.cost(VariableIndex(3), 7), 0);
    }

    #[test]
    fn negating_negates_every_cost() {
        let mut objective = Objective::new(4);
        objective.add_linear(VariableIndex(0), 2);
        objective.add_table(VariableIndex(1), [(0, 3), (1, -1)]);
        let negated = objective.negated();
        for assignment in [[0, 0], [1, 1], [2, 0]] {
            assert_eq!(negated.value(&assignment), -objective.value(&assignment));
        }
    }

    #[test]
    fn check_refuses_a_table_that_misses_a_value() {
        let mut problem = Problem::default();
        let x = problem.add_variable(vec![0, 1, 2]);
        let mut objective = Objective::new(0);
        objective.add_table(x, [(0, 1), (1, 1)]);
        assert!(objective.check(&problem).unwrap_err().contains("value 2"));
        objective.add_table(x, [(2, 0)]);
        assert!(objective.check(&problem).is_ok());
    }

    #[test]
    fn check_refuses_a_variable_that_is_not_in_the_problem() {
        let problem = Problem::default();
        let mut objective = Objective::new(0);
        objective.add_linear(VariableIndex(0), 1);
        assert!(objective.check(&problem).is_err());
    }
}
