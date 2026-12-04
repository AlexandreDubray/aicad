//! ConsFormer original loss. This is a reimplementation of ConsFormer original loss. In order to
//! be efficient while retaining some genericity (as opposed to the [initial ConsFormer
//! code](https://github.com/khalil-research/ConsFormer) that uses one loss per problem), we group
//! constraint that can be grouped together so that matrix operations are used on the tensors to
//! compute the loss.
//!
//! # The penalties
//!
//! The network gives each variable $x_i$ a distribution $p_i$ over the values (a one-hot vector
//! for the variables it does not re-predict). Each constraint has a penalty that is zero exactly
//! when a one-hot assignment satisfies it:
//!
//! - `NotEquals`, and `AllDifferent` with fewer variables than values: the probability that two
//!   variables of the scope share a value, $\sum_{i < j} p_i \cdot p_j$.
//! - `AllDifferent` with as many variables as values (a permutation): every value must get a total
//!   probability of one, $\frac{1}{|D|} \sum_v (1 - \sum_i p_i(v))^2$.
//! - **Counting constraints**, `Among`, `AtLeast` and `Gcc`: a bound on how many variables of the
//!   scope take a value of a set $V$. With $c = \sum_i \sum_{v \in V} p_i(v)$, the expected
//!   number of variables in $V$ (the number itself on a one-hot assignment), a bound
//!   $lb \le c \le ub$ is violated by
//!
//!   $$\mathrm{viol} = \max(0, lb - c) + \max(0, c - ub),$$
//!
//!   and its penalty is $\mathrm{viol}^2$. `Among` is one such bound; `AtLeast` has
//!   $ub = |\text{scope}|$, which $c$ never exceeds; `Gcc` has one bound per bounded value $v$,
//!   with $V = \{v\}$. This generalises the cardinality penalty of ConsFormer,
//!   $|k - \sum_i p_i(j)|$ (squared, as all its penalties), which is $V = \{j\}$ and
//!   $lb = ub = k$. On a one-hot assignment, viol is the violation degree of the bound in
//!   constraint-based local search (Van Hentenryck and Michel, *Constraint-Based Local Search*,
//!   2005).
//!
//! The derivative of a counting penalty pushes every variable of the scope the same way: with
//! $P = \mathrm{viol}^2$ and a deficit ($c < lb$), $\partial P / \partial c = -2 (lb - c)$ and
//! $\partial c / \partial p_i(v) = [v \in V]$, so $\partial P / \partial p_i(v) = -2 (lb - c)$
//! for each value of $V$ and $0$ for the others; the softmax then turns this into the gradient of
//! the logits. Because $c$ is an expectation, two variables with $p_i(v) = \frac12$ count as one
//! variable in $V$, while a draw of the two may give none: as for ConsFormer's cardinality, the
//! peaked (low temperature) distributions of training keep this gap small.
//!
//! A value of a counting constraint that the network cannot predict (outside `0..domain_size`)
//! counts for nothing. The loss of a batch is the sum of the penalties of its constraints, divided
//! by the number of instances.
//!
//! # References
//!
//! "Self-Supervised Transformers as Iterative Solution Improvers for Constraint Satisfaction" - Xu
//! et al. ICML 2025

use std::collections::BTreeMap;

use burn::tensor::activation::relu;
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor};
use rustc_hash::FxHashSet;

use crate::constraints::{AllDifferent, Among, AtLeast, Constraint, Gcc, NotEquals};
use crate::learning::Loss;
use crate::neural::Batch;

use super::utils::{blend_with_current, gumbel_softmax};
use crate::neural::consformer::ConsFormerBatch;

/// The differentiable penalty ConsFormer uses for a constraint. Constraints with the same penalty
/// and the same scope size are scored together, as one tensor operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Penalty {
    /// "No two variables share a value": penalizes any pair of variables in the scope putting
    /// nonzero probability on the same value. Used for `NotEquals`.
    Pairwise,
    /// Permutation constraints (e.g., all-diff with exactly the same number of domain values as
    /// variables, such as every Sudoku row/column/box): every value must receive a total
    /// probability of one across the scope.
    Permutation,
}

impl Penalty {
    /// The penalty for `constraint` given the number of values the network predicts, or `None` if
    /// ConsFormer has no relaxation for this type of constraint.
    fn of(constraint: &dyn Constraint, domain_size: usize) -> Option<Self> {
        let any = constraint.as_any();
        if any.is::<NotEquals>() {
            Some(Self::Pairwise)
        } else if any.is::<AllDifferent>() {
            // When the scope covers the domain every value must appear (e.g. Sudoku); with a
            // smaller scope only "no duplicates" is meaningful.
            if constraint.scope().len() == domain_size {
                Some(Self::Permutation)
            } else {
                Some(Self::Pairwise)
            }
        } else {
            None
        }
    }

    /// The penalties, summed over instances, of constraints with `probs` the probabilities of
    /// their scopes, of shape `(instances, scope_len, domain_size)`.
    fn batched<B: Backend>(self, probs: Tensor<B, 3>) -> Tensor<B, 1> {
        match self {
            Self::Pairwise => {
                let collisions = probs.clone().matmul(probs.transpose());
                collisions.triu(1).sum().reshape([1])
            }
            Self::Permutation => {
                let [instances, _, domain_size] = probs.dims();
                // Per instance, how much probability mass each value received across the scope.
                let coverage: Tensor<B, 2> = probs.sum_dim(1).reshape([instances, domain_size]);
                let diff = coverage.sub_scalar(1.0);
                (diff.clone() * diff).mean().reshape([1])
            }
        }
    }
}

/// One bound $lb \le c \le ub$ of a counting constraint (see the module documentation): the
/// values counted, as a 0/1 mask over the network's values, and the bounds.
#[derive(Clone, Debug, PartialEq)]
struct CountBound {
    /// `mask[v]` is 1 if the value `v` is counted, 0 otherwise; one entry per network value.
    mask: Vec<f32>,
    /// The least count.
    lb: f32,
    /// The largest count.
    ub: f32,
}

impl CountBound {
    /// The bound $lb \le c \le ub$ on the number of variables taking a value of `values`, for a
    /// network that predicts `domain_size` values.
    fn new(values: &FxHashSet<isize>, lb: usize, ub: usize, domain_size: usize) -> Self {
        let mut mask = vec![0.0; domain_size];
        for &value in values {
            if let Ok(index) = usize::try_from(value)
                && index < domain_size
            {
                mask[index] = 1.0;
            }
        }
        Self {
            mask,
            lb: lb as f32,
            ub: ub as f32,
        }
    }

    /// The bounds of `constraint`, a counting constraint, or `None` for another one.
    fn of(constraint: &dyn Constraint, domain_size: usize) -> Option<Vec<Self>> {
        let any = constraint.as_any();
        let arity = constraint.scope().len();
        if let Some(among) = any.downcast_ref::<Among>() {
            let (lb, ub) = among.bounds();
            Some(vec![Self::new(among.values(), lb, ub, domain_size)])
        } else if let Some(at_least) = any.downcast_ref::<AtLeast>() {
            let lb = at_least.lower_bound();
            Some(vec![Self::new(at_least.values(), lb, arity, domain_size)])
        } else {
            any.downcast_ref::<Gcc>().map(|gcc| {
                gcc.bounds()
                    .iter()
                    .map(|&(value, lo, hi)| {
                        let values = std::iter::once(value).collect();
                        Self::new(&values, lo, hi, domain_size)
                    })
                    .collect()
            })
        }
    }
}

/// The counting bounds of a batch whose scopes have the same size, gathered so that they are
/// scored by one tensor operation.
#[derive(Default)]
struct CountGroup {
    /// The variables of each bound's scope, as indices into the flattened probabilities.
    indices: Vec<i64>,
    /// The masks of the bounds, one after the other.
    masks: Vec<f32>,
    /// The least count of each bound.
    lbs: Vec<f32>,
    /// The largest count of each bound.
    ubs: Vec<f32>,
}

impl CountGroup {
    /// Adds `bound`, over the variables `scope`.
    fn push(&mut self, scope: &[i64], bound: CountBound) {
        self.indices.extend_from_slice(scope);
        self.masks.extend(bound.mask);
        self.lbs.push(bound.lb);
        self.ubs.push(bound.ub);
    }

    /// The sum of the penalties of the bounds, with `flat_probs` the probabilities of the
    /// variables of the batch, of shape `(variables, domain_size)`.
    fn penalty<B: Backend>(self, flat_probs: Tensor<B, 2>, scope_len: usize) -> Tensor<B, 1> {
        let [_, domain_size] = flat_probs.dims();
        let device = flat_probs.device();
        let bounds = self.lbs.len();
        let idx = Tensor::<B, 1, Int>::from_data(self.indices.as_slice(), &device);
        let probs: Tensor<B, 3> =
            flat_probs
                .select(0, idx)
                .reshape([bounds, scope_len, domain_size]);
        let masks: Tensor<B, 3> = Tensor::<B, 1>::from_data(self.masks.as_slice(), &device)
            .reshape([bounds, 1, domain_size]);
        // c: the expected number of variables of each scope that take a counted value.
        let counts: Tensor<B, 1> = (probs * masks).sum_dim(2).sum_dim(1).reshape([bounds]);
        let lbs = Tensor::<B, 1>::from_data(self.lbs.as_slice(), &device);
        let ubs = Tensor::<B, 1>::from_data(self.ubs.as_slice(), &device);
        let violation = relu(lbs - counts.clone()) + relu(counts - ubs);
        (violation.clone() * violation).sum().reshape([1])
    }
}

/// The original ConsFormer loss: the penalties of the constraints, see the module documentation.
pub struct ConsFormerLoss;

impl<B: Backend> Loss<B, ConsFormerBatch<B>> for ConsFormerLoss {
    /// # Panics
    ///
    /// If a problem has a constraint other than `NotEquals`, `AllDifferent`, `Among`, `AtLeast`
    /// and `Gcc`.
    fn loss(&self, logits: Tensor<B, 3>, batch: &ConsFormerBatch<B>) -> Tensor<B, 1> {
        let probs = gumbel_softmax(logits, 1.0);
        let probs = blend_with_current(probs, batch.assignments.clone(), batch.var_masks.clone());
        let problems = batch.problems();
        let batch_size = problems.len();
        let [_, number_vars, domain_size] = probs.dims();
        let device = probs.device();

        // Flatten (batch, vars, domain) -> (batch*vars, domain) so a single "global" variable
        // index (sample_offset + local_index) can gather any variable of any sample in one op.
        let flat_probs = probs.reshape([batch_size * number_vars, domain_size]);

        // Group the scopes of all the constraints of the batch by penalty and scope size, so that
        // each group is one tensor op instead of one op-chain per constraint. A `BTreeMap` fixes
        // the order the groups are summed in, so that the loss does not depend on a hash seed.
        let mut groups: BTreeMap<(Penalty, usize), Vec<i64>> = BTreeMap::new();
        let mut count_groups: BTreeMap<usize, CountGroup> = BTreeMap::new();
        for (i, problem) in problems.iter().enumerate() {
            let sample_offset = (i * number_vars) as i64;
            for constraint in problem.iter_constraints() {
                let c = &*problem[constraint];
                let scope: Vec<i64> = c
                    .scope()
                    .iter()
                    .copied()
                    .map(|v| sample_offset + v.0 as i64)
                    .collect();
                if let Some(penalty) = Penalty::of(c, domain_size) {
                    groups
                        .entry((penalty, scope.len()))
                        .or_default()
                        .extend(scope);
                } else if let Some(bounds) = CountBound::of(c, domain_size) {
                    let group = count_groups.entry(scope.len()).or_default();
                    for bound in bounds {
                        group.push(&scope, bound);
                    }
                } else {
                    panic!(
                        "ConsFormer's loss has no penalty for constraint type `{}`: it supports \
                         `NotEquals`, `AllDifferent`, `Among`, `AtLeast` and `Gcc` (see \
                         `Penalty` and `CountBound` in src/learning/consformer/loss.rs)",
                        c.name()
                    );
                }
            }
        }

        let mut total = Tensor::<B, 1>::zeros([1], &device);
        for ((penalty, scope_len), flat_indices) in groups {
            let instances = flat_indices.len() / scope_len;
            let idx = Tensor::<B, 1, Int>::from_data(flat_indices.as_slice(), &device);
            let scopes: Tensor<B, 3> =
                flat_probs
                    .clone()
                    .select(0, idx)
                    .reshape([instances, scope_len, domain_size]);
            total = total + penalty.batched(scopes);
        }
        for (scope_len, group) in count_groups {
            total = total + group.penalty(flat_probs.clone(), scope_len);
        }

        total.div_scalar(batch_size as f32)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use burn::backend::Autodiff;
    use burn::backend::ndarray::{NdArray, NdArrayDevice};
    use burn::data::dataloader::batcher::Batcher;
    use burn::data::dataset::Dataset;
    use burn::tensor::Distribution;

    use crate::constraints::{all_different, among, at_least, gcc, not_equals, sum};
    use crate::modelling::Problem;

    use super::*;
    use crate::neural::consformer::{ConsFormerBatcher, ConsFormerDataset};

    type Plain = NdArray;
    type Ad = Autodiff<NdArray>;

    fn scalar(t: Tensor<Plain, 1>) -> f32 {
        t.into_data().to_vec::<f32>().unwrap()[0]
    }

    /// One instance of `rows` variables, given row by row.
    fn instance(rows: &[&[f32]]) -> Tensor<Plain, 3> {
        let flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        Tensor::<Plain, 1>::from_data(flat.as_slice(), &NdArrayDevice::default()).reshape([
            1,
            rows.len(),
            rows[0].len(),
        ])
    }

    #[test]
    fn pairwise_penalty_counts_the_probability_of_sharing_a_value() {
        let same = instance(&[&[1.0, 0.0, 0.0], &[1.0, 0.0, 0.0]]);
        assert!((scalar(Penalty::Pairwise.batched(same)) - 1.0).abs() < 1e-6);

        let different = instance(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]]);
        assert!(scalar(Penalty::Pairwise.batched(different)).abs() < 1e-6);

        // 0.5 * 0.5 + 0.5 * 0.5 on the two values both variables may take.
        let uncertain = instance(&[&[0.5, 0.5, 0.0], &[0.5, 0.5, 0.0]]);
        assert!((scalar(Penalty::Pairwise.batched(uncertain)) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn permutation_penalty_is_zero_exactly_when_every_value_is_covered_once() {
        let permutation = instance(&[&[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0], &[1.0, 0.0, 0.0]]);
        assert!(scalar(Penalty::Permutation.batched(permutation)).abs() < 1e-6);

        // Coverage (3, 0, 0): squared errors 4 + 1 + 1, averaged over the 3 values.
        let repeated = instance(&[&[1.0, 0.0, 0.0], &[1.0, 0.0, 0.0], &[1.0, 0.0, 0.0]]);
        assert!((scalar(Penalty::Permutation.batched(repeated)) - 2.0).abs() < 1e-6);
    }

    /// The penalty of one counting bound over the variables of `instance`.
    fn count_penalty(instance: Tensor<Plain, 3>, values: &[isize], lb: usize, ub: usize) -> f32 {
        let [_, scope_len, domain_size] = instance.dims();
        let values: FxHashSet<isize> = values.iter().copied().collect();
        let mut group = CountGroup::default();
        group.push(
            &(0..scope_len as i64).collect::<Vec<_>>(),
            CountBound::new(&values, lb, ub, domain_size),
        );
        scalar(group.penalty(instance.reshape([scope_len, domain_size]), scope_len))
    }

    #[test]
    fn a_count_penalty_is_the_square_of_the_distance_to_the_bounds() {
        // Values 1 and 2 are counted, between 2 and 2 times.
        let one_in = instance(&[&[0.0, 1.0, 0.0], &[1.0, 0.0, 0.0], &[1.0, 0.0, 0.0]]);
        let two_in = instance(&[&[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0], &[1.0, 0.0, 0.0]]);
        let three_in = instance(&[&[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0], &[0.0, 1.0, 0.0]]);
        assert!((count_penalty(one_in.clone(), &[1, 2], 2, 2) - 1.0).abs() < 1e-6);
        assert!(count_penalty(two_in, &[1, 2], 2, 2).abs() < 1e-6);
        assert!((count_penalty(three_in, &[1, 2], 2, 2) - 1.0).abs() < 1e-6);
        // Two missing below the lower bound: 2^2.
        assert!((count_penalty(one_in, &[1, 2], 3, 3) - 4.0).abs() < 1e-6);
    }

    #[test]
    fn a_count_penalty_reads_the_expected_count() {
        // Two variables with half their probability on value 1: one variable in expectation.
        let halves = instance(&[&[0.5, 0.5], &[0.5, 0.5]]);
        assert!(count_penalty(halves.clone(), &[1], 1, 2).abs() < 1e-6);
        // With a lower bound of 2, the expected count 1 is short by 1.
        assert!((count_penalty(halves, &[1], 2, 2) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_value_the_network_cannot_predict_counts_for_nothing() {
        let ones = instance(&[&[0.0, 1.0], &[0.0, 1.0]]);
        // Value 5 has no output: only value 1 counts, twice.
        assert!(count_penalty(ones.clone(), &[1, 5, -3], 2, 2).abs() < 1e-6);
        assert!((count_penalty(ones, &[5], 1, 2) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn the_counting_constraints_give_their_bounds() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(4, vec![0, 1, 2]);
        among(&mut problem, vars.clone(), vec![1, 2], 1, 3);
        at_least(&mut problem, vars.clone(), vec![2], 2);
        gcc(&mut problem, vars.clone(), vec![(0, 1, 2), (2, 0, 1)]);
        let bounds: Vec<Vec<CountBound>> = problem
            .iter_constraints()
            .map(|c| CountBound::of(&*problem[c], 3).expect("a counting constraint"))
            .collect();
        let bound = |mask: [f32; 3], lb: f32, ub: f32| CountBound {
            mask: mask.to_vec(),
            lb,
            ub,
        };
        assert_eq!(bounds[0], vec![bound([0.0, 1.0, 1.0], 1.0, 3.0)]);
        // AtLeast: the upper bound is the scope, which the count never exceeds.
        assert_eq!(bounds[1], vec![bound([0.0, 0.0, 1.0], 2.0, 4.0)]);
        // Gcc: one bound per bounded value.
        assert_eq!(
            bounds[2],
            vec![
                bound([1.0, 0.0, 0.0], 1.0, 2.0),
                bound([0.0, 0.0, 1.0], 0.0, 1.0)
            ]
        );
        assert_eq!(
            Penalty::of(&*problem[problem.iter_constraints().next().unwrap()], 3),
            None
        );
    }

    /// A small rostering problem: 3 nurses on 2 days, values 0 (off) and 1, 2 (shifts). Each
    /// nurse works exactly one day (Among), each day has at least one nurse on shift 1 (AtLeast),
    /// and each nurse takes shift 2 at most once (Gcc).
    fn rostering_problem() -> Arc<Problem> {
        let mut problem = Problem::default();
        let vars = problem.add_variables(6, vec![0, 1, 2]);
        for nurse in 0..3 {
            let days = vec![vars[2 * nurse], vars[2 * nurse + 1]];
            among(&mut problem, days.clone(), vec![1, 2], 1, 1);
            gcc(&mut problem, days, vec![(2, 0, 1)]);
        }
        for day in 0..2 {
            let nurses = (0..3).map(|nurse| vars[2 * nurse + day]).collect();
            at_least(&mut problem, nurses, vec![1], 1);
        }
        Arc::new(problem)
    }

    #[test]
    fn the_loss_of_a_satisfied_counting_problem_is_zero() {
        let device = NdArrayDevice::default();
        let batch = batch_of::<Plain>(vec![rostering_problem()], &device);
        // Nurse 0 works day 0 on shift 1, nurse 1 day 1 on shift 1, nurse 2 day 0 on shift 2:
        // very large logits make the probabilities one-hot through the Gumbel noise.
        let assignment = [1, 0, 0, 1, 2, 0];
        let mut flat = vec![-1.0e4f32; 6 * 3];
        for (variable, &value) in assignment.iter().enumerate() {
            flat[variable * 3 + value] = 1.0e4;
        }
        let logits = Tensor::<Plain, 1>::from_data(flat.as_slice(), &device).reshape([1, 6, 3]);
        assert!(scalar(ConsFormerLoss.loss(logits, &batch)).abs() < 1e-4);
    }

    #[test]
    fn a_coverage_deficit_raises_the_logits_of_the_shift() {
        // Three variables lean to value 0 (off) while at least two must take value 1: the
        // gradient of the penalty lowers the logits of 0 and raises those of 1 for every variable,
        // so gradient descent moves towards the counted value. The penalty is taken on the plain
        // softmax, without the Gumbel noise of the full loss, so that the test is deterministic.
        let device = NdArrayDevice::default();
        let logits: Tensor<Ad, 2> = Tensor::<Ad, 1>::from_data(
            [3.0f32, 0.0, 0.0, 3.0, 0.0, 0.0, 3.0, 0.0, 0.0].as_slice(),
            &device,
        )
        .reshape([3, 3])
        .require_grad();
        let probs = burn::tensor::activation::softmax(logits.clone(), 1);
        let values: FxHashSet<isize> = std::iter::once(1).collect();
        let mut group = CountGroup::default();
        group.push(&[0, 1, 2], CountBound::new(&values, 2, 3, 3));
        let penalty = group.penalty(probs, 3);
        let grads = penalty.backward();
        let grad: Vec<f32> = logits.grad(&grads).unwrap().into_data().to_vec().unwrap();
        for variable in 0..3 {
            assert!(grad[variable * 3] > 0.0, "variable {variable}: {grad:?}");
            assert!(
                grad[variable * 3 + 1] < 0.0,
                "variable {variable}: {grad:?}"
            );
        }
    }

    #[test]
    fn the_penalty_depends_on_the_constraint_and_on_the_scope_size() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(4, vec![0, 1, 2]);
        not_equals(&mut problem, vars[0], vars[1]);
        all_different(&mut problem, vars[..3].to_vec());
        all_different(&mut problem, vars.clone());
        sum(&mut problem, vars.clone(), 3);

        let penalties: Vec<Option<Penalty>> = problem
            .iter_constraints()
            .map(|c| Penalty::of(&*problem[c], 3))
            .collect();
        assert_eq!(
            penalties,
            [
                Some(Penalty::Pairwise),
                Some(Penalty::Permutation),
                Some(Penalty::Pairwise),
                None
            ]
        );
    }

    fn batch_of<B: Backend>(problems: Vec<Arc<Problem>>, device: &B::Device) -> ConsFormerBatch<B> {
        let dataset = ConsFormerDataset::<B>::new(problems, device);
        let samples: Vec<_> = (0..dataset.len())
            .map(|i| dataset.get(i).unwrap())
            .collect();
        ConsFormerBatcher {
            mask_fraction: 1.0,
            destroy: None,
        }
        .batch(samples, device)
    }

    fn colouring_problem() -> Arc<Problem> {
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, vec![0, 1, 2]);
        not_equals(&mut problem, vars[0], vars[1]);
        not_equals(&mut problem, vars[1], vars[2]);
        all_different(&mut problem, vars);
        Arc::new(problem)
    }

    #[test]
    fn the_loss_is_finite_and_reaches_the_logits() {
        let device = NdArrayDevice::default();
        let batch = batch_of::<Ad>(vec![colouring_problem(), colouring_problem()], &device);
        let logits: Tensor<Ad, 3> =
            Tensor::random([2, 3, 3], Distribution::Uniform(-1.0, 1.0), &device).require_grad();

        let loss = ConsFormerLoss.loss(logits.clone(), &batch);
        let value = loss.clone().into_data().to_vec::<f32>().unwrap()[0];
        assert!(value.is_finite() && value > 0.0, "loss = {value}");

        let grads = loss.backward();
        let grad: Vec<f32> = logits
            .grad(&grads)
            .expect("logits should have a gradient")
            .into_data()
            .to_vec()
            .unwrap();
        assert!(grad.iter().all(|g| g.is_finite()));
        assert!(grad.iter().any(|&g| g != 0.0));
    }

    #[test]
    #[should_panic(expected = "no penalty for constraint type")]
    fn a_constraint_without_a_penalty_is_refused() {
        let device = NdArrayDevice::default();
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, vec![0, 1, 2]);
        sum(&mut problem, vars, 3);
        let batch = batch_of::<Plain>(vec![Arc::new(problem)], &device);
        let logits: Tensor<Plain, 3> = Tensor::zeros([1, 3, 3], &device);
        ConsFormerLoss.loss(logits, &batch);
    }
}
