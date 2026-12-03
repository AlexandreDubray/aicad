//! Loopy belief propagation over compiled MDDs: refines the per-variable distributions of a
//! network with what the constraints say about them.
//!
//! A network gives every variable $x$ a distribution $q_x$ over its domain (`probs`, the softmax
//! of its scores). Sampling each variable from $q_x$ alone ignores the constraints, and the values
//! picked together often violate them. This module computes, for every variable, an approximation
//! of the distribution of its value *given that the constraints hold*, starting from $q_x$.
//! Some variables can be `decided`: they are hard evidence (for instance the part of a board that
//! a destroy/repair step does not resample) and the other variables are refined around them.
//!
//! The scheme is the CP-BP framework \[1\], on a factor graph whose factors are the MDDs of the
//! constraints. Using a network's distribution as a permanent unary factor follows GeAI-BLAnC \[2\],
//! where it is the `oracle` constraint.
//!
//! # How it works
//!
//! ## Messages
//!
//! Let $c$ be a constraint, compiled to an MDD, with scope $S_c$. Two kinds of messages circulate,
//! both distributions over the domain of a variable (normalised, which the proportionality signs
//! below leave implicit):
//!
//! - $\mu_{x \to c}$, from a variable to a constraint containing it in its scope: what the rest of
//!   the problem believes about $x$. It labels the edges of the layer of $x$ in the MDD of $c$: an
//!   edge with value $v$ gets the weight $\mu_{x \to c}(v)$.
//! - $\mu_{c \to x}$, from a constraint to a variable of its scope: what $c$ alone says about
//!   $x$, given what the other variables of its scope say.
//!
//! ## The message of a constraint, and how it is computed
//!
//! The message of $c$ to $x$ is a weighted count of the solutions of $c$ that give $x$ the value
//! $v$, each solution being weighted by the messages of the *other* variables (Eq. 2 \[1\]):
//!
//! $$\mu_{c \to x}(v) \propto \sum_{\tau \models c,\ \tau(x) = v} \ \prod_{y \in S_c \setminus
//! x} \mu_{y \to c}(\tau(y)).$$
//!
//! The outer sum is over all models of the constraint assigning $v$ to $x$. This corresponds
//! exactly to the paths of an MDD following the edges labelled with $v$ at the layer of $x$.
//! The inner product multiplies the messages of all the variables in the constraint's scope,
//! except $x$. Since the messages from the variables to the constraints are used to weight the
//! edges of the MDD, this corresponds to considering all the paths passing through edges labelled
//! $v$ and summing their weight, excluding $x$'s contribution. This is exactly how the
//! [WMC](crate::mdd::wmc) is computed, see its documentation for the notations.
//!
//! Let us consider the message $\mu_{c \to x}(v)$, with $E_{x,v}$ the set of edges labelled with
//! $v$ in the layer of $x$. Let $\alpha(u)$ be the sum of the weights of the paths from the root
//! to a node $u$ and $\beta(u)$ the sum of those from $u$ to the sink, with the current labels.
//! Then, before normalisation,
//!
//! $$\mu_{c \to x}(v) = \sum_{e \in E_{x,v}} \alpha(\mathrm{from}(e))\beta(\mathrm{to}(e)).$$
//!
//! $x$'s contribution is excluded without any extra work: $\alpha$ only covers the layers above
//! the layer of $x$ and $\beta$ only the layers below it, so the labels of that layer never enter.
//! For the same reason this is the gradient of the WMC with respect to the labels of the layer
//! of $x$, and a single forward and a single backward pass give the messages to *all* the
//! variables of the scope (`Workspace::local_beliefs`, which normalises the gradient of
//! [`log_wmc_and_gradient`](crate::mdd::wmc::log_wmc_and_gradient)).
//!
//! The message is a likelihood. If the variables of the scope are independent with the
//! distributions $\mu_{y \to c}$, then $\mu_{c \to x}(v) \propto \Pr[c \text{ holds} \mid x = v]$:
//! how much of the remaining scope can still complete a solution if $x = v$. It is only the
//! evidence brought by $c$, the label $\mu_{x \to c}(v)$ (what the variable already believes
//! about itself) being left out of it. Where the support propagation of classical CP only keeps
//! whether this is positive, BP keeps how large it is.
//!
//! ## One round
//!
//! The edges of every MDD start labelled with the priors, $\mu_{x \to c} = q_x$. A round has
//! three steps:
//!
//! 1. **Compute the messages from the constraints to the variables.** Each MDD runs its
//!    forward and backward passes with its current labels and reads $\mu_{c \to x}$ for every
//!    variable of its scope (`Workspace::local_beliefs`).
//! 2. **Update the marginals.** A variable multiplies its prior by the messages of all the
//!    constraints that contain it, in log-space:
//!    $$m_x(v) \propto q_x(v) \prod_{c \ni x} \mu_{c \to x}(v).$$
//!    The prior is the evidence from outside the factor graph and the messages are the evidence
//!    of the constraints, each of which is counted once.
//! 3. **Relabel the edges of the MDDs.** The variable tells each of its constraints what the
//!    others think, with that constraint's own message divided back out (Eq. 1, the *cavity*
//!    message, \[1\]):
//!    $$\mu_{x \to c}(v) \propto \frac{m_x(v)}{\mu_{c \to x}(v)} = q_x(v) \prod_{c^\prime \neq
//!    c} \mu_{c^\prime \to x}(v).$$
//!    The product is over the other constraints $c^\prime \neq c$ that contain $x$. Without the
//!    division, $c$ would receive its own opinion back as new evidence and count it twice. The new
//!    messages label the layer of $x$ in the MDD of $c$ for the next round. How the division is
//!    computed is detailed in *The cavity message* below.
//!
//! After the rounds (see [`BpRounds`]) the marginals $m_x$ are returned. With no round they are
//! the priors.
//!
//! ## The cavity message
//!
//! Step 3 is computed in log space, from what step 2 adds up rather than from the marginal.
//!
//! 1. Step 2 computes, for each value $v$ of $x$, the logarithm of the marginal before
//!    normalisation (a zero counting as `LOG_ZERO`, see *Numerics*):
//!    $$\ell_x(v) = \ln q_x(v) + \sum_{c \ni x} \ln \mu_{c \to x}(v).$$
//! 2. The marginal is its softmax: $m_x(v) = e^{\ell_x(v) - L} / Z$, with $L = \max_v \ell_x(v)$
//!    and $Z = \sum_v e^{\ell_x(v) - L}$.
//! 3. So $\ln m_x(v) - \ln \mu_{c \to x}(v) = \ell_x(v) - \ln \mu_{c \to x}(v) - L - \ln Z$. The
//!    last two terms do not depend on $v$ and disappear when the message is normalised:
//!    $$\mu_{x \to c}(v) \propto e^{d_c(v)}, \qquad d_c(v) = \ell_x(v) - \ln \mu_{c \to x}(v)
//!    = \ln q_x(v) + \sum_{c^\prime \ni x,\ c^\prime \neq c} \ln \mu_{c^\prime \to x}(v),$$
//!    the product of the prior and of the messages of the other constraints, as in step 3.
//! 4. The largest exponent $D_c = \max_v d_c(v)$ is subtracted before exponentiating,
//!    $\mu_{x \to c}(v) \propto e^{d_c(v) - D_c}$: the largest term is $1$, so the sum to normalise
//!    by is at least $1$ and finite.
//!
//! Taking the logarithm of the normalised marginal instead, as earlier versions did, gives the
//! same message up to rounding as long as no $m_x(v)$ underflows, and fails when the constraints
//! leave $x$ no value they all accept. Then each value has a zero message from some constraint,
//! the marginal concentrates on one of them, $a$, with $m_x(a) \approx 1$, and the cavity message
//! to the constraint $c$ that rules $a$ out divides it by $\mu_{c \to x}(a) = 0$: $e^{0 -
//! \text{LOG\_ZERO}} = e^{745}$ overflows to infinity, and normalising gives `NaN`. On graph
//! colouring with few freed variables this happens, for instance, when the decided neighbours of
//! a variable take all the colours. $d_c$ is a plain sum of logarithms and has neither problem.
//!
//! ## When to stop
//!
//! [`BpRounds`] gives the most rounds to run, and a `tolerance`. After each round, the change of a
//! variable's marginal is the total variation distance between its marginals after and before the
//! round,
//!
//! $$\delta_x = \frac{1}{2} \sum_v \left| m^{(k)}_x(v) - m^{(k-1)}_x(v) \right|,$$
//!
//! with $m^{(0)}_x$ the prior, and belief propagation stops as soon as every $\delta_x$ is below
//! the tolerance: the messages have (nearly) reached a fixed point, and further rounds would change
//! the marginals by less than that. On a factor graph with loops there may be no fixed point, the
//! marginals oscillating from round to round, which is what the most rounds bound. A tolerance of
//! zero never stops early: exactly the most rounds are run, as with a plain number of rounds.
//!
//! ## Decided variables
//!
//! A `decided` variable has the one-hot prior $\mathbb{1}[v = a_x]$ at the value $a_x$ of
//! `assignment`. It is never updated and always sends that one-hot message, so in every MDD the
//! paths that give it another value have weight zero: the evidence restricts what the other
//! variables of the constraint can say.
//!
//! An MDD whose variables are all decided takes no part in the rounds. Its messages go to the
//! variables of its scope, which are all decided; step 2 leaves the marginal of a decided variable
//! at its one-hot prior, and step 3 makes it send that prior whatever the MDDs say. Nothing such an
//! MDD computes is ever read, so leaving it out changes no number. In a step of the local search
//! only the freed variables are not decided, and only the constraints that touch one of them take
//! part: on graph colouring with 30% of the variables freed, about half of the constraints.
//!
//! An MDD with a single free variable $x$ sends it the same message at every round, so it is
//! computed in the first round only. Step by step:
//!
//! 1. Its message to $x$ is the gradient of its weighted count with respect to the labels of the
//!    layer of $x$, normalised (*The message of a constraint*): $\mu_{c \to x}(v) \propto
//!    \sum_{e \in E_{x,v}} \alpha(\mathrm{from}(e)) \beta(\mathrm{to}(e))$.
//! 2. $\alpha$ is made of the labels of the layers above that of $x$, and $\beta$ of those below:
//!    the labels of $x$ itself do not enter.
//! 3. The other layers belong to decided variables, whose labels are their one-hot priors, the
//!    same at every round.
//!
//! So the message does not change from one round to the next, and neither do the messages to
//! the MDD, which only served to compute it. With the scaling of the passes, computing it again
//! would only change its rounding. On graph colouring with 30% of the variables freed, about four
//! constraints in five that take part have a single free variable.
//!
//! # Design notes
//!
//! - **The prior is permanent.** Pesant's baseline resets every marginal to uniform at each round,
//!   which is the same as having no prior. We reset to the prior instead, as a unary factor that
//!   sends the same message every round. Without it, the network's distribution would wash out
//!   after a couple of rounds and BP would reduce to counting.
//! - **No domain filtering.** The CP-BP framework interleaves BP with constraint propagation,
//!   which removes the values that cannot be part of a solution. Here nothing is removed and
//!   nothing is propagated between rounds: a value that a constraint rules out gets a zero
//!   message and its marginal becomes zero, but it stays in the domain. The only hard evidence is
//!   the `decided` variables.
//! - **Every constraint counts equally**, as in the paper: there is no weight per MDD, nor on the
//!   prior.
//! - **Exact for one constraint, approximate for several.** With a single constraint, one round
//!   gives the marginal $\Pr[x = v \mid c]$ under the priors. With several, the product in step 2
//!   treats the constraints as independent evidence, which they are not when their scopes
//!   overlap, hence an approximation. By default there is no convergence check: a handful of
//!   rounds is meant to run inside the search, and Pesant observes that a few rounds capture most
//!   of the benefit, the distance to the true marginals sometimes growing again with more. A
//!   tolerance stops earlier when the marginals have settled; it does not make them more exact,
//!   since a fixed point of loopy BP is still an approximation.
//! - **No damping.** Messages are not blended with those of the round before. Pesant (\[1\],
//!   Section 6.4) tried damping exponents on the product of messages and found no consistent
//!   benefit, so the usual message passing equations are kept.
//! - **Numerics.** Products are accumulated as sums of logarithms, with `safe_ln` mapping a zero
//!   to a very small number. A constraint with no solution of positive weight under the current
//!   labels has no evidence to give and sends a uniform message (`normalize_or_uniform`).
//! - **Indexing.** The messages of an MDD are indexed by its layers, not by the global index of
//!   the variable: a variable owns a different layer in each of its constraints. A layer of an
//!   MDD is a *slot* of the `Workspace`, which records the slots of each variable.
//! - **Memory.** A call allocates only what it returns. The messages, beliefs, priors and
//!   marginals are flat vectors cut into one distribution per slot or per variable, in a
//!   `Workspace` that belongs to the thread and is reused from one call to the next, and the
//!   passes over the MDDs walk their compressed sparse rows (see [`crate::mdd::Mdd`]) with buffers
//!   of their own. Belief propagation runs once per row and per step of the local search, so
//!   allocating its vectors at each call used to cost as much as the passes themselves.
//!
//! # Example
//!
//! Take $x \ne y$ over $\lbrace 0, 1 \rbrace$ with $q_x = q_y = (0.9, 0.1)$. The MDD has two
//! paths, $x = 0, y = 1$ and $x = 1, y = 0$, and all the edges are labelled with the priors.
//!
//! - **Messages.** Reading the edges of $x$'s layer, $\alpha$ is 1 at the root and $\beta$ is the
//!   label of the $y$ edge below, so $\mu_{c \to x} \propto (q_y(1), q_y(0)) = (0.1, 0.9)$, and
//!   the same for $y$. The constraint pushes each variable away from the value that both favour.
//! - **Marginals.** $m_x \propto (0.9 \cdot 0.1, 0.1 \cdot 0.9) = (0.09, 0.09)$, that is
//!   $(0.5, 0.5)$, and the same for $y$.
//! - **Relabelling.** $m_x / \mu_{c \to x} = (0.5 / 0.1, 0.5 / 0.9) \propto (0.9, 0.1) = q_x$: with
//!   one constraint, the cavity message is the prior, so further rounds change nothing.
//!
//! The test `single_not_equals_mdd_with_symmetric_conflicting_prior_becomes_uniform_after_one_iteration`
//! checks these marginals.
//!
//! # References
//!
//! \[1\] "From Support Propagation to Belief Propagation in Constraint Programming" - G. Pesant,
//! JAIR 2019
//!
//! \[2\] "Constrained Sequential Inference in Machine Learning using Constraint Programming" - V.
//! Manibod et al., IJCAI 2025

#![deny(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]

use std::cell::RefCell;

use crate::mdd::wmc::Passes;
use crate::mdd::{CompiledConstraint, Mdd};
use crate::modelling::ValueIndex;

/// Stand-in for `ln(0)`: about the smallest log of a positive `f64`, so sums of logs stay finite.
const LOG_ZERO: f64 = -745.0;

/// How many rounds belief propagation runs: at most `max`, and fewer once the marginals have
/// settled to within `tolerance` (see the module documentation, *When to stop*).
///
/// A plain number of rounds converts into one with no tolerance, which runs exactly that many:
///
/// ```
/// use aicad::bp::BpRounds;
/// assert_eq!(BpRounds::from(5), BpRounds::fixed(5));
/// assert_eq!(BpRounds::until_converged(20, 1e-3).max, 20);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BpRounds {
    /// The most rounds to run.
    pub max: usize,
    /// Stops after a round in which no marginal moved by this much or more, in total variation
    /// distance. Zero never stops early.
    pub tolerance: f64,
}

impl BpRounds {
    /// Exactly `rounds` rounds.
    pub fn fixed(rounds: usize) -> Self {
        Self {
            max: rounds,
            tolerance: 0.0,
        }
    }

    /// Rounds until no marginal moves by `tolerance` or more in a round, and at most `max`.
    ///
    /// # Panics
    ///
    /// If `tolerance` is negative or not finite.
    pub fn until_converged(max: usize, tolerance: f64) -> Self {
        assert!(
            tolerance.is_finite() && tolerance >= 0.0,
            "the tolerance of belief propagation must be finite and non-negative, got {tolerance}"
        );
        Self { max, tolerance }
    }
}

impl From<usize> for BpRounds {
    fn from(rounds: usize) -> Self {
        Self::fixed(rounds)
    }
}

/// Summary of how many rounds a series of belief propagation calls ran: their number, mean,
/// standard deviation, smallest and largest. Filled with [`record`](Self::record), combined with
/// [`merge`](Self::merge). With a tolerance (see [`BpRounds`]) it shows how soon the marginals
/// settle; without, every call runs the most rounds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RoundsStats {
    /// Number of calls recorded.
    count: u64,
    /// Sum of their rounds.
    sum: f64,
    /// Sum of the squares of their rounds.
    sum_squares: f64,
    /// Fewest rounds of a call, meaningful once `count > 0`.
    min: usize,
    /// Most rounds of a call, meaningful once `count > 0`.
    max: usize,
}

impl RoundsStats {
    /// Records one call that ran `rounds` rounds.
    pub fn record(&mut self, rounds: usize) {
        self.min = if self.count == 0 {
            rounds
        } else {
            self.min.min(rounds)
        };
        self.max = if self.count == 0 {
            rounds
        } else {
            self.max.max(rounds)
        };
        self.count += 1;
        self.sum += rounds as f64;
        self.sum_squares += (rounds as f64) * (rounds as f64);
    }

    /// Adds the calls recorded in `other`.
    pub fn merge(&mut self, other: &RoundsStats) {
        if other.count == 0 {
            return;
        }
        self.min = if self.count == 0 {
            other.min
        } else {
            self.min.min(other.min)
        };
        self.max = if self.count == 0 {
            other.max
        } else {
            self.max.max(other.max)
        };
        self.count += other.count;
        self.sum += other.sum;
        self.sum_squares += other.sum_squares;
    }

    /// Number of calls recorded.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Mean rounds per call, `None` if none was recorded.
    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / self.count as f64)
    }

    /// Standard deviation of the rounds per call (of the recorded calls, not an estimate for a
    /// larger population), `None` if none was recorded.
    pub fn std(&self) -> Option<f64> {
        self.mean().map(|mean| {
            (self.sum_squares / self.count as f64 - mean * mean)
                .max(0.0)
                .sqrt()
        })
    }

    /// Fewest rounds of a call, `None` if none was recorded.
    pub fn min(&self) -> Option<usize> {
        (self.count > 0).then_some(self.min)
    }

    /// Most rounds of a call, `None` if none was recorded.
    pub fn max(&self) -> Option<usize> {
        (self.count > 0).then_some(self.max)
    }
}

/// `ln(p)`, or `LOG_ZERO` when `p` is not positive.
fn safe_ln(p: f64) -> f64 {
    if p > 0.0 { p.ln() } else { LOG_ZERO }
}

/// Panics, with a message naming what is wrong, if the arguments of `belief_propagation` do not
/// fit together. Without it the same mistakes surface as out-of-bounds indexing deep in the
/// passes, which does not say which argument was wrong.
fn check_inputs(
    mdds: &[CompiledConstraint],
    probs: &[Vec<f64>],
    assignment: &[ValueIndex],
    decided: &[bool],
) {
    let num_vars = probs.len();
    assert_eq!(
        assignment.len(),
        num_vars,
        "belief_propagation: `assignment` has {} entries for {num_vars} variables",
        assignment.len()
    );
    assert_eq!(
        decided.len(),
        num_vars,
        "belief_propagation: `decided` has {} entries for {num_vars} variables",
        decided.len()
    );
    for (var, row) in probs.iter().enumerate() {
        assert!(
            !row.is_empty(),
            "belief_propagation: the prior of variable {var} is empty"
        );
        assert!(
            row.iter().all(|p| p.is_finite() && *p >= 0.0),
            "belief_propagation: the prior of variable {var} has a negative or non-finite \
             weight: {row:?}"
        );
        assert!(
            !decided[var] || assignment[var].0 < row.len(),
            "belief_propagation: variable {var} is decided at value {} but its prior has only {} \
             values",
            assignment[var].0,
            row.len()
        );
    }
    for (mdd_index, mdd) in mdds.iter().enumerate() {
        for layer in 0..mdd.number_decisions() {
            let var = mdd.decision_at_layer(layer).0;
            assert!(
                var < num_vars,
                "belief_propagation: MDD {mdd_index} branches on variable {var} but only \
                 {num_vars} priors were given"
            );
        }
    }
}

/// Normalises a categorical distribution in place if at least one element has a positive total
/// weight, otherwise makes it uniform.
fn normalize_or_uniform(weights: &mut [f64]) {
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        weights.fill(1.0 / weights.len() as f64);
        return;
    }
    for w in weights {
        *w /= total;
    }
}

/// Turns log-weights into a probability distribution (a stable softmax), from `log_combined` into
/// `out`, which has the same length.
fn log_combine_and_normalize(log_combined: &[f64], out: &mut [f64]) {
    let max_log = log_combined
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    for (c, &l) in out.iter_mut().zip(log_combined) {
        *c = (l - max_log).exp();
    }
    let total: f64 = out.iter().sum();
    for c in out {
        *c /= total;
    }
}

/// A one-hot distribution: all mass on `value`. Used as the permanent "message"/prior for a
/// `decided` variable.
#[cfg(test)]
fn one_hot(value: ValueIndex, domain_size: usize) -> Vec<f64> {
    let mut weights = vec![0.0; domain_size];
    weights[value.0] = 1.0;
    weights
}

/// Total variation distance between two distributions over the same values.
fn total_variation(a: &[f64], b: &[f64]) -> f64 {
    0.5 * a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>()
}

/// Ranges of a flat vector cut into consecutive pieces: piece `i` is `start[i] .. start[i + 1]`.
#[derive(Default)]
struct Pieces {
    /// The first index of each piece, and the length of the vector at the end.
    start: Vec<usize>,
}

impl Pieces {
    /// Forgets the pieces, keeping the memory.
    fn clear(&mut self) {
        self.start.clear();
        self.start.push(0);
    }

    /// Appends a piece of `len` entries.
    fn push(&mut self, len: usize) {
        let end = self.start[self.start.len() - 1] + len;
        self.start.push(end);
    }

    /// The range of piece `i`.
    fn get(&self, i: usize) -> std::ops::Range<usize> {
        self.start[i]..self.start[i + 1]
    }

    /// The total length of the pieces.
    fn len(&self) -> usize {
        self.start[self.start.len() - 1]
    }
}

/// Everything a call of belief propagation computes, in flat vectors reused from one call to the
/// next (see "Memory" in the module documentation).
///
/// A *slot* is a layer of an MDD: slot `first_slot[c] + l` is layer `l` of MDD `c`. The messages
/// to the MDDs and their local beliefs have one distribution per slot, over the domain of the
/// slot's variable (`slot_values`); the priors and the marginals have one per variable
/// (`var_values`).
#[derive(Default)]
struct Workspace {
    /// The first slot of each MDD, and the number of slots at the end.
    first_slot: Vec<usize>,
    /// The variable of each slot.
    slot_var: Vec<usize>,
    /// The MDD of each slot.
    slot_mdd: Vec<usize>,
    /// Where the distribution of each slot is in `messages` and `beliefs`.
    slot_values: Pieces,
    /// Where the distribution of each variable is in `priors`, `marginals`, `updated` and
    /// `log_marginals`.
    var_values: Pieces,
    /// How many variables of each MDD are not decided. An MDD without any is left out of the
    /// rounds, and one with a single one is computed in the first round only (see "Decided
    /// variables" in the module documentation).
    free: Vec<usize>,
    /// The slots of each variable, MDD after MDD and layer after layer: `var_slots[var_slot_start
    /// [v] .. var_slot_start[v + 1]]`.
    var_slots: Vec<usize>,
    /// See `var_slots`.
    var_slot_start: Vec<usize>,
    /// The permanent prior of each variable: its row of `probs`, or one-hot if it is decided.
    priors: Vec<f64>,
    /// The cavity message that each slot's variable sends to the slot's MDD.
    messages: Vec<f64>,
    /// The local belief of each slot's MDD about the slot's variable, at the last round.
    beliefs: Vec<f64>,
    /// The marginal of each variable.
    marginals: Vec<f64>,
    /// The marginals of the round being computed.
    updated: Vec<f64>,
    /// The logarithm of each prior (`LOG_ZERO` for a zero).
    log_priors: Vec<f64>,
    /// The logarithms of the marginals of the round being computed, before normalisation.
    log_marginals: Vec<f64>,
    /// The logarithm of each local belief of a free variable, at the last round.
    log_beliefs: Vec<f64>,
    /// The buffers of the passes over the MDDs.
    passes: Passes,
}

thread_local! {
    /// The workspace of belief propagation on this thread.
    static WORKSPACE: RefCell<Workspace> = RefCell::new(Workspace::default());
}

impl Workspace {
    /// Sets up the slots, the priors and the messages for a call (see [`belief_propagation`] for
    /// the arguments), as before the first round.
    fn prepare(
        &mut self,
        mdds: &[CompiledConstraint],
        probs: &[Vec<f64>],
        assignment: &[ValueIndex],
        decided: &[bool],
    ) {
        let num_vars = probs.len();
        self.var_values.clear();
        self.priors.clear();
        for var in 0..num_vars {
            self.var_values.push(probs[var].len());
            if decided[var] {
                let start = self.priors.len();
                self.priors.resize(start + probs[var].len(), 0.0);
                self.priors[start + assignment[var].0] = 1.0;
            } else {
                self.priors.extend_from_slice(&probs[var]);
            }
        }
        self.marginals.clear();
        self.marginals.extend_from_slice(&self.priors);
        self.updated.resize(self.priors.len(), 0.0);
        self.log_marginals.resize(self.priors.len(), 0.0);
        self.log_priors.clear();
        self.log_priors
            .extend(self.priors.iter().map(|&prior| safe_ln(prior)));

        self.first_slot.clear();
        self.slot_var.clear();
        self.slot_mdd.clear();
        self.slot_values.clear();
        self.free.clear();
        self.messages.clear();
        let mut slots_of_var = vec![0usize; num_vars + 1];
        for (mdd_index, mdd) in mdds.iter().enumerate() {
            self.first_slot.push(self.slot_var.len());
            let mut free = 0;
            for layer in 0..mdd.number_decisions() {
                let var = mdd.decision_at_layer(layer).0;
                free += usize::from(!decided[var]);
                self.slot_var.push(var);
                self.slot_mdd.push(mdd_index);
                self.slot_values.push(probs[var].len());
                // The messages start as the priors.
                self.messages
                    .extend_from_slice(&self.priors[self.var_values.get(var)]);
                slots_of_var[var + 1] += 1;
            }
            self.free.push(free);
        }
        self.first_slot.push(self.slot_var.len());
        self.beliefs.clear();
        self.beliefs.resize(self.slot_values.len(), 1.0);
        self.log_beliefs.resize(self.slot_values.len(), 0.0);

        // The slots of each variable, in the order of the slots.
        for var in 0..num_vars {
            slots_of_var[var + 1] += slots_of_var[var];
        }
        self.var_slot_start.clear();
        self.var_slot_start.extend_from_slice(&slots_of_var);
        self.var_slots.resize(self.slot_var.len(), 0);
        for (slot, &var) in self.slot_var.iter().enumerate() {
            self.var_slots[slots_of_var[var]] = slot;
            slots_of_var[var] += 1;
        }
    }

    /// Whether the local beliefs of MDD `mdd_index` are computed in a round, `first` or not: in
    /// every round if it has two free variables or more, in the first only if it has one.
    fn recomputed(&self, mdd_index: usize, first: bool) -> bool {
        Self::recomputed_with(&self.free, mdd_index, first)
    }

    /// [`Workspace::recomputed`], from the counts of free variables alone.
    fn recomputed_with(free: &[usize], mdd_index: usize, first: bool) -> bool {
        free[mdd_index] >= 2 || (first && free[mdd_index] == 1)
    }

    /// The slots of `var`.
    fn slots_of(&self, var: usize) -> &[usize] {
        &self.var_slots[self.var_slot_start[var]..self.var_slot_start[var + 1]]
    }

    /// The local belief of slot `slot`, from the last round (all ones before the first).
    fn belief(&self, slot: usize) -> &[f64] {
        &self.beliefs[self.slot_values.get(slot)]
    }

    /// Computes the local beliefs of MDD `mdd_index` about every variable of its scope, from its
    /// current messages: the normalised gradient of its weighted count with respect to the labels
    /// of each layer, or a uniform belief if no path has a positive weight. The beliefs about the
    /// `decided` variables, which nothing reads, are left uniform.
    fn local_beliefs(&mut self, mdd_index: usize, mdd: &CompiledConstraint, decided: &[bool]) {
        let slots = self.first_slot[mdd_index]..self.first_slot[mdd_index + 1];
        let beliefs = &mut self.beliefs;
        let slot_values = &self.slot_values;
        for slot in slots.clone() {
            beliefs[slot_values.get(slot)].fill(0.0);
        }
        let diagram: &Mdd = &mdd.structure;
        if !diagram.is_unsat() {
            let first = slots.start;
            let messages = &self.messages;
            self.passes
                .run(diagram, |layer| &messages[slot_values.get(first + layer)]);
            if !self.passes.has_no_weighted_path() {
                // Only the beliefs about the free variables are read.
                let slot_var = &self.slot_var;
                let wanted = |layer: usize| !decided[slot_var[first + layer]];
                self.passes
                    .gradient(diagram, wanted, |layer, value, share| {
                        beliefs[slot_values.start[first + layer] + value] += share
                    });
            }
        }
        for slot in slots {
            normalize_or_uniform(&mut beliefs[slot_values.get(slot)]);
        }
    }

    /// One round (see "One round" in the module documentation); `first` for the first round of
    /// the call. Returns how far the marginal that moved most moved, in total variation distance.
    ///
    /// Each logarithm is taken once and kept while it is needed: that of each prior for the whole
    /// call, and that of each local belief for the round. A decided variable's
    /// marginal depends on its prior alone, so it is computed in the first round only.
    fn round(&mut self, mdds: &[CompiledConstraint], decided: &[bool], first: bool) -> f64 {
        // Every constraint computes its local beliefs for every variable in its scope from this
        // round's messages, in one combined forward-backward pass each.
        // An MDD whose variables are all decided is skipped: its beliefs would only reach the
        // decided variables, which do not read them. One with a single free variable tells it the
        // same thing at every round, and is computed in the first only.
        for (mdd_index, mdd) in mdds.iter().enumerate() {
            if self.recomputed(mdd_index, first) {
                self.local_beliefs(mdd_index, mdd, decided);
            }
        }

        // Reset every variable's marginal to its prior, then accumulate every MDD's local belief.
        for (var, &is_decided) in decided.iter().enumerate() {
            if is_decided && !first {
                continue;
            }
            let values = self.var_values.get(var);
            self.log_marginals[values.clone()].copy_from_slice(&self.log_priors[values.clone()]);
            if is_decided {
                continue;
            }
            for &slot in &self.var_slots[self.var_slot_start[var]..self.var_slot_start[var + 1]] {
                let slot_values = self.slot_values.get(slot);
                let log_beliefs = &mut self.log_beliefs[slot_values.clone()];
                if Self::recomputed_with(&self.free, self.slot_mdd[slot], first) {
                    for (log_b, &b) in log_beliefs.iter_mut().zip(&self.beliefs[slot_values]) {
                        *log_b = safe_ln(b);
                    }
                }
                for (log_d, &log_b) in self.log_marginals[values.clone()]
                    .iter_mut()
                    .zip(&*log_beliefs)
                {
                    *log_d += log_b;
                }
            }
        }

        // Updates the marginals for the variables, noting how far the largest one moved. After
        // the first round, a decided variable's marginal is the one of the round before, and has
        // not moved.
        let mut largest_change: f64 = 0.0;
        for (var, &is_decided) in decided.iter().enumerate() {
            let values = self.var_values.get(var);
            if is_decided && !first {
                let (updated, marginals) = (&mut self.updated, &self.marginals);
                updated[values.clone()].copy_from_slice(&marginals[values]);
                continue;
            }
            log_combine_and_normalize(
                &self.log_marginals[values.clone()],
                &mut self.updated[values.clone()],
            );
            largest_change = largest_change.max(total_variation(
                &self.updated[values.clone()],
                &self.marginals[values],
            ));
        }
        std::mem::swap(&mut self.marginals, &mut self.updated);

        // Re-weight the MDDs' edges with the new marginals, divided by the belief of the MDD: in
        // log space, the logarithm of the marginal before normalisation minus that of the belief,
        // then a stable softmax (see "The cavity message"). A decided variable sends its prior,
        // which its messages already are.
        for (var, &is_decided) in decided.iter().enumerate() {
            if is_decided {
                continue;
            }
            let log_marginal = &self.log_marginals[self.var_values.get(var)];
            for &slot in &self.var_slots[self.var_slot_start[var]..self.var_slot_start[var + 1]] {
                // The messages to an MDD that is not computed again are not read again.
                if !Self::recomputed_with(&self.free, self.slot_mdd[slot], false) {
                    continue;
                }
                let slot_values = self.slot_values.get(slot);
                let message = &mut self.messages[slot_values.clone()];
                let log_belief = &self.log_beliefs[slot_values];
                let max = log_marginal
                    .iter()
                    .zip(log_belief)
                    .map(|(&log_m, &log_b)| log_m - log_b)
                    .fold(f64::NEG_INFINITY, f64::max);
                for ((w, &log_m), &log_b) in message.iter_mut().zip(log_marginal).zip(log_belief) {
                    *w = (log_m - log_b - max).exp();
                }
                normalize_or_uniform(message);
            }
        }
        largest_change
    }

    /// Runs the rounds of `rounds` after [`Workspace::prepare`]; returns how many ran.
    fn propagate(
        &mut self,
        mdds: &[CompiledConstraint],
        decided: &[bool],
        rounds: BpRounds,
    ) -> usize {
        let mut rounds_run = 0;
        for _ in 0..rounds.max {
            rounds_run += 1;
            let largest_change = self.round(mdds, decided, rounds_run == 1);
            // Strictly below: a tolerance of zero never stops early.
            if largest_change < rounds.tolerance {
                break;
            }
        }
        rounds_run
    }

    /// The marginal of each variable, as one vector per variable.
    fn marginals(&self) -> Vec<Vec<f64>> {
        (0..self.var_values.start.len() - 1)
            .map(|var| self.marginals[self.var_values.get(var)].to_vec())
            .collect()
    }
}

/// Runs `body` on this thread's workspace, set up for a call with these arguments.
fn with_workspace<T>(
    mdds: &[CompiledConstraint],
    probs: &[Vec<f64>],
    assignment: &[ValueIndex],
    decided: &[bool],
    body: impl FnOnce(&mut Workspace) -> T,
) -> T {
    check_inputs(mdds, probs, assignment, decided);
    WORKSPACE.with_borrow_mut(|workspace| {
        workspace.prepare(mdds, probs, assignment, decided);
        body(workspace)
    })
}

/// Runs the belief propagation over the `mdds` and the priors `probs` for `rounds` rounds: a number
/// of rounds, or a [`BpRounds`] that may stop earlier once the marginals have settled.
/// The current assignment and the decided values are given as parameter to generate one-hot
/// distributions for these variables.
///
/// The MDDs are expected to be satisfiable. An unsatisfiable one, like a constraint that the
/// decided variables make infeasible, has no solution to count: it sends a uniform message, that
/// is no information, and does not make the call fail.
///
/// # Panics
///
/// - If `assignment` or `decided` does not have one entry per row of `probs`.
/// - If a row of `probs` is empty or holds a negative or non-finite weight.
/// - If a `decided` variable has a value outside its row of `probs`.
/// - If an MDD branches on a variable that has no row in `probs`.
/// - If a row of `probs` is shorter than the largest value its variable takes in an MDD (see
///   `crate::mdd::wmc::log_wmc_and_gradient`).
pub fn belief_propagation(
    mdds: &[CompiledConstraint],
    probs: &[Vec<f64>],
    assignment: &[ValueIndex],
    decided: &[bool],
    rounds: impl Into<BpRounds>,
) -> Vec<Vec<f64>> {
    let rounds = rounds.into();
    with_workspace(mdds, probs, assignment, decided, |workspace| {
        workspace.propagate(mdds, decided, rounds);
        workspace.marginals()
    })
}

/// What the other constraints say about each variable of each MDD, after `rounds` rounds of
/// belief propagation (a number, or a [`BpRounds`]): the *cavity factors* that tilt the prior into the labels of the MDD.
///
/// Returned as `factors[mdd_index][layer]`, a distribution over the domain of the variable of
/// that layer, proportional to $\prod_{c^\prime \neq c} \mu_{c^\prime \to x}$ for the MDD $c$ and
/// its variable $x$ (the messages of the last round, see the module documentation). The labels
/// that belief propagation puts on the edges of $c$ are then the prior of $x$ times this factor,
/// normalised: $\mu_{x \to c} \propto q_x \cdot \text{factors}$. A decided variable has a
/// factor that is uniform: its one-hot prior is all there is to say. With no round the factors
/// are uniform and the labels are the priors.
///
/// The factors are returned apart from the prior, rather than the labels themselves, so that a
/// caller who differentiates with respect to the prior can treat the factors as constants.
///
/// # Panics
///
/// Under the same conditions as [`belief_propagation`].
pub fn cavity_factors(
    mdds: &[CompiledConstraint],
    probs: &[Vec<f64>],
    assignment: &[ValueIndex],
    decided: &[bool],
    rounds: impl Into<BpRounds>,
) -> Vec<Vec<Vec<f64>>> {
    cavity_factors_with_rounds(mdds, probs, assignment, decided, rounds).0
}

/// [`cavity_factors`], and the number of rounds that ran: the most rounds of `rounds`, or fewer if
/// the marginals settled first.
///
/// # Panics
///
/// Under the same conditions as [`belief_propagation`].
pub fn cavity_factors_with_rounds(
    mdds: &[CompiledConstraint],
    probs: &[Vec<f64>],
    assignment: &[ValueIndex],
    decided: &[bool],
    rounds: impl Into<BpRounds>,
) -> (Vec<Vec<Vec<f64>>>, usize) {
    let rounds = rounds.into();
    with_workspace(mdds, probs, assignment, decided, |workspace| {
        let rounds_run = workspace.propagate(mdds, decided, rounds);
        let factors = (0..mdds.len())
            .map(|mdd_index| {
                (workspace.first_slot[mdd_index]..workspace.first_slot[mdd_index + 1])
                    .map(|slot| {
                        let var = workspace.slot_var[slot];
                        let domain_size = probs[var].len();
                        if decided[var] {
                            return vec![1.0 / domain_size as f64; domain_size];
                        }
                        let mut log_factor = vec![0.0; domain_size];
                        for &other in workspace.slots_of(var) {
                            if workspace.slot_mdd[other] == mdd_index {
                                continue;
                            }
                            for (log_d, &b) in log_factor.iter_mut().zip(workspace.belief(other)) {
                                *log_d += safe_ln(b);
                            }
                        }
                        let mut factor = vec![0.0; domain_size];
                        log_combine_and_normalize(&log_factor, &mut factor);
                        factor
                    })
                    .collect()
            })
            .collect();
        (factors, rounds_run)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::{all_different, gcc, not_equals, sum};
    use crate::mdd::Compiler;
    use crate::mdd::heuristics::{
        CompilationHeuristic, MergeHeuristic, OrderingHeuristic, SelectHeuristic,
    };
    use crate::modelling::{ConstraintIndex, Problem};

    /// The marginals of a call, and how many rounds it ran.
    struct Propagated {
        marginals: Vec<Vec<f64>>,
        rounds_run: usize,
    }

    /// Belief propagation, telling how many rounds ran.
    fn propagate(
        mdds: &[CompiledConstraint],
        probs: &[Vec<f64>],
        assignment: &[ValueIndex],
        decided: &[bool],
        rounds: BpRounds,
    ) -> Propagated {
        with_workspace(mdds, probs, assignment, decided, |workspace| {
            let rounds_run = workspace.propagate(mdds, decided, rounds);
            Propagated {
                marginals: workspace.marginals(),
                rounds_run,
            }
        })
    }
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use std::sync::Arc;

    /// Same helper as the NLS decode tests -- duplicated locally rather than exposed across
    /// the two test modules, to keep each self-contained.
    fn build_mdd(problem: Arc<Problem>, constraints: &[ConstraintIndex]) -> CompiledConstraint {
        let mut compiler = Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
                ..CompilationHeuristic::default()
            },
            constraints,
        );
        compiler.refine(usize::MAX, usize::MAX);
        CompiledConstraint::from_mdd(compiler.into_mdd())
    }

    #[test]
    fn belief_propagation_indexes_messages_by_mdd_layer_not_by_global_variable_id() {
        // Regression test for a real out-of-bounds panic hit on Sudoku: `w` sits *before* `x` and
        // `y` in the problem's global variable numbering, so x and y's global indices (1, 2)
        // no longer line up with their layer indices in the *2*-layer MDD covering just {x, y}
        // (layers 0, 1). `unclamped_alpha`/`unclamped_beta`/`mdd_local_beliefs` all index the
        // per-MDD `messages` array -- length 2 here, one entry per layer -- so indexing it by
        // `variable.0` (1 and 2) instead of by layer (0 and 1) either silently reads the wrong
        // variable's message or, as happened on a 9-wide Sudoku group, panics with an
        // out-of-bounds index once a variable's global id exceeds the MDD's own layer count.
        // Otherwise identical to `single_not_equals_mdd_with_symmetric_conflicting_prior_becomes_uniform_after_one_iteration`,
        // so the expected result is the same hand-derived [0.5, 0.5] collapse for both x and y.
        let mut problem = Problem::default();
        let _w = problem.add_variable(vec![0, 1, 2, 3, 4]);
        let x = problem.add_variable(vec![0, 1]);
        let y = problem.add_variable(vec![0, 1]);
        not_equals(&mut problem, x, y);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mdd = build_mdd(problem.clone(), &constraints);
        let mdds = vec![mdd];

        let probs = vec![vec![0.2; 5], vec![0.9, 0.1], vec![0.9, 0.1]];
        let assignment = vec![ValueIndex(0); 3];
        let decided = vec![false; 3];
        let marginals = belief_propagation(&mdds, &probs, &assignment, &decided, 1);

        assert!((marginals[x.0][0] - 0.5).abs() < 1e-9, "{marginals:?}");
        assert!((marginals[x.0][1] - 0.5).abs() < 1e-9, "{marginals:?}");
        assert!((marginals[y.0][0] - 0.5).abs() < 1e-9, "{marginals:?}");
        assert!((marginals[y.0][1] - 0.5).abs() < 1e-9, "{marginals:?}");
    }

    #[test]
    fn zero_iterations_returns_probs_unchanged() {
        let mut problem = Problem::default();
        let x = problem.add_variable(vec![0, 1]);
        let y = problem.add_variable(vec![0, 1]);
        not_equals(&mut problem, x, y);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mdd = build_mdd(problem.clone(), &constraints);
        let mdds = vec![mdd];

        let probs = vec![vec![0.9, 0.1], vec![0.3, 0.7]];
        let assignment = vec![ValueIndex(0); 2];
        let decided = vec![false; 2];
        let marginals = belief_propagation(&mdds, &probs, &assignment, &decided, 0);
        assert_eq!(marginals, probs);
    }

    #[test]
    fn a_tolerance_stops_once_the_marginals_settle() {
        // One constraint: the first round gives the exact marginals and the second changes
        // nothing, so a tolerance stops after it, with the marginals of a single round. Without a
        // tolerance every round runs.
        let (mdds, _) = not_equals_inputs();
        let probs = vec![vec![0.9, 0.1], vec![0.3, 0.7]];
        let assignment = vec![ValueIndex(0); 2];
        let decided = vec![false; 2];
        let run = |rounds: BpRounds| propagate(&mdds, &probs, &assignment, &decided, rounds);

        let settled = run(BpRounds::until_converged(10, 1e-12));
        assert_eq!(settled.rounds_run, 2);
        for (a, b) in settled
            .marginals
            .iter()
            .flatten()
            .zip(run(BpRounds::fixed(1)).marginals.iter().flatten())
        {
            assert!((a - b).abs() < 1e-12, "{a} != {b}");
        }
        assert_eq!(run(BpRounds::fixed(10)).rounds_run, 10);
        assert_eq!(run(BpRounds::until_converged(10, 0.0)).rounds_run, 10);
    }

    #[test]
    fn stopping_early_gives_the_marginals_of_the_rounds_that_ran() {
        // A loop: x != y, y != z, x != z over three values. Whenever the tolerance stops it, the
        // result is that of running that many rounds, and no more than the most rounds run.
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, vec![0, 1, 2]);
        not_equals(&mut problem, vars[0], vars[1]);
        not_equals(&mut problem, vars[1], vars[2]);
        not_equals(&mut problem, vars[0], vars[2]);
        let problem = Arc::new(problem);
        let mdds: Vec<CompiledConstraint> = problem
            .iter_constraints()
            .map(|c| build_mdd(problem.clone(), &[c]))
            .collect();
        let probs = vec![
            vec![0.6, 0.3, 0.1],
            vec![0.5, 0.2, 0.3],
            vec![0.2, 0.2, 0.6],
        ];
        let assignment = vec![ValueIndex(0); 3];
        let decided = vec![false; 3];
        for tolerance in [1e-2, 1e-4, 1e-8] {
            let early = propagate(
                &mdds,
                &probs,
                &assignment,
                &decided,
                BpRounds::until_converged(50, tolerance),
            );
            assert!(early.rounds_run >= 1 && early.rounds_run <= 50);
            let fixed = belief_propagation(&mdds, &probs, &assignment, &decided, early.rounds_run);
            assert_eq!(early.marginals, fixed, "tolerance={tolerance}");
        }
    }

    #[test]
    fn a_call_does_not_depend_on_the_calls_before_it_on_the_same_thread() {
        // The workspace is reused: a call after one on a larger problem, with other variables
        // decided, gives what it gives on its own.
        let (small, _) = not_equals_inputs();
        let small_probs = vec![vec![0.9, 0.1], vec![0.3, 0.7]];
        let mut problem = Problem::default();
        let vars = problem.add_variables(4, vec![0, 1, 2]);
        all_different(&mut problem, vars[..3].to_vec());
        not_equals(&mut problem, vars[2], vars[3]);
        let problem = Arc::new(problem);
        let large: Vec<CompiledConstraint> = problem
            .iter_constraints()
            .map(|c| build_mdd(problem.clone(), &[c]))
            .collect();
        let large_probs = vec![vec![0.5, 0.3, 0.2]; 4];

        let small_call = || {
            belief_propagation(
                &small,
                &small_probs,
                &[ValueIndex(0); 2],
                &[false, false],
                3,
            )
        };
        let alone = small_call();
        let large_call = belief_propagation(
            &large,
            &large_probs,
            &[ValueIndex(2); 4],
            &[false, true, false, false],
            5,
        );
        assert_eq!(small_call(), alone);
        assert_eq!(
            belief_propagation(
                &large,
                &large_probs,
                &[ValueIndex(2); 4],
                &[false, true, false, false],
                5
            ),
            large_call
        );
    }

    #[test]
    fn an_mdd_over_decided_variables_only_changes_nothing() {
        // x != y with x and y free, and y2 != z over decided variables: the second constraint
        // says nothing to anyone, with or without it the marginals are the same.
        let mut problem = Problem::default();
        let vars = problem.add_variables(4, vec![0, 1, 2]);
        not_equals(&mut problem, vars[0], vars[1]);
        not_equals(&mut problem, vars[2], vars[3]);
        let problem = Arc::new(problem);
        let mdds: Vec<CompiledConstraint> = problem
            .iter_constraints()
            .map(|c| build_mdd(problem.clone(), &[c]))
            .collect();
        let probs = vec![
            vec![0.6, 0.3, 0.1],
            vec![0.5, 0.2, 0.3],
            vec![0.2, 0.2, 0.6],
            vec![0.1, 0.8, 0.1],
        ];
        let assignment = [ValueIndex(0), ValueIndex(0), ValueIndex(1), ValueIndex(1)];
        let decided = [false, false, true, true];
        let both = belief_propagation(&mdds, &probs, &assignment, &decided, 3);
        let first = belief_propagation(&mdds[..1], &probs, &assignment, &decided, 3);
        assert_eq!(both, first);
    }

    #[test]
    fn a_variable_left_without_a_value_gets_finite_messages() {
        // x over {0, 1, 2}, with three neighbours decided at 0, 1 and 2: each value of x is ruled
        // out by one constraint. The marginal of x leans to one value, and the message to the
        // constraint that rules it out divided by its zero belief: computed from the normalised
        // marginal, it overflowed to infinity and became `NaN` once normalised.
        let mut problem = Problem::default();
        let vars = problem.add_variables(4, vec![0, 1, 2]);
        for &y in &vars[1..] {
            not_equals(&mut problem, vars[0], y);
        }
        let problem = Arc::new(problem);
        let mdds: Vec<CompiledConstraint> = problem
            .iter_constraints()
            .map(|c| build_mdd(problem.clone(), &[c]))
            .collect();
        let probs = vec![vec![0.7, 0.2, 0.1]; 4];
        let assignment = [ValueIndex(0), ValueIndex(0), ValueIndex(1), ValueIndex(2)];
        let decided = [false, true, true, true];
        with_workspace(&mdds, &probs, &assignment, &decided, |workspace| {
            workspace.propagate(&mdds, &decided, BpRounds::fixed(3));
            assert!(workspace.messages.iter().all(|w| w.is_finite()));
            assert!(workspace.marginals.iter().all(|m| m.is_finite()));
        });
    }

    #[test]
    fn rounds_stats_summarise_the_recorded_calls() {
        let mut stats = RoundsStats::default();
        assert_eq!((stats.mean(), stats.std(), stats.min()), (None, None, None));
        for rounds in [2, 4, 4, 4, 5, 5, 7, 9] {
            stats.record(rounds);
        }
        assert_eq!(stats.count(), 8);
        assert_eq!(stats.mean(), Some(5.0));
        assert!((stats.std().unwrap() - 2.0).abs() < 1e-12);
        assert_eq!((stats.min(), stats.max()), (Some(2), Some(9)));

        let mut merged = RoundsStats::default();
        let mut other = RoundsStats::default();
        for rounds in [2, 4, 4, 4] {
            merged.record(rounds);
        }
        for rounds in [5, 5, 7, 9] {
            other.record(rounds);
        }
        merged.merge(&other);
        merged.merge(&RoundsStats::default());
        assert_eq!(merged, stats);
    }

    #[test]
    fn the_number_of_rounds_run_is_returned() {
        let (mdds, probs) = not_equals_inputs();
        let assignment = vec![ValueIndex(0); 2];
        let decided = vec![false; 2];
        let (_, rounds) = cavity_factors_with_rounds(&mdds, &probs, &assignment, &decided, 4);
        assert_eq!(rounds, 4);
        let (_, rounds) = cavity_factors_with_rounds(
            &mdds,
            &probs,
            &assignment,
            &decided,
            BpRounds::until_converged(10, 1e-9),
        );
        assert!(rounds < 10);
    }

    #[test]
    #[should_panic(expected = "tolerance of belief propagation")]
    fn a_negative_tolerance_panics() {
        let _ = BpRounds::until_converged(5, -1e-3);
    }

    #[test]
    fn cavity_factors_are_what_the_other_constraints_say_about_a_variable() {
        // x != y and y != z over {0, 1}. After one round from the priors, the constraint y != z
        // tells y the reverse of z's prior, and x != y tells it the reverse of x's. Each diagram
        // is told about y by the *other* one; x and z have no other constraint.
        let mut problem = Problem::default();
        let x = problem.add_variable(vec![0, 1]);
        let y = problem.add_variable(vec![0, 1]);
        let z = problem.add_variable(vec![0, 1]);
        not_equals(&mut problem, x, y);
        not_equals(&mut problem, y, z);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mdds: Vec<CompiledConstraint> = constraints
            .iter()
            .map(|&c| build_mdd(problem.clone(), &[c]))
            .collect();

        let probs = vec![vec![0.9, 0.1], vec![0.5, 0.5], vec![0.2, 0.8]];
        let assignment = vec![ValueIndex(0); 3];
        let decided = vec![false; 3];
        let factors = cavity_factors(&mdds, &probs, &assignment, &decided, 1);

        let factor = |mdd: usize, variable: usize| -> Vec<f64> {
            let layer = (0..mdds[mdd].number_decisions())
                .find(|&layer| mdds[mdd].decision_at_layer(layer).0 == variable)
                .unwrap();
            factors[mdd][layer].clone()
        };
        let assert_close = |actual: Vec<f64>, expected: [f64; 2]| {
            for (a, e) in actual.iter().zip(expected) {
                assert!((a - e).abs() < 1e-9, "{actual:?} != {expected:?}");
            }
        };
        assert_close(factor(0, 1), [0.8, 0.2]); // x != y hears from y != z: reverse of z
        assert_close(factor(1, 1), [0.1, 0.9]); // y != z hears from x != y: reverse of x
        assert_close(factor(0, 0), [0.5, 0.5]); // nobody else constrains x
        assert_close(factor(1, 2), [0.5, 0.5]); // nor z

        // No round, no information: every factor is uniform.
        for per_mdd in cavity_factors(&mdds, &probs, &assignment, &decided, 0) {
            for per_layer in per_mdd {
                assert_close(per_layer, [0.5, 0.5]);
            }
        }
    }

    #[test]
    fn single_not_equals_mdd_with_symmetric_conflicting_prior_becomes_uniform_after_one_iteration()
    {
        // x != y over {0,1} x {0,1}, both variables' priors favouring the *same* value (0) equally
        // strongly. Hand-derivable: with domain size 2, the MDD's local belief for each variable is
        // exactly the *other* variable's message reversed (the only way to satisfy != is to take
        // the complementary value), so local_belief_x = reverse(probs_y) = [0.1, 0.9] and
        // local_belief_y = reverse(probs_x) = [0.1, 0.9]. Combined with the identical-but-reversed
        // prior, `normalize(prior * local_belief)` collapses to exactly [0.5, 0.5] for both --
        // the constraint's pull away from the shared favourite exactly cancels the prior's pull
        // toward it.
        let mut problem = Problem::default();
        let x = problem.add_variable(vec![0, 1]);
        let y = problem.add_variable(vec![0, 1]);
        not_equals(&mut problem, x, y);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mdd = build_mdd(problem.clone(), &constraints);
        let mdds = vec![mdd];

        let probs = vec![vec![0.9, 0.1], vec![0.9, 0.1]];
        let assignment = vec![ValueIndex(0); 2];
        let decided = vec![false; 2];
        let marginals = belief_propagation(&mdds, &probs, &assignment, &decided, 1);

        assert_eq!(marginals.len(), 2);
        for marginal in &marginals {
            assert!((marginal[0] - 0.5).abs() < 1e-9, "{marginals:?}");
            assert!((marginal[1] - 0.5).abs() < 1e-9, "{marginals:?}");
        }
    }

    #[test]
    fn deciding_one_variable_clamps_it_and_propagates_as_hard_evidence_to_the_other() {
        // Same x != y MDD, but now x is `decided` (fixed at 0, the way a destroy/repair loop would
        // clamp every variable it isn't resampling this round) while y is still free. Hand-derivable
        // exactly like the symmetric-prior test: x's message to the MDD is now the one-hot [1, 0]
        // (not its raw prior), which forces the MDD's local belief for y to collapse to [0, 1] --
        // and since y is undecided, its returned marginal combines that with its own prior [0.9,
        // 0.1] to land squarely on [0, 1] (the near-zero mass at y=0 in the prior is wiped out by
        // the local belief's *exact* zero there). x, being `decided`, must come back unchanged at
        // its fixed one-hot regardless of what the MDD believes about it.
        let mut problem = Problem::default();
        let x = problem.add_variable(vec![0, 1]);
        let y = problem.add_variable(vec![0, 1]);
        not_equals(&mut problem, x, y);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mdd = build_mdd(problem.clone(), &constraints);
        let mdds = vec![mdd];

        let probs = vec![vec![0.9, 0.1], vec![0.9, 0.1]];
        let mut assignment = vec![ValueIndex(0); 2];
        assignment[x.0] = ValueIndex(0);
        let mut decided = vec![false; 2];
        decided[x.0] = true;

        let marginals = belief_propagation(&mdds, &probs, &assignment, &decided, 1);

        assert!((marginals[x.0][0] - 1.0).abs() < 1e-9, "{marginals:?}");
        assert!((marginals[x.0][1] - 0.0).abs() < 1e-9, "{marginals:?}");
        assert!((marginals[y.0][0] - 0.0).abs() < 1e-9, "{marginals:?}");
        assert!((marginals[y.0][1] - 1.0).abs() < 1e-9, "{marginals:?}");
    }

    #[test]
    fn uninformative_mdds_leave_the_marginal_close_to_the_prior_after_any_number_of_iterations() {
        // An unbound gcc over a single variable is a real MDD (real scope) with no actual
        // restriction -- every value is always reachable, so its local belief is uniform every
        // round and should never sharpen or distort the prior, for however many MDDs share the
        // variable or however many rounds run (mirrors
        // `combined_partial_conditional_does_not_multiply_the_networks_own_belief_once_per_mdd_membership`
        // for the single-shot combiner).
        let probs = vec![vec![0.7, 0.2, 0.1]];

        for count in [1, 5] {
            let mdds: Vec<CompiledConstraint> = (0..count)
                .map(|_| {
                    let mut problem = Problem::default();
                    let x = problem.add_variable(vec![0, 1, 2]);
                    gcc(&mut problem, vec![x], vec![]);
                    let problem = Arc::new(problem);
                    let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
                    build_mdd(problem, &constraints)
                })
                .collect();

            for iterations in [1, 3] {
                let assignment = vec![ValueIndex(0)];
                let decided = vec![false];
                let marginals =
                    belief_propagation(&mdds, &probs, &assignment, &decided, iterations);
                assert_eq!(marginals.len(), 1);
                for d in 0..3 {
                    assert!(
                        (marginals[0][d] - probs[0][d]).abs() < 1e-6,
                        "count={count}, iterations={iterations}, d={d}, marginals={marginals:?}"
                    );
                }
            }
        }
    }

    // ---- Input checks ----

    /// `x != y` over `{0, 1}` and the arguments of a valid call on it, for the tests of the checks.
    fn not_equals_inputs() -> (Vec<CompiledConstraint>, Vec<Vec<f64>>) {
        let mut problem = Problem::default();
        let x = problem.add_variable(vec![0, 1]);
        let y = problem.add_variable(vec![0, 1]);
        not_equals(&mut problem, x, y);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        (
            vec![build_mdd(problem, &constraints)],
            vec![vec![0.5, 0.5], vec![0.5, 0.5]],
        )
    }

    #[test]
    #[should_panic(expected = "`assignment` has 1 entries for 2 variables")]
    fn an_assignment_of_the_wrong_length_panics() {
        let (mdds, probs) = not_equals_inputs();
        belief_propagation(&mdds, &probs, &[ValueIndex(0)], &[false; 2], 1);
    }

    #[test]
    #[should_panic(expected = "`decided` has 3 entries for 2 variables")]
    fn a_decided_mask_of_the_wrong_length_panics() {
        let (mdds, probs) = not_equals_inputs();
        belief_propagation(&mdds, &probs, &[ValueIndex(0); 2], &[false; 3], 1);
    }

    #[test]
    #[should_panic(expected = "the prior of variable 1 is empty")]
    fn an_empty_prior_panics() {
        let (mdds, mut probs) = not_equals_inputs();
        probs[1] = vec![];
        belief_propagation(&mdds, &probs, &[ValueIndex(0); 2], &[false; 2], 1);
    }

    #[test]
    #[should_panic(expected = "the prior of variable 0 has a negative or non-finite weight")]
    fn a_negative_prior_weight_panics() {
        let (mdds, mut probs) = not_equals_inputs();
        probs[0] = vec![1.5, -0.5];
        belief_propagation(&mdds, &probs, &[ValueIndex(0); 2], &[false; 2], 1);
    }

    #[test]
    #[should_panic(expected = "the prior of variable 0 has a negative or non-finite weight")]
    fn a_nan_prior_weight_panics() {
        let (mdds, mut probs) = not_equals_inputs();
        probs[0] = vec![f64::NAN, 0.5];
        belief_propagation(&mdds, &probs, &[ValueIndex(0); 2], &[false; 2], 1);
    }

    #[test]
    #[should_panic(expected = "variable 1 is decided at value 2 but its prior has only 2 values")]
    fn a_decided_value_outside_its_prior_panics() {
        let (mdds, probs) = not_equals_inputs();
        belief_propagation(
            &mdds,
            &probs,
            &[ValueIndex(0), ValueIndex(2)],
            &[false, true],
            1,
        );
    }

    #[test]
    #[should_panic(expected = "MDD 0 branches on variable 1 but only 1 priors were given")]
    fn an_mdd_over_a_variable_without_prior_panics() {
        let (mdds, probs) = not_equals_inputs();
        belief_propagation(&mdds, &probs[..1], &[ValueIndex(0)], &[false], 1);
    }

    #[test]
    fn an_unsatisfiable_mdd_sends_no_information() {
        // x != y with both variables decided at 0: the evidence makes the constraint infeasible,
        // so every local belief is the uniform fallback, the call neither fails nor produces a NaN,
        // and the decided variables stay put.
        let (mdds, probs) = not_equals_inputs();
        let marginals = belief_propagation(&mdds, &probs, &[ValueIndex(0); 2], &[true, true], 2);
        for marginal in &marginals {
            assert!((marginal[0] - 1.0).abs() < 1e-12, "{marginals:?}");
            assert!(marginal[1] < 1e-12, "{marginals:?}");
        }
    }

    // ---- Exactness for a single constraint ----

    /// The distribution of every variable given that `problem` holds, with independent variables
    /// distributed as `priors`, by enumerating all the assignments. The reference for the
    /// exactness of belief propagation on a single constraint.
    fn exact_marginals(problem: &Problem, priors: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let sizes: Vec<usize> = priors.iter().map(Vec::len).collect();
        let mut marginals: Vec<Vec<f64>> = sizes.iter().map(|&n| vec![0.0; n]).collect();
        let mut assignment = vec![0isize; sizes.len()];
        loop {
            if problem.is_solution(&assignment) {
                let weight: f64 = assignment
                    .iter()
                    .enumerate()
                    .map(|(var, &value)| priors[var][value as usize])
                    .product();
                for (var, &value) in assignment.iter().enumerate() {
                    marginals[var][value as usize] += weight;
                }
            }
            // Next assignment, like an odometer.
            let mut var = 0;
            while var < sizes.len() {
                assignment[var] += 1;
                if (assignment[var] as usize) < sizes[var] {
                    break;
                }
                assignment[var] = 0;
                var += 1;
            }
            if var == sizes.len() {
                break;
            }
        }
        marginals
            .into_iter()
            .map(|row| {
                let total: f64 = row.iter().sum();
                row.into_iter().map(|w| w / total).collect()
            })
            .collect()
    }

    #[test]
    fn with_a_single_constraint_one_round_gives_the_exact_marginals() {
        // With one constraint there is no loop in the factor graph, so the marginals are the
        // exact distribution of each variable given that the constraint holds. Checked against
        // enumeration, on random priors, with and without a decided variable, and on a variable
        // outside the scope, whose marginal is its prior. Further rounds change nothing: the
        // cavity message of a lone constraint is the prior.
        type Build = fn(&mut Problem) -> Vec<crate::modelling::VariableIndex>;
        let cases: [(&str, Build); 3] = [
            ("all_different", |problem| {
                let vars = problem.add_variables(4, vec![0, 1, 2]);
                all_different(problem, vars[..3].to_vec());
                vars
            }),
            ("sum", |problem| {
                let vars = problem.add_variables(4, vec![0, 1, 2]);
                sum(problem, vars[..3].to_vec(), 3);
                vars
            }),
            ("gcc", |problem| {
                let vars = problem.add_variables(4, vec![0, 1, 2]);
                gcc(problem, vars.clone(), vec![(0, 1, 2), (1, 0, 1), (2, 1, 3)]);
                vars
            }),
        ];

        let mut rng = StdRng::seed_from_u64(7);
        for (name, build) in cases {
            let mut problem = Problem::default();
            build(&mut problem);
            let problem = Arc::new(problem);
            let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
            let mdds = vec![build_mdd(problem.clone(), &constraints)];
            let n = problem.number_variables();

            for decide_first in [false, true] {
                for _ in 0..10 {
                    let probs: Vec<Vec<f64>> = (0..n)
                        .map(|_| {
                            let weights: Vec<f64> =
                                (0..3).map(|_| rng.random_range(0.05..1.0)).collect();
                            let total: f64 = weights.iter().sum();
                            weights.into_iter().map(|w| w / total).collect()
                        })
                        .collect();
                    // Variable 0 decided at 1, which every case can complete to a solution.
                    let mut assignment = vec![ValueIndex(0); n];
                    let mut decided = vec![false; n];
                    let mut reference_priors = probs.clone();
                    if decide_first {
                        assignment[0] = ValueIndex(1);
                        decided[0] = true;
                        reference_priors[0] = one_hot(ValueIndex(1), 3);
                    }
                    let expected = exact_marginals(&problem, &reference_priors);

                    for iterations in [1, 3] {
                        let marginals =
                            belief_propagation(&mdds, &probs, &assignment, &decided, iterations);
                        for var in 0..n {
                            for value in 0..3 {
                                assert!(
                                    (marginals[var][value] - expected[var][value]).abs() < 1e-9,
                                    "{name}, decided={decide_first}, iterations={iterations}, \
                                     variable {var}, value {value}: got {marginals:?}, \
                                     expected {expected:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
