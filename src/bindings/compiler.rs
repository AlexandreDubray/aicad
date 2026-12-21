use std::sync::Arc;
use std::time::{Duration, Instant};

use num_bigint::BigUint;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::mdd::heuristics::*;
use crate::mdd::*;
use crate::modelling::*;

use super::heuristics::{
    PyMergeHeuristic, PyOrderingHeuristic, PySelectHeuristic, PySplitHeuristic,
};
use super::problem::PyProblem;

/// How often a refinement run from Python checks for Ctrl-C: often enough to stop at once to
/// the eye, rarely enough that taking the GIL to check costs nothing.
const SIGNAL_CHECK_PERIOD: Duration = Duration::from_millis(50);

/// The limits given from Python: seconds and nodes, either may be absent. Fails with the message
/// to show on a negative or infinite time and on a node limit of 0.
pub(super) fn compile_limits(
    time_limit: Option<f64>,
    node_limit: Option<usize>,
) -> Result<CompileLimits, String> {
    let mut limits = CompileLimits::new();
    if let Some(seconds) = time_limit {
        let time = Duration::try_from_secs_f64(seconds).map_err(|_| {
            format!("time_limit must be a non-negative number of seconds, got {seconds}")
        })?;
        limits = limits.with_time_limit(time);
    }
    if let Some(nodes) = node_limit {
        if nodes == 0 {
            return Err("node_limit must be at least 1: every diagram has a node".to_string());
        }
        limits = limits.with_node_limit(nodes);
    }
    Ok(limits)
}

/// [`compile_limits`], failing with a `ValueError`.
fn limits_of(time_limit: Option<f64>, node_limit: Option<usize>) -> PyResult<CompileLimits> {
    compile_limits(time_limit, node_limit).map_err(PyValueError::new_err)
}

/// Refines `compiler` within `limits` without holding the GIL, so that other Python threads run
/// meanwhile, and stops on Ctrl-C: every [`SIGNAL_CHECK_PERIOD`] the refinement takes the GIL
/// back for a moment and lets Python run its signal handlers. If one raises (`KeyboardInterrupt`
/// for Ctrl-C), the refinement stops as for a limit, and the exception is returned. Python
/// handles signals in its main thread only, so a refinement run from another thread is not
/// stopped by Ctrl-C.
fn refine_detached(
    py: Python<'_>,
    compiler: &mut Compiler,
    max_width: usize,
    max_passes: usize,
    limits: &CompileLimits,
) -> Result<Option<StopReason>, PyErr> {
    let mut raised: Option<PyErr> = None;
    let stopped = py.detach(|| {
        let mut last_check = Instant::now();
        compiler.refine_until(max_width, max_passes, limits, || {
            if last_check.elapsed() < SIGNAL_CHECK_PERIOD {
                return false;
            }
            last_check = Instant::now();
            match Python::attach(|py| py.check_signals()) {
                Ok(()) => false,
                Err(error) => {
                    raised = Some(error);
                    true
                }
            }
        })
    });
    match raised {
        Some(error) => Err(error),
        None => Ok(stopped),
    }
}

/// A [`StopReason`] as Python names it (see `aicad.StopReason`).
fn stop_reason_name(reason: StopReason) -> &'static str {
    match reason {
        StopReason::TimeLimit => "time limit",
        StopReason::NodeLimit => "node limit",
        StopReason::Interrupted => "interrupted",
    }
}

#[pyclass(name = "Compiler")]
pub struct PyCompiler {
    problem: Arc<Problem>,
}

#[pymethods]
impl PyCompiler {
    #[new]
    fn new(problem: &PyProblem) -> Self {
        PyCompiler {
            problem: problem.arc(),
        }
    }

    /// Compiles a fresh `Mdd`. `constraints` selects, by index, the subset of the problem's
    /// constraints to compile over; when omitted, all constraints are used. If `max_width` is
    /// given, the returned `Mdd` is immediately refined to that width; otherwise it is returned
    /// as the universe MDD with constraint propagation applied. `max_passes` limits the passes
    /// of that refinement; it must be at least 1 and defaults to no limit. `time_limit` (seconds)
    /// and `node_limit` bound it too: the refinement then stops early and the `Mdd` says why
    /// (`stop_reason`). The refinement runs without the GIL and stops on Ctrl-C, which raises
    /// `KeyboardInterrupt`.
    #[pyo3(signature = (constraints=None, max_width=None,
            pyordering=PyOrderingHeuristic::MinDomMaxLinked(),
            pymerge=PyMergeHeuristic::StateSimilarity,
            pyselect=PySelectHeuristic::Greedy,
            max_passes=None, time_limit=None, node_limit=None,
            pysplit=PySplitHeuristic::ThenMerge))]
    #[allow(clippy::too_many_arguments)]
    fn compile(
        &self,
        py: Python<'_>,
        constraints: Option<Vec<usize>>,
        max_width: Option<usize>,
        pyordering: PyOrderingHeuristic,
        pymerge: PyMergeHeuristic,
        pyselect: PySelectHeuristic,
        max_passes: Option<usize>,
        time_limit: Option<f64>,
        node_limit: Option<usize>,
        pysplit: PySplitHeuristic,
    ) -> PyResult<PyMdd> {
        if max_passes == Some(0) {
            return Err(PyValueError::new_err(
                "max_passes must be at least 1: with 0 passes the refinement would do nothing",
            ));
        }
        let limits = limits_of(time_limit, node_limit)?;
        let ordering: OrderingHeuristic = pyordering.into();
        let merge = pymerge.into_heuristic(&self.problem);
        let select: SelectHeuristic = pyselect.into();
        let constraints: Vec<ConstraintIndex> = match constraints {
            Some(cs) => cs.into_iter().map(ConstraintIndex).collect(),
            None => self.problem.iter_constraints().collect(),
        };

        // Building the diagram of width one is a single propagation over a diagram of one node
        // per layer: short, so it is not interruptible. The refinement is. The objective of the
        // problem, if any, is compiled with the constraints.
        let mut compiler = Compiler::with_objective(
            Arc::clone(&self.problem),
            CompilationHeuristic {
                ordering,
                merge,
                selection: select,
                split: pysplit.into(),
            },
            &constraints,
        );
        let stopped = match max_width {
            Some(width) => refine_detached(
                py,
                &mut compiler,
                width,
                max_passes.unwrap_or(usize::MAX),
                &limits,
            )?,
            None => None,
        };
        Ok(PyMdd {
            held: Held::Compiling(Box::new(compiler)),
            stopped,
        })
    }

    // --- MODEL INFO --- //

    fn number_variables(&self) -> usize {
        self.problem.number_variables()
    }

    fn number_constraints(&self) -> usize {
        self.problem.number_constraints()
    }

    fn constraint_scope(&self, constraint: usize) -> Vec<usize> {
        self.problem[ConstraintIndex(constraint)]
            .scope()
            .iter()
            .copied()
            .map(|v| v.0)
            .collect()
    }

    fn variable_domain_size(&self, variable: usize) -> usize {
        self.problem[VariableIndex(variable)].domain_size()
    }

    fn variable_domain(&self, variable: usize) -> Vec<isize> {
        self.problem[VariableIndex(variable)]
            .iter_domain()
            .collect()
    }
}

/// What a [`PyMdd`] holds: the compilation, which can refine the diagram but also keeps the
/// constraints, their properties and the heuristics alive, or the diagram alone.
enum Held {
    Compiling(Box<Compiler>),
    Frozen(Mdd),
    /// Only while `freeze` moves the compilation out; never observable.
    Moving,
}

/// A compiled `Mdd`, returned by `Compiler::compile`. It owns its compilation outright, so it can be
/// refined further, sampled, or queried independently of the `Compiler` it came from and of any
/// other `Mdd` compiled from the same `Problem`. Once it is not to be refined any more, `freeze`
/// drops everything but the diagram.
#[pyclass]
pub struct PyMdd {
    held: Held,
    /// Why the last refinement stopped early, `None` if it ran to its end.
    stopped: Option<StopReason>,
}

impl PyMdd {
    /// The compilation, or the error to raise on a frozen diagram, which does not keep it.
    fn compiler(&self) -> PyResult<&Compiler> {
        match &self.held {
            Held::Compiling(compiler) => Ok(compiler),
            _ => Err(PyRuntimeError::new_err(
                "this diagram is frozen: it was released from its compiler and keeps no bound",
            )),
        }
    }

    fn mdd(&self) -> &Mdd {
        match &self.held {
            Held::Compiling(compiler) => compiler.mdd(),
            Held::Frozen(mdd) => mdd,
            Held::Moving => unreachable!("freeze leaves the diagram in place"),
        }
    }
}

#[pymethods]
impl PyMdd {
    /// Refines this Mdd in place, allowing up to `max_width` nodes per layer and at most
    /// `max_passes` passes of the fix-point loop (at least 1), within `time_limit` (seconds) and
    /// `node_limit` if given. Fails on a frozen Mdd. Runs without the GIL and stops on Ctrl-C,
    /// raising `KeyboardInterrupt`; the diagram is then left as the refinement had made it, a
    /// valid relaxation, with the stop reason "interrupted".
    #[pyo3(signature = (max_width, max_passes, time_limit=None, node_limit=None))]
    fn refine(
        &mut self,
        py: Python<'_>,
        max_width: usize,
        max_passes: usize,
        time_limit: Option<f64>,
        node_limit: Option<usize>,
    ) -> PyResult<()> {
        if max_passes == 0 {
            return Err(PyValueError::new_err(
                "max_passes must be at least 1: with 0 passes the refinement would do nothing",
            ));
        }
        let limits = limits_of(time_limit, node_limit)?;
        match &mut self.held {
            Held::Compiling(compiler) => {
                match refine_detached(py, compiler, max_width, max_passes, &limits) {
                    Ok(stopped) => {
                        self.stopped = stopped;
                        Ok(())
                    }
                    Err(error) => {
                        self.stopped = Some(StopReason::Interrupted);
                        Err(error)
                    }
                }
            }
            _ => Err(PyRuntimeError::new_err(
                "this diagram is frozen: it was released from its compiler and cannot be refined",
            )),
        }
    }

    /// Why the last refinement stopped before its end: "time limit", "node limit" or
    /// "interrupted", or `None` if it ran to its end.
    fn stop_reason(&self) -> Option<&'static str> {
        self.stopped.map(stop_reason_name)
    }

    /// Whether no node is relaxed: the paths are then exactly the solutions.
    fn is_exact(&self) -> bool {
        self.mdd().is_exact()
    }

    // --- OPTIMISATION --- //

    /// The bound on the objective: the diagram keeps the solutions of cost at most this. `None`
    /// without an objective or before a solution is found.
    fn bound(&self) -> PyResult<Option<isize>> {
        Ok(self.compiler()?.bound())
    }

    /// Lowers the bound to `bound` if it is lower, and removes what it rules out. Fails without
    /// an objective.
    fn set_bound(&mut self, bound: isize) -> PyResult<()> {
        if !self.compiler()?.has_objective() {
            return Err(PyValueError::new_err("the problem has no objective"));
        }
        match &mut self.held {
            Held::Compiling(compiler) => compiler.set_bound(bound),
            _ => unreachable!("checked by `compiler`"),
        }
        Ok(())
    }

    /// A lower bound on the objective of every solution: the cost of the cheapest path.
    fn dual_bound(&self) -> PyResult<Option<isize>> {
        Ok(self.compiler()?.dual_bound())
    }

    /// The best solution found, as its cost and one value per variable of the problem.
    fn best_solution(&self) -> PyResult<Option<(isize, Vec<isize>)>> {
        Ok(self.compiler()?.best_solution().cloned())
    }

    /// Whether the best solution found is proved optimal.
    fn is_optimal(&self) -> PyResult<bool> {
        Ok(self.compiler()?.is_optimal())
    }

    /// Takes the diagram out of its compilation: the constraints, their properties and the
    /// heuristics are dropped and only the diagram stays, which uses far less memory. Everything
    /// but `refine` still works. Does nothing on a diagram that is already frozen.
    fn freeze(&mut self) {
        self.held = match std::mem::replace(&mut self.held, Held::Moving) {
            Held::Compiling(compiler) => Held::Frozen(compiler.into_mdd()),
            other => other,
        };
    }

    /// Whether `freeze` was called.
    fn is_frozen(&self) -> bool {
        matches!(self.held, Held::Frozen(_))
    }

    // --- SOLUTION INFO --- //

    fn is_unsat(&self) -> bool {
        self.mdd().is_unsat()
    }

    /// A path of the diagram (the first one of exact nodes, or one drawn with every value of a
    /// variable equally likely if `sample`) as the values taken and the indices of the variables they are
    /// the values of, in increasing order of variable: the order of the assignment of a model.
    #[pyo3(signature = (sample=false))]
    fn get_solution(&self, sample: bool) -> Option<(Vec<isize>, Vec<usize>)> {
        let mdd = self.mdd();
        if mdd.is_unsat() {
            return None;
        }
        let (values, variables) = if sample {
            let weights = crate::sampling::uniform_weights(mdd);
            let path = crate::sampling::sample_solution(mdd, &weights);
            mdd.solution_from_path(&path)
        } else {
            mdd.get_solution()?
        };
        let mut assignment: Vec<(usize, isize)> = variables
            .into_iter()
            .map(|variable| variable.0)
            .zip(values)
            .collect();
        assignment.sort_unstable();
        Some(assignment.into_iter().map(|(v, value)| (value, v)).unzip())
    }

    /// The indices of the variables the diagram branches on, in increasing order.
    fn scope(&self) -> Vec<usize> {
        let mdd = self.mdd();
        let mut scope: Vec<usize> = (0..mdd.number_decisions())
            .map(|layer| mdd.decision_at_layer(layer).0)
            .collect();
        scope.sort_unstable();
        scope
    }

    fn is_solution(&self, solution: Vec<isize>) -> bool {
        self.mdd().problem().is_solution(&solution)
    }

    /// Number of root-to-sink paths (encoded assignments) in this Mdd, as an arbitrary-
    /// precision Python int -- a relaxed diagram can encode far more than any fixed-width
    /// integer holds. 0 for an unsat Mdd.
    fn count_solutions(&self) -> BigUint {
        self.mdd().count_solutions()
    }

    /// Number of layers in the compiled Mdd (one per variable in its scope, plus the sink).
    fn number_layers(&self) -> usize {
        self.mdd().number_layers()
    }

    /// Number of (active) nodes at a given layer -- the Mdd's width at that layer. Useful for
    /// checking whether a compile actually reached exactness (every layer's width strictly
    /// below whatever cap was passed to `Compiler.compile`'s `max_width`) versus having been
    /// capped before converging.
    fn number_nodes_in_layer(&self, layer: usize) -> usize {
        self.mdd().number_nodes_in_layer(layer)
    }

    // --- MODEL INFO --- //

    fn number_variables(&self) -> usize {
        self.mdd().problem().number_variables()
    }

    fn number_constraints(&self) -> usize {
        self.mdd().problem().number_constraints()
    }

    fn constraint_scope(&self, constraint: usize) -> Vec<usize> {
        self.mdd().problem()[ConstraintIndex(constraint)]
            .scope()
            .iter()
            .copied()
            .map(|v| v.0)
            .collect()
    }

    fn variable_domain_size(&self, variable: usize) -> usize {
        self.mdd().problem()[VariableIndex(variable)].domain_size()
    }

    fn variable_domain(&self, variable: usize) -> Vec<isize> {
        self.mdd().problem()[VariableIndex(variable)]
            .iter_domain()
            .collect()
    }

    // --- Visualisation and structure handling --- //

    fn as_graphviz(&self) -> String {
        self.mdd().as_graphviz()
    }

    fn show_memory_info(&self) {
        self.mdd().show_memory_footprint();
    }
}
