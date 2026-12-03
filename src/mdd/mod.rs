//! Multi-valued decision diagrams (MDDs) of constraints: compilation, relaxation and queries.
//!
//! An MDD stores the solutions of a constraint problem as the paths of a layered graph: one layer
//! per variable, an edge for each value a variable may take, and a single root and sink. This
//! module compiles the constraints of a [`Problem`](crate::modelling::Problem) into such a
//! diagram, with a limit on the width of the layers if wanted, and allow tractable queries on it:
//! counting its solutions and reading one off it, and weighted model counting (`wmc`) for the
//! sampling and belief propagation code.
//!
//! - [`Compiler`] builds a diagram from any subset of the constraints of a problem and refines it,
//!   as many times as wanted and with growing widths if wanted, within [`CompileLimits`] if
//!   wanted.
//! - [`Mdd`] is the compiled diagram, laid out for reading, which a [`Compiler`] hands out after
//!   (or between) refinements; the compiler itself works on a structure of its own,
//!   `LayeredMdd`, made to be changed.
//! - [`MddArena`] caches the diagram of each constraint shape so that identical constraints on
//!   different variables share it.
//! - [`heuristics`] holds the choices that steer the compilation.
//! # Example
//!
//! ```
//! use aicad::constraints::all_different;
//! use aicad::mdd::Compiler;
//! use aicad::mdd::heuristics::{
//!     CompilationHeuristic, MergeHeuristic, OrderingHeuristic, SelectHeuristic,
//! };
//! use aicad::modelling::Problem;
//! use std::sync::Arc;
//!
//! let mut problem = Problem::default();
//! let vars = problem.add_variables(3, vec![0, 1, 2]);
//! let constraint = all_different(&mut problem, vars);
//!
//! let mut compiler = Compiler::new(
//!     Arc::new(problem),
//!     CompilationHeuristic {
//!         ordering: OrderingHeuristic::MinDomMaxLinked,
//!         merge: MergeHeuristic::LessRelaxed,
//!         selection: SelectHeuristic::Greedy,
//!         ..CompilationHeuristic::default()
//!     },
//!     &[constraint],
//! );
//! compiler.refine(usize::MAX, usize::MAX);
//! let mdd = compiler.into_mdd();
//!
//! // The permutations of three values.
//! assert_eq!(mdd.count_solutions().to_string(), "6");
//! let (mut values, variables) = mdd.get_solution().expect("the diagram is satisfiable");
//! assert_eq!(variables.len(), 3);
//! values.sort();
//! assert_eq!(values, vec![0, 1, 2]);
//! ```

#![deny(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]

pub mod heuristics;
pub mod wmc;

pub(crate) mod arena;
pub(crate) mod compiler;
pub(crate) mod diagram;
pub(crate) mod edge;
mod inspect;
mod layered;
mod limits;
mod memory;
pub(crate) mod node;

pub use arena::MddArena;
pub use compiler::Compiler;
pub use diagram::Mdd;
pub(crate) use layered::LayeredMdd;
pub(crate) use limits::Budget;
pub use limits::{CompileLimits, StopReason};

pub use arena::{CompiledConstraint, MddCompilationConfig, compile_constraints};
pub(crate) use edge::Edge;
pub(crate) use node::Node;

// The builders of the constraints are part of what `mdd` offers its test modules, which compile
// diagrams of them.
#[cfg(test)]
use crate::constraints::*;

/// Address of a node: its layer, then its position in the layer. Read it with
/// [`NodeIndex::layer`] and [`NodeIndex::position`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
pub struct NodeIndex(pub usize, pub usize);

impl NodeIndex {
    /// The layer of the node: 0 for the root, the number of variables for the sink.
    #[inline]
    pub fn layer(self) -> usize {
        self.0
    }

    /// The position of the node in its layer. It changes when the layer is compacted.
    #[inline]
    pub fn position(self) -> usize {
        self.1
    }
}

/// Address of an edge: the layer it leaves, then its position among the edges of that layer. Read
/// it with [`EdgeIndex::layer`] and [`EdgeIndex::position`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct EdgeIndex(pub usize, pub usize);

impl EdgeIndex {
    /// The layer the edge leaves, which is also the layer of the variable it assigns.
    #[inline]
    pub fn layer(self) -> usize {
        self.0
    }

    /// The position of the edge among the edges of its layer. It changes when the layer is
    /// compacted.
    #[inline]
    pub fn position(self) -> usize {
        self.1
    }
}
