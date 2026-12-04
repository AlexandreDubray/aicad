"""Type stub for the native extension. Private: use the `aicad` package instead.

Kept in step with `src/bindings/` by `stubtest` in CI (see `.github/workflows/rust.yml`): a binding
that changes without its stub fails the build.
"""

from typing import Any, List, Optional, Sequence, Tuple, final, overload

from typing_extensions import disjoint_base

# Whether the build includes training and the neural searches (the `learning` feature). When it
# does not, `PyConsFormerConfig`, `PyOptimiser`, `PyTrainingConfig`, `train_consformer`,
# `train_consformer_mdd` and `cuda_available` do not exist.
HAS_LEARNING: bool

def cuda_available() -> bool: ...

def build_info() -> dict[str, Any]: ...
def set_seed(seed: int) -> None: ...
def set_num_threads(n: int) -> None: ...
def get_num_threads() -> int: ...
def set_verbosity_off() -> None: ...
def set_verbosity_error() -> None: ...
def set_verbosity_warning() -> None: ...
def set_verbosity_info() -> None: ...
def set_verbosity_debug() -> None: ...
def set_verbosity_trace() -> None: ...
def enable_data_log(path: str) -> None: ...
def disable_data_log() -> None: ...
@final
class PyProblem:
    def __new__(cls) -> "PyProblem": ...
    def add_int_var(self, domain: Sequence[int]) -> int: ...
    def add_bool_var(self) -> int: ...
    def add_all_different(self, scope: Sequence[int]) -> None: ...
    def add_not_equals(self, x: int, y: int) -> None: ...
    def add_equal(self, x: int, value: int) -> None: ...
    def add_among(self, scope: Sequence[int], values: Sequence[int], lb: int, ub: int) -> None: ...
    def add_sum(self, scope: Sequence[int], target: int) -> None: ...
    def add_at_least(self, scope: Sequence[int], values: Sequence[int], lb: int) -> None: ...
    def add_gcc(self, scope: Sequence[int], bounds: Sequence[Tuple[int, int, int]]) -> None: ...
    def add_regular(
        self,
        scope: Sequence[int],
        transitions: Sequence[Sequence[Optional[int]]],
        initial_state: int,
        accepting_states: Sequence[int],
    ) -> None: ...
    def add_table(self, scope: Sequence[int], tuples: Sequence[Sequence[int]]) -> None: ...
    def add_disjunctive(
        self,
        scope: Sequence[int],
        release: Sequence[int],
        deadline: Sequence[int],
        duration: Sequence[int],
        precedences: Sequence[Tuple[int, int]],
        setup_times: Optional[Tuple[Sequence[Sequence[int]], str]],
        padding: bool,
    ) -> None: ...
    def negate(self, x: int) -> int: ...
    def set_variable_position(self, x: int, position: Sequence[int]) -> None: ...
    def add_destroy_unit(self, variables: Sequence[int]) -> None: ...
    def is_solution(self, solution: Sequence[int]) -> bool: ...
    def is_constraint_satisfied(self, constraint: int, solution: Sequence[int]) -> bool: ...
    def number_variables(self) -> int: ...
    def number_constraints(self) -> int: ...
    def constraint_scope(self, constraint: int) -> List[int]: ...
    def variable_domain_size(self, variable: int) -> int: ...
    def variable_domain(self, variable: int) -> List[int]: ...

@disjoint_base
class PyOrderingHeuristic:
    @final
    class MinDomMaxLinked(PyOrderingHeuristic):
        __match_args__ = ()
        def __new__(cls) -> "PyOrderingHeuristic.MinDomMaxLinked": ...

    @final
    class Custom(PyOrderingHeuristic):
        __match_args__ = ("_0",)
        @property
        def _0(self) -> List[int]: ...
        def __new__(cls, _0: Sequence[int]) -> "PyOrderingHeuristic.Custom": ...

@final
class PyMergeHeuristic:
    LessRelaxed: "PyMergeHeuristic"
    MostLikely: "PyMergeHeuristic"
    StateSimilarity: "PyMergeHeuristic"

@final
class PySelectHeuristic:
    Greedy: "PySelectHeuristic"

@final
class PySplitHeuristic:
    ThenMerge: "PySplitHeuristic"
    MostParents: "PySplitHeuristic"
    SpreadStates: "PySplitHeuristic"

@final
class Compiler:
    def __new__(cls, problem: PyProblem) -> "Compiler": ...
    def compile(
        self,
        constraints: Optional[Sequence[int]] = ...,
        max_width: Optional[int] = ...,
        pyordering: PyOrderingHeuristic = ...,
        pymerge: PyMergeHeuristic = ...,
        pyselect: PySelectHeuristic = ...,
        max_passes: Optional[int] = ...,
        time_limit: Optional[float] = ...,
        node_limit: Optional[int] = ...,
        pysplit: PySplitHeuristic = ...,
    ) -> "PyMdd": ...
    def number_variables(self) -> int: ...
    def number_constraints(self) -> int: ...
    def constraint_scope(self, constraint: int) -> List[int]: ...
    def variable_domain_size(self, variable: int) -> int: ...
    def variable_domain(self, variable: int) -> List[int]: ...

@final
class PyMdd:
    def refine(
        self,
        max_width: int,
        max_passes: int,
        time_limit: Optional[float] = ...,
        node_limit: Optional[int] = ...,
    ) -> None: ...
    def stop_reason(self) -> Optional[str]: ...
    def is_exact(self) -> bool: ...
    def freeze(self) -> None: ...
    def is_frozen(self) -> bool: ...
    def is_unsat(self) -> bool: ...
    def get_solution(self, sample: bool = ...) -> Optional[Tuple[List[int], List[int]]]: ...
    def scope(self) -> List[int]: ...
    def is_solution(self, solution: Sequence[int]) -> bool: ...
    def count_solutions(self) -> int: ...
    def number_layers(self) -> int: ...
    def number_nodes_in_layer(self, layer: int) -> int: ...
    def number_variables(self) -> int: ...
    def number_constraints(self) -> int: ...
    def constraint_scope(self, constraint: int) -> List[int]: ...
    def variable_domain_size(self, variable: int) -> int: ...
    def variable_domain(self, variable: int) -> List[int]: ...
    def as_graphviz(self) -> str: ...
    def show_memory_info(self) -> None: ...

@final
class PyConsFormerConfig:
    def __new__(
        cls,
        domain_size: int = ...,
        embedding_size: int = ...,
        hidden_size: int = ...,
        num_heads: int = ...,
        expand_size: int = ...,
        mask_fraction: float = ...,
        tau: float = ...,
        num_layers: int = ...,
        drop_out: float = ...,
        bias: bool = ...,
        positional_encoding_dimensions: int = ...,
        learn_attention_mask: bool = ...,
    ) -> "PyConsFormerConfig": ...

@disjoint_base
class PyOptimiser:
    @final
    class Adam(PyOptimiser):
        __match_args__ = ("lr", "beta_1", "beta_2", "epsilon", "amsgrad", "weight_decay", "grad_clip_norm", "grad_clip_value")
        @property
        def lr(self) -> float: ...
        @property
        def beta_1(self) -> float: ...
        @property
        def beta_2(self) -> float: ...
        @property
        def epsilon(self) -> float: ...
        @property
        def amsgrad(self) -> bool: ...
        @property
        def weight_decay(self) -> Optional[float]: ...
        @property
        def grad_clip_norm(self) -> Optional[float]: ...
        @property
        def grad_clip_value(self) -> Optional[float]: ...
        def __new__(
            cls,
            lr: float,
            beta_1: float,
            beta_2: float,
            epsilon: float,
            amsgrad: bool,
            weight_decay: Optional[float],
            grad_clip_norm: Optional[float],
            grad_clip_value: Optional[float],
        ) -> "PyOptimiser.Adam": ...

    @final
    class AdamW(PyOptimiser):
        __match_args__ = ("lr", "beta_1", "beta_2", "epsilon", "amsgrad", "weight_decay", "grad_clip_norm", "grad_clip_value")
        @property
        def lr(self) -> float: ...
        @property
        def beta_1(self) -> float: ...
        @property
        def beta_2(self) -> float: ...
        @property
        def epsilon(self) -> float: ...
        @property
        def amsgrad(self) -> bool: ...
        @property
        def weight_decay(self) -> float: ...
        @property
        def grad_clip_norm(self) -> Optional[float]: ...
        @property
        def grad_clip_value(self) -> Optional[float]: ...
        def __new__(
            cls,
            lr: float,
            beta_1: float,
            beta_2: float,
            epsilon: float,
            amsgrad: bool,
            weight_decay: float,
            grad_clip_norm: Optional[float],
            grad_clip_value: Optional[float],
        ) -> "PyOptimiser.AdamW": ...

    @final
    class Sgd(PyOptimiser):
        __match_args__ = ("lr", "momentum", "dampening", "nesterov", "weight_decay", "grad_clip_norm", "grad_clip_value")
        @property
        def lr(self) -> float: ...
        @property
        def momentum(self) -> Optional[float]: ...
        @property
        def dampening(self) -> float: ...
        @property
        def nesterov(self) -> bool: ...
        @property
        def weight_decay(self) -> Optional[float]: ...
        @property
        def grad_clip_norm(self) -> Optional[float]: ...
        @property
        def grad_clip_value(self) -> Optional[float]: ...
        def __new__(
            cls,
            lr: float,
            momentum: Optional[float],
            dampening: float,
            nesterov: bool,
            weight_decay: Optional[float],
            grad_clip_norm: Optional[float],
            grad_clip_value: Optional[float],
        ) -> "PyOptimiser.Sgd": ...

@final
class PyTrainingConfig:
    def __new__(
        cls,
        optimiser: PyOptimiser,
        num_epochs: int = ...,
        batch_size: int = ...,
        validation_interval: int = ...,
        early_stopping_patience: Optional[int] = ...,
        early_stopping_min_delta: float = ...,
        destroy_kind: "PyDestroyKind" = ...,
        initial_weights: Optional[str] = ...,
    ) -> "PyTrainingConfig": ...

@final
class PyDestroyKind:
    Random: "PyDestroyKind"
    Worst: "PyDestroyKind"
    Related: "PyDestroyKind"
    Unit: "PyDestroyKind"

@final
class PyStatus:
    Satisfiable: "PyStatus"
    Unsatisfiable: "PyStatus"
    Unknown: "PyStatus"

@disjoint_base
class PySearch:
    @final
    class NeuralPrior(PySearch):
        __match_args__ = ("destroy_kind", "destroy_fraction", "stochastic", "temperature")
        @property
        def destroy_kind(self) -> PyDestroyKind: ...
        @property
        def destroy_fraction(self) -> float: ...
        @property
        def stochastic(self) -> bool: ...
        @property
        def temperature(self) -> float: ...
        def __new__(
            cls,
            destroy_kind: PyDestroyKind,
            destroy_fraction: float,
            stochastic: bool,
            temperature: float,
        ) -> "PySearch.NeuralPrior": ...

    @final
    class NeuralPriorBp(PySearch):
        __match_args__ = ("destroy_kind", "destroy_fraction", "stochastic", "bp_iterations", "bp_tolerance")
        @property
        def destroy_kind(self) -> PyDestroyKind: ...
        @property
        def destroy_fraction(self) -> float: ...
        @property
        def stochastic(self) -> bool: ...
        @property
        def bp_iterations(self) -> int: ...
        @property
        def bp_tolerance(self) -> float: ...
        def __new__(
            cls,
            destroy_kind: PyDestroyKind,
            destroy_fraction: float,
            stochastic: bool,
            bp_iterations: int,
            bp_tolerance: float,
        ) -> "PySearch.NeuralPriorBp": ...

    @final
    class BeliefPropagation(PySearch):
        __match_args__ = ("destroy_kind", "destroy_fraction", "stochastic", "bp_iterations", "bp_tolerance")
        @property
        def destroy_kind(self) -> PyDestroyKind: ...
        @property
        def destroy_fraction(self) -> float: ...
        @property
        def stochastic(self) -> bool: ...
        @property
        def bp_iterations(self) -> int: ...
        @property
        def bp_tolerance(self) -> float: ...
        def __new__(
            cls,
            destroy_kind: PyDestroyKind,
            destroy_fraction: float,
            stochastic: bool,
            bp_iterations: int,
            bp_tolerance: float,
        ) -> "PySearch.BeliefPropagation": ...

    @final
    class NeuralRelaxedMdd(PySearch):
        __match_args__ = (
            "destroy_kind",
            "destroy_fraction",
            "width",
            "max_passes",
            "compile_time_limit",
            "compile_node_limit",
            "temperature",
            "split",
            "order",
        )
        @property
        def destroy_kind(self) -> PyDestroyKind: ...
        @property
        def destroy_fraction(self) -> float: ...
        @property
        def width(self) -> int: ...
        @property
        def max_passes(self) -> Optional[int]: ...
        @property
        def compile_time_limit(self) -> Optional[float]: ...
        @property
        def compile_node_limit(self) -> Optional[int]: ...
        @property
        def temperature(self) -> float: ...
        @property
        def split(self) -> PySplitHeuristic: ...
        @property
        def order(self) -> Optional[List[int]]: ...
        def __new__(
            cls,
            destroy_kind: PyDestroyKind,
            destroy_fraction: float,
            width: int,
            max_passes: Optional[int],
            compile_time_limit: Optional[float],
            compile_node_limit: Optional[int],
            temperature: float,
            split: PySplitHeuristic,
            order: Optional[Sequence[int]],
        ) -> "PySearch.NeuralRelaxedMdd": ...

@final
class PySolveConfig:
    search: PySearch
    batch_size: Optional[int]
    time_limit: Optional[int]
    iteration_limit: Optional[int]
    seed: Optional[int]
    def __new__(
        cls,
        search: PySearch,
        batch_size: Optional[int] = ...,
        time_limit: Optional[int] = ...,
        iteration_limit: Optional[int] = ...,
        seed: Optional[int] = ...,
    ) -> "PySolveConfig": ...

@final
class PySolution:
    @property
    def runtime(self) -> float: ...
    @property
    def compilation_runtime(self) -> float: ...
    @property
    def iterations(self) -> Optional[int]: ...
    @property
    def solution(self) -> Optional[List[int]]: ...
    @property
    def status(self) -> PyStatus: ...

def train_consformer(
    problems: Sequence[PyProblem],
    config: PyConsFormerConfig,
    training: PyTrainingConfig,
    checkpoint_dir: str,
    validation: Optional[Sequence[PyProblem]] = ...,
) -> None: ...
def train_consformer_mdd(
    problems: Sequence[PyProblem],
    config: PyConsFormerConfig,
    training: PyTrainingConfig,
    checkpoint_dir: str,
    pyordering: PyOrderingHeuristic = ...,
    validation: Optional[Sequence[PyProblem]] = ...,
    bp_rounds: int = ...,
    bp_tolerance: float = ...,
    gumbel_scale: float = ...,
) -> None: ...
@overload
def local_search(
    problems: PyProblem, config: PySolveConfig, checkpoint_dir: Optional[str] = ...
) -> PySolution: ...
@overload
def local_search(
    problems: Sequence[PyProblem], config: PySolveConfig, checkpoint_dir: Optional[str] = ...
) -> List[PySolution]: ...
