"""ScenarioTree node, edge, and unified terminal state definitions.

Replaces the legacy ``branch_flag`` / ``end_flag`` / ``terminate_flag`` triad
with an explicit ``NodeStatus`` state machine + ``TerminalReason`` enum and
separates conditional edge probability from joint node probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math

from planners.interactive_car.types import JointInteractionHypothesis


class ScenarioTreeInvariantError(ValueError):
    """Raised when a ScenarioTree structural or probability invariant is violated."""


class NodeStatus(str, Enum):
    """Lifecycle status of a scenario node."""

    ACTIVE = "active"
    EXPANDED = "expanded"
    TERMINAL = "terminal"


class TerminalReason(str, Enum):
    """Explicit reason why a leaf node stopped expanding."""

    HORIZON_REACHED = "horizon_reached"
    MAX_DEPTH = "max_depth"
    NODE_BUDGET = "node_budget"
    ONE_SHOT_PROVIDER = "one_shot_provider"
    NO_FURTHER_BRANCH = "no_further_branch"
    NO_VALID_CHILDREN = "no_valid_children"
    EMPTY_PREDICTION = "empty_prediction"


def _require_prob(name: str, value: float, *, tol: float = 1e-6) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScenarioTreeInvariantError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val < -tol or val > 1.0 + tol:
        raise ScenarioTreeInvariantError(f"{name} must be in [0, 1], got {val}")
    return min(max(val, 0.0), 1.0)


def _require_non_empty(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ScenarioTreeInvariantError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class ScenarioEdge:
    """Directed edge encoding a conditional interaction transition."""

    parent_id: str
    child_id: str
    branch_time_s: float
    conditional_probability: float
    hypothesis_id: str
    topology_signature: str = ""

    def __post_init__(self) -> None:
        _require_non_empty("edge.parent_id", self.parent_id)
        _require_non_empty("edge.child_id", self.child_id)
        if self.parent_id == self.child_id:
            raise ScenarioTreeInvariantError("edge.parent_id and edge.child_id cannot be equal")
        if not math.isfinite(float(self.branch_time_s)) or float(self.branch_time_s) < 0.0:
            raise ScenarioTreeInvariantError(
                f"edge.branch_time_s must be finite and >= 0, got {self.branch_time_s}"
            )
        _require_prob("edge.conditional_probability", self.conditional_probability)
        _require_non_empty("edge.hypothesis_id", self.hypothesis_id)


@dataclass
class ChildExpansionSpec:
    """Specification of one retained child when expanding a parent node."""

    node_id: str
    hypothesis_id: str
    conditional_probability: float
    branch_time_s: float
    timestamp: float
    segment_start_s: float
    segment_end_s: float
    topology_signature: str = ""
    branch_context_id: str | None = None
    safety_critical: bool = False
    merged_from: list[str] = field(default_factory=list)
    merged_probability_mass: float = 0.0
    hypothesis: JointInteractionHypothesis | None = None

    def __post_init__(self) -> None:
        _require_non_empty("child.node_id", self.node_id)
        _require_non_empty("child.hypothesis_id", self.hypothesis_id)
        self.conditional_probability = _require_prob(
            f"child[{self.node_id}].conditional_probability", self.conditional_probability
        )
        self.merged_probability_mass = _require_prob(
            f"child[{self.node_id}].merged_probability_mass", self.merged_probability_mass
        )
        if self.merged_probability_mass > self.conditional_probability + 1e-6:
            raise ScenarioTreeInvariantError(
                f"child[{self.node_id}].merged_probability_mass ({self.merged_probability_mass}) "
                f"cannot exceed conditional_probability ({self.conditional_probability})"
            )
        if not math.isfinite(float(self.branch_time_s)) or float(self.branch_time_s) < 0.0:
            raise ScenarioTreeInvariantError(
                f"child[{self.node_id}].branch_time_s must be finite and >= 0"
            )
        if not math.isfinite(float(self.timestamp)):
            raise ScenarioTreeInvariantError(f"child[{self.node_id}].timestamp must be finite")
        if not math.isfinite(float(self.segment_start_s)) or not math.isfinite(float(self.segment_end_s)):
            raise ScenarioTreeInvariantError(f"child[{self.node_id}] segment bounds must be finite")
        if float(self.segment_end_s) < float(self.segment_start_s) - 1e-9:
            raise ScenarioTreeInvariantError(
                f"child[{self.node_id}] segment_end_s ({self.segment_end_s}) < "
                f"segment_start_s ({self.segment_start_s})"
            )
        self.merged_from = [str(m) for m in self.merged_from]


@dataclass
class ScenarioNode:
    """Node in a probabilistic interaction ScenarioTree."""

    node_id: str
    parent_id: str | None
    depth: int
    joint_probability: float
    timestamp: float
    segment_start_s: float = 0.0
    segment_end_s: float = 0.0
    branch_context_id: str | None = None
    status: NodeStatus = NodeStatus.ACTIVE
    terminal_reason: TerminalReason | None = None
    safety_critical: bool = False
    merged_from: list[str] = field(default_factory=list)
    merged_probability_mass: float = 0.0
    pruned_probability_mass: float = 0.0
    residual_probability_mass: float = 0.0
    hypothesis: JointInteractionHypothesis | None = None
    children_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _require_non_empty("node.node_id", self.node_id)
        if self.parent_id is not None:
            _require_non_empty("node.parent_id", self.parent_id)
        if not isinstance(self.depth, int) or self.depth < 0:
            raise ScenarioTreeInvariantError(f"node[{self.node_id}].depth must be int >= 0")
        self.joint_probability = _require_prob(
            f"node[{self.node_id}].joint_probability", self.joint_probability
        )
        if not math.isfinite(float(self.timestamp)):
            raise ScenarioTreeInvariantError(f"node[{self.node_id}].timestamp must be finite")
        self.merged_probability_mass = _require_prob(
            f"node[{self.node_id}].merged_probability_mass", self.merged_probability_mass
        )
        self.pruned_probability_mass = _require_prob(
            f"node[{self.node_id}].pruned_probability_mass", self.pruned_probability_mass
        )
        self.residual_probability_mass = _require_prob(
            f"node[{self.node_id}].residual_probability_mass", self.residual_probability_mass
        )
        if isinstance(self.status, str):
            self.status = NodeStatus(self.status)
        if isinstance(self.terminal_reason, str):
            self.terminal_reason = TerminalReason(self.terminal_reason)
        self._validate_status_invariants()

    def _validate_status_invariants(self) -> None:
        if self.status == NodeStatus.TERMINAL and self.terminal_reason is None:
            raise ScenarioTreeInvariantError(
                f"node[{self.node_id}] is TERMINAL but terminal_reason is None"
            )
        if self.status != NodeStatus.TERMINAL and self.terminal_reason is not None:
            raise ScenarioTreeInvariantError(
                f"node[{self.node_id}] has terminal_reason={self.terminal_reason} "
                f"but status={self.status}"
            )
        if self.status == NodeStatus.EXPANDED and len(self.children_ids) == 0:
            raise ScenarioTreeInvariantError(
                f"node[{self.node_id}] is EXPANDED but has no children"
            )
        if self.status != NodeStatus.EXPANDED and len(self.children_ids) > 0:
            raise ScenarioTreeInvariantError(
                f"node[{self.node_id}] has children but status={self.status}"
            )

    @property
    def is_root(self) -> bool:
        return self.parent_id is None

    @property
    def is_leaf(self) -> bool:
        return len(self.children_ids) == 0

    @property
    def is_terminal(self) -> bool:
        return self.status == NodeStatus.TERMINAL

    @property
    def retained_leaf_joint_probability(self) -> float:
        """Joint probability mass retained at this leaf (0 if leaf was completely pruned)."""
        if not self.is_leaf:
            return 0.0
        unretained = self.pruned_probability_mass + self.residual_probability_mass
        return float(self.joint_probability * max(0.0, 1.0 - unretained))
