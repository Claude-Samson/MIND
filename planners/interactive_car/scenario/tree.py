"""ScenarioTree container enforcing probability conservation and unified terminal states."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from planners.interactive_car.scenario.node import (
    ChildExpansionSpec,
    NodeStatus,
    ScenarioEdge,
    ScenarioNode,
    ScenarioTreeInvariantError,
    TerminalReason,
)


@dataclass(frozen=True)
class ProbabilityAuditReport:
    """Audit result verifying local & global probability conservation on a ScenarioTree."""

    is_conserved: bool
    leaf_joint_mass: float
    pruned_joint_mass: float
    residual_joint_mass: float
    total_accounted_mass: float
    max_parent_error: float
    max_chain_error: float
    errors: tuple[str, ...] = ()


class ScenarioTree:
    """Probabilistic interaction scenario tree with strict probability accounting.

    Enforces two core mathematical invariants on every expansion:
    1. Local conditional conservation at each expanded parent ``p``:
       ``sum_{c in children(p)} P(c|p) + P_pruned(p) + P_residual(p) == 1``
    2. Joint probability chain rule on every edge ``(p -> c)``:
       ``P(c) == P(p) * P(c|p)``

    As a corollary, global mass conservation holds across the whole tree:
    ``sum_{l in leaves} P_retained(l) + sum_{u} P(u)*(P_pruned(u) + P_residual(u)) == 1``.
    """

    def __init__(
        self,
        *,
        root_id: str = "root",
        root_timestamp: float = 0.0,
        coordinate_frame: str = "world",
        metadata: dict | None = None,
    ) -> None:
        self.root_id = root_id
        self.coordinate_frame = coordinate_frame
        self.metadata: dict = dict(metadata) if metadata is not None else {}
        self._nodes: dict[str, ScenarioNode] = {}
        self._edges: dict[tuple[str, str], ScenarioEdge] = {}

        root = ScenarioNode(
            node_id=root_id,
            parent_id=None,
            depth=0,
            joint_probability=1.0,
            timestamp=float(root_timestamp),
            segment_start_s=float(root_timestamp),
            segment_end_s=float(root_timestamp),
            branch_context_id=root_id,
            status=NodeStatus.ACTIVE,
            terminal_reason=None,
        )
        self._nodes[root_id] = root

    @property
    def root(self) -> ScenarioNode:
        return self._nodes[self.root_id]

    @property
    def nodes(self) -> dict[str, ScenarioNode]:
        return self._nodes

    @property
    def edges(self) -> dict[tuple[str, str], ScenarioEdge]:
        return self._edges

    def size(self) -> int:
        return len(self._nodes)

    @property
    def max_depth(self) -> int:
        return max((n.depth for n in self._nodes.values()), default=0)

    def get_node(self, node_id: str) -> ScenarioNode:
        if node_id not in self._nodes:
            raise KeyError(f"ScenarioNode '{node_id}' does not exist")
        return self._nodes[node_id]

    def get_edge(self, parent_id: str, child_id: str) -> ScenarioEdge:
        key = (parent_id, child_id)
        if key not in self._edges:
            raise KeyError(f"ScenarioEdge ({parent_id!r} -> {child_id!r}) does not exist")
        return self._edges[key]

    def get_children(self, node_id: str) -> list[ScenarioNode]:
        node = self.get_node(node_id)
        return [self._nodes[cid] for cid in node.children_ids]

    def get_leaf_nodes(self) -> list[ScenarioNode]:
        return [n for n in self._nodes.values() if n.is_leaf]

    def get_active_leaves(self) -> list[ScenarioNode]:
        return [n for n in self._nodes.values() if n.status == NodeStatus.ACTIVE]

    def get_terminal_leaves(self, *, include_empty: bool = False) -> list[ScenarioNode]:
        """Return terminal leaves.

        By default excludes completely pruned / empty leaves (``NO_VALID_CHILDREN``
        or ``EMPTY_PREDICTION``) so downstream planners receive only valid
        scenarios, while still allowing full inspection via ``include_empty=True``.
        """
        empty_reasons = {TerminalReason.NO_VALID_CHILDREN, TerminalReason.EMPTY_PREDICTION}
        result: list[ScenarioNode] = []
        for node in self._nodes.values():
            if node.status != NodeStatus.TERMINAL:
                continue
            if not include_empty and node.terminal_reason in empty_reasons:
                continue
            result.append(node)
        return result

    def get_safety_critical_nodes(self) -> list[ScenarioNode]:
        return [n for n in self._nodes.values() if n.safety_critical]

    def get_path_to_root(self, node_id: str) -> list[ScenarioNode]:
        """Return path ``[root, ..., node]`` in top-down order."""
        path: list[ScenarioNode] = []
        cur: ScenarioNode | None = self.get_node(node_id)
        while cur is not None:
            path.append(cur)
            cur = self._nodes[cur.parent_id] if cur.parent_id is not None else None
        path.reverse()
        return path

    def expand_node(
        self,
        parent_id: str,
        children: Sequence[ChildExpansionSpec],
        *,
        pruned_mass: float = 0.0,
        residual_mass: float = 0.0,
        prob_tol: float = 1e-4,
        empty_reason: TerminalReason = TerminalReason.NO_VALID_CHILDREN,
    ) -> list[ScenarioNode]:
        """Atomically expand an ``ACTIVE`` parent node with probability conservation.

        Never silently renormalizes conditional probabilities to mask pruned or
        merged mass; instead requires ``sum(P(c|p)) + pruned_mass + residual_mass == 1``.
        """
        parent = self.get_node(parent_id)
        if parent.status != NodeStatus.ACTIVE:
            raise ScenarioTreeInvariantError(
                f"Cannot expand node '{parent_id}' with status={parent.status.value}"
            )
        if pruned_mass < -1e-9 or residual_mass < -1e-9:
            raise ScenarioTreeInvariantError(
                f"pruned_mass ({pruned_mass}) and residual_mass ({residual_mass}) must be >= 0"
            )
        pruned_mass = max(0.0, float(pruned_mass))
        residual_mass = max(0.0, float(residual_mass))

        seen_child_ids: set[str] = set()
        cond_sum = 0.0
        for spec in children:
            if not isinstance(spec, ChildExpansionSpec):
                raise ScenarioTreeInvariantError("children items must be ChildExpansionSpec")
            if spec.node_id in self._nodes or spec.node_id in seen_child_ids:
                raise ScenarioTreeInvariantError(f"Duplicate child node_id '{spec.node_id}'")
            seen_child_ids.add(spec.node_id)
            cond_sum += spec.conditional_probability

        total_cond = cond_sum + pruned_mass + residual_mass
        if abs(total_cond - 1.0) > prob_tol:
            raise ScenarioTreeInvariantError(
                f"Probability mass not conserved at parent '{parent_id}': "
                f"children={cond_sum:.6f}, pruned={pruned_mass:.6f}, "
                f"residual={residual_mass:.6f}, total={total_cond:.6f} != 1.0"
            )

        parent.pruned_probability_mass = pruned_mass
        parent.residual_probability_mass = residual_mass

        if len(children) == 0:
            parent.status = NodeStatus.TERMINAL
            parent.terminal_reason = empty_reason
            parent._validate_status_invariants()
            return []

        created_nodes: list[ScenarioNode] = []
        for spec in children:
            joint_prob = parent.joint_probability * spec.conditional_probability
            edge = ScenarioEdge(
                parent_id=parent_id,
                child_id=spec.node_id,
                branch_time_s=spec.branch_time_s,
                conditional_probability=spec.conditional_probability,
                hypothesis_id=spec.hypothesis_id,
                topology_signature=spec.topology_signature,
            )
            child = ScenarioNode(
                node_id=spec.node_id,
                parent_id=parent_id,
                depth=parent.depth + 1,
                joint_probability=joint_prob,
                timestamp=spec.timestamp,
                segment_start_s=spec.segment_start_s,
                segment_end_s=spec.segment_end_s,
                branch_context_id=spec.branch_context_id or spec.node_id,
                status=NodeStatus.ACTIVE,
                terminal_reason=None,
                safety_critical=spec.safety_critical,
                merged_from=list(spec.merged_from),
                merged_probability_mass=spec.merged_probability_mass,
                pruned_probability_mass=0.0,
                residual_probability_mass=0.0,
                hypothesis=spec.hypothesis,
            )
            self._nodes[child.node_id] = child
            self._edges[(parent_id, child.node_id)] = edge
            parent.children_ids.append(child.node_id)
            created_nodes.append(child)

        parent.status = NodeStatus.EXPANDED
        parent.terminal_reason = None
        parent._validate_status_invariants()
        return created_nodes

    def mark_terminal(self, node_id: str, reason: TerminalReason) -> ScenarioNode:
        """Transition an ``ACTIVE`` leaf node to ``TERMINAL`` with an explicit reason."""
        node = self.get_node(node_id)
        if node.status != NodeStatus.ACTIVE:
            raise ScenarioTreeInvariantError(
                f"Cannot mark node '{node_id}' terminal from status={node.status.value}"
            )
        if not isinstance(reason, TerminalReason):
            reason = TerminalReason(reason)
        node.status = NodeStatus.TERMINAL
        node.terminal_reason = reason
        node._validate_status_invariants()
        return node

    def audit_probability_conservation(self, *, tol: float = 1e-4) -> ProbabilityAuditReport:
        """Independently recompute and verify local and global probability invariants."""
        errors: list[str] = []
        max_parent_err = 0.0
        max_chain_err = 0.0

        if abs(self.root.joint_probability - 1.0) > tol:
            errors.append(f"root joint_probability={self.root.joint_probability:.6f} != 1.0")

        for node in self._nodes.values():
            try:
                node._validate_status_invariants()
            except ScenarioTreeInvariantError as exc:
                errors.append(str(exc))

            if node.status == NodeStatus.EXPANDED:
                cond_sum = 0.0
                for cid in node.children_ids:
                    if (node.node_id, cid) not in self._edges:
                        errors.append(f"Missing edge ({node.node_id} -> {cid})")
                        continue
                    edge = self._edges[(node.node_id, cid)]
                    child = self._nodes[cid]
                    cond_sum += edge.conditional_probability
                    expected_joint = node.joint_probability * edge.conditional_probability
                    chain_err = abs(child.joint_probability - expected_joint)
                    max_chain_err = max(max_chain_err, chain_err)
                    if chain_err > tol:
                        errors.append(
                            f"Chain rule violated at {cid}: P(c)={child.joint_probability:.6f} "
                            f"!= P(p)*P(c|p)={expected_joint:.6f}"
                        )
                parent_total = cond_sum + node.pruned_probability_mass + node.residual_probability_mass
                parent_err = abs(parent_total - 1.0)
                max_parent_err = max(max_parent_err, parent_err)
                if parent_err > tol:
                    errors.append(
                        f"Parent '{node.node_id}' conditional mass={parent_total:.6f} != 1.0"
                    )

        leaf_joint_mass = sum(n.retained_leaf_joint_probability for n in self.get_leaf_nodes())
        pruned_joint_mass = sum(
            n.joint_probability * n.pruned_probability_mass for n in self._nodes.values()
        )
        residual_joint_mass = sum(
            n.joint_probability * n.residual_probability_mass for n in self._nodes.values()
        )
        total_accounted = leaf_joint_mass + pruned_joint_mass + residual_joint_mass
        if abs(total_accounted - 1.0) > tol:
            errors.append(f"Global probability mass={total_accounted:.6f} != 1.0")

        return ProbabilityAuditReport(
            is_conserved=(len(errors) == 0),
            leaf_joint_mass=float(leaf_joint_mass),
            pruned_joint_mass=float(pruned_joint_mass),
            residual_joint_mass=float(residual_joint_mass),
            total_accounted_mass=float(total_accounted),
            max_parent_error=float(max_parent_err),
            max_chain_error=float(max_chain_err),
            errors=tuple(errors),
        )
