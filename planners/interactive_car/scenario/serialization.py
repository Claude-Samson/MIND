"""Deterministic JSON/dict serialization and deserialization for ScenarioTree."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from planners.interactive_car.scenario.node import (
    NodeStatus,
    ScenarioEdge,
    ScenarioNode,
    ScenarioTreeInvariantError,
    TerminalReason,
)
from planners.interactive_car.scenario.tree import ScenarioTree
from planners.interactive_car.types import (
    ActorPredictedTrajectory,
    ConfidenceSemantics,
    CovarianceSemantics,
    JointInteractionHypothesis,
)

SCHEMA_VERSION = 1


def _serialize_trajectory(traj: ActorPredictedTrajectory) -> dict[str, Any]:
    return {
        "actor_id": traj.actor_id,
        "timestamps": traj.timestamps.tolist(),
        "positions": traj.positions.tolist(),
        "headings": traj.headings.tolist() if traj.headings is not None else None,
        "velocities": traj.velocities.tolist() if traj.velocities is not None else None,
        "covariance": traj.covariance.tolist() if traj.covariance is not None else None,
        "covariance_semantics": traj.covariance_semantics.value,
        "shape_length": traj.shape_length,
        "shape_width": traj.shape_width,
    }


def _deserialize_trajectory(data: dict[str, Any]) -> ActorPredictedTrajectory:
    return ActorPredictedTrajectory(
        actor_id=data["actor_id"],
        timestamps=np.asarray(data["timestamps"], dtype=np.float64),
        positions=np.asarray(data["positions"], dtype=np.float64),
        headings=(
            np.asarray(data["headings"], dtype=np.float64)
            if data.get("headings") is not None
            else None
        ),
        velocities=(
            np.asarray(data["velocities"], dtype=np.float64)
            if data.get("velocities") is not None
            else None
        ),
        covariance=(
            np.asarray(data["covariance"], dtype=np.float64)
            if data.get("covariance") is not None
            else None
        ),
        covariance_semantics=CovarianceSemantics(
            data.get("covariance_semantics", CovarianceSemantics.NONE.value)
        ),
        shape_length=data.get("shape_length"),
        shape_width=data.get("shape_width"),
    )


def _serialize_hypothesis(hyp: JointInteractionHypothesis) -> dict[str, Any]:
    return {
        "mode_id": hyp.mode_id,
        "conditional_probability": float(hyp.conditional_probability),
        "actor_trajectories": {
            aid: _serialize_trajectory(hyp.actor_trajectories[aid])
            for aid in sorted(hyp.actor_trajectories.keys())
        },
        "interaction_tags": sorted(hyp.interaction_tags),
        "topology_hint": hyp.topology_hint,
        "confidence_semantics": hyp.confidence_semantics.value,
        "source_id": hyp.source_id,
    }


def _deserialize_hypothesis(data: dict[str, Any]) -> JointInteractionHypothesis:
    trajs = {
        aid: _deserialize_trajectory(tdata)
        for aid, tdata in data["actor_trajectories"].items()
    }
    return JointInteractionHypothesis(
        mode_id=data["mode_id"],
        conditional_probability=float(data["conditional_probability"]),
        actor_trajectories=trajs,
        interaction_tags=set(data.get("interaction_tags", [])),
        topology_hint=data.get("topology_hint"),
        confidence_semantics=ConfidenceSemantics(
            data.get("confidence_semantics", ConfidenceSemantics.NORMALIZED_CONDITIONAL.value)
        ),
        source_id=data.get("source_id", ""),
    )


def _bfs_node_order(tree: ScenarioTree) -> list[ScenarioNode]:
    order: list[ScenarioNode] = []
    queue = [tree.root]
    visited: set[str] = set()
    while queue:
        cur = queue.pop(0)
        if cur.node_id in visited:
            continue
        visited.add(cur.node_id)
        order.append(cur)
        for cid in cur.children_ids:
            queue.append(tree.get_node(cid))
    return order


def scenario_tree_to_dict(tree: ScenarioTree, *, include_trajectories: bool = True) -> dict[str, Any]:
    """Serialize ``ScenarioTree`` into a deterministic JSON-compatible dict."""
    audit = tree.audit_probability_conservation()
    nodes_out: list[dict[str, Any]] = []
    for node in _bfs_node_order(tree):
        entry: dict[str, Any] = {
            "node_id": node.node_id,
            "parent_id": node.parent_id,
            "depth": int(node.depth),
            "joint_probability": float(node.joint_probability),
            "timestamp": float(node.timestamp),
            "segment_start_s": float(node.segment_start_s),
            "segment_end_s": float(node.segment_end_s),
            "branch_context_id": node.branch_context_id,
            "status": node.status.value,
            "terminal_reason": node.terminal_reason.value if node.terminal_reason is not None else None,
            "safety_critical": bool(node.safety_critical),
            "merged_from": list(node.merged_from),
            "merged_probability_mass": float(node.merged_probability_mass),
            "pruned_probability_mass": float(node.pruned_probability_mass),
            "residual_probability_mass": float(node.residual_probability_mass),
            "children_ids": list(node.children_ids),
            "hypothesis": (
                _serialize_hypothesis(node.hypothesis)
                if include_trajectories and node.hypothesis is not None
                else None
            ),
        }
        nodes_out.append(entry)

    edges_out = [
        {
            "parent_id": edge.parent_id,
            "child_id": edge.child_id,
            "branch_time_s": float(edge.branch_time_s),
            "conditional_probability": float(edge.conditional_probability),
            "hypothesis_id": edge.hypothesis_id,
            "topology_signature": edge.topology_signature,
        }
        for (_, _), edge in sorted(tree.edges.items())
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "root_id": tree.root_id,
        "coordinate_frame": tree.coordinate_frame,
        "metadata": tree.metadata,
        "probability_audit": {
            "is_conserved": audit.is_conserved,
            "leaf_joint_mass": audit.leaf_joint_mass,
            "pruned_joint_mass": audit.pruned_joint_mass,
            "residual_joint_mass": audit.residual_joint_mass,
            "total_accounted_mass": audit.total_accounted_mass,
            "max_parent_error": audit.max_parent_error,
            "max_chain_error": audit.max_chain_error,
        },
        "nodes": nodes_out,
        "edges": edges_out,
    }


def scenario_tree_from_dict(payload: dict[str, Any]) -> ScenarioTree:
    """Reconstruct and audit a ``ScenarioTree`` from a serialized dictionary."""
    version = payload.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ScenarioTreeInvariantError(f"Unsupported ScenarioTree schema_version={version!r}")

    nodes_raw = payload.get("nodes", [])
    if not nodes_raw:
        raise ScenarioTreeInvariantError("Serialized ScenarioTree has no nodes")

    root_id = str(payload["root_id"])
    root_entries = [n for n in nodes_raw if n["node_id"] == root_id]
    if len(root_entries) != 1:
        raise ScenarioTreeInvariantError(f"Serialized ScenarioTree must contain exactly one root '{root_id}'")
    root_raw = root_entries[0]

    tree = ScenarioTree(
        root_id=root_id,
        root_timestamp=float(root_raw["timestamp"]),
        coordinate_frame=str(payload.get("coordinate_frame", "world")),
        metadata=payload.get("metadata") or {},
    )
    tree._nodes.clear()
    tree._edges.clear()

    for item in nodes_raw:
        hyp = (
            _deserialize_hypothesis(item["hypothesis"])
            if item.get("hypothesis") is not None
            else None
        )
        node = ScenarioNode(
            node_id=str(item["node_id"]),
            parent_id=None if item["parent_id"] is None else str(item["parent_id"]),
            depth=int(item["depth"]),
            joint_probability=float(item["joint_probability"]),
            timestamp=float(item["timestamp"]),
            segment_start_s=float(item.get("segment_start_s", item["timestamp"])),
            segment_end_s=float(item.get("segment_end_s", item["timestamp"])),
            branch_context_id=item.get("branch_context_id"),
            status=NodeStatus(item["status"]),
            terminal_reason=(
                TerminalReason(item["terminal_reason"])
                if item.get("terminal_reason") is not None
                else None
            ),
            safety_critical=bool(item.get("safety_critical", False)),
            merged_from=[str(m) for m in item.get("merged_from", [])],
            merged_probability_mass=float(item.get("merged_probability_mass", 0.0)),
            pruned_probability_mass=float(item.get("pruned_probability_mass", 0.0)),
            residual_probability_mass=float(item.get("residual_probability_mass", 0.0)),
            hypothesis=hyp,
            children_ids=[str(c) for c in item.get("children_ids", [])],
        )
        tree._nodes[node.node_id] = node

    for e in payload.get("edges", []):
        edge = ScenarioEdge(
            parent_id=str(e["parent_id"]),
            child_id=str(e["child_id"]),
            branch_time_s=float(e["branch_time_s"]),
            conditional_probability=float(e["conditional_probability"]),
            hypothesis_id=str(e["hypothesis_id"]),
            topology_signature=str(e.get("topology_signature", "")),
        )
        tree._edges[(edge.parent_id, edge.child_id)] = edge

    audit = tree.audit_probability_conservation()
    if not audit.is_conserved:
        raise ScenarioTreeInvariantError(
            "Deserialized ScenarioTree failed probability/invariant audit: "
            + "; ".join(audit.errors)
        )
    return tree


def scenario_tree_to_json(tree: ScenarioTree, *, include_trajectories: bool = True) -> str:
    """Serialize ``ScenarioTree`` to deterministic canonical JSON."""
    return json.dumps(
        scenario_tree_to_dict(tree, include_trajectories=include_trajectories),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    )


def scenario_tree_from_json(text: str) -> ScenarioTree:
    """Deserialize ``ScenarioTree`` from JSON string."""
    return scenario_tree_from_dict(json.loads(text))
