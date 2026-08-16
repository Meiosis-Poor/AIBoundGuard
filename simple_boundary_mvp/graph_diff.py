from typing import Any

from graph import Graph


def _node_state(record: dict) -> dict:
    attrs = {key: value for key, value in record["attrs"].items() if key not in {"start_line", "end_line"}}
    return {**record, "attrs": attrs}


def _diff_records(
    before: dict[str, dict],
    after: dict[str, dict],
    state=lambda record: record,
) -> tuple[list, list, list]:
    before_ids, after_ids = before.keys(), after.keys()
    added = [after[key] for key in sorted(after_ids - before_ids)]
    removed = [before[key] for key in sorted(before_ids - after_ids)]
    updated = [
        {"id": key, "before": before[key], "after": after[key]}
        for key in sorted(before_ids & after_ids)
        if state(before[key]) != state(after[key])
    ]
    return added, removed, updated


def diff_graphs(before: Graph, after: Graph) -> dict[str, Any]:
    before_nodes = {key: node.to_dict() for key, node in before.nodes.items()}
    after_nodes = {key: node.to_dict() for key, node in after.nodes.items()}
    before_edges = {key: edge.to_dict() for key, edge in before.edges.items()}
    after_edges = {key: edge.to_dict() for key, edge in after.edges.items()}
    added_nodes, removed_nodes, updated_nodes = _diff_records(before_nodes, after_nodes, _node_state)
    added_edges, removed_edges, updated_edges = _diff_records(before_edges, after_edges)
    return {
        "added_nodes": added_nodes,
        "removed_nodes": removed_nodes,
        "updated_nodes": updated_nodes,
        "added_edges": added_edges,
        "removed_edges": removed_edges,
        "updated_edges": updated_edges,
    }
