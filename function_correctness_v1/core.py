from __future__ import annotations

import hashlib
from collections import defaultdict, deque
from typing import Any

from simple_boundary_mvp.graph import Graph, Node


PRODUCTION_CALLABLE_TYPES = {"FUNCTION", "METHOD"}
TEST_DEPENDENCY_NODE_TYPES = PRODUCTION_CALLABLE_TYPES | {"TEST_CASE", "VARIABLE"}
TEST_DEPENDENCY_EDGE_TYPES = {"CALLS", "USES"}


def _is_direct_call(edge_type: str, origin: str) -> bool:
    return edge_type == "CALLS" and origin == "DIRECT"


def _test_file_paths(*graphs: Graph) -> set[str]:
    return {
        node.attrs["path"]
        for graph in graphs
        for node in graph.nodes.values()
        if node.type == "FILE" and node.attrs.get("role") == "TEST"
    }


def _is_production(node: Node, test_paths: set[str]) -> bool:
    return node.type in PRODUCTION_CALLABLE_TYPES and node.attrs.get("path") not in test_paths


def _is_test_dependency(node: Node, test_paths: set[str]) -> bool:
    return node.type in TEST_DEPENDENCY_NODE_TYPES and node.attrs.get("path") in test_paths


def _node_summary(node: Node, after: Graph) -> dict[str, Any]:
    attrs = node.attrs
    result = {
        "id": node.id,
        "type": node.type,
        "name": attrs.get("qualified_name", attrs.get("name", node.id)),
        "path": attrs.get("path"),
        "exists_after": node.id in after.nodes,
    }
    if "signature" in attrs:
        result["signature"] = attrs["signature"]
    return result


def _collect_seeds(
    before: Graph,
    after: Graph,
    delta: dict[str, Any],
    test_paths: set[str],
) -> dict[str, set[str]]:
    catalog = before.nodes | after.nodes
    seeds: dict[str, set[str]] = defaultdict(set)

    for item in delta["updated_nodes"]:
        node = catalog.get(item["id"])
        if node and _is_production(node, test_paths):
            seeds[node.id].add("UPDATED")

    for item in delta["removed_nodes"]:
        node = before.nodes.get(item["id"])
        if node and _is_production(node, test_paths):
            seeds[node.id].add("REMOVED")

    edge_groups = (
        ("CALL_ADDED", delta["added_edges"]),
        ("CALL_REMOVED", delta["removed_edges"]),
        ("CALL_UPDATED", (item["after"] for item in delta["updated_edges"])),
    )
    for change, edges in edge_groups:
        for edge in edges:
            if not _is_direct_call(edge["type"], edge["origin"]):
                continue
            source = before.nodes.get(edge["source"])
            if source and _is_production(source, test_paths):
                seeds[source.id].add(change)

    return seeds


def _reverse_calls(after: Graph, delta: dict[str, Any]) -> dict[str, dict[str, set[str]]]:
    added_ids = {edge["id"] for edge in delta["added_edges"]}
    updated_ids = {edge["id"] for edge in delta["updated_edges"]}
    reverse: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    for edge in after.edges.values():
        if not _is_direct_call(edge.type, edge.origin):
            continue
        state = "ADDED" if edge.id in added_ids else "UPDATED" if edge.id in updated_ids else "CURRENT"
        reverse[edge.target][edge.source].add(state)

    for removed_edge in delta["removed_edges"]:
        if _is_direct_call(removed_edge["type"], removed_edge["origin"]):
            reverse[removed_edge["target"]][removed_edge["source"]].add("REMOVED")

    return reverse


def _test_dependency_graph(
    after: Graph,
    delta: dict[str, Any],
    catalog: dict[str, Node],
    test_paths: set[str],
) -> tuple[dict[str, set[str]], set[str]]:
    forward: dict[str, set[str]] = defaultdict(set)

    def add_edge(source_id: str, target_id: str, edge_type: str, origin: str) -> None:
        if edge_type not in TEST_DEPENDENCY_EDGE_TYPES or origin != "DIRECT":
            return
        source, target = catalog[source_id], catalog[target_id]
        if _is_test_dependency(source, test_paths) and _is_test_dependency(target, test_paths):
            forward[source_id].add(target_id)

    for edge in after.edges.values():
        add_edge(edge.source, edge.target, edge.type, edge.origin)
    for edge in delta["removed_edges"]:
        add_edge(edge["source"], edge["target"], edge["type"], edge["origin"])

    changed = set()
    for items in (delta["added_nodes"], delta["removed_nodes"], delta["updated_nodes"]):
        for item in items:
            node = catalog[item["id"]]
            if _is_test_dependency(node, test_paths):
                changed.add(node.id)

    edge_groups = (
        delta["added_edges"],
        delta["removed_edges"],
        (item["after"] for item in delta["updated_edges"]),
    )
    for edges in edge_groups:
        for edge in edges:
            if edge["type"] not in TEST_DEPENDENCY_EDGE_TYPES or edge["origin"] != "DIRECT":
                continue
            source = catalog[edge["source"]]
            if _is_test_dependency(source, test_paths):
                changed.add(source.id)

    return forward, changed


def _reaches_changed_dependency(
    test_id: str,
    forward: dict[str, set[str]],
    changed: set[str],
) -> bool:
    queue = deque([test_id])
    visited = {test_id}
    while queue:
        current = queue.popleft()
        if current in changed:
            return True
        for dependency_id in forward.get(current, ()):
            if dependency_id not in visited:
                visited.add(dependency_id)
                queue.append(dependency_id)
    return False


def _fingerprint_changed(node_id: str, before: Graph, after: Graph) -> bool:
    old = before.nodes.get(node_id)
    new = after.nodes.get(node_id)
    if old is None or new is None:
        return True
    return old.attrs.get("fingerprint") != new.attrs.get("fingerprint")


def _test_change(
    node_id: str,
    before: Graph,
    after: Graph,
) -> str:
    old = before.nodes.get(node_id)
    new = after.nodes.get(node_id)
    if old is None:
        return "ADDED"
    if new is None:
        return "REMOVED"
    if _fingerprint_changed(node_id, before, after):
        return "UPDATED"
    return "UNCHANGED"


def _pytest_selector(node: Node) -> str:
    qualified = node.attrs.get("qualified_name", node.attrs["name"])
    return f"{node.attrs['path']}::{'::'.join(qualified.split('.'))}"


def _route(seed_id: str, path: tuple[str, ...], states: tuple[tuple[str, ...], ...]) -> dict[str, Any]:
    return {
        "changed_function_id": seed_id,
        "distance": len(path) - 1,
        "path": list(path),
        "edge_states": [list(item) for item in states],
    }


def _walk_callers(
    seed_id: str,
    reverse: dict[str, dict[str, set[str]]],
    catalog: dict[str, Node],
    before: Graph,
    test_paths: set[str],
) -> tuple[list[tuple[Node, dict[str, Any]]], list[tuple[Node, dict[str, Any]]]]:
    functions: list[tuple[Node, dict[str, Any]]] = []
    tests: list[tuple[Node, dict[str, Any]]] = []
    queue: deque[tuple[str, tuple[str, ...], tuple[tuple[str, ...], ...]]] = deque(
        [(seed_id, (seed_id,), ())],
    )
    visited = {seed_id}

    while queue:
        current, path, edge_states = queue.popleft()
        for caller_id, states in sorted(reverse.get(current, {}).items()):
            if caller_id in visited:
                continue
            visited.add(caller_id)
            caller = catalog[caller_id]
            next_path = (caller_id, *path)
            next_states = (tuple(sorted(states)), *edge_states)
            route = _route(seed_id, next_path, next_states)

            if caller.type == "TEST_CASE":
                tests.append((caller, route))
                continue
            if _is_production(caller, test_paths) and caller.id in before.nodes:
                functions.append((caller, route))
            queue.append((caller_id, next_path, next_states))

    return functions, tests


def _cache_key(node: Node, project: str) -> str:
    raw = f"{project}\0{node.id}\0{node.attrs.get('signature', '')}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def build_impact_plan(
    before: Graph,
    after: Graph,
    delta: dict[str, Any],
    cached_tests: list[dict[str, Any]] | None = None,
    cache_warnings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an upstream impact and regression-test plan from existing graph artifacts."""
    test_paths = _test_file_paths(before, after)
    catalog = before.nodes | after.nodes
    seeds = _collect_seeds(before, after, delta, test_paths)
    reverse = _reverse_calls(after, delta)
    dependency_forward, changed_dependencies = _test_dependency_graph(
        after, delta, catalog, test_paths,
    )
    content_seed_ids = {
        node_id
        for node_id, changes in seeds.items()
        if changes & {"UPDATED", "REMOVED"}
    }

    affected: dict[str, dict[str, Any]] = {}
    test_candidates: dict[str, dict[str, Any]] = {}

    for seed_id in sorted(seeds):
        functions, tests = _walk_callers(
            seed_id,
            reverse,
            catalog,
            before,
            test_paths,
        )
        for node, route in functions:
            if node.id in content_seed_ids:
                continue
            item = affected.setdefault(node.id, {
                **_node_summary(node, after),
                "minimum_distance": route["distance"],
                "changed_function_ids": set(),
                "impact_paths": [],
            })
            item["minimum_distance"] = min(item["minimum_distance"], route["distance"])
            item["changed_function_ids"].add(seed_id)
            item["impact_paths"].append(route)

        for node, route in tests:
            item = test_candidates.setdefault(node.id, {
                **_node_summary(node, after),
                "kind": "EXISTING",
                "selector": _pytest_selector(node),
                "impact_paths": [],
            })
            item["impact_paths"].append(route)

    for node_id, item in test_candidates.items():
        change = _test_change(node_id, before, after)
        if change == "UNCHANGED" and _reaches_changed_dependency(
            node_id, dependency_forward, changed_dependencies,
        ):
            change = "UPDATED"
        item["test_change"] = change

    selected = {
        node_id: item
        for node_id, item in test_candidates.items()
        if item["test_change"] == "UNCHANGED"
    }
    excluded = {
        node_id: item
        for node_id, item in test_candidates.items()
        if item["test_change"] != "UNCHANGED"
    }

    changed = []
    for node_id, kinds in sorted(seeds.items()):
        node = catalog[node_id]
        changed.append({
            **_node_summary(node, after),
            "changes": sorted(kinds),
        })

    for item in affected.values():
        item["changed_function_ids"] = sorted(item["changed_function_ids"])
        item["impact_paths"].sort(key=lambda route: (route["distance"], route["changed_function_id"]))
    for item in test_candidates.values():
        item["impact_paths"].sort(key=lambda route: (route["distance"], route["changed_function_id"]))

    target_ids = {
        node_id for node_id in seeds if node_id in after.nodes
    } | {
        node_id for node_id, item in affected.items() if item["exists_after"]
    }
    # Coverage describes what the selected test can execute in the after tree;
    # removed edges remain useful for impact paths but must not count as coverage.
    forward = defaultdict(set)
    for edge in after.edges.values():
        if _is_direct_call(edge.type, edge.origin):
            forward[edge.source].add(edge.target)
    covered_ids: set[str] = set()
    for test in selected.values():
        if test["kind"] != "EXISTING":
            continue
        queue = deque([test["id"]])
        visited = {test["id"]}
        while queue:
            current = queue.popleft()
            for callee_id in forward.get(current, ()):
                if callee_id in visited:
                    continue
                visited.add(callee_id)
                if callee_id in target_ids:
                    covered_ids.add(callee_id)
                queue.append(callee_id)

    stale_cached_tests = list(cache_warnings or [])
    for test in cached_tests or []:
        target_id = test["target_symbol_id"]
        if target_id not in target_ids:
            continue
        target = after.nodes[target_id]
        if test["target_signature"] != target.attrs.get("signature"):
            stale_cached_tests.append({
                "id": test["id"],
                "target_symbol_id": target_id,
                "reason": "TARGET_SIGNATURE_CHANGED",
            })
            continue
        if test["id"] in selected or test["id"] in excluded:
            stale_cached_tests.append({
                "id": test["id"],
                "target_symbol_id": target_id,
                "reason": "ID_COLLIDES_WITH_EXISTING_TEST",
            })
            continue
        selected[test["id"]] = {
            "id": test["id"],
            "kind": "CACHED_GENERATED",
            "target_symbol_id": target_id,
            "selector": test["selector"],
            "oracle_source": test["oracle_source"],
            "impact_paths": [],
        }
        covered_ids.add(target_id)

    generation_tasks = []
    project = after.metadata.get("project_name", before.metadata.get("project_name", "root"))
    for target_id in sorted(target_ids - covered_ids):
        node = after.nodes[target_id]
        related = [target_id] if target_id in seeds else affected[target_id]["changed_function_ids"]
        key = _cache_key(node, project)
        generation_tasks.append({
            "target": _node_summary(node, after),
            "related_changed_function_ids": related,
            "reason": "NO_UNCHANGED_EXISTING_OR_CACHED_TEST",
            "cache_key": key,
            "suggested_test_file": f"tests/test_{key}.py",
        })

    removed_without_internal_caller = [
        seed_id
        for seed_id, kinds in seeds.items()
        if "REMOVED" in kinds
        and not any(
            caller_id in before.nodes
            and _is_production(catalog[caller_id], test_paths)
            for caller_id in reverse.get(seed_id, {})
        )
    ]
    limitations = []
    unresolved_before = before.metadata.get("unresolved_calls", 0)
    unresolved_after = after.metadata.get("unresolved_calls", 0)
    if unresolved_before or unresolved_after:
        limitations.append({
            "kind": "UNRESOLVED_CALLS",
            "before": unresolved_before,
            "after": unresolved_after,
        })
    if removed_without_internal_caller:
        limitations.append({
            "kind": "REMOVED_WITHOUT_PRODUCTION_CALLER",
            "function_ids": sorted(removed_without_internal_caller),
        })

    affected_items = sorted(affected.values(), key=lambda item: (item["minimum_distance"], item["id"]))
    selected_items = sorted(selected.values(), key=lambda item: item["id"])
    excluded_items = sorted(excluded.values(), key=lambda item: item["id"])
    return {
        "schema_version": 1,
        "inputs": {
            "project": after.metadata.get("project_name", before.metadata.get("project_name")),
            "graph_before_hash": before.content_hash(),
            "graph_after_hash": after.content_hash(),
        },
        "summary": {
            "changed_functions": len(changed),
            "affected_functions": len(affected_items),
            "selected_tests": len(selected_items),
            "excluded_changed_tests": len(excluded_items),
            "generation_tasks": len(generation_tasks),
        },
        "changed_functions": changed,
        "affected_functions": affected_items,
        "selected_tests": selected_items,
        "excluded_tests": excluded_items,
        "stale_cached_tests": stale_cached_tests,
        "generation_tasks": generation_tasks,
        "limitations": limitations,
    }
