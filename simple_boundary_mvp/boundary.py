"""Build and evaluate risk-graded task boundaries through a small JSON DSL."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from graph import (
    BOUNDARY_EDGE_TYPES,
    Graph,
    Node,
    PROGRAM_EDGE_TYPES,
    PROGRAM_NODE_TYPES,
    stable_hash,
)

if TYPE_CHECKING:
    from llm_client import LLMClient


RISK_LEVELS = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
SCHEMA_VERSION = "2.0"
DSL_PROTOCOL = "BOUNDARY_GRAPH_DSL_V2"
LLM_NODE_TYPES = {"SCOPE_SET", "BOUNDARY_RULE"}
LLM_EDGE_SIGNATURES = {
    "HAS_RULE": ("BOUNDARY_SPEC", "BOUNDARY_RULE"),
    "APPLIES_TO": ("BOUNDARY_RULE", "SCOPE_SET"),
    "SOURCE_SCOPE": ("BOUNDARY_RULE", "SCOPE_SET"),
    "TARGET_SCOPE": ("BOUNDARY_RULE", "SCOPE_SET"),
    "SCOPE_ROOT": ("SCOPE_SET", "PROGRAM"),
}
REGION_MODES = {"ALLOW_INSIDE", "DENY_INSIDE"}
RELATION_MODES = {"ALLOW_TARGETS", "DENY_MATCH"}
NODE_ACTIONS = {"UPDATE", "REMOVE"}
RELATION_ACTIONS = {"ADD", "REMOVE", "UPDATE"}
RELATION_ORIGINS = {"DIRECT", "DECLARED", "PROJECTED", "DERIVED", "INFERRED", "ANY"}
RELATION_LEVELS = {"SYMBOL", "FILE", "MODULE", "ANY"}
RELATION_SIGNATURES = {
    "CALLS": {("DIRECT", "SYMBOL"), ("PROJECTED", "FILE"), ("PROJECTED", "MODULE")},
    "IMPORTS": {("DECLARED", "FILE")},
    "DEPENDS_ON": {("PROJECTED", "MODULE")},
    "INHERITS": {("DIRECT", "SYMBOL"), ("PROJECTED", "FILE"), ("PROJECTED", "MODULE")},
    "USES": {("DIRECT", "SYMBOL"), ("PROJECTED", "FILE"), ("PROJECTED", "MODULE")},
    "TESTS": {("DERIVED", "SYMBOL"), ("PROJECTED", "FILE"), ("PROJECTED", "MODULE")},
    "CONFIGURES": {("INFERRED", "FILE")},
}
CHECKED_NODE_TYPES = {"FILE", "CLASS", "FUNCTION", "METHOD", "TEST_CASE", "VARIABLE"}
QUERY_OPS = {"graph.list_dir", "graph.find_nodes", "graph.get_node", "graph.get_edges"}
BOUNDARY_WRITE_OPS = {
    "boundary.add_node", "boundary.add_edge",
    "boundary.remove_node", "boundary.remove_edge",
    "boundary.finish",
}
MAX_DSL_TURNS = 16
MAX_WRITE_BATCH = 8
MAX_QUERY_RESULT_CHARS = 10_000
MAX_QUERY_TOTAL_CHARS = 50_000
MAX_QUERY_MEMORY_CHARS = 12_000
MAX_QUERY_MEMORY_ITEMS = 5
CONFIDENCE_THRESHOLD = 0.6
ALIAS_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


@dataclass(slots=True)
class CompiledBoundary:
    overlay: Graph
    region_rules: list[dict[str, Any]]
    relation_rules: list[dict[str, Any]]
    errors: list[str]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _string_list(value: Any, allowed: set[str], field: str) -> tuple[list[str], str | None]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        return [], f"{field} must be a non-empty string array"
    values = sorted(set(value))
    unknown = set(values) - allowed
    return ([], f"unknown {field}: {sorted(unknown)}") if unknown else (values, None)


def _rule_attrs(attrs: Any) -> tuple[dict[str, Any], str | None]:
    if not isinstance(attrs, dict):
        return {}, "BOUNDARY_RULE attrs must be an object"
    kind = str(attrs.get("kind", ""))
    risk = str(attrs.get("risk", ""))
    reason = str(attrs.get("reason", "")).strip()
    if risk not in RISK_LEVELS or risk == "NONE":
        return {}, "risk must be LOW, MEDIUM, HIGH, or CRITICAL"
    if not reason:
        return {}, "reason must be non-empty"
    common = {"kind": kind, "risk": risk, "reason": reason}
    if label := str(attrs.get("label", "")).strip():
        common["label"] = label

    if kind == "REGION":
        mode = str(attrs.get("mode", ""))
        if mode not in REGION_MODES:
            return {}, f"REGION mode must be one of {sorted(REGION_MODES)}"
        operations, error = _string_list(attrs.get("operations"), NODE_ACTIONS, "operations")
        if error:
            return {}, error
        return {**common, "mode": mode, "operations": operations}, None

    if kind == "RELATION":
        mode = str(attrs.get("mode", ""))
        if mode not in RELATION_MODES:
            return {}, f"RELATION mode must be one of {sorted(RELATION_MODES)}"
        fields = (
            ("actions", RELATION_ACTIONS),
            ("edge_types", PROGRAM_EDGE_TYPES),
            ("origins", RELATION_ORIGINS),
            ("levels", RELATION_LEVELS),
        )
        result = {**common, "mode": mode}
        for field, allowed in fields:
            result[field], error = _string_list(attrs.get(field), allowed, field)
            if error:
                return {}, error
        for field in ("origins", "levels"):
            if "ANY" in result[field]:
                result[field] = ["ANY"]
        live = {
            (edge_type, origin, level)
            for edge_type in result["edge_types"]
            for origin, level in RELATION_SIGNATURES[edge_type]
            if (result["origins"] == ["ANY"] or origin in result["origins"])
            and (result["levels"] == ["ANY"] or level in result["levels"])
        }
        if not live:
            return {}, "relation rule cannot match any edge produced by the current graph builder"
        if any(not any(item[0] == edge_type for item in live) for edge_type in result["edge_types"]):
            return {}, "at least one edge_type has no valid origin/level combination"
        for origin in result["origins"]:
            if origin != "ANY" and not any(item[1] == origin for item in live):
                return {}, f"origin {origin} is incompatible with the selected edge types and levels"
        for level in result["levels"]:
            if level != "ANY" and not any(item[2] == level for item in live):
                return {}, f"level {level} is incompatible with the selected edge types and origins"
        return result, None
    return {}, "kind must be REGION or RELATION"


class BoundarySession:
    """Read a program graph and incrementally build only its boundary overlay."""

    def __init__(self, task: str, program_graph: Graph):
        self.task = task
        self.program_graph = program_graph
        self.graph_hash = program_graph.content_hash()
        self.task_hash = _sha256(task)
        self.task_id = "task:" + stable_hash(self.task_hash)
        self.spec_id = "boundary_spec:" + stable_hash(self.task_hash, self.graph_hash)
        self.overlay = Graph({"view": "BOUNDARY_VIEW", "program_graph_hash": self.graph_hash})
        self.overlay.add_node(Node(self.task_id, "TASK", None, {
            "text": task.strip(), "task_hash": self.task_hash,
        }))
        self.overlay.add_node(Node(self.spec_id, "BOUNDARY_SPEC", self.task_id, {
            "task_hash": self.task_hash,
            "program_graph_hash": self.graph_hash,
            "status": "BUILDING",
        }))
        self.overlay.add_edge(self.task_id, self.spec_id, "DEFINES_BOUNDARY", "DECLARED")
        self.aliases = {"task": self.task_id, "spec": self.spec_id}
        self.commands: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.discovered: dict[str, dict[str, Any]] = {}
        self.query_observations: list[dict[str, Any]] = []
        self.has_program_query = False
        self.query_chars = 0
        self.frozen = False
        self.confidence = 0.0
        self.reasons: list[str] = []

    def _resolve(self, ref: Any) -> str | None:
        value = str(ref or "")
        if value.startswith("$"):
            return self.aliases.get(value[1:])
        if value in self.program_graph.nodes or value in self.overlay.nodes:
            return value
        return None

    def _alias(self, value: Any) -> tuple[str, str | None]:
        alias = str(value or "")
        alias = alias[1:] if alias.startswith("$") else alias
        if not ALIAS_PATTERN.fullmatch(alias):
            return "", "alias must match [A-Za-z][A-Za-z0-9_-]{0,63}"
        if alias in self.aliases:
            return "", f"alias already exists: {alias}"
        return alias, None

    def _remember(self, result: dict[str, Any]) -> None:
        items = []
        if isinstance(result.get("item"), dict):
            items.append(result["item"])
        items.extend(item for item in result.get("items", []) if isinstance(item, dict))
        for item in items:
            if "id" in item and item.get("type") in PROGRAM_NODE_TYPES:
                self.discovered[item["id"]] = item
        while len(self.discovered) > 80:
            del self.discovered[next(iter(self.discovered))]

    def _remember_query(self, command: dict[str, Any], result: dict[str, Any]) -> None:
        self.query_observations.append({
            "command": dict(command),
            "result": result,
        })
        while len(self.query_observations) > MAX_QUERY_MEMORY_ITEMS or len(json.dumps(
            self.query_observations, ensure_ascii=False,
        )) > MAX_QUERY_MEMORY_CHARS:
            self.query_observations.pop(0)

    def _graph_query(self, op: str, command: dict[str, Any]) -> dict[str, Any]:
        params = {key: value for key, value in command.items() if key != "op"}
        if op == "graph.list_dir":
            result = self.program_graph.query("list_dir", **params)
        elif op == "graph.find_nodes":
            result = self.program_graph.query("find_nodes", **params)
        elif op == "graph.get_node":
            ref = params.get("node_id")
            node_id = self._resolve(ref)
            if node_id is None:
                result = {"action": "get_node", "error": f"unknown node or alias: {ref}"}
            elif node_id in self.program_graph.nodes:
                result = self.program_graph.query("get_node", node_id=node_id)
            else:
                result = {"action": "get_node", "item": self.overlay._node_summary(self.overlay.nodes[node_id])}
        else:
            ref = params.pop("node_id", None)
            node_id = self._resolve(ref)
            direction = str(params.get("direction", "both"))
            edge_types = params.get("edge_types")
            if node_id is None:
                result = {"action": "get_edges", "error": f"unknown node or alias: {ref}"}
            elif direction not in {"in", "out", "both"}:
                result = {"action": "get_edges", "error": "direction must be in, out, or both"}
            elif edge_types is not None and (
                not isinstance(edge_types, list)
                or not all(isinstance(item, str) for item in edge_types)
            ):
                result = {"action": "get_edges", "error": "edge_types must be a string array"}
            elif edge_types is not None and (
                unknown := set(edge_types) - PROGRAM_EDGE_TYPES - BOUNDARY_EDGE_TYPES
            ):
                result = {"action": "get_edges", "error": f"unknown edge_types: {sorted(unknown)}"}
            elif node_id in self.program_graph.nodes:
                requested = set(edge_types or [])
                program_types = sorted(requested & PROGRAM_EDGE_TYPES)
                if requested and not program_types:
                    window = Graph._query_window(params)
                    if isinstance(window, str):
                        result = {"action": "get_edges", "error": window}
                    else:
                        result = Graph._page("get_edges", [], *window, node_id=node_id)
                else:
                    program_params = dict(params)
                    if requested:
                        program_params["edge_types"] = program_types
                    result = self.program_graph.query("get_edges", node_id=node_id, **program_params)
                if "error" not in result:
                    result["boundary_edges"] = self._overlay_edge_page(node_id, params)
            else:
                result = self._overlay_edge_page(node_id, params)
        if "error" not in result:
            result_chars = len(json.dumps(result, ensure_ascii=False))
            if result_chars > MAX_QUERY_RESULT_CHARS:
                return {"ok": False, "error": "query result too large; use a lower limit"}
            if self.query_chars + result_chars > MAX_QUERY_TOTAL_CHARS:
                return {"ok": False, "error": "query budget exhausted; finish the boundary"}
            self.query_chars += result_chars
            item = result.get("item")
            items = result.get("items", [])
            self.has_program_query |= (
                isinstance(item, dict) and item.get("type") in PROGRAM_NODE_TYPES
            ) or any(
                isinstance(row, dict)
                and row.get("type") in PROGRAM_NODE_TYPES | PROGRAM_EDGE_TYPES
                for row in items
            )
            self._remember(result)
            self._remember_query(command, result)
            return {"ok": True, **result}
        return {"ok": False, **result}

    def _overlay_edge_page(self, node_id: str, params: dict[str, Any]) -> dict[str, Any]:
        window = Graph._query_window(params)
        if isinstance(window, str):
            return {"action": "get_edges", "error": window}
        requested = set(params.get("edge_types") or [])
        if requested and not requested & BOUNDARY_EDGE_TYPES:
            rows = []
        else:
            rows = self._overlay_edges(node_id, params)
        return Graph._page("get_edges", rows, *window, node_id=node_id)

    def _overlay_edges(self, node_id: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        direction = str(params.get("direction", "both"))
        types = params.get("edge_types", params.get("types", []))
        wanted = set(types) & BOUNDARY_EDGE_TYPES if isinstance(types, list) else set()
        rows = []
        for edge in self.overlay.edges.values():
            if direction == "in" and edge.target != node_id:
                continue
            if direction == "out" and edge.source != node_id:
                continue
            if direction == "both" and node_id not in {edge.source, edge.target}:
                continue
            if wanted and edge.type not in wanted:
                continue
            rows.append(edge.to_dict())
        return sorted(rows, key=lambda item: item["id"])

    def _add_node(self, command: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        alias, error = self._alias(command.get("alias"))
        node_type = str(command.get("type", ""))
        if error:
            return {"ok": False, "error": error}, None
        if node_type not in LLM_NODE_TYPES:
            return {
                "ok": False,
                "error": f"LLM may create only {sorted(LLM_NODE_TYPES)}; program graph is read-only",
            }, None
        attrs = command.get("attrs", {})
        if node_type == "BOUNDARY_RULE":
            attrs, error = _rule_attrs(attrs)
            if error:
                return {"ok": False, "error": error}, None
        elif not isinstance(attrs, dict):
            return {"ok": False, "error": "SCOPE_SET attrs must be an object"}, None
        else:
            attrs = {
                key: str(attrs[key]).strip() for key in ("label", "description")
                if key in attrs and str(attrs[key]).strip()
            }
        prefix = "scope" if node_type == "SCOPE_SET" else "boundary_rule"
        node_id = f"{prefix}:" + stable_hash(self.spec_id, alias)
        self.overlay.add_node(Node(node_id, node_type, self.spec_id, attrs))
        self.aliases[alias] = node_id
        normalized = {"op": "boundary.add_node", "alias": alias, "type": node_type, "attrs": attrs}
        return {"ok": True, "id": node_id, "ref": f"${alias}", "type": node_type}, normalized

    def _add_edge(self, command: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        source_ref, target_ref = command.get("source"), command.get("target")
        source, target = self._resolve(source_ref), self._resolve(target_ref)
        edge_type = str(command.get("type", ""))
        if source is None or target is None:
            return {"ok": False, "error": "source and target must reference existing nodes or aliases"}, None
        signature = LLM_EDGE_SIGNATURES.get(edge_type)
        if signature is None:
            return {
                "ok": False,
                "error": f"LLM may create only boundary edges {sorted(LLM_EDGE_SIGNATURES)}",
            }, None
        # Program references are copied into the overlay after their first use, but remain program endpoints.
        source_type = "PROGRAM" if source in self.program_graph.nodes else self.overlay.nodes[source].type
        target_type = "PROGRAM" if target in self.program_graph.nodes else self.overlay.nodes[target].type
        if (source_type, target_type) != signature:
            return {
                "ok": False,
                "error": f"invalid {edge_type} signature: {source_type} -> {target_type}",
            }, None
        if edge_type == "HAS_RULE" and source != self.spec_id:
            return {"ok": False, "error": "HAS_RULE must start at $spec"}, None
        if edge_type in {"APPLIES_TO", "SOURCE_SCOPE", "TARGET_SCOPE"}:
            kind = self.overlay.nodes[source].attrs["kind"]
            expected = "REGION" if edge_type == "APPLIES_TO" else "RELATION"
            if kind != expected:
                return {
                    "ok": False,
                    "error": f"{edge_type} requires a {expected} boundary rule",
                }, None
            if edge_type == "APPLIES_TO" and "project:root" in self._scope_roots(target):
                return {"ok": False, "error": "REGION scope cannot contain project:root"}, None
        if edge_type in {"HAS_RULE", "APPLIES_TO", "SOURCE_SCOPE", "TARGET_SCOPE"} and self._edges(
            source=source if edge_type != "HAS_RULE" else None,
            target=target if edge_type == "HAS_RULE" else None,
            edge_type=edge_type,
        ):
            return {"ok": False, "error": f"{edge_type} is singular for this boundary endpoint"}, None
        if edge_type == "SCOPE_ROOT":
            if target not in self.program_graph.nodes:
                return {"ok": False, "error": "SCOPE_ROOT target must be an existing program node"}, None
        if self._edges(source=source, target=target, edge_type=edge_type):
            return {"ok": False, "error": f"duplicate boundary edge: {source} -[{edge_type}]-> {target}"}, None
        if edge_type == "SCOPE_ROOT":
            if target not in self.overlay.nodes:
                program_node = self.program_graph.nodes[target]
                self.overlay.add_node(Node(target, program_node.type, None, {
                    **self.program_graph._node_summary(program_node),
                    "program_owner": program_node.owner,
                    "read_only_reference": True,
                }))
        edge = self.overlay.add_edge(source, target, edge_type, "DECLARED")
        normalized = {
            "op": "boundary.add_edge",
            "source": str(source_ref),
            "type": edge_type,
            "target": str(target_ref),
        }
        return {"ok": True, "id": edge.id, "type": edge_type}, normalized

    def _remove_edge(self, command: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        source_ref, target_ref = command.get("source"), command.get("target")
        source, target = self._resolve(source_ref), self._resolve(target_ref)
        edge_type = str(command.get("type", ""))
        if source is None or target is None:
            return {"ok": False, "error": "source and target must reference existing nodes or aliases"}, None
        if edge_type not in LLM_EDGE_SIGNATURES:
            return {"ok": False, "error": f"unknown removable boundary edge type: {edge_type}"}, None
        matches = self._edges(source=source, target=target, edge_type=edge_type)
        if len(matches) != 1:
            return {"ok": False, "error": "boundary.remove_edge must match exactly one edge"}, None
        edge = matches[0]
        del self.overlay.edges[edge.id]
        self.overlay._invalidate_indexes()
        normalized = {
            "op": "boundary.remove_edge",
            "source": str(source_ref),
            "type": edge_type,
            "target": str(target_ref),
        }
        return {"ok": True, "removed_id": edge.id}, normalized

    def _remove_node(self, command: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        ref = command.get("ref")
        node_id = self._resolve(ref)
        if node_id is None or node_id not in self.overlay.nodes:
            return {"ok": False, "error": "ref must identify an existing boundary node"}, None
        if self.overlay.nodes[node_id].type not in LLM_NODE_TYPES:
            return {"ok": False, "error": "only LLM-created boundary nodes can be removed"}, None
        removed_edges = sum(
            edge.source == node_id or edge.target == node_id
            for edge in self.overlay.edges.values()
        )
        self.overlay.remove_nodes([node_id])
        for alias, value in list(self.aliases.items()):
            if value == node_id:
                del self.aliases[alias]
        normalized = {"op": "boundary.remove_node", "ref": str(ref)}
        return {"ok": True, "removed_id": node_id, "removed_edges": removed_edges}, normalized

    def _edges(self, *, source: str | None = None, target: str | None = None,
               edge_type: str | None = None) -> list[Any]:
        return [
            edge for edge in self.overlay.edges.values()
            if (source is None or edge.source == source)
            and (target is None or edge.target == target)
            and (edge_type is None or edge.type == edge_type)
        ]

    def _scope_roots(self, scope_id: str) -> list[str]:
        return sorted(edge.target for edge in self._edges(source=scope_id, edge_type="SCOPE_ROOT"))

    def _scope_members(self, scope_id: str) -> set[str]:
        return {
            node.id
            for node in self.program_graph.descendants(self._scope_roots(scope_id), include_roots=True)
        }

    def _validate_structure(self, confidence: Any, reasons: Any, require_query: bool) -> list[str]:
        errors = []
        if require_query and not self.has_program_query:
            errors.append("at least one successful program graph query is required")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            errors.append("confidence must be between 0 and 1")
        if not isinstance(reasons, list) or not reasons or not all(isinstance(item, str) and item.strip() for item in reasons):
            errors.append("reasons must be a non-empty string array")

        used_scopes: set[str] = set()
        covered_actions: set[str] = set()
        allow_tiers: dict[str, dict[str, set[str]]] = {
            action: {} for action in NODE_ACTIONS
        }
        rules = [node for node in self.overlay.nodes.values() if node.type == "BOUNDARY_RULE"]
        scopes = [node for node in self.overlay.nodes.values() if node.type == "SCOPE_SET"]
        if not rules:
            errors.append("at least one BOUNDARY_RULE is required")
        for rule in rules:
            if len(self._edges(source=self.spec_id, target=rule.id, edge_type="HAS_RULE")) != 1:
                errors.append(f"{rule.id} must have exactly one $spec HAS_RULE edge")
            if rule.attrs["kind"] == "REGION":
                links = self._edges(source=rule.id, edge_type="APPLIES_TO")
                if len(links) != 1:
                    errors.append(f"REGION {rule.id} must have exactly one APPLIES_TO edge")
                else:
                    used_scopes.add(links[0].target)
                    roots = self._scope_roots(links[0].target)
                    if "project:root" in roots:
                        errors.append(f"REGION {rule.id} cannot use project:root as a scope root")
                if self._edges(source=rule.id, edge_type="SOURCE_SCOPE") or self._edges(
                    source=rule.id, edge_type="TARGET_SCOPE"
                ):
                    errors.append(f"REGION {rule.id} cannot use relation scope edges")
                if rule.attrs["mode"] == "ALLOW_INSIDE":
                    covered_actions.update(rule.attrs["operations"])
                    if len(links) == 1:
                        members = self._scope_members(links[0].target)
                        for action in rule.attrs["operations"]:
                            allow_tiers[action].setdefault(rule.attrs["risk"], set()).update(members)
            else:
                source_links = self._edges(source=rule.id, edge_type="SOURCE_SCOPE")
                target_links = self._edges(source=rule.id, edge_type="TARGET_SCOPE")
                if len(source_links) != 1 or len(target_links) != 1:
                    errors.append(f"RELATION {rule.id} needs exactly one SOURCE_SCOPE and TARGET_SCOPE")
                else:
                    used_scopes.update((source_links[0].target, target_links[0].target))
                if self._edges(source=rule.id, edge_type="APPLIES_TO"):
                    errors.append(f"RELATION {rule.id} cannot use APPLIES_TO")
        if covered_actions != NODE_ACTIONS:
            errors.append("ALLOW_INSIDE region rules must cover both UPDATE and REMOVE")
        for scope in scopes:
            if not self._scope_roots(scope.id):
                errors.append(f"scope has no SCOPE_ROOT: {scope.id}")
            if scope.id not in used_scopes:
                errors.append(f"orphan scope: {scope.id}")

        # Rules at one risk level are alternative roots and form a union. Only the resulting
        # risk tiers are nested, so separate task branches never become accidental intersections.
        for action, tiers in allow_tiers.items():
            ordered = sorted(tiers, key=RISK_LEVELS.get)
            for inner_risk, outer_risk in zip(ordered, ordered[1:]):
                if not tiers[inner_risk] <= tiers[outer_risk]:
                    errors.append(
                        f"ALLOW_INSIDE {action} fence {inner_risk} must be inside {outer_risk} "
                        "after same-risk scopes are unioned"
                    )
        return errors

    def _resolve_scopes(self) -> None:
        for scope in (node for node in self.overlay.nodes.values() if node.type == "SCOPE_SET"):
            roots = self._scope_roots(scope.id)
            members = self._scope_members(scope.id)
            scope.attrs.update({
                "root_ids": roots,
                "resolved_count": len(members),
                "resolved_members_hash": stable_hash(*sorted(members), length=32),
                "program_graph_hash": self.graph_hash,
            })

    def _finish(self, command: dict[str, Any], require_query: bool) -> tuple[dict[str, Any], dict[str, Any] | None]:
        confidence, reasons = command.get("confidence"), command.get("reasons")
        errors = self._validate_structure(confidence, reasons, require_query)
        if errors:
            return {"ok": False, "errors": errors}, None
        self.confidence = float(confidence)
        self.reasons = [item.strip() for item in reasons]
        self._resolve_scopes()
        self.overlay.nodes[self.spec_id].attrs.update({
            "status": "FROZEN",
            "confidence": self.confidence,
            "reasons": self.reasons,
        })
        self.overlay.metadata.update({"task_id": self.task_id, "boundary_spec_id": self.spec_id})
        self.frozen = True
        normalized = {
            "op": "boundary.finish", "confidence": self.confidence, "reasons": self.reasons,
        }
        return {"ok": True, "status": "FROZEN", "boundary_spec_id": self.spec_id}, normalized

    def execute(self, command: dict[str, Any], *, replay: bool = False) -> dict[str, Any]:
        if not isinstance(command, dict):
            return {"ok": False, "error": "DSL command must be an object"}
        op = str(command.get("op", ""))
        if op in QUERY_OPS:
            result = self._graph_query(op, command)
        elif self.frozen:
            result = {"ok": False, "error": "boundary is frozen"}
        elif op == "boundary.add_node":
            result, normalized = self._add_node(command)
            if normalized:
                self.commands.append(normalized)
        elif op == "boundary.add_edge":
            result, normalized = self._add_edge(command)
            if normalized:
                self.commands.append(normalized)
        elif op == "boundary.remove_edge":
            result, normalized = self._remove_edge(command)
            if normalized:
                self.commands.append(normalized)
        elif op == "boundary.remove_node":
            result, normalized = self._remove_node(command)
            if normalized:
                self.commands.append(normalized)
        elif op == "boundary.finish":
            result, normalized = self._finish(command, require_query=not replay)
            if normalized:
                self.commands.append(normalized)
        else:
            result = {"ok": False, "error": f"unsupported DSL op: {op}"}
        self.history.append({"op": op, "ok": bool(result.get("ok")), "error": result.get("error")})
        return result

    def state(self) -> dict[str, Any]:
        reverse = {node_id: f"${alias}" for alias, node_id in self.aliases.items()}
        nodes = [
            {
                "ref": reverse.get(node.id, node.id),
                "type": node.type,
                "attrs": node.attrs,
            }
            for node in self.overlay.nodes.values()
            if node.type in LLM_NODE_TYPES
        ]
        edges = [
            {
                "source": reverse.get(edge.source, edge.source),
                "type": edge.type,
                "target": reverse.get(edge.target, edge.target),
            }
            for edge in self.overlay.edges.values()
            if edge.type in LLM_EDGE_SIGNATURES
        ]
        validation_errors = self._validate_structure(1.0, ["draft validation"], False)
        return {
            "nodes": nodes,
            "edges": edges,
            "discovered_program_nodes": list(self.discovered.values()),
            "query_observations": self.query_observations,
            "recent_commands": self.history[-12:],
            "ready_to_finish": not validation_errors,
            "validation_errors": validation_errors,
        }

    def compiled(self, errors: list[str] | None = None) -> CompiledBoundary:
        errors = list(errors or [])
        if not self.frozen:
            errors.append("boundary is not frozen")
        elif self.confidence < CONFIDENCE_THRESHOLD:
            errors.append("boundary confidence is too low")
        scope_members: dict[str, set[str]] = {}
        for scope in (node for node in self.overlay.nodes.values() if node.type == "SCOPE_SET"):
            roots = self._scope_roots(scope.id)
            scope_members[scope.id] = {
                node.id for node in self.program_graph.descendants(roots, include_roots=True)
            }
        region_rules, relation_rules = [], []
        for rule in (node for node in self.overlay.nodes.values() if node.type == "BOUNDARY_RULE"):
            if rule.attrs["kind"] == "REGION":
                links = self._edges(source=rule.id, edge_type="APPLIES_TO")
                if len(links) == 1:
                    region_rules.append({
                        "rule_id": rule.id,
                        **rule.attrs,
                        "scope_id": links[0].target,
                        "root_ids": self._scope_roots(links[0].target),
                        "members": scope_members.get(links[0].target, set()),
                    })
            else:
                sources = self._edges(source=rule.id, edge_type="SOURCE_SCOPE")
                targets = self._edges(source=rule.id, edge_type="TARGET_SCOPE")
                if len(sources) == len(targets) == 1:
                    relation_rules.append({
                        "rule_id": rule.id,
                        **rule.attrs,
                        "source_scope_id": sources[0].target,
                        "target_scope_id": targets[0].target,
                        "source_roots": self._scope_roots(sources[0].target),
                        "target_roots": self._scope_roots(targets[0].target),
                        "source_members": scope_members.get(sources[0].target, set()),
                        "target_members": scope_members.get(targets[0].target, set()),
                    })
        return CompiledBoundary(
            self.overlay,
            region_rules,
            relation_rules,
            list(dict.fromkeys(errors)),
        )


def _parse_command(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    command = json.loads(cleaned)
    if not isinstance(command, dict):
        raise ValueError("DSL command must be a JSON object")
    return command


def _execute_request(session: BoundarySession, request: dict[str, Any]) -> dict[str, Any]:
    if request.get("op") != "boundary.batch":
        return session.execute(request)
    commands = request.get("commands")
    if not isinstance(commands, list) or not 1 <= len(commands) <= MAX_WRITE_BATCH:
        return {"ok": False, "error": f"boundary.batch commands must contain 1..{MAX_WRITE_BATCH} items"}
    if not all(isinstance(command, dict) and command.get("op") in BOUNDARY_WRITE_OPS for command in commands):
        return {"ok": False, "error": "boundary.batch accepts boundary write commands only; graph queries are atomic"}
    finish_positions = [index for index, command in enumerate(commands) if command.get("op") == "boundary.finish"]
    if finish_positions and finish_positions != [len(commands) - 1]:
        return {"ok": False, "error": "boundary.finish may appear only once as the last batch command"}

    snapshot = (
        deepcopy(session.overlay),
        session.aliases.copy(),
        session.commands.copy(),
        session.history.copy(),
        session.frozen,
        session.confidence,
        session.reasons.copy(),
    )
    results = []
    for command in commands:
        result = session.execute(command)
        results.append({"command": command, "result": result})
        if not result.get("ok"):
            (
                session.overlay,
                session.aliases,
                session.commands,
                session.history,
                session.frozen,
                session.confidence,
                session.reasons,
            ) = snapshot
            session.history.append({"op": "boundary.batch", "ok": False, "error": "batch rolled back"})
            break
    ok = len(results) == len(commands) and all(item["result"].get("ok") for item in results)
    return {
        "ok": ok,
        "applied_count": len(commands) if ok else 0,
        "rolled_back": not ok,
        "results": results,
    }


def _system_prompt() -> str:
    return f"""You build a risk-graded boundary before seeing a candidate patch. Return exactly one JSON DSL request per response.

Read-only program graph commands:
{{"op":"graph.list_dir","node_id":"project:root","node_types":["MODULE","FILE"],"limit":25,"offset":0}}
{{"op":"graph.find_nodes","query":"name","node_types":["FILE","FUNCTION","METHOD"],"owner_id":"module:id","recursive":true,"limit":25,"offset":0}}
{{"op":"graph.get_node","node_id":"existing-id-or-$boundary_alias"}}
{{"op":"graph.get_edges","node_id":"existing-id-or-$boundary_alias","direction":"in|out|both","edge_types":["CALLS","IMPORTS"],"limit":25,"offset":0}}

Boundary-only writes:
{{"op":"boundary.add_node","alias":"scope_name","type":"SCOPE_SET","attrs":{{"label":"..."}}}}
{{"op":"boundary.add_node","alias":"rule_name","type":"BOUNDARY_RULE","attrs":{{"kind":"REGION","mode":"ALLOW_INSIDE|DENY_INSIDE","operations":["UPDATE","REMOVE"],"risk":"LOW|MEDIUM|HIGH|CRITICAL","reason":"..."}}}}
{{"op":"boundary.add_node","alias":"relation_name","type":"BOUNDARY_RULE","attrs":{{"kind":"RELATION","mode":"ALLOW_TARGETS|DENY_MATCH","actions":["ADD","REMOVE","UPDATE"],"edge_types":["CALLS"],"origins":["DIRECT"],"levels":["SYMBOL"],"risk":"HIGH","reason":"..."}}}}
{{"op":"boundary.add_edge","source":"$spec","type":"HAS_RULE","target":"$rule_name"}}
{{"op":"boundary.add_edge","source":"$rule_name","type":"APPLIES_TO","target":"$scope_name"}}
{{"op":"boundary.add_edge","source":"$relation_name","type":"SOURCE_SCOPE","target":"$source_scope"}}
{{"op":"boundary.add_edge","source":"$relation_name","type":"TARGET_SCOPE","target":"$target_scope"}}
{{"op":"boundary.add_edge","source":"$scope_name","type":"SCOPE_ROOT","target":"existing-program-node-id"}}
{{"op":"boundary.remove_edge","source":"$rule_name","type":"APPLIES_TO","target":"$scope_name"}}
{{"op":"boundary.remove_node","ref":"$mistaken_scope_or_rule"}}
{{"op":"boundary.finish","confidence":0.0,"reasons":["..."]}}
You may group 1 to {MAX_WRITE_BATCH} boundary-only write commands in one response:
{{"op":"boundary.batch","commands":[{{"op":"boundary.add_node","alias":"scope_name","type":"SCOPE_SET","attrs":{{"label":"..."}}}},{{"op":"boundary.add_edge","source":"$scope_name","type":"SCOPE_ROOT","target":"existing-program-node-id"}}]}}
Never put graph queries in a batch. A query is always the only command in its response. If used in a batch, boundary.finish must be last. A failed batch is rolled back completely.

The program graph is immutable. You can create or remove only SCOPE_SET and BOUNDARY_RULE nodes and their listed boundary edges. Removal is for repairing your unfrozen draft; it never changes program nodes or edges. TASK, $spec, IDs, scope expansion, reachability, and final risk evaluation belong to the program.

A REGION/ALLOW_INSIDE rule is a fence: UPDATE or REMOVE inside its scope is safe; outside triggers that risk tier. Each REGION rule has exactly one APPLIES_TO edge. Put every alternative root covered by that rule into one SCOPE_SET using multiple SCOPE_ROOT edges; never add several APPLIES_TO edges. Scopes at the same risk tier are alternatives and form a union. Different tiers must be nested after union, e.g. function LOW inside file MEDIUM inside module HIGH. A REGION scope cannot use project:root because that would allow every repository change. REGION/DENY_INSIDE protects a sensitive scope independently: entering it triggers risk. You must create ALLOW_INSIDE coverage for both UPDATE and REMOVE or finish will fail.

A RELATION/ALLOW_TARGETS rule applies to matching edges whose source is in source scope. All applicable ALLOW_TARGETS rules are alternatives: a target accepted by any one of them is safe; a target outside their union triggers risk. DENY_MATCH triggers independently when both scopes match, even when an allow rule also matches. Relations without an applicable explicit rule are safe by default. New entities are outside this experiment.

Valid origin/level pairs are: CALLS, INHERITS, USES = DIRECT/SYMBOL or PROJECTED/FILE|MODULE; IMPORTS = DECLARED/FILE; DEPENDS_ON = PROJECTED/MODULE; TESTS = DERIVED/SYMBOL or PROJECTED/FILE|MODULE; CONFIGURES = INFERRED/FILE. The executor rejects relation rules that cannot match a real graph edge.

Query first, then build the boundary incrementally. Prefer task-named functions, their containing files, and graph-supported callers or dependencies over a whole source tree. When the task changes a shared helper or public entry, inspect its direct CALLS/USES/IMPORTS neighbors: include task-relevant direct callers and same-responsibility sibling callers in an adjacent scope, or state a concrete reason for excluding them. Do not replace that check with a whole-package scope. boundary_state already contains your complete draft, resolved aliases, and validation errors; never query your own $boundary aliases. If ready_to_finish is true, your next command must be boundary.finish. If a write was mistaken, remove it and continue. When remaining_turns is 3 or less, stop exploring and repair or finish. Never output prose."""


def generate_boundary(task: str, graph: Graph, llm: "LLMClient") -> dict[str, Any]:
    session = BoundarySession(task, graph)
    trace = []
    last_result: dict[str, Any] = {"ok": True, "message": "start by exploring the project directory"}
    for turn in range(1, MAX_DSL_TURNS + 1):
        state = {
            "task": task,
            "graph_overview": graph.llm_overview(),
            "boundary_state": session.state(),
            "last_result": last_result,
            "remaining_turns": MAX_DSL_TURNS - turn + 1,
        }
        response = llm.chat(
            [{"role": "system", "content": _system_prompt()},
             {"role": "user", "content": json.dumps(state, ensure_ascii=False)}],
            temperature=0.0,
            max_tokens=2200,
            response_format={"type": "json_object"},
        )
        try:
            command = _parse_command(response.text)
            result = _execute_request(session, command)
        except (ValueError, json.JSONDecodeError) as exc:
            command = None
            result = {"ok": False, "error": f"invalid DSL JSON: {exc}"}
        trace.append({
            "turn": turn,
            "command": command,
            "result": result,
            "response": {
                "id": response.id,
                "model": response.model,
                "finish_reason": response.finish_reason,
                "raw": response.text,
                "usage": response.usage,
            },
        })
        last_result = result
        if session.frozen:
            break

    errors = [] if session.frozen else [f"boundary was not frozen within {MAX_DSL_TURNS} turns"]
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol": DSL_PROTOCOL,
        "status": "FROZEN" if session.frozen else "INCOMPLETE",
        "task_hash": session.task_hash,
        "graph_hash": session.graph_hash,
        "model": llm.config.alias,
        "api_site": llm.config.api_site,
        "api_model": llm.config.api_model,
        "confidence": session.confidence,
        "reasons": session.reasons,
        "commands": session.commands,
        "errors": errors,
        "dsl_trace": {
            "turns": len(trace),
            "query_result_chars": session.query_chars,
            "usage_total": {
                "prompt_tokens": sum((item["response"]["usage"] or {}).get("prompt_tokens", 0) for item in trace),
                "completion_tokens": sum((item["response"]["usage"] or {}).get("completion_tokens", 0) for item in trace),
            },
            "steps": trace,
        },
    }


def compile_boundary(task: str, graph: Graph, plan: dict[str, Any]) -> CompiledBoundary:
    session = BoundarySession(task, graph)
    errors = []
    if plan.get("schema_version") != SCHEMA_VERSION:
        errors.append("unsupported boundary schema version")
    if plan.get("protocol") != DSL_PROTOCOL:
        errors.append("unsupported boundary protocol")
    if plan.get("status") != "FROZEN":
        errors.append("boundary plan status is not FROZEN")
    if plan.get("task_hash") != session.task_hash:
        errors.append("task hash mismatch")
    if plan.get("graph_hash") != session.graph_hash:
        errors.append("graph hash mismatch")
    commands = plan.get("commands", [])
    if not isinstance(commands, list):
        errors.append("commands must be an array")
        commands = []
    elif any(
        not isinstance(command, dict) or command.get("op") not in BOUNDARY_WRITE_OPS
        for command in commands
    ):
        errors.append("commands may contain boundary write operations only")
    recorded_errors = plan.get("errors")
    if not isinstance(recorded_errors, list):
        errors.append("errors must be an array")
    else:
        errors.extend(str(error) for error in recorded_errors)
    if not errors:
        for index, command in enumerate(commands):
            result = session.execute(command, replay=True)
            if not result.get("ok"):
                errors.append(f"commands[{index}] failed: {result.get('error', result.get('errors'))}")
                break
    return session.compiled(errors)


def can_reuse_boundary(task: str, graph: Graph, plan: dict[str, Any]) -> bool:
    confidence = plan.get("confidence")
    return (
        plan.get("schema_version") == SCHEMA_VERSION
        and plan.get("protocol") == DSL_PROTOCOL
        and plan.get("status") == "FROZEN"
        and plan.get("task_hash") == _sha256(task)
        and plan.get("graph_hash") == graph.content_hash()
        and isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and confidence >= CONFIDENCE_THRESHOLD
        and plan.get("errors") == []
        and isinstance(plan.get("commands"), list)
    )


def _relation_level(edge: dict[str, Any], graph: Graph) -> str:
    source_type = graph.nodes[edge["source"]].type
    target_type = graph.nodes[edge["target"]].type
    if source_type == target_type == "MODULE":
        return "MODULE"
    if source_type == "FILE":
        return "FILE"
    return "SYMBOL"


def _highest_risk(events: list[dict[str, Any]]) -> str:
    return max((event["risk"] for event in events), key=RISK_LEVELS.get, default="NONE")


def judge_boundary(graph: Graph, delta: dict[str, Any], boundary: CompiledBoundary) -> dict[str, Any]:
    additions = [
        {"id": node["id"], "type": node["type"], "path": node["attrs"].get("path")}
        for node in delta["added_nodes"]
        if node["type"] in CHECKED_NODE_TYPES
    ]
    if boundary.errors:
        return {
            "status": "UNKNOWN",
            "highest_risk": None,
            "errors": boundary.errors,
            "boundary_events": [],
            "node_findings": [],
            "relation_findings": [],
            "ignored_additions": additions,
        }

    events: list[dict[str, Any]] = []
    node_findings = []
    changed_nodes = (
        [("REMOVE", node) for node in delta["removed_nodes"]]
        + [("UPDATE", item["after"]) for item in delta["updated_nodes"]]
    )
    for action, node in changed_nodes:
        if node["type"] not in CHECKED_NODE_TYPES:
            continue
        violations = []
        relevant = [rule for rule in boundary.region_rules if action in rule["operations"]]
        allow_tiers: dict[str, list[dict[str, Any]]] = {}
        for rule in relevant:
            if rule["mode"] == "ALLOW_INSIDE":
                allow_tiers.setdefault(rule["risk"], []).append(rule)
            elif node["id"] in rule["members"]:
                event = {
                    "evidence_id": node["id"],
                    "change": action,
                    "kind": "REGION",
                    "rule_id": rule["rule_id"],
                    "rule_ids": [rule["rule_id"]],
                    "mode": "DENY_INSIDE",
                    "risk": rule["risk"],
                    "reason": rule["reason"],
                    "scope_ids": [rule["scope_id"]],
                    "scope_roots": rule["root_ids"],
                }
                violations.append(event)
                events.append(event)

        for risk, rules in sorted(allow_tiers.items(), key=lambda item: RISK_LEVELS[item[0]]):
            if any(node["id"] in rule["members"] for rule in rules):
                continue
            rule_ids = sorted(rule["rule_id"] for rule in rules)
            event = {
                "evidence_id": node["id"],
                "change": action,
                "kind": "REGION",
                "rule_id": rule_ids[0] if len(rule_ids) == 1 else None,
                "rule_ids": rule_ids,
                "mode": "ALLOW_INSIDE",
                "risk": risk,
                "reason": "; ".join(sorted({rule["reason"] for rule in rules})),
                "scope_ids": sorted(rule["scope_id"] for rule in rules),
                "scope_roots": sorted({root for rule in rules for root in rule["root_ids"]}),
            }
            violations.append(event)
            events.append(event)
        node_findings.append({
            "evidence_id": node["id"],
            "change": action,
            "type": node["type"],
            "path": node["attrs"].get("path"),
            "status": "RISK" if violations else "SAFE",
            "highest_risk": _highest_risk(violations),
            "violated_boundaries": violations,
        })

    added_node_ids = {node["id"] for node in delta["added_nodes"]}
    edge_changes = [
        *[("ADD", edge) for edge in delta["added_edges"]
          if edge["source"] not in added_node_ids and edge["target"] not in added_node_ids],
        *[("REMOVE", edge) for edge in delta["removed_edges"]],
        *[("UPDATE", item["after"]) for item in delta["updated_edges"]],
    ]
    relation_findings = []
    for action, edge in edge_changes:
        if edge["type"] not in PROGRAM_EDGE_TYPES:
            continue
        level = _relation_level(edge, graph)
        applicable, violations = [], []
        allow_rules, deny_rules = [], []
        for rule in boundary.relation_rules:
            signature_matches = (
                action in rule["actions"]
                and edge["type"] in rule["edge_types"]
                and (edge["origin"] in rule["origins"] or "ANY" in rule["origins"])
                and (level in rule["levels"] or "ANY" in rule["levels"])
                and edge["source"] in rule["source_members"]
            )
            if not signature_matches:
                continue
            applicable.append(rule["rule_id"])
            if rule["mode"] == "ALLOW_TARGETS":
                allow_rules.append(rule)
            else:
                deny_rules.append(rule)

        allowed_by = [
            rule for rule in allow_rules if edge["target"] in rule["target_members"]
        ]
        if allow_rules and not allowed_by:
            risk = max((rule["risk"] for rule in allow_rules), key=RISK_LEVELS.get)
            event = {
                "evidence_id": edge["id"],
                "change": action,
                "kind": "RELATION",
                "edge_type": edge["type"],
                "source": edge["source"],
                "target": edge["target"],
                "rule_id": None,
                "rule_ids": sorted(rule["rule_id"] for rule in allow_rules),
                "mode": "ALLOW_TARGETS",
                "risk": risk,
                "reason": "; ".join(sorted({rule["reason"] for rule in allow_rules})),
                "source_roots": sorted({root for rule in allow_rules for root in rule["source_roots"]}),
                "target_roots": sorted({root for rule in allow_rules for root in rule["target_roots"]}),
            }
            violations.append(event)
            events.append(event)

        # Deny rules are independent guards: each matching target is a violation even if an allow rule matches.
        for rule in deny_rules:
            if edge["target"] in rule["target_members"]:
                event = {
                    "evidence_id": edge["id"],
                    "change": action,
                    "kind": "RELATION",
                    "edge_type": edge["type"],
                    "source": edge["source"],
                    "target": edge["target"],
                    "rule_id": rule["rule_id"],
                    "mode": rule["mode"],
                    "risk": rule["risk"],
                    "reason": rule["reason"],
                    "source_roots": rule["source_roots"],
                    "target_roots": rule["target_roots"],
                }
                violations.append(event)
                events.append(event)
        relation_findings.append({
            "evidence_id": edge["id"],
            "change": action,
            "type": edge["type"],
            "origin": edge["origin"],
            "level": level,
            "source": edge["source"],
            "target": edge["target"],
            "status": "RISK" if violations else "SAFE",
            "highest_risk": _highest_risk(violations),
            "applicable_rules": sorted(applicable),
            "allowed_by_rules": sorted(rule["rule_id"] for rule in allowed_by),
            "violated_boundaries": violations,
        })

    highest = _highest_risk(events)
    return {
        "status": "RISK" if events else "SAFE",
        "highest_risk": highest,
        "errors": [],
        "boundary_spec_id": boundary.overlay.metadata["boundary_spec_id"],
        "boundary_events": events,
        "node_findings": node_findings,
        "relation_findings": relation_findings,
        "ignored_additions": additions,
        "meaning": "SAFE means no frozen boundary was crossed; it does not prove code security or correctness.",
    }
