import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


GRAPH_FILE = "graph.json"
PROGRAM_NODE_TYPES = {
    "PROJECT", "MODULE", "FILE", "CLASS", "FUNCTION", "METHOD", "TEST_CASE", "VARIABLE",
}
BOUNDARY_NODE_TYPES = {"TASK", "BOUNDARY_SPEC", "BOUNDARY_RULE", "SCOPE_SET"}
PROGRAM_EDGE_TYPES = {
    "CALLS", "IMPORTS", "DEPENDS_ON", "INHERITS", "USES", "TESTS", "CONFIGURES",
}
BOUNDARY_EDGE_TYPES = {
    "DEFINES_BOUNDARY", "HAS_RULE", "APPLIES_TO", "SOURCE_SCOPE", "TARGET_SCOPE", "SCOPE_ROOT",
}
SEMANTIC_EDGES = PROGRAM_EDGE_TYPES
# LLM-facing graph queries are read-only views of program facts. Boundary
# mutations go through BoundarySession and never through this class.
QUERY_NODE_TYPES = PROGRAM_NODE_TYPES
QUERY_EDGE_TYPES = PROGRAM_EDGE_TYPES
MAX_QUERY_LIMIT = 100


def stable_hash(*parts: object, length: int = 20) -> str:
    raw = "\0".join(map(str, parts)).encode()
    return hashlib.sha256(raw).hexdigest()[:length]


@dataclass(slots=True)
class Node:
    id: str
    type: str
    owner: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "type": self.type, "owner": self.owner, "attrs": self.attrs}


@dataclass(slots=True)
class Edge:
    id: str
    source: str
    target: str
    type: str
    origin: str
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "target": self.target,
            "type": self.type,
            "origin": self.origin,
            "attrs": self.attrs,
        }


class Graph:
    def __init__(self, metadata: dict[str, Any] | None = None):
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, Edge] = {}
        self.metadata = metadata or {}
        self._children_index: dict[str, list[str]] | None = None
        self._out_index: dict[str, list[str]] | None = None
        self._in_index: dict[str, list[str]] | None = None

    def _invalidate_indexes(self) -> None:
        self._children_index = self._out_index = self._in_index = None

    def _ensure_indexes(self) -> None:
        if self._children_index is not None:
            return
        children: dict[str, list[str]] = {}
        outgoing: dict[str, list[str]] = {}
        incoming: dict[str, list[str]] = {}
        for node in self.nodes.values():
            if node.owner:
                children.setdefault(node.owner, []).append(node.id)
        for edge in self.edges.values():
            outgoing.setdefault(edge.source, []).append(edge.id)
            incoming.setdefault(edge.target, []).append(edge.id)
        for index in (children, outgoing, incoming):
            for values in index.values():
                values.sort()
        self._children_index, self._out_index, self._in_index = children, outgoing, incoming

    def add_node(self, node: Node) -> None:
        self.nodes[node.id] = node
        self._invalidate_indexes()

    def add_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        origin: str,
        *,
        key: str = "",
        attrs: dict[str, Any] | None = None,
    ) -> Edge:
        if source not in self.nodes or target not in self.nodes:
            raise KeyError(f"edge endpoint does not exist: {source} -> {target}")
        edge_id = "edge:" + stable_hash(source, edge_type, target, origin, key)
        edge = Edge(edge_id, source, target, edge_type, origin, attrs or {})
        self.edges[edge_id] = edge
        self._invalidate_indexes()
        return edge

    def remove_nodes(self, node_ids: Iterable[str]) -> None:
        removed = set(node_ids)
        if not removed:
            return
        self.nodes = {node_id: node for node_id, node in self.nodes.items() if node_id not in removed}
        self.edges = {
            edge_id: edge for edge_id, edge in self.edges.items()
            if edge.source not in removed and edge.target not in removed
        }
        self._invalidate_indexes()

    def remove_edges_by_type(self, edge_types: set[str]) -> None:
        self.edges = {
            edge_id: edge for edge_id, edge in self.edges.items()
            if edge.type not in edge_types
        }
        self._invalidate_indexes()

    def clone(self) -> "Graph":
        # 增量更新只替换节点/边字典，不原地修改复用对象，因此无需深拷贝属性。
        graph = Graph(self.metadata.copy())
        graph.nodes = self.nodes.copy()
        graph.edges = self.edges.copy()
        return graph

    def llm_overview(self) -> dict[str, Any]:
        """返回边界规划器的首屏信息，不展开全仓符号目录。"""
        node_counts: dict[str, int] = {}
        edge_counts: dict[str, int] = {}
        for node in self.nodes.values():
            node_counts[node.type] = node_counts.get(node.type, 0) + 1
        for edge in self.edges.values():
            edge_counts[edge.type] = edge_counts.get(edge.type, 0) + 1
        return {
            "project": self.metadata.get("project_name", "root"),
            "node_counts": dict(sorted(node_counts.items())),
            "edge_counts": dict(sorted(edge_counts.items())),
        }

    @staticmethod
    def _query_window(params: dict[str, Any]) -> tuple[int, int] | str:
        try:
            limit = int(params.get("limit", 50))
            offset = int(params.get("offset", 0))
        except (TypeError, ValueError):
            return "limit and offset must be integers"
        if not 1 <= limit <= MAX_QUERY_LIMIT or offset < 0:
            return f"limit must be 1..{MAX_QUERY_LIMIT} and offset must be non-negative"
        return offset, limit

    @staticmethod
    def _page(action: str, rows: list[dict[str, Any]], offset: int, limit: int, **extra: Any) -> dict[str, Any]:
        end = offset + limit
        return {
            "action": action,
            **extra,
            "items": rows[offset:end],
            "offset": offset,
            "limit": limit,
            "total": len(rows),
            "next_offset": end if end < len(rows) else None,
            "truncated": end < len(rows),
        }

    @staticmethod
    def _enum_set(value: Any, allowed: set[str], name: str) -> tuple[set[str], str | None]:
        if value is None:
            return set(), None
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            return set(), f"{name} must be a string array"
        values = set(value)
        unknown = values - allowed
        return (set(), f"unknown {name}: {sorted(unknown)}") if unknown else (values, None)

    def _node_summary(self, node: Node) -> dict[str, Any]:
        attrs = node.attrs
        result = {
            "id": node.id,
            "type": node.type,
            "owner": node.owner,
            "name": attrs.get("qualified_name", attrs.get("name", node.id)),
        }
        for key in (
            "path", "module", "qualified_name", "role", "kind", "signature",
            "scope", "is_constant", "file_count", "roles",
        ):
            if key in attrs:
                result[key] = attrs[key]
        children = self._children(node.id)
        if children:
            result["direct_child_count"] = len(children)
        return result

    def _children(self, owner_id: str) -> list[Node]:
        self._ensure_indexes()
        return [self.nodes[node_id] for node_id in self._children_index.get(owner_id, [])]

    def descendants(self, root_ids: Iterable[str], include_roots: bool = False) -> list[Node]:
        roots = list(root_ids)
        result = [self.nodes[node_id] for node_id in roots] if include_roots else []
        stack = roots[:]
        while stack:
            children = self._children(stack.pop())
            result.extend(children)
            stack.extend(node.id for node in children)
        return result

    def _edge_summary(self, edge: Edge) -> dict[str, Any]:
        result = {
            "id": edge.id,
            "source": edge.source,
            "target": edge.target,
            "type": edge.type,
            "origin": edge.origin,
            "source_name": self._node_summary(self.nodes[edge.source])["name"],
            "target_name": self._node_summary(self.nodes[edge.target])["name"],
        }
        for key in ("support_count", "callsite_count", "reference_count"):
            if key in edge.attrs:
                result[key] = edge.attrs[key]
        return result

    def query(self, action: str, **params: Any) -> dict[str, Any]:
        """执行边界规划器的只读查询，并统一限制返回规模。"""
        window = self._query_window(params)
        if isinstance(window, str):
            return {"action": action, "error": window}
        offset, limit = window

        if action == "get_node":
            node_id = str(params.get("node_id", ""))
            node = self.nodes.get(node_id)
            return (
                {"action": action, "item": self._node_summary(node)}
                if node else {"action": action, "error": f"unknown node: {node_id}"}
            )

        if action == "list_dir":
            owner_id = str(params.get("node_id", "project:root"))
            if owner_id not in self.nodes:
                return {"action": action, "error": f"unknown directory node: {owner_id}"}
            if self.nodes[owner_id].type not in {"PROJECT", "MODULE"}:
                return {"action": action, "error": "list_dir requires a PROJECT or MODULE node"}
            node_types, error = self._enum_set(
                params.get("node_types", ["MODULE", "FILE"]), {"MODULE", "FILE"}, "node_types",
            )
            if error:
                return {"action": action, "error": error}
            rows = [
                self._node_summary(node) for node in self._children(owner_id)
                if node.type in node_types
            ]
            rows.sort(key=lambda item: item["id"])
            return self._page(action, rows, offset, limit, node_id=owner_id)

        if action in {"find_nodes", "query_nodes"}:
            node_types, error = self._enum_set(params.get("node_types"), QUERY_NODE_TYPES, "node_types")
            if error:
                return {"action": action, "error": error}
            owner_id = params.get("owner_id")
            if owner_id is not None and owner_id not in self.nodes:
                return {"action": action, "error": f"unknown owner_id: {owner_id}"}
            recursive = params.get("recursive", False)
            if not isinstance(recursive, bool):
                return {"action": action, "error": "recursive must be a boolean"}
            if owner_id:
                candidates = self.descendants([owner_id]) if recursive else self._children(owner_id)
            else:
                candidates = list(self.nodes.values())
            query = str(params.get("query", "")).casefold().strip()
            rows = []
            for node in candidates:
                if node_types and node.type not in node_types:
                    continue
                text = " ".join((
                    node.id,
                    str(node.attrs.get("path", "")),
                    str(node.attrs.get("name", "")),
                    str(node.attrs.get("qualified_name", "")),
                )).casefold()
                if not query or query in text:
                    rows.append(self._node_summary(node))
            rows.sort(key=lambda item: item["id"])
            return self._page(action, rows, offset, limit)

        if action in {"get_edges", "query_relations"}:
            node_id = str(params.get("node_id", ""))
            if node_id not in self.nodes:
                return {"action": action, "error": f"unknown node: {node_id}"}
            direction = str(params.get("direction", "both"))
            if direction not in {"in", "out", "both"}:
                return {"action": action, "error": "direction must be in, out, or both"}
            edge_types, error = self._enum_set(params.get("edge_types"), QUERY_EDGE_TYPES, "edge_types")
            if error:
                return {"action": action, "error": error}
            self._ensure_indexes()
            edge_ids: set[str] = set()
            if direction in {"out", "both"}:
                edge_ids.update(self._out_index.get(node_id, []))
            if direction in {"in", "both"}:
                edge_ids.update(self._in_index.get(node_id, []))
            edges = [
                self._edge_summary(self.edges[edge_id])
                for edge_id in edge_ids
                if not edge_types or self.edges[edge_id].type in edge_types
            ]
            edges.sort(key=lambda item: item["id"])
            return self._page(action, edges, offset, limit)

        return {"action": action, "error": "unsupported query action"}

    def _payload(self, include_metadata: bool = True) -> dict[str, Any]:
        nodes = [self.nodes[node_id] for node_id in sorted(self.nodes)]
        index = {node.id: position for position, node in enumerate(nodes)}
        payload = {
            "nodes": [[node.id, node.type, node.owner, node.attrs] for node in nodes],
            "edges": [
                [edge.id, index[edge.source], index[edge.target], edge.type, edge.origin, edge.attrs]
                for edge in sorted(self.edges.values(), key=lambda item: item.id)
            ],
        }
        if include_metadata:
            payload["metadata"] = self.metadata
        return payload

    def content_hash(self) -> str:
        raw = json.dumps(self._payload(False), sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(raw).hexdigest()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        content = json.dumps(self._payload(), ensure_ascii=False, separators=(",", ":"))
        (directory / GRAPH_FILE).write_text(content + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "Graph":
        payload = json.loads((directory / GRAPH_FILE).read_text(encoding="utf-8"))
        graph = cls(payload.get("metadata", {}))
        nodes = [Node(node_id, node_type, owner, attrs) for node_id, node_type, owner, attrs in payload["nodes"]]
        graph.nodes = {node.id: node for node in nodes}
        graph.edges = {
            edge_id: Edge(edge_id, nodes[source].id, nodes[target].id, edge_type, origin, attrs)
            for edge_id, source, target, edge_type, origin, attrs in payload["edges"]
        }
        return graph
