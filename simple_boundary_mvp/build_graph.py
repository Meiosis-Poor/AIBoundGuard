"""Build the Python repository fact graph used by the boundary prototype.

Layers and extraction rules:
- PROJECT: one fixed repository root.
- MODULE: every relative directory; root files belong to the synthetic ``module:.``.
- FILE: Python source plus tracked configuration, build and documentation artifacts.
- CLASS/FUNCTION/METHOD/TEST_CASE: Python declarations extracted with ``ast``.
- VARIABLE: Python module globals and class-body fields; local variables are intentionally omitted.
- Hierarchy uses ``Node.owner``; it is not duplicated as CONTAINS/DECLARES edges.

Program relations:
- IMPORTS: a Python import uniquely resolved to an internal file.
- CALLS: a call name uniquely resolved to an internal callable.
- DEPENDS_ON: cross-module IMPORTS projected to modules.
- INHERITS: a Python base class uniquely resolved inside the repository.
- USES: a callable reads a uniquely resolved global variable or class field.
- TESTS: a TEST_CASE call to a non-test callable, with file/module projections.
- CONFIGURES: a configuration/build file associated with its module or project.
Projected edges retain the authoritative lower-level edge IDs.
"""

import ast
import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from graph import Graph, Node, SEMANTIC_EDGES


PYTHON_SUFFIX = ".py"
CALLABLE_TYPES = {"FUNCTION", "METHOD", "TEST_CASE"}
IGNORED_DIRECTORIES = {
    ".git", ".venv", "venv", "node_modules", "build", "dist", "target", "__pycache__",
}
CONFIG_SUFFIXES = {".toml", ".ini", ".cfg", ".json", ".yaml", ".yml", ".xml", ".properties"}
DOC_SUFFIXES = {".md", ".rst"}
BUILD_FILES = {
    "pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", "makefile", "dockerfile",
}
SPECIAL_FILES = BUILD_FILES | {".gitignore", ".dockerignore", ".env"}
TRACKED_SUFFIXES = {PYTHON_SUFFIX} | CONFIG_SUFFIXES | DOC_SUFFIXES | {".txt"}


def _fingerprint(value: str | bytes) -> str:
    raw = value if isinstance(value, bytes) else value.encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def _is_config_name(name: str) -> bool:
    name = name.lower()
    return name in SPECIAL_FILES or name.startswith(".env") or name.endswith("rc")


def _file_role(relative: str) -> str:
    path = Path(relative)
    name = path.name.lower()
    parts = {part.lower() for part in path.parts}
    if name in BUILD_FILES or name.startswith("requirements"):
        return "BUILD"
    if "test" in parts or "tests" in parts or name.startswith("test_") or name.endswith("_test.py"):
        return "TEST"
    if _is_config_name(name) or path.suffix.lower() in CONFIG_SUFFIXES:
        return "CONFIG"
    if path.suffix.lower() in DOC_SUFFIXES:
        return "DOCUMENTATION"
    return "SOURCE"


def is_tracked_file(path: Path) -> bool:
    return _is_config_name(path.name) or path.suffix.lower() in TRACKED_SUFFIXES


def _module_fingerprint(tree: ast.Module) -> str:
    # Declarations and globals have their own nodes; FILE keeps only remaining module state.
    return _fingerprint("\0".join(
        ast.dump(node, include_attributes=False)
        for node in tree.body
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign, ast.AnnAssign))
    ))


def _class_fingerprint(node: ast.ClassDef) -> str:
    parts = [node.name]
    parts.extend(ast.dump(item, include_attributes=False) for item in node.bases)
    parts.extend(ast.dump(item, include_attributes=False) for item in node.keywords)
    parts.extend(ast.dump(item, include_attributes=False) for item in node.decorator_list)
    parts.extend(
        ast.dump(item, include_attributes=False)
        for item in node.body
        if not isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign, ast.AnnAssign))
    )
    return _fingerprint("\0".join(parts))


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for item in target.elts for name in _target_names(item)]
    return []


def _assigned_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Assign):
        return sorted({name for target in node.targets for name in _target_names(target)})
    if isinstance(node, ast.AnnAssign):
        return _target_names(node.target)
    return []


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    result = f"{prefix}{node.name}({ast.unparse(node.args)})"
    if node.returns:
        result += f" -> {ast.unparse(node.returns)}"
    return result


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _body_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    nodes: list[ast.AST] = []
    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        nodes.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return nodes


def _calls(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[dict[str, Any]]:
    nodes = _body_nodes(function)

    # A tiny local type hint is enough for common ``x = Class(); x.method()`` calls.
    binding_candidates: dict[str, set[str]] = defaultdict(set)
    for node in nodes:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or not isinstance(node.value, ast.Call):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if (constructor := _name(node.value.func)):
            for target in targets:
                if isinstance(target, ast.Name):
                    binding_candidates[target.id].add(constructor)
    bindings = {
        name: next(iter(candidates))
        for name, candidates in binding_candidates.items()
        if len(candidates) == 1
    }

    counts: Counter[tuple[str, str, str]] = Counter()
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            counts["BARE", node.func.id, ""] += 1
        elif isinstance(node.func, ast.Attribute):
            receiver = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
            if receiver in {"self", "cls"}:
                counts["SELF", node.func.attr, receiver] += 1
            elif receiver in bindings:
                counts["TYPED", node.func.attr, bindings[receiver]] += 1
            else:
                counts["QUALIFIED", node.func.attr, receiver] += 1
        else:
            counts["DYNAMIC", "", ""] += 1
    return [
        {"kind": kind, "name": name, "receiver": receiver, "count": count}
        for (kind, name, receiver), count in sorted(counts.items())
    ]


def _uses(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[dict[str, Any]]:
    """Collect possible global/field reads; symbol resolution later removes ambiguous names."""
    nodes = _body_nodes(function)

    global_names = {name for node in nodes if isinstance(node, ast.Global) for name in node.names}
    local_names = {
        argument.arg
        for argument in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)
    }
    if function.args.vararg:
        local_names.add(function.args.vararg.arg)
    if function.args.kwarg:
        local_names.add(function.args.kwarg.arg)
    local_names.update(
        node.id for node in nodes
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    )
    local_names -= global_names

    skipped_names: set[int] = set()
    skipped_attrs: set[int] = set()
    for node in nodes:
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            skipped_names.add(id(node.value))
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                skipped_names.add(id(node.func))
            elif isinstance(node.func, ast.Attribute):
                skipped_attrs.add(id(node.func))

    counts: Counter[tuple[str, str, str]] = Counter()
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if id(node) not in skipped_names and node.id not in local_names:
                counts["BARE", node.id, ""] += 1
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and id(node) not in skipped_attrs:
            if isinstance(node.value, ast.Name):
                receiver = node.value.id
                kind = "FIELD" if receiver in {"self", "cls"} else "QUALIFIED"
                counts[kind, node.attr, receiver] += 1
    return [
        {"kind": kind, "name": name, "receiver": receiver, "count": count}
        for (kind, name, receiver), count in sorted(counts.items())
    ]


def _imports(tree: ast.AST) -> list[dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                result[alias.name] = {
                    "raw": alias.name,
                    "candidates": [alias.name],
                    "bound_name": alias.asname or alias.name.split(".", 1)[0],
                    "symbol_name": "",
                }
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            for alias in node.names:
                specific = prefix + ("." if node.module else "") + alias.name
                candidates = [specific]
                if prefix and prefix != specific:
                    candidates.append(prefix)
                raw = f"{prefix}:{alias.name}"
                result[raw] = {
                    "raw": raw,
                    "candidates": candidates,
                    "bound_name": alias.asname or alias.name,
                    "symbol_name": alias.name,
                }
    return [result[raw] for raw in sorted(result)]


def _ensure_module(graph: Graph, relative: str) -> tuple[str, str]:
    parts = PurePosixPath(relative).parent.parts
    if not parts:
        parts = (".",)
    owner = "project:root"
    module = ""
    for part in parts:
        module = part if not module else f"{module}/{part}"
        module_id = f"module:{module}"
        if module_id not in graph.nodes:
            graph.add_node(Node(module_id, "MODULE", owner, {"name": part, "path": module}))
        owner = module_id
    return owner, module


def extract_blob_into_graph(graph: Graph, relative: str, raw: bytes) -> None:
    """Extract one repository-relative file blob into the graph."""
    module_id, module = _ensure_module(graph, relative)

    path = PurePosixPath(relative)
    suffix = path.suffix.lower()
    role = _file_role(relative)
    attrs: dict[str, Any] = {
        "name": path.name,
        "path": relative,
        "module": module,
        "role": role,
        "fingerprint": _fingerprint(raw),
        "raw_imports": [],
    }

    tree: ast.Module | None = None
    source = ""
    if suffix == PYTHON_SUFFIX:
        try:
            source = raw.decode("utf-8")
            tree = ast.parse(source, filename=relative)
        except (UnicodeDecodeError, SyntaxError) as exc:
            attrs["parse_error"] = f"{type(exc).__name__}: {exc}"
            graph.metadata["parse_errors"] = [*graph.metadata.get("parse_errors", []), relative]
        else:
            attrs["fingerprint"] = _module_fingerprint(tree)
            attrs["raw_imports"] = _imports(tree)

    file_id = f"file:{relative}"
    graph.add_node(Node(file_id, "FILE", module_id, attrs))
    if tree is None:
        return

    def add_symbols(body: list[ast.stmt], prefix: str, owner_id: str, container: str) -> None:
        for item in body:
            if container in {"MODULE", "CLASS"} and (names := _assigned_names(item)):
                for name in names:
                    qualified = f"{prefix}.{name}" if prefix else name
                    variable_id = f"variable:{relative}:{qualified}"
                    graph.add_node(Node(variable_id, "VARIABLE", owner_id, {
                        "name": name,
                        "qualified_name": qualified,
                        "path": relative,
                        "module": module,
                        "scope": "GLOBAL" if container == "MODULE" else "FIELD",
                        "is_constant": name.isupper(),
                        "start_line": item.lineno,
                        "end_line": item.end_lineno,
                        "fingerprint": _fingerprint(ast.dump(item, include_attributes=False)),
                    }))
                continue
            if not isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            qualified = f"{prefix}.{item.name}" if prefix else item.name
            symbol_attrs: dict[str, Any] = {
                "name": item.name,
                "qualified_name": qualified,
                "path": relative,
                "module": module,
                "start_line": item.lineno,
                "end_line": item.end_lineno,
            }
            if isinstance(item, ast.ClassDef):
                node_type = "CLASS"
                symbol_attrs["fingerprint"] = _class_fingerprint(item)
                symbol_attrs["raw_bases"] = sorted(filter(None, (_name(base) for base in item.bases)))
            else:
                if role == "TEST" and item.name.startswith("test_"):
                    node_type = "TEST_CASE"
                else:
                    node_type = "METHOD" if container == "CLASS" else "FUNCTION"
                symbol_attrs["fingerprint"] = _fingerprint(ast.dump(item, include_attributes=False))
                symbol_attrs["signature"] = _signature(item)
                symbol_attrs["raw_calls"] = _calls(item)
                symbol_attrs["raw_uses"] = _uses(item)
            node_id = f"{node_type.lower()}:{relative}:{qualified}"
            graph.add_node(Node(node_id, node_type, owner_id, symbol_attrs))
            add_symbols(item.body, qualified, node_id, node_type)

    add_symbols(tree.body, "", file_id, "MODULE")


def _module_index(files: list[Node]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = defaultdict(list)
    for file in files:
        if not file.attrs["path"].endswith(PYTHON_SUFFIX):
            continue
        path = file.attrs["path"][:-3]
        if path.endswith("/__init__"):
            path = path[:-9]
        parts = path.split("/")
        for start in range(len(parts)):
            index["/".join(parts[start:])].append(file.id)
    return index


def _resolve_import(candidates: list[str], importer: Node, index: dict[str, list[str]]) -> str | None:
    for raw in candidates:
        target = _resolve_import_path(raw, importer, index)
        if target:
            return target
    return None


def _resolve_import_path(raw: str, importer: Node, index: dict[str, list[str]]) -> str | None:
    level = len(raw) - len(raw.lstrip("."))
    parts = raw.lstrip(".").split(".") if raw.lstrip(".") else []
    if level:
        base = list(Path(importer.attrs["path"]).parent.parts)
        parts = [*base[:max(0, len(base) - level + 1)], *parts]
    candidates = index.get("/".join(parts), [])
    return candidates[0] if len(candidates) == 1 else None


def _unique_target(caller: Node, candidates: list[Node], imported_files: set[str]) -> Node | None:
    matches = [node for node in candidates if node.attrs["path"] == caller.attrs["path"]]
    if not matches:
        matches = [node for node in candidates if f"file:{node.attrs['path']}" in imported_files]
    return matches[0] if len(matches) == 1 else None


def _add_projections(
    graph: Graph,
    edge_type: str,
    groups: dict[tuple[str, str], list[str]],
) -> None:
    for (source, target), origins in sorted(groups.items()):
        attrs: dict[str, Any] = {
            "origin_edge_ids": sorted(origins),
            "support_count": len(origins),
        }
        if edge_type in {"CALLS", "TESTS"}:
            attrs["callsite_count"] = sum(
                graph.edges[edge_id].attrs.get("callsite_count", 1) for edge_id in origins
            )
        elif edge_type == "USES":
            attrs["reference_count"] = sum(
                graph.edges[edge_id].attrs.get("reference_count", 1) for edge_id in origins
            )
        graph.add_edge(source, target, edge_type, "PROJECTED", key=edge_type, attrs=attrs)


def _module_lineage(graph: Graph, module_id: str) -> list[str]:
    result = []
    while module_id.startswith("module:"):
        result.append(module_id)
        module_id = graph.nodes[module_id].owner or ""
    return result


def _module_projection_pairs(graph: Graph, source: str, target: str) -> set[tuple[str, str]]:
    source_lineage = list(reversed(_module_lineage(graph, source)))
    target_lineage = list(reversed(_module_lineage(graph, target)))
    pairs = set(zip(source_lineage, target_lineage))
    pairs.add((source, target))
    return {(left, right) for left, right in pairs if left != right}


def _refresh_module_profiles(graph: Graph, files: list[Node]) -> None:
    grouped: dict[str, list[Node]] = defaultdict(list)
    for file in files:
        for module_id in _module_lineage(graph, file.owner):
            grouped[module_id].append(file)
    for module in [node for node in graph.nodes.values() if node.type == "MODULE"]:
        module_files = grouped.get(module.id, [])
        attrs = dict(module.attrs)
        attrs.update({
            "file_count": len(module_files),
            "roles": dict(sorted(Counter(file.attrs["role"] for file in module_files).items())),
        })
        graph.add_node(Node(module.id, module.type, module.owner, attrs))


def resolve_relations(graph: Graph) -> None:
    """Rebuild relations after declaration nodes are incrementally replaced."""
    graph.remove_edges_by_type(SEMANTIC_EDGES)
    files = [node for node in graph.nodes.values() if node.type == "FILE"]
    callables = [node for node in graph.nodes.values() if node.type in CALLABLE_TYPES]
    classes = [node for node in graph.nodes.values() if node.type == "CLASS"]
    variables = [node for node in graph.nodes.values() if node.type == "VARIABLE"]
    _refresh_module_profiles(graph, files)

    module_index = _module_index(files)
    imported_files: dict[str, set[str]] = defaultdict(set)
    imported_symbols: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    dependencies: dict[tuple[str, str], list[str]] = defaultdict(list)
    for file in files:
        for spec in file.attrs.get("raw_imports", []):
            target = _resolve_import(spec["candidates"], file, module_index)
            if target is None:
                continue
            edge = graph.add_edge(
                file.id, target, "IMPORTS", "DECLARED", key=spec["raw"], attrs={"raw": spec["raw"]},
            )
            imported_files[file.id].add(target)
            imported_symbols[file.id][spec["bound_name"]] = (spec["symbol_name"], target)
            source_module = file.owner
            target_module = graph.nodes[target].owner
            for pair in _module_projection_pairs(graph, source_module, target_module):
                dependencies[pair].append(edge.id)
    _add_projections(graph, "DEPENDS_ON", dependencies)

    class_index: dict[str, list[Node]] = defaultdict(list)
    for class_node in classes:
        class_index[class_node.attrs["name"]].append(class_node)
    callable_index: dict[str, list[Node]] = defaultdict(list)
    for symbol in callables:
        callable_index[symbol.attrs["name"]].append(symbol)
    resolved_calls: dict[tuple[str, str], dict[str, Any]] = {}
    unresolved = Counter()
    for caller in callables:
        caller_file = f"file:{caller.attrs['path']}"
        raw_imports = graph.nodes[caller_file].attrs.get("raw_imports", [])
        aliases = {
            spec["bound_name"]: spec["symbol_name"]
            for spec in raw_imports
            if spec["symbol_name"]
        }
        raw_bindings = {spec["bound_name"] for spec in raw_imports}
        for call in caller.attrs.get("raw_calls", []):
            if call["kind"] == "DYNAMIC":
                unresolved["dynamic"] += call["count"]
                continue
            if call["kind"] == "QUALIFIED":
                imported = imported_symbols[caller_file].get(call["receiver"])
                matches = [
                    node for node in callable_index.get(call["name"], [])
                    if imported and f"file:{node.attrs['path']}" == imported[1]
                ]
                if len(matches) == 1:
                    target = matches[0]
                else:
                    reason = "ambiguous" if len(matches) > 1 else (
                        "external_import" if call["receiver"] in raw_bindings and not imported
                        else "unresolved_receiver"
                    )
                    unresolved[reason] += call["count"]
                    continue
                item = resolved_calls.setdefault((caller.id, target.id), {"names": set(), "count": 0})
                item["names"].add(call["name"])
                item["count"] += call["count"]
                continue
            target_name = aliases.get(call["name"], call["name"])
            candidates = callable_index.get(target_name, [])
            if call["kind"] == "BARE":
                target = _unique_target(caller, candidates, imported_files[caller_file])
            else:
                receiver = aliases.get(call["receiver"], call["receiver"])
                if call["kind"] == "SELF":
                    owner = graph.nodes.get(caller.owner or "")
                    target_class = owner if owner and owner.type == "CLASS" else None
                else:
                    target_class = _unique_target(
                        caller, class_index.get(receiver, []), imported_files[caller_file],
                    )
                matches = [node for node in candidates if target_class and node.owner == target_class.id]
                target = matches[0] if len(matches) == 1 else None
            if target is None:
                reason = "ambiguous" if len(candidates) > 1 else "no_internal_target"
                unresolved[reason] += call["count"]
                continue
            item = resolved_calls.setdefault((caller.id, target.id), {"names": set(), "count": 0})
            item["names"].add(call["name"])
            item["count"] += call["count"]

    calls: dict[tuple[str, str], list[str]] = defaultdict(list)
    direct_call_edges = []
    for (source_id, target_id), item in sorted(resolved_calls.items()):
        edge = graph.add_edge(source_id, target_id, "CALLS", "DIRECT", attrs={
            "call_names": sorted(item["names"]),
            "callsite_count": item["count"],
        })
        direct_call_edges.append(edge)
        source, target = graph.nodes[source_id], graph.nodes[target_id]
        source_file, target_file = f"file:{source.attrs['path']}", f"file:{target.attrs['path']}"
        if source_file != target_file:
            calls[source_file, target_file].append(edge.id)
        source_module, target_module = graph.nodes[source_file].owner, graph.nodes[target_file].owner
        for pair in _module_projection_pairs(graph, source_module, target_module):
            calls[pair].append(edge.id)
    _add_projections(graph, "CALLS", calls)

    variable_index: dict[str, list[Node]] = defaultdict(list)
    for variable in variables:
        variable_index[variable.attrs["name"]].append(variable)
    resolved_uses: dict[tuple[str, str], dict[str, Any]] = {}
    unresolved_uses = Counter()
    for caller in callables:
        caller_file = f"file:{caller.attrs['path']}"
        for use in caller.attrs.get("raw_uses", []):
            target: Node | None = None
            if use["kind"] == "FIELD":
                owner = graph.nodes.get(caller.owner or "")
                target_class = owner if owner and owner.type == "CLASS" else None
                matches = [
                    item for item in variable_index.get(use["name"], [])
                    if target_class and item.owner == target_class.id
                ]
            elif use["kind"] == "QUALIFIED":
                imported = imported_symbols[caller_file].get(use["receiver"])
                target_file = imported[1] if imported else ""
                matches = [
                    item for item in variable_index.get(use["name"], [])
                    if f"file:{item.attrs['path']}" == target_file
                ]
            else:
                imported = imported_symbols[caller_file].get(use["name"])
                target_name = imported[0] if imported and imported[0] else use["name"]
                matches = variable_index.get(target_name, [])
                if imported:
                    matches = [item for item in matches if f"file:{item.attrs['path']}" == imported[1]]
                else:
                    matches = [
                        item for item in matches
                        if item.attrs["path"] == caller.attrs["path"] and item.attrs["scope"] == "GLOBAL"
                    ]
            if len(matches) == 1:
                target = matches[0]
            if target is None:
                unresolved_uses["ambiguous" if len(matches) > 1 else "no_internal_target"] += use["count"]
                continue
            item = resolved_uses.setdefault((caller.id, target.id), {"names": set(), "count": 0})
            item["names"].add(use["name"])
            item["count"] += use["count"]

    uses: dict[tuple[str, str], list[str]] = defaultdict(list)
    for (source_id, target_id), item in sorted(resolved_uses.items()):
        edge = graph.add_edge(source_id, target_id, "USES", "DIRECT", attrs={
            "names": sorted(item["names"]),
            "reference_count": item["count"],
        })
        source, target = graph.nodes[source_id], graph.nodes[target_id]
        source_file, target_file = f"file:{source.attrs['path']}", f"file:{target.attrs['path']}"
        if source_file != target_file:
            uses[source_file, target_file].append(edge.id)
        for pair in _module_projection_pairs(graph, graph.nodes[source_file].owner, graph.nodes[target_file].owner):
            uses[pair].append(edge.id)
    _add_projections(graph, "USES", uses)

    inheritances: dict[tuple[str, str], list[str]] = defaultdict(list)
    for class_node in classes:
        class_file = f"file:{class_node.attrs['path']}"
        for base in class_node.attrs.get("raw_bases", []):
            target = _unique_target(class_node, class_index.get(base, []), imported_files[class_file])
            if target:
                edge = graph.add_edge(class_node.id, target.id, "INHERITS", "DIRECT", key=base)
                source_file, target_file = class_file, f"file:{target.attrs['path']}"
                if source_file != target_file:
                    inheritances[source_file, target_file].append(edge.id)
                for pair in _module_projection_pairs(graph, graph.nodes[source_file].owner, graph.nodes[target_file].owner):
                    inheritances[pair].append(edge.id)
    _add_projections(graph, "INHERITS", inheritances)

    tests: dict[tuple[str, str], list[str]] = defaultdict(list)
    for call_edge in direct_call_edges:
        source, target = graph.nodes[call_edge.source], graph.nodes[call_edge.target]
        if source.type != "TEST_CASE" or target.type == "TEST_CASE":
            continue
        test_edge = graph.add_edge(
            source.id, target.id, "TESTS", "DERIVED", key=call_edge.id,
            attrs={"origin_edge_ids": [call_edge.id], "callsite_count": call_edge.attrs["callsite_count"]},
        )
        source_file, target_file = f"file:{source.attrs['path']}", f"file:{target.attrs['path']}"
        if source_file != target_file:
            tests[source_file, target_file].append(test_edge.id)
        source_module, target_module = graph.nodes[source_file].owner, graph.nodes[target_file].owner
        for pair in _module_projection_pairs(graph, source_module, target_module):
            tests[pair].append(test_edge.id)
    _add_projections(graph, "TESTS", tests)

    for file in files:
        if file.attrs["role"] not in {"BUILD", "CONFIG"}:
            continue
        target = "project:root" if file.owner == "module:." or file.attrs["role"] == "BUILD" else file.owner
        graph.add_edge(file.id, target, "CONFIGURES", "INFERRED")

    graph.metadata["unresolved_calls"] = sum(unresolved.values())
    graph.metadata["unresolved_call_kinds"] = dict(sorted(unresolved.items()))
    graph.metadata["unresolved_uses"] = sum(unresolved_uses.values())


def build_graph(project: Path, overrides: dict[str, bytes | None] | None = None) -> Graph:
    """Build a full graph; ``overrides`` provides virtual after-version file blobs."""
    project = project.resolve()
    graph = Graph({"project_name": project.name, "build_mode": "FULL"})
    graph.add_node(Node("project:root", "PROJECT", None, {"name": "root"}))
    overrides = overrides or {}
    seen: set[str] = set()
    for directory, child_dirs, filenames in os.walk(project):
        child_dirs[:] = sorted(name for name in child_dirs if name not in IGNORED_DIRECTORIES)
        for filename in sorted(filenames):
            path = Path(directory, filename)
            relative = path.relative_to(project).as_posix()
            seen.add(relative)
            raw = overrides[relative] if relative in overrides else path.read_bytes()
            if raw is not None and is_tracked_file(path):
                extract_blob_into_graph(graph, relative, raw)
    for relative in sorted(overrides.keys() - seen):
        raw = overrides[relative]
        if raw is not None and is_tracked_file(Path(relative)):
            extract_blob_into_graph(graph, relative, raw)
    resolve_relations(graph)
    return graph
