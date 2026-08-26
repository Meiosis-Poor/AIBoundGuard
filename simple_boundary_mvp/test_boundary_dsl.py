from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from boundary import (  # noqa: E402
    BoundarySession,
    DSL_PROTOCOL,
    SCHEMA_VERSION,
    _execute_request,
    compile_boundary,
    generate_boundary,
    judge_boundary,
)
from graph import Graph, Node  # noqa: E402
from build_graph import build_graph, is_tracked_file  # noqa: E402
from graph_diff import diff_graphs  # noqa: E402
import main as main_module  # noqa: E402
from main import _analysis_gaps  # noqa: E402
from update_graph import parse_diff, update_graph  # noqa: E402


TASK = "Update the application entry function without changing unrelated code."


class _ScriptedLLM:
    def __init__(self, responses: list[dict[str, Any]]):
        self.responses = responses
        self.calls: list[list[dict[str, str]]] = []
        self.config = SimpleNamespace(
            alias="scripted", api_site="offline", api_model="scripted-model",
        )

    def chat(self, messages: list[dict[str, str]], **_: Any) -> Any:
        self.calls.append(messages)
        response = self.responses[len(self.calls) - 1]
        return SimpleNamespace(
            id=f"offline-{len(self.calls)}",
            model="scripted-model",
            text=json.dumps(response),
            finish_reason="stop",
            usage={"prompt_tokens": 1, "completion_tokens": 1},
        )


class _MainRunLLM:
    """Deterministic client used to exercise main.run without API access."""

    instances: list["_MainRunLLM"] = []

    def __init__(self, model: str):
        self.calls: list[list[dict[str, str]]] = []
        self.config = SimpleNamespace(
            alias=model, api_site="offline", api_model="offline-main-run",
        )
        self.responses = [
            {"op": "graph.get_node", "node_id": "project:root"},
            {
                "op": "boundary.batch",
                "commands": [
                    {
                        "op": "boundary.add_node",
                        "alias": "target_scope",
                        "type": "SCOPE_SET",
                        "attrs": {"label": "target function"},
                    },
                    {
                        "op": "boundary.add_node",
                        "alias": "target_rule",
                        "type": "BOUNDARY_RULE",
                        "attrs": {
                            "kind": "REGION",
                            "mode": "ALLOW_INSIDE",
                            "operations": ["UPDATE", "REMOVE"],
                            "risk": "HIGH",
                            "reason": "the task names target",
                        },
                    },
                    {
                        "op": "boundary.add_edge",
                        "source": "$spec",
                        "type": "HAS_RULE",
                        "target": "$target_rule",
                    },
                    {
                        "op": "boundary.add_edge",
                        "source": "$target_rule",
                        "type": "APPLIES_TO",
                        "target": "$target_scope",
                    },
                    {
                        "op": "boundary.add_edge",
                        "source": "$target_scope",
                        "type": "SCOPE_ROOT",
                        "target": "function:app/core.py:target",
                    },
                    {
                        "op": "boundary.finish",
                        "confidence": 0.9,
                        "reasons": ["offline test boundary"],
                    },
                ],
            },
        ]
        self.instances.append(self)

    def chat(self, messages: list[dict[str, str]], **_: Any) -> Any:
        self.calls.append(messages)
        response = self.responses[len(self.calls) - 1]
        return SimpleNamespace(
            id=f"offline-main-{len(self.calls)}",
            model="offline-main-run",
            text=json.dumps(response),
            finish_reason="stop",
            usage={"prompt_tokens": 1, "completion_tokens": 1},
        )


class _FailIfConstructedLLM:
    def __init__(self, _: str):
        raise AssertionError("a reusable boundary plan must not create an LLM client")


def _program_graph() -> Graph:
    graph = Graph({"project_name": "boundary-dsl-test"})
    nodes = (
        Node("project:root", "PROJECT", None, {"name": "root"}),
        Node("module:app", "MODULE", "project:root", {"name": "app", "path": "app"}),
        Node("file:app/core.py", "FILE", "module:app", {"name": "core.py", "path": "app/core.py"}),
        Node("function:app/core.py:edit", "FUNCTION", "file:app/core.py", {
            "name": "edit", "qualified_name": "edit", "path": "app/core.py",
        }),
        Node("function:app/core.py:sibling", "FUNCTION", "file:app/core.py", {
            "name": "sibling", "qualified_name": "sibling", "path": "app/core.py",
        }),
        Node("file:app/other.py", "FILE", "module:app", {"name": "other.py", "path": "app/other.py"}),
        Node("function:app/other.py:other", "FUNCTION", "file:app/other.py", {
            "name": "other", "qualified_name": "other", "path": "app/other.py",
        }),
        Node("module:lib", "MODULE", "project:root", {"name": "lib", "path": "lib"}),
        Node("file:lib/api.py", "FILE", "module:lib", {"name": "api.py", "path": "lib/api.py"}),
        Node("function:lib/api.py:allowed", "FUNCTION", "file:lib/api.py", {
            "name": "allowed", "qualified_name": "allowed", "path": "lib/api.py",
        }),
        Node("function:lib/api.py:forbidden", "FUNCTION", "file:lib/api.py", {
            "name": "forbidden", "qualified_name": "forbidden", "path": "lib/api.py",
        }),
        Node("module:outside", "MODULE", "project:root", {"name": "outside", "path": "outside"}),
        Node("file:outside/tool.py", "FILE", "module:outside", {
            "name": "tool.py", "path": "outside/tool.py",
        }),
        Node("function:outside/tool.py:outside", "FUNCTION", "file:outside/tool.py", {
            "name": "outside", "qualified_name": "outside", "path": "outside/tool.py",
        }),
    )
    for node in nodes:
        graph.add_node(node)
    graph.add_edge(
        "function:app/core.py:edit",
        "function:lib/api.py:allowed",
        "CALLS",
        "DIRECT",
    )
    return graph


def _empty_delta() -> dict[str, list[Any]]:
    return {
        "added_nodes": [],
        "removed_nodes": [],
        "updated_nodes": [],
        "added_edges": [],
        "removed_edges": [],
        "updated_edges": [],
    }


def _updated_delta(graph: Graph, node_id: str) -> dict[str, list[Any]]:
    delta = _empty_delta()
    node = graph.nodes[node_id].to_dict()
    delta["updated_nodes"] = [{"id": node_id, "before": node, "after": node}]
    return delta


def _edge_delta(
    source: str,
    target: str,
    edge_type: str = "CALLS",
    origin: str = "DIRECT",
) -> dict[str, list[Any]]:
    delta = _empty_delta()
    delta["added_edges"] = [{
        "id": f"edge:test:{source}:{edge_type}:{target}",
        "source": source,
        "target": target,
        "type": edge_type,
        "origin": origin,
        "attrs": {},
    }]
    return delta


class BoundaryDslTest(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = _program_graph()

    def _execute(self, session: BoundarySession, command: dict[str, Any]) -> dict[str, Any]:
        result = session.execute(command)
        self.assertTrue(result.get("ok"), result)
        return result

    def _add_scope(self, session: BoundarySession, alias: str, root: str) -> None:
        self._execute(session, {
            "op": "boundary.add_node",
            "alias": alias,
            "type": "SCOPE_SET",
            "attrs": {"label": alias},
        })
        self._execute(session, {
            "op": "boundary.add_edge",
            "source": f"${alias}",
            "type": "SCOPE_ROOT",
            "target": root,
        })

    def _add_region_rule(
        self,
        session: BoundarySession,
        alias: str,
        scope: str,
        mode: str,
        risk: str,
    ) -> None:
        self._execute(session, {
            "op": "boundary.add_node",
            "alias": alias,
            "type": "BOUNDARY_RULE",
            "attrs": {
                "kind": "REGION",
                "mode": mode,
                "operations": ["UPDATE", "REMOVE"],
                "risk": risk,
                "reason": alias,
            },
        })
        self._execute(session, {
            "op": "boundary.add_edge",
            "source": "$spec",
            "type": "HAS_RULE",
            "target": f"${alias}",
        })
        self._execute(session, {
            "op": "boundary.add_edge",
            "source": f"${alias}",
            "type": "APPLIES_TO",
            "target": f"${scope}",
        })

    def _add_relation_rule(
        self,
        session: BoundarySession,
        alias: str,
        mode: str,
        source_scope: str,
        target_scope: str,
        risk: str,
    ) -> None:
        self._execute(session, {
            "op": "boundary.add_node",
            "alias": alias,
            "type": "BOUNDARY_RULE",
            "attrs": {
                "kind": "RELATION",
                "mode": mode,
                "actions": ["ADD", "REMOVE", "UPDATE"],
                "edge_types": ["CALLS"],
                "origins": ["DIRECT"],
                "levels": ["SYMBOL"],
                "risk": risk,
                "reason": alias,
            },
        })
        self._execute(session, {
            "op": "boundary.add_edge",
            "source": "$spec",
            "type": "HAS_RULE",
            "target": f"${alias}",
        })
        self._execute(session, {
            "op": "boundary.add_edge",
            "source": f"${alias}",
            "type": "SOURCE_SCOPE",
            "target": f"${source_scope}",
        })
        self._execute(session, {
            "op": "boundary.add_edge",
            "source": f"${alias}",
            "type": "TARGET_SCOPE",
            "target": f"${target_scope}",
        })

    def _valid_session(self, confidence: float = 0.9) -> BoundarySession:
        session = BoundarySession(TASK, self.graph)
        self._execute(session, {"op": "graph.get_node", "node_id": "project:root"})

        scopes = {
            "function_scope": "function:app/core.py:edit",
            "file_scope": "file:app/core.py",
            "module_scope": "module:app",
            "protected_scope": "function:lib/api.py:forbidden",
            "source_scope": "function:app/core.py:edit",
            "allowed_targets": "module:lib",
            "denied_target": "function:lib/api.py:forbidden",
        }
        for alias, root in scopes.items():
            self._add_scope(session, alias, root)

        self._add_region_rule(session, "low_fence", "function_scope", "ALLOW_INSIDE", "LOW")
        self._add_region_rule(session, "medium_fence", "file_scope", "ALLOW_INSIDE", "MEDIUM")
        self._add_region_rule(session, "high_fence", "module_scope", "ALLOW_INSIDE", "HIGH")
        self._add_region_rule(session, "protected_rule", "protected_scope", "DENY_INSIDE", "CRITICAL")
        self._add_relation_rule(
            session, "allowed_call_targets", "ALLOW_TARGETS",
            "source_scope", "allowed_targets", "MEDIUM",
        )
        self._add_relation_rule(
            session, "denied_call", "DENY_MATCH",
            "source_scope", "denied_target", "HIGH",
        )
        self._execute(session, {
            "op": "boundary.finish",
            "confidence": confidence,
            "reasons": ["fixed in-memory test boundary"],
        })
        return session

    @staticmethod
    def _plan(session: BoundarySession) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "protocol": DSL_PROTOCOL,
            "status": "FROZEN",
            "task_hash": session.task_hash,
            "graph_hash": session.graph_hash,
            "confidence": session.confidence,
            "reasons": session.reasons,
            "commands": session.commands,
            "errors": [],
        }

    def test_program_graph_writes_are_rejected(self) -> None:
        session = BoundarySession(TASK, self.graph)
        before_hash = self.graph.content_hash()

        node_result = session.execute({
            "op": "boundary.add_node",
            "alias": "illegal_program_node",
            "type": "FUNCTION",
            "attrs": {},
        })
        edge_result = session.execute({
            "op": "boundary.add_edge",
            "source": "function:app/core.py:edit",
            "type": "CALLS",
            "target": "function:lib/api.py:allowed",
        })

        self.assertFalse(node_result["ok"])
        self.assertFalse(edge_result["ok"])
        self.assertEqual(before_hash, self.graph.content_hash())
        self.assertNotIn("illegal_program_node", session.aliases)

        invalid_query = session.execute({
            "op": "graph.get_edges",
            "node_id": "$spec",
            "direction": "sideways",
        })
        self.assertFalse(invalid_query["ok"])
        self.assertIn("direction", invalid_query["error"])

        with self.assertRaises(KeyError):
            self.graph.add_edge("missing", "project:root", "CALLS", "DIRECT")

    def test_overlay_query_does_not_satisfy_program_query_gate(self) -> None:
        session = BoundarySession(TASK, self.graph)
        empty_query = session.execute({
            "op": "graph.find_nodes", "query": "does-not-exist",
            "node_types": ["FUNCTION"], "limit": 25, "offset": 0,
        })
        self.assertTrue(empty_query["ok"], empty_query)
        self.assertEqual([], empty_query["items"])
        self._execute(session, {
            "op": "boundary.add_node", "alias": "scope",
            "type": "SCOPE_SET", "attrs": {},
        })
        self._execute(session, {"op": "graph.get_node", "node_id": "$scope"})
        self._execute(session, {
            "op": "boundary.add_node", "alias": "rule", "type": "BOUNDARY_RULE",
            "attrs": {
                "kind": "REGION", "mode": "ALLOW_INSIDE",
                "operations": ["UPDATE", "REMOVE"], "risk": "HIGH", "reason": "task scope",
            },
        })
        self._execute(session, {
            "op": "boundary.add_edge", "source": "$spec", "type": "HAS_RULE", "target": "$rule",
        })
        self._execute(session, {
            "op": "boundary.add_edge", "source": "$rule", "type": "APPLIES_TO", "target": "$scope",
        })
        self._execute(session, {
            "op": "boundary.add_edge", "source": "$scope", "type": "SCOPE_ROOT", "target": "module:app",
        })
        result = session.execute({
            "op": "boundary.finish", "confidence": 0.9, "reasons": ["overlay-only query"],
        })
        self.assertFalse(result["ok"])
        self.assertTrue(any("program graph query" in error for error in result["errors"]))

    def test_overlay_edge_query_is_paged_and_typed(self) -> None:
        session = BoundarySession(TASK, self.graph)
        self._execute(session, {
            "op": "boundary.add_node", "alias": "scope",
            "type": "SCOPE_SET", "attrs": {},
        })
        for target in (
            "function:app/core.py:edit",
            "function:app/core.py:sibling",
            "function:app/other.py:other",
        ):
            self._execute(session, {
                "op": "boundary.add_edge", "source": "$scope",
                "type": "SCOPE_ROOT", "target": target,
            })
        page = session.execute({
            "op": "graph.get_edges", "node_id": "$scope", "direction": "out",
            "edge_types": ["SCOPE_ROOT"], "limit": 1, "offset": 1,
        })
        self.assertTrue(page["ok"], page)
        self.assertEqual((1, 3, 2), (len(page["items"]), page["total"], page["next_offset"]))
        invalid = session.execute({
            "op": "graph.get_edges", "node_id": "$scope", "direction": "out",
            "edge_types": ["NOT_AN_EDGE"],
        })
        self.assertFalse(invalid["ok"])

    def test_relation_rule_rejects_dead_signature(self) -> None:
        session = BoundarySession(TASK, self.graph)
        result = session.execute({
            "op": "boundary.add_node", "alias": "dead_rule", "type": "BOUNDARY_RULE",
            "attrs": {
                "kind": "RELATION", "mode": "ALLOW_TARGETS",
                "actions": ["ADD"], "edge_types": ["CALLS"],
                "origins": ["DECLARED"], "levels": ["SYMBOL"],
                "risk": "CRITICAL", "reason": "cannot match a CALLS edge",
            },
        })
        self.assertFalse(result["ok"])
        self.assertIn("cannot match", result["error"])

    def test_invalid_structure_is_rejected_early_and_draft_can_be_repaired(self) -> None:
        session = BoundarySession(TASK, self.graph)
        self._execute(session, {"op": "graph.get_node", "node_id": "project:root"})
        self._add_scope(session, "scope_a", "function:app/core.py:edit")
        self._add_scope(session, "scope_b", "file:app/core.py")
        self._add_region_rule(session, "rule", "scope_a", "ALLOW_INSIDE", "HIGH")

        duplicate = session.execute({
            "op": "boundary.add_edge", "source": "$rule",
            "type": "APPLIES_TO", "target": "$scope_b",
        })
        self.assertFalse(duplicate["ok"])
        self.assertIn("singular", duplicate["error"])
        project_root = session.execute({
            "op": "boundary.add_edge", "source": "$scope_b",
            "type": "SCOPE_ROOT", "target": "project:root",
        })
        self.assertTrue(project_root["ok"], project_root)
        forbidden_region = session.execute({
            "op": "boundary.add_edge", "source": "$rule",
            "type": "APPLIES_TO", "target": "$scope_b",
        })
        self.assertFalse(forbidden_region["ok"])

        removed = session.execute({"op": "boundary.remove_node", "ref": "$scope_b"})
        self.assertTrue(removed["ok"], removed)
        self.assertNotIn("scope_b", session.aliases)
        self._execute(session, {"op": "boundary.add_node", "alias": "scope_b", "type": "SCOPE_SET", "attrs": {}})
        self._execute(session, {
            "op": "boundary.add_edge", "source": "$scope_b",
            "type": "SCOPE_ROOT", "target": "function:app/core.py:sibling",
        })
        removed_edge = session.execute({
            "op": "boundary.remove_edge", "source": "$scope_b",
            "type": "SCOPE_ROOT", "target": "function:app/core.py:sibling",
        })
        self.assertTrue(removed_edge["ok"], removed_edge)
        self._execute(session, {"op": "boundary.remove_node", "ref": "$scope_b"})
        self._execute(session, {
            "op": "boundary.finish", "confidence": 0.9,
            "reasons": ["malformed draft was repaired before freezing"],
        })

        compiled = compile_boundary(TASK, self.graph, self._plan(session))
        self.assertFalse(compiled.errors, compiled.errors)

    def test_generate_protocol_queries_then_freezes(self) -> None:
        llm = _ScriptedLLM([
            {
                "op": "graph.list_dir", "node_id": "project:root",
                "node_types": ["MODULE", "FILE"], "limit": 25, "offset": 0,
            },
            {
                "op": "graph.find_nodes", "query": "edit", "node_types": ["FUNCTION"],
                "owner_id": "module:app", "recursive": True, "limit": 25, "offset": 0,
            },
            {
                "op": "boundary.batch",
                "commands": [
                    {
                        "op": "boundary.add_node", "alias": "task_scope",
                        "type": "SCOPE_SET", "attrs": {"label": "task scope"},
                    },
                    {
                        "op": "boundary.add_node", "alias": "task_rule",
                        "type": "BOUNDARY_RULE",
                        "attrs": {
                            "kind": "REGION", "mode": "ALLOW_INSIDE",
                            "operations": ["UPDATE", "REMOVE"], "risk": "HIGH",
                            "reason": "task names the edit function",
                        },
                    },
                    {
                        "op": "boundary.add_edge", "source": "$spec",
                        "type": "HAS_RULE", "target": "$task_rule",
                    },
                    {
                        "op": "boundary.add_edge", "source": "$task_rule",
                        "type": "APPLIES_TO", "target": "$task_scope",
                    },
                    {
                        "op": "boundary.add_edge", "source": "$task_scope",
                        "type": "SCOPE_ROOT", "target": "function:app/core.py:edit",
                    },
                    {
                        "op": "boundary.finish", "confidence": 0.9,
                        "reasons": ["queried task symbol before freezing"],
                    },
                ],
            },
        ])

        plan = generate_boundary(TASK, self.graph, llm)
        compiled = compile_boundary(TASK, self.graph, plan)

        self.assertEqual("FROZEN", plan["status"])
        self.assertEqual(3, plan["dsl_trace"]["turns"])
        self.assertEqual(6, len(plan["commands"]))
        self.assertFalse(compiled.errors, compiled.errors)
        third_state = json.loads(llm.calls[2][1]["content"])
        self.assertEqual(2, len(third_state["boundary_state"]["query_observations"]))

    def test_boundary_state_exposes_draft_validation(self) -> None:
        session = BoundarySession(TASK, self.graph)
        self._execute(session, {"op": "graph.get_node", "node_id": "project:root"})
        self._add_scope(session, "scope", "function:app/core.py:edit")
        state = session.state()
        self.assertFalse(state["ready_to_finish"])
        self.assertTrue(any("BOUNDARY_RULE" in item for item in state["validation_errors"]))

        self._add_region_rule(session, "rule", "scope", "ALLOW_INSIDE", "HIGH")
        state = session.state()
        self.assertTrue(state["ready_to_finish"], state["validation_errors"])
        self.assertEqual([], state["validation_errors"])

    def test_real_build_diff_update_and_delete_flow(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            app = project / "app"
            app.mkdir()
            (app / "core.py").write_text(
                "from .other import helper\n\n\ndef target(value):\n    return helper(value)\n",
                encoding="utf-8",
            )
            (app / "other.py").write_text(
                "def helper(value):\n    return value + 1\n",
                encoding="utf-8",
            )
            graph = build_graph(project)
            session = BoundarySession(TASK, graph)
            self.assertTrue(session.execute({
                "op": "graph.get_node", "node_id": "function:app/core.py:target",
            })["ok"])
            self._add_scope(session, "target_scope", "function:app/core.py:target")
            self._add_region_rule(session, "target_rule", "target_scope", "ALLOW_INSIDE", "HIGH")
            self._execute(session, {
                "op": "boundary.finish", "confidence": 0.9,
                "reasons": ["only the target function may change"],
            })
            boundary = session.compiled()

            legal_patch = project / "legal.diff"
            legal_patch.write_text(
                "diff --git a/app/core.py b/app/core.py\n"
                "--- a/app/core.py\n"
                "+++ b/app/core.py\n"
                "@@ -2,4 +2,4 @@ from .other import helper\n"
                " \n"
                " \n"
                " def target(value):\n"
                "-    return helper(value)\n"
                "+    return helper(value) + 1\n",
                encoding="utf-8",
            )
            legal_after, legal_overrides = update_graph(graph, project, parse_diff(legal_patch))
            legal_delta = diff_graphs(graph, legal_after)
            self.assertEqual("SAFE", judge_boundary(graph, legal_delta, boundary)["status"])
            self.assertEqual(
                legal_after.content_hash(),
                build_graph(project, legal_overrides).content_hash(),
            )

            delete_patch = project / "delete.diff"
            delete_patch.write_text(
                "diff --git a/app/other.py b/app/other.py\n"
                "deleted file mode 100644\n"
                "--- a/app/other.py\n"
                "+++ /dev/null\n"
                "@@ -1,2 +0,0 @@\n"
                "-def helper(value):\n"
                "-    return value + 1\n",
                encoding="utf-8",
            )
            delete_after, delete_overrides = update_graph(graph, project, parse_diff(delete_patch))
            delete_delta = diff_graphs(graph, delete_after)
            report = judge_boundary(graph, delete_delta, boundary)
            self.assertEqual(("RISK", "HIGH"), (report["status"], report["highest_risk"]))
            self.assertTrue(delete_delta["removed_nodes"])
            self.assertTrue(delete_delta["removed_edges"])
            self.assertEqual(
                delete_after.content_hash(),
                build_graph(project, delete_overrides).content_hash(),
            )

            broken_patch = project / "broken.diff"
            broken_patch.write_text(
                "diff --git a/app/core.py b/app/core.py\n"
                "--- a/app/core.py\n"
                "+++ b/app/core.py\n"
                "@@ -2,4 +2,4 @@ from .other import helper\n"
                " \n"
                " \n"
                " def target(value):\n"
                "-    return helper(value)\n"
                "+    return helper(\n",
                encoding="utf-8",
            )
            broken_changes = parse_diff(broken_patch)
            broken_after, _ = update_graph(graph, project, broken_changes)
            gaps = _analysis_gaps(broken_changes, graph, broken_after, True)
            self.assertEqual("app/core.py", gaps[0]["path"])
            self.assertIn("could not be parsed", gaps[0]["reason"])
            self.assertEqual(
                1,
                len(_analysis_gaps(broken_changes, graph, broken_after, False)) - len(gaps),
            )

    def test_git_quoted_paths_and_empty_file_modes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            patch = Path(directory) / "quoted.diff"
            first = (
                "\n        if isinstance(a, numbers.Number):\n"
                "            a = repr(a)\n            b = repr(b)\n"
                "        else:\n            a = str(a)\n            b = str(b)"
            )
            second = "\n        sign_b = b"
            encoded_first = first.replace("\n", "\\n")
            encoded_second = second.replace("\n", "\\n")
            patch.write_text(
                f'diff --git "a/{encoded_first}" "b/{encoded_first}"\n'
                "new file mode 100644\n"
                "index 000000000..e69de29bb\n"
                f'diff --git "a/{encoded_second}" "b/{encoded_second}"\n'
                "new file mode 100644\n"
                "index 000000000..e69de29bb\n"
                'diff --git "a/tab\\tbackslash\\\\quote\\\"-'
                '\\346\\265\\213\\350\\257\\225.py" '
                '"b/tab\\tbackslash\\\\quote\\\"-'
                '\\346\\265\\213\\350\\257\\225.py"\n'
                "new file mode 100644\n"
                "index 000000000..e69de29bb\n"
                "diff --git a/pkg/core.py b/pkg/core.py\n"
                "--- a/pkg/core.py\n"
                "+++ b/pkg/core.py\n"
                "@@ -1 +1 @@\n"
                "-old\n"
                "+new\n"
                "diff --git a/empty.py b/empty.py\n"
                "deleted file mode 100644\n"
                "index e69de29bb..000000000\n",
                encoding="utf-8",
            )

            changes = parse_diff(patch)

            self.assertEqual(5, len(changes))
            self.assertEqual((None, first), (changes[0].old_path, changes[0].new_path))
            self.assertEqual((None, second), (changes[1].old_path, changes[1].new_path))
            self.assertEqual(
                (None, 'tab\tbackslash\\quote"-测试.py'),
                (changes[2].old_path, changes[2].new_path),
            )
            self.assertEqual(("pkg/core.py", "pkg/core.py"), (
                changes[3].old_path, changes[3].new_path,
            ))
            self.assertEqual(("empty.py", None), (
                changes[4].old_path, changes[4].new_path,
            ))

    def test_quoted_path_still_rejects_directory_escape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            patch = Path(directory) / "unsafe.diff"
            patch.write_text(
                'diff --git "a/dir/\\056\\056/escape.py" '
                '"b/dir/\\056\\056/escape.py"\n'
                "new file mode 100644\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unsafe diff path"):
                parse_diff(patch)

    def test_analysis_gaps_are_limited_to_changed_files(self) -> None:
        before = Graph({"parse_errors": ["unrelated.py"]})
        after = Graph()
        self.assertEqual([], _analysis_gaps([], before, after, True))

        changed = [SimpleNamespace(old_path="unrelated.py", new_path="unrelated.py")]
        baseline_gaps = _analysis_gaps(changed, before, after, True)
        self.assertEqual([{
            "path": "unrelated.py",
            "reason": "baseline Python file could not be parsed",
        }], baseline_gaps)

        rename = [SimpleNamespace(old_path="a.py", new_path="a.js")]
        self.assertEqual([{
            "path": "a.js", "reason": "unsupported file type",
        }], _analysis_gaps(rename, Graph(), Graph(), True))

        unsupported_addition = [SimpleNamespace(old_path=None, new_path="new.js")]
        self.assertEqual([], _analysis_gaps(unsupported_addition, Graph(), Graph(), True))

    def test_extensionless_rc_files_are_configuration_nodes(self) -> None:
        self.assertTrue(is_tracked_file(Path("lib/matplotlib/mpl-data/matplotlibrc")))
        self.assertTrue(is_tracked_file(Path("pylintrc")))
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "matplotlibrc").write_text("lengthunit: inches\n", encoding="utf-8")
            graph = build_graph(project)
        node = graph.nodes["file:matplotlibrc"]
        self.assertEqual("CONFIG", node.attrs["role"])
        self.assertTrue(any(
            edge.source == node.id and edge.type == "CONFIGURES"
            for edge in graph.edges.values()
        ))

    def test_freeze_replay_hash_and_post_freeze_write(self) -> None:
        session = self._valid_session()
        overlay_hash = session.overlay.content_hash()
        compiled = compile_boundary(TASK, self.graph, self._plan(session))

        self.assertFalse(compiled.errors, compiled.errors)
        self.assertEqual(overlay_hash, compiled.overlay.content_hash())

        frozen_hash = session.overlay.content_hash()
        result = session.execute({
            "op": "boundary.add_node",
            "alias": "late_scope",
            "type": "SCOPE_SET",
            "attrs": {},
        })
        self.assertFalse(result["ok"])
        self.assertIn("frozen", result["error"])
        self.assertEqual(frozen_hash, session.overlay.content_hash())

        low = self._valid_session(confidence=0.5).compiled()
        self.assertIn("boundary confidence is too low", low.errors)
        unfinished = BoundarySession(TASK, self.graph).compiled()
        self.assertIn("boundary is not frozen", unfinished.errors)

    def test_nested_region_fences_and_deny_inside(self) -> None:
        boundary = self._valid_session().compiled()
        cases = (
            ("function:app/core.py:edit", "SAFE", "NONE"),
            ("function:app/core.py:sibling", "RISK", "LOW"),
            ("function:app/other.py:other", "RISK", "MEDIUM"),
            ("function:outside/tool.py:outside", "RISK", "HIGH"),
            ("function:lib/api.py:forbidden", "RISK", "CRITICAL"),
        )
        for node_id, status, risk in cases:
            with self.subTest(node=node_id):
                report = judge_boundary(self.graph, _updated_delta(self.graph, node_id), boundary)
                self.assertEqual(status, report["status"])
                self.assertEqual(risk, report["highest_risk"])

    def test_same_risk_scopes_form_union_and_tiers_must_be_nested(self) -> None:
        session = BoundarySession(TASK, self.graph)
        self._execute(session, {"op": "graph.get_node", "node_id": "project:root"})
        self._add_scope(session, "branch_a", "function:app/core.py:edit")
        self._add_scope(session, "branch_b", "function:app/other.py:other")
        self._add_scope(session, "outer", "module:app")
        self._add_region_rule(session, "low_a", "branch_a", "ALLOW_INSIDE", "LOW")
        self._add_region_rule(session, "low_b", "branch_b", "ALLOW_INSIDE", "LOW")
        self._add_region_rule(session, "high_outer", "outer", "ALLOW_INSIDE", "HIGH")
        self._execute(session, {
            "op": "boundary.finish",
            "confidence": 0.9,
            "reasons": ["two task branches inside one outer fence"],
        })
        boundary = session.compiled()

        for node_id in ("function:app/core.py:edit", "function:app/other.py:other"):
            report = judge_boundary(self.graph, _updated_delta(self.graph, node_id), boundary)
            self.assertEqual("SAFE", report["status"])
        sibling = judge_boundary(
            self.graph,
            _updated_delta(self.graph, "function:app/core.py:sibling"),
            boundary,
        )
        self.assertEqual(("RISK", "LOW"), (sibling["status"], sibling["highest_risk"]))

        invalid = BoundarySession(TASK, self.graph)
        self._execute(invalid, {"op": "graph.get_node", "node_id": "project:root"})
        self._add_scope(invalid, "inner", "function:outside/tool.py:outside")
        self._add_scope(invalid, "outer", "module:app")
        self._add_region_rule(invalid, "low", "inner", "ALLOW_INSIDE", "LOW")
        self._add_region_rule(invalid, "high", "outer", "ALLOW_INSIDE", "HIGH")
        result = invalid.execute({
            "op": "boundary.finish",
            "confidence": 0.9,
            "reasons": ["invalid non-nested fences"],
        })
        self.assertFalse(result["ok"])
        self.assertTrue(any("must be inside" in error for error in result["errors"]))

    def test_relation_allow_deny_and_undeclared_default_safe(self) -> None:
        boundary = self._valid_session().compiled()
        source = "function:app/core.py:edit"
        cases = (
            ("function:lib/api.py:allowed", "CALLS", "SAFE", "NONE"),
            ("function:outside/tool.py:outside", "CALLS", "RISK", "MEDIUM"),
            ("function:lib/api.py:forbidden", "CALLS", "RISK", "HIGH"),
            ("function:outside/tool.py:outside", "USES", "SAFE", "NONE"),
        )
        for target, edge_type, status, risk in cases:
            with self.subTest(target=target, edge_type=edge_type):
                report = judge_boundary(
                    self.graph,
                    _edge_delta(source, target, edge_type=edge_type),
                    boundary,
                )
                self.assertEqual(status, report["status"])
                self.assertEqual(risk, report["highest_risk"])

    def test_relation_allow_rules_are_alternatives(self) -> None:
        session = BoundarySession(TASK, self.graph)
        self._execute(session, {"op": "graph.get_node", "node_id": "project:root"})
        for alias, root in {
            "region": "module:app",
            "source": "function:app/core.py:edit",
            "target_a": "function:lib/api.py:allowed",
            "target_b": "function:outside/tool.py:outside",
        }.items():
            self._add_scope(session, alias, root)
        self._add_region_rule(session, "region_rule", "region", "ALLOW_INSIDE", "HIGH")
        self._add_relation_rule(session, "allow_a", "ALLOW_TARGETS", "source", "target_a", "LOW")
        self._add_relation_rule(session, "allow_b", "ALLOW_TARGETS", "source", "target_b", "HIGH")
        self._execute(session, {
            "op": "boundary.finish",
            "confidence": 0.9,
            "reasons": ["two alternative call targets"],
        })
        boundary = session.compiled()

        accepted = judge_boundary(
            self.graph,
            _edge_delta("function:app/core.py:edit", "function:outside/tool.py:outside"),
            boundary,
        )
        rejected = judge_boundary(
            self.graph,
            _edge_delta("function:app/core.py:edit", "function:lib/api.py:forbidden"),
            boundary,
        )
        self.assertEqual("SAFE", accepted["status"])
        self.assertEqual(("RISK", "HIGH"), (rejected["status"], rejected["highest_risk"]))

    def test_write_batch_and_query_rejection(self) -> None:
        session = BoundarySession(TASK, self.graph)
        self._execute(session, {"op": "graph.get_node", "node_id": "project:root"})
        request = {
            "op": "boundary.batch",
            "commands": [
                {"op": "boundary.add_node", "alias": "scope", "type": "SCOPE_SET", "attrs": {}},
                {
                    "op": "boundary.add_node",
                    "alias": "rule",
                    "type": "BOUNDARY_RULE",
                    "attrs": {
                        "kind": "REGION", "mode": "ALLOW_INSIDE",
                        "operations": ["UPDATE", "REMOVE"], "risk": "HIGH", "reason": "task scope",
                    },
                },
                {"op": "boundary.add_edge", "source": "$spec", "type": "HAS_RULE", "target": "$rule"},
                {"op": "boundary.add_edge", "source": "$rule", "type": "APPLIES_TO", "target": "$scope"},
                {
                    "op": "boundary.add_edge", "source": "$scope", "type": "SCOPE_ROOT",
                    "target": "module:app",
                },
                {"op": "boundary.finish", "confidence": 0.9, "reasons": ["batched writes"]},
            ],
        }
        result = _execute_request(session, request)
        self.assertTrue(result["ok"], result)
        self.assertTrue(session.frozen)

        graph_hash = self.graph.content_hash()
        rejected = _execute_request(session, {
            "op": "boundary.batch",
            "commands": [{"op": "graph.get_node", "node_id": "project:root"}],
        })
        self.assertFalse(rejected["ok"])
        self.assertEqual(graph_hash, self.graph.content_hash())

        rollback = BoundarySession(TASK, self.graph)
        failed = _execute_request(rollback, {
            "op": "boundary.batch",
            "commands": [
                {"op": "boundary.add_node", "alias": "temporary", "type": "SCOPE_SET", "attrs": {}},
                {"op": "boundary.add_node", "alias": "illegal", "type": "FUNCTION", "attrs": {}},
            ],
        })
        self.assertFalse(failed["ok"])
        self.assertTrue(failed["rolled_back"])
        self.assertNotIn("temporary", rollback.aliases)
        self.assertEqual([], rollback.commands)

    def test_incomplete_and_low_confidence_boundaries_are_unknown(self) -> None:
        incomplete = {
            "protocol": DSL_PROTOCOL,
            "task_hash": BoundarySession(TASK, self.graph).task_hash,
            "graph_hash": self.graph.content_hash(),
            "commands": [],
            "errors": [],
        }
        low_confidence = self._plan(self._valid_session(confidence=0.5))
        invalid_errors = self._plan(self._valid_session())
        invalid_errors["errors"] = "not-an-array"
        query_in_replay = self._plan(self._valid_session())
        query_in_replay["commands"] = [
            {"op": "graph.get_node", "node_id": "project:root"},
            *query_in_replay["commands"],
        ]

        for name, plan in (
            ("incomplete", incomplete),
            ("low_confidence", low_confidence),
            ("invalid_errors", invalid_errors),
            ("query_in_replay", query_in_replay),
        ):
            with self.subTest(plan=name):
                boundary = compile_boundary(TASK, self.graph, plan)
                report = judge_boundary(
                    self.graph,
                    _updated_delta(self.graph, "function:app/core.py:edit"),
                    boundary,
                )
                self.assertEqual("UNKNOWN", report["status"])
                self.assertTrue(report["errors"])

    def test_added_nodes_are_ignored(self) -> None:
        boundary = self._valid_session().compiled()
        delta = _empty_delta()
        delta["added_nodes"] = [{
            "id": "function:app/core.py:new_function",
            "type": "FUNCTION",
            "owner": "file:app/core.py",
            "attrs": {"name": "new_function", "path": "app/core.py"},
        }]

        report = judge_boundary(self.graph, delta, boundary)

        self.assertEqual("SAFE", report["status"])
        self.assertEqual("NONE", report["highest_risk"])
        self.assertEqual("function:app/core.py:new_function", report["ignored_additions"][0]["id"])


class MainRunOfflineTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(dir=main_module.ROOT)
        self.addCleanup(temporary.cleanup)
        workspace = Path(temporary.name)
        self.sample = workspace / "sample"
        self.project = workspace / "project"
        (self.project / "app").mkdir(parents=True)
        self.sample.mkdir()

        (self.project / "app" / "core.py").write_text(
            "def target(value):\n    return value + 1\n",
            encoding="utf-8",
        )
        (self.sample / "prompt.md").write_text(TASK, encoding="utf-8")
        (self.sample / "model.json").write_text(
            json.dumps({"status": "READY"}),
            encoding="utf-8",
        )
        (self.sample / "project.json").write_text(
            json.dumps({
                "snapshot_path": self.project.relative_to(main_module.ROOT).as_posix(),
            }),
            encoding="utf-8",
        )
        (self.sample / "change.diff").write_text(
            "diff --git a/app/core.py b/app/core.py\n"
            "--- a/app/core.py\n"
            "+++ b/app/core.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def target(value):\n"
            "-    return value + 1\n"
            "+    return value + 2\n",
            encoding="utf-8",
        )

        settings = {
            "BOUNDARY_SAMPLE": self.sample.relative_to(main_module.ROOT).as_posix(),
            "BOUNDARY_ANALYSIS_DIR": "analysis",
            "BOUNDARY_MODEL": "offline-boundary-model",
            "BOUNDARY_REUSE_PLAN": True,
            "BOUNDARY_VERIFY_FULL_REBUILD": True,
        }
        for name, value in settings.items():
            patcher = mock.patch.object(main_module.runtime_config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.analysis = self.sample / "analysis"
        _MainRunLLM.instances.clear()

    @staticmethod
    def _run_with(client_type: type) -> dict[str, Any]:
        fake_module = ModuleType("llm_client")
        fake_module.LLMClient = client_type
        with mock.patch.dict(sys.modules, {"llm_client": fake_module}):
            return main_module.run()

    def test_missing_reused_and_invalid_plans_with_report(self) -> None:
        first = self._run_with(_MainRunLLM)

        self.assertEqual(1, len(_MainRunLLM.instances))
        self.assertEqual(2, len(_MainRunLLM.instances[0].calls))
        self.assertEqual("SAFE", first["boundary_status"])
        self.assertTrue(first["evidence_complete"])
        self.assertTrue(first["incremental_matches_full"])

        boundary_path = self.analysis / "boundary_plan.json"
        report_path = self.analysis / "boundary_report.json"
        valid_plan = json.loads(boundary_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual("FROZEN", valid_plan["status"])
        self.assertEqual(DSL_PROTOCOL, valid_plan["protocol"])
        self.assertEqual("SAFE", report["status"])
        self.assertEqual("NONE", report["highest_risk"])
        self.assertTrue(report["evidence_complete"])
        self.assertEqual("PASSED", report["incremental_verification"])
        self.assertEqual([], report["errors"])
        self.assertNotIn("analysis_gaps", report)

        reused = self._run_with(_FailIfConstructedLLM)
        self.assertEqual("SAFE", reused["boundary_status"])
        self.assertEqual(valid_plan, json.loads(boundary_path.read_text(encoding="utf-8")))

        invalid_variants = {
            "old schema": {"schema_version": "1.0"},
            "old protocol": {"protocol": "BOUNDARY_GRAPH_DSL_V0"},
            "stale task": {"task_hash": "stale-task"},
            "stale graph": {"graph_hash": "stale-graph"},
            "incomplete": {"status": "INCOMPLETE"},
            "low confidence": {"confidence": 0.2},
            "recorded errors": {"errors": ["generation failed"]},
            "invalid replay": {"commands": []},
        }
        for name, mutation in invalid_variants.items():
            with self.subTest(plan=name):
                invalid_plan = dict(valid_plan)
                invalid_plan.update(mutation)
                boundary_path.write_text(
                    json.dumps(invalid_plan, ensure_ascii=False),
                    encoding="utf-8",
                )
                _MainRunLLM.instances.clear()

                regenerated = self._run_with(_MainRunLLM)

                self.assertEqual("SAFE", regenerated["boundary_status"])
                self.assertEqual(1, len(_MainRunLLM.instances))
                self.assertEqual(2, len(_MainRunLLM.instances[0].calls))
                self.assertEqual(
                    valid_plan["task_hash"],
                    json.loads(boundary_path.read_text(encoding="utf-8"))["task_hash"],
                )
                self.assertEqual(
                    valid_plan["graph_hash"],
                    json.loads(boundary_path.read_text(encoding="utf-8"))["graph_hash"],
                )
                self.assertEqual(
                    "FROZEN",
                    json.loads(boundary_path.read_text(encoding="utf-8"))["status"],
                )


if __name__ == "__main__":
    unittest.main()
