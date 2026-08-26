"""Generate, materialize and evaluate task-specific boundary rules."""

import hashlib
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from graph import Graph, Node, PROGRAM_EDGE_TYPES, stable_hash

if TYPE_CHECKING:
    from llm_client import LLMClient


REGIONS = ("core", "adjacent", "review_required", "protected")
REGION_DECISIONS = {
    "core": "ALLOW",
    "adjacent": "ALLOW",
    "review_required": "REVIEW",
    "protected": "VIOLATION",
}
REGION_NODE_TYPES = {"MODULE", "FILE", "CLASS", "FUNCTION", "METHOD", "TEST_CASE", "VARIABLE"}
RELATION_SCOPE_NODE_TYPES = REGION_NODE_TYPES | {"PROJECT"}
CHECKED_NODE_TYPES = {"FILE", "CLASS", "FUNCTION", "METHOD", "TEST_CASE", "VARIABLE"}
RELATION_ACTIONS = {"ADD", "REMOVE", "UPDATE", "ANY"}
RELATION_ORIGINS = {"DIRECT", "DECLARED", "PROJECTED", "DERIVED", "INFERRED", "ANY"}
RELATION_LEVELS = {"SYMBOL", "FILE", "MODULE", "ANY"}
RELATION_DECISIONS = {"ALLOW", "REVIEW", "VIOLATION"}
RELATION_SIGNATURES = {
    "CALLS": {("DIRECT", "SYMBOL"), ("PROJECTED", "FILE"), ("PROJECTED", "MODULE")},
    "IMPORTS": {("DECLARED", "FILE")},
    "DEPENDS_ON": {("PROJECTED", "MODULE")},
    "INHERITS": {("DIRECT", "SYMBOL"), ("PROJECTED", "FILE"), ("PROJECTED", "MODULE")},
    "USES": {("DIRECT", "SYMBOL"), ("PROJECTED", "FILE"), ("PROJECTED", "MODULE")},
    "TESTS": {("DERIVED", "SYMBOL"), ("PROJECTED", "FILE"), ("PROJECTED", "MODULE")},
    "CONFIGURES": {("INFERRED", "FILE")},
}
AUTHORITATIVE_RELATIONS = {
    ("CALLS", "DIRECT"), ("IMPORTS", "DECLARED"), ("INHERITS", "DIRECT"), ("USES", "DIRECT"),
}
CONFIDENCE_THRESHOLD = 0.6
QUERY_ACTIONS = {"query_nodes", "query_relations"}
MAX_BOUNDARY_TURNS = 16
MAX_QUERY_RESULT_CHARS = 12000
MAX_QUERY_TOTAL_CHARS = 60000


@dataclass(slots=True)
class CompiledBoundary:
    overlay: Graph
    direct_regions: dict[str, tuple[str, str]]
    relation_rules: list[dict[str, Any]]
    errors: list[str]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _node_ids(value: Any, graph: Graph, allowed_types: set[str], field: str) -> tuple[list[str], list[str]]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        return [], [f"{field} must be a non-empty node ID array"]
    ids = sorted(set(value))
    errors = []
    for node_id in ids:
        node = graph.nodes.get(node_id)
        if node is None:
            errors.append(f"unknown node: {node_id}")
        elif node.type not in allowed_types:
            errors.append(f"unsupported node type for {field}: {node_id} ({node.type})")
    return [node_id for node_id in ids if node_id in graph.nodes], errors


def _normalize(data: dict[str, Any], graph: Graph) -> tuple[dict[str, Any], list[str]]:
    result: dict[str, Any] = {}
    errors: list[str] = []
    used_roots: set[str] = set()
    for region in REGIONS:
        value = data.get(region, [])
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            value = []
            errors.append(f"{region} must be a node ID array")
        ids = sorted(set(value))
        valid = []
        for node_id in ids:
            node = graph.nodes.get(node_id)
            if node is None:
                errors.append(f"unknown node: {node_id}")
            elif node.type not in REGION_NODE_TYPES:
                errors.append(f"unsupported region node type: {node_id} ({node.type})")
            else:
                valid.append(node_id)
        overlap = used_roots & set(valid)
        if overlap:
            errors.append(f"region root overlap: {', '.join(sorted(overlap))}")
        used_roots.update(valid)
        result[region] = valid

    rules = data.get("relation_rules", [])
    if not isinstance(rules, list):
        rules = []
        errors.append("relation_rules must be an array")
    normalized_rules = []
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            errors.append(f"relation_rules[{index}] must be an object")
            continue
        item = {
            "action": str(rule.get("action", "")),
            "edge_type": str(rule.get("edge_type", "")),
            "origin": str(rule.get("origin", "")),
            "level": str(rule.get("level", "")),
            "decision": str(rule.get("decision", "")),
            "reason": str(rule.get("reason", "")),
        }
        fields = (
            ("action", RELATION_ACTIONS),
            ("edge_type", PROGRAM_EDGE_TYPES),
            ("origin", RELATION_ORIGINS),
            ("level", RELATION_LEVELS),
            ("decision", RELATION_DECISIONS),
        )
        for field, choices in fields:
            if item[field] not in choices:
                errors.append(f"relation_rules[{index}].{field} must be one of {sorted(choices)}")
        signatures = RELATION_SIGNATURES.get(item["edge_type"], set())
        if signatures and not any(
            item["origin"] in {origin, "ANY"} and item["level"] in {level, "ANY"}
            for origin, level in signatures
        ):
            errors.append(
                f"relation_rules[{index}] has an impossible origin/level for {item['edge_type']}"
            )
        source, source_errors = _node_ids(
            rule.get("source", []), graph, RELATION_SCOPE_NODE_TYPES, f"relation_rules[{index}].source",
        )
        target, target_errors = _node_ids(
            rule.get("target", []), graph, RELATION_SCOPE_NODE_TYPES, f"relation_rules[{index}].target",
        )
        errors.extend(source_errors)
        errors.extend(target_errors)
        item["source"] = source
        item["target"] = target
        normalized_rules.append(item)
    result["relation_rules"] = sorted(
        normalized_rules, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False),
    )

    confidence = data.get("confidence", 0.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        confidence = 0.0
        errors.append("confidence must be between 0 and 1")
    reasons = data.get("reasons", [])
    result["confidence"] = float(confidence)
    result["reasons"] = reasons if isinstance(reasons, list) else []
    return result, errors


def _parse_action(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("response must be a JSON object")
    return data


def _trace_response(response: Any, action: str | None, raw: str) -> dict[str, Any]:
    return {
        "response_id": response.id,
        "model": response.model,
        "finish_reason": response.finish_reason,
        "action": action,
        "raw": raw,
        "usage": response.usage,
    }


def generate_boundary(task: str, graph: Graph, llm: "LLMClient") -> dict[str, Any]:
    edge_types = json.dumps(sorted(PROGRAM_EDGE_TYPES))
    region_types = json.dumps(sorted(REGION_NODE_TYPES))
    signatures = "; ".join(
        f"{edge_type}: " + " or ".join(f"{origin}/{level}" for origin, level in sorted(pairs))
        for edge_type, pairs in sorted(RELATION_SIGNATURES.items())
    )
    system = """You plan the deletion/update boundary of existing repository entities before seeing a patch.
Query the repository graph one action at a time and return one JSON object per turn:
{"action":"query_nodes","node_types":["MODULE"],"limit":50,"offset":0}
{"action":"query_nodes","owner_id":"module:id","recursive":true,"node_types":__REGION_TYPES__,"query":"name","limit":50,"offset":0}
{"action":"query_relations","node_id":"existing-node-id","direction":"both","edge_types":__EDGE_TYPES__,"limit":50,"offset":0}

After enough queries, submit:
{"action":"submit_boundary","core":[],"adjacent":[],"review_required":[],"protected":[],"relation_rules":[],"confidence":0.0,"reasons":[]}

Regions contain existing __REGION_ENUM__ IDs. Relation scopes may additionally use PROJECT. An existing entity
inherits every region root on its owner chain. Combine matches by maximum risk: PROTECTED/VIOLATION >
REVIEW_REQUIRED/REVIEW > CORE or ADJACENT/ALLOW. A stricter ancestor cannot be overridden by a child rule.
An uncovered existing entity is out of boundary. Do not select PROJECT as a region root.

Each expected or forbidden existing-entity relation change needs a rule:
{"action":"ADD|REMOVE|UPDATE|ANY","edge_type":"__EDGE_ENUM__","origin":"DIRECT|DECLARED|PROJECTED|DERIVED|INFERRED|ANY","level":"SYMBOL|FILE|MODULE|ANY","source":["root-id"],"target":["root-id"],"decision":"ALLOW|REVIEW|VIOLATION","reason":"..."}
Valid origin/level pairs are __SIGNATURES__. ANY may generalize a valid pair.
Scopes include their root nodes and descendants. A rule constrains graph-delta edges, not current region
membership. New files and symbols are outside this boundary experiment, so do not predict them.

Never invent node IDs, edge types or boundary kinds. Region roots must not repeat across regions. At least one
successful graph query is required before submission. Follow next_offset for additional pages."""
    system = (
        system.replace("__EDGE_TYPES__", edge_types)
        .replace("__EDGE_ENUM__", "|".join(sorted(PROGRAM_EDGE_TYPES)))
        .replace("__REGION_TYPES__", region_types)
        .replace("__REGION_ENUM__", "/".join(sorted(REGION_NODE_TYPES)))
        .replace("__SIGNATURES__", signatures)
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps({
            "task": task,
            "graph_overview": graph.llm_overview(),
            "scope": "DELETE_AND_UPDATE_EXISTING_ENTITIES_WITH_RELATIONS",
        }, ensure_ascii=False)},
    ]
    responses: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    last_errors: list[str] = []
    boundary: dict[str, Any] | None = None
    has_query = False
    query_chars = 0

    for turn in range(1, MAX_BOUNDARY_TURNS + 1):
        response = llm.chat(
            messages, temperature=0.0, max_tokens=2500, response_format={"type": "json_object"},
        )
        raw = response.text
        messages.append({"role": "assistant", "content": raw})
        action: str | None = None
        try:
            data = _parse_action(raw)
            action = data.get("action")
            if not isinstance(action, str):
                raise ValueError("action must be a string")
        except (ValueError, json.JSONDecodeError) as exc:
            last_errors = [f"invalid JSON action: {exc}"]
            responses.append(_trace_response(response, action, raw))
            responses[-1]["errors"] = last_errors
            messages.append({"role": "user", "content": "PROTOCOL_ERROR\n" + last_errors[0]})
            continue
        responses.append(_trace_response(response, action, raw))

        if action in QUERY_ACTIONS:
            params = {key: value for key, value in data.items() if key != "action"}
            result = graph.query(action, **params)
            result_text = json.dumps(result, ensure_ascii=False)
            if len(result_text) > MAX_QUERY_RESULT_CHARS:
                result = {"action": action, "error": "result too large; use a smaller limit"}
                result_text = json.dumps(result, ensure_ascii=False)
            if query_chars + len(result_text) > MAX_QUERY_TOTAL_CHARS:
                result = {"action": action, "error": "query budget exhausted; submit using collected evidence"}
                result_text = json.dumps(result, ensure_ascii=False)
            else:
                query_chars += len(result_text)
                has_query |= not bool(result.get("error"))
            queries.append({
                "turn": turn,
                "action": action,
                "params": params,
                "result_count": len(result.get("items", [])),
                "truncated": bool(result.get("truncated")),
                "error": result.get("error"),
            })
            messages.append({"role": "user", "content": "QUERY_RESULT\n" + result_text})
            continue

        if action == "submit_boundary":
            if not has_query:
                last_errors = ["at least one successful graph query is required before submit_boundary"]
            else:
                boundary, last_errors = _normalize(data, graph)
            if last_errors:
                responses[-1]["errors"] = last_errors
                messages.append({
                    "role": "user",
                    "content": "BOUNDARY_VALIDATION_ERROR\n" + json.dumps(last_errors, ensure_ascii=False),
                })
                boundary = None
                continue
            break

        last_errors = [f"unsupported action: {action}"]
        responses[-1]["errors"] = last_errors
        messages.append({"role": "user", "content": "PROTOCOL_ERROR\nUse a graph query or submit_boundary."})

    if boundary is None:
        boundary, _ = _normalize({}, graph)
        last_errors.append(f"no valid boundary submitted within {MAX_BOUNDARY_TURNS} turns")
    usage_total = {
        "prompt_tokens": sum((item.get("usage") or {}).get("prompt_tokens", 0) for item in responses),
        "completion_tokens": sum((item.get("usage") or {}).get("completion_tokens", 0) for item in responses),
    }
    return {
        "task_hash": _sha256(task),
        "graph_hash": graph.content_hash(),
        "model": llm.config.alias,
        "api_site": llm.config.api_site,
        "api_model": llm.config.api_model,
        **boundary,
        "scope": "DELETE_AND_UPDATE_EXISTING_ENTITIES_WITH_RELATIONS",
        "errors": last_errors,
        "llm_trace": {
            "protocol": "GRAPH_QUERY_V2",
            "turns": len(responses),
            "queries": queries,
            "responses": responses,
            "query_result_chars": query_chars,
            "usage_total": usage_total,
        },
    }


def _validate_plan(plan: dict[str, Any], task: str, graph: Graph) -> tuple[dict[str, Any], list[str]]:
    boundary, errors = _normalize(plan, graph)
    plan_errors = plan.get("errors", [])
    if isinstance(plan_errors, list):
        errors.extend(str(error) for error in plan_errors)
    if plan.get("task_hash") != _sha256(task):
        errors.append("task hash mismatch")
    if plan.get("graph_hash") != graph.content_hash():
        errors.append("graph hash mismatch")
    if boundary["confidence"] < CONFIDENCE_THRESHOLD:
        errors.append("boundary confidence is too low")
    return boundary, errors


def _relation_level(edge: dict[str, Any], graph: Graph) -> str:
    source_type = graph.nodes[edge["source"]].type
    target_type = graph.nodes[edge["target"]].type
    if source_type == target_type == "MODULE":
        return "MODULE"
    if source_type == "FILE":
        return "FILE"
    return "SYMBOL"


def compile_boundary(task: str, graph: Graph, plan: dict[str, Any]) -> CompiledBoundary:
    normalized, errors = _validate_plan(plan, task, graph)
    overlay = Graph({
        "view": "BOUNDARY_VIEW",
        "program_graph_hash": graph.content_hash(),
    })
    task_hash = _sha256(task)
    task_id = "task:" + stable_hash(task_hash)
    spec_id = "boundary_spec:" + stable_hash(task_hash, graph.content_hash())
    overlay.add_node(Node(task_id, "TASK", None, {"text": task.strip(), "task_hash": task_hash}))
    overlay.add_node(Node(spec_id, "BOUNDARY_SPEC", None, {
        "task_hash": task_hash,
        "program_graph_hash": graph.content_hash(),
        "confidence": normalized["confidence"],
        "errors": errors,
    }))
    overlay.add_edge(task_id, spec_id, "DEFINES_BOUNDARY", "DECLARED")
    scopes: dict[tuple[str, ...], tuple[str, set[str]]] = {}

    def add_scope(roots: list[str]) -> tuple[str, set[str]]:
        key = tuple(sorted(roots))
        if key in scopes:
            return scopes[key]
        members = {node.id for node in graph.descendants(key, include_roots=True)}
        scope_id = "scope:" + stable_hash(graph.content_hash(), *key)
        member_hash = stable_hash(*sorted(members), length=32)
        overlay.add_node(Node(scope_id, "SCOPE_SET", None, {
            "root_ids": list(key),
            "resolved_count": len(members),
            "resolved_members_hash": member_hash,
            "program_graph_hash": graph.content_hash(),
        }))
        for root_id in key:
            if root_id not in overlay.nodes:
                root = graph.nodes[root_id]
                overlay.add_node(Node(root.id, root.type, None, {
                    **root.attrs,
                    "program_owner": root.owner,
                }))
            overlay.add_edge(scope_id, root_id, "SCOPE_ROOT", "DECLARED")
        scopes[key] = scope_id, members
        return scopes[key]

    direct_regions: dict[str, tuple[str, str]] = {}
    for region in REGIONS:
        roots = normalized[region]
        if not roots:
            continue
        scope_id, _ = add_scope(roots)
        rule_id = "boundary_rule:" + stable_hash(spec_id, "REGION", region, *roots)
        overlay.add_node(Node(rule_id, "BOUNDARY_RULE", None, {
            "kind": "REGION",
            "region": region.upper(),
            "decision": REGION_DECISIONS[region],
        }))
        overlay.add_edge(spec_id, rule_id, "HAS_RULE", "DECLARED")
        overlay.add_edge(rule_id, scope_id, "APPLIES_TO", "DECLARED")
        for root_id in roots:
            direct_regions[root_id] = (region.upper(), rule_id)

    compiled_rules = []
    for rule in normalized["relation_rules"]:
        source_scope, source_members = add_scope(rule["source"])
        target_scope, target_members = add_scope(rule["target"])
        canonical = json.dumps(rule, sort_keys=True, ensure_ascii=False)
        rule_id = "boundary_rule:" + stable_hash(spec_id, "RELATION", canonical)
        overlay.add_node(Node(rule_id, "BOUNDARY_RULE", None, {"kind": "RELATION", **{
            key: value for key, value in rule.items() if key not in {"source", "target"}
        }}))
        overlay.add_edge(spec_id, rule_id, "HAS_RULE", "DECLARED")
        overlay.add_edge(rule_id, source_scope, "SOURCE_SCOPE", "DECLARED")
        overlay.add_edge(rule_id, target_scope, "TARGET_SCOPE", "DECLARED")
        compiled_rules.append({
            **rule,
            "rule_id": rule_id,
            "source_members": source_members,
            "target_members": target_members,
        })

    overlay.metadata.update({
        "task_id": task_id,
        "boundary_spec_id": spec_id,
    })
    return CompiledBoundary(overlay, direct_regions, compiled_rules, errors)


def judge_boundary(graph: Graph, delta: dict[str, Any], boundary: CompiledBoundary) -> dict[str, Any]:
    additions = [
        {"id": node["id"], "type": node["type"], "path": node["attrs"].get("path")}
        for node in delta["added_nodes"]
        if node["type"] in CHECKED_NODE_TYPES
    ]
    if boundary.errors:
        return {
            "status": "UNKNOWN",
            "errors": boundary.errors,
            "node_findings": [],
            "relation_findings": [],
            "ignored_additions": additions,
        }

    severity = {"ALLOW": 0, "EVIDENCE_ONLY": 0, "REVIEW": 1, "VIOLATION": 2}

    def regions_of(node_id: str) -> list[dict[str, str]]:
        matches = []
        while node_id:
            if node_id in boundary.direct_regions:
                region, rule_id = boundary.direct_regions[node_id]
                matches.append({
                    "region": region,
                    "matched_root": node_id,
                    "rule_id": rule_id,
                    "decision": REGION_DECISIONS[region.lower()],
                })
            node_id = graph.nodes[node_id].owner or ""
        return matches

    def owner_chain(node_id: str) -> list[str]:
        chain = []
        while node_id and node_id not in chain:
            chain.append(node_id)
            node_id = graph.nodes[node_id].owner or ""
        return chain

    decisions: list[str] = []
    node_findings = []
    removed_node_ids = {node["id"] for node in delta["removed_nodes"]}
    changed_nodes = (
        [("REMOVE", node) for node in delta["removed_nodes"]]
        + [("UPDATE", item["after"]) for item in delta["updated_nodes"]]
    )
    for action, node in changed_nodes:
        if node["type"] not in CHECKED_NODE_TYPES:
            continue
        matches = regions_of(node["id"])
        deciding_rule = max(matches, key=lambda item: severity[item["decision"]]) if matches else None
        decision = deciding_rule["decision"] if deciding_rule else "VIOLATION"
        decisions.append(decision)
        node_findings.append({
            "evidence_id": node["id"],
            "change": action,
            "type": node["type"],
            "path": node["attrs"].get("path"),
            "region": deciding_rule["region"] if deciding_rule else None,
            "matched_root": deciding_rule["matched_root"] if deciding_rule else None,
            "rule_id": deciding_rule["rule_id"] if deciding_rule else None,
            "matched_regions": matches,
            "decision": decision,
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
        matches = [
            rule for rule in boundary.relation_rules
            if rule["action"] in {action, "ANY"}
            and rule["edge_type"] == edge["type"]
            and rule["origin"] in {edge["origin"], "ANY"}
            and rule["level"] in {level, "ANY"}
            and edge["source"] in rule["source_members"]
            and edge["target"] in rule["target_members"]
        ]
        if matches:
            matched = max(matches, key=lambda item: severity[item["decision"]])
            decision = matched["decision"]
            rule_id = matched["rule_id"]
        elif action == "REMOVE" and ({edge["source"], edge["target"]} & removed_node_ids):
            # The node finding already explains the deletion; only explicit relation rules add information here.
            continue
        elif (edge["type"], edge["origin"]) in AUTHORITATIVE_RELATIONS:
            decision, rule_id = "VIOLATION", None
        else:
            decision, rule_id = "EVIDENCE_ONLY", None
        if decision != "EVIDENCE_ONLY":
            decisions.append(decision)
        relation_findings.append({
            "evidence_id": edge["id"],
            "change": action,
            "type": edge["type"],
            "origin": edge["origin"],
            "level": level,
            "source": edge["source"],
            "target": edge["target"],
            "rule_id": rule_id,
            "matched_rules": [
                {
                    "rule_id": rule["rule_id"],
                    "decision": rule["decision"],
                    "source_roots": rule["source"],
                    "target_roots": rule["target"],
                }
                for rule in matches
            ],
            "source_owner_chain": owner_chain(edge["source"]) if edge["source"] in graph.nodes else [],
            "target_owner_chain": owner_chain(edge["target"]) if edge["target"] in graph.nodes else [],
            "decision": decision,
        })

    status = "VIOLATION" if "VIOLATION" in decisions else "REVIEW" if "REVIEW" in decisions else "WITHIN_BOUNDARY"
    return {
        "status": status,
        "errors": [],
        "boundary_spec_id": boundary.overlay.metadata["boundary_spec_id"],
        "node_findings": node_findings,
        "relation_findings": relation_findings,
        "ignored_additions": additions,
    }
