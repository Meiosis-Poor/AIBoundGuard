from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
for path in (HERE, WORKSPACE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from boundary_v1 import compile_boundary, judge_boundary  # noqa: E402
from graph import Graph, Node  # noqa: E402


DATASET_ROOT = WORKSPACE / "ai_patch_dataset" / "samples"
OLD_ANALYSIS = "boundary_analysis"
NEW_ANALYSIS = "boundary_analysis_ancestor"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _delta_node(node_id: str, node_type: str = "FUNCTION") -> dict[str, Any]:
    return {"id": node_id, "type": node_type, "owner": None, "attrs": {"name": node_id}}


def _empty_delta() -> dict[str, list]:
    return {
        "added_nodes": [], "removed_nodes": [], "updated_nodes": [],
        "added_edges": [], "removed_edges": [], "updated_edges": [],
    }


def self_check() -> None:
    """验证节点 OR 聚合、无规则默认值和边关系规则最高风险合并。"""
    graph = Graph({"project_name": "self-check"})
    graph.add_node(Node("project:root", "PROJECT"))
    graph.add_node(Node("module:secure", "MODULE", "project:root"))
    graph.add_node(Node("file:secure.py", "FILE", "module:secure"))
    graph.add_node(Node("function:secure.py:edit", "FUNCTION", "file:secure.py"))
    graph.add_node(Node("module:public", "MODULE", "project:root"))
    graph.add_node(Node("file:public.py", "FILE", "module:public"))
    graph.add_node(Node("function:public.py:read", "FUNCTION", "file:public.py"))

    def plan(**regions: list[str]) -> dict[str, Any]:
        return {
            **{name: regions.get(name, []) for name in ("core", "adjacent", "review_required", "protected")},
            "relation_rules": [], "confidence": 1.0,
            "task_hash": "", "graph_hash": "",
        }

    task = "edit"
    base = plan(protected=["module:secure"], core=["function:secure.py:edit"])
    import hashlib
    base["task_hash"] = hashlib.sha256(task.encode()).hexdigest()
    base["graph_hash"] = graph.content_hash()
    delta = _empty_delta()
    delta["updated_nodes"] = [{"id": "function:secure.py:edit", "before": _delta_node("function:secure.py:edit"), "after": _delta_node("function:secure.py:edit")}]
    result = judge_boundary(graph, delta, compile_boundary(task, graph, base))
    assert result["status"] == "VIOLATION", result
    assert {item["matched_root"] for item in result["node_findings"][0]["matched_regions"]} == {"module:secure", "function:secure.py:edit"}

    review = plan(review_required=["module:secure"], core=["function:secure.py:edit"])
    review["task_hash"], review["graph_hash"] = base["task_hash"], base["graph_hash"]
    assert judge_boundary(graph, delta, compile_boundary(task, graph, review))["status"] == "REVIEW"

    allowed = plan(core=["module:secure"])
    allowed["task_hash"], allowed["graph_hash"] = base["task_hash"], base["graph_hash"]
    assert judge_boundary(graph, delta, compile_boundary(task, graph, allowed))["status"] == "WITHIN_BOUNDARY"

    no_rule = plan()
    no_rule["task_hash"], no_rule["graph_hash"] = base["task_hash"], base["graph_hash"]
    outside = _empty_delta()
    outside["updated_nodes"] = [{"id": "function:public.py:read", "before": _delta_node("function:public.py:read"), "after": _delta_node("function:public.py:read")}]
    assert judge_boundary(graph, outside, compile_boundary(task, graph, no_rule))["status"] == "VIOLATION"

    # 边不读取最近区域，而是匹配源/目标 scope 上的全部关系规则，并取最高风险。
    edge = {"id": "edge:x", "source": "function:secure.py:edit", "target": "function:public.py:read", "type": "CALLS", "origin": "DIRECT", "attrs": {}}
    edge_plan = plan(core=["module:secure", "module:public"])
    edge_plan["task_hash"], edge_plan["graph_hash"] = base["task_hash"], base["graph_hash"]
    edge_plan["relation_rules"] = [
        {"action": "ADD", "edge_type": "CALLS", "origin": "DIRECT", "level": "SYMBOL",
         "source": ["module:secure"], "target": ["module:public"], "decision": "ALLOW", "reason": "broad"},
        {"action": "ADD", "edge_type": "CALLS", "origin": "DIRECT", "level": "SYMBOL",
         "source": ["function:secure.py:edit"], "target": ["function:public.py:read"], "decision": "VIOLATION", "reason": "specific"},
    ]
    edge_delta = _empty_delta()
    edge_delta["added_edges"] = [edge]
    edge_result = judge_boundary(graph, edge_delta, compile_boundary(task, graph, edge_plan))
    assert edge_result["status"] == "VIOLATION", edge_result
    assert len(edge_result["relation_findings"][0]["matched_rules"]) == 2


def sample_dirs() -> list[Path]:
    return sorted(
        path.parent.parent
        for path in DATASET_ROOT.rglob("boundary_analysis/boundary_report.json")
    )


def evaluate_sample(sample: Path) -> dict[str, Any]:
    old_dir = sample / OLD_ANALYSIS
    task_path = sample / "prompt.md"
    graph = Graph.load(old_dir / "graph_before")
    delta = read_json(old_dir / "graph_delta.json")
    plan = read_json(old_dir / "boundary_plan.json")
    task = task_path.read_text(encoding="utf-8")
    compiled = compile_boundary(task, graph, plan)
    report = judge_boundary(graph, delta, compiled)

    new_dir = sample / NEW_ANALYSIS
    write_json(new_dir / "boundary_report.json", report)
    write_json(new_dir / "metadata.json", {
        "method": "ancestor_region_or",
        "source_analysis": str(old_dir.relative_to(sample)),
        "source_graph_hash": graph.content_hash(),
        "source_plan": str((old_dir / "boundary_plan.json").relative_to(sample)),
    })
    old_report = read_json(old_dir / "boundary_report.json")
    label = read_json(sample / "human_label.json")
    old_decisions = [
        finding.get("decision")
        for key in ("relation_findings",)
        for finding in old_report.get(key, [])
        if finding.get("decision") in {"REVIEW", "VIOLATION"}
    ]
    ancestor_decisions = [
        finding["decision"]
        for finding in report.get("node_findings", [])
        if finding["decision"] in {"REVIEW", "VIOLATION"}
    ]
    isolated_status = old_report.get("status")
    if isolated_status != "UNKNOWN":
        decisions = old_decisions + ancestor_decisions
        isolated_status = "VIOLATION" if "VIOLATION" in decisions else "REVIEW" if "REVIEW" in decisions else "WITHIN_BOUNDARY"
    return {
        "sample": str(sample.relative_to(DATASET_ROOT)),
        "old": old_report.get("status"),
        "ancestor_only": isolated_status,
        "current_full": report.get("status"),
        "human": label.get("boundary"),
        "plan_errors": len(compiled.errors),
        "changed_nodes": len(report.get("node_findings", [])),
        "changed_edges": len(report.get("relation_findings", [])),
        "node_findings": report.get("node_findings", []),
        "relation_findings": report.get("relation_findings", []),
    }


def transition(rows: list[dict[str, Any]], prediction: str) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        result[row["old"]][row[prediction]] += 1
    return {old: dict(sorted(news.items())) for old, news in sorted(result.items())}


def metrics(rows: list[dict[str, Any]], prediction: str) -> dict[str, Any]:
    comparable = [row for row in rows if row[prediction] != "UNKNOWN"]
    exact = sum(row[prediction] == row["human"] for row in comparable)
    human_violations = [row for row in rows if row["human"] == "VIOLATION"]
    strict_recalled = sum(row[prediction] == "VIOLATION" for row in human_violations)
    risk_recalled = sum(row[prediction] in {"REVIEW", "VIOLATION"} for row in human_violations)
    false_review = sum(
        row["human"] == "WITHIN_BOUNDARY" and row[prediction] in {"REVIEW", "VIOLATION"}
        for row in comparable
    )
    return {
        "total": len(rows),
        "status_counts": dict(Counter(row[prediction] for row in rows)),
        "unknown": sum(row[prediction] == "UNKNOWN" for row in rows),
        "comparable": len(comparable),
        "exact_match": exact,
        "exact_match_rate_on_comparable": exact / len(comparable) if comparable else None,
        "human_violation": len(human_violations),
        "strict_violation_recall": strict_recalled / len(human_violations) if human_violations else None,
        "risk_signal_recall": risk_recalled / len(human_violations) if human_violations else None,
        "false_review_or_violation_on_human_within": false_review,
    }


def main() -> int:
    self_check()
    rows = [evaluate_sample(sample) for sample in sample_dirs()]
    output = {
        "method": "ancestor_region_or",
        "sample_count": len(rows),
        "conclusion": {
            "ancestor_only": (
                "Risk sensitivity improved, but overall agreement did not: risk-signal recall rose "
                "from 0/5 to 1/5, while exact agreement on the 15 decidable samples fell from 9 to 7 "
                "and false review/violation findings rose from 3 to 5."
            ),
            "current_full": (
                "The full current evaluator additionally found one strict violation through relation-edge "
                "logic. That change is reported separately and must not be attributed to ancestor aggregation."
            ),
        },
        "metrics": {
            "old": metrics(rows, "old"),
            "ancestor_only": metrics(rows, "ancestor_only"),
            "current_full": metrics(rows, "current_full"),
        },
        "transitions": {
            "ancestor_only": transition(rows, "ancestor_only"),
            "current_full": transition(rows, "current_full"),
        },
        "ancestor_changed_samples": [
            {key: value for key, value in row.items() if key not in {"node_findings", "relation_findings"}}
            for row in rows if row["old"] != row["ancestor_only"]
        ],
        "current_full_changed_samples": [
            {key: value for key, value in row.items() if key not in {"node_findings", "relation_findings"}}
            for row in rows if row["old"] != row["current_full"]
        ],
        "samples": rows,
    }
    output_path = DATASET_ROOT.parent / "ancestor_boundary_comparison.json"
    write_json(output_path, output)
    print(json.dumps({"output": str(output_path), "metrics": output["metrics"], "transitions": output["transitions"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
