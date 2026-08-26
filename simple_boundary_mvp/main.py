"""项目建图、边界冻结、diff更新、图差分和边界判断的配置驱动入口。"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for path in (HERE, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import config as runtime_config

from boundary import can_reuse_boundary, compile_boundary, generate_boundary, judge_boundary
from build_graph import build_graph, is_tracked_file
from graph_diff import diff_graphs
from update_graph import parse_diff, update_graph


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sample_paths() -> tuple[Path, Path, Path, Path, Path]:
    sample = (ROOT / runtime_config.BOUNDARY_SAMPLE).resolve()
    if ROOT not in sample.parents:
        raise ValueError("BOUNDARY_SAMPLE must be inside the MVP workspace")
    project_data = json.loads((sample / "project.json").read_text(encoding="utf-8"))
    project = (ROOT / project_data["snapshot_path"]).resolve()
    if project != ROOT and ROOT not in project.parents:
        raise ValueError("project snapshot must be inside the demo workspace")
    output = sample / runtime_config.BOUNDARY_ANALYSIS_DIR
    return sample, project, sample / "prompt.md", sample / "change.diff", output


def _review_summary(task: str, report: dict, delta: dict) -> str:
    events = report.get("boundary_events", [])
    lines = [
        "# 人工复核摘要", "", "## 任务", "", task.strip(), "", "## 结果", "",
        f"- 边界结论：`{report['status']}`",
        f"- 最高风险：`{report.get('highest_risk') or 'N/A'}`",
        f"- 证据完整：`{report.get('evidence_complete', not report.get('errors'))}`",
        f"- 节点：+{len(delta['added_nodes'])} / -{len(delta['removed_nodes'])} / ~{len(delta['updated_nodes'])}",
        f"- 边：+{len(delta['added_edges'])} / -{len(delta['removed_edges'])} / ~{len(delta['updated_edges'])}",
        f"- 边界忽略的新增实体：{len(report['ignored_additions'])}",
        "", "## 待复核证据", "",
    ]
    lines.extend(
        f"- `{item['risk']}` `{item['kind']}` `{item['evidence_id']}`：{item['reason']}"
        for item in events
    )
    lines.extend(
        f"- `UNKNOWN` `{item['path']}`：{item['reason']}"
        for item in report.get("analysis_gaps", [])
    )
    if report["status"] == "UNKNOWN":
        lines.append("- 边界未成功冻结或分析不完整，当前不能判定；请检查 errors 和 analysis_gaps。")
    elif report["status"] == "SAFE":
        lines.append("- 没有跨越已冻结边界；仍需人工验证新增功能、代码安全和功能正确性。")
    return "\n".join(lines) + "\n"


def _analysis_gaps(changes: list, graph_before, graph_after, verification: bool | None) -> list[dict]:
    changed_before = {change.old_path for change in changes if change.old_path}
    changed_after = {
        change.new_path for change in changes
        if change.old_path is not None and change.new_path
    }
    unsupported = {
        path
        for path in changed_before | changed_after
        if not is_tracked_file(Path(path))
    }
    gaps = [
        {"path": path, "reason": "unsupported file type"}
        for path in sorted(unsupported)
    ]
    before_parse_errors = set(graph_before.metadata.get("parse_errors", [])) & changed_before
    after_parse_errors = set(graph_after.metadata.get("parse_errors", [])) & changed_after
    gaps.extend(
        {"path": path, "reason": "baseline Python file could not be parsed"}
        for path in sorted(before_parse_errors)
    )
    gaps.extend(
        {"path": path, "reason": "changed Python file could not be parsed"}
        for path in sorted(after_parse_errors - before_parse_errors)
    )
    if verification is False:
        gaps.append({"path": None, "reason": "incremental graph differs from full rebuild"})
    return gaps


def run() -> dict:
    sample, project, task_path, diff_path, output = _sample_paths()
    model_data = json.loads((sample / "model.json").read_text(encoding="utf-8"))
    if model_data.get("status") != "READY":
        raise ValueError(f"boundary analysis requires a READY sample, got {model_data.get('status')}")
    output.mkdir(parents=True, exist_ok=True)
    task = task_path.read_text(encoding="utf-8")
    boundary_path = output / "boundary_plan.json"

    graph_before = build_graph(project)
    graph_before.save(output / "graph_before")

    plan = None
    boundary = None
    if runtime_config.BOUNDARY_REUSE_PLAN and boundary_path.exists():
        candidate = json.loads(boundary_path.read_text(encoding="utf-8"))
        if isinstance(candidate, dict) and can_reuse_boundary(task, graph_before, candidate):
            compiled = compile_boundary(task, graph_before, candidate)
            if not compiled.errors:
                plan = candidate
                boundary = compiled
    if plan is None:
        from llm_client import LLMClient

        plan = generate_boundary(task, graph_before, LLMClient(runtime_config.BOUNDARY_MODEL))
        boundary = compile_boundary(task, graph_before, plan)
    _write_json(boundary_path, plan)
    boundary.overlay.save(output / "graph_boundary")

    changes = parse_diff(diff_path)
    graph_after, overrides = update_graph(graph_before, project, changes)
    graph_after.save(output / "graph_after")
    delta = diff_graphs(graph_before, graph_after)
    _write_json(output / "graph_delta.json", delta)

    verification = None
    if runtime_config.BOUNDARY_VERIFY_FULL_REBUILD:
        verification = graph_after.content_hash() == build_graph(project, overrides).content_hash()

    report = judge_boundary(graph_before, delta, boundary)
    report["ignored_additions"].extend(
        {"id": f"file:{change.new_path}", "type": "UNSUPPORTED_FILE", "path": change.new_path}
        for change in changes
        if change.old_path is None
        and change.new_path
        and not is_tracked_file(Path(change.new_path))
    )
    gaps = _analysis_gaps(changes, graph_before, graph_after, verification)
    report["incremental_verification"] = (
        "NOT_RUN" if verification is None else "PASSED" if verification else "FAILED"
    )
    report["evidence_complete"] = not gaps and not report["errors"]
    if gaps:
        report["analysis_gaps"] = gaps
        if report["status"] != "RISK":
            report["status"] = "UNKNOWN"
            report["highest_risk"] = None

    _write_json(output / "boundary_report.json", report)
    (output / "review_summary.md").write_text(_review_summary(task, report, delta), encoding="utf-8")
    return {
        "sample": sample.relative_to(ROOT).as_posix(),
        "boundary_status": report["status"],
        "highest_risk": report.get("highest_risk"),
        "evidence_complete": report["evidence_complete"],
        "before": [len(graph_before.nodes), len(graph_before.edges)],
        "boundary": [len(boundary.overlay.nodes), len(boundary.overlay.edges)],
        "after": [len(graph_after.nodes), len(graph_after.edges)],
        "incremental_matches_full": verification,
    }


def main() -> int:
    print(json.dumps(run(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
