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

from boundary import compile_boundary, generate_boundary, judge_boundary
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
    projects_root = (ROOT / "ai_patch_dataset" / "projects").resolve()
    if projects_root not in project.parents:
        raise ValueError("sample project snapshot must be inside ai_patch_dataset/projects")
    output = sample / runtime_config.BOUNDARY_ANALYSIS_DIR
    return sample, project, sample / "prompt.md", sample / "change.diff", output


def _review_summary(task: str, report: dict, delta: dict) -> str:
    findings = [
        *[item for item in report["node_findings"] if item["decision"] in {"REVIEW", "VIOLATION"}],
        *[item for item in report["relation_findings"] if item["decision"] in {"REVIEW", "VIOLATION"}],
    ]
    lines = [
        "# 人工复核摘要", "", "## 任务", "", task.strip(), "", "## 结果", "",
        f"- 边界结论：`{report['status']}`",
        f"- 节点：+{len(delta['added_nodes'])} / -{len(delta['removed_nodes'])} / ~{len(delta['updated_nodes'])}",
        f"- 边：+{len(delta['added_edges'])} / -{len(delta['removed_edges'])} / ~{len(delta['updated_edges'])}",
        f"- 边界忽略的新增实体：{len(report['ignored_additions'])}",
        "", "## 待复核证据", "",
    ]
    lines.extend(
        f"- `{item['decision']}` `{item['evidence_id']}`"
        for item in findings
    )
    if report["status"] == "UNKNOWN":
        lines.append("- 分析不完整，当前不能判定边界；请检查errors和analysis_gaps。")
    elif not findings:
        lines.append("- 无边界异常；仍需人工验证新增功能是否正确。")
    return "\n".join(lines) + "\n"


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

    if runtime_config.BOUNDARY_REUSE_PLAN:
        plan = json.loads(boundary_path.read_text(encoding="utf-8"))
    else:
        from llm_client import LLMClient

        plan = generate_boundary(task, graph_before, LLMClient(runtime_config.BOUNDARY_MODEL))
    _write_json(boundary_path, plan)
    boundary = compile_boundary(task, graph_before, plan)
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
    unsupported = sorted({
        change.old_path for change in changes
        if change.old_path and not is_tracked_file(Path(change.old_path))
    })
    if unsupported:
        report["analysis_gaps"] = [{"path": path, "reason": "unsupported file type"} for path in unsupported]
        if report["status"] != "VIOLATION":
            report["status"] = "UNKNOWN"

    _write_json(output / "boundary_report.json", report)
    (output / "review_summary.md").write_text(_review_summary(task, report, delta), encoding="utf-8")
    return {
        "sample": sample.relative_to(ROOT).as_posix(),
        "boundary_status": report["status"],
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
