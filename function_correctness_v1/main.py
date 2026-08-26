from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from simple_boundary_mvp.graph import Graph

from .core import build_impact_plan
from .runner import run_test_matrix


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_cache(
    cache_dir: Path,
    project: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = cache_dir / "manifest.json"
    if not manifest.exists():
        _write_json(manifest, {"schema_version": 1, "project": project, "tests": []})
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return [], [{
            "id": str(manifest),
            "reason": "MALFORMED_CACHE_MANIFEST",
        }]
    if not isinstance(payload, dict) or not isinstance(payload.get("tests"), list):
        return [], [{
            "id": str(manifest),
            "reason": "MALFORMED_CACHE_MANIFEST",
        }]
    if payload.get("project") != project:
        return [], [{
            "id": str(manifest),
            "reason": "CACHE_PROJECT_MISMATCH",
            "project": payload.get("project"),
            "expected_project": project,
        }]
    tests = []
    warnings = []
    required = {"id", "target_symbol_id", "target_signature", "test_file", "oracle_source"}
    for item in payload["tests"]:
        if not isinstance(item, dict):
            warnings.append({
                "id": "<unknown>",
                "reason": "MALFORMED_CACHE_ENTRY",
                "missing_fields": sorted(required),
            })
            continue
        missing = sorted(required - item.keys())
        if missing:
            warnings.append({
                "id": item.get("id", "<unknown>"),
                "reason": "MALFORMED_CACHE_ENTRY",
                "missing_fields": missing,
            })
            continue
        test_path = (cache_dir / item["test_file"]).resolve()
        if not test_path.is_file():
            warnings.append({
                "id": item["id"],
                "target_symbol_id": item["target_symbol_id"],
                "reason": "CACHE_TEST_FILE_MISSING",
            })
            continue
        test = dict(item)
        test["selector"] = str(test_path) + (f"::{item['test_name']}" if item.get("test_name") else "")
        tests.append(test)
    return tests, warnings


def _summary(plan: dict[str, Any], report: dict[str, Any] | None) -> str:
    counts = plan["summary"]
    lines = [
        "# Function correctness V1", "",
        f"- Changed functions: {counts['changed_functions']}",
        f"- Affected upstream functions: {counts['affected_functions']}",
        f"- Reusable tests: {counts['selected_tests']}",
        f"- Tests requiring generation: {counts['generation_tasks']}",
    ]
    if report:
        lines.append(f"- Test decision: `{report['decision']}`")
    if plan["limitations"]:
        lines.extend(("", "## Limitations", ""))
        lines.extend(f"- `{item['kind']}`" for item in plan["limitations"])
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan and optionally run function-level regression tests from existing graphs.",
    )
    parser.add_argument(
        "analysis_dir",
        type=Path,
        help="Directory containing graph_before, graph_after, and graph_delta.json",
    )
    parser.add_argument("--output", type=Path, help="Output directory (default: ANALYSIS_DIR/function_correctness_v1)")
    parser.add_argument("--cache-dir", type=Path, help="Generated-test cache directory")
    parser.add_argument("--before-root", type=Path, help="Runnable before source tree")
    parser.add_argument("--after-root", type=Path, help="Runnable after source tree")
    parser.add_argument("--timeout", type=int, default=120, help="Per-test timeout in seconds")
    parser.add_argument(
        "--pytest-arg", action="append", default=[],
        help="Additional pytest argument; may be repeated",
    )
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    analysis_dir = args.analysis_dir.resolve()
    output = (args.output or analysis_dir / "function_correctness_v1").resolve()
    cache_dir = (args.cache_dir or output / "test_cache").resolve()
    output.mkdir(parents=True, exist_ok=True)

    before = Graph.load(analysis_dir / "graph_before")
    after = Graph.load(analysis_dir / "graph_after")
    delta = json.loads((analysis_dir / "graph_delta.json").read_text(encoding="utf-8"))
    project = after.metadata.get("project_name", before.metadata.get("project_name", "root"))
    cached_tests, cache_warnings = _load_cache(cache_dir, project)
    plan = build_impact_plan(before, after, delta, cached_tests, cache_warnings)
    _write_json(output / "impact_plan.json", plan)

    report = None
    if args.before_root is not None:
        report = run_test_matrix(
            plan,
            args.before_root.resolve(),
            args.after_root.resolve(),
            timeout_seconds=args.timeout,
            pytest_args=args.pytest_arg,
        )
        _write_json(output / "test_report.json", report)
    (output / "review_summary.md").write_text(_summary(plan, report), encoding="utf-8")
    return {"plan": str(output / "impact_plan.json"), "test_decision": report and report["decision"]}


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    if (args.before_root is None) != (args.after_root is None):
        parser.error("--before-root and --after-root must be provided together")
    print(json.dumps(run(args), ensure_ascii=False))
    return 0
