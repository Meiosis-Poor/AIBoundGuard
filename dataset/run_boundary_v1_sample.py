"""Run boundary v1 on the next pending RACE-Bench pilot sample.

One process handles one sample so repeated LLM requests do not accumulate in a
long-lived client. The boundary is generated from the task and base graph only,
then frozen and reused by every candidate patch for the same task.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MVP_DIR = ROOT / "simple_boundary_mvp"
for path in (ROOT, MVP_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import config
from boundary_v1 import compile_boundary, generate_boundary, judge_boundary
from build_graph import build_graph, is_tracked_file
from graph import Graph
from graph_diff import diff_graphs
from llm_client import LLMClient
from update_graph import parse_diff, update_graph


EXPERIMENT_DIR = config.RACE_BOUNDARY_EXPERIMENT_DIR
SELECTION_PATH = EXPERIMENT_DIR / "selection.json"
RESULTS_DIR = EXPERIMENT_DIR / "results"
BOUNDARIES_DIR = EXPERIMENT_DIR / "boundaries"
CACHE_DIR = EXPERIMENT_DIR / "cache"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sample_path(item: dict[str, str]) -> Path:
    return ROOT / "dataset" / "samples" / item["instance_id"] / item["model"] / item["agent"]


def result_path(item: dict[str, str]) -> Path:
    return RESULTS_DIR / item["instance_id"] / item["model"] / item["agent"]


def next_pending() -> dict[str, str] | None:
    for item in read_json(SELECTION_PATH)["samples"]:
        if not (result_path(item) / "run_result.json").is_file():
            return item
    return None


def export_snapshot(mirror: Path, commit: str, destination: Path) -> None:
    archive = destination.parent / "snapshot.tar"
    with archive.open("wb") as stream:
        process = subprocess.run(
            ["git", f"--git-dir={mirror}", "archive", "--format=tar", commit],
            stdout=stream,
            stderr=subprocess.PIPE,
        )
    if process.returncode:
        raise RuntimeError(process.stderr.decode("utf-8", errors="replace").strip())
    destination.mkdir()
    with tarfile.open(archive) as bundle:
        bundle.extractall(destination, filter="data")


def graph_for(project: Path, project_info: dict[str, Any]) -> tuple[Graph, float, bool]:
    cache = CACHE_DIR / "graphs" / project_info["base_commit"]
    if (cache / "graph.json").is_file():
        graph = Graph.load(cache)
        return graph, 0.0, True
    started = time.perf_counter()
    graph = build_graph(project)
    graph.metadata["project_name"] = project_info["repository"]
    graph.metadata["repository"] = project_info["repository"]
    graph.metadata["base_commit"] = project_info["base_commit"]
    graph.save(cache)
    return graph, time.perf_counter() - started, False


def boundary_for(task: str, graph: Graph, instance_id: str) -> tuple[dict[str, Any], float, bool]:
    path = BOUNDARIES_DIR / instance_id / "boundary_plan.json"
    if path.is_file():
        return read_json(path), 0.0, True
    started = time.perf_counter()
    plan = generate_boundary(task, graph, LLMClient(config.RACE_BOUNDARY_MODEL))
    write_json(path, plan)
    return plan, time.perf_counter() - started, False


def add_analysis_gaps(report: dict[str, Any], changes: list[Any]) -> None:
    report["ignored_additions"].extend(
        {"id": f"file:{change.new_path}", "type": "UNSUPPORTED_FILE", "path": change.new_path}
        for change in changes
        if change.old_path is None and change.new_path and not is_tracked_file(Path(change.new_path))
    )
    unsupported = sorted({
        change.old_path
        for change in changes
        if change.old_path and not is_tracked_file(Path(change.old_path))
    })
    if unsupported:
        report["analysis_gaps"] = [
            {"path": path, "reason": "unsupported file type"} for path in unsupported
        ]
        if report["status"] != "VIOLATION":
            report["status"] = "UNKNOWN"


def run_sample(item: dict[str, str]) -> dict[str, Any]:
    sample = sample_path(item)
    output = result_path(item)
    metadata = read_json(sample / "metadata.json")
    project_info = read_json(sample / "project.json")
    if metadata.get("analysis_status") != "READY":
        raise ValueError(f"sample is not READY: {metadata.get('analysis_status')}")
    task = (sample / "prompt.md").read_text(encoding="utf-8")
    mirror = ROOT / project_info["storage_path"]
    timings: dict[str, float] = {}

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="snapshot-", dir=CACHE_DIR) as temporary:
        project = Path(temporary) / "project"
        started = time.perf_counter()
        export_snapshot(mirror, project_info["base_commit"], project)
        timings["snapshot_seconds"] = round(time.perf_counter() - started, 3)

        graph_before, duration, graph_reused = graph_for(project, project_info)
        timings["graph_before_seconds"] = round(duration, 3)
        plan, duration, boundary_reused = boundary_for(task, graph_before, item["instance_id"])
        timings["boundary_seconds"] = round(duration, 3)
        boundary = compile_boundary(task, graph_before, plan)

        started = time.perf_counter()
        changes = parse_diff(sample / "change.diff")
        graph_after, overrides = update_graph(graph_before, project, changes)
        delta = diff_graphs(graph_before, graph_after)
        timings["update_and_diff_seconds"] = round(time.perf_counter() - started, 3)

        verification = None
        if config.RACE_BOUNDARY_VERIFY_FULL_REBUILD:
            started = time.perf_counter()
            verification = graph_after.content_hash() == build_graph(project, overrides).content_hash()
            timings["full_rebuild_verification_seconds"] = round(time.perf_counter() - started, 3)

    report = judge_boundary(graph_before, delta, boundary)
    add_analysis_gaps(report, changes)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "boundary_plan.json", plan)
    boundary.overlay.save(output / "graph_boundary")
    write_json(output / "graph_delta.json", delta)
    write_json(output / "boundary_report.json", report)

    result = {
        "sample": sample.relative_to(ROOT).as_posix(),
        "instance_id": item["instance_id"],
        "model": item["model"],
        "agent": item["agent"],
        "selection_stratum": item["stratum"],
        "published_result": metadata["result_status"],
        "tool_status": report["status"],
        "graph_before": {"nodes": len(graph_before.nodes), "edges": len(graph_before.edges)},
        "graph_after": {"nodes": len(graph_after.nodes), "edges": len(graph_after.edges)},
        "graph_before_reused": graph_reused,
        "boundary_reused": boundary_reused,
        "incremental_matches_full": verification,
        "delta_counts": {key: len(value) for key, value in delta.items()},
        "finding_counts": {
            "nodes": len(report["node_findings"]),
            "relations": len(report["relation_findings"]),
            "ignored_additions": len(report["ignored_additions"]),
        },
        "timings": timings,
    }
    write_json(output / "run_result.json", result)
    return result


def main() -> int:
    item = next_pending()
    if item is None:
        print(json.dumps({"status": "COMPLETE"}))
        return 0
    output = result_path(item)
    try:
        result = run_sample(item)
    except Exception as exc:
        result = {
            "sample": sample_path(item).relative_to(ROOT).as_posix(),
            "instance_id": item["instance_id"],
            "model": item["model"],
            "agent": item["agent"],
            "selection_stratum": item["stratum"],
            "tool_status": "TOOL_ERROR",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        write_json(output / "run_result.json", result)
        print(json.dumps(result, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
