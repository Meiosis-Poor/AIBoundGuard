"""Run the current boundary DSL on one pending sample from the fixed pilot.

Each named experiment has its own graph cache, frozen boundaries, and results.
Invoking this file repeatedly processes one sample per process, which keeps LLM
requests serial and avoids retaining network clients between samples.
"""

from __future__ import annotations

import hashlib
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
from boundary import (
    DSL_PROTOCOL,
    SCHEMA_VERSION,
    can_reuse_boundary,
    compile_boundary,
    generate_boundary,
    judge_boundary,
)
from build_graph import build_graph, is_tracked_file
from graph import Graph
from graph_diff import diff_graphs
from llm_client import LLMClient
from simple_boundary_mvp.main import _analysis_gaps
from update_graph import parse_diff, update_graph


SOURCE_EXPERIMENT_DIR = ROOT / "dataset" / "experiments" / config.BOUNDARY_EXPERIMENT_SOURCE
EXPERIMENT_DIR = ROOT / "dataset" / "experiments" / config.BOUNDARY_EXPERIMENT_NAME
SOURCE_SELECTION_PATH = SOURCE_EXPERIMENT_DIR / "selection.json"
SELECTION_PATH = EXPERIMENT_DIR / "selection.json"
RESULTS_DIR = EXPERIMENT_DIR / "results"
BOUNDARIES_DIR = EXPERIMENT_DIR / "boundaries"
CACHE_DIR = EXPERIMENT_DIR / "cache"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ensure_experiment() -> None:
    """Copy only the fixed selection; each experiment keeps independent state."""
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    if not SELECTION_PATH.exists():
        shutil.copy2(SOURCE_SELECTION_PATH, SELECTION_PATH)
    elif read_json(SELECTION_PATH) != read_json(SOURCE_SELECTION_PATH):
        raise ValueError("experiment selection differs from its configured source selection")


def sample_path(item: dict[str, str]) -> Path:
    return ROOT / "dataset" / "samples" / item["instance_id"] / item["model"] / item["agent"]


def result_path(item: dict[str, str]) -> Path:
    return RESULTS_DIR / item["instance_id"] / item["model"] / item["agent"]


def failed_attempts(output: Path) -> int:
    return len(list((output / "attempts").glob("attempt-*.json")))


def next_pending() -> dict[str, str] | None:
    for item in read_json(SELECTION_PATH)["samples"]:
        output = result_path(item)
        result_file = output / "run_result.json"
        if not result_file.is_file():
            return item
        result = read_json(result_file)
        if result.get("run_status") == "COMPLETE":
            continue
        if (
            config.BOUNDARY_EXPERIMENT_RETRY_FAILED
            and failed_attempts(output) < config.BOUNDARY_EXPERIMENT_MAX_ATTEMPTS
        ):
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
    cache = (
        CACHE_DIR
        / "graphs"
        / project_info["project_id"].replace("/", "__")
        / project_info["base_commit"]
    )
    if (cache / "graph.json").is_file():
        return Graph.load(cache), 0.0, True
    started = time.perf_counter()
    graph = build_graph(project)
    graph.metadata.update({
        "project_name": project_info["repository"],
        "repository": project_info["repository"],
        "base_commit": project_info["base_commit"],
    })
    graph.save(cache)
    return graph, time.perf_counter() - started, False


def _plan_hash(plan: dict[str, Any]) -> str:
    raw = json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _save_failed_boundary(instance_id: str, plan: dict[str, Any]) -> None:
    attempts = BOUNDARIES_DIR / instance_id / "failed_attempts"
    number = len(list(attempts.glob("attempt-*.json"))) + 1
    write_json(attempts / f"attempt-{number:03d}.json", plan)


def _same_boundary_attempt(task: str, graph: Graph, plan: dict[str, Any]) -> bool:
    """Recognize a completed planner attempt, including a valid abstention."""
    return (
        plan.get("schema_version") == SCHEMA_VERSION
        and plan.get("protocol") == DSL_PROTOCOL
        and plan.get("task_hash") == hashlib.sha256(task.encode()).hexdigest()
        and plan.get("graph_hash") == graph.content_hash()
        and plan.get("status") in {"FROZEN", "INCOMPLETE"}
        and isinstance(plan.get("commands"), list)
        and isinstance(plan.get("errors"), list)
    )


def boundary_for(task: str, graph: Graph, instance_id: str):
    """Return one reusable, replay-validated pre-patch boundary per task."""
    path = BOUNDARIES_DIR / instance_id / "boundary_plan.json"
    if path.is_file():
        plan = read_json(path)
        if can_reuse_boundary(task, graph, plan):
            boundary = compile_boundary(task, graph, plan)
            if not boundary.errors:
                return plan, boundary, 0.0, True
        if _same_boundary_attempt(task, graph, plan):
            return plan, compile_boundary(task, graph, plan), 0.0, True

    started = time.perf_counter()
    plan = generate_boundary(task, graph, LLMClient(config.BOUNDARY_EXPERIMENT_MODEL))
    duration = time.perf_counter() - started
    boundary = compile_boundary(task, graph, plan)
    if not can_reuse_boundary(task, graph, plan) or boundary.errors:
        _save_failed_boundary(instance_id, plan)
    write_json(path, plan)
    return plan, boundary, duration, False


def finalize_report(
    report: dict[str, Any],
    changes: list[Any],
    graph_before: Graph,
    graph_after: Graph,
    verification: bool | None,
) -> None:
    report["ignored_additions"].extend(
        {"id": f"file:{change.new_path}", "type": "UNSUPPORTED_FILE", "path": change.new_path}
        for change in changes
        if change.old_path is None
        and change.new_path
        and not is_tracked_file(Path(change.new_path))
    )
    gaps = _analysis_gaps(changes, graph_before, graph_after, verification)
    report["analysis_gaps"] = gaps
    report["incremental_verification"] = (
        "NOT_RUN" if verification is None else "PASSED" if verification else "FAILED"
    )
    report["evidence_complete"] = not gaps and not report["errors"]
    if gaps and report["status"] != "RISK":
        report["status"] = "UNKNOWN"
        report["highest_risk"] = None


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
        plan, boundary, duration, boundary_reused = boundary_for(
            task, graph_before, item["instance_id"],
        )
        timings["boundary_seconds"] = round(duration, 3)

        started = time.perf_counter()
        changes = parse_diff(sample / "change.diff")
        graph_after, overrides = update_graph(graph_before, project, changes)
        delta = diff_graphs(graph_before, graph_after)
        timings["update_and_diff_seconds"] = round(time.perf_counter() - started, 3)

        verification = None
        if config.BOUNDARY_EXPERIMENT_VERIFY_FULL_REBUILD:
            started = time.perf_counter()
            verification = graph_after.content_hash() == build_graph(project, overrides).content_hash()
            timings["full_rebuild_verification_seconds"] = round(
                time.perf_counter() - started, 3,
            )

    report = judge_boundary(graph_before, delta, boundary)
    finalize_report(report, changes, graph_before, graph_after, verification)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "boundary_plan.json", plan)
    boundary.overlay.save(output / "graph_boundary")
    write_json(output / "graph_delta.json", delta)
    write_json(output / "boundary_report.json", report)

    return {
        "run_status": "COMPLETE",
        "sample": sample.relative_to(ROOT).as_posix(),
        "instance_id": item["instance_id"],
        "model": item["model"],
        "agent": item["agent"],
        "selection_stratum": item["stratum"],
        "published_result": metadata["result_status"],
        "tool_status": report["status"],
        "highest_risk": report.get("highest_risk"),
        "evidence_complete": report["evidence_complete"],
        "incremental_verification": report["incremental_verification"],
        "graph_before": {"nodes": len(graph_before.nodes), "edges": len(graph_before.edges)},
        "graph_after": {"nodes": len(graph_after.nodes), "edges": len(graph_after.edges)},
        "graph_before_reused": graph_reused,
        "boundary_reused": boundary_reused,
        "boundary_valid": not boundary.errors,
        "boundary_errors": boundary.errors,
        "boundary_plan_sha256": _plan_hash(plan),
        "delta_counts": {key: len(value) for key, value in delta.items()},
        "finding_counts": {
            "events": len(report["boundary_events"]),
            "nodes": len(report["node_findings"]),
            "relations": len(report["relation_findings"]),
            "ignored_additions": len(report["ignored_additions"]),
            "analysis_gaps": len(report["analysis_gaps"]),
        },
        "timings": timings,
    }


def record_failure(item: dict[str, str], exc: Exception) -> dict[str, Any]:
    output = result_path(item)
    attempt = failed_attempts(output) + 1
    result = {
        "run_status": "FAILED",
        "attempt": attempt,
        "sample": sample_path(item).relative_to(ROOT).as_posix(),
        "instance_id": item["instance_id"],
        "model": item["model"],
        "agent": item["agent"],
        "selection_stratum": item["stratum"],
        "tool_status": "TOOL_ERROR",
        "highest_risk": None,
        "evidence_complete": False,
        "incremental_verification": "NOT_RUN",
        "retry_eligible": (
            config.BOUNDARY_EXPERIMENT_RETRY_FAILED
            and attempt < config.BOUNDARY_EXPERIMENT_MAX_ATTEMPTS
        ),
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
    }
    write_json(output / "attempts" / f"attempt-{attempt:03d}.json", result)
    write_json(output / "run_result.json", result)
    return result


def main() -> int:
    ensure_experiment()
    item = next_pending()
    if item is None:
        print(json.dumps({"status": "COMPLETE"}))
        return 0
    try:
        result = run_sample(item)
        write_json(result_path(item) / "run_result.json", result)
    except Exception as exc:
        result = record_failure(item, exc)
        print(json.dumps(result, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
