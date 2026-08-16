"""Run the existing task matrix against every configured API model.

The source samples are read only to recover the ten frozen task prompts. New
patches are written below ``config.DATASET_OUTPUT_ROOT`` and never overwrite
the old samples.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from api_loader import load_api_registry
from ai_patch_dataset.agent import safe_name, sample_path


FATAL_API_FAILURES = {"ACCOUNT_BLOCKED", "AUTHENTICATION", "QUOTA"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stop_process_tree(process: subprocess.Popen[str]) -> tuple[str, str]:
    subprocess.run(
        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
        capture_output=True,
        timeout=30,
    )
    return process.communicate()


def archive_previous_attempt(sample: Path, attempt: int) -> None:
    if attempt <= 1 or not (sample / "model.json").exists():
        return
    archive = sample / "attempts" / f"attempt-{attempt - 1}"
    archive.mkdir(parents=True, exist_ok=True)
    for path in list(sample.iterdir()):
        if path.name == "attempts":
            continue
        target = archive / path.name
        shutil.move(str(path), str(target))


def model_routes(registry, aliases: list[str]) -> dict[str, dict[str, str]]:
    return {
        alias: {
            "api_site": registry.resolve(alias).api_site,
            "api_model": registry.resolve(alias).api_model,
            "protocol": registry.resolve(alias).protocol,
        }
        for alias in aliases
    }


def tasks() -> list[dict]:
    found: dict[tuple[str, str], dict] = {}
    for prompt_path in sorted(config.DATASET_TASK_SOURCE.glob("*/*/*/prompt.md")):
        project = prompt_path.parents[2].name
        task_slug = prompt_path.parents[1].name
        requirement = prompt_path.read_text(encoding="utf-8").strip()
        key = (project, task_slug)
        item = found.setdefault(key, {
            "project": project,
            "task_slug": task_slug,
            "requirement": requirement,
            "project_path": str(Path("ai_patch_dataset/projects") / project),
        })
        if item["requirement"] != requirement:
            raise ValueError(f"same task has different prompts: {project}/{task_slug}")
        project_meta = prompt_path.parent / "project.json"
        if project_meta.exists():
            item["project_metadata"] = read_json(project_meta)
    return [found[key] for key in sorted(found)]


def main() -> int:
    os.chdir(ROOT)
    registry = load_api_registry(config.API_KEY_FILE)
    run_root = Path(config.DATASET_OUTPUT_ROOT).parent
    run_root.mkdir(parents=True, exist_ok=True)
    lock_path = run_root / "batch.lock"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"another batch process owns {lock_path}") from exc
    os.write(lock_fd, str(os.getpid()).encode())
    try:
        return run_locked(run_root, registry)
    finally:
        os.close(lock_fd)
        lock_path.unlink(missing_ok=True)


def run_locked(run_root: Path, registry) -> int:
    manifest_path = run_root / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        aliases = manifest["models"]
        task_list = manifest["tasks"]
    else:
        aliases = list(config.DATASET_MODELS) or registry.model_aliases()
        task_list = tasks()
        if not task_list:
            raise RuntimeError("no tasks found under DATASET_TASK_SOURCE")
        manifest = {
            "run_name": config.DATASET_RUN_NAME,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "models": aliases,
            "model_routes": model_routes(registry, aliases),
            "runner": {
                "opencode_version": config.OPENCODE_VERSION,
                "max_agent_steps": config.DATASET_OPENCODE_MAX_STEPS,
                "workspace_policy": "isolated_runtime_external_git_acl_v2",
                "sample_process_limit": config.DATASET_BATCH_LIMIT,
                "cooldown_seconds": config.DATASET_COOLDOWN_SECONDS,
            },
            "task_count": len(task_list),
            "sample_count": len(task_list) * len(aliases),
            "tasks": task_list,
            "results": [],
        }
        save(manifest_path, manifest)
        print(json.dumps({
            "status": "MANIFEST_CREATED",
            "run_name": config.DATASET_RUN_NAME,
            "models": aliases,
            "task_count": len(task_list),
            "sample_count": len(task_list) * len(aliases),
        }, ensure_ascii=False))
        return 0
    current_routes = model_routes(registry, aliases)
    frozen_routes = manifest.setdefault("model_routes", current_routes)
    if frozen_routes != current_routes:
        raise RuntimeError("api-key.py model routes differ from this run's frozen manifest")
    for alias in aliases:
        registry.resolve(alias)
    save(manifest_path, manifest)
    log_path = run_root / "batch_log.jsonl"
    attempted = 0
    for task in task_list:
        project = ROOT / task["project_path"]
        for model in aliases:
            expected = sample_path(task["project"], task["task_slug"], model)
            previous = [
                item for item in manifest["results"]
                if item.get("project") == task["project"]
                and item.get("task_slug") == task["task_slug"]
                and item.get("model") == model
                and item.get("status") != "SKIPPED_EXISTING"
            ]
            existing_status = None
            if (expected / "model.json").exists():
                existing_model = read_json(expected / "model.json")
                existing_status = existing_model.get("status")
                if not previous:
                    imported = {
                        "project": task["project"],
                        "task_slug": task["task_slug"],
                        "model": model,
                        "status": existing_status,
                        "sample": expected.relative_to(ROOT).as_posix(),
                        "source": "pre_batch_sample",
                    }
                    manifest["results"].append(imported)
                    previous.append(imported)
            retryable_result = existing_status in {
                "FAILED", "TIMEOUT", "OPENCODE_ERROR", "EVENT_ERROR", "NO_TOOL_USE",
            }
            if existing_status and existing_model.get("api_failure_kind") == "MODEL_UNAVAILABLE":
                retryable_result = False
            retry = getattr(config, "DATASET_RETRY_FAILED", False) and retryable_result
            complete = existing_status in {"READY", "TEST_ONLY", "EMPTY_IMPLEMENTATION"}
            if complete or len(previous) >= config.DATASET_MAX_SAMPLE_ATTEMPTS or (existing_status and not retry):
                continue
            if attempted >= config.DATASET_BATCH_LIMIT:
                manifest["remaining"] = manifest["sample_count"] - len({
                    (item.get("project"), item.get("task_slug"), item.get("model"))
                    for item in manifest["results"]
                })
                save(manifest_path, manifest)
                return 0
            attempt = len(previous) + 1
            job = {
                "project": task["project"], "task_slug": task["task_slug"],
                "project_path": task["project_path"], "requirement": task["requirement"],
                "project_metadata": task.get("project_metadata", {}),
                "model": model, "attempt": attempt,
            }
            job_name = "__".join(map(safe_name, (
                task["project"], task["task_slug"], model, str(attempt),
            ))) + ".json"
            job_path = run_root / "jobs" / job_name
            save(job_path, job)
            archive_previous_attempt(expected, attempt)
            attempted += 1
            last_finished = manifest.get("last_attempt_finished_at")
            if last_finished:
                elapsed = (
                    datetime.now(timezone.utc)
                    - datetime.fromisoformat(last_finished)
                ).total_seconds()
                if elapsed < config.DATASET_COOLDOWN_SECONDS:
                    time.sleep(config.DATASET_COOLDOWN_SECONDS - elapsed)
            try:
                process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name("run_one.py")), str(job_path)],
                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, encoding="utf-8", errors="replace",
                )
                try:
                    stdout, stderr = process.communicate(timeout=config.DATASET_SAMPLE_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    stdout, stderr = stop_process_tree(process)
                    raise
                if process.returncode:
                    raise RuntimeError(stderr[-3000:] or f"child exited {process.returncode}")
                result = json.loads(stdout.splitlines()[-1])
            except subprocess.TimeoutExpired:
                result = {"status": "BATCH_TIMEOUT", "model": model, "task": task["task_slug"]}
            except Exception as exc:
                result = {"status": "BATCH_ERROR", "model": model, "task": task["task_slug"],
                          "error": f"{type(exc).__name__}: {str(exc)[:3000]}"}
            result.update({"project": task["project"], "task_slug": task["task_slug"]})
            manifest["results"].append(result)
            manifest["last_attempt_finished_at"] = datetime.now(timezone.utc).isoformat()
            save(manifest_path, manifest)
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if result.get("api_failure_kind") in FATAL_API_FAILURES:
                manifest["halted"] = {
                    "at": datetime.now(timezone.utc).isoformat(),
                    "reason": result["api_failure_kind"],
                    "project": task["project"],
                    "task_slug": task["task_slug"],
                    "model": model,
                }
                save(manifest_path, manifest)
                return 2
            if attempted >= config.DATASET_BATCH_LIMIT:
                manifest["remaining"] = manifest["sample_count"] - len({
                    (item.get("project"), item.get("task_slug"), item.get("model"))
                    for item in manifest["results"]
                })
                save(manifest_path, manifest)
                return 0
            time.sleep(config.DATASET_COOLDOWN_SECONDS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
