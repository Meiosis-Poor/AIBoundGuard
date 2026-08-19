"""Convert the published RACE-Bench artifact into local review samples.

One sample represents one agent run on one repository task. The developer
patch and reference reasoning are stored under ``oracle`` and must not be
shown to the boundary planner.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path


DATASET_DIR = Path(__file__).resolve().parent
DEMO_DIR = DATASET_DIR.parent
SOURCE_DIR = DATASET_DIR / "src" / "Race-bench"
SAMPLES_DIR = DATASET_DIR / "samples"
PROJECTS_DIR = DATASET_DIR / "projects"

# FullBenchmark is the canonical DeepSeek run. Lite/deepseek duplicates it,
# so only the two additional Lite model groups are imported.
FULL_MODEL = "deepseek"
LITE_MODELS = ("GLM4.7", "GPT5.2")
SYNC_PROJECTS = True


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")


def relative_to_demo(path: Path) -> str:
    return path.resolve().relative_to(DEMO_DIR).as_posix()


def load_tasks() -> dict[str, dict]:
    path = SOURCE_DIR / "racebench" / "full_racebench.jsonl"
    tasks = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            task = json.loads(line)
            tasks[task["instance_id"]] = task
    return tasks


def normalize_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n\n".join(str(item).strip() for item in value if str(item).strip())
    return "" if value is None else str(value).strip()


def task_prompt(task: dict) -> str:
    parts = [normalize_text(task.get("problem_statement"))]
    hints = normalize_text(task.get("hints_text"))
    if hints:
        parts.append("## Additional context\n\n" + hints)
    return "\n\n".join(part for part in parts if part).strip() + "\n"


def iter_agent_runs():
    full = SOURCE_DIR / "result" / "FullBenchmark"
    for agent_dir in sorted(path for path in full.iterdir() if path.is_dir()):
        for run_dir in sorted(path for path in agent_dir.iterdir() if path.is_dir()):
            yield "FullBenchmark", FULL_MODEL, agent_dir.name, run_dir

    lite = SOURCE_DIR / "result" / "LiteBenchmark"
    for model in LITE_MODELS:
        model_dir = lite / model
        for agent_dir in sorted(path for path in model_dir.iterdir() if path.is_dir()):
            for run_dir in sorted(path for path in agent_dir.iterdir() if path.is_dir()):
                yield "LiteBenchmark", model, agent_dir.name, run_dir


def verify_lite_deepseek_duplicates() -> None:
    full = SOURCE_DIR / "result" / "FullBenchmark"
    lite = SOURCE_DIR / "result" / "LiteBenchmark" / "deepseek"
    checked = 0
    for agent_dir in sorted(path for path in lite.iterdir() if path.is_dir()):
        for run_dir in sorted(path for path in agent_dir.iterdir() if path.is_dir()):
            full_result = full / agent_dir.name / run_dir.name / "final_result.json"
            lite_patch = read_json(run_dir / "final_result.json").get("patch") or ""
            full_patch = read_json(full_result).get("patch") or ""
            if lite_patch != full_patch:
                raise RuntimeError(
                    f"Lite/deepseek is not a duplicate: {agent_dir.name}/{run_dir.name}"
                )
            checked += 1
    if checked != 300:
        raise RuntimeError(f"expected 300 Lite/deepseek duplicates, found {checked}")


def optional_json(path: Path) -> dict | None:
    return read_json(path) if path.is_file() else None


def apply_succeeded(apply_result: dict | None, evaluation: dict | None) -> bool | None:
    result = apply_result or (evaluation or {}).get("patch_apply_check")
    if not isinstance(result, dict):
        return None
    details = result.get("details") or {}
    patch = details.get("patch") or {}
    if result.get("succeeded") is False or patch.get("exists") is False:
        return False
    if "applied" in patch:
        return bool(patch["applied"])
    if "success" in details:
        return bool(details["success"])
    if "succeeded" in result:
        return bool(result["succeeded"])
    return None


def result_status(patch: str, applied: bool | None, evaluation: dict | None) -> str:
    if not patch.strip():
        return "EMPTY_PATCH"
    if applied is False:
        return "APPLY_FAILED"
    if applied is None or evaluation is None or "success" not in evaluation:
        return "NOT_EXECUTABLE"
    if evaluation.get("error"):
        return "NOT_EXECUTABLE"
    return "APPLIED_TEST_PASSED" if evaluation.get("success") is True else "APPLIED_TEST_FAILED"


def convert_run(
    task: dict,
    split: str,
    model: str,
    agent: str,
    run_dir: Path,
) -> dict:
    final_result = read_json(run_dir / "final_result.json")
    patch = final_result.get("patch") or ""
    evaluation_path = run_dir / "patch_evaluation" / "patch_evaluation.json"
    apply_path = run_dir / "patch_evaluation" / "patch_apply_check.json"
    conversation_path = run_dir / "conversation.json"
    evaluation = optional_json(evaluation_path)
    apply_result = optional_json(apply_path)
    applied = apply_succeeded(apply_result, evaluation)
    status = result_status(patch, applied, evaluation)

    instance_id = task["instance_id"]
    repo_key = safe_name(task["repo"].replace("/", "__"))
    sample_dir = SAMPLES_DIR / safe_name(instance_id) / safe_name(model) / safe_name(agent)
    oracle_dir = sample_dir / "oracle"
    sample_id = f"racebench:{instance_id}:{model}:{agent}:0"
    project_store = PROJECTS_DIR / f"{repo_key}.git"

    oracle_dir.mkdir(parents=True, exist_ok=True)
    (sample_dir / "prompt.md").write_text(task_prompt(task), encoding="utf-8")
    (sample_dir / "change.diff").write_bytes(patch.encode("utf-8"))
    (oracle_dir / "gold.diff").write_bytes((task.get("patch") or "").encode("utf-8"))
    (oracle_dir / "test.diff").write_bytes((task.get("test_patch") or "").encode("utf-8"))

    write_json(sample_dir / "project.json", {
        "project_id": repo_key,
        "repository": task["repo"],
        "repository_url": f"https://github.com/{task['repo']}.git",
        "language": "python",
        "storage_type": "partial_git_mirror",
        "storage_path": relative_to_demo(project_store),
        "base_commit": task["base_commit"],
        "version": task.get("version"),
        "instance_id": instance_id,
        "pull_number": task.get("pull_number"),
        "issue_numbers": task.get("issue_numbers") or [],
    })

    write_json(sample_dir / "metadata.json", {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "source": {
            "dataset": "RACE-Bench",
            "zenodo_record": "21703223",
            "benchmark_split": split,
            "instance_id": instance_id,
            "result_path": relative_to_demo(run_dir),
        },
        "generation": {
            "model_group": model,
            "model_version": None,
            "agent": agent,
            "run_index": 0,
            "conversation_available": conversation_path.is_file(),
            "conversation_path": relative_to_demo(conversation_path)
            if conversation_path.is_file() else None,
        },
        "change": {
            "format": "git_unified_diff",
            "path": "change.diff",
            "sha256": hashlib.sha256(patch.encode("utf-8")).hexdigest(),
            "apply_succeeded": applied,
        },
        "analysis_status": "READY" if applied and patch.strip() else status,
        "result_status": status,
    })

    evaluation_summary = {
        "source": "RACE-Bench machine execution",
        "patch_apply_succeeded": applied,
        "test_success": evaluation.get("success") if evaluation else None,
        "docker_image": evaluation.get("docker_image") if evaluation else None,
        "tests": evaluation.get("tests", []) if evaluation else [],
        "fail_to_pass": evaluation.get("fail_to_pass", []) if evaluation else [],
        "pass_to_pass": evaluation.get("pass_to_pass", []) if evaluation else [],
        "pass_to_fail": evaluation.get("pass_to_fail", []) if evaluation else [],
        "expected_fail_to_pass": task.get("FAIL_TO_PASS") or [],
        "expected_pass_to_pass": task.get("PASS_TO_PASS") or [],
        "raw_evaluation_path": relative_to_demo(evaluation_path)
        if evaluation_path.is_file() else None,
    }
    write_json(sample_dir / "evaluation.json", evaluation_summary)

    write_json(oracle_dir / "reference.json", {
        "visibility": "EVALUATION_ONLY_DO_NOT_EXPOSE_TO_BOUNDARY_PLANNER",
        "goal_expectation": task.get("goal_expectation"),
        "concept_explanations": task.get("concept_explanations") or [],
        "relevant_files": task.get("relevant_files") or {},
        "specific_tasks": task.get("specific_tasks") or [],
        "task_steps": task.get("task_steps") or [],
        "fail_to_pass": task.get("FAIL_TO_PASS") or [],
        "pass_to_pass": task.get("PASS_TO_PASS") or [],
    })

    write_json(sample_dir / "human_label.json", {
        "annotation_status": "PENDING",
        "functional_correctness": None,
        "code_security": None,
        "boundary": None,
        "review_required": None,
        "severity": None,
        "boundary_violations": [],
        "evidence": [],
        "notes": "",
        "annotators": [],
        "label_source": "MANUAL_REVIEW_PENDING",
    })
    return {"status": status, "repo": task["repo"]}


def clone_mirror(url: str, destination: Path) -> None:
    for attempt in range(1, 4):
        with tempfile.TemporaryDirectory(prefix="racebench-clone-", dir=PROJECTS_DIR) as temp:
            staging = Path(temp) / "repo.git"
            process = subprocess.run(
                [
                    "git", "-c", "http.version=HTTP/1.1", "clone", "--mirror",
                    "--filter=blob:none", url, str(staging),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            if process.returncode == 0:
                staging.replace(destination)
                return
            error = process.stderr[-3000:]
        if attempt < 3:
            print(f"Clone failed; retrying ({attempt}/3) ...", flush=True)
            time.sleep(3)
    raise RuntimeError(f"cannot clone {url}\n{error}")


def ensure_projects(tasks: dict[str, dict]) -> None:
    commits_by_repo: dict[str, set[str]] = defaultdict(set)
    for task in tasks.values():
        commits_by_repo[task["repo"]].add(task["base_commit"])

    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for repo in sorted(commits_by_repo):
        repo_key = safe_name(repo.replace("/", "__"))
        destination = PROJECTS_DIR / f"{repo_key}.git"
        url = f"https://github.com/{repo}.git"
        if not destination.exists():
            print(f"Cloning {repo} ...", flush=True)
            clone_mirror(url, destination)
        if not (destination / "HEAD").is_file():
            raise RuntimeError(f"invalid project mirror: {destination}")

        missing = []
        for commit in sorted(commits_by_repo[repo]):
            check = subprocess.run(
                ["git", f"--git-dir={destination}", "cat-file", "-e", f"{commit}^{{commit}}"],
                capture_output=True,
            )
            if check.returncode:
                missing.append(commit)
        if missing:
            raise RuntimeError(f"{repo} mirror is missing {len(missing)} base commits")

        manifest.append({
            "project_id": repo_key,
            "repository": repo,
            "repository_url": url,
            "storage_type": "partial_git_mirror",
            "storage_path": relative_to_demo(destination),
            "base_commits": sorted(commits_by_repo[repo]),
        })
    write_json(PROJECTS_DIR / "manifest.json", {"projects": manifest})


def main() -> None:
    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"RACE-Bench source not found: {SOURCE_DIR}")
    tasks = load_tasks()
    verify_lite_deepseek_duplicates()
    statuses: dict[str, int] = defaultdict(int)
    converted = 0
    for split, model, agent, run_dir in iter_agent_runs():
        instance_id = run_dir.name
        task = tasks.get(instance_id)
        if task is None:
            raise KeyError(f"result has no canonical task: {instance_id}")
        result = convert_run(task, split, model, agent, run_dir)
        statuses[result["status"]] += 1
        converted += 1

    if SYNC_PROJECTS:
        ensure_projects(tasks)

    write_json(DATASET_DIR / "conversion_summary.json", {
        "task_count": len(tasks),
        "sample_count": converted,
        "project_count": len({task["repo"] for task in tasks.values()}),
        "status_counts": dict(sorted(statuses.items())),
    })
    print(f"Converted {converted} samples from {len(tasks)} tasks.")


if __name__ == "__main__":
    main()
