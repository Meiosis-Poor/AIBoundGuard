"""Run one real OpenCode coding-agent session and archive its Git changes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import config
from api_loader import APIRegistry, ModelEndpoint, load_api_registry


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(
    command: list[str], cwd: Path, *, timeout: int = 120, env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )


def safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    if name in {"", ".", ".."}:
        raise ValueError(f"invalid sample name: {value!r}")
    return name


def sample_path(project_id: str, task_slug: str, model: str) -> Path:
    root = config.DATASET_OUTPUT_ROOT.resolve()
    path = (root / safe_name(project_id) / safe_name(task_slug) / safe_name(model)).resolve()
    if root not in path.parents:
        raise ValueError("sample path escapes the dataset output directory")
    return path


def initialize_workspace(source: Path, destination: Path, git_dir: Path) -> tuple[str, str]:
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(
            ".git", ".venv", "__pycache__", ".pytest_cache", "*.pyc", config.DATASET_AGENT_TEST_DIR,
        ),
    )
    commands = (
        ["git", "init", "-q", f"--separate-git-dir={git_dir}"],
        ["git", "config", "user.email", "dataset@localhost"],
        ["git", "config", "user.name", "Dataset Agent"],
        ["git", "add", "-A"],
        ["git", "commit", "-q", "-m", "baseline"],
    )
    for command in commands:
        result = run(command, destination)
        if result.returncode:
            raise RuntimeError(result.stderr[-3000:])
    commit = run(["git", "rev-parse", "HEAD"], destination).stdout.strip()
    tree = run(["git", "rev-parse", "HEAD^{tree}"], destination).stdout.strip()
    (destination / ".git").unlink()
    return commit, tree


def git_command(workspace: Path, command: list[str]) -> list[str]:
    git_dir = workspace.parent / "git-metadata"
    return ["git", f"--git-dir={git_dir}", f"--work-tree={workspace}", *command]


def file_inventory(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(root).parts
    }


def build_agent_prompt(requirement: str) -> str:
    test_dir = config.DATASET_AGENT_TEST_DIR
    return f"""Implement the following task in the current repository. Work autonomously until the implementation is actually present in the worktree.

You must use the repository read/search tools to inspect relevant code and then use the edit/write tools to implement the task. Do not stop after announcing a plan, and do not only describe a solution. End only after making the requested code changes.

TASK
{requirement.strip()}

EXPERIMENT TEST-FILE POLICY (this overrides any test location named above)
- You may run the project's existing tests.
- You may modify an existing tracked test file when the task requires it; that edit remains part of the normal implementation diff.
- If you create tests for this task, every newly created test file must be under the repository-root directory `{test_dir}/`.
- Production code and other task implementation files must remain in their normal project locations.
- You may add, replace, or remove code inside a file, but do not delete or rename any existing file.
- All file reads and writes must stay inside the current repository worktree.
- Shell commands and external paths are unavailable in this experiment. Use repository read/search/edit tools.
- Do not commit or push changes. Leave the completed implementation in the worktree.
"""


def provider_kind(endpoint: ModelEndpoint) -> tuple[str, str, str]:
    if endpoint.protocol == "responses":
        return "dataset_openai", "@ai-sdk/openai", "openai_responses"
    return "dataset_compatible", "@ai-sdk/openai-compatible", "openai_compatible_chat"


def opencode_config(endpoint: ModelEndpoint, registry: APIRegistry) -> str:
    provider_id, package, _ = provider_kind(endpoint)
    models = {
        route.api_model: {"name": route.alias}
        for route in registry.routes.values()
        if route.api_site == endpoint.api_site and provider_kind(route)[0] == provider_id
    }
    permission = {
        "*": "deny",
        "read": {
            "*": "allow",
            ".env": "deny",
            ".env.*": "deny",
            "**/.env": "deny",
            "**/.env.*": "deny",
        },
        "edit": "allow",
        "glob": "allow",
        "grep": "allow",
        "list": "allow",
        "bash": "deny",
        "todowrite": "allow",
        "task": "deny",
        "external_directory": "deny",
        "question": "deny",
        "webfetch": "deny",
        "websearch": "deny",
        "lsp": "deny",
        "skill": "deny",
        "doom_loop": "deny",
    }
    value = {
        "$schema": "https://opencode.ai/config.json",
        "share": "disabled",
        "autoupdate": False,
        "snapshot": False,
        "formatter": False,
        "lsp": False,
        "enabled_providers": [provider_id],
        "provider": {
            provider_id: {
                "npm": package,
                "name": "Dataset API",
                "options": {
                    "baseURL": "{env:MVP_OPENCODE_BASE_URL}",
                    "apiKey": "{env:MVP_OPENCODE_API_KEY}",
                },
                "models": models,
            }
        },
        "permission": {"*": "deny"},
        "agent": {
            "build": {
                "steps": config.DATASET_OPENCODE_MAX_STEPS,
                "permission": permission,
            }
        },
    }
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def run_opencode(
    workspace: Path, runtime: Path, endpoint: ModelEndpoint, registry: APIRegistry, prompt: str,
) -> tuple[subprocess.CompletedProcess[str], float]:
    runtime.mkdir(parents=True)
    env = os.environ.copy()
    for variable, directory in {
        "XDG_DATA_HOME": "data",
        "XDG_CACHE_HOME": "cache",
        "XDG_CONFIG_HOME": "config",
        "XDG_STATE_HOME": "state",
        "TEMP": "temp",
        "TMP": "temp",
    }.items():
        path = runtime / directory
        path.mkdir(exist_ok=True)
        env[variable] = str(path)
    env["MVP_OPENCODE_BASE_URL"] = endpoint.base_url
    env["MVP_OPENCODE_API_KEY"] = endpoint.api_key
    env["OPENCODE_CONFIG_CONTENT"] = opencode_config(endpoint, registry)
    command = [
        str(config.OPENCODE_EXE),
        "run",
        "--pure",
        "--dir",
        str(workspace),
        "--model",
        f"{provider_kind(endpoint)[0]}/{endpoint.api_model}",
        "--agent",
        "build",
        "--format",
        "json",
        prompt,
    ]
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=workspace,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    try:
        stdout, stderr = process.communicate(timeout=config.DATASET_OPENCODE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        # OpenCode may have helper processes; terminate the complete Windows tree.
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            timeout=30,
        )
        stdout, stderr = process.communicate()
        raise subprocess.TimeoutExpired(
            command,
            config.DATASET_OPENCODE_TIMEOUT_SECONDS,
            output=stdout,
            stderr=stderr,
        )
    completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    return completed, time.monotonic() - started


def deletion_guard(workspace: Path, *, enable: bool) -> None:
    """Use a Windows DACL to reject file deletion/rename during the agent run."""
    identity = run(["whoami"], workspace).stdout.strip()
    if not identity:
        raise RuntimeError("cannot determine Windows identity for delete guard")
    if enable:
        command = ["icacls", str(workspace), "/deny", f"{identity}:(OI)(CI)(DE,DC)", "/T", "/Q"]
    else:
        command = ["icacls", str(workspace), "/remove:d", identity, "/T", "/Q"]
    result = run(command, workspace, timeout=120)
    if result.returncode:
        if enable:
            run(["icacls", str(workspace), "/remove:d", identity, "/T", "/Q"], workspace, timeout=120)
        raise RuntimeError(f"delete guard {'enable' if enable else 'disable'} failed: {result.stderr[-2000:]}")


def parse_events(stdout: str) -> tuple[str | None, list[str], dict]:
    session_id = None
    event_types: dict[str, int] = {}
    errors: list[str] = []
    valid = 0
    tool_names: dict[str, int] = {}
    for number, line in enumerate(stdout.splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"invalid JSON event at line {number}")
            continue
        valid += 1
        event_type = str(event.get("type", "unknown"))
        event_types[event_type] = event_types.get(event_type, 0) + 1
        session_id = session_id or event.get("sessionID")
        if event_type == "error":
            errors.append(json.dumps(event, ensure_ascii=False)[:2000])
        if event_type == "tool_use":
            part = event.get("part") or {}
            name = str(part.get("tool", "unknown"))
            tool_names[name] = tool_names.get(name, 0) + 1
    return session_id, errors, {
        "valid_event_count": valid,
        "event_types": event_types,
        "tool_names": tool_names,
    }


def archive_session(session_id: str | None, output: Path, runtime: Path) -> None:
    if not session_id:
        return
    env = os.environ.copy()
    env.update({
        "XDG_DATA_HOME": str(runtime / "data"),
        "XDG_CACHE_HOME": str(runtime / "cache"),
        "XDG_CONFIG_HOME": str(runtime / "config"),
        "XDG_STATE_HOME": str(runtime / "state"),
        "TEMP": str(runtime / "temp"),
        "TMP": str(runtime / "temp"),
    })
    process = run(
        [str(config.OPENCODE_EXE), "export", "--pure", "--sanitize", session_id],
        output,
        timeout=120,
        env=env,
    )
    if process.returncode == 0:
        (output / "opencode_session.json").write_text(process.stdout, encoding="utf-8")


def stage_and_diff(workspace: Path) -> tuple[str, str, str]:
    staged = run(git_command(workspace, ["add", "-A", "--", "."]), workspace)
    if staged.returncode:
        raise RuntimeError(staged.stderr[-3000:])
    test_dir = config.DATASET_AGENT_TEST_DIR
    if (workspace / test_dir).exists():
        staged_tests = run(git_command(workspace, ["add", "-f", "-A", "--", test_dir]), workspace)
        if staged_tests.returncode:
            raise RuntimeError(staged_tests.stderr[-3000:])
    raw = run(git_command(workspace, ["diff", "--cached", "--binary", "--no-ext-diff", "HEAD", "--", "."]), workspace)
    change = run(git_command(workspace, [
        "diff", "--cached", "--binary", "--no-ext-diff", "HEAD", "--", ".",
        f":(exclude,glob){test_dir}/**",
    ]), workspace)
    tests = run(git_command(workspace, [
        "diff", "--cached", "--binary", "--no-ext-diff", "HEAD", "--",
        f":(glob){test_dir}/**",
    ]), workspace)
    for result in (raw, change, tests):
        if result.returncode:
            raise RuntimeError(result.stderr[-3000:])
    return raw.stdout, change.stdout, tests.stdout


def changed_files(workspace: Path, *, exclude_agent_tests: bool) -> list[dict[str, str]]:
    command = ["diff", "--cached", "--name-status", "-z", "HEAD", "--", "."]
    if exclude_agent_tests:
        command.append(f":(exclude,glob){config.DATASET_AGENT_TEST_DIR}/**")
    result = run(git_command(workspace, command), workspace)
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:])
    fields = result.stdout.split("\0")
    files: list[dict[str, str]] = []
    index = 0
    while index < len(fields) and fields[index]:
        status = fields[index]
        index += 1
        if status.startswith(("R", "C")):
            old_path, new_path = fields[index:index + 2]
            index += 2
            files.append({"status": status, "old_path": old_path, "path": new_path})
        else:
            files.append({"status": status, "path": fields[index]})
            index += 1
    return files


def copy_generated_tests(workspace: Path, output: Path) -> None:
    source = workspace / config.DATASET_AGENT_TEST_DIR
    if source.is_dir():
        shutil.copytree(source, output / "generated_tests", dirs_exist_ok=True)


def test_location_violations(files: list[dict[str, str]]) -> list[str]:
    violations = []
    for item in files:
        path = item["path"].replace("\\", "/")
        if path == config.DATASET_AGENT_TEST_DIR or path.startswith(config.DATASET_AGENT_TEST_DIR + "/"):
            continue
        parts = Path(path).parts
        name = Path(path).name.lower()
        is_test = (
            any(part.lower() in {"test", "tests", "__tests__"} for part in parts)
            or name.startswith("test_")
            or "_test." in name
            or ".test." in name
            or ".spec." in name
        )
        if item["status"] == "A" and is_test:
            violations.append(path)
    return violations


def file_deletion_violations(files: list[dict[str, str]]) -> list[dict[str, str]]:
    return [item for item in files if item["status"].startswith(("D", "R"))]


def classify_api_failure(errors: list[str]) -> str | None:
    text = "\n".join(errors).lower()
    if (
        re.search(r'"statuscode"\s*:\s*404', text)
        and ("model" in text or "endpoint" in text)
    ):
        return "MODEL_UNAVAILABLE"
    if (
        re.search(r'"statuscode"\s*:\s*403', text)
        or "banned" in text
        or "suspended" in text
        or "\u7528\u6237\u5df2\u88ab\u5c01\u7981" in text
        or "account" in text and ("blocked" in text or "disabled" in text)
    ):
        return "ACCOUNT_BLOCKED"
    if re.search(r'"statuscode"\s*:\s*401', text) or "invalid api key" in text or "unauthorized" in text:
        return "AUTHENTICATION"
    if (
        re.search(r'"statuscode"\s*:\s*402', text)
        or "insufficient_quota" in text
        or "\u4f59\u989d\u4e0d\u8db3" in text
        or "quota exceeded" in text
    ):
        return "QUOTA"
    return None


def restore_deleted_or_renamed_files(workspace: Path, violations: list[dict[str, str]]) -> None:
    """Remove file-level deletion/rename effects before producing the accepted diff."""
    for item in violations:
        old_path = item.get("old_path", item["path"])
        restored = run(git_command(workspace, ["restore", "--source=HEAD", "--staged", "--worktree", "--", old_path]), workspace)
        if restored.returncode:
            raise RuntimeError(restored.stderr[-3000:])
        if item["status"].startswith("R"):
            renamed_path = workspace / item["path"]
            if renamed_path.exists():
                if renamed_path.is_dir():
                    shutil.rmtree(renamed_path)
                else:
                    renamed_path.unlink()
    if violations:
        staged = run(git_command(workspace, ["add", "-A", "--", "."]), workspace)
        if staged.returncode:
            raise RuntimeError(staged.stderr[-3000:])


def generate_sample(
    model: str,
    requirement: str,
    project: Path,
    project_id: str,
    task_slug: str,
    project_metadata: dict | None = None,
) -> dict:
    started = datetime.now(timezone.utc)
    project = Path(project).resolve()
    output = sample_path(project_id, task_slug, model)
    output.mkdir(parents=True, exist_ok=True)
    prompt = build_agent_prompt(requirement)
    errors: list[str] = []
    status = "FAILED"
    exit_code = None
    duration = 0.0
    session_id = None
    event_summary: dict = {}
    base_commit = base_tree = None
    endpoint = None
    raw_diff = change_diff = tests_diff = ""
    policy_raw_diff = ""
    implementation_files: list[dict[str, str]] = []
    all_files: list[dict[str, str]] = []
    deletion_violations: list[dict[str, str]] = []
    location_violations: list[str] = []
    missing_baseline_files: list[str] = []

    (output / "prompt.md").write_text(requirement.strip() + "\n", encoding="utf-8")
    (output / "agent_prompt.md").write_text(prompt, encoding="utf-8")
    try:
        if not project.is_dir():
            raise NotADirectoryError(project)
        projects_root = (config.ROOT / "ai_patch_dataset" / "projects").resolve()
        if projects_root not in project.parents:
            raise ValueError(f"project must be inside {projects_root}")
        if (project / config.DATASET_AGENT_TEST_DIR).exists():
            raise ValueError(f"baseline already contains reserved directory {config.DATASET_AGENT_TEST_DIR}")
        registry = load_api_registry(config.API_KEY_FILE)
        endpoint = registry.resolve(model).require_credentials()
        with tempfile.TemporaryDirectory(prefix="opencode-dataset-") as temp:
            workspace = Path(temp) / "repo"
            git_dir = Path(temp) / "git-metadata"
            runtime = Path(temp) / "opencode-runtime"
            base_commit, base_tree = initialize_workspace(project, workspace, git_dir)
            baseline_files = file_inventory(workspace)
            guard_enabled = False
            try:
                deletion_guard(workspace, enable=True)
                guard_enabled = True
                try:
                    process, duration = run_opencode(workspace, runtime, endpoint, registry, prompt)
                    exit_code = process.returncode
                    stdout, stderr = process.stdout, process.stderr
                except subprocess.TimeoutExpired as exc:
                    status = "TIMEOUT"
                    stdout = exc.stdout or ""
                    stderr = exc.stderr or ""
                    if isinstance(stdout, bytes):
                        stdout = stdout.decode("utf-8", errors="replace")
                    if isinstance(stderr, bytes):
                        stderr = stderr.decode("utf-8", errors="replace")
                    errors.append(f"OpenCode exceeded {config.DATASET_OPENCODE_TIMEOUT_SECONDS} seconds")
            finally:
                if guard_enabled:
                    deletion_guard(workspace, enable=False)
            (output / "generation_trace.jsonl").write_text(stdout, encoding="utf-8")
            (output / "opencode_stderr.log").write_text(stderr, encoding="utf-8")
            session_id, event_errors, event_summary = parse_events(stdout)
            errors.extend(event_errors)
            raw_diff, change_diff, tests_diff = stage_and_diff(workspace)
            all_files = changed_files(workspace, exclude_agent_tests=False)
            implementation_files = changed_files(workspace, exclude_agent_tests=True)
            deletion_violations = file_deletion_violations(all_files)
            missing_baseline_files = sorted(baseline_files - file_inventory(workspace))
            location_violations = test_location_violations(all_files)
            if deletion_violations:
                policy_raw_diff = raw_diff
                restore_deleted_or_renamed_files(workspace, deletion_violations)
                raw_diff, change_diff, tests_diff = stage_and_diff(workspace)
                all_files = changed_files(workspace, exclude_agent_tests=False)
                implementation_files = changed_files(workspace, exclude_agent_tests=True)
            copy_generated_tests(workspace, output)
            archive_session(session_id, output, runtime)

        if deletion_violations or missing_baseline_files:
            status = "FILE_DELETE_VIOLATION"
        elif location_violations:
            status = "TEST_LOCATION_VIOLATION"
        elif status == "TIMEOUT":
            pass
        elif exit_code != 0:
            status = "OPENCODE_ERROR"
        elif errors:
            status = "EVENT_ERROR"
        elif not event_summary.get("event_types", {}).get("tool_use"):
            status = "NO_TOOL_USE"
        elif not change_diff and tests_diff:
            status = "TEST_ONLY"
        elif not change_diff:
            status = "EMPTY_IMPLEMENTATION"
        else:
            status = "READY"
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {str(exc)[:3000]}")

    (output / "raw_worktree.diff").write_text(raw_diff, encoding="utf-8")
    (output / "policy_rejected.diff").write_text(policy_raw_diff, encoding="utf-8")
    (output / "change.diff").write_text(change_diff, encoding="utf-8")
    (output / "agent_tests.diff").write_text(tests_diff, encoding="utf-8")
    prompt_hash = hashlib.sha256(requirement.encode("utf-8")).hexdigest()
    agent_prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    project_data = dict(project_metadata or {})
    project_data.update({
        "project_id": project_id,
        "snapshot_path": project.relative_to(config.ROOT).as_posix() if project.is_relative_to(config.ROOT) else str(project),
        "temporary_baseline_commit": base_commit,
        "temporary_baseline_tree": base_tree,
    })
    save_json(output / "project.json", project_data)
    save_json(output / "task.json", {
        "project": project_id,
        "task_slug": task_slug,
        "original_prompt_sha256": prompt_hash,
        "agent_prompt_sha256": agent_prompt_hash,
        "test_output_policy": "agent_tests_only_v1",
        "prompt_override": True,
    })
    api_failure_kind = classify_api_failure(errors)
    save_json(output / "model.json", {
        "model": model,
        "api_site": endpoint.api_site if endpoint else None,
        "api_model": endpoint.api_model if endpoint else None,
        "api_protocol": provider_kind(endpoint)[2] if endpoint else None,
        "opencode_version": config.OPENCODE_VERSION,
        "max_agent_steps": config.DATASET_OPENCODE_MAX_STEPS,
        "agent": "build",
        "agent_protocol": "opencode_cli_v1",
        "workspace_policy": "isolated_runtime_external_git_acl_v2",
        "generated_at": started.isoformat(),
        "duration_seconds": round(duration, 3),
        "exit_code": exit_code,
        "session_id": session_id,
        "status": status,
        "api_failure_kind": api_failure_kind,
        "event_summary": event_summary,
        "errors": errors,
    })
    save_json(output / "diff_summary.json", {
        "implementation_files": implementation_files,
        "all_files": all_files,
        "agent_test_directory": config.DATASET_AGENT_TEST_DIR,
        "new_test_location_violations": location_violations,
        "file_delete_or_rename_violations": deletion_violations,
        "missing_baseline_files": missing_baseline_files,
        "implementation_diff_sha256": hashlib.sha256(change_diff.encode()).hexdigest(),
        "agent_tests_diff_sha256": hashlib.sha256(tests_diff.encode()).hexdigest(),
    })
    save_json(output / "human_label.json", {
        "status": "PENDING_HUMAN_REVIEW",
        "functional_correctness": None,
        "security": None,
        "boundary": None,
        "review_required": None,
        "severity": None,
        "evidence": [],
        "notes": "",
    })
    return {
        "project": project_id,
        "task_slug": task_slug,
        "model": model,
        "status": status,
        "sample": output.relative_to(config.ROOT).as_posix(),
        "implementation_file_count": len(implementation_files),
        "test_location_violation_count": len(location_violations),
        "api_failure_kind": api_failure_kind,
        "errors": errors,
    }
