from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


OUTPUT_LIMIT = 4000


def _tail(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return value[-OUTPUT_LIMIT:]


def _status(returncode: int) -> str:
    if returncode == 0:
        return "PASS"
    if returncode == 1:
        return "FAIL"
    return "ERROR"


def _run_one(
    root: Path,
    selector: str,
    timeout_seconds: int,
    pytest_args: list[str],
) -> dict[str, Any]:
    command = [sys.executable, "-m", "pytest", "-q", *pytest_args, selector]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "TIMEOUT",
            "duration_seconds": round(time.monotonic() - started, 3),
            "stdout": _tail(exc.stdout),
            "stderr": _tail(exc.stderr),
        }
    return {
        "status": _status(completed.returncode),
        "returncode": completed.returncode,
        "duration_seconds": round(time.monotonic() - started, 3),
        "stdout": _tail(completed.stdout),
        "stderr": _tail(completed.stderr),
    }


def _decision(results: list[dict[str, Any]]) -> str:
    if not results:
        return "NOT_RUN"
    if any(
        item["before"]["status"] == "PASS"
        and item["after"]["status"] in {"FAIL", "ERROR"}
        for item in results
    ):
        return "REGRESSION_FOUND"
    if any(item["before"]["status"] != "PASS" or item["after"]["status"] != "PASS" for item in results):
        return "INCONCLUSIVE"
    return "NO_REGRESSION_OBSERVED"


def run_test_matrix(
    plan: dict[str, Any],
    before_root: Path,
    after_root: Path,
    *,
    timeout_seconds: int = 120,
    pytest_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run each frozen selector against before and after source roots."""
    args = pytest_args or []
    results = []
    for test in plan["selected_tests"]:
        selector = test["selector"]
        results.append({
            "id": test["id"],
            "kind": test["kind"],
            "selector": selector,
            "before": _run_one(before_root, selector, timeout_seconds, args),
            "after": _run_one(after_root, selector, timeout_seconds, args),
        })
    return {
        "schema_version": 1,
        "decision": _decision(results),
        "tests": results,
    }
