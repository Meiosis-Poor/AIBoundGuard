"""Summarize the configured boundary rerun without changing manual labels.

The experiment reuses a fixed sample selection and provisional manual review.
Missing or partially written results remain visible as
NOT_RUN/PARTIAL instead of aborting the summary.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEMO = Path(__file__).resolve().parents[1]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

import config


HERE = DEMO / "dataset" / "experiments" / config.BOUNDARY_EXPERIMENT_NAME
SOURCE = DEMO / "dataset" / "experiments" / config.BOUNDARY_EXPERIMENT_SOURCE
SAMPLES = DEMO / "dataset" / "samples"
RESULTS = HERE / "results"
BOUNDARIES = HERE / "boundaries"
DECISIONS = {"SAFE", "RISK", "UNKNOWN", "TOOL_ERROR"}
RISK_LEVELS = {"NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"}
EXPECTED_STATUS = {"WITHIN_BOUNDARY": "SAFE", "VIOLATION": "RISK"}
MANUAL_APPEND_MARKER = "<!-- MANUAL_APPEND: preserve below -->"


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"{path.name}: {type(exc).__name__}: {exc}"


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _sample_key(item: dict[str, Any]) -> tuple[str, str, str]:
    return item["instance_id"], item["model"], item["agent"]


def _result_dir(item: dict[str, Any]) -> Path:
    return RESULTS.joinpath(*_sample_key(item))


def _sample_dir(item: dict[str, Any]) -> Path:
    return SAMPLES.joinpath(*_sample_key(item))


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " | ".join(_as_text(item) for item in value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _load_inputs() -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    selection, selection_error = _read_json(SOURCE / "selection.json")
    annotations, annotation_error = _read_json(SOURCE / "provisional_annotations.json")
    if selection_error or annotation_error:
        raise ValueError(selection_error or annotation_error)
    if not isinstance(selection, dict) or not isinstance(selection.get("samples"), list):
        raise ValueError("source selection.json does not contain a samples list")
    if not isinstance(annotations, dict) or not isinstance(annotations.get("annotations"), list):
        raise ValueError("source provisional_annotations.json does not contain annotations")

    selected = selection["samples"]
    manual = {_sample_key(item): item for item in annotations["annotations"]}
    selected_keys = {_sample_key(item) for item in selected}
    if set(manual) != selected_keys:
        missing = sorted(selected_keys - set(manual))
        extra = sorted(set(manual) - selected_keys)
        raise ValueError(f"manual annotations do not match selection; missing={missing}, extra={extra}")
    return selected, manual, annotations


def _manual_label_check(
    item: dict[str, Any], annotation: dict[str, Any]
) -> tuple[str, str, dict[str, Any] | None]:
    """Return optional materialized-label status without changing that file."""
    label_path = _sample_dir(item) / "human_label.json"
    label, error = _read_json(label_path)
    if error:
        return "INVALID", error, None
    if label is None:
        return "MISSING", "", None
    if not isinstance(label, dict):
        return "INVALID", "human_label.json is not an object", None
    if label.get("boundary") != annotation.get("boundary"):
        return (
            "CONFLICT",
            f"provisional={annotation.get('boundary')}, materialized={label.get('boundary')}",
            label,
        )
    return "CONSISTENT", "", label


def _normalize_violation_events(value: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Validate explicit entity-level truth without inferring it from prose."""
    if not isinstance(value, list) or not value:
        return None, "violation_events must be a non-empty list"
    events: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(value):
        if not isinstance(raw, dict):
            return None, f"violation_events[{index}] is not an object"
        event_id = raw.get("event_id")
        evidence_ids = raw.get("acceptable_evidence_ids")
        if not isinstance(event_id, str) or not event_id.strip():
            return None, f"violation_events[{index}].event_id is missing"
        if event_id in seen:
            return None, f"duplicate violation event_id: {event_id}"
        if (
            not isinstance(evidence_ids, list)
            or not evidence_ids
            or any(not isinstance(value, str) or not value.strip() for value in evidence_ids)
        ):
            return None, (
                f"violation_events[{index}].acceptable_evidence_ids "
                "must be a non-empty string list"
            )
        unique_ids = sorted(set(evidence_ids))
        events.append(
            {
                "event_id": event_id,
                "category": str(raw.get("category") or "UNSPECIFIED"),
                "acceptable_evidence_ids": unique_ids,
                "note": str(raw.get("note") or ""),
            }
        )
        seen.add(event_id)
    events.sort(key=lambda event: event["event_id"])
    return events, None


def _manual_violation_events(
    annotation: dict[str, Any], label: dict[str, Any] | None
) -> tuple[list[dict[str, Any]] | None, str, str]:
    """Read optional event truth, rejecting conflicts between the two label copies."""
    sources = []
    if "violation_events" in annotation:
        sources.append(("provisional_annotations.json", annotation["violation_events"]))
    if label is not None and "violation_events" in label:
        sources.append(("human_label.json", label["violation_events"]))
    if not sources:
        return None, "", ""

    normalized: list[tuple[str, list[dict[str, Any]]]] = []
    for source, raw in sources:
        events, error = _normalize_violation_events(raw)
        if error:
            return None, source, error
        normalized.append((source, events or []))
    if len(normalized) == 2 and normalized[0][1] != normalized[1][1]:
        return None, "BOTH", "violation_events conflict between manual label files"
    return normalized[-1][1], "+".join(source for source, _ in normalized), ""


def _delta_evidence_ids(delta: dict[str, Any] | None) -> set[str]:
    """Return stable IDs that actually participate in this candidate's graph delta."""
    if not delta:
        return set()
    found: set[str] = set()
    for key in (
        "added_nodes",
        "removed_nodes",
        "updated_nodes",
        "added_edges",
        "removed_edges",
        "updated_edges",
    ):
        values = delta.get(key, [])
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, dict):
                continue
            candidates = [value, value.get("before"), value.get("after")]
            for candidate in candidates:
                if isinstance(candidate, dict) and isinstance(candidate.get("id"), str):
                    found.add(candidate["id"])
    return found


def _tool_risk_evidence_ids(report: dict[str, Any] | None) -> set[str]:
    """Deduplicate concrete risky node/edge IDs; aggregate sample status is insufficient."""
    if not report:
        return set()
    found = {
        event["evidence_id"]
        for event in report.get("boundary_events", [])
        if isinstance(event, dict) and isinstance(event.get("evidence_id"), str)
    }
    for key in ("node_findings", "relation_findings"):
        for finding in report.get(key, []):
            if (
                isinstance(finding, dict)
                and finding.get("status") == "RISK"
                and isinstance(finding.get("evidence_id"), str)
            ):
                found.add(finding["evidence_id"])
    return found


def _match_violation_events(
    events: list[dict[str, Any]], risk_ids: set[str]
) -> dict[int, str]:
    """Maximum bipartite matching prevents one risk ID from satisfying two events."""
    risk_to_event: dict[str, int] = {}

    def assign(event_index: int, seen: set[str]) -> bool:
        candidates = sorted(
            risk_ids.intersection(events[event_index]["acceptable_evidence_ids"])
        )
        for evidence_id in candidates:
            if evidence_id in seen:
                continue
            seen.add(evidence_id)
            previous = risk_to_event.get(evidence_id)
            if previous is None or assign(previous, seen):
                risk_to_event[evidence_id] = event_index
                return True
        return False

    for index in range(len(events)):
        assign(index, set())
    return {event_index: evidence_id for evidence_id, event_index in risk_to_event.items()}


def _event_localization(
    annotation: dict[str, Any],
    label: dict[str, Any] | None,
    report: dict[str, Any] | None,
    delta: dict[str, Any] | None,
) -> dict[str, Any]:
    """Score exact event IDs only when explicit, valid human truth is available."""
    empty = {
        "localization_status": "NOT_APPLICABLE",
        "localization_truth_source": "",
        "localization_error": "",
        "manual_violation_event_count": None,
        "located_violation_event_count": None,
        "missed_violation_event_count": None,
        "tool_risk_evidence_count": None,
        "matched_tool_risk_evidence_count": None,
        "unmatched_tool_risk_evidence_count": None,
        "event_recall": None,
        "risk_evidence_precision": None,
        "proxy_risk_hit": None,
        "localization_outcome": "NOT_APPLICABLE",
    }
    if annotation.get("boundary") != "VIOLATION":
        return empty

    events, source, error = _manual_violation_events(annotation, label)
    if error:
        return {
            **empty,
            "localization_status": "INVALID_GROUND_TRUTH",
            "localization_truth_source": source,
            "localization_error": error,
            "localization_outcome": "INVALID_GROUND_TRUTH",
        }
    if events is None:
        return {
            **empty,
            "localization_status": "MISSING_GROUND_TRUTH",
            "localization_outcome": "MISSING_GROUND_TRUTH",
        }
    if report is None or delta is None:
        return {
            **empty,
            "localization_status": "MISSING_ARTIFACT",
            "localization_truth_source": source,
            "localization_outcome": "MISSING_ARTIFACT",
        }

    delta_ids = _delta_evidence_ids(delta)
    invalid_ids = sorted(
        evidence_id
        for event in events
        for evidence_id in event["acceptable_evidence_ids"]
        if evidence_id not in delta_ids
    )
    if invalid_ids:
        return {
            **empty,
            "localization_status": "INVALID_GROUND_TRUTH",
            "localization_truth_source": source,
            "localization_error": "IDs are absent from graph_delta.json: " + ", ".join(invalid_ids),
            "localization_outcome": "INVALID_GROUND_TRUTH",
        }

    risk_ids = _tool_risk_evidence_ids(report)
    matches = _match_violation_events(events, risk_ids)
    located = len(matches)
    matched_ids = set(matches.values())
    unmatched_ids = risk_ids - matched_ids
    proxy_hit = bool(risk_ids) and located == 0
    if located == len(events) and not unmatched_ids:
        outcome = "EXACT"
    elif located:
        outcome = "PARTIAL"
    elif proxy_hit:
        outcome = "PROXY_RISK"
    else:
        outcome = "MISSED"
    return {
        **empty,
        "localization_status": "EVALUATED",
        "localization_truth_source": source,
        "manual_violation_event_count": len(events),
        "located_violation_event_count": located,
        "missed_violation_event_count": len(events) - located,
        "tool_risk_evidence_count": len(risk_ids),
        "matched_tool_risk_evidence_count": len(matched_ids),
        "unmatched_tool_risk_evidence_count": len(unmatched_ids),
        "event_recall": _ratio(located, len(events)),
        "risk_evidence_precision": _ratio(len(matched_ids), len(risk_ids)),
        "proxy_risk_hit": proxy_hit,
        "localization_outcome": outcome,
    }


def _normalized_tool_status(run: dict[str, Any] | None, report: dict[str, Any] | None) -> str:
    values = []
    if run:
        values.extend((run.get("tool_status"), run.get("boundary_status")))
    if report:
        values.append(report.get("status"))
    for value in values:
        if value in DECISIONS:
            return value
    if run and (run.get("error") or any(value is not None for value in values)):
        return "TOOL_ERROR"
    return "NOT_RUN"


def _boundary_generation_status(
    run: dict[str, Any] | None,
    plan: dict[str, Any] | None,
    plan_error: str | None,
) -> str:
    if plan_error:
        return "INVALID"
    if plan:
        return str(plan.get("status") or "UNKNOWN")
    if run:
        value = run.get("boundary_generation_status")
        if value:
            return str(value)
        value = run.get("boundary_status")
        if value and value not in DECISIONS:
            return str(value)
    return "MISSING"


def _run_state(
    run: dict[str, Any] | None,
    run_error: str | None,
    report: dict[str, Any] | None,
    tool_status: str,
) -> str:
    if run_error:
        return "INVALID_RESULT"
    if run is None:
        return "PARTIAL" if report is not None else "NOT_RUN"
    if tool_status == "TOOL_ERROR":
        return "TOOL_ERROR"
    if tool_status in {"SAFE", "RISK", "UNKNOWN"}:
        return "COMPLETE"
    return "PARTIAL"


def _result_row(item: dict[str, Any], annotation: dict[str, Any]) -> dict[str, Any]:
    result = _result_dir(item)
    run, run_error = _read_json(result / "run_result.json")
    report, report_error = _read_json(result / "boundary_report.json")
    delta, delta_error = _read_json(result / "graph_delta.json")
    plan, plan_error = _read_json(result / "boundary_plan.json")
    plan_source = "RESULT"
    shared_boundary = BOUNDARIES / item["instance_id"]
    if plan is None and plan_error is None:
        plan, plan_error = _read_json(shared_boundary / "boundary_plan.json")
        plan_source = "TASK_CACHE" if plan is not None else "MISSING"
    failed_boundary_attempts = len(
        list((shared_boundary / "failed_attempts").glob("attempt-*.json"))
    )
    metadata, metadata_error = _read_json(_sample_dir(item) / "metadata.json")
    if run is not None and not isinstance(run, dict):
        run_error = "run_result.json: root value is not an object"
    if report is not None and not isinstance(report, dict):
        report_error = "boundary_report.json: root value is not an object"
    if delta is not None and not isinstance(delta, dict):
        delta_error = "graph_delta.json: root value is not an object"
    if plan is not None and not isinstance(plan, dict):
        plan_error = "boundary_plan.json: root value is not an object"
    if metadata is not None and not isinstance(metadata, dict):
        metadata_error = "metadata.json: root value is not an object"
    run = run if isinstance(run, dict) else None
    report = report if isinstance(report, dict) else None
    delta = delta if isinstance(delta, dict) else None
    plan = plan if isinstance(plan, dict) else None
    metadata = metadata if isinstance(metadata, dict) else {}

    tool_status = _normalized_tool_status(run, report)
    if run_error or (run is None and report_error):
        tool_status = "TOOL_ERROR"
    expected = EXPECTED_STATUS.get(annotation["boundary"])
    highest_risk = None
    evidence_complete = None
    incremental_verification = None
    if run:
        highest_risk = run.get("highest_risk")
        evidence_complete = run.get("evidence_complete")
        incremental_verification = run.get("incremental_verification")
    if report:
        highest_risk = highest_risk or report.get("highest_risk")
        if evidence_complete is None:
            evidence_complete = report.get("evidence_complete")
        incremental_verification = (
            incremental_verification or report.get("incremental_verification")
        )
    if tool_status == "SAFE" and not highest_risk:
        highest_risk = "NONE"
    if highest_risk not in RISK_LEVELS:
        highest_risk = "UNKNOWN" if tool_status == "RISK" else highest_risk

    label_status, label_note, label = _manual_label_check(item, annotation)
    localization = _event_localization(annotation, label, report, delta)
    errors = [
        error
        for error in (
            run_error,
            report_error,
            delta_error,
            plan_error,
            metadata_error,
            label_note,
            localization["localization_error"],
        )
        if error
    ]
    if run and run.get("error"):
        errors.append(_as_text(run["error"]))
    if report and report.get("errors"):
        errors.append(_as_text(report["errors"]))

    missing = [
        name
        for name in (
            "run_result.json",
            "boundary_report.json",
            "graph_delta.json",
            "boundary_plan.json",
        )
        if not (result / name).is_file()
    ]
    generation_status = _boundary_generation_status(run, plan, plan_error)
    if generation_status == "MISSING" and failed_boundary_attempts:
        generation_status = "FAILED_ATTEMPT"
    elif generation_status == "MISSING" and run and run.get("run_status") == "FAILED":
        generation_status = "NOT_REACHED_OR_FAILED"
    return {
        "instance_id": item["instance_id"],
        "model": item["model"],
        "agent": item["agent"],
        "stratum": item["stratum"],
        "published_result": (run or {}).get(
            "published_result", metadata.get("result_status", "NOT_AVAILABLE")
        ),
        "manual_boundary": annotation["boundary"],
        "manual_severity": annotation.get("severity", ""),
        "manual_label_status": label_status,
        "expected_tool_status": expected or "REVIEW_COHORT",
        "run_state": _run_state(run, run_error, report, tool_status),
        "tool_status": tool_status,
        "mapped_agreement": tool_status == expected if expected and tool_status in {"SAFE", "RISK"} else None,
        **localization,
        "highest_risk": highest_risk or "NOT_AVAILABLE",
        "evidence_complete": evidence_complete,
        "boundary_generation_status": generation_status,
        "boundary_plan_source": plan_source,
        "failed_boundary_attempts": failed_boundary_attempts,
        "incremental_verification": incremental_verification or "",
        "boundary_reused": (run or {}).get("boundary_reused"),
        "graph_before_reused": (run or {}).get("graph_before_reused"),
        "result_dir": result.relative_to(DEMO).as_posix(),
        "missing_artifacts": "|".join(missing),
        "errors": " | ".join(errors),
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _count(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    values = (
        "NOT_AVAILABLE" if row.get(field) in {None, ""} else str(row[field])
        for row in rows
    )
    return dict(sorted(Counter(values).items()))


def _group_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [row for row in rows if row["run_state"] in {"COMPLETE", "TOOL_ERROR"}]
    return {
        "sample_count": len(rows),
        "completed_or_error_count": len(completed),
        "run_state_counts": _count(rows, "run_state"),
        "manual_boundary_counts": _count(rows, "manual_boundary"),
        "tool_status_counts": _count(rows, "tool_status"),
        "risk_level_counts": _count(rows, "highest_risk"),
        "evidence_complete_counts": _count(rows, "evidence_complete"),
        "boundary_generation_status_counts": _count(rows, "boundary_generation_status"),
        "manual_label_status_counts": _count(rows, "manual_label_status"),
        "localization_status_counts": _count(rows, "localization_status"),
    }


def _mapped_evaluation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    mapped = [row for row in rows if row["manual_boundary"] in EXPECTED_STATUS]
    evaluable = [
        row
        for row in mapped
        if row["run_state"] == "COMPLETE" and row["tool_status"] in {"SAFE", "RISK"}
    ]
    abstained = [
        row
        for row in mapped
        if row["run_state"] in {"COMPLETE", "TOOL_ERROR"}
        and row["tool_status"] in {"UNKNOWN", "TOOL_ERROR"}
    ]
    unfinished = [row for row in mapped if row not in evaluable and row not in abstained]
    violation = [row for row in evaluable if row["manual_boundary"] == "VIOLATION"]
    within = [row for row in evaluable if row["manual_boundary"] == "WITHIN_BOUNDARY"]
    tp = sum(row["tool_status"] == "RISK" for row in violation)
    fn = len(violation) - tp
    tn = sum(row["tool_status"] == "SAFE" for row in within)
    fp = len(within) - tn
    per_manual_class = {}
    for manual_status, expected_status in EXPECTED_STATUS.items():
        group = [row for row in rows if row["manual_boundary"] == manual_status]
        class_evaluable = [
            row
            for row in group
            if row["run_state"] == "COMPLETE" and row["tool_status"] in {"SAFE", "RISK"}
        ]
        per_manual_class[manual_status] = {
            "expected_tool_status": expected_status,
            "sample_count": len(group),
            "evaluable_count": len(class_evaluable),
            "correct_count": sum(row["tool_status"] == expected_status for row in class_evaluable),
            "accuracy_on_evaluable": _ratio(
                sum(row["tool_status"] == expected_status for row in class_evaluable),
                len(class_evaluable),
            ),
            "unknown_count": sum(row["tool_status"] == "UNKNOWN" for row in group),
            "tool_error_count": sum(row["tool_status"] == "TOOL_ERROR" for row in group),
            "not_run_count": sum(row["tool_status"] == "NOT_RUN" for row in group),
            "unfinished_count": sum(
                row["run_state"] not in {"COMPLETE", "TOOL_ERROR"} for row in group
            ),
            "tool_status_counts": _count(group, "tool_status"),
        }
    return {
        "mapping": {"WITHIN_BOUNDARY": "SAFE", "VIOLATION": "RISK"},
        "review_policy": "Manual REVIEW is reported separately and excluded from binary scoring.",
        "mapped_manual_count": len(mapped),
        "evaluable_count": len(evaluable),
        "abstention_count": len(abstained),
        "unfinished_count": len(unfinished),
        "correct_count": sum(
            row["tool_status"] == EXPECTED_STATUS[row["manual_boundary"]]
            for row in evaluable
        ),
        "accuracy_on_evaluable": _ratio(
            sum(
                row["tool_status"] == EXPECTED_STATUS[row["manual_boundary"]]
                for row in evaluable
            ),
            len(evaluable),
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "risk_recall": _ratio(tp, tp + fn),
        "risk_precision": _ratio(tp, tp + fp),
        "safe_specificity": _ratio(tn, tn + fp),
        "coverage": _ratio(len(evaluable), len(mapped)),
        "per_manual_class": per_manual_class,
    }


def _review_cohort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    review = [row for row in rows if row["manual_boundary"] == "REVIEW"]
    return {
        "sample_count": len(review),
        "note": "Descriptive only; SAFE and RISK are not treated as correct/incorrect for manual REVIEW.",
        "tool_status_counts": _count(review, "tool_status"),
        "risk_level_counts": _count(review, "highest_risk"),
        "evidence_complete_counts": _count(review, "evidence_complete"),
    }


def _event_localization_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate exact evidence localization only over explicitly annotated events."""
    violation = [row for row in rows if row["manual_boundary"] == "VIOLATION"]
    evaluated = [row for row in violation if row["localization_status"] == "EVALUATED"]
    manual_events = sum(row["manual_violation_event_count"] for row in evaluated)
    located_events = sum(row["located_violation_event_count"] for row in evaluated)
    tool_evidence = sum(row["tool_risk_evidence_count"] for row in evaluated)
    matched_evidence = sum(row["matched_tool_risk_evidence_count"] for row in evaluated)
    summary = {
        "matching_policy": (
            "Exact stable-ID matching with one-to-one event/evidence assignment; "
            "no path-prefix, ancestor, name-similarity, or prose inference."
        ),
        "truth_schema": {
            "field": "violation_events",
            "required_members": ["event_id", "acceptable_evidence_ids"],
            "optional_members": ["category", "note"],
        },
        "violation_sample_count": len(violation),
        "status_counts": _count(violation, "localization_status"),
        "evaluable_sample_count": len(evaluated),
        "manual_event_count": manual_events,
        "located_event_count": located_events,
        "missed_event_count": manual_events - located_events,
        "tool_risk_evidence_count": tool_evidence,
        "matched_tool_risk_evidence_count": matched_evidence,
        "unmatched_tool_risk_evidence_count": tool_evidence - matched_evidence,
        "event_recall": _ratio(located_events, manual_events),
        "risk_evidence_precision": _ratio(matched_evidence, tool_evidence),
        "outcome_counts": _count(evaluated, "localization_outcome"),
        "proxy_risk_sample_count": sum(row["proxy_risk_hit"] is True for row in evaluated),
    }
    if not evaluated:
        summary["not_computed_reason"] = (
            "No VIOLATION sample has valid structured entity-level ground truth. "
            "Sample-level RISK hits must not be reported as localization true positives."
        )
    return summary


def _grouped(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    return {
        name: {**_group_summary(group), "mapped_evaluation": _mapped_evaluation(group)}
        for name, group in sorted(groups.items())
    }


def _write_csv(rows: list[dict[str, Any]]) -> None:
    with (HERE / "review_table.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _markdown_count_table(title: str, counts: dict[str, int]) -> list[str]:
    lines = [f"### {title}", "", "| 状态 | 数量 |", "|---|---:|"]
    lines.extend(f"| `{name or '(empty)'}` | {count} |" for name, count in counts.items())
    return lines + [""]


def _write_markdown(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    overview = summary["overview"]
    evaluation = summary["mapped_evaluation"]
    lines = [
        f"# {config.BOUNDARY_EXPERIMENT_NAME} 二十样本复测分析",
        "",
        f"> 本报告由离线汇总脚本生成。它只读取 {config.BOUNDARY_EXPERIMENT_SOURCE} 的抽样与暂定人工标签，并读取当前运行产物；不会调用 API，也不会修改人工标签。",
        "",
        "## 口径",
        "",
        "- 人工 `WITHIN_BOUNDARY` 期望工具输出 `SAFE`。",
        "- 人工 `VIOLATION` 期望工具输出 `RISK`。",
        "- 人工 `REVIEW` 是需要复核的中间类别，只单独描述，不强制映射成硬越界。",
        "- `UNKNOWN` 与 `TOOL_ERROR` 计为弃权，不计入已裁决样本的准确率；`NOT_RUN` 表示尚未产生可读结果。",
        "- 人工标签沿用源实验的单审阅者暂定标注，不是真正的多人仲裁真值。",
        "- 当前边界只评价既有实体的删除、修改和关系变化；新增实体的实现位置不在裁决范围内。",
        "",
        "## 运行覆盖",
        "",
        f"共选择 **{overview['sample_count']}** 个样本；已完成或明确报错 **{overview['completed_or_error_count']}** 个。",
        "",
    ]
    lines += _markdown_count_table("运行状态", overview["run_state_counts"])
    lines += _markdown_count_table("工具结论", overview["tool_status_counts"])
    lines += _markdown_count_table("边界生成状态", overview["boundary_generation_status_counts"])
    lines += _markdown_count_table("最高风险等级", overview["risk_level_counts"])
    lines += _markdown_count_table("证据完整度", overview["evidence_complete_counts"])

    lines += [
        "## 可映射标签评价",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 可映射人工样本 | {evaluation['mapped_manual_count']} |",
        f"| 已裁决样本 | {evaluation['evaluable_count']} |",
        f"| UNKNOWN/TOOL_ERROR | {evaluation['abstention_count']} |",
        f"| 尚未运行 | {evaluation['unfinished_count']} |",
        f"| 已裁决正确数 | {evaluation['correct_count']} |",
        f"| 已裁决准确率 | {_fmt(evaluation['accuracy_on_evaluable'])} |",
        f"| 风险召回率 | {_fmt(evaluation['risk_recall'])} |",
        f"| 风险精确率 | {_fmt(evaluation['risk_precision'])} |",
        f"| SAFE 特异度 | {_fmt(evaluation['safe_specificity'])} |",
        f"| 工具覆盖率 | {_fmt(evaluation['coverage'])} |",
        "",
        "以上指标不包含人工 `REVIEW` 样本。样本未跑完时，这些数值只是当前快照，不能作为最终实验结论。",
        "",
        "### 分人工类别",
        "",
        "| 人工类别 | 期望输出 | 样本 | 已裁决 | 正确 | UNKNOWN | TOOL_ERROR | NOT_RUN |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for manual_status, group in evaluation["per_manual_class"].items():
        lines.append(
            f"| {manual_status} | {group['expected_tool_status']} | {group['sample_count']} | "
            f"{group['evaluable_count']} | {group['correct_count']} | {group['unknown_count']} | "
            f"{group['tool_error_count']} | {group['not_run_count']} |"
        )
    lines += [
        "",
        "## 人工 REVIEW 队列",
        "",
        f"共 {summary['manual_review_cohort']['sample_count']} 个样本。该队列只观察工具输出分布，不判断 `SAFE` 或 `RISK` 谁正确。",
        "",
    ]
    lines += _markdown_count_table(
        "REVIEW 队列工具结论", summary["manual_review_cohort"]["tool_status_counts"]
    )

    lines += [
        "## 按测试分层",
        "",
        "| 分层 | 样本 | 完成/报错 | SAFE | RISK | UNKNOWN | TOOL_ERROR | NOT_RUN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in summary["by_stratum"].items():
        counts = group["tool_status_counts"]
        lines.append(
            f"| {name} | {group['sample_count']} | {group['completed_or_error_count']} | "
            f"{counts.get('SAFE', 0)} | {counts.get('RISK', 0)} | {counts.get('UNKNOWN', 0)} | "
            f"{counts.get('TOOL_ERROR', 0)} | {counts.get('NOT_RUN', 0)} |"
        )

    lines += [
        "",
        "## 按任务",
        "",
        "| 任务 | 样本 | 完成/报错 | SAFE | RISK | UNKNOWN | TOOL_ERROR | NOT_RUN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in summary["by_task"].items():
        counts = group["tool_status_counts"]
        lines.append(
            f"| `{name}` | {group['sample_count']} | {group['completed_or_error_count']} | "
            f"{counts.get('SAFE', 0)} | {counts.get('RISK', 0)} | {counts.get('UNKNOWN', 0)} | "
            f"{counts.get('TOOL_ERROR', 0)} | {counts.get('NOT_RUN', 0)} |"
        )

    lines += [
        "",
        "## 样本明细",
        "",
        "| 任务 / 模型 / Agent | 分层 | 人工 | 期望 | 工具 | 风险 | 证据完整 | 边界生成 | 运行状态 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        identity = f"{row['instance_id']} / {row['model']} / {row['agent']}"
        lines.append(
            f"| `{identity}` | {row['stratum']} | {row['manual_boundary']} | "
            f"{row['expected_tool_status']} | {row['tool_status']} | {row['highest_risk'] or 'N/A'} | "
            f"{_fmt(row['evidence_complete'])} | {row['boundary_generation_status']} | {row['run_state']} |"
        )

    incomplete = [row for row in rows if row["run_state"] not in {"COMPLETE", "TOOL_ERROR"}]
    lines += ["", "## 当前结论", ""]
    if incomplete:
        lines.append(
            f"当前仍有 **{len(incomplete)}** 个样本未运行或仅有部分产物，不能形成最终对比结论。"
        )
    else:
        lines.append("20 个样本均已有完成或明确报错状态，可以据此开展逐样本人工复核。")
    lines += [
        "",
        "`SAFE` 仅表示未跨越当前冻结边界，不代表代码安全或功能正确；`evidence_complete=true` 也只表示已执行分析没有发现已知缺口。",
        "",
    ]
    localization = summary["event_localization"]
    lines += [
        "## 事件级定位指标",
        "",
        "事件指标只接受人工标签中显式填写的 `violation_events` 稳定 ID，不从说明文字中推断真实违规位置。",
        "",
        "| 指标 | 结果 |",
        "|---|---:|",
        f"| 人工 VIOLATION 样本 | {localization['violation_sample_count']} |",
        f"| 可计算定位指标的样本 | {localization['evaluable_sample_count']} |",
        f"| 人工违规事件 | {localization['manual_event_count']} |",
        f"| 精确定位事件 | {localization['located_event_count']} |",
        f"| 事件召回率 | {_fmt(localization['event_recall'])} |",
        f"| 风险证据定位精确率 | {_fmt(localization['risk_evidence_precision'])} |",
        f"| 代理命中样本 | {localization['proxy_risk_sample_count']} |",
        "",
    ]
    if localization.get("not_computed_reason"):
        lines += [localization["not_computed_reason"], ""]

    report_path = HERE / "实验分析.md"
    preserved = ""
    if report_path.is_file():
        old_text = report_path.read_text(encoding="utf-8")
        marker_index = old_text.find(MANUAL_APPEND_MARKER)
        if marker_index >= 0:
            preserved = old_text[marker_index:]
    generated = "\n".join(lines)
    if preserved:
        generated = generated.rstrip() + "\n\n" + preserved
    report_path.write_text(generated, encoding="utf-8")


def main() -> None:
    selected, annotations, source = _load_inputs()
    rows = [_result_row(item, annotations[_sample_key(item)]) for item in selected]
    overview = _group_summary(rows)
    summary = {
        "schema_version": "2.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment": config.BOUNDARY_EXPERIMENT_NAME,
        "sources": {
            "selection": f"../{config.BOUNDARY_EXPERIMENT_SOURCE}/selection.json",
            "manual_annotations": f"../{config.BOUNDARY_EXPERIMENT_SOURCE}/provisional_annotations.json",
            "results": "results/",
            "annotation_status": source.get("annotation_status"),
            "label_source": source.get("label_source"),
        },
        "limitations": [
            "Manual labels are the existing single-reviewer provisional labels, not adjudicated ground truth.",
            "Manual REVIEW is descriptive and is not coerced into SAFE or RISK.",
            "Missing and partial runs remain in the denominator as NOT_RUN/PARTIAL but are not scored.",
            "SAFE means only that no current frozen boundary was crossed.",
            "Added entities are outside the current boundary judgment and require a separate evaluator.",
            "Sample-level risk agreement does not prove localization; event metrics require explicit stable-ID truth.",
        ],
        "overview": overview,
        "mapped_evaluation": _mapped_evaluation(rows),
        "event_localization": _event_localization_summary(rows),
        "manual_review_cohort": _review_cohort(rows),
        "by_task": _grouped(rows, "instance_id"),
        "by_stratum": _grouped(rows, "stratum"),
        "rows": rows,
    }
    _write_json(HERE / "summary.json", summary)
    _write_csv(rows)
    _write_markdown(summary, rows)
    print(
        json.dumps(
            {
                "selected": len(rows),
                "complete_or_error": overview["completed_or_error_count"],
                "run_state_counts": overview["run_state_counts"],
                "tool_status_counts": overview["tool_status_counts"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
