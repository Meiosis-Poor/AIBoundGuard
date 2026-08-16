"""在内存中应用 unified diff，并只重建变更文件的声明子图。"""

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from build_graph import extract_blob_into_graph, is_tracked_file, resolve_relations
from graph import Graph


HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass(slots=True)
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[tuple[str, str]] = field(default_factory=list)


@dataclass(slots=True)
class FileChange:
    old_path: str | None
    new_path: str | None
    hunks: list[Hunk] = field(default_factory=list)


def _safe_relative(value: str, strip_git_prefix: bool = False) -> str | None:
    value = value.strip().strip('"').replace("\\", "/")
    if value == "/dev/null":
        return None
    if strip_git_prefix and value.startswith(("a/", "b/")):
        value = value[2:]
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe diff path: {value}")
    return path.as_posix()


def _check_hunks(changes: list[FileChange]) -> None:
    for change in changes:
        for hunk in change.hunks:
            old_count = sum(tag in {" ", "-"} for tag, _ in hunk.lines)
            new_count = sum(tag in {" ", "+"} for tag, _ in hunk.lines)
            if (old_count, new_count) != (hunk.old_count, hunk.new_count):
                raise ValueError(
                    f"invalid hunk counts for {change.old_path or change.new_path}: "
                    f"expected {hunk.old_count}/{hunk.new_count}, got {old_count}/{new_count}"
                )


def parse_diff(diff_path: Path) -> list[FileChange]:
    """Parse textual Git/unified diff into file changes and hunks in O(|diff|)."""
    lines = diff_path.read_text(encoding="utf-8").splitlines()
    if any(line.startswith(("GIT binary patch", "Binary files ", "@@@")) for line in lines):
        raise ValueError("binary and combined diffs are not supported")

    changes: list[FileChange] = []
    current: FileChange | None = None
    active: Hunk | None = None
    active_counts = [0, 0]
    from_git_header = False

    def finish() -> None:
        nonlocal current, active, from_git_header
        if current:
            changes.append(current)
        current = None
        active = None
        from_git_header = False

    for line in lines:
        if active:
            if line.startswith("\\ No newline at end of file"):
                active.lines.append(("\\", ""))
                continue
            if active_counts[0] < active.old_count or active_counts[1] < active.new_count:
                if line and line[0] in {" ", "+", "-"}:
                    tag = line[0]
                    active.lines.append((tag, line[1:]))
                    active_counts[0] += tag in {" ", "-"}
                    active_counts[1] += tag in {" ", "+"}
                    continue
                raise ValueError("truncated unified diff hunk")
            active = None

        if line.startswith("diff --git "):
            finish()
            parts = shlex.split(line)
            if len(parts) != 4:
                raise ValueError(f"invalid git diff header: {line}")
            current = FileChange(_safe_relative(parts[2], True), _safe_relative(parts[3], True))
            from_git_header = True
        elif current and line.startswith("rename from "):
            current.old_path = _safe_relative(line.removeprefix("rename from "))
        elif current and line.startswith("rename to "):
            current.new_path = _safe_relative(line.removeprefix("rename to "))
        elif line.startswith("--- "):
            if current is None or (current.new_path is not None and not from_git_header):
                finish()
                current = FileChange(None, None)
            current.old_path = _safe_relative(line[4:].split("\t", 1)[0], True)
        elif current and line.startswith("+++ "):
            current.new_path = _safe_relative(line[4:].split("\t", 1)[0], True)
        elif line.startswith("@@ "):
            if current is None:
                raise ValueError("hunk appears before file header")
            match = HUNK_HEADER.match(line)
            if not match:
                raise ValueError(f"invalid hunk header: {line}")
            old_start, old_count, new_start, new_count = match.groups()
            active = Hunk(
                int(old_start), int(old_count or 1), int(new_start), int(new_count or 1),
            )
            active_counts[:] = [0, 0]
            current.hunks.append(active)

    finish()
    if not changes:
        raise ValueError("diff contains no recognizable file changes")
    _check_hunks(changes)
    return changes


def _without_eol(line: str) -> str:
    return line[:-2] if line.endswith("\r\n") else line[:-1] if line.endswith(("\n", "\r")) else line


def _apply_hunks(raw: bytes, hunks: list[Hunk], path: str) -> bytes:
    source = raw.decode("utf-8")
    old_lines = source.splitlines(keepends=True)
    newline = "\r\n" if any(line.endswith("\r\n") for line in old_lines) else "\n"
    result: list[str] = []
    cursor = 0

    for hunk in hunks:
        start = max(0, hunk.old_start - 1)
        if start < cursor or start > len(old_lines):
            raise ValueError(f"hunk position does not match baseline: {path}")
        result.extend(old_lines[cursor:start])
        cursor = start
        previous = ""
        for tag, text in hunk.lines:
            if tag == "\\":
                if previous in {" ", "+"} and result:
                    result[-1] = _without_eol(result[-1])
                continue
            if tag in {" ", "-"}:
                if cursor >= len(old_lines) or _without_eol(old_lines[cursor]) != text:
                    raise ValueError(f"diff context does not match baseline: {path}")
                if tag == " ":
                    result.append(old_lines[cursor])
                cursor += 1
            else:
                result.append(text + newline)
            previous = tag
    result.extend(old_lines[cursor:])
    return "".join(result).encode("utf-8")


def materialize_changes(project: Path, changes: list[FileChange]) -> dict[str, bytes | None]:
    """Return a path->after-blob overlay; ``None`` represents deletion."""
    overrides: dict[str, bytes | None] = {}
    for change in changes:
        if change.old_path:
            source_path = project / Path(change.old_path)
            if not source_path.is_file():
                raise ValueError(f"baseline file does not exist: {change.old_path}")
            raw = source_path.read_bytes()
        else:
            raw = b""
        after = _apply_hunks(raw, change.hunks, change.old_path or change.new_path or "unknown")
        if change.old_path and change.old_path != change.new_path:
            overrides[change.old_path] = None
        if change.new_path:
            overrides[change.new_path] = after
        elif change.old_path:
            overrides[change.old_path] = None
    return overrides


def update_graph(
    before: Graph,
    project: Path,
    changes: list[FileChange],
) -> tuple[Graph, dict[str, bytes | None]]:
    """Replace changed declaration subgraphs, then rebuild cached semantic relations."""
    overrides = materialize_changes(project, changes)
    graph = before.clone()
    affected_paths = set(overrides)
    graph.remove_nodes(
        node.id for node in graph.nodes.values()
        if node.attrs.get("path") in affected_paths
    )
    parse_errors = [path for path in graph.metadata.get("parse_errors", []) if path not in affected_paths]
    if parse_errors:
        graph.metadata["parse_errors"] = parse_errors
    else:
        graph.metadata.pop("parse_errors", None)
    for relative, raw in sorted(overrides.items()):
        if raw is not None and is_tracked_file(Path(relative)):
            extract_blob_into_graph(graph, relative, raw)

    nonempty_modules = {node.owner for node in graph.nodes.values() if node.type == "FILE"}
    stack = list(nonempty_modules)
    while stack:
        owner = graph.nodes[stack.pop()].owner
        if owner and owner.startswith("module:") and owner not in nonempty_modules:
            nonempty_modules.add(owner)
            stack.append(owner)
    graph.remove_nodes(
        node.id for node in graph.nodes.values()
        if node.type == "MODULE" and node.id not in nonempty_modules
    )

    # Unchanged callers can start or stop resolving to changed symbols, so relations are refreshed globally.
    resolve_relations(graph)
    graph.metadata.update({"build_mode": "INCREMENTAL", "changed_paths": sorted(affected_paths)})
    return graph, overrides
