"""Read-only view of a frozen question bundle (schemaVersion 1).

Bundles are the pipeline's source of truth. This module never rewrites them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Check:
    argv: tuple[str, ...]
    timeout_sec: float
    kind: str = "command"
    expected_stdout: str | None = None
    path: str | None = None
    expected: str | None = None


@dataclass(frozen=True)
class Bundle:
    id: str
    family: str
    domain: str
    difficulty: str
    prompt: str
    followups: tuple[str, ...]
    files: dict[str, str]
    checks: tuple[Check, ...]
    environment: str
    source_path: Path
    toolchains: tuple[str, ...] = ()

    @property
    def turns(self) -> tuple[str, ...]:
        """User requests in order: the initial prompt, then each follow-up."""
        return (self.prompt, *self.followups)


def write_workspace(root: Path, files: dict[str, str]) -> None:
    """Materialize bundle files. Bundles carry text only, so a file starting with a shebang is made executable
    (scripts that Makefiles and tests call as ./script must keep working in the task image)."""
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        if text.startswith("#!"):
            target.chmod(0o755)


def with_turns(b: Bundle, turns: list[str]) -> Bundle:
    """The bundle with reviewed user turns (e.g. labels stripped); the frozen file is not touched.

    TASK.md embeds the first request, so it is updated when it contains the original text."""
    if not turns or len(turns) != len(b.turns):
        raise ValueError(f"{b.id}: {len(turns)} reviewed turns for {len(b.turns)} bundle turns")
    files = dict(b.files)
    if "TASK.md" in files and b.prompt in files["TASK.md"]:
        files["TASK.md"] = files["TASK.md"].replace(b.prompt, turns[0], 1)
    return replace(b, prompt=turns[0], followups=tuple(turns[1:]), files=files)


def load_turns(path: str | Path) -> dict[str, list[str]]:
    """Reviewed turns by bundle id from a JSON-lines file of {"id", "turns"} records."""
    out: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r:
            out[r["id"]] = r["turns"]
    return out


def _validate_id(task_id: str, path: Path) -> str:
    if not isinstance(task_id, str) or not task_id or task_id in (".", "..") or any(c in task_id for c in ("/", "\\", "\x00")):
        raise ValueError(f"{path}: unsafe task id {task_id!r}")
    return task_id


def _validate_rel_path(name: str, path: Path) -> str:
    parts = Path(name).parts
    if (
        not isinstance(name, str)
        or not name
        or not parts
        or name in (".", "..")
        or name.startswith(("/", "\\"))
        or "\\" in name
        or "\x00" in name
        or ".." in parts
        or ":" in name
    ):
        raise ValueError(f"{path}: unsafe workspace path {name!r}")
    return name


def load(path: str | Path) -> Bundle:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schemaVersion") != 1:
        raise ValueError(f"{path}: unsupported bundle schemaVersion {raw.get('schemaVersion')!r}")
    task = raw["task"]
    task_id = _validate_id(task["id"], path)
    for name in task["files"]:
        _validate_rel_path(name, path)
    parsed_checks: list[Check] = []
    for c in task["checks"]:
        ctype = c.get("type")
        if ctype == "command":
            parsed_checks.append(
                Check(
                    tuple(c["argv"]),
                    c.get("timeoutMs", 60000) / 1000,
                    kind="command",
                    expected_stdout=c.get("expectedStdout"),
                )
            )
        elif ctype == "file_equals":
            parsed_checks.append(
                Check(
                    (),
                    c.get("timeoutMs", 15000) / 1000,
                    kind="file_equals",
                    path=_validate_rel_path(str(c["path"]), path),
                    expected=str(c["expected"]),
                )
            )
        else:
            raise ValueError(f"{path}: unsupported check type {ctype!r}")
    checks = tuple(parsed_checks)
    followups = tuple(f if isinstance(f, str) else f["prompt"] for f in raw.get("followups", []))
    return Bundle(
        id=task_id,
        family=task["family"],
        domain=task["domain"],
        difficulty=task.get("difficulty", ""),
        prompt=task["prompt"],
        followups=followups,
        files=dict(task["files"]),
        checks=checks,
        environment=raw.get("review", {}).get("baseEnvironmentId") or task["family"],
        source_path=path,
        toolchains=tuple(task.get("toolchains", ())),
    )
