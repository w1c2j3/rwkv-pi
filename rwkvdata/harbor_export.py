"""Export a frozen bundle as a multi-step Harbor task (task.toml schema 1.4).

Layout:
    task.toml
    environment/Dockerfile, environment/workspace/<bundle files>
    steps/step-N/instruction.md        one per user turn, plus a final test turn
    steps/step-N/tests/{test.sh,run_checks.py,checks.json}
    steps/step-N/workdir/setup.sh       final step only, when a validated fault exists

The final turn is a debugging turn when `faults` (from faults.validate) holds killed
mutants: its setup plants one regression and the turn asks the agent to run the tests,
find the cause, fix and rerun. Without a validated fault it is a plain test turn.

Verifiers record environment signals only (bundle baseline checks, the project's own
tests after the final turn, whether a fault was planted and whether test files stayed
untouched during the debugging turn). They never gate later steps and never read agent
or harness logs; trajectory QC is the quality gate.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from . import bundle as bundle_mod
from . import faults as faults_mod
from . import test_turn
from .bundle import Bundle

PI_VERSION = "1.10.0"         # latest stable at least a week old (1.10.0 published 2026-12-11)
NODE_VERSION = "22.22.1"  # matches the runtime used for environment checks on 82
DOCKERFILE = f"""\
FROM ubuntu:24.04
# Hosts may inject a client-side proxy into builds; build and run without it.
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 \\
    http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY= no_proxy= NO_PROXY=
ARG APT_MIRROR=http://cn.archive.ubuntu.com
RUN unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY \\
    && sed -i "s#http://archive.ubuntu.com#$APT_MIRROR#g" /etc/apt/sources.list.d/ubuntu.sources \\
    && apt-get -o Acquire::http::Proxy=false update \\
    && apt-get -o Acquire::http::Proxy=false install -y --no-install-recommends \\
      python3 python3-pytest build-essential make sqlite3 git curl ca-certificates xz-utils jq \\
    && rm -rf /var/lib/apt/lists/*
RUN unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && curl -fsSL https://nodejs.org/dist/v{NODE_VERSION}/node-v{NODE_VERSION}-linux-x64.tar.xz \\
      | tar -xJ -C /usr/local --strip-components=1
# Bake the pinned Pi agent in so trials skip the stock nvm/Node/npm install (see pi_agent.PreinstalledPi).
ARG NPM_REGISTRY=https://registry.npmmirror.com
RUN unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && npm install -g --ignore-scripts --registry "$NPM_REGISTRY" @earendil-works/pi-coding-agent@{PI_VERSION} \\
    && mkdir -p /root/.nvm && touch /root/.nvm/nvm.sh && pi --version
# Fallback installs fetch from GitHub inside the container on every trial and that route is
# intermittently unreachable from our hosts: make curl retry stalled or failed transfers, and
# have the nvm installer use plain downloads (METHOD=script) instead of a git clone.
RUN printf 'retry = 6\\nretry-all-errors\\nretry-delay = 2\\nconnect-timeout = 10\\nspeed-limit = 1000\\nspeed-time = 15\\n' > /root/.curlrc
ENV METHOD=script
WORKDIR /app
COPY workspace/ /app/
"""

# Docker on the collection host has ~15 usable address pools; a per-trial compose network caps concurrency there.
# The shared default bridge gives the same public egress without creating a network per trial.
COMPOSE_OVERRIDE = """\
services:
  main:
    network_mode: bridge
"""

TEST_SH = """\
#!/bin/bash
# Environment signals only; see run_checks.py.
python3 /tests/run_checks.py /tests/checks.json
"""

RUN_CHECKS = '''\
"""Run recorded checks from /app and write Harbor rewards. Never gates steps."""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path

LOGS = Path("/logs/verifier")
LOGS.mkdir(parents=True, exist_ok=True)
spec = json.loads(Path(sys.argv[1]).read_text())
results = []
for check in spec["checks"]:
    if check.get("kind") == "file_equals":
        app_root = Path("/app").resolve()
        p = (app_root / check["path"]).resolve()
        try:
            if not p.is_relative_to(app_root):
                raise OSError("path escapes /app")
            actual = p.read_text(encoding="utf-8", errors="replace")
            ok = actual == check["expected"]
            tail = "matched" if ok else f"mismatch: got {actual[:200]!r}"
        except OSError as exc:
            ok, tail = False, str(exc)
        results.append({"group": check["group"], "name": check["name"], "passed": ok, "output": tail})
        continue
    try:
        r = subprocess.run(check["argv"], cwd="/app", capture_output=True, text=True,
                           errors="replace", timeout=check["timeoutSec"])
        ok = r.returncode == 0
        if ok and check.get("expectedStdout") is not None:
            ok = r.stdout == check["expectedStdout"]
        tail = (r.stdout + r.stderr)[-4000:]
    except subprocess.TimeoutExpired:
        ok, tail = False, "timeout"
    except OSError as exc:
        ok, tail = False, str(exc)
    results.append({"group": check["group"], "name": check["name"], "passed": ok, "output": tail})
rewards = {}
for group in sorted({c["group"] for c in results}):
    members = [c for c in results if c["group"] == group]
    rewards[group] = sum(c["passed"] for c in members) / len(members)
if "tests_pass" in rewards and "bundle_checks" in rewards:
    rewards["reward"] = min(rewards["tests_pass"], rewards["bundle_checks"])
else:
    rewards["reward"] = rewards.get("tests_pass", rewards.get("bundle_checks", 0.0))
fault_spec = spec.get("faultRecord")
fault = Path(fault_spec) if fault_spec else Path("/nonexistent")
if fault.is_file():  # debugging turn: planted-fault outcome and test-file integrity
    record = json.loads(fault.read_text())
    rewards["fault_injected"] = float(bool(record.get("injected")))
    changed = [rel for rel, digest in record.get("test_files_sha256", {}).items()
               if not (Path("/app") / rel).is_file()
               or hashlib.sha256((Path("/app") / rel).read_bytes()).hexdigest() != digest]
    rewards["tests_untouched"] = float(not changed)
    record["test_files_changed"] = changed
    (LOGS / "fault.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
elif fault_spec:
    rewards["fault_injected"] = 0.0
    (LOGS / "fault.json").write_text(json.dumps({"injected": False, "missing_fault_record": True, "test_files_changed": []}, indent=1))
(LOGS / "reward.json").write_text(json.dumps(rewards))
(LOGS / "checks.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
'''


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)  # JSON strings are valid TOML basic strings


def _task_toml(bundle: Bundle, step_names: list[str], commands: list[str], source_sha: str,
               agent_timeout: int, verifier_timeout: int, fault_meta: dict) -> str:
    lines = [
        'schema_version = "1.4"',
        'multi_step_reward_strategy = "final"',
        "",
        "[task]",
        f"name = {_toml_str('rwkv-pi/' + bundle.id)}",
        f"description = {_toml_str(bundle.domain + ' ' + bundle.difficulty + ' multi-turn coding task')}",
        "",
    ]
    for name in step_names:
        lines += ["[[steps]]", f"name = {_toml_str(name)}", "",
                  "[steps.agent]", f"timeout_sec = {agent_timeout}.0", "",
                  "[steps.verifier]", f"timeout_sec = {verifier_timeout}.0", ""]
    lines += [
        "[metadata]",
        f"task_id = {_toml_str(bundle.id)}",
        f"family = {_toml_str(bundle.family)}",
        f"domain = {_toml_str(bundle.domain)}",
        f"difficulty_target = {_toml_str(bundle.difficulty)}",
        f"source_bundle_sha256 = {_toml_str(source_sha)}",
        f"test_commands = {json.dumps(commands, ensure_ascii=False)}",
        *(f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in fault_meta.items()),
        "",
        "[verifier]",
        f"timeout_sec = {verifier_timeout}.0",
        'environment_mode = "shared"',
        "",
        "[agent]",
        f"timeout_sec = {agent_timeout}.0",
        "",
        "[environment]",
        "build_timeout_sec = 900.0",
        "cpus = 2",
        "memory_mb = 4096",
        "storage_mb = 8192",
        "",
        "[environment.env]",  # runtime override for host-injected proxies
        *(f'{k} = ""' for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")),
        "",
    ]
    return "\n".join(lines)


def _checks(bundle: Bundle, commands: list[str] | None, fault_record: str | None = None) -> dict:
    checks = []
    for i, c in enumerate(bundle.checks):
        if c.kind == "file_equals":
            checks.append({"group": "bundle_checks", "name": f"bundle-{i}", "kind": "file_equals",
                           "path": c.path, "expected": c.expected, "timeoutSec": c.timeout_sec})
        else:
            entry = {"group": "bundle_checks", "name": f"bundle-{i}", "argv": list(c.argv), "timeoutSec": c.timeout_sec}
            if c.expected_stdout is not None:
                entry["expectedStdout"] = c.expected_stdout
            checks.append(entry)
    for cmd in commands or []:
        checks.append({"group": "tests_pass", "name": cmd, "argv": ["bash", "-lc", cmd],
                       "timeoutSec": 300})
    spec = {"schemaVersion": 1, "checks": checks}
    if fault_record:
        spec["faultRecord"] = fault_record
    return spec


# Extra Ubuntu 24.04 packages per declared toolchain (bundle task.toolchains); each is its own cached layer.
TOOLCHAINS = {"go": "golang-go", "rust": "rustc cargo", "java": "openjdk-17-jdk-headless"}
# "web": pinned React/TypeScript packages for TSX/JSX projects, installed once in /opt/web and linked as
# /app/node_modules (the container has no registry access at run time).
WEB_PACKAGES = ("@types/node@22.9.0", "@types/react@18.3.12", "@types/react-dom@18.3.1", "jsdom@25.0.1",
                "react@18.3.1", "react-dom@18.3.1", "tsx@4.19.2", "typescript@5.6.3")
# A bundle may ship this script to build state that plain files cannot carry (e.g. git history); it runs once at
# image build time in /app and is removed, so the agent never sees it.
SETUP_SCRIPT = ".task-setup.sh"


def dockerfile(bundle: Bundle, base_image: str | None = None) -> str:
    unknown = set(bundle.toolchains) - set(TOOLCHAINS) - {"web"}
    if unknown:
        raise ValueError(f"{bundle.id}: unknown toolchains {sorted(unknown)}")
    base = task_dockerfile(base_image)
    head, copy = base.split("WORKDIR /app\n")
    if base_image and "web" in bundle.toolchains and "ARG NPM_REGISTRY" not in head:
        head += "ARG NPM_REGISTRY=https://registry.npmmirror.com\n"
    extra = "".join(
        "RUN unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && apt-get -o Acquire::http::Proxy=false update \\\n"
        f"    && apt-get -o Acquire::http::Proxy=false install -y --no-install-recommends {TOOLCHAINS[t]} \\\n"
        "    && rm -rf /var/lib/apt/lists/*\n" for t in sorted(set(bundle.toolchains) - {"web"}))
    link = ""
    if "web" in bundle.toolchains:
        extra += ("RUN unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && mkdir -p /opt/web && cd /opt/web \\\n"
                  "    && echo '{\"private\":true}' > package.json && npm install --no-audit --no-fund --save-exact --ignore-scripts "
                  f'--registry "$NPM_REGISTRY" {" ".join(WEB_PACKAGES)}\n')
        link = "RUN [ -e /app/node_modules ] || ln -s /opt/web/node_modules /app/node_modules\n"
    # rm -f: the script may delete itself
    setup = f"RUN bash {SETUP_SCRIPT} && rm -f {SETUP_SCRIPT}\n" if SETUP_SCRIPT in bundle.files else ""
    return head + extra + "WORKDIR /app\n" + copy + link + setup


def task_dockerfile(base_image: str | None = None) -> str:
    """Task Dockerfile: either the full standalone recipe or a fast layer on top of a prebuilt base image."""
    if not base_image:
        return DOCKERFILE
    return (
        f"FROM {base_image}\n"
        "ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 \\\n"
        "    http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY= no_proxy= NO_PROXY=\n"
        "WORKDIR /app\n"
        "COPY workspace/ /app/\n"
    )


def export(bundle: Bundle, out_root: Path, *, faults: dict | None = None, base_image: str | None = None,
           agent_timeout: int = 1800, verifier_timeout: int = 600) -> Path:
    """Write one Harbor task directory and return its path. Overwrites nothing.

    `faults` is the report from faults.validate(); with killed mutants the final turn
    becomes a debugging turn.
    """
    detected_commands = test_turn.detect_commands(bundle.files)
    commands = list((faults or {}).get("passing_commands") or detected_commands)
    killed = [k for k in (faults or {}).get("killed") or [] if "__main__" not in k["old"]]
    # Understand/ops bundles may ship no runnable tests: then the bundle's own turns are the whole task.
    final_turn = (test_turn.debug_instruction(bundle.id, commands) if killed
                  else test_turn.instruction(bundle.id, commands) if commands else None)
    turns = [*bundle.turns, *([final_turn] if final_turn else [])]
    fault_meta = {
        "final_turn": "debug" if killed else "test" if commands else "none",
        "fault_candidates": len(killed),
        "fault_baseline_pass": bool((faults or {}).get("baseline_pass")),
        "fault_tried": int((faults or {}).get("tried") or 0),
        "fault_survived": int((faults or {}).get("survived") or 0),
    }
    names = [f"step-{i + 1}" for i in range(len(turns))]

    if not bundle.id or bundle.id in (".", "..") or any(c in bundle.id for c in ("/", "\\", "\x00")):
        raise ValueError(f"Unsafe bundle id: {bundle.id!r}")
    task_dir = out_root / bundle.id
    if task_dir.exists():
        raise FileExistsError(task_dir)
    tmp = out_root / f".{bundle.id}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    workspace = tmp / "environment" / "workspace"
    bundle_mod.write_workspace(workspace, bundle.files)
    (tmp / "environment" / "Dockerfile").write_text(dockerfile(bundle, base_image=base_image))
    (tmp / "environment" / "docker-compose.yaml").write_text(COMPOSE_OVERRIDE)

    source_sha = hashlib.sha256(bundle.source_path.read_bytes()).hexdigest()
    (tmp / "task.toml").write_text(
        _task_toml(bundle, names, commands, source_sha, agent_timeout, verifier_timeout, fault_meta))
    for index, (name, text) in enumerate(zip(names, turns)):
        step = tmp / "steps" / name
        tests = step / "tests"
        tests.mkdir(parents=True)
        (step / "instruction.md").write_text(text.rstrip() + "\n", encoding="utf-8")
        final = index == len(turns) - 1
        record = faults_mod.FAULT_RECORD if final and killed else None
        (tests / "checks.json").write_text(
            json.dumps(_checks(bundle, commands if final else None, record), ensure_ascii=False, indent=1))
        if record:
            (step / "workdir").mkdir()
            setup_path = step / "workdir" / "setup.sh"
            setup_path.write_text(faults_mod.setup_script(killed, commands))
            setup_path.chmod(0o755)
        (tests / "run_checks.py").write_text(RUN_CHECKS)
        (tests / "test.sh").write_text(TEST_SH)
        (tests / "test.sh").chmod(0o755)
    tmp.rename(task_dir)
    return task_dir
