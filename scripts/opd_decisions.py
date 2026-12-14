#!/usr/bin/env python3
"""Build supervised decisions from isolated two-file rename projects and score held-out logs."""

import argparse
import collections
import json
import random
import re
import subprocess
from pathlib import Path

from opd_cycle import (
    PROJECT_CHECK,
    ROOT,
    digest,
    exclusions,
    keyed,
    put,
    read,
    require,
    rows,
    sha,
    valid_edit,
    validate_action,
)


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def plain_path(value):
    return re.sub(r"^(?:/workspace/|\./)", "", value) if isinstance(value, str) else ""


def events(record):
    """A decision at request n cannot see results from that same request."""
    calls, stream = {}, []
    for m in record["messages"]:
        if m["role"] == "assistant":
            for item in m["content"]:
                if item["type"] == "toolCall":
                    calls[item["id"]] = item
        elif m["role"] == "toolResult":
            tool = calls.pop(m["callId"])
            require(tool["name"] == m["name"], "tool result mismatch")
            args = tool["arguments"]
            stream.append(
                dict(
                    step=m["step"],
                    post=m.get("post", {}),
                    name=tool["name"],
                    args=args,
                    path=plain_path(args.get("path")),
                    ok=not m.get("failed"),
                    text="".join(x.get("text", "") for x in m["content"]),
                )
            )
    return stream


def succeeded(e):
    return (
        e["name"] == "bash"
        and e["args"].get("command", "").strip() == PROJECT_CHECK
        and e["ok"]
        and e["text"].strip() == "Both files match."
    )


def replacement(before, expected):
    """Prefer the smallest unique literal. Otherwise select each changed line once."""
    if before == expected:
        return None
    old = before.splitlines()
    new = expected.splitlines()
    if len(old) != len(new):
        return None
    changed = [(x, y) for x, y in zip(old, new) if x != y]
    if len(changed) == 1:
        x, y = changed[0]
        a = len(x) - len(x.lstrip())
        if x[a:] and before.count(x[a:]) == 1 and x[:a] == y[:a]:
            return [dict(oldText=x[a:], newText=y[a:])]
    if not changed or len(changed) > 4 or any(not x or before.count(x) != 1 for x, _ in changed):
        return None
    return [dict(oldText=x, newText=y) for x, y in changed]


def tool_action(name, **arguments):
    body = json.dumps(dict(name=name, arguments=arguments), ensure_ascii=False, separators=(",", ":"))
    return "<tool_call>" + body + "</tool_call>\n\n"


def choose(task, state, previous, prompt):
    if not previous or state.get("check.py") != task["files"]["check.py"]:
        return
    expected = task["expected"]
    if state == expected:
        e = previous[-1]
        if succeeded(e):
            # The answer may only claim what the most recent observation proves.
            if prompt.endswith("Both files match.\n</tool_response>\n\nAssistant: <think"):
                yield "finish", "", "已完成两份文件的同步修改，检查通过。\n\n"
        elif e["name"] == "edit" and e["ok"]:
            yield "verify", "", tool_action("bash", command=PROJECT_CHECK)
        return

    # A mismatch may be a stale edit or a partially applied rename. Correct only
    # from visible, current source. Never put the reference file in the prompt.
    for e in reversed(previous):
        if e["ok"] or e["name"] not in ("bash", "edit"):
            continue
        path = e["path"]
        if e["name"] == "bash":
            match = re.match(r"Mismatch: (.+)", e["text"])
            if not match:
                continue
            path = match[1].strip()
        if path == "check.py" or path not in expected or state.get(path) in (None, expected[path]):
            continue
        failure = e
        break
    else:
        return
    before = state[path]
    edits = replacement(before, expected[path])
    later = [x for x in previous if x["step"] > failure["step"]]
    if any(x["name"] in ("bash", "write", "edit") for x in later):
        return
    refreshed = any(x["ok"] and x["name"] == "read" and x["path"] == path for x in later)
    evidence = [failure["text"]] + [x["text"] for x in later if x["name"] == "read" and x["path"] == path]
    if edits and all(any(v["oldText"] in s for s in evidence) and v["oldText"] in prompt for v in edits):
        yield "edit", path, tool_action("edit", path=path, edits=edits)
    elif not refreshed:
        yield "read", path, tool_action("read", path=path)


def candidates(task, r, trace_hash):
    stream = events(r)
    seen = set()
    for step, (prompt, state) in enumerate(zip(r["prompts"], r["states"]), 1):
        require(prompt.endswith("Assistant: <think") and task["prompt"] in prompt, "invalid prompt")
        prior = [e for e in stream if e["step"] < step]
        for kind, path, action in choose(task, state, prior, prompt):
            if kind in seen:
                continue
            seen.add(kind)
            # Use the same empty reasoning prefix for every class so it cannot reveal the answer.
            proof = dict(
                trajectory=trace_hash,
                state=fingerprint(state),
                step=step,
                path=path,
                complete=state == task["expected"],
                checked=succeeded(prior[-1]),
                target=digest(action.encode()),
                decision=kind,
            )
            row = dict(
                id=task["id"] + "-" + kind,
                project=task["id"],
                decision=kind,
                origin="reference",
                prefix=prompt + "></think>\n",
                action=action,
                proof=proof,
            )
            yield row, state


def load(tasks, logs):
    lock = read(logs / "plan.json")
    require(lock["tasks"] == sha(tasks) and lock["mode"] == "project", "wrong project collection")
    require(lock["source"] == sha(ROOT / "scripts/opd_recovery.mjs"), "project runner has changed")
    for tid, t in keyed(rows(tasks)).items():
        require(
            len(t["files"]) == 3
            and t["files"].keys() == t["expected"].keys()
            and t["files"]["check.py"] == t["expected"]["check.py"]
            and all(t["files"][p] != t["expected"][p] for p in t["files"] if p != "check.py"),
            "expected two distinct target files and an unchanged checker",
        )
        file = logs / (tid + ".json")
        r = read(file)
        require(
            r["id"] == tid
            and r["mode"] == "project"
            and 0 < len(r["states"]) == len(r["prompts"]) <= lock["requestLimit"],
            "incomplete trajectory " + tid,
        )
        require(r["states"][0] == t["files"], "wrong initial state " + tid)
        for m in r["messages"]:
            if m.get("stop") == "error" and not r["timedOut"]:
                error = m.get("error") or ""
                require(
                    (r["limit"] and error == "Request budget reached")
                    or error.startswith(("RWKV_TOOL_LOOP:", "RWKV_PROSE_LOOP:"))
                    or error
                    in (
                        "Unclosed reasoning block.",
                        "Lightning prose repetition loop aborted.",
                        "Truncated tool call; execution refused.",
                    ),
                    "unexpected provider error " + tid + " " + error[:100],
                )
        yield t, r, sha(file)


def replay_edits(patches):
    """Return IDs whose native Pi edits reproduce the expected file exactly."""
    script = """
    import { readFileSync } from 'node:fs';
    import { pathToFileURL } from 'node:url';
    import { resolve } from 'node:path';
    const src=resolve(process.env.RWKV_PI_SOURCE,'packages/coding-agent/src/core/tools/edit-diff.ts');
    const { applyEditsToNormalizedContent }=await import(pathToFileURL(src));
    const verified=[];
    for(const p of JSON.parse(readFileSync(0, 'utf8'))){
      try {
        const result=applyEditsToNormalizedContent(p.before,p.edits,p.path);
        if(result.newContent===p.after) verified.push(p.id);
      } catch {}
    }
    console.log(JSON.stringify(verified));
    """
    child = subprocess.run(
        ["node", "scripts/run-pi-source.mjs", "--input-type=module", "-e", script],
        input=json.dumps(patches),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        cwd=ROOT,
    )
    return set(json.loads(child.stdout))


def build(tasks, logs, out, excluded, cap, omit_finish=False):
    require(excluded and cap > 0, "positive cap and exclusion list required")
    deny = exclusions(excluded)
    staged, patches = [], []
    models = set()
    for task, record, key in load(tasks, logs):
        require(task["id"] not in deny, "held-out task in training pool")
        require(not record["timedOut"], "do not train on timed out trajectories")
        models.add(record["model"])
        for r, state in candidates(task, record, key):
            if r["decision"] == "edit":
                path = r["proof"]["path"]
                args = json.loads(r["action"].removeprefix("<tool_call>").removesuffix("</tool_call>\n\n"))[
                    "arguments"
                ]
                patches.append(
                    dict(
                        id=r["id"],
                        path=path,
                        edits=args["edits"],
                        before=state[path],
                        after=task["expected"][path],
                    )
                )
            staged.append(r)
    require(len(models) == 1, "empty or mixed student collection")
    passed = replay_edits(patches)
    by_kind = collections.defaultdict(list)
    for r in staged:
        if r["decision"] == "edit":
            if r["id"] not in passed:
                continue
            r["proof"]["replayed"] = True
        validate_action(r)
        by_kind[r["decision"]].append(r)
    required = {"edit", "read", "verify"}
    if not omit_finish:
        required.add("finish")
    require(required <= set(by_kind), "missing decision class")
    rng = random.Random(571)
    selected = []
    for kind in sorted(by_kind):
        rng.shuffle(by_kind[kind])
        selected.extend(by_kind[kind][:cap])
    rng.shuffle(selected)
    if omit_finish:
        # Drop only after sampling so the remaining rows keep the same order in both arms.
        selected = [r for r in selected if r["decision"] != "finish"]
    out.mkdir(parents=True, exist_ok=True)
    put(out / "verified.jsonl", selected, lines=True)
    stats = dict(
        tasks=sha(tasks),
        rollout=sha(logs / "plan.json"),
        projects=len({x["project"] for x in selected}),
        available={k: len(v) for k, v in by_kind.items()},
        included=collections.Counter(x["decision"] for x in selected),
        excluded=[sha(f) for f in excluded],
        digest=sha(out / "verified.jsonl"),
    )
    put(out / "selection.json", stats)
    print(stats)


def measure(task, record):
    expected = task["expected"]
    targets = set(expected) - {"check.py"}
    stream = events(record)
    edited = set()
    checked = False
    after_failure = collections.Counter()
    last_check = None
    last_check_index = None
    for i, event in enumerate(stream):
        tool, path, step = event["name"], event["path"], event["step"]
        if tool == "edit":
            if (
                event["ok"]
                and path in targets
                and valid_edit(event["args"])
                and event["post"].get(path) == expected[path]
            ):
                edited.add(path)
            elif not event["ok"]:
                nxt = next((e for e in stream[i + 1 :] if e["step"] > step), None)
                if nxt:
                    after_failure["sameRead"] += int(nxt["name"] == "read" and nxt["path"] == path)
                    after_failure["repeat"] += int(nxt["name"] == "edit" and nxt["args"] == event["args"])
                    after_failure["direct"] += int(
                        nxt["name"] == "edit" and nxt["ok"] and nxt["path"] == path
                    )
        # Verification belongs to the checked files. A later grep or git status
        # is not a mutation. Invalidate on a successful edit or an observed change.
        if (tool in ("edit", "write") and event["ok"]) or record["states"][step - 1] != expected:
            checked = False
        if tool == "bash" and event["args"].get("command", "").strip() == "cd /workspace && " + PROJECT_CHECK:
            event = {**event, "args": {"command": PROJECT_CHECK}}
        if succeeded(event) and record["states"][step - 1] == expected:
            checked = True
            last_check = step
            last_check_index = i
    exact = record["final"] == expected
    stopped = record["ended"] == "stop" and not (record["limit"] or record["timedOut"])
    native = targets == edited and all(e["name"] != "write" for e in stream)
    verified = exact and checked and all(s == expected for s in record["states"][last_check:])
    strict = verified and stopped and native
    return dict(
        exact=int(exact),
        nativeExact=int(native and exact),
        verified=int(verified),
        stopped=int(stopped),
        strict=int(strict),
        immediate=int(
            strict and len(record["prompts"]) == last_check + 1 and last_check_index == len(stream) - 1
        ),
        stale=int(bool(task.get("conflict"))),
        triggered=int(record["changed"]),
        budget=int(record["limit"]),
        timeouts=int(record["timedOut"]),
        editCalls=sum(e["name"] == "edit" for e in stream),
        failed=sum(e["name"] == "edit" and not e["ok"] for e in stream),
        sameRead=after_failure["sameRead"],
        repeat=after_failure["repeat"],
        direct=after_failure["direct"],
        requests=len(record["prompts"]),
    )


def score(tasks, logs, out):
    details = {}
    groups = collections.defaultdict(list)
    names = set()
    for t, r, _ in load(tasks, logs):
        names.add(r["model"])
        key = t["id"]
        details[key] = measure(t, r)
        for group in ("all", "stale" if t.get("conflict") else "clean", t["ext"]):
            groups[group].append(key)
    require(len(names) == 1, "empty or mixed model evaluation")
    totals = {}
    for group, ids in groups.items():
        totals[group] = dict(n=len(ids), **{k: sum(details[i][k] for i in ids) for k in details[ids[0]]})
    put(
        out,
        dict(
            tasks=sha(tasks), plan=read(logs / "plan.json"), model=names.pop(), totals=totals, details=details
        ),
    )
    print(out.name, totals["all"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    cmd = ap.add_subparsers(required=True)
    for fn in [build, score]:
        sub = cmd.add_parser(fn.__name__)
        sub.set_defaults(run=fn)
        sub.add_argument("tasks", type=Path)
        sub.add_argument("logs", type=Path)
        sub.add_argument("out", type=Path)
        if fn == build:
            sub.add_argument("--exclude", dest="excluded", type=Path, action="append", required=True)
            sub.add_argument("--cap", type=int, default=24)
            sub.add_argument("--omit-finish", action="store_true", help="omit closing replies after sampling")
    args = vars(ap.parse_args())
    args.pop("run")(**args)


if __name__ == "__main__":
    main()
