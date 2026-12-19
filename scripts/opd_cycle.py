#!/usr/bin/env python3
"""Reproducible native Pi local-action distillation and paired Harbor evaluation."""

import argparse
import ast
import collections
import fcntl
import hashlib
import json
import math
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
TOOLS = "read,write,edit,bash,grep,find,ls"
# No network, environment inheritance, writable code or host home mount.
RUN = [
    "bwrap",
    "--die-with-parent",
    "--unshare-all",
    "--ro-bind",
    "/usr",
    "/usr",
    "--symlink",
    "usr/bin",
    "/bin",
    "--symlink",
    "usr/lib",
    "/lib",
    "--symlink",
    "usr/lib64",
    "/lib64",
    "--dev",
    "/dev",
    "--proc",
    "/proc",
    "--tmpfs",
    "/tmp",
    "--ro-bind",
    ".",
    "/workspace",
    "--chdir",
    "/workspace",
    "--clearenv",
    "--setenv",
    "PATH",
    "/usr/bin:/bin",
    "python3",
    "-B",
    "-c",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def keyed(items):
    out = {}
    for r in items:
        k = r["id"]
        require(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", k) and k not in out,
            "invalid or duplicate id " + k,
        )
        out[k] = r
    return out


def put(p, obj, *, lines=False, replace=False):
    data = (
        "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in obj)
        if lines
        else json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )
    if p.exists() and not replace:
        require(p.read_text() == data, f"input changed, create a new run instead of reusing {p}")
        return
    with tempfile.NamedTemporaryFile("w", dir=p.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, p)


def check(code, tests):
    require(
        any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(tests))),
        "a hidden behavioral assertion is required",
    )
    marker = "done-" + secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as wd:
        Path(wd, "core.py").write_text(code)
        r = subprocess.run(
            RUN + [tests + f"\nprint({marker!r})\n"], cwd=wd, capture_output=True, timeout=8, check=False
        )
    if not r.returncode:
        return "pass" if r.stdout.rstrip().endswith(marker.encode()) else "error"
    if b"AssertionError" in r.stderr:
        return "fail"
    return "error"


def exclusions(paths):
    deny = set()
    for p in paths:
        ids = set(p.read_text().split())
        require(ids, f"empty exclusion file {p}")
        deny.update(ids)
    return deny


def prepare(c, src, bans):
    deny = exclusions(bans)
    tasks = keyed(rows(src))
    require(tasks and not deny.intersection(tasks), "empty or contaminated training pool")
    metadata = {
        "schema": 1,
        "source": sha(src),
        "excluded": sorted(sha(p) for p in bans),
        "count": len(tasks),
        "pi": sha(ROOT / "pi-source.lock.json"),
    }
    put(c / "inputs.json", metadata)
    queue, signatures = [], set()
    for tid, t in tasks.items():
        require(t["broken"] != t["reference"] and t["tests"].strip() and t["prompt"].strip(), tid)
        require(
            t["tests"].strip() not in t["prompt"] and t["reference"].strip() not in t["prompt"],
            "hidden verification material in task " + tid,
        )
        sig = digest(t["broken"].strip().encode())
        require(sig not in signatures, "duplicate starting file " + tid)
        signatures.add(sig)
        require(check(t["broken"], t["tests"]) == "fail", "baseline must fail an assertion " + tid)
        require(check(t["reference"], t["tests"]) == "pass", "invalid reference " + tid)
        task = dict(
            prompt=t["prompt"],
            files={"core.py": t["broken"]},
            checks=[dict(type="command", argv=RUN + [t["tests"]], timeoutMs=8000)],
        )
        queue.append(dict(id=tid, pool="opd-repair", task=task))
    put(c / "private.jsonl", list(tasks.values()), lines=True)
    put(c / "queue.jsonl", queue, lines=True)
    put(c / "prepared.json", {k: sha(c / k) for k in ("inputs.json", "queue.jsonl", "private.jsonl")})
    print(f"{len(queue)} distinct tasks, all broken baselines failed and all references passed")


def verify(c, marker):
    manifest = read(c / marker)
    require(manifest, "empty completion marker")
    for name, expected in manifest.items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "nonlocal artifact")
        require(sha(c / name) == expected, "artifact has changed " + name)


def profile_history(profile):
    script = ROOT / "pipeline/collect-native-pi-baton.mjs"
    require(script.is_file(), "native Pi collector missing. See docs/OPD_CYCLE.zh-CN.md")
    result = subprocess.check_output(
        ["node", "scripts/run-pi-source.mjs", "scripts/opd_replay.mjs", "--profile", str(profile)],
        cwd=ROOT,
        text=True,
    )
    report = json.loads(result)
    print(report["history"]["detail"], flush=True)
    return report


def collect(c, profile, workers, requests, timeout):
    verify(c, "prepared.json")
    require(min(workers, requests, timeout) > 0, "invalid rollout budget")
    p = read(profile)
    require(
        p["backend"] == "lightning" and p["toolFormat"] == p["promptTemplate"] == "xml",
        "expected Lightning XML",
    )
    script = ROOT / "pipeline/collect-native-pi-baton.mjs"
    effective = profile_history(profile)
    require(
        not effective.get("inactive"),
        "remove inactive history keys from the OPD profile or environment",
    )
    url = p["baseUrl"].rstrip("/") + "/models"
    model = json.load(urlopen(url, timeout=10))["data"][0]["id"]
    require(p["model"] == model, "serving model mismatch")
    put(
        c / "rollout.json",
        dict(
            profile=sha(profile),
            model=model,
            script=sha(script),
            capture_second_prompt=True,
            effective=effective,
            workers=workers,
            requests=requests,
            timeout=timeout,
            tools=TOOLS,
        ),
    )
    subprocess.run(
        [
            "node",
            "scripts/run-pi-source.mjs",
            str(script),
            "--profile",
            str(profile),
            "--queue",
            str(c / "queue.jsonl"),
            "--out-dir",
            str(c / "rollout"),
            "--workers",
            str(workers),
            "--max-api-inflight",
            str(workers),
            "--max-requests",
            str(requests),
            "--max-repair-turns",
            "0",
            "--timeout-ms",
            str(timeout),
            "--functional-only",
        ],
        cwd=ROOT,
        env={**os.environ, "OPD_CAPTURE_SECOND_PROMPT": "1"},
        check=True,
    )
    out = c / "rollout"
    records = keyed(
        v for fn in ("accepted.jsonl", "failed.jsonl") if (out / fn).exists() for v in rows(out / fn)
    )
    if (out / "failed_traces.jsonl").exists():
        keyed(rows(out / "failed_traces.jsonl"))
    require(
        records.keys() == keyed(rows(c / "queue.jsonl")).keys(), "incomplete collection, resume collect"
    )
    put(
        c / "collected.json",
        {str(f.relative_to(c)): sha(f) for f in [c / "rollout.json", *sorted(out.glob("*.jsonl"))]},
    )
    print("complete", len(records))


def label(c):
    verify(c, "prepared.json")
    verify(c, "collected.json")
    require(
        read(c / "rollout.json")["script"] == sha(ROOT / "pipeline/collect-native-pi-baton.mjs"),
        "collector changed since rollout",
    )
    tasks = keyed(rows(c / "private.jsonl"))
    proc = subprocess.run(
        ["node", "scripts/run-pi-source.mjs", "scripts/opd_replay.mjs", str(c)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    replayed = keyed(json.loads(s) for s in proc.stdout.splitlines())
    require(replayed.keys() <= tasks.keys(), "unknown task")
    labels, stats = [], collections.Counter()
    for tid, task in tasks.items():
        row = replayed.get(tid)
        if not row:
            stats["skipped"] += 1
            continue
        require(row["captured"], "missing post-fold decision prompt for " + tid)
        stats["different_from_reconstruction"] += int(not row["matchesReplay"])
        patch = row["patched"]
        verdict = "no_match"
        if patch is not None and patch != task["broken"]:
            try:
                verdict = check(patch, task["tests"])
            except subprocess.TimeoutExpired:
                verdict = "timeout"
        if verdict == "timeout":
            stats["inconclusive"] += 1
            continue
        sampled = verdict == "pass"
        choice = row["sampled"] if sampled else row["corrected"]
        require(sampled or check(task["reference"], task["tests"]) == "pass", "reference regression")
        require(task["tests"].strip() not in row["prefix"], "hidden tests in input")
        stats["student" if sampled else "correction"] += 1
        labels.append(
            dict(
                id=tid,
                prefix=row["prefix"],
                action=choice,
                origin="student" if sampled else "reference",
                rejected=None if sampled else row["sampled"],
                verdict=verdict,
            )
        )
    require(labels, "no verifiable action")
    put(c / "verified.jsonl", labels, lines=True)
    put(c / "label-stats.json", dict(stats))
    put(
        c / "labeled.json",
        {
            k: sha(c / k)
            for k in ("verified.jsonl", "label-stats.json", "collected.json", "prepared.json")
        },
    )
    print(dict(stats))


def split(vocab, prefix, action):
    # If an RWKV token covers both sides, mask that token in its entirety.
    text = prefix + action
    require("<EOD>" not in text, "embedded EOD")
    full = vocab.encode(text)
    cut = len(prefix)
    ids = vocab.encode(prefix)
    if ids + vocab.encode(action) != full:
        raw, spans = vocab.decode_bytes_with_spans(full)
        require(raw == text.encode(), "tokenizer round trip")
        start = len(prefix.encode())
        for _, end in spans:
            if end >= start:
                try:
                    cut = len(raw[:end].decode())
                    break
                except UnicodeDecodeError:
                    continue
        ids = vocab.encode(text[:cut])
    require(cut < len(text) and ids + vocab.encode(text[cut:]) == full, "token boundary mismatch")
    # The Lightning loader writes label 0 onto the first *following* masked token
    # and maps an isolated "<EOD>" segment to single token id 0.
    suffix = "<EOD>"
    require(full + vocab.encode(suffix) == vocab.encode(text + suffix), "EOS boundary mismatch")
    parts = [
        {"text": text[:cut], "train": False},
        {"text": text[cut:], "train": True, "end_target": 0},
        {"text": suffix, "train": False},
    ]
    return parts, len(full) + 1, len(full) - len(ids) + 1


def valid_edit(a, only_core=False):
    if not isinstance(a, dict) or set(a) != {"path", "edits"}:
        return False
    path = a["path"]
    if not isinstance(path, str) or not path or ".." in Path(path).parts:
        return False
    if only_core and path not in ("core.py", "./core.py", "/workspace/core.py"):
        return False
    return (
        isinstance(a["edits"], list)
        and bool(a["edits"])
        and all(
            isinstance(v, dict)
            and set(v) == {"oldText", "newText"}
            and isinstance(v["oldText"], str)
            and v["oldText"]
            and isinstance(v["newText"], str)
            and v["newText"] != v["oldText"]
            for v in a["edits"]
        )
    )


def handoff_before(segments, index, action):
    """Find a failed student edit of this file, allowing only intervening observations."""

    def path(a):
        return re.sub(r"^(?:/workspace/|\./)", "", a["path"])

    target = path(action)
    if not target or target.startswith("/") or target not in segments[index + 1]["text"]:
        return None
    for j in range(index - 1, max(-1, index - 21), -1):
        s = segments[j]
        if not s.get("actor"):
            if re.search(r"(?:^|\n)User: (?!<tool_response>)", s["text"]):
                break
            continue
        raw = re.findall(r"<tool_call>(.*?)</tool_call>", s["text"], re.S)
        try:
            calls = [json.loads(v) for v in raw]
        except ValueError:
            break
        if (
            not calls
            or len(calls) != s["text"].count("<tool_call>")
            or not all(isinstance(v, dict) for v in calls)
        ):
            break
        if all(v.get("name") in ("read", "grep", "find", "ls") for v in calls):
            continue
        if len(calls) != 1 or s["actor"] != "student" or calls[0].get("name") != "edit":
            break
        old = calls[0].get("arguments")
        reply = segments[j + 1]["text"]
        if not valid_edit(old) or target != path(old) or old["edits"] == action["edits"]:
            break
        if reply.count("<tool_response>") != 1 or not re.match(
            r"User: <tool_response>\s*(?:Could not (?:find|apply)|No edit needed|"
            r"No changes made|Validation failed|Invalid arguments|Found \d+ occurrences)",
            reply,
        ):
            break
        for k in range(index + 2, len(segments)):
            nxt = segments[k]
            if not nxt.get("actor") and re.search(r"(?:^|\n)User: (?!<tool_response>)", nxt["text"]):
                break
            if nxt.get("actor") == "student":
                return dict(failure=j, returned=k, file=target)
        break
    return None


def baton(c, tasks, exclude, receipts=None, handoff_only=False):
    """Extract at most one native edit from a verified multi-turn trajectory."""
    deny = exclusions(exclude)
    pool = keyed(rows(tasks))
    require(pool and not pool.keys() & deny, "overlap with excluded data or empty pool")
    proofs = keyed(rows(receipts)) if receipts else {}
    require(proofs.keys() <= pool.keys(), "foreign receipt")
    review = []
    ready = []
    stats = collections.Counter()
    for tid, row in pool.items():
        segments = row["segments"]
        h = digest(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())
        best = None
        # Keep every state exactly as observed. Never mask out text from the causal prefix.
        for i, s in enumerate(segments[:-1]):
            if not s.get("train") or s.get("actor") not in ("student", "teacher") or s.get("maskReason"):
                continue
            text = s["text"]
            if text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
                continue
            start = text.index("<tool_call>")
            action = text[start:]
            match = re.fullmatch(r"<tool_call>(.*?)</tool_call>\n\n", action, re.DOTALL)
            if not match or not text[:start].endswith("</think>\n"):
                continue
            try:
                obj = json.loads(match[1])
            except ValueError:
                continue
            if not isinstance(obj, dict) or obj.get("name") != "edit":
                continue
            result = segments[i + 1]
            if set(obj) != {"name", "arguments"} or not valid_edit(obj.get("arguments")):
                stats["invalid_edit"] += 1
                continue
            if (
                result.get("train")
                or result.get("actor")
                or not result["text"].startswith("User: <tool_response>\nSuccessfully replaced ")
                or result["text"].count("<tool_response>") != 1
            ):
                stats["unconfirmed_edit"] += 1
                continue
            recovery = any(t.get("maskReason") == "tool_error" for t in segments[max(0, i - 6) : i])
            evidence = None
            if handoff_only:
                if s["actor"] != "teacher" or row.get("outcome") != "takeover_full_pass":
                    continue
                evidence = handoff_before(segments, i, obj["arguments"])
                if not evidence:
                    continue
                recovery = True
            priority = (int(recovery), int(s["actor"] == "teacher"), -i)
            if best is None or priority > best[0]:
                best = (priority, i, action, start, evidence)
        record = dict(id=tid, trajectory_sha256=h)
        if best is None:
            stats["no_edit"] += 1
            review.append(dict(record, status="no_edit"))
            continue
        (recovery, teacher, _), i, action, start, evidence = best
        if evidence:
            record["handoff"] = evidence
        actor = segments[i]["actor"]
        stats["eligible_edit"] += 1
        stats["recovery"] += recovery
        stats["from_teacher"] += teacher
        proof = proofs.get(tid)
        if proof is not None:
            require(proof["trajectory_sha256"] == h and proof["segment"] == i, "stale receipt " + tid)
            require(
                proof.get("prompt")
                and proof["prompt"].endswith("Assistant: <think")
                and digest(proof["prompt"].encode()) == proof.get("prompt_sha256"),
                "missing post-fold prompt or checksum mismatch " + tid,
            )
        passed = (
            proof
            and all(
                proof.get(k) is True
                for k in (
                    "baseline_failed",
                    "reference_passed",
                    "same_state_replay_passed",
                    "independent_tests_passed",
                )
            )
            and re.fullmatch("[0-9a-f]{64}", proof.get("verifier_sha256", ""))
            and re.fullmatch("[0-9a-f]{64}", proof.get("student_sha256", ""))
        )
        review.append(
            dict(
                record,
                segment=i,
                actor=actor,
                recovery=bool(recovery),
                status="verified" if passed else "needs_verification",
            )
        )
        if passed:
            prefix = proof["prompt"] + segments[i]["text"][:start]
            ready.append(
                dict(
                    id=tid, origin=actor, prefix=prefix, action=action, trajectory_sha256=h, proof=proof
                )
            )
    put(c / "review.jsonl", review, lines=True)
    if receipts:
        require(ready, "no validated rows")
        put(c / "verified.jsonl", ready, lines=True)
    print(json.dumps(dict(stats, rows=len(pool), verified=len(ready))))


PROJECT_CHECK = "python3 -B check.py"


def validate_action(row):
    """Leave the original edit-only format strict. Project rows carry a distinct proof."""
    text, prefix = row["action"], row["prefix"]
    require(prefix.endswith("</think>\n"), "invalid decision boundary")
    decision = row.get("decision")
    if decision is not None:
        proof = row.get("proof")
        require(isinstance(proof, dict) and proof.get("decision") == decision, "decision mismatch")
        for key in ("trajectory", "state", "target"):
            require(re.fullmatch("[a-f0-9]{64}", proof.get(key, "")), "missing decision evidence")
        require(proof["target"] == digest(text.encode()), "modified target")
        if decision == "finish":
            require(proof.get("checked") is True and proof.get("complete") is True
                    and prefix.endswith("Both files match.\n</tool_response>\n\nAssistant: <think></think>\n"),
                    "unverified finish")
            require(re.fullmatch(r"[^<>\r\n]{1,180}\n\n", text), "invalid finish")
            return
    call = re.fullmatch(r"<tool_call>(.*?)</tool_call>\n\n", text, re.S)
    require(call, "invalid tool boundary")
    j = json.loads(call.group(1))
    require(isinstance(j, dict) and set(j) == {"name", "arguments"}, "invalid tool call")
    args = j["arguments"]
    if decision == "verify":
        require(proof.get("complete") is True and j["name"] == "bash"
                and args == {"command": PROJECT_CHECK}, "unexpected verification command")
    elif decision == "read":
        path = proof.get("path")
        require(isinstance(path, str) and path and not Path(path).is_absolute()
                and ".." not in Path(path).parts and j["name"] == "read"
                and args == {"path": path}, "invalid recovery read")
    else:
        require(decision in (None, "edit") and j["name"] == "edit"
                and valid_edit(args, only_core="proof" not in row), "invalid edit")
        if decision == "edit":
            require(proof.get("replayed") is True and args["path"] == proof.get("path")
                    and not Path(args["path"]).is_absolute() and args["path"] != "check.py",
                    "unverified edit")


def compile_rows(c, align, vocab_path, context):
    sys.path.insert(0, str(align))
    from opd_align import RWKVWorldVocab

    vocab = RWKVWorldVocab(vocab_path)
    train, meta = [], []
    for tid, row in keyed(rows(c / "verified.jsonl")).items():
        require(row["origin"] in ("reference", "student", "teacher"), "unknown actor")
        require(row.get("rejected") != row["action"], "rejected action cannot be a target")
        text = row["action"]
        validate_action(row)
        segs, n, active = split(vocab, row["prefix"], text)
        require(n <= context + 1, f"overlength {tid}, refusing silent truncation")
        train.append(dict(segments=segs))
        meta.append(dict(id=tid, origin=row["origin"], tokens=n, active=active))
    require(train, "empty training set")
    put(c / "train.jsonl", train, lines=True)
    put(
        c / "train-manifest.json",
        dict(
            source=sha(c / "verified.jsonl"),
            data=sha(c / "train.jsonl"),
            vocab=sha(vocab_path),
            context=context,
            rows=meta,
            active=sum(i["active"] for i in meta),
        ),
    )
    print("verified rows", len(meta), "active", sum(i["active"] for i in meta))


def fit(c, base, engine, align, gpu, context, batch, lr, seed, expected):
    import torch

    def bf16(path):
        w = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        torch.set_num_threads(8)
        require(
            w
            and all(
                t.dtype == torch.bfloat16 and torch.isfinite(torch.linalg.vector_norm(t.float())).item()
                for t in w.values()
            ),
            "invalid BF16 weights",
        )
        return {k: tuple(v.shape) for k, v in w.items()}

    require(sha(c / "verified.jsonl") == expected, "label digest mismatch")
    vocab = engine / "assets/rwkv_vocab_v20230424.txt"
    binary, merger = [engine / "build" / s for s in ("rwkv_nora_tune", "rwkv_peft_weight_merge")]
    compile_rows(c, align, vocab, context)
    meta = read(c / "train-manifest.json")
    steps = math.ceil(len(meta["rows"]) / batch)
    cfg = dict(
        base=str(base),
        base_sha256=sha(base),
        data=meta["data"],
        lr=lr,
        seed=seed,
        batch=batch,
        steps=steps,
        binary=sha(binary),
        merger=sha(merger),
        vocab=meta["vocab"],
        context=context,
    )
    put(c / "fit.json", cfg)
    if (c / "merged.json").exists():
        verify(c, "merged.json")
        print("already merged")
        return
    require(shutil.disk_usage(c).free > base.stat().st_size + 2**31, "insufficient free disk")
    original = bf16(base)
    if not (c / "trained.json").exists():
        usage = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        free, used = map(int, usage.split(","))
        require(free >= 40000 and used <= 10, "GPU busy or insufficient memory, retry the same run")
        attempt = Path(tempfile.mkdtemp(prefix="fit-", dir=c))
        args = [
            binary,
            "--model",
            base,
            "--vocab",
            vocab,
            "--data",
            c / "train.jsonl",
            "--output",
            attempt,
            "--ctx",
            context,
            "--chunk",
            256,
            "--batch-size",
            batch,
            "--micro-bsz",
            1,
            "--rank",
            64,
            "--alpha",
            64,
            "--targets",
            "all",
            "--lr",
            lr,
            "--lr-final",
            lr / 3,
            "--warmup-steps",
            min(2, steps - 1),
            "--nora-fast-bf16",
            "--max-grad-norm",
            1.0,
            "--seed",
            seed,
        ]
        log = attempt / "train.log"
        with log.open("w") as fp:
            subprocess.run(
                list(map(str, args)),
                env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)},
                stdout=fp,
                stderr=subprocess.STDOUT,
                check=True,
            )
        raw = log.read_text()
        require(
            f"complete: steps={steps} skipped_short_samples=0" in raw
            and not re.search(r"loss=[+-]?(nan|inf)", raw, re.I),
            "unexpected training result",
        )
        trained = attempt / "adapter-final.pth"
        put(c / "trained.json", {str(trained.relative_to(c)): sha(trained)})
    verify(c, "trained.json")
    adapter = c / next(iter(read(c / "trained.json")))
    with tempfile.TemporaryDirectory(dir=c) as td:
        out = Path(td) / "candidate.pth"
        with (c / "merge.log").open("w") as fp:
            subprocess.run(
                [
                    merger,
                    "--method",
                    "nora",
                    "--model",
                    base,
                    "--adapter",
                    adapter,
                    "--output",
                    out,
                    "--threads",
                    "16",
                ],
                stdout=fp,
                stderr=subprocess.STDOUT,
                check=True,
            )
        require(bf16(out) == original, "unexpected output layout")
        key = sha(out)
        require(key != cfg["base_sha256"], "no weight change")
        target = c / "candidate-bf16.pth"
        if target.exists():
            require(sha(target) == key, "destination already contains a different checkpoint")
        else:
            os.link(out, target)
    put(
        c / "merged.json",
        {target.name: key, "fit.json": sha(c / "fit.json"), "trained.json": sha(c / "trained.json")},
    )
    print("candidate", target, key, flush=True)


def paired(a, b):
    require(a.keys() == b.keys() and a, "unpaired tasks")
    d = [a[k] - b[k] for k in sorted(a)]
    n = len(d)
    rng = random.Random(13)
    dist = sorted(sum(rng.choices(d, k=n)) for _ in range(10000))
    return dict(
        delta=round(sum(d), 4),
        win=sum(x > 0 for x in d),
        tie=d.count(0),
        loss=sum(x < 0 for x in d),
        task_bootstrap95=[round(dist[249], 4), round(dist[9749], 4)],
    )


def audit_trial(d, model, settings):
    record = read(d / "result.json")
    require(record.get("finished_at"), f"unfinished trial {d.name}")
    tid = Path(record["task_id"]["path"]).name
    exc = (record.get("exception_info") or {}).get("exception_type")
    require(exc in (None, "AgentTimeoutError"), f"{tid} infrastructure or verifier exception {exc}")
    source = read(d / "agent/provenance.json")
    for key, expected in dict(model=model, tools=TOOLS, max_steps=30, sampling=settings).items():
        require(source.get(key) == expected, f"{tid} {key} mismatch")
    reward = 0 if exc else record["verifier_result"]["rewards"]["reward"]
    require(math.isfinite(reward) and 0 <= reward <= 1, "invalid reward")
    return tid, reward * 10, exc, source["toolchain_sha256"], record["task_checksum"]


def job_concurrency(job, spec):
    # Harbor omits defaults from config.json. lock.json records the resolved value.
    configured = spec.get("n_concurrent_trials")
    lock = job / "lock.json"
    actual = read(lock).get("n_concurrent_trials", configured) if lock.is_file() else configured
    require(
        isinstance(actual, int) and actual > 0 and configured in (None, actual),
        f"missing or inconsistent Harbor concurrency in {job}",
    )
    return actual


def summarize(c, harbor, models, reference):
    expected = set((c / "panel.ids").read_text().split())
    require(expected and reference in models and len(models) >= 2, "invalid evaluation panel")
    arms, tools, protocols, checksums = {}, set(), set(), {}
    for name, model in models.items():
        config = read(c / (name + ".harbor.json"))
        job = harbor / config["jobs_dir"] / config["job_name"]
        result = read(job / "result.json")
        require(
            result.get("finished_at") and result["n_total_trials"] == len(expected),
            f"incomplete job {name}",
        )
        spec = read(job / "config.json")
        kwargs = spec["agents"][0]["kwargs"]
        concurrency = job_concurrency(job, spec)
        require(
            concurrency == config["n_concurrent_trials"]
            and kwargs == config["agents"][0]["kwargs"],
            f"job differs from locked plan {name}",
        )
        sampling = kwargs.get("sampling") or {}
        protocols.add(
            (concurrency, json.dumps(sampling, sort_keys=True), kwargs["pi_label"])
        )
        scores, timeouts = {}, []
        for file in sorted(job.glob("*/result.json")):
            tid, value, exc, tool, h = audit_trial(file.parent, model, sampling)
            require(
                tid in expected and tid not in scores and tool and h and checksums.setdefault(tid, h) == h,
                "duplicate, foreign or modified task " + tid,
            )
            tools.add(tool)
            scores[tid] = value
            if exc:
                timeouts.append(tid)
        require(expected == scores.keys(), f"incomplete tasks {name}")
        arms[name] = dict(
            model=model,
            points=round(sum(scores.values()), 4),
            perfect=sum(v == 10 for v in scores.values()),
            timeouts=timeouts,
            scores=scores,
        )
    require(len(tools) == len(protocols) == 1, "mixed tools, sampling or concurrency")
    pairs = {
        k: paired(v["scores"], arms[reference]["scores"]) for k, v in arms.items() if k != reference
    }
    report = dict(
        toolchain_hash=tools.pop(),
        protocol=protocols.pop(),
        n=len(expected),
        panel_sha256=sha(c / "panel.ids"),
        reference=reference,
        arms=arms,
        paired=pairs,
        auto_promote=False,
    )
    put(c / "evaluation.json", report, replace=True)
    print(json.dumps({k: [v["points"], v["perfect"], len(v["timeouts"])] for k, v in arms.items()}))
    print(json.dumps(pairs))


def check_harbor_layout(task):
    """Keep Pi's host-side follow-ups and web fixtures out of the agent workdir."""
    env = task / "environment"
    if any((env / name).is_file() for name in ("Dockerfile", "docker-compose.yaml")):
        return
    fixtures = [name for name in ("turns.json", "web.json") if (env / name).is_file()]
    if not fixtures:
        return
    with (task / "task.toml").open("rb") as file:
        image = tomllib.load(file).get("environment", {}).get("docker_image")
    # Harbor copies the entire environment/ for image-only tasks. Pi then
    # sees a nonempty /app and skips its usual workspace/ initialization.
    require(
        not image,
        f"{task.name}: Harbor would copy {', '.join(fixtures)} into the agent workdir. "
        "Restore the Pi task's environment/Dockerfile or environment/docker-compose.yaml.",
    )


def evaluate(c, harbor, settings, run):
    from concurrent.futures import ThreadPoolExecutor

    plan = read(settings)
    root = harbor / plan["dataset"]
    stage = harbor / "runs" / ("_stage_" + c.name)
    ids = (c / "panel.ids").read_text().split()
    require(len(ids) == len(set(ids)) and ids, "duplicate or empty evaluation panel")
    stage.mkdir(parents=True, exist_ok=True)
    for k in ids:
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", k) and (root / k / "task.toml").is_file(), k)
        check_harbor_layout(root / k)
        link = stage / k
        if link.is_symlink() and not link.exists():
            link.unlink()
        if not link.exists():
            link.symlink_to((root / k).resolve(), target_is_directory=True)
        require(link.resolve() == (root / k).resolve(), "stale staged task " + k)
    require(set(ids) == {p.name for p in stage.iterdir()}, "unexpected staged tasks")
    put(c / "panel-lock.json", dict(plan=plan, ids=sha(c / "panel.ids")))
    model_ids = {a: info["model"] for a, info in plan["arms"].items()}
    cfgs = {}
    for name, info in plan["arms"].items():
        require(re.fullmatch("[a-zA-Z0-9_-]+", name), "invalid arm")
        kwargs = dict(
            rwkv_url=info["host"],
            container_url=info["container"],
            pi_label=plan["pi_label"],
            tools=TOOLS,
            max_steps=30,
        )
        if plan.get("sampling") is not None:
            kwargs["sampling"] = plan["sampling"]
        cfg = dict(
            job_name="eval-" + name,
            jobs_dir="runs/" + c.name + "-" + name,
            n_concurrent_trials=plan["concurrency"],
            environment=dict(
                type="docker",
                mounts=[
                    dict(type="bind", source=plan["pi_mount"], target="/opt/rae-pi", read_only=True)
                ],
            ),
            agents=[dict(name="backends.pi.harbor_agent:PiRwkv", kwargs=kwargs)],
            datasets=[dict(path=str(stage.relative_to(harbor)))],
        )
        path = c / (name + ".harbor.json")
        if path.exists():
            require(read(path) == cfg, "different configuration " + name)
        else:
            put(path, cfg)
        cfgs[name] = cfg

    def start(name):
        cfg = cfgs[name]
        job = harbor / cfg["jobs_dir"] / cfg["job_name"]
        if (job / "result.json").exists() and read(job / "result.json").get("finished_at"):
            return
        info = plan["arms"][name]
        endpoint = info["host"].rstrip("/") + "/v1/models"
        require(
            json.load(urlopen(endpoint, timeout=10))["data"][0]["id"] == model_ids[name],
            "wrong served model",
        )
        cmd = (
            ["harbor", "jobs", "resume", "--job-path", str(job)]
            if (job / "config.json").exists()
            else ["harbor", "run", "-c", str(c / (name + ".harbor.json"))]
        )
        with (c / (name + ".harbor.log")).open("a") as fp:
            subprocess.run(
                cmd,
                cwd=harbor,
                env={
                    **os.environ,
                    "PYTHONPATH": str(harbor) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                },
                stdout=fp,
                stderr=subprocess.STDOUT,
                check=True,
            )

    if run:
        with ThreadPoolExecutor(max_workers=len(cfgs)) as pool:
            list(pool.map(start, cfgs))
    summarize(c, harbor, model_ids, plan["reference"])


def clip_report(records):
    """Counterfactual only. Advantages are frozen at the start of the replay."""
    require(records, "no policy tokens")
    out = dict(tokens=len(records), positive=sum(adv > 0 for _, adv, _ in records))
    for eps in (0.1, 0.2, 0.3):
        lo, hi = math.log1p(-eps), math.log1p(eps)
        active, outside, mass, cut = 0, 0, 0.0, 0.0
        for diff, adv, scale in records:
            require(all(map(math.isfinite, (diff, adv, scale))), "nonfinite logprob")
            outside += not lo <= diff <= hi
            # The min in the clipped surrogate removes only gains in the direction of A.
            clipped = (diff > hi and adv > 0) or (diff < lo and adv < 0)
            active += clipped
            mass += abs(scale)
            if clipped:
                cut += abs(scale)
        out[str(eps)] = dict(
            outside=outside,
            active=active,
            fraction=active / len(records),
            frozen_scale_fraction=cut / mass if mass else None,
        )
    return out


def drift(c):
    import struct

    rec = struct.Struct("<ifff")
    files = [(c / a / "drift.bin").read_bytes() for a in ("frozen", "moving")]
    require(len(files[0]) == len(files[1]) and files[0], "unpaired drift files")
    records = []
    ce = 0
    for a, b in zip(*(rec.iter_unpack(f) for f in files)):
        require(a[0] == b[0], "misaligned target")
        if a[0] > 0:
            records.append((b[1] - a[1], a[2], a[3]))
        elif a[0] < 0:
            ce += 1
    require(ce + len(records) > 0, "empty loss")
    q = max(1, len(records) // 4) if records else 0
    data = dict(
        ce=ce,
        all=clip_report(records) if records else None,
        first=clip_report(records[:q]) if records else None,
        last=clip_report(records[-q:]) if records else None,
        interpretation="Offline teacher forcing against a frozen snapshot. Not rollout ratios or a PPO gain.",
    )
    put(c / "drift.json", data, replace=True)
    print(json.dumps(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    sub = parser.add_subparsers(dest="stage", required=True)
    for cmd in (
        "prepare",
        "collect",
        "label",
        "transfer",
        "fit",
        "evaluate",
        "report",
        "drift",
        "run",
        "baton",
    ):
        p = sub.add_parser(cmd)
        if cmd == "baton":
            p.add_argument("--receipts", type=Path)
            p.add_argument("--handoff-only", action="store_true",
                           help="require a same-file teacher correction and student return before the next user")
        if cmd in ("prepare", "run", "baton"):
            p.add_argument("--tasks", type=Path, required=True)
            p.add_argument("--exclude", type=Path, action="append", required=True)
        if cmd in ("collect", "run"):
            p.add_argument("--profile", type=Path, required=True)
            p.add_argument("--workers", type=int, default=8)
            p.add_argument("--requests", type=int, default=7)
            p.add_argument("--timeout-ms", type=int, default=210000)
        if cmd == "transfer":
            for k in ("source", "tuned", "target"):
                p.add_argument("--" + k, type=Path, required=True)
        if cmd == "fit":
            for k in ("base", "engine", "align"):
                p.add_argument("--" + k, type=Path, required=True)
            p.add_argument(
                "--expected", required=True, help="SHA256 of the locally verified action file"
            )
            p.add_argument("--gpu", type=int, required=True)
            p.add_argument("--context", type=int, default=8192)
            p.add_argument("--batch", type=int, default=4)
            p.add_argument("--lr", type=float, default=3e-6)
            p.add_argument("--seed", type=int, default=42)
        if cmd in ("evaluate", "report"):
            p.add_argument("--harbor", type=Path, required=True)
            p.add_argument("--plan", type=Path, required=True)
    a = parser.parse_args()
    c = a.run.absolute()
    c.mkdir(exist_ok=True, parents=True)
    with (c / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.stage == "baton":
            baton(c, a.tasks, a.exclude, a.receipts, a.handoff_only)
        if a.stage in ("prepare", "run"):
            prepare(c, a.tasks, a.exclude)
        if a.stage in ("collect", "run"):
            if not (c / "collected.json").exists():
                collect(c, a.profile.absolute(), a.workers, a.requests, a.timeout_ms)
            else:
                captured = read(c / "rollout.json")
                require(
                    captured["profile"] == sha(a.profile)
                    and captured.get("workers", a.workers) == a.workers
                    and captured["requests"] == a.requests
                    and captured["timeout"] == a.timeout_ms,
                    "rollout settings changed",
                )
                if "effective" in captured:
                    require(
                        captured["effective"] == profile_history(a.profile.absolute()),
                        "effective history changed",
                    )
                verify(c, "collected.json")
        if a.stage in ("label", "run"):
            label(c)
            print("verified.jsonl", sha(c / "verified.jsonl"))
        if a.stage == "fit":
            require(a.context > 0 and a.batch > 0 and 0 < a.lr < 1, "invalid training parameters")
            fit(
                c,
                a.base.absolute(),
                a.engine.absolute(),
                a.align.absolute(),
                a.gpu,
                a.context,
                a.batch,
                a.lr,
                a.seed,
                a.expected,
            )
        if a.stage == "transfer":
            transfer(c, a.source, a.tuned, a.target)
        if a.stage in ("evaluate", "report"):
            evaluate(c, a.harbor.absolute(), a.plan, a.stage == "evaluate")
        if a.stage == "drift":
            drift(c)


def transfer(c, source, tuned, target):
    """Same-lineage candidate only. Verify projection layout and keep all other tensors fixed."""
    import torch

    torch.set_num_threads(16)
    put(
        c / "parents.json",
        {
            key: dict(path=str(p.absolute()), sha256=sha(p))
            for key, p in [("old_base", source), ("old_tuned", tuned), ("new_base", target)]
        },
    )
    if (c / "transfer.json").exists():
        verify(c, "transfer.json")
        return
    a, s, b = [
        torch.load(p, weights_only=True, map_location="cpu", mmap=True) for p in (source, tuned, target)
    ]
    slots = {
        f"blocks.{i}.{block}.{which}.weight"
        for i in range(32)
        for block, paths in [
            ("att", ("key", "value", "output", "receptance")),
            ("ffn", ("key", "value")),
        ]
        for which in paths
    }
    require(a.keys() == b.keys() == s.keys() and slots.issubset(a), "incompatible G1M 7.2B layout")
    out = {}
    changed = 0
    for k, y in b.items():
        x, t = a[k], s[k]
        require(x.shape == y.shape == t.shape and x.dtype == y.dtype == t.dtype == torch.bfloat16, k)
        if k not in slots:
            require(torch.equal(x, t) and torch.equal(x, y), "non-projection change " + k)
            z = y.clone()
        else:
            z = (y.float() + (t.float() - x.float())).bfloat16()
            changed += int(not torch.equal(y, z))
        require(torch.isfinite(torch.linalg.vector_norm(z.float())).item(), "nonfinite " + k)
        out[k] = z
    require(changed, "empty delta")
    dest = c / "transfer-bf16.pth"
    with tempfile.NamedTemporaryFile(dir=c, suffix=".pth") as tmp:
        torch.save(out, tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
        if dest.exists():
            require(sha(dest) == sha(Path(tmp.name)), "different existing transfer")
        else:
            os.link(tmp.name, dest)
    put(c / "transfer.json", {dest.name: sha(dest), "parents.json": sha(c / "parents.json")})
    print("transfer", dest, "changed", changed)


if __name__ == "__main__":
    main()
