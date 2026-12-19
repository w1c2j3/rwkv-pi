"""Build matched CE, selective OPD and teacher-action ablation packs from verified Pi decisions."""

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

from opd_cycle import digest, keyed, put, require, rows, sha, valid_edit
from opd_decisions import plain_path, replay_edits


def teacher_tokens(score, task, raw):
    """An exact byte interval is eligible only if it represents one teacher token."""
    require(
        score["id"] == task and score["source"] == digest(raw), "score source mismatch"
    )
    offset = score["offset"]
    ranges = score["ranges"]
    skip = set(score["skip"])
    require(
        type(offset) is int and 0 <= offset < len(raw) and ranges,
        "invalid score window",
    )
    require(len(skip) == len(score["skip"]), "duplicate merged span index")
    require(skip <= set(range(len(ranges))), "invalid merged span index")
    require(
        score["combined"] == len(ranges) and score["raw"] >= len(ranges) + len(skip),
        "inconsistent span counts",
    )
    require(bool(skip) == (score["raw"] > len(ranges)), "unmarked merged tokens")
    cursor = 0
    result = {}
    for i, ((lo, hi), lp) in enumerate(zip(ranges, score["logp"], strict=True)):
        require(
            type(lo) is int and type(hi) is int and lo == cursor and lo < hi,
            "noncontiguous teacher spans",
        )
        require(math.isfinite(lp) and lp <= 1e-6, "invalid teacher logp")
        if i not in skip:
            result[lo + offset, hi + offset] = lp
        cursor = hi
    require(offset + cursor == len(raw), "incomplete teacher window")
    return result


def action_calls(piece):
    """A parallel Pi turn has one LF between calls and one EOS after the batch."""
    require(piece.endswith("</tool_call>\n\n"), "incomplete action")
    calls = []
    for line in piece[:-2].split("\n"):
        tag = re.fullmatch(r"<tool_call>(.*?)</tool_call>", line)
        require(tag, "invalid action span")
        calls.append(json.loads(tag[1]))
    return calls


def validate_label(piece, kind, actor, eos, *, decision=False):
    reference = decision and actor == "reference"
    require(
        (actor in ("student", "teacher") or reference) and eos is (kind != "think"),
        "invalid actor or EOS",
    )
    if kind in ("think", "finish"):
        require(
            (actor == "student" or (reference and kind == "finish"))
            and not re.search(r"</?(tool_call|tool_response|think)>", piece),
            "invalid student text",
        )
        return
    calls = action_calls(piece)
    if len(calls) > 1:
        require(decision and kind in ("read", "edit"), "unexpected parallel actions")
    for call in calls:
        validate_action(call, kind, actor, decision)


def validate_action(call, kind, actor, decision):
    require(kind in ("edit", "read", "bash", "grep"), "unknown action")
    require(
        set(call) == {"name", "arguments"} and call["name"] == kind, "action mismatch"
    )
    args = call["arguments"]
    require(isinstance(args, dict), "invalid tool arguments")
    if kind == "edit":
        require(valid_edit(args), "invalid native edit")
    if kind == "grep":
        require(
            decision
            and isinstance(args.get("pattern"), str)
            and args["pattern"]
            and isinstance(args.get("path", "."), str)
            and args.keys() <= {"pattern", "path"},
            "invalid search",
        )
    if kind == "read":
        require(
            isinstance(args.get("path"), str)
            and args["path"]
            and args.keys() <= {"path", "offset", "limit"},
            "invalid native read",
        )
    if kind == "bash":
        require(
            (actor == "student" or (decision and actor == "reference"))
            and isinstance(args.get("command"), str)
            and args["command"]
            and args.keys() <= {"command", "timeout"},
            "invalid student check",
        )


def compile_one(row, score, vocab, context, *, action_rkl=False, finish_prefix=False):
    text = row["text"]
    require("<EOD>" not in text, "embedded EOD")
    teacher = teacher_tokens(score, row["id"], text.encode())
    # Lightning maps an isolated <EOD> to id 0 and processes len(ids) - 1 inputs.
    # The text-only World trie may otherwise count the marker as four input tokens.
    tokens = vocab.encode(text)
    raw, offsets = vocab.decode_bytes_with_spans(tokens)
    require(
        raw == text.encode() and len(tokens) <= context,
        "token roundtrip or context failure",
    )
    labels = [None] * (len(tokens) + 1)
    ends = set()
    counts = collections.Counter(tokens=len(tokens))
    decision = row["mode"] == "decision"
    if decision:
        spans = row["spans"]
        require(
            len(spans) in (1, 2)
            and (len(spans) == 1 or spans[0][2:4] == ["think", "student"])
            and spans[-1][2] in ("edit", "read", "bash", "grep", "finish")
            and spans[-1][1] == len(text)
            and spans[-1][3] in ("student", "reference")
            and (len(spans) == 1 or spans[-1][3] == "student"),
            "expected one local decision",
        )
    previous = 0
    for left, right, kind, actor, eos in row["spans"]:
        require(
            previous <= left < right <= len(text), "overlapping or invalid supervision"
        )
        previous = right
        validate_label(text[left:right], kind, actor, eos, decision=decision)
        lo, hi = len(text[:left].encode()), len(text[:right].encode())
        # A reference handoff supplies an empty thought. Optionally teach the
        # choice immediately after the real prompt as CE, keeping its EOS intact.
        if finish_prefix and decision and (kind, actor) == ("finish", "reference"):
            suffix = "></think>\n"
            require(text[:left].endswith("Assistant: <think" + suffix), "invalid handoff prefix")
            start = lo - len(suffix)
            require(digest(raw[:start]) == row.get("prefix"), "handoff prompt mismatch")
            require(start in {a for a, _ in offsets}, "handoff splits a prompt token")
            counts["finish_prefix"] += sum(start <= a < lo for a, _ in offsets)
            lo = start
        # Experimental arm. Never touch JSON syntax, keys, escaped strings or
        # reference corrections, even if teacher and student bytes line up.
        values = []
        if action_rkl and decision and actor == "student" and kind in ("read", "edit"):
            values = [
                (lo + m.start(1), lo + m.end(1))
                for m in re.finditer(
                    rb'(?<!\\)"(?:path|oldText|newText)"\s*:\s*"([^"\\]+)"', raw[lo:hi]
                )
            ]
        # A token crossing a mask edge stays in context, even if it contains visible punctuation.
        # Token 0 has no predecessor in causal LM loss and cannot be predicted; also trim
        # partial-UTF-8 continuation boundaries so every resulting segment is valid UTF-8.
        indices = [i for i, (a, b) in enumerate(offsets) if i > 0 and lo <= a < b <= hi]
        while indices and 0x80 <= raw[offsets[indices[0]][0]] < 0xC0:
            indices.pop(0)
        while indices and offsets[indices[-1]][1] < len(raw) and 0x80 <= raw[offsets[indices[-1]][1]] < 0xC0:
            indices.pop()
        require(indices or kind == "think", "empty action")
        for i in indices:
            interval = offsets[i]
            lp = None
            a, b = interval
            payload = any(start <= a < b <= end for start, end in values)
            if (
                actor == "student"
                and (kind in ("think", "finish") or payload)
                and indices[0] < i < indices[-1]
                and interval in teacher
            ):
                try:
                    piece = raw[a:b].decode()
                except UnicodeDecodeError:
                    piece = ""
                if (
                    re.search(r"\w", piece)
                    and not re.search(r"[<>/\r\n]", piece)
                    and (not payload or re.fullmatch(r"\w+", piece))
                    and vocab.encode(piece) == [tokens[i]]
                ):
                    lp = teacher[interval]
                    counts["floor"] += int(lp < -2.5)
                    lp = min(0.0, lp)
                    counts["rkl"] += 1
                    if payload:
                        counts["action_rkl"] += 1
            labels[i] = (kind, actor, lp)
            counts[kind] += 1
            counts["active"] += 1
            if actor != "student":
                counts[actor + "_targets"] += 1
        if eos:
            last = indices[-1]
            require(offsets[last][1] == hi, "split EOS boundary")
            ends.add(last)
            counts["active"] += 1
            counts["eos"] += 1
            if actor != "student":
                counts[actor + "_targets"] += 1
    if not decision:
        validate_handback(row, counts)
    require(all(labels[i + 1] is None for i in ends), "EOS overlaps a trained token")
    return segment_packs(tokens, labels, ends, raw, offsets, vocab), counts


def validate_handback(row, counts):
    require(counts["edit"] and counts["bash"], "missing edit or student check")
    actions = [
        (kind, actor)
        for _, _, kind, actor, _ in row["spans"]
        if kind in ("edit", "bash")
    ]
    require(row["mode"] in ("collect", "branch"), "unknown control path")
    edit_actor = "teacher" if row["mode"] == "branch" else "student"
    require(
        actions == [("edit", edit_actor), ("bash", "student")],
        "action order or actor mismatch",
    )
    require(
        edit_actor == "teacher" or not counts["teacher_targets"],
        "teacher in student trajectory",
    )


def segment_packs(tokens, labels, ends, raw, offsets, vocab):
    packs = {k: {"segments": []} for k in ("ce", "opd", "masked")}
    i = 0
    while i < len(tokens):
        label = labels[i]
        lp = label[2] if label else None
        j = i + 1
        # Keep even adjacent equal teacher scores as separate single-token segments.
        if lp is None:
            while j < len(tokens) and labels[j] == label and j - 1 not in ends:
                j += 1
        chunk = raw[offsets[i][0] : offsets[j - 1][1]].decode()
        require(vocab.encode(chunk) == tokens[i:j], "retokenization at mask boundary")
        seg = dict(text=chunk, train=label is not None)
        if j - 1 in ends:
            seg["end_target"] = 0
        packs["ce"]["segments"].append(seg)
        scored = seg if lp is None else dict(seg, teacher_logp=lp)
        packs["opd"]["segments"].append(scored)
        ablated = (
            dict(text=chunk, train=False) if label and label[1] != "student" else scored
        )
        packs["masked"]["segments"].append(ablated)
        i = j
    for pack in packs.values():
        pack["segments"].append(dict(text="<EOD>", train=False))
    return packs


def verify_edits(decisions, snapshots):
    """Bind each supervised edit to the exact file seen before that action."""
    require(decisions.keys() == snapshots.keys(), "unpaired edit snapshots")
    patches = []
    for task, row in decisions.items():
        calls = [
            call
            for lo, hi, kind, *_ in row["spans"]
            if kind == "edit"
            for call in action_calls(row["text"][lo:hi])
        ]
        if row.get("mode") == "decision":
            changes = snapshots[task].get("changes")
            require(
                isinstance(changes, list) and len(calls) == len(changes),
                f"{task} incomplete replay",
            )
        else:
            require(len(calls) == 1, f"{task} expected one supervised edit")
            changes = [snapshots[task]]
        seen = set()
        for i, (call, change) in enumerate(zip(calls, changes, strict=True)):
            before, after = change["before"], change["after"]
            require(
                isinstance(before, str) and isinstance(after, str) and before != after,
                f"{task} invalid edit snapshots",
            )
            args = call["arguments"]
            path = plain_path(args.get("path"))
            require(
                call["name"] == "edit"
                and valid_edit(args)
                and path
                and path == plain_path(change["path"])
                and path not in seen
                and str(Path(path)) == path
                and not Path(path).is_absolute(),
                f"{task} edit path or schema mismatch",
            )
            seen.add(path)
            require(
                all(e["oldText"] in before for e in args["edits"]),
                f"{task} stale oldText",
            )
            key = f"{task}:{i}" if len(calls) > 1 else task
            patches.append(
                dict(id=key, path=path, edits=args["edits"], before=before, after=after)
            )
    failed = {p["id"] for p in patches} - replay_edits(patches)
    require(not failed, f"native edit replay failed for {sorted(failed)}")


def build(
    source, scores, output, vocab_path, context, align, snapshots=None, action_rkl=False,
    finish_prefix=False,
):
    sys.path.insert(0, str(align))
    from opd_align import RWKVWorldVocab

    vocab = RWKVWorldVocab(vocab_path)
    output.mkdir(parents=True, exist_ok=True)
    decisions = keyed(rows(source))
    require(decisions, "empty decisions")
    if any(row["mode"] == "decision" for row in decisions.values()):
        require(snapshots is not None, "decision batches require replay snapshots")
    if snapshots is not None:
        verify_edits(decisions, keyed(rows(snapshots)))
    totals = collections.Counter()
    packs = collections.defaultdict(list)
    hashes = {}
    for task, row in decisions.items():
        blob = (scores / (task + ".json")).read_bytes()
        hashes[task] = digest(blob)
        try:
            data, counts = compile_one(
                row, json.loads(blob), vocab, context, action_rkl=action_rkl,
                finish_prefix=finish_prefix,
            )
        except ValueError as exc:
            raise ValueError(f"{task} {exc}") from exc
        totals.update(counts)
        for arm, packed in data.items():
            packs[arm].append(packed)
    require(
        totals["rkl"] and (totals["teacher_targets"] or totals["reference_targets"]),
        "empty OPD or correction contrast",
    )
    digests = {}
    for name, data in packs.items():
        path = output / (name + ".jsonl")
        put(path, data, lines=True)
        digests[name] = sha(path)
    report = dict(
        source=sha(source),
        vocab=sha(vocab_path),
        scores=hashes,
        digests=digests,
        context=context,
        rows=len(decisions),
        totals=dict(totals),
    )
    if snapshots is not None:
        report["edit_snapshots"] = sha(snapshots)
    if action_rkl:
        require(totals["action_rkl"], "no eligible action tokens")
        report["action_rkl"] = True
    if finish_prefix:
        require(totals["finish_prefix"], "no verified handoff prefixes")
        report["finish_prefix"] = True
    put(output / "paired.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("decisions", "scores", "output", "align", "vocab"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument(
        "--finish-prefix", action="store_true",
        help="Train the empty thought closing tokens on verified reference finishes",
    )
    parser.add_argument(
        "--action-rkl",
        action="store_true",
        help="Ablate aligned student read/edit value tokens on verified local decisions",
    )
    parser.add_argument(
        "--edit-snapshots",
        type=Path,
        help="Replay against per-task before and after files (JSONL)",
    )
    args = parser.parse_args()
    result = build(
        args.decisions,
        args.scores,
        args.output,
        args.vocab,
        args.context,
        args.align,
        args.edit_snapshots,
        args.action_rkl,
        args.finish_prefix,
    )
    print(json.dumps(result["totals"], sort_keys=True))
