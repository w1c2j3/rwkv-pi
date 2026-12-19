import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import opd_cycle as cycle
import opd_decisions as dec
import opd_paired as paired
import opd_policy as policy


class CycleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exclude = self.root / "exclude"
        self.exclude.write_text("held-out\n")

    def test_ppo_is_one_sided(self):
        data = [(math.log(r), a, 1) for r in (0.7, 1.3) for a in (-1, 1)]
        result = cycle.clip_report(data)["0.2"]
        self.assertEqual((result["outside"], result["active"]), (4, 2))
        self.assertEqual(result["frozen_scale_fraction"], 0.5)
        with self.assertRaises(ValueError):
            cycle.clip_report([(math.nan, 0, 1)])

    def test_paired_scores_keep_ties_and_check_keys(self):
        result = cycle.paired(dict(x=10, y=3, z=0), dict(y=3, x=0, z=7))
        self.assertEqual(
            [result[k] for k in ("win", "loss", "tie", "delta")], [1, 1, 1, 3]
        )
        with self.assertRaises(ValueError):
            cycle.paired({"x": 0}, {"y": 0})

    def test_prepare_rejects_excluded_or_green_baseline(self):
        tasks = self.root / "data"
        task = dict(
            id="held-out",
            prompt="Repair the function",
            broken="a=0",
            reference="a=1",
            tests="assert a",
        )
        cycle.put(tasks, [task], lines=True)
        with self.assertRaisesRegex(ValueError, "contaminated"):
            cycle.prepare(self.root, tasks, [self.exclude])
        self.exclude.write_text("another")
        with (
            patch.object(cycle, "check", return_value="pass"),
            self.assertRaisesRegex(ValueError, "baseline"),
        ):
            cycle.prepare(self.root, tasks, [self.exclude])

    def test_check_requires_complete_assertions(self):
        with self.assertRaisesRegex(ValueError, "assertion"):
            cycle.check("a=1", "from core import a")
        with patch(
            "subprocess.run",
            return_value=type("Result", (), {"returncode": 0, "stdout": b""})(),
        ):
            self.assertEqual(cycle.check("a=1", "assert True"), "error")

    def test_native_edit_only(self):
        a = dict(path="core.py", edits=[dict(oldText="x", newText="y")])
        self.assertTrue(cycle.valid_edit(a, True))
        for change in [
            dict(path="../core.py"),
            dict(start_line=1),
            dict(edits=[]),
            dict(edits=[dict(oldText="x", newText="x")]),
        ]:
            self.assertFalse(cycle.valid_edit(a | change, True))

    def test_mixed_prefix_token_never_trained(self):
        class Vocab:
            def encode(self, text):
                return list(text.replace("ab", "X"))

            def decode_bytes_with_spans(self, ids):
                return b"abc", [(0, 2), (2, 3)]

        parts, total, active = cycle.split(Vocab(), "a", "bc")
        self.assertEqual([r["text"] for r in parts], ["ab", "c", "<EOD>"])
        self.assertEqual([r["train"] for r in parts], [False, True, False])
        self.assertEqual((total, active, parts[1]["end_target"]), (3, 2, 0))
        with self.assertRaisesRegex(ValueError, "embedded EOD"):
            cycle.split(Vocab(), "a<EOD>", "bc")

    def test_drift_handles_small_record_counts(self):
        import struct

        for name in ("frozen", "moving"):
            (self.root / name).mkdir()
        # 2 policy records (< 4): must not slice records[:0] or records[-0:]
        packed = b"".join(struct.Struct("<ifff").pack(1, -1.0, 1.0, 1.0) for _ in range(2))
        (self.root / "frozen" / "drift.bin").write_bytes(packed)
        (self.root / "moving" / "drift.bin").write_bytes(packed)
        cycle.drift(self.root)
        report = cycle.read(self.root / "drift.json")
        self.assertEqual(report["all"]["tokens"], 2)
        self.assertEqual(report["first"]["tokens"], 1)
        self.assertEqual(report["last"]["tokens"], 1)

    def test_tool_receipt_is_required_and_bound_to_one_trajectory(self):
        tasks = self.root / "data"
        edit = dict(
            name="edit",
            arguments=dict(path="source.py", edits=[dict(oldText="3", newText="4")]),
        )
        row = dict(
            id="task",
            segments=[
                dict(
                    text=">check</think>\n<tool_call>"
                    + json.dumps(edit)
                    + "</tool_call>\n\n",
                    train=True,
                    actor="student",
                ),
                dict(
                    text="User: <tool_response>\nSuccessfully replaced 3\n</tool_response>\n\n",
                    train=False,
                ),
            ],
        )
        cycle.put(tasks, [row], lines=True)
        cycle.baton(self.root, tasks, [self.exclude])
        self.assertFalse((self.root / "verified.jsonl").exists())
        info = cycle.rows(self.root / "review.jsonl")[0]
        receipt = self.root / "receipt"
        prompt = "User: fix it\n\nAssistant: <think"
        proof = dict(
            id="task",
            trajectory_sha256=info["trajectory_sha256"],
            segment=0,
            baseline_failed=True,
            reference_passed=True,
            same_state_replay_passed=True,
            independent_tests_passed=True,
            verifier_sha256="b" * 64,
            student_sha256="a" * 64,
            prompt=prompt,
            prompt_sha256=cycle.digest(prompt.encode()),
        )
        cycle.put(receipt, [proof], lines=True)
        target = self.root / "with-proof"
        target.mkdir()
        cycle.baton(target, tasks, [self.exclude], receipt)
        result = cycle.rows(target / "verified.jsonl")[0]
        self.assertEqual(result["prefix"], prompt + ">check</think>\n")
        row["segments"][0]["text"] = ">changed" + row["segments"][0]["text"][1:]
        cycle.put(tasks, [row], lines=True, replace=True)
        with self.assertRaisesRegex(ValueError, "stale"):
            cycle.baton(target, tasks, [self.exclude], receipt)

    def test_handback_needs_same_file_and_user_turn(self):
        def edit(old):
            return dict(path="core.py", edits=[dict(oldText=old, newText="ok")])

        steps = [
            dict(actor="student", text=dec.tool_action("edit", **edit("wrong"))),
            dict(text="User: <tool_response>\nCould not find the edit in core.py."),
            dict(actor="teacher", text=dec.tool_action("read", path="core.py")),
            dict(text="User: <tool_response>\nold"),
            dict(actor="teacher", text=dec.tool_action("edit", **edit("old"))),
            dict(
                text="User: <tool_response>\nSuccessfully replaced 1 block(s) in core.py."
            ),
            dict(actor="student", text="checking"),
        ]
        self.assertEqual(
            cycle.handoff_before(steps, 4, edit("old")),
            dict(failure=0, returned=6, file="core.py"),
        )
        self.assertIsNone(cycle.handoff_before(steps, 4, edit("wrong")))
        self.assertIsNone(
            cycle.handoff_before(steps, 4, dict(edit("old"), path="other.py"))
        )
        self.assertIsNone(
            cycle.handoff_before(
                steps[:6] + [dict(text="User: new task")] + steps[6:], 4, edit("old")
            )
        )
        steps[2]["text"] = dec.tool_action("bash", command="pwd")
        self.assertIsNone(cycle.handoff_before(steps, 4, edit("old")))

    def test_harbor_concurrency_is_resolved_from_the_job(self):
        explicit = {"n_concurrent_trials": 8}
        self.assertEqual(cycle.job_concurrency(self.root, explicit), 8)
        with self.assertRaisesRegex(ValueError, "concurrency"):
            cycle.job_concurrency(self.root, {})
        cycle.put(self.root / "lock.json", {"n_concurrent_trials": 4})
        self.assertEqual(cycle.job_concurrency(self.root, {}), 4)
        with self.assertRaisesRegex(ValueError, "concurrency"):
            cycle.job_concurrency(self.root, explicit)

    def test_harbor_rejects_exposed_followups_before_staging(self):
        task = self.root / "pool" / "example"
        env = task / "environment"
        (env / "workspace").mkdir(parents=True)
        (task / "task.toml").write_text(
            '[environment]\ndocker_image = "sandbox:test"\n'
        )
        (self.root / "panel.ids").write_text("example\n")
        plan = self.root / "plan.json"
        cycle.put(plan, {"dataset": "pool"})
        cycle.check_harbor_layout(task)
        for fixture in ("turns.json", "web.json"):
            with self.subTest(fixture=fixture):
                path = env / fixture
                path.write_text("[]")
                for run in (True, False):
                    with self.assertRaisesRegex(
                        ValueError, "Harbor would copy " + fixture
                    ):
                        cycle.evaluate(self.root, self.root, plan, run)
                for spec in ("Dockerfile", "docker-compose.yaml"):
                    (env / spec).touch()
                    cycle.check_harbor_layout(task)
                    (env / spec).unlink()
                path.unlink()

    def test_provenance_and_infrastructure_errors(self):
        agent = self.root / "agent"
        agent.mkdir()
        cycle.put(
            agent / "provenance.json",
            dict(
                tools=cycle.TOOLS,
                model="abc",
                max_steps=30,
                sampling={},
                toolchain_sha256="hash",
            ),
        )
        record = dict(
            finished_at="today",
            task_id=dict(path="x"),
            task_checksum="t",
            exception_info=dict(exception_type="BackendError"),
        )
        path = self.root / "result.json"
        cycle.put(path, record)
        with self.assertRaisesRegex(ValueError, "infrastructure"):
            cycle.audit_trial(self.root, "abc", {})
        record["exception_info"]["exception_type"] = "AgentTimeoutError"
        cycle.put(path, record, replace=True)
        self.assertEqual(cycle.audit_trial(self.root, "abc", {})[1], 0)
        with self.assertRaisesRegex(ValueError, "model mismatch"):
            cycle.audit_trial(self.root, "different", {})

    def test_modified_artifact_rejected(self):
        p = self.root / "sample"
        cycle.put(p, dict(x=1))
        cycle.put(self.root / "ok", {"sample": cycle.sha(p)})
        cycle.verify(self.root, "ok")
        with self.assertRaisesRegex(ValueError, "input changed"):
            cycle.put(p, dict(x=2))
        p.write_text("different")
        with self.assertRaisesRegex(ValueError, "artifact has changed"):
            cycle.verify(self.root, "ok")


class PairedTest(unittest.TestCase):
    class Vocab:
        def encode(self, text):
            return list(text)

        def decode_bytes_with_spans(self, tokens):
            raw = "".join(tokens).encode()
            spans = []
            pos = 0
            for token in tokens:
                end = pos + len(token.encode())
                spans.append((pos, end))
                pos = end
            return raw, spans

    def setUp(self):
        edit = dict(path="x", edits=[dict(oldText="x", newText="z")])

        def call(name, args):
            data = json.dumps(dict(name=name, arguments=args))
            return "<tool_call>" + data + "</tool_call>\n\n"

        a, b = call("edit", edit), call("bash", {"command": "make test"})
        prefix = "报错\n"
        text = prefix + a + "ok\n" + b + "ok\n甲乙丙丁戊"
        i, j = len(prefix), text.index(b)
        spans = [
            [i, i + len(a), "edit", "teacher", True],
            [j, j + len(b), "bash", "student", True],
            [len(text) - 5, len(text), "finish", "student", True],
        ]
        self.row = dict(text=text, id="test", mode="branch", spans=spans)
        self.score = dict(
            id="test",
            source=cycle.digest(text.encode()),
            offset=len(text[:-5].encode()),
            ranges=[[3 * i, 3 * i + 3] for i in range(5)],
            logp=[-5] * 5,
            raw=6,
            combined=5,
            skip=[1],
        )

    def test_teacher_eos_is_masked_only_in_ablation(self):
        packs, counts = paired.compile_one(self.row, self.score, self.Vocab(), 1024)
        self.assertEqual((counts["rkl"], counts["floor"]), (2, 2))
        ce, opd, masked = (packs[name]["segments"] for name in ("ce", "opd", "masked"))
        self.assertEqual(
            ce, [{k: v for k, v in s.items() if k != "teacher_logp"} for s in opd]
        )
        self.assertEqual(
            [(s["text"], s["teacher_logp"]) for s in opd if "teacher_logp" in s],
            [("丙", -5), ("丁", -5)],
        )
        self.assertEqual("".join(s["text"] for s in masked), self.row["text"] + "<EOD>")
        left, right = [(x, y) for x, y in zip(opd, masked, strict=True) if x != y][0]
        self.assertEqual(left["end_target"], 0)
        self.assertEqual(right, dict(text=left["text"], train=False))
        self.assertEqual(sum("end_target" in s for s in masked), 2)
        self.assertTrue(
            all(x == y or "edit" in x["text"] for x, y in zip(opd, masked, strict=True))
        )

    def test_stale_scores_and_misaligned_windows_rejected(self):
        for change in [
            dict(source="old"),
            dict(offset=0),
            dict(skip=[]),
            dict(skip=[1, 1]),
            dict(logp=[float("nan")] * 5),
            dict(ranges=[[0, 1]] * 5),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                paired.compile_one(self.row, self.score | change, self.Vocab(), 1024)

    def test_eod_is_target_only_at_context_limit(self):
        n = len(self.row["text"])
        packs, counts = paired.compile_one(self.row, self.score, self.Vocab(), n)
        self.assertEqual(counts["tokens"], n)
        for pack in packs.values():
            self.assertEqual(pack["segments"][-1], dict(text="<EOD>", train=False))
            self.assertEqual(pack["segments"][-2]["end_target"], 0)
        with self.assertRaisesRegex(ValueError, "context failure"):
            paired.compile_one(self.row, self.score, self.Vocab(), n - 1)

    def test_replay_uses_file_at_action_time_not_the_original_prompt(self):
        rows = {"test": self.row}
        snap = dict(path="/workspace/x", before="x", after="z")
        with patch.object(paired, "replay_edits", return_value={"test"}) as replay:
            paired.verify_edits(rows, {"test": snap})
            self.assertEqual(
                replay.call_args.args[0][0]["edits"], [{"oldText": "x", "newText": "z"}]
            )
            for change, error in [
                (dict(before="y"), "stale oldText"),
                (dict(path="y"), "path"),
            ]:
                with (
                    self.subTest(change=change),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    paired.verify_edits(rows, {"test": snap | change})
            replay.assert_called_once()
        with patch.object(paired, "replay_edits", return_value=set()):
            with self.assertRaisesRegex(ValueError, "native edit replay failed"):
                paired.verify_edits(rows, {"test": snap})
        with self.assertRaisesRegex(ValueError, "unpaired"):
            paired.verify_edits(rows, {})

    def test_invalid_actors_or_edit_protocol_rejected(self):
        with self.assertRaisesRegex(ValueError, "actor mismatch"):
            paired.compile_one(
                self.row | dict(mode="collect"), self.score, self.Vocab(), 1024
            )
        with self.assertRaisesRegex(ValueError, "student text"):
            paired.validate_label("done", "finish", "teacher", True)
        with self.assertRaisesRegex(ValueError, "native edit"):
            paired.validate_label(
                '<tool_call>{"name":"edit","arguments":{"start_line":1}}</tool_call>\n\n',
                "edit",
                "teacher",
                True,
            )

    def parallel_example(self, actor="student"):
        calls = [
            dec.tool_action("edit", path=k, edits=[dict(oldText="bad", newText="ok")])
            for k in ("x.py", "y.py")
        ]
        prefix = "Assistant: <think></think>\n"
        text = prefix + calls[0].rstrip("\n") + "\n" + calls[1]
        row = dict(
            id="two",
            mode="decision",
            text=text,
            spans=[[len(prefix), len(text), "edit", actor, True]],
        )
        score = dict(
            id="two",
            source=cycle.digest(text.encode()),
            offset=0,
            ranges=[[i, i + 1] for i in range(len(text))],
            raw=len(text),
            combined=len(text),
            skip=[],
            logp=[-1] * len(text),
        )
        return row, score

    def test_reference_finish_prefix_keeps_one_eos_and_no_rkl(self):
        prompt = "Assistant: <think"
        closing = "></think>\n"
        body = "done\n\n"
        text = prompt + closing + body
        row = dict(
            id="finish", text=text, mode="decision", prefix=cycle.digest(prompt.encode()),
            spans=[[len(prompt + closing), len(text), "finish", "reference", True]],
        )
        score = dict(
            id=row["id"], source=cycle.digest(text.encode()), offset=0, skip=[],
            ranges=[[i, i + 1] for i in range(len(text))], raw=len(text),
            combined=len(text), logp=[-1] * len(text),
        )
        for enabled in (False, True):
            packs, counts = paired.compile_one(
                row, score, self.Vocab(), 1024, finish_prefix=enabled
            )
            self.assertEqual(packs["ce"], packs["opd"])
            self.assertEqual(counts["eos"], 1)
            self.assertEqual(counts["finish_prefix"], len(closing) if enabled else 0)
            self.assertFalse(any(s["train"] for s in packs["masked"]["segments"]))
            self.assertEqual(packs["ce"]["segments"], [
                dict(text=prompt if enabled else prompt + closing, train=False),
                dict(text=closing + body if enabled else body, train=True, end_target=0),
                dict(text="<EOD>", train=False),
            ])
        row["prefix"] = cycle.digest(b"different prompt")
        with self.assertRaisesRegex(ValueError, "prompt mismatch"):
            paired.compile_one(row, score, self.Vocab(), 1024, finish_prefix=True)

    def test_parallel_edit_has_one_eos_and_only_aligned_value_rkl(self):
        row, score = self.parallel_example()
        packs, counts = paired.compile_one(
            row, score, self.Vocab(), 1024, action_rkl=True
        )
        segments = packs["opd"]["segments"]
        self.assertEqual(sum(s.get("end_target") == 0 for s in segments), 1)
        self.assertEqual(
            "".join(s["text"] for s in segments if "teacher_logp" in s),
            "xpybadokypybadok",
        )
        self.assertEqual(counts["action_rkl"], 16)
        default, _ = paired.compile_one(row, score, self.Vocab(), 1024)
        self.assertEqual(default["opd"], default["ce"])
        row, score = self.parallel_example("reference")
        reference, _ = paired.compile_one(
            row, score, self.Vocab(), 1024, action_rkl=True
        )
        self.assertEqual(reference["opd"], reference["ce"])
        self.assertFalse(any(s["train"] for s in reference["masked"]["segments"]))

    def test_parallel_replay_requires_all_distinct_files(self):
        row, _ = self.parallel_example()
        x, y = [dict(path=k, before="bad", after="ok") for k in ("x.py", "y.py")]

        def verify(changes):
            paired.verify_edits({"two": row}, {"two": dict(changes=changes)})

        with patch.object(paired, "replay_edits", return_value={"two:0", "two:1"}):
            verify([x, y])
            for changes in ([x], [y, x], [x, x], [x, y | dict(before="stale")]):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    verify(changes)
        with patch.object(paired, "replay_edits", return_value={"two:0"}):
            with self.assertRaisesRegex(ValueError, "two:1"):
                verify([x, y])

    def test_local_decision_cannot_train_an_unverified_second_turn(self):
        row, score = self.parallel_example()
        row["spans"] *= 2
        with self.assertRaisesRegex(ValueError, "one local decision"):
            paired.compile_one(row, score, self.Vocab(), 1024)
        with self.assertRaisesRegex(ValueError, "parallel actions"):
            paired.validate_label(
                row["text"].split("</think>\n")[1], "edit", "student", True
            )


class DecisionsTest(unittest.TestCase):
    def setUp(self):
        self.prompt = "User: task\n\nAssistant: <think"
        self.old = {"a.go": "func start() {}", "b.go": "start()", "check.py": "test"}
        self.new = {p: v.replace("start", "begin") for p, v in self.old.items()}
        self.task = dict(id="case", prompt="task", files=self.old, expected=self.new)
        self.failure = dict(
            step=1, name="edit", path="a.go", text="not found", ok=False
        )

    def test_current_source_required_before_edit(self):
        result = list(dec.choose(self.task, self.old, [self.failure], self.prompt))
        self.assertEqual([i[0] for i in result], ["read"])
        source = self.old["a.go"]
        read = dict(step=2, name="read", path="a.go", text=source, ok=True)
        self.assertFalse(
            list(dec.choose(self.task, self.old, [self.failure, read], self.prompt))
        )
        result = list(
            dec.choose(self.task, self.old, [self.failure, read], source + self.prompt)
        )
        self.assertEqual(
            result,
            [
                (
                    "edit",
                    "a.go",
                    dec.tool_action(
                        "edit",
                        path="a.go",
                        edits=[dict(oldText=source, newText=self.new["a.go"])],
                    ),
                )
            ],
        )
        self.assertIsNone(dec.replacement("x\nx\n", "x\ny\n"))

    def test_finish_needs_current_check_and_complete_files(self):
        checked = dict(
            name="bash",
            args=dict(command=cycle.PROJECT_CHECK),
            ok=True,
            text="Both files match.",
        )
        prompt = "Both files match.\n</tool_response>\n\nAssistant: <think"
        self.assertFalse(list(dec.choose(self.task, self.old, [checked], prompt)))
        self.assertFalse(
            list(dec.choose(self.task, self.new, [checked], prompt + self.prompt))
        )
        kind, _, action = next(dec.choose(self.task, self.new, [checked], prompt))
        self.assertEqual(kind, "finish")
        record = self.row(kind, action, checked=True, complete=True)
        with self.assertRaisesRegex(ValueError, "unverified finish"):
            cycle.validate_action(record)
        record["prefix"] = prompt + "></think>\n"
        cycle.validate_action(record)
        record["proof"]["complete"] = False
        with self.assertRaisesRegex(ValueError, "unverified finish"):
            cycle.validate_action(record)

    def row(self, decision, action, **evidence):
        proof = dict(
            decision=decision,
            trajectory="a" * 64,
            state="b" * 64,
            target=cycle.digest(action.encode()),
            **evidence,
        )
        return dict(
            decision=decision,
            prefix=self.prompt + "></think>\n",
            action=action,
            proof=proof,
        )

    def test_only_fixed_checker_and_verified_actions(self):
        check = dec.tool_action("bash", command=cycle.PROJECT_CHECK)
        cycle.validate_action(self.row("verify", check, complete=True))
        bad = dec.tool_action("bash", command="echo ok")
        with self.assertRaises(ValueError):
            cycle.validate_action(self.row("verify", bad, complete=True))
        with self.assertRaises(ValueError):
            cycle.validate_action(self.row("verify", check, complete=False))
        read = self.row("read", dec.tool_action("read", path="a.go"), path="a.go")
        cycle.validate_action(read)
        read["action"] = dec.tool_action("read", path="b.go")
        with self.assertRaisesRegex(ValueError, "modified target"):
            cycle.validate_action(read)
        with self.assertRaises(ValueError):
            cycle.validate_action(
                self.row("read", dec.tool_action("read", path="../x"), path="../x")
            )
        edit = dec.tool_action(
            "edit", path="a.go", edits=[dict(oldText="x", newText="y")]
        )
        with self.assertRaisesRegex(ValueError, "unverified edit"):
            cycle.validate_action(self.row("edit", edit, path="a.go"))
        with self.assertRaises(ValueError):
            cycle.validate_action(dict(prefix=self.prompt + "></think>\n", action=edit))

    def test_tool_success_does_not_prove_task_success(self):
        record = dict(
            final=self.new,
            changed=False,
            ended="stop",
            limit=False,
            timedOut=False,
            states=[self.old, self.old, self.new, self.new],
            prompts=[""] * 4,
        )
        edits = [
            dict(
                name="edit",
                path=p,
                args=dict(path=p, edits=[dict(oldText="start", newText="begin")]),
                step=i,
                post=self.new,
                ok=True,
            )
            for i, p in enumerate(("a.go", "b.go"), 1)
        ]
        check = dict(
            name="bash",
            path="",
            args=dict(command=cycle.PROJECT_CHECK),
            step=3,
            text="Both files match.",
            ok=True,
        )
        with patch.object(dec, "events", return_value=edits + [check]):
            self.assertEqual(dec.measure(self.task, record)["strict"], 1)
            inspect = dict(
                name="bash",
                args=dict(command="git status --short"),
                path="",
                step=4,
                ok=False,
            )
            with patch.object(dec, "events", return_value=edits + [check, inspect]):
                self.assertEqual(dec.measure(self.task, record)["strict"], 1)
                changed = dict(record, states=record["states"][:-1] + [self.old])
                self.assertEqual(dec.measure(self.task, changed)["strict"], 0)
            self.assertEqual(
                dec.measure(self.task, dict(record, limit=True))["strict"], 0
            )
            self.assertEqual(
                dec.measure(self.task, dict(record, final=self.old))["strict"], 0
            )
            edits[1]["post"] = self.old
            self.assertEqual(dec.measure(self.task, record)["strict"], 0)
        with patch.object(dec, "events", return_value=edits):
            self.assertEqual(dec.measure(self.task, record)["verified"], 0)


class PolicyTest(unittest.TestCase):
    def test_leave_one_out_stratified_pair(self):
        labels = ["positive", "positive", "partial", "wrong", "bytes", "invalid"]
        self.assertAlmostEqual(policy.pair_mass(labels), 1.5)
        for bad in (["positive", "ambiguous"], ["wrong", "incomplete"], ["positive", "typo"]):
            with self.assertRaises(ValueError):
                policy.pair_mass(bad)

    def test_signed_derivative(self):
        for epsilon in (None, 0.2):
            for weight in (-1.6, 1.6):
                for ratio in (0.5, 0.91, 1.0, 1.4):
                    new, old, h = math.log(ratio) - 3, -3, 1e-6
                    def objective(x):
                        r = math.exp(x - old)
                        if epsilon is None:
                            return weight * r
                        return min(weight * r, weight * min(1.2, max(0.8, r)))
                    value, gradient = policy.surrogate(new, old, weight, epsilon)
                    self.assertAlmostEqual(value, objective(new))
                    self.assertAlmostEqual(gradient, (objective(new+h) - objective(new-h)) / (2*h))
        with self.assertRaises(ValueError):
            policy.surrogate(0, float("nan"), 1, 0.2)

    def test_sampled_eod_required(self):
        sample = dict(tokens=[5364, 0], logprobs=[-0.1, -1], finish_reason="stop",
                      matched_stop=0, truncated=False)
        self.assertEqual(policy.action(sample)[0], [5364, 0])
        for change in (dict(tokens=[0, 0]), dict(matched_stop=False), dict(truncated=True),
                       dict(logprobs=[0]), dict(logprobs=[0, float("inf")])):
            with self.assertRaises(ValueError):
                policy.action({**sample, **change})

    def test_trace_must_match_old_policy_sign_and_count(self):
        seq = [([0], [-2.0], -1.0)]
        record = policy.TRACE.pack(0, -3.0, -2.0, -1, 0, -0.8)
        self.assertEqual(policy.verify_trace(seq, record, 0.2, 1)["clipped"], 1)
        for bad in (record[:-1], record * 2, b"", policy.TRACE.pack(0, -3, -2, -1, -1, -0.8),
                    policy.TRACE.pack(0, -3, -2, 1, 0, -0.8)):
            with self.assertRaises(ValueError):
                policy.verify_trace(seq, bad, 0.2, 1)


if __name__ == "__main__":
    unittest.main()
