import assert from "node:assert/strict";
import test from "node:test";
import { repeatedIdenticalCall, repeatedTargetFailure, repeatedToolFailure, repeatedWorklistSpin } from "../dist/loop-guard.js";
import { readConfig } from "../dist/config.js";
import { withRwkvTransport } from "../dist/transport.js";

const failedTurn = (id, args = { path: "/project" }, text = "EISDIR: illegal operation on a directory, read", isError = true) => [
  { role: "assistant", stopReason: "toolUse", content: [
    { type: "text", text: `Attempt ${id}` },
    { type: "toolCall", id, name: "read", arguments: args },
  ] },
  { role: "toolResult", toolCallId: id, toolName: "read", isError, content: [{ type: "text", text }] },
];

test("different call IDs and assistant wording do not hide identical failed operations", () => {
  const history = [
    ...failedTurn("a", { path: "/project", limit: 5 }),
    ...failedTurn("b", { limit: 5, path: "/project" }),
    ...failedTurn("c", { path: "/project", limit: 5 }),
  ];
  assert.equal(repeatedToolFailure(history.slice(0, 4)), undefined);
  assert.match(repeatedToolFailure(history), /RWKV_TOOL_LOOP: read/);
  assert.equal(repeatedToolFailure(history, 0), undefined);
  assert.equal(repeatedToolFailure(history, 4), undefined);
});

test("user corrections, different arguments, and changed observations interrupt a failure streak", () => {
  const first = [...failedTurn("a"), ...failedTurn("b")];
  assert.equal(repeatedToolFailure([...first, { role: "user", content: "Try another approach" }]), undefined);
  assert.equal(repeatedToolFailure([...first, { role: "user", content: "Try again" }, ...failedTurn("c")]), undefined);
  assert.equal(repeatedToolFailure([...first, ...failedTurn("c", { path: "/project/README.md" })]), undefined);
  assert.equal(repeatedToolFailure([...first, ...failedTurn("c", { path: "/project" }, "ENOENT")]), undefined);
});

test("successful repeated reads, mixed batches, and unmatched results are not diagnosed as this loop", () => {
  const success = ["a", "b", "c"].flatMap(id => failedTurn(id, { path: "README.md" }, "contents", false));
  assert.equal(repeatedToolFailure(success), undefined);
  const mixed = ["a", "b", "c"].flatMap(id => failedTurn(id));
  mixed.at(-2).content.push({ type: "toolCall", id: "other", name: "bash", arguments: { command: "ls" } });
  assert.equal(repeatedToolFailure(mixed), undefined);
  const unmatched = ["a", "b", "c"].flatMap(id => failedTurn(id));
  unmatched.at(-1).toolCallId = "missing";
  assert.equal(repeatedToolFailure(unmatched), undefined);
});

test("failure-loop threshold has an explicit opt-out and validates configuration", () => {
  assert.equal(readConfig({ RWKV_BACKEND: "openai",}).repeatFailureLimit, 3);
  assert.equal(readConfig({ RWKV_BACKEND: "openai", RWKV_REPEAT_FAILURE_LIMIT: "0" }).repeatFailureLimit, 0);
  for (const value of ["1", "-1", "2.5", "NaN", "Infinity"]) {
    assert.throws(() => readConfig({ RWKV_BACKEND: "openai", RWKV_REPEAT_FAILURE_LIMIT: value }), /RWKV_REPEAT_FAILURE_LIMIT/);
  }
});

test("repeatedIdenticalCall blocks period-2 ping-pong loops (including mixed ok/error) without blocking real edit-test cycles", () => {
  const turn = (id, name, args, text, isError = false) => [
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id, name, arguments: args }] },
    { role: "toolResult", toolCallId: id, toolName: name, isError, content: [{ type: "text", text }] },
  ];

  // Ping-pong A -> B -> A -> B -> [A] (even when B failed with exit 2 and A succeeded with exit 0)
  const pingPong = [
    ...turn("1", "bash", { command: "ls -la /home/dev/" }, "dir listing", false),
    ...turn("2", "bash", { command: "ls -la /home/dev/frontend" }, "No such file\nCommand exited with code 2", true),
    ...turn("3", "bash", { command: "ls -la /home/dev/" }, "dir listing", false),
    ...turn("4", "bash", { command: "ls -la /home/dev/frontend" }, "No such file\nCommand exited with code 2", true),
  ];
  assert.equal(repeatedIdenticalCall(pingPong.slice(0, 4), "bash", { command: "ls -la /home/dev/" }, 2), undefined);
  assert.match(repeatedIdenticalCall(pingPong, "bash", { command: "ls -la /home/dev/" }, 2), /RWKV_REPEAT_GUARD: bash 与另一操作已交替重复 2 轮/);

  // Real test -> edit1 -> test -> edit2 -> [test] must NOT be blocked because edit arguments change!
  const editTestCycle = [
    ...turn("1", "bash", { command: "npm test" }, "1 failing", false),
    ...turn("2", "edit", { path: "a.js", oldText: "x", newText: "y" }, "Edited a.js", false),
    ...turn("3", "bash", { command: "npm test" }, "1 failing", false),
    ...turn("4", "edit", { path: "a.js", oldText: "y", newText: "z" }, "Edited a.js", false),
  ];
  assert.equal(repeatedIdenticalCall(editTestCycle, "bash", { command: "npm test" }, 2), undefined);

  // 3rd identical failing call is intercepted by repeatedIdenticalCall before execution (giving a recovery turn)
  const twoFails = [
    ...turn("f1", "edit", { path: "a.py", oldText: "same", newText: "same" }, "No edit needed", true),
    ...turn("f2", "edit", { path: "a.py", oldText: "same", newText: "same" }, "No edit needed", true),
  ];
  assert.equal(repeatedIdenticalCall(twoFails.slice(0, 2), "edit", { path: "a.py", oldText: "same", newText: "same" }, 2), undefined);
  assert.match(repeatedIdenticalCall(twoFails, "edit", { path: "a.py", oldText: "same", newText: "same" }, 2), /RWKV_REPEAT_GUARD: edit 已连续 2 次以完全相同的参数返回相同错误/);
});

test("withRwkvTransport normalizes Windows drive-letter backslash paths inside system messages", async () => {
  let seenMessages = null;
  const fakeApi = {
    stream(_model, _context, options) {
      return options.onPayload({
        messages: [
          {
            role: "system",
            content: "<docs>\n- Main documentation: D:\\rwkv-agent\\rwkv-pi\\node_modules\\@earendil-works\\pi-coding-agent\\README.md\n</docs>",
          },
          { role: "user", content: "Keep C:\\raw\\user\\text as-is." },
        ],
      }, _model);
    },
    streamSimple() {},
  };
  const wrapped = withRwkvTransport(fakeApi, 3, undefined, (msgs) => { seenMessages = msgs; });
  await wrapped.stream({}, { messages: [] }, {});
  assert.equal(
    seenMessages[0].content,
    "<docs>\n- Main documentation: D:/rwkv-agent/rwkv-pi/node_modules/@earendil-works/pi-coding-agent/README.md\n</docs>",
  );
  assert.equal(seenMessages[1].content, "Keep C:\\raw\\user\\text as-is.");
});

test("repeatedIdenticalCall blocks post-block ping-pong fallback and repeatedWorklistSpin catches multi-call batches", () => {
  const turn = (id, name, args, text, isError = false) => [
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id, name, arguments: args }] },
    { role: "toolResult", toolCallId: id, toolName: name, isError, content: [{ type: "text", text }] },
  ];
  const pingPongWithBlock = [
    ...turn("1", "bash", { command: "ls a" }, "out-a", false),
    ...turn("2", "bash", { command: "ls b" }, "out-b", false),
    ...turn("3", "bash", { command: "ls a" }, "out-a", false),
    ...turn("4", "bash", { command: "ls b" }, "out-b", false),
    ...turn("5", "bash", { command: "ls a" }, "RWKV_REPEAT_GUARD: blocked", true),
  ];
  assert.match(repeatedIdenticalCall(pingPongWithBlock, "bash", { command: "ls b" }, 2) ?? "", /RWKV_REPEAT_GUARD:/);

  // Two consecutive multi-call worklist batches must still trigger repeatedWorklistSpin
  const wlBatch = (id1, id2) => [
    { role: "assistant", stopReason: "toolUse", content: [
      { type: "toolCall", id: id1, name: "todo_plan", arguments: { items: ["a"] } },
      { type: "toolCall", id: id2, name: "todo_update", arguments: { id: 1, status: "in_progress" } },
    ] },
    { role: "toolResult", toolCallId: id1, toolName: "todo_plan", isError: false, content: [{ type: "text", text: "Todo list:" }] },
    { role: "toolResult", toolCallId: id2, toolName: "todo_update", isError: false, content: [{ type: "text", text: "Todo list:" }] },
  ];
  assert.match(repeatedWorklistSpin([...wlBatch("w1", "w2"), ...wlBatch("w3", "w4")], "todo_update", 2) ?? "", /RWKV_WORKLIST_SPIN:/);
});

test("repeatedIdenticalCall blocks consecutive and alternating duplicate file mutations even when line counts shift", () => {
  const turn = (id, name, args, text, isError = false) => [
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id, name, arguments: args }] },
    { role: "toolResult", toolCallId: id, toolName: name, isError, content: [{ type: "text", text }] },
  ];
  const additiveEdit = {
    path: "dag.ts",
    edits: [{ oldText: "export function runDag(", newText: "// visited guard\nexport function runDag(" }],
  };

  // Immediate repeat right after a successful edit is blocked before corrupting the file with a 2nd insertion
  const onceEdited = turn("e1", "edit", additiveEdit, "Successfully replaced 1 block(s) in dag.ts.\n[dag.ts lines 1-6 of 14]\n// visited guard\nexport function runDag(", false);
  assert.match(repeatedIdenticalCall(onceEdited, "edit", additiveEdit, 2) ?? "", /RWKV_REPEAT_GUARD: edit 刚刚已以完全相同的参数成功修改过该文件/);

  // Immediate repeat of identical write with no intervening tool call is blocked as a no-op
  const onceWritten = turn("w1", "write", { path: "out.txt", content: "ok\n" }, "Wrote out.txt", false);
  assert.match(repeatedIdenticalCall(onceWritten, "write", { path: "out.txt", content: "ok\n" }, 2) ?? "", /RWKV_REPEAT_GUARD: write 刚刚已以完全相同的参数成功修改过该文件/);

  // Alternating additive edit -> test -> additive edit -> test -> [additive edit] with shifting line counts is caught
  const shiftingCycle = [
    ...turn("c1", "edit", additiveEdit, "Successfully replaced 1 block(s) in dag.ts.\n[dag.ts lines 1-6 of 14]", false),
    ...turn("c2", "bash", { command: "node --test" }, "Error at dag.ts:12:5\nCommand exited with code 1", true),
    ...turn("c3", "edit", additiveEdit, "Successfully replaced 1 block(s) in dag.ts.\n[dag.ts lines 1-6 of 16]", false),
    ...turn("c4", "bash", { command: "node --test" }, "Error at dag.ts:14:5\nCommand exited with code 1", true),
  ];
  assert.equal(repeatedIdenticalCall(shiftingCycle.slice(0, 4), "edit", additiveEdit, 2), undefined);
  assert.match(repeatedIdenticalCall(shiftingCycle, "edit", additiveEdit, 2) ?? "", /RWKV_REPEAT_GUARD: edit 与另一操作已交替重复 2 轮/);
});

test("failed mutation guards explicitly state FILE UNCHANGED so models never misread blocks as success", () => {
  const turn = (id, name, args, text, isError = false) => [
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id, name, arguments: args }] },
    { role: "toolResult", toolCallId: id, toolName: name, isError, content: [{ type: "text", text }] },
  ];

  // 1. repeatedTargetFailure on edit / edit_file / write after consecutive mismatches
  const threeFailedEdits = [
    ...turn("e1", "edit", { path: "src/Inventory.java", oldText: "a", newText: "b" }, "Could not find the edit in src/Inventory.java.", true),
    ...turn("e2", "edit", { path: "src/Inventory.java", oldText: "a2", newText: "b" }, "Could not find the edit in src/Inventory.java.", true),
    ...turn("e3", "edit", { path: "src/Inventory.java", oldText: "a3", newText: "b" }, "Could not find the edit in src/Inventory.java.", true),
  ];
  const targetMsg = repeatedTargetFailure(threeFailedEdits, "edit", { path: "src/Inventory.java", oldText: "a4", newText: "b" }, 3) ?? "";
  assert.match(targetMsg, /RWKV_TARGET_GUARD: edit 对 src\/Inventory\.java 已连续失败 3 次，本次未执行/);
  assert.match(targetMsg, /NO CHANGE APPLIED/);
  assert.match(targetMsg, /严禁误以为修改已成功/);

  const threeFailedEditFile = [
    ...turn("ef1", "edit_file", { path: "App.java", oldText: "x", newText: "y" }, "Could not find", true),
    ...turn("ef2", "edit_file", { path: "App.java", oldText: "x2", newText: "y" }, "Could not find", true),
    ...turn("ef3", "edit_file", { path: "App.java", oldText: "x3", newText: "y" }, "Could not find", true),
  ];
  assert.match(repeatedTargetFailure(threeFailedEditFile, "edit_file", { path: "App.java", oldText: "x4", newText: "y" }, 3) ?? "", /NO CHANGE APPLIED/);

  // 2. repeatedIdenticalCall after identical failed edits explicitly warns NO CHANGE APPLIED
  const twoFailedWrites = [
    ...turn("w1", "write", { path: "Main.java", content: "broken {" }, "Your write to Main.java was NOT applied: syntax error", true),
    ...turn("w2", "write", { path: "Main.java", content: "broken {" }, "Your write to Main.java was NOT applied: syntax error", true),
  ];
  const repeatFailMsg = repeatedIdenticalCall(twoFailedWrites, "write", { path: "Main.java", content: "broken {" }, 2) ?? "";
  assert.match(repeatFailMsg, /RWKV_REPEAT_GUARD: write 已连续 2 次以完全相同的参数返回相同错误，本次未执行/);
  assert.match(repeatFailMsg, /NO CHANGE APPLIED/);
  assert.match(repeatFailMsg, /严禁误以为上次修改已成功/);

  // Non-mutating failed repeat stays concise without NO CHANGE APPLIED noise
  const twoFailedBash = [
    ...turn("b1", "bash", { command: "mvn test" }, "BUILD FAILURE\nCommand exited with code 1", true),
    ...turn("b2", "bash", { command: "mvn test" }, "BUILD FAILURE\nCommand exited with code 1", true),
  ];
  const bashFailMsg = repeatedIdenticalCall(twoFailedBash, "bash", { command: "mvn test" }, 2) ?? "";
  assert.match(bashFailMsg, /RWKV_REPEAT_GUARD: bash 已连续 2 次以完全相同的参数返回相同错误/);
  assert.doesNotMatch(bashFailMsg, /NO CHANGE APPLIED/);

  // 3. Period-2 ping-pong where the blocked edit FAILED warns NO CHANGE APPLIED and never tells the model to finish
  const failedEditPingPong = [
    ...turn("p1", "edit", { path: "Order.java", oldText: "wrong", newText: "fix" }, "Could not find the edit in Order.java.", true),
    ...turn("p2", "read", { path: "Order.java" }, "class Order {}", false),
    ...turn("p3", "edit", { path: "Order.java", oldText: "wrong", newText: "fix" }, "Could not find the edit in Order.java.", true),
    ...turn("p4", "read", { path: "Order.java" }, "class Order {}", false),
  ];
  const pingPongFailMsg = repeatedIdenticalCall(failedEditPingPong, "edit", { path: "Order.java", oldText: "wrong", newText: "fix" }, 2) ?? "";
  assert.match(pingPongFailMsg, /RWKV_REPEAT_GUARD: edit 与另一操作已交替重复 2 轮/);
  assert.match(pingPongFailMsg, /NO CHANGE APPLIED/);
  assert.match(pingPongFailMsg, /不要直接交卷/);
});
