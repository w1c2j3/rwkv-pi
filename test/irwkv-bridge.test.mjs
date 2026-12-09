import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { createServer } from "node:http";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import test from "node:test";

test("iRWKV bridge translates token counts and only finishes verified continuations", { timeout: 10000 }, async (t) => {
  const upstream = createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const input = JSON.parse(Buffer.concat(chunks));
    if (req.url === "/tokenize") {
      assert.deepEqual(input, { model: "fixture", prompt: "hi", add_special_tokens: false });
      res.end('{"count":1,"tokens":[1]}');
      return;
    }
    assert.equal(req.url, "/v1/completions");
    assert.equal(input.stream, true);
    assert.equal(input.ignore_eos, true);
    assert.deepEqual(input.stop_token_ids, [0]);
    res.writeHead(200, { "content-type": "text/event-stream" });
    const emit = choice => res.write("data: " + JSON.stringify({ choices: [choice] }) + "\n\n");
    if (input.prompt === "local-stop") {
      assert.deepEqual(input.stop, ["<EOD>", "✿", "\nUser:", "\n### User"]);
      emit({ text: "hello\nSys" });
      emit({ text: "tem:ignored" });
      res.end();
      return;
    }
    emit({ text: "hello" });
    if (input.prompt === "length") {
      emit({ text: "", finish_reason: "length" });
    } else {
      emit({ text: "", finish_reason: "stop", stop_reason: input.prompt === "unverified" ? null : 0 });
    }
    res.end(input.prompt === "partial" ? "" : "data: [DONE]\n\n");
  });
  upstream.listen(0, "127.0.0.1");
  await once(upstream, "listening");
  t.after(() => new Promise(resolve => { upstream.close(resolve); upstream.closeAllConnections(); }));

  const bridge = spawn(process.execPath, [fileURLToPath(new URL("../scripts/irwkv-bridge.mjs", import.meta.url))], {
    env: { ...process.env, RWKV_IRWKV_URL: `http://127.0.0.1:${upstream.address().port}`, RWKV_MODEL: "fixture", RWKV_IRWKV_PORT: "0" },
    stdio: ["ignore", "pipe", "inherit"],
  });
  t.after(() => {
    if (bridge.exitCode !== null || bridge.signalCode !== null) return;
    const closed = once(bridge, "exit");
    bridge.kill();
    return closed;
  });
  const lines = createInterface({ input: bridge.stdout });
  const [line] = await Promise.race([
    once(lines, "line"),
    once(bridge, "exit").then(() => { throw new Error("Bridge exited before listening."); }),
  ]);
  const port = line.match(/127\.0\.0\.1:(\d+)$/)?.[1];
  assert.ok(port);
  const post = (route, payload) => fetch(`http://127.0.0.1:${port}/v1/${route}`, {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(payload),
  });
  assert.equal((await post("tokens/count", null)).status, 400);
  const count = await (await post("tokens/count", { text: "hi" })).json();
  assert.equal(count.count, 1);

  const request = { model: "fixture", stream: true, stop: ["<EOD>"], max_tokens: 16 };
  const continuation = async (prompt, stop = request.stop) => {
    const stream = await (await post("batch/completions", { ...request, contents: [prompt], stop })).text();
    const frames = stream.split("\n").filter(line => line.startsWith("data: {")).map(line => JSON.parse(line.slice(6)));
    const choices = frames.flatMap(frame => frame.choices ?? []);
    return {
      text: choices.map(choice => choice.delta.content).join(""),
      finish: choices.at(-1)?.finish_reason,
      stop: choices.at(-1)?.matched_stop,
      done: stream.includes("[DONE]"),
      error: frames.find(frame => frame.error)?.error.message,
    };
  };

  assert.deepEqual(await continuation("complete"), {
    text: "hello<EOD>", finish: "stop", stop: "<EOD>", done: true, error: undefined,
  });
  assert.deepEqual(await continuation("local-stop", ["<EOD>", "✿", "\nUser:", "\n### User", "\nSystem:"]), {
    text: "hello\nSystem:", finish: "stop", stop: "\nSystem:", done: true, error: undefined,
  });
  assert.deepEqual(await continuation("length"), {
    text: "hello", finish: "length", stop: undefined, done: true, error: undefined,
  });
  for (const prompt of ["partial", "unverified"]) {
    const rejected = await continuation(prompt);
    assert.match(rejected.error, /without a verified completion boundary/);
    assert.equal(rejected.done, false);
  }
  const unsupported = await post("batch/completions", { ...request, contents: ["complete"], state_id: "state" });
  assert.equal(unsupported.status, 400);
});
