# rwkv-pi

RWKV integration for the Pi coding agent (`@earendil-works/pi-coding-agent`). Pi keeps its real agent loop,
tools, sessions, and terminal interface. RWKV runs on either
[`rwkv_lightning_cuda`](https://github.com/Alic-Li/rwkv_lightning_cuda) (`RWKV_BACKEND=lightning`) or iRWKV
(`RWKV_BACKEND=irwkv`) as a plain text-continuation model, and this client translates between the two:

```text
Pi messages + tools + observations
               |
      shared client renderer          src/prompt.ts
               |
   Lightning continuation (SSE)       src/lightning.ts
               |
 validated text and tool calls        src/xml.ts
               |
     real Pi tools -> next turn
```

The same renderer and the engine's native tokenizer are used to pack training data, so online prompts and SFT rows
are byte-identical.

## Requirements

- Node.js 22.19 or newer.
- A running `rwkv_lightning_cuda` or iRWKV server. The pinned Lightning build is described in `lightning-source.lock.json`.
- Linux with bubblewrap for isolated harness runs and sandboxed subagents.
- git and g++ (the installer builds the pinned Lightning tokenizer from source).
- Python 3 for the optional engine installer and the Python parser port in `inference/`.

## Quick start

> **中文完整本地部署指南（权重下载 / W8A16 量化 / `rwkv_lightning_cuda` 启动 / 端到端测试）**：见 [docs/LOCAL_DEPLOYMENT.zh-CN.md](docs/LOCAL_DEPLOYMENT.zh-CN.md)。

```bash
npm run setup                    # = scripts/install.sh: npm ci, patched Pi source, pinned Lightning tokenizer, .env, offline doctor
$EDITOR .env                     # point RWKV_BASE_URL / RWKV_MODEL at your rwkv_lightning_cuda engine
npm run doctor                   # one-screen check, including the live engine and tokenizer parity
npm run start:source -- --offline --thinking off
```

Pass `--thinking high` to enable reasoning. `source scripts/activate-pi.sh` exposes the pinned launcher as `pi`
in the current shell. Exported variables override values in `.env`.

`npm run doctor` checks Node, the pinned Pi commit and its applied patches, the Lightning-native tokenizer build and
vocabulary hash, configuration, the data root, bubblewrap and, unless `--offline`, the engine's `/v1/models` and
token-count endpoint (`/v1/tokens/count` on Lightning, `/tokenize` on iRWKV). When both are available it requires the
offline tokenizer and the engine to agree on a probe, so packed training data and served prompts tokenize identically.
It exits non-zero on any failure.

### Using iRWKV

Set `RWKV_BACKEND=irwkv` with the iRWKV API root (either `http://host:port` or `http://host:port/v1`), the served
model ID, and the server's `max_model_len`:

```bash
RWKV_BACKEND=irwkv RWKV_BASE_URL=http://rwkv-host:8103/v1 \
  RWKV_MODEL=rwkv7-g1m-7.2b RWKV_CONTEXT_WINDOW=32768 \
  npm run doctor

RWKV_BACKEND=irwkv RWKV_BASE_URL=http://rwkv-host:8103/v1 \
  RWKV_MODEL=rwkv7-g1m-7.2b RWKV_CONTEXT_WINDOW=32768 \
  npm run start:source -- --offline
```

`RWKV_BACKEND=irwkv` talks directly to `/v1/completions` (raw text continuation with `add_special_tokens: false`,
`ignore_eos: true`, `stop_token_ids: [0]`, and local scanning for stop markers beyond iRWKV's 4-stop limit) and
`/tokenize` without needing a separate proxy process. It works across interactive Pi, `doctor`, `harness`,
multi-endpoint `harbor`, and `harness:mac`. Lightning adapters (`RWKV_ADAPTER_*`) and preloaded state IDs
(`RWKV_STATE_ID`) remain Lightning-only.

### macOS harness

Install Lima 2.3 or newer (`brew install lima`), then run the mock smoke test:

```bash
npm run harness:mac -- --smoke
```

This starts a Debian VM with bubblewrap, copies the project files into the guest (without mounting the host
filesystem), and builds the pinned Pi client and CPU tokenizer there. For a LAN Lightning or iRWKV server, configure
`RWKV_BACKEND`, `RWKV_BASE_URL`, `RWKV_MODEL`, and `RWKV_CONTEXT_WINDOW` in `.env` (or export them in the shell):

```bash
npm run harness:mac -- path/to/tasks.jsonl --thinking high
```

The launcher copies run records to `runs/macos/` and prints the guest workspace location. To stop the VM, run
`limactl stop rwkv-pi-macos`.

### Tokenizer

RWKV token counts come from the pinned RWKV World byte-trie (`rwkv_vocab_v20230424.txt`): by default via the in-memory
Lightning-native byte-trie (`RWKV_LOCAL_TOKENIZER=1`, avoiding remote token-count RTTs), or via the live engine's
`/v1/tokens/count` (Lightning) / `/tokenize` (iRWKV) when `RWKV_LOCAL_TOKENIZER=0`, and offline (dataset packing)
through the upstream C++ `trie.h` built by `npm run lightning:tokenizer` into `.upstream/lightning-tokenizer/`.
`npm run doctor` verifies exact token-count parity between the offline native build and the live engine.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `RWKV_BACKEND` | `lightning` | `lightning` (`rwkv_lightning_cuda`) or `irwkv` (iRWKV `/v1/completions` + `/tokenize`). `openai` exists only for teacher models and test mocks |
| `RWKV_BASE_URL` | `http://127.0.0.1:8000/v1` | Engine API root |
| `RWKV_MODEL` | `rwkv7` | Model identity reported to Pi |
| `RWKV_API_KEY` / `RWKV_API_KEY_FILE` | `rwkv-local` | Engine credential |
| `RWKV_CONTEXT_WINDOW` | `131072` | Total context budget (prompt + output) |
| `RWKV_MAX_TOKENS` | `16384` | Output budget; must be smaller than the context window |
| `RWKV_MAX_THINKING_TOKENS` | `4096` | Hard cap on an unclosed `<think>` block (`0` disables) |
| `RWKV_LOCAL_TOKENIZER` | `1` | Count tokens locally with the pinned byte-trie (`0` uses remote `/v1/tokens/count`) |
| `RWKV_STREAM_IDLE_TIMEOUT_MS` | `180000` | Max silence between SSE chunks in ms (`0` disables) |
| `RWKV_TOOL_FORMAT` | `xml` | `xml` envelopes or native Pi `json` tool calls (see [protocol](docs/protocol.md)) |
| `RWKV_PROMPT_TEMPLATE` | matches the format | Must equal the tool format on Lightning |
| `RWKV_TOOLS` | `read,write,edit,bash` | Pi tools offered; `grep`, `find`, `ls` are optional |
| `RWKV_REPEAT_FAILURE_LIMIT` | `3` | Stop after this many identical failing calls (`0` disables) |
| `RWKV_IDENTICAL_CALL_LIMIT` | `2` | Block a call repeated with identical successful results (`0` disables) |
| `RWKV_TARGET_FAILURE_LIMIT` | `3` | Block a tool on a path after this many consecutive failures on it (`0` disables) |
| `RWKV_TOOL_TOLERANCE` | `1` | Recall-tolerant read/edit/write execution for the RWKV provider (`0` uses pi's tools unchanged) |
| `RWKV_TOOL_CALL_RECOVERY` | `1` | Hand malformed but complete calls to Pi's validator instead of aborting |
| `RWKV_RESULT_TOKEN_BUDGET` | `3000` | Exact RWKV token budget per tool result before head/tail truncation + spill (`0` disables) |
| `RWKV_HISTORY_MODE` | `auto-fold` | Context mode: `auto-fold` (DSH v2), `epoch`, `full`, `worklist`, or `working-set` |
| `RWKV_THINKING_HISTORY` | `full` | History `<think>` replay: `full`, `keep-last-1`, or `strip-all` |
| `RWKV_ADAPTER_ID`, `_VERSION`, `_SCALE` | unset | Optional adapter selection on the engine |
| `RWKV_STATE_ID` | unset | Optional pre-uploaded Lightning initial state ID |
| `RWKV_PLUGINS` | `none` | `strong-model`, `subagents`, or both, comma-separated |
| `RWKV_PI_DATA_ROOT` | `$XDG_DATA_HOME/rwkv-pi` (`~/.local/share/rwkv-pi`) | Collaboration traces and participation records. An explicitly set root must exist; it never falls back to another disk. |

Teacher, subagent, and stall-detection settings are listed in [workflows](docs/workflows.md).
Input is never silently truncated: the native tokenizer measures the prompt, and the request fails if the
context is exhausted.

## Commands

| Command | What it does |
| --- | --- |
| `npm run start:source` | Interactive Pi with the RWKV provider (`--plugins …` to enable workflows) |
| `npm run doctor` | Check Node, patched Pi, Lightning tokenizer parity, config, sandbox, and live engine |
| `npm run conformance` | Run the XML continuation v3 conformance suite (`conformance/`) |
| `npm run orchestrate` | Teacher main agent that plans and reviews; RWKV subagents execute |
| `npm run step` | Pi with the optional StepFun teacher provider |
| `npm run harness:mac` | Start the macOS Linux VM and run the isolated harness or mock smoke test |
| `npm run harness -- --tasks T.jsonl --out DIR --backend rwkv` | Isolated batch runs with recorded requests and checks |
| `npm run harbor` | Official Harbor benchmark runner (`RWKV-Agent-Lab/rwkv-agent-eval` `private-benchmark` / `RGI-Bench v1.1`) |
| `npm run collab -- run --task T.jsonl` | RWKV first, teacher takeover on stall, with a comparison report |
| `npm run dataset -- --runs DIR --out DIR` | Extract chat records from harness runs |
| `npm run tokenize -- --dataset DIR --out DIR` | Pack records with the shared renderer and native tokenizer |
| `npm run online-rl` | Online RL rollout & training loop CLI |
| `npm run lightning:setup` | Clone the pinned Lightning source and build its native CPU tokenizer |

See [harness and datasets](docs/harness.md) for the run and packing formats.

## Official Benchmark (`RGI-Bench v1.1`)

All model and harness evaluations use the frozen Harbor suite at https://huggingface.co/datasets/RWKV-Agent-Lab/rwkv-agent-eval/tree/main/private-benchmark (`RGI-Bench v1.1`: `core-offline-v1.1` / `release-full-v1.1` / `fast-v1.1`).

```bash
# Download the private benchmark locally (requires Hugging Face auth to RWKV-Agent-Lab)
hf download RWKV-Agent-Lab/rwkv-agent-eval --repo-type dataset --include "private-benchmark/suites/**" --include "private-benchmark/profiles/**" --local-dir /path/to/rwkv-agent-eval

# Run via rwkv-pi's Harbor runner with a frozen RGI-Bench v1.1 profile (8-axis agent radar + per-suite breakdown)
npm run harbor -- --profile /path/to/rwkv-agent-eval/private-benchmark/profiles/core-offline-v1.1.json --out runs/rgi-bench-v1.1 --concurrency 8

# Or launch directly against a live iRWKV API (auto-detects model & max_model_len, runs doctor, tracks /metrics tok/s)
npm run eval:irwkv -- --url http://rwkv-host:8103/v1 --out runs/rgi-v1.1-irwkv-7b2 --concurrency 10
```

## Engine installation

The CUDA engine is installed from the exact GitHub Actions artifact recorded in `lightning-source.lock.json`.
The installer verifies the outer and inner digests before extracting:

```bash
python3 scripts/install-lightning.py --archive /path/to/package.zip --out /path/to/lightning-engine
```

The native executable is spelled `rwkv_lighting_cuda` upstream. Deployment identity comes from the lock files,
not from a similarly named release.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Provider, renderer, parser, harness, sandbox, collaboration and subagent extensions, CLIs |
| `test/` | Node test suites with a mock engine (`test/helpers/mock-server.mjs`) |
| `inference/` | Python port of the XML parser (`xml_protocol.py`) for Python-side QC, with tests |
| `pipeline/` | Native-tokenizer packing (`compile-lightning-dataset.mjs`, `trajectory-packing.mjs`) |
| `scripts/` | Pi/engine setup, tokenizer build, smoke run |
| `patches/` | Reviewed patches applied to the pinned Pi and Lightning sources |
| `templates/` | `rwkv-xml-v1` Jinja chat template for serving, derived from the RWKV7-G1l template (Apache-2.0, see `templates/LICENSE`) |
| `tasks/smoke.jsonl` | Synthetic smoke tasks |

## Development

```bash
npm run check          # type-check
npm test               # build, then the Node suites (sandbox-search skips unless Pi is patched)
npm run test:source    # the suites that need the patched Pi source; REQUIRE_SANDBOX_TESTS=1 makes skips fail
npm run smoke          # end-to-end smoke tasks against the mock engine
python3 -m unittest discover -s test -p 'test_*.py'
python3 -B -m unittest discover -s rwkvdata/tests -t .                     # Harbor data lane
python3 -B -m unittest data_pipeline.test_pipeline data_pipeline.test_products data_pipeline.test_collection
node --test data_pipeline/test_delegation.mjs
```

The committed tests use tiny engineering-only inputs, never corpus questions. Test results show that the software
behaves correctly; they are not evidence of model capability. Actual model execution, acceptance, tokenization and
training require separately provided private artifacts and authorization.

## Data products and documentation

One branch carries the client and the data pipeline (`data_pipeline/`, `rwkvdata/`); both use the renderer and the
Lightning-native tokenizer from this package, so there is no second protocol implementation.

| Module | Job |
| --- | --- |
| `data_pipeline/` | Two-output pipeline: frozen question packages, and those packages plus teacher trajectories and reviewed training files ([guide](data_pipeline/README.md), [outputs](data_pipeline/outputs.md)) |
| `rwkvdata/` | Harbor lane: bundle → multi-step Harbor task export, fault injection, Pi teacher agent, ATIF merge, trajectory QC, DSH task import (`python -m rwkvdata --help`) |

Frozen questions and reviewed teacher trajectories are separate products; multiple explicitly configured teachers
can answer the same question snapshot while keeping their training files separate. DeepSeek is the default teacher.

## Repository boundary

GitHub contains **code only**, even when the repository is private. Paid/self-authored questions, question
generators, initial task files, reference answers, task-specific acceptance checks, model trajectories, datasets and
evaluation reports stay on private storage. The file allowlist, local Git hooks and CI check the complete commit
history so private assets are not reintroduced. Every newly allowed file still needs content review:

```bash
git config core.hooksPath .githooks
python3 -B scripts/check-code-only.py --refs HEAD
```

Human-facing documentation is English. Questions, fixtures, model-facing prompts, Chinese reasoning instructions,
and training data remain in their original Chinese. Local private `CLAUDE.md` and `docs/HANDOFF.md` provide operator
context and current state; keep them ignored rather than adding them to the GitHub allowlist.
