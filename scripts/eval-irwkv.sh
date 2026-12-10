#!/usr/bin/env bash
set -euo pipefail

# One-command RGI-Bench v1.1 Harbor evaluation launcher against a live iRWKV API.
# Auto-discovers model ID and max_model_len from /v1/models, validates tokenizer parity
# via `npm run doctor`, and runs resumable 8-axis agent evaluation with live SCOREBOARD.md.

usage() {
  cat <<'EOF'
Usage: scripts/eval-irwkv.sh --url <http://host:port[/v1]> --out <runs/dir> [options]

Options:
  --url URL               iRWKV origin or /v1 URL (comma-separated for multi-endpoint pool)
  --out DIR               Output directory for trials/, summary.json, SCOREBOARD.md
  --profile PATH          Profile JSON (default: ../rwkv-agent-eval/private-benchmark/profiles/core-offline-v1.1.json)
  --tasks DIR             Optional Harbor suites/tasks root override
  --suites LIST           Optional comma-separated suite subset (e.g. edit-core-v1,codefix-v1)
  --model ID              Override model ID (default: auto-detected from /v1/models)
  --concurrency N         Concurrent trials (default: 10)
  --max-requests N        Max LLM turns per trial step (default: 30)
  --history-mode MODE     auto-fold|epoch|full|worklist|working-set (default: auto-fold)
  --thinking high|off     Reasoning mode (default: high)
  --max-tokens N          Output token cap (default: min(12288, context/2))
  --limit N               Optional cap on number of tasks (for smoke/calibration)
  --skip-doctor           Skip preflight doctor check
  --no-resume             Ignore existing completed trials in --out
EOF
}

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

urls=""
out_dir=""
profile_path="${RWKV_BENCH_PROFILE:-$root/../rwkv-agent-eval/private-benchmark/profiles/core-offline-v1.1.json}"
tasks_dir=""
suites=""
model_id=""
concurrency=10
max_requests=30
history_mode="auto-fold"
thinking="high"
max_tokens=""
limit=""
skip_doctor=0
no_resume=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url) urls=$2; shift 2 ;;
    --out) out_dir=$2; shift 2 ;;
    --profile) profile_path=$2; shift 2 ;;
    --tasks) tasks_dir=$2; shift 2 ;;
    --suites) suites=$2; shift 2 ;;
    --model) model_id=$2; shift 2 ;;
    --concurrency) concurrency=$2; shift 2 ;;
    --max-requests) max_requests=$2; shift 2 ;;
    --history-mode) history_mode=$2; shift 2 ;;
    --thinking) thinking=$2; shift 2 ;;
    --max-tokens) max_tokens=$2; shift 2 ;;
    --limit) limit=$2; shift 2 ;;
    --skip-doctor) skip_doctor=1; shift ;;
    --no-resume) no_resume=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$urls" || -z "$out_dir" ]]; then
  usage >&2
  exit 2
fi

primary_url=${urls%%,*}
primary_url=${primary_url%/}
if [[ "$primary_url" != */v1 ]]; then
  primary_v1="$primary_url/v1"
else
  primary_v1="$primary_url"
fi

probe=$(curl -fsS --connect-timeout 5 --max-time 15 "$primary_v1/models")
read -r detected_model detected_ctx < <(node --input-type=module -e '
  const data = JSON.parse(process.argv[1]).data ?? [];
  const first = data[0] ?? {};
  const id = typeof first.id === "string" ? first.id : "";
  const ctx = Number.isSafeInteger(first.max_model_len) && first.max_model_len > 0 ? first.max_model_len : 32768;
  console.log(`${id} ${ctx}`);
' "$probe")

if [[ -z "$model_id" ]]; then
  model_id="$detected_model"
fi
if [[ -z "$model_id" ]]; then
  echo "Failed to detect served model from $primary_v1/models" >&2
  exit 1
fi

ctx_window="${RWKV_CONTEXT_WINDOW:-$detected_ctx}"
if [[ -z "$max_tokens" ]]; then
  half=$(( ctx_window / 2 ))
  if (( half > 12288 )); then max_tokens=12288; else max_tokens=$half; fi
fi

export RWKV_BACKEND=irwkv
export RWKV_BASE_URL="$primary_v1"
export RWKV_MODEL="$model_id"
export RWKV_CONTEXT_WINDOW="$ctx_window"
export RWKV_MAX_TOKENS="$max_tokens"
export RWKV_HISTORY_MODE="$history_mode"
export RWKV_LOCAL_TOKENIZER="${RWKV_LOCAL_TOKENIZER:-1}"
export RWKV_TOOL_FORMAT=xml
export RWKV_PROMPT_TEMPLATE=xml

echo "[eval-irwkv] model=$RWKV_MODEL endpoints=$urls ctx=$RWKV_CONTEXT_WINDOW max_tokens=$RWKV_MAX_TOKENS history=$RWKV_HISTORY_MODE concurrency=$concurrency max_requests=$max_requests"
echo "[eval-irwkv] profile=$profile_path out=$out_dir"

if (( skip_doctor == 0 )); then
  npm run doctor </dev/null
fi

args=(--out "$out_dir" --endpoints "$urls" --concurrency "$concurrency" --max-requests "$max_requests" --history-mode "$history_mode" --thinking "$thinking")
if [[ -n "$tasks_dir" ]]; then
  args+=(--tasks "$tasks_dir")
fi
if [[ -n "$profile_path" && -f "$profile_path" ]]; then
  args+=(--profile "$profile_path")
elif [[ -z "$tasks_dir" ]]; then
  echo "Profile file not found: $profile_path (pass --profile or --tasks)" >&2
  exit 2
fi
if [[ -n "$suites" ]]; then
  args+=(--suites "$suites")
fi
if [[ -n "$limit" ]]; then
  args+=(--limit "$limit")
fi
if (( no_resume == 1 )); then
  args+=(--no-resume)
fi

exec npm run harbor -- "${args[@]}"
