#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
  echo 'Usage: npm run harness:mac -- [--smoke | tasks.jsonl [harness options]]'
  exit
fi
if [[ $(uname -s) != Darwin ]]; then
  echo 'harness:mac runs on macOS; use harness:source on Linux.' >&2
  exit 1
fi
if [[ $# == 0 || ${1:-} == --smoke ]]; then
  mode=smoke
  if (( $# > 1 )); then
    echo 'The mock smoke run takes no additional arguments.' >&2
    exit 2
  fi
else
  mode=harness
  tasks=$1
  if [[ "$tasks" != /* ]]; then tasks="${INIT_CWD:-$PWD}/$tasks"; fi
  shift
  if [[ ! -f "$tasks" ]]; then
    echo "Task file does not exist: $tasks" >&2
    exit 2
  fi
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
while IFS= read -r -d '' setting; do
  export "$setting"
done < <(node --env-file-if-exists="$root/.env" --input-type=module -e '
  for (const name of ["LIMACTL", "LIMA_HOME", "RWKV_MACOS_VM"]) {
    const value = process.env[name];
    if (value) process.stdout.write(name + "=" + value + "\0");
  }
')
lima=${LIMACTL:-limactl}
instance=${RWKV_MACOS_VM:-rwkv-pi-macos}
if ! command -v "$lima" >/dev/null; then
  echo 'Install Lima 2.3 or newer (brew install lima) or set LIMACTL.' >&2
  exit 1
fi

umask 077
transfer=$(mktemp -d)
trap 'rm -r -- "$transfer"' EXIT
# Copy runnable project files without the host .env, ignored data, .git or dependencies.
(
  cd "$root"
  git ls-files -z --cached --others --exclude-standard |
    while IFS= read -r -d '' path; do
      if [[ -f "$path" && ! -L "$path" ]]; then printf '%s\0' "$path"; fi
    done |
    COPYFILE_DISABLE=1 tar --no-xattrs --no-acls --no-fflags -cf "$transfer/project.tar" --null -T -
)
if [[ "$mode" == harness ]]; then
  node --env-file-if-exists="$root/.env" --input-type=module -e '
    import { writeFileSync } from "node:fs";
    const names = [
      "RWKV_BACKEND", "RWKV_BASE_URL", "RWKV_MODEL", "RWKV_API_KEY",
      "RWKV_CONTEXT_WINDOW", "RWKV_MAX_TOKENS", "RWKV_MAX_THINKING_TOKENS",
      "RWKV_LOCAL_TOKENIZER", "RWKV_HISTORY_MODE", "RWKV_THINKING_HISTORY",
      "RWKV_TEMPERATURE", "RWKV_TOP_P", "RWKV_TOP_K",
      "RWKV_ALPHA_PRESENCE", "RWKV_ALPHA_FREQUENCY", "RWKV_ALPHA_DECAY",
      "RWKV_IRWKV_URL", "RWKV_IRWKV_API_KEY",
    ];
    writeFileSync(process.argv[1], JSON.stringify(Object.fromEntries(names.map(name => [name, process.env[name]]))), { mode: 0o600 });
  ' "$transfer/config.json"
fi

vm_status=$("$lima" list --format '{{.Name}} {{.Status}}' | awk -v instance="$instance" '$1 == instance { print $2 }')
if [[ -z "$vm_status" ]]; then
  "$lima" start --tty=false --name="$instance" "$root/scripts/macos-lima.yaml"
elif [[ "$vm_status" != Running ]]; then
  "$lima" start --tty=false "$instance"
fi
guest=$("$lima" shell --workdir /tmp "$instance" mktemp -d /tmp/rwkv-pi-macos.XXXXXXXX)
"$lima" copy "$transfer/project.tar" "$instance:$guest/project.tar"
if [[ "$mode" == harness ]]; then
  "$lima" copy --backend=scp "$tasks" "$instance:$guest/tasks.jsonl"
  "$lima" copy --backend=scp "$transfer/config.json" "$instance:$guest/config.json"
fi
run_status=0
"$lima" shell --workdir /tmp "$instance" bash -s -- "$guest" "$mode" "$@" < "$root/scripts/harness-macos-guest.sh" || run_status=$?
if [[ "$mode" == harness ]]; then
  # Export only records created by the harness. The model-written workspace stays in the guest.
  "$lima" shell --workdir /tmp "$instance" bash -s -- "$guest" > "$transfer/records.tar" <<'GUEST'
set -euo pipefail
cd "$1"
mkdir -p results
cd results
find . -regextype posix-extended -mindepth 2 -maxdepth 2 -type f \
  -regex './[[:xdigit:]-]{36}/(run\.json|events\.jsonl)' -print0 |
  tar -cf - --null -T -
GUEST
  records=$(tar -tf "$transfer/records.tar")
  if [[ -n "$records" ]]; then
    mkdir -p "$root/runs/macos"
    output=$(mktemp -d "$root/runs/macos/run.XXXXXXXX")
    tar -xf "$transfer/records.tar" -C "$output"
    printf 'Mac run records: %s\nGuest workspaces: %s\n' "$output" "$guest/results"
  fi
fi
exit "$run_status"
