#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$1
mode=$2
shift 2
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
cache="$HOME/.cache/rwkv-pi-macos"
node_version=24.22.3

machine=$(uname -m)
case "$machine" in
  aarch64)
    arch=arm64
    node_sha=6e51a2ada00f0011cc266f65d98922b403d7ad88f809ca2aa615a5fe1ce6e86c
    fd_sha=996b9b1366433b211cb3bbedba91c9dbce2431842144d925428ead0adf32020b
    ;;
  x86_64)
    arch=x64
    node_sha=4f2b175a6d53a5c617a80dba2676238a0688cef28c6da4eba35c7d844e66fcfb
    fd_sha=2b6bfaae8c48f12050813c2ffe1884c61ea26e750d803df9c9114550a314cd14
    ;;
  *) echo 'Unsupported Linux guest architecture.' >&2; exit 1 ;;
esac

mkdir -p "$cache/project" "$job/project"
exec 9>"$cache/run.lock"
flock 9
cleanup() {
  if [[ -f "$job/config.json" ]]; then unlink "$job/config.json"; fi
  rm -r -- "$job/project"
}
trap cleanup EXIT
tar -xf "$job/project.tar" -C "$job/project"
unlink "$job/project.tar"
rsync -r --delete --exclude='/.upstream/' --exclude='/node_modules/' --exclude='/dist/' --exclude='/runs/' "$job/project/" "$cache/project/"
cd "$cache/project"

download() (
  cd "$job/project"
  curl -fsSL --retry 3 -o "$2" "$1/$2"
  printf '%s  %s\n' "$3" "$2" | sha256sum -c -
)

node_dir="$cache/node-v$node_version"
if [[ ! -x "$node_dir/bin/node" ]]; then
  archive="node-v$node_version-linux-$arch.tar.xz"
  download "https://nodejs.org/dist/v$node_version" "$archive" "$node_sha"
  mkdir "$job/project/node"
  tar -xJf "$job/project/$archive" --strip-components=1 -C "$job/project/node"
  mv "$job/project/node" "$node_dir"
fi
# Debian 12's fd omits the --no-require-git option used by Pi.
fd_version=10.3.0
fd_dir="$cache/fd-$fd_version"
if [[ ! -x "$fd_dir/fd" ]]; then
  asset="fd-v$fd_version-$machine-unknown-linux-musl"
  download "https://github.com/sharkdp/fd/releases/download/v$fd_version" "$asset.tar.gz" "$fd_sha"
  mkdir -p "$fd_dir"
  tar -xzf "$job/project/$asset.tar.gz" -C "$fd_dir" --strip-components=1 "$asset/fd"
fi
export PATH="$node_dir/bin:$fd_dir:$PATH"
lock=$(sha256sum package-lock.json)
install_stamp=node_modules/.rwkv-pi-package-lock
if [[ -f "$install_stamp" && $(<"$install_stamp") == "$lock" ]]; then
  npm run build
else
  npm ci --no-audit --no-fund
  printf '%s\n' "$lock" > "$install_stamp"
fi
if [[ -d .upstream/pi ]]; then
  want_pi=$(node -e 'process.stdout.write(JSON.parse(require("node:fs").readFileSync("pi-source.lock.json","utf8")).commit)')
  have_pi=$(git -C .upstream/pi rev-parse HEAD 2>/dev/null || true)
  if [[ "$have_pi" != "$want_pi" ]]; then
    rm -rf .upstream/pi
  fi
fi
npm run pi:setup
# The npm setup alias builds again; both paths above already produced dist/.
node scripts/setup-lightning.mjs

if [[ "$mode" == smoke ]]; then
  npm run smoke:source </dev/null
  exit
fi

while IFS= read -r -d '' setting; do
  export "$setting"
done < <(node --input-type=module -e '
  import { readFileSync } from "node:fs";
  for (const [key, value] of Object.entries(JSON.parse(readFileSync(process.argv[1], "utf8")))) {
    process.stdout.write(key + "=" + value + "\0");
  }
' "$job/config.json")
unlink "$job/config.json"

# Support both native RWKV_BACKEND=irwkv + RWKV_BASE_URL and the RWKV_IRWKV_URL shorthand.
if [[ -n ${RWKV_IRWKV_URL:-} ]]; then
  export RWKV_BACKEND=irwkv
  export RWKV_BASE_URL="$RWKV_IRWKV_URL"
  if [[ -n ${RWKV_IRWKV_API_KEY:-} ]]; then
    export RWKV_API_KEY="$RWKV_IRWKV_API_KEY"
  fi
fi
export RWKV_BACKEND="${RWKV_BACKEND:-lightning}"

# Engine URLs must be reachable from the guest; a host loopback URL is not forwarded.
npm run doctor </dev/null
npm run harness:source -- "$@" --tasks "$job/tasks.jsonl" --out "$job/results" --backend rwkv --sandbox bubblewrap </dev/null
