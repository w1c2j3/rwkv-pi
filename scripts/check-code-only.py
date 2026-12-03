#!/usr/bin/env python3
"""Check complete Git trees/history against an explicitly reviewed code-only manifest.

Print paths and violation kinds only. Never print matched private content.
The allowlist is a review boundary, not proof that arbitrary future code is harmless.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd)


def iter_tree_entries(raw, oid_len):
    """Parse raw Git tree bytes into (mode, name_bytes, oid_hex_bytes)."""
    pos = 0
    end = len(raw)
    while pos < end:
        space = raw.index(b" ", pos)
        nul = raw.index(b"\0", space + 1)
        mode = raw[pos:space]
        name = raw[space + 1:nul]
        oid_end = nul + 1 + oid_len
        yield mode, name, raw[nul + 1:oid_end].hex().encode("ascii")
        pos = oid_end


def read_batch_objects(proc, oids):
    """Fetch a batch of Git objects from a persistent `git cat-file --batch` process."""
    stdin = proc.stdin
    stdout = proc.stdout
    chunk_size = 256
    for start in range(0, len(oids), chunk_size):
        chunk = oids[start:start + chunk_size]
        stdin.write(b"".join(oid + b"\n" for oid in chunk))
        stdin.flush()
        for oid in chunk:
            header = stdout.readline()
            if not header:
                raise RuntimeError(f"Unexpected EOF from git cat-file --batch for {oid.decode()}")
            parts = header.rstrip(b"\r\n").split(b" ")
            if len(parts) < 3 or parts[1] == b"missing":
                raise RuntimeError(f"Missing Git object: {oid.decode()}")
            size = int(parts[2])
            data = stdout.read(size)
            if len(data) != size:
                raise RuntimeError(f"Short read from git cat-file --batch for {oid.decode()}")
            stdout.read(1)  # trailing LF
            yield oid, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", action="store_true", help="Check the complete staged tree")
    parser.add_argument("--refs", nargs="+", default=["HEAD"])
    args = parser.parse_args()
    root = Path(git("rev-parse", "--show-toplevel").decode().strip())
    allowed = {s.strip() for s in (root / ".github/code-only-files.txt").read_text().splitlines()
               if s.strip() and not s.startswith("#")}
    if args.index:
        root_trees = [git("write-tree", cwd=root).strip()]
    else:
        root_trees = git("rev-list", "--format=%T", "--no-commit-header", *args.refs, cwd=root).splitlines()
    patterns = (
        ("private-question-id", re.compile(rb"\b(?:dsa5k-[0-9]{6}|ds5k-(?:x[0-9]{3}|cxg-|[a-z]+-[a-z]+-))")),
        ("api-credential", re.compile(rb"\b(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{24,})")),
        ("private-key", re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    )
    combined = re.compile(b"|".join(b"(?:" + p.pattern + b")" for _, p in patterns))
    # Every regex above requires at least one of these literal byte substrings.
    needles = (b"dsa5k-", b"ds5k-", b"sk-", b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_", b"PRIVATE KEY-----")

    violations = set()
    checked = {}  # blob_oid_bytes -> first approved path
    seen_trees = set()  # (tree_oid_bytes, prefix)
    oid_len = len(root_trees[0]) // 2 if root_trees else 20

    proc = subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=1 << 20,
    )
    try:
        # Breadth-first tree traversal with (tree_oid, prefix) memoization so unchanged
        # subtrees across commits are parsed only once.
        level = []
        for tree_oid in root_trees:
            key = (tree_oid, "")
            if key not in seen_trees:
                seen_trees.add(key)
                level.append(key)

        while level:
            next_level = []
            # Multiple prefixes could reference the same tree_oid; fetch each unique tree_oid once per level.
            unique_oids = list(dict.fromkeys(tree_oid for tree_oid, _ in level))
            tree_bytes = dict(read_batch_objects(proc, unique_oids))
            for tree_oid, prefix in level:
                for mode, raw_name, child_oid in iter_tree_entries(tree_bytes[tree_oid], oid_len):
                    name = raw_name.decode()
                    if mode == b"40000":
                        sub_key = (child_oid, f"{prefix}{name}/")
                        if sub_key not in seen_trees:
                            seen_trees.add(sub_key)
                            next_level.append(sub_key)
                        continue
                    path = f"{prefix}{name}"
                    if path not in allowed or not mode.startswith(b"100"):
                        violations.add((path, "not-an-approved-code-file"))
                        continue
                    if child_oid not in checked:
                        checked[child_oid] = path
            level = next_level

        blob_oids = list(checked.keys())
        for oid, raw in read_batch_objects(proc, blob_oids):
            if any(needle in raw for needle in needles) and combined.search(raw):
                path = checked[oid]
                for name, pattern in patterns:
                    if pattern.search(raw):
                        violations.add((path, name))
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait()

    if violations:
        for path, kind in sorted(violations):
            print(f"BLOCKED {kind}: {path}", file=sys.stderr)
        print("Keep questions, generators, references, checks, trajectories and reports on private storage.", file=sys.stderr)
        return 1
    print(f"Code-only check passed: {len(root_trees)} trees, {len(checked)} unique approved blobs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
