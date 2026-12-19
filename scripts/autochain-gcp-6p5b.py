#!/usr/bin/env python3
"""
Turnkey Unattended 3-Round 6.5B Expansion + Spot/Cross-Server Auto-Resume Launcher
Supports:
  - Google Cloud a4-highgpu-8g (8x B200 180GB)
  - Google Cloud a3-ultragpu-8g (8x H200 141GB)
  - Google Cloud a3-megagpu-8g / a3-highgpu-8g (8x H100 80GB)
  - 4x / 8x / 16x RTX PRO 6000 / A100-80GB

Features:
  - Auto-detects GPU count & VRAM/SMs to select optimal --devices, --chunk, --micro-bsz
  - Reconstructs bit-exact rwkv7-g1l-7.2b-stage1ab-merged.pth from HF base + 2x144MB adapters
    if not already present (saves uploading 14.4 GB over local broadband!)
  - Automatically resumes from the latest checkpoint-* directory on Spot/DWS preemption
    or mid-run server migration!
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"[EXEC] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def detect_gpus(selected: str = "") -> tuple[str, int, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()
    by_idx: dict[str, int] = {}
    by_uuid: dict[str, int] = {}
    ordered: list[str] = []
    for line in out:
        if not line.strip():
            continue
        idx_s, uuid_s, mem_s = [x.strip() for x in line.split(",", 2)]
        mem_val = int(mem_s)
        by_idx[idx_s] = mem_val
        by_uuid[uuid_s] = mem_val
        ordered.append(idx_s)
    vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis_env:
        vis_tokens = [d.strip() for d in vis_env.split(",") if d.strip()]
        vis_mems: list[int] = []
        for tok in vis_tokens:
            if tok in by_idx:
                vis_mems.append(by_idx[tok])
            elif tok in by_uuid:
                vis_mems.append(by_uuid[tok])
            else:
                raise RuntimeError(f"CUDA_VISIBLE_DEVICES entry {tok!r} not found in nvidia-smi.")
        logical_by_idx = {str(i): m for i, m in enumerate(vis_mems)}
        logical_ordered = [str(i) for i in range(len(vis_mems))]
    else:
        logical_by_idx = by_idx
        logical_ordered = ordered
    chosen = [d.strip() for d in selected.split(",") if d.strip()] if selected else logical_ordered
    if not chosen:
        raise RuntimeError("No GPUs detected or selected.")
    missing = [d for d in chosen if d not in logical_by_idx]
    if missing:
        raise RuntimeError(f"Selected GPU device(s) not found in visible GPUs: {missing}")
    min_mib = min(logical_by_idx[d] for d in chosen)
    return ",".join(chosen), len(chosen), min_mib


def find_latest_checkpoint(ckpt_root: pathlib.Path) -> pathlib.Path | None:
    if not ckpt_root.exists():
        return None
    best_step = -1
    best_dir = None
    for p in ckpt_root.iterdir():
        m = re.match(r"^checkpoint-(\d+)$", p.name)
        if m and p.is_dir() and (p / "training.pth").is_file() and (p / "checkpoint.json").is_file():
            st = int(m.group(1))
            if st > best_step:
                best_step = st
                best_dir = p
    return best_dir


def cleanup_stale_tmp_checkpoints(ckpt_root: pathlib.Path) -> None:
    if not ckpt_root.exists():
        return
    for p in ckpt_root.glob("checkpoint-*.tmp"):
        print(f"[CLEANUP] Removing stale partial checkpoint {p}", flush=True)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


def atomic_merge_nora(merge_bin: pathlib.Path, base: pathlib.Path, adapter: pathlib.Path, out: pathlib.Path, env: dict[str, str]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(out.stem + ".partial.pth")
    tmp_out.unlink(missing_ok=True)
    run_cmd([str(merge_bin), "--method", "nora", "--model", str(base), "--adapter", str(adapter), "--output", str(tmp_out)], env=env)
    tmp_out.replace(out)


def ensure_decompressed(gz_or_jsonl: pathlib.Path) -> pathlib.Path:
    if gz_or_jsonl.suffix == ".jsonl" and gz_or_jsonl.exists() and gz_or_jsonl.stat().st_size > 0:
        return gz_or_jsonl
    jsonl_path = gz_or_jsonl.with_suffix("") if gz_or_jsonl.suffix == ".gz" else gz_or_jsonl
    if jsonl_path.exists() and jsonl_path.stat().st_size > 0:
        return jsonl_path
    gz_path = gz_or_jsonl if gz_or_jsonl.suffix == ".gz" else gz_or_jsonl.with_name(gz_or_jsonl.name + ".gz")
    if not gz_path.exists():
        raise FileNotFoundError(f"Missing dataset archive: {gz_path}")
    print(f"[DATA] Decompressing {gz_path} -> {jsonl_path} ...", flush=True)
    tmp_path = jsonl_path.with_suffix(".jsonl.tmp")
    with gzip.open(gz_path, "rb") as rf, tmp_path.open("wb") as wf:
        shutil.copyfileobj(rf, wf, length=16 * 1024 * 1024)
    tmp_path.replace(jsonl_path)
    return jsonl_path


def ensure_stage1ab_base(work: pathlib.Path, portable: pathlib.Path, env: dict[str, str]) -> pathlib.Path:
    merged_ab = work / "weights/rwkv7-g1l-7.2b-stage1ab-merged.pth"
    if merged_ab.exists() and merged_ab.stat().st_size > 14_000_000_000:
        return merged_ab
    merged_ab.parent.mkdir(parents=True, exist_ok=True)
    raw_base = work / "weights/rwkv7-g1l-7.2b-20261031-ctx34304.pth"
    if not raw_base.exists():
        print("[WEIGHTS] Downloading BlinkDL/rwkv7-g1 rwkv7-g1l-7.2b-20261031-ctx34304.pth from HuggingFace...", flush=True)
        run_cmd(
            [
                sys.executable,
                "-m",
                "huggingface_hub.commands.huggingface_cli",
                "download",
                "BlinkDL/rwkv7-g1",
                "rwkv7-g1l-7.2b-20261031-ctx34304.pth",
                "--local-dir",
                str(work / "weights"),
            ]
        )
    merge_bin = portable / "rwkv_peft_weight_merge"
    ad_1a = work / "checkpoints-pro8-20261121/stage1a-final/adapter-final.pth"
    ad_1b = work / "checkpoints-pro8-20261121/stage1b-final/adapter-final.pth"
    merged_1a = work / "weights/rwkv7-g1l-7.2b-stage1a-merged.pth"
    if not (merged_1a.exists() and merged_1a.stat().st_size > 14_000_000_000):
        atomic_merge_nora(merge_bin, raw_base, ad_1a, merged_1a, env)
    atomic_merge_nora(merge_bin, merged_1a, ad_1b, merged_ab, env)
    return merged_ab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=pathlib.Path, default=pathlib.Path("/workspace/rwkv-6p5b"))
    ap.add_argument("--portable", type=pathlib.Path, default=pathlib.Path("/workspace/rwkv-6p5b/portable-v6"))
    ap.add_argument("--devices", default="")
    ap.add_argument("--batch-size", type=int, default=144)
    ap.add_argument("--save-every", type=int, default=150)
    args = ap.parse_args()

    env = dict(os.environ)
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    ld_parts = [
        str(args.portable / "usr/lib/x86_64-linux-gnu"),
        str(args.portable / "deps/jsoncpp/usr/lib/x86_64-linux-gnu"),
        "/usr/local/cuda/lib64",
    ]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    devs, n_gpus, min_mib = detect_gpus(args.devices)

    per_gpu = (args.batch_size + n_gpus - 1) // n_gpus
    if min_mib >= 135000:
        # B200 (180G) or H200 (141G): cap micro-bsz so <=4 GPUs accumulate instead of OOMing
        chunk, mbsz = 448, min(max(per_gpu + 4, 22), 24)
    elif min_mib >= 92000:
        # RTX PRO 6000 (96G): chunk=384 maximizes L2 residency & keeps 225k+ rows in stride=1
        chunk, mbsz = 384, min(max(per_gpu + 2, 19), 20)
    else:
        # H100 / A100 (80G): chunk=384 with adaptive stride=1/2 single-window pool
        chunk, mbsz = 384, min(max(per_gpu + 2, 16), 16)
    mbsz = max(1, min(mbsz, 65535 // chunk))

    print(f"[HW] Detected {n_gpus} GPUs ({devs}), min_VRAM={min_mib} MiB -> chunk={chunk}, micro-bsz={mbsz}", flush=True)

    tune_bin = args.portable / "rwkv_nora_tune_dp"
    merge_bin = args.portable / "rwkv_peft_weight_merge"
    vocab = args.portable / "assets/rwkv_vocab_v20230424.txt"

    cur_base = ensure_stage1ab_base(args.work, args.portable, env)

    rounds = [
        ("stage1c", "stage1c-2p2b-9k6-20261121", "4e-5", "1e-5", "rwkv7-g1l-7.2b-stage1abc-merged.pth"),
        ("stage1d", "stage1d-2p2b-9k6-20261121", "3.5e-5", "8e-6", "rwkv7-g1l-7.2b-stage1abcd-merged.pth"),
        ("stage1e", "stage1e-2p1b-9k6-20261121", "3e-5", "5e-6", "rwkv7-g1l-7.2b-stage1abcde-6p5b-merged.pth"),
    ]

    for tag, ds_name, lr_init, lr_fin, next_merged_name in rounds:
        merged_out = args.work / "weights" / next_merged_name
        ckpt_dir = args.work / "runs" / f"nora-{tag}-7p2b-r32" / "checkpoint"
        final_adapter = ckpt_dir / "adapter-final.pth"

        if merged_out.exists() and merged_out.stat().st_size > 14_000_000_000:
            print(f"[SKIP] {tag} already merged at {merged_out}", flush=True)
            cur_base = merged_out
            continue

        if not final_adapter.exists():
            ds_dir = args.work / "datasets" / ds_name
            raw_jsonl = ds_dir / "train.jsonl"
            train_jsonl = ensure_decompressed(
                raw_jsonl if (raw_jsonl.exists() and raw_jsonl.stat().st_size > 0) else ds_dir / "train.jsonl.gz"
            )
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            cleanup_stale_tmp_checkpoints(ckpt_dir)
            cmd = [
                str(tune_bin),
                "--model", str(cur_base),
                "--data", str(train_jsonl),
                "--output", str(ckpt_dir),
                "--vocab", str(vocab),
                "--ctx", "20480",
                "--chunk", str(chunk),
                "--micro-bsz", str(mbsz),
                "--batch-size", str(args.batch_size),
                "--epochs", "1",
                "--save-every", str(args.save_every),
                "--warmup-steps", "40",
                "--seed", "1234",
                "--gemm-mode", "auto",
                "--devices", devs,
                "--dp-profile",
                "--rank", "32",
                "--alpha", "32",
                "--targets", "all",
                "--lr", lr_init,
                "--lr-final", lr_fin,
            ]
            resume_dir = find_latest_checkpoint(ckpt_dir)
            if resume_dir is not None:
                print(f"[RESUME] Found {resume_dir}, auto-resuming {tag}!", flush=True)
                cmd.extend(["--resume", str(resume_dir)])
            t0 = time.time()
            run_cmd(cmd, env=env)
            print(f"[DONE] {tag} training finished in {(time.time()-t0)/3600:.2f}h", flush=True)

        print(f"[MERGE] Merging {final_adapter} into {cur_base} -> {merged_out}", flush=True)
        atomic_merge_nora(merge_bin, cur_base, final_adapter, merged_out, env)
        cur_base = merged_out

    print(f"[ALL COMPLETE] Final 6.5B expanded base ready at: {cur_base}", flush=True)


if __name__ == "__main__":
    main()
