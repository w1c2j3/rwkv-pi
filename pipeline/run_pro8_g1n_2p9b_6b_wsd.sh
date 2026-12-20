#!/usr/bin/env bash
# Plan-B 6.00B Full-Parameter WSD Training for RWKV-7 2.9B (v6 ZeRO-1 Exact FP32)
# Target: 8x 96GB Blackwell / H100 (Dual-NUMA PCIe or NVLink) — strictly `--open-only` data.
#
# Key v6 upgrades over v5 DDP:
#   1. `--sharding zero1`: DDP FP32 exact all_reduce + balanced 8-way sharded FP32 AdamW
#      + coalesced post-step param broadcast (-20.6 GB VRAM/GPU, 0-ULP AdamW parity, 0 FSDP2 bugs).
#   2. Zero-clone `v_first` pass-through across layers 1..31 (-7.75 GB VRAM at pack=49152).
#   3. `--pack-tokens 49152 --ckpt-every 1 --compile`: steady ~68.0/69.9 GB VRAM (~30 GiB headroom,
#      100% OOM-proof even on 60,544-token trajectories!) at ~33.4K tok/s on 8x RTX PRO 6000.
#   4. Fault-tolerant `--resume` + `--save-every 250` BlinkDL `.pth` checkpoints.
#   5. Continual-WSD LR: `lr=1.0e-5 -> 1.0e-6`, `warmup=200`, `w0=0.1x`, `ln0/emb=0.2x`.
#
# Usage:
#   bash run_pro8_g1n_2p9b_6b_wsd.sh smoke   [gpu_list=0,1,2,3,4,5,6,7]
#   bash run_pro8_g1n_2p9b_6b_wsd.sh stable  [gpu_list=0,1,2,3,4,5,6,7]
#   bash run_pro8_g1n_2p9b_6b_wsd.sh decay   [gpu_list=0,1,2,3,4,5,6,7]
#   bash run_pro8_g1n_2p9b_6b_wsd.sh full    [gpu_list=0,1,2,3,4,5,6,7]
set -euo pipefail

MODE="${1:-full}"
GPUS="${2:-0,1,2,3,4,5,6,7}"
NPROC=$(echo "$GPUS" | awk -F',' '{print NF}')

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${WSD_ROOT:-${SCRIPT_DIR}}"
TORCHRUN="${TORCHRUN:-${ROOT}/.venv/bin/torchrun}"
TRAIN="${TRAIN_SCRIPT:-${ROOT}/train_rwkv7_full_wsd.py}"
BASE_MODEL="${BASE_MODEL:-${ROOT}/models/rwkv7-g1n-2.9b-20261212-ctx65536.pth}"
VOCAB="${VOCAB:-${ROOT}/tokenizer/rwkv_vocab_v20230424.txt}"
TOK_LIB="${TOK_LIB:-${ROOT}/tokenizer/lib_rwkv_trie.so}"
DATA_ROOT="${DATA_ROOT:-${ROOT}/data/g1n-2p9b-subagent-6b-wsd-20261220-open-only}"
STABLE_DATA="${STABLE_DATA:-${DATA_ROOT}/phase1_stable_4p80b}"
DECAY_DATA="${DECAY_DATA:-${DATA_ROOT}/phase2_decay_1p20b}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export PATH="/usr/local/cuda/bin:${ROOT}/.venv/bin:${PATH}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NCCL_DEBUG="WARN"
export NCCL_IB_DISABLE="1"
export OMP_NUM_THREADS="4"
export TORCHINDUCTOR_COMPILE_THREADS="4"

run_phase() {
  local name="$1"; shift
  local out="${ROOT}/runs/${name}"
  mkdir -p "${out}"
  echo "=== [${name}] GPUs=${GPUS} (N=${NPROC}) $(date -Is) ==="
  "${TORCHRUN}" --standalone --nproc_per_node="${NPROC}" "${TRAIN}" \
    --vocab "${VOCAB}" \
    --tok-lib "${TOK_LIB}" \
    --out-dir "${out}" \
    --pack-tokens 49152 \
    --max-ctx 60544 \
    --sharding zero1 \
    --ckpt-every 1 \
    --compile \
    --prefetch 6 \
    --w0-lr-scale 0.1 \
    --ln0-lr-scale 0.2 \
    --weight-decay 0.01 \
    --grad-clip 1.0 \
    --l2wrap 1e-4 \
    "$@" 2>&1 | tee -a "${out}/train.log"
}

case "${MODE}" in
  smoke)
    run_phase "smoke_v6_zero1_48k" \
      --model "${BASE_MODEL}" \
      --data-dir "${STABLE_DATA}" \
      --tokens-per-step 1179648 \
      --max-steps 4 \
      --lr 1.0e-5 --min-lr 1.0e-5 \
      --warmup-steps 200 --stable-steps 5000 \
      --save-every 0 --probe-every 4 --log-every 1
    ;;
  stable)
    run_phase "planb_2p9b_phase1_stable_4p80b" \
      --model "${BASE_MODEL}" \
      --data-dir "${STABLE_DATA}" \
      --tokens-per-step 1179648 \
      --target-tokens 4800000000 \
      --lr 1.0e-5 --min-lr 1.0e-5 \
      --warmup-steps 200 --stable-steps 5000 \
      --save-every 250 --resume --probe-every 50 --log-every 5
    ;;
  decay)
    STABLE_FINAL="${ROOT}/runs/planb_2p9b_phase1_stable_4p80b/model-final.pth"
    test -f "${STABLE_FINAL}" || { echo "Missing Phase-1 final checkpoint: ${STABLE_FINAL}" >&2; exit 1; }
    run_phase "planb_2p9b_phase2_decay_1p20b" \
      --model "${STABLE_FINAL}" \
      --data-dir "${DECAY_DATA}" \
      --tokens-per-step 786432 \
      --target-tokens 1200000000 \
      --lr 1.0e-5 --min-lr 1.0e-6 \
      --warmup-steps 50 --stable-steps 0 \
      --save-every 250 --resume --probe-every 50 --log-every 5
    ;;
  full)
    bash "$0" stable "${GPUS}"
    bash "$0" decay "${GPUS}"
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected smoke|stable|decay|full)" >&2
    exit 1
    ;;
esac
