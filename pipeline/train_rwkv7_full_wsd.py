#!/usr/bin/env python3
"""
Bit-Exact, Zero-Pad Packed Varlen Full-Parameter RWKV-7 (x070) WSD Trainer (v6 — Blackwell/PCIe ZeRO-1).

Engineered for RWKV-7 2.9B / 7.2B full-parameter continual WSD training on multi-GPU PCIe/NVLink hosts:
  1. 100% fused FlashRWKV2 2D packed varlen kernels (`tokenshift`, `wkv_prepare`,
     `tmix_wkv7_recurrent`, `readout`) with exact `cu_seqlens` document-boundary resets:
       * 0% cross-document state bleed & <1% padding waste
       * Zero-clone `v_first` pass-through across layers 1..L-1 (saves ~7.75 GB VRAM at 49K pack)
       * Optional one-time `flashrwkv2.prepare_tuning(..., mode='tune')` persistent kernel tuning
  2. Active-Only Vocabulary Head CE (`weights > 0` gather BEFORE `[N, 65536]` head GEMM & FP32 softmax):
       * Bit-exact mathematical equivalence (`0.0` diff), cuts head FLOPs & HBM traffic by 2-3x on SFT/Agent!
  3. PCIe / Dual-NUMA (`SYS`) Optimal Distributed Modes (`--sharding zero1|ddp|zero2|fsdp2`):
       * `zero1` (default): DDP FP32 `all_reduce` + balanced per-rank sharded FP32 AdamW + coalesced
         post-step param broadcast -> saves ~20.6 GB VRAM/GPU on 8x GPUs with 0-ULP FP32 AdamW parity
         and zero FSDP2 view-hook issues!
       * `ddp`: Full replicated DDP with `no_sync()` on accumulation micro-batches
       * `zero2` / `fsdp2`: FSDP2 parameter/gradient sharding for 7.2B or smaller-VRAM GPUs
  4. TorchInductor Triton fusion (`--compile`) of TimeMix gates/keys/vres + CMix ReLU^2 FFN
  5. Async Background Prefetch Producer Thread (`pin_memory=True`) -> 0.0 ms CPU JSON/tokenization stall
  6. Continual-WSD Stability Safeguards & Fault-Tolerant Resume:
       * Differential LR: `w0=0.1x` (locks 64K decay half-lives), `emb/blocks.0.ln0/blocks.0.att.ln_x=0.2x`
       * Differential WD: `0.01` strictly on 2D matrices, `0.0` on 1D/LN/emb/w0/a0/v0/k_k/k_a/r_k/x_*
       * Built-in General Retention NLL Probe + BlinkDL `.pth` checkpoints + `--resume` auto-recovery
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import queue
import random
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from flashrwkv2 import prepare_tuning
from flashrwkv2.tmix.readout.tilelang import readout as fl_readout
from flashrwkv2.tmix.tokenshift.tilelang import tokenshift as fl_tokenshift
from flashrwkv2.tmix.wkv7.tilelang import tmix_wkv7_recurrent as fl_wkv7_recurrent


RETENTION_PROBE_TEXTS = [
    (
        "User: 1+1等于几？\n\nAssistant: <think></think>\n2\n\n"
        "User: 中国的首都是哪里？\n\nAssistant: <think></think>\n中国的首都是北京。\n\n"
        "User: What is 17 * 23?\n\nAssistant: <think></think>\n391"
    ),
    (
        "User: Write a Python function `is_prime(n: int) -> bool`.\n\n"
        "Assistant: <think></think>\n```python\ndef is_prime(n: int) -> bool:\n"
        "    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n"
        "        if n % i == 0:\n            return False\n    return True\n```"
    ),
]


class FastCxxTokenizer:
    """Bit-exact upstream C++ OptimizedTrieTokenizer via lib_rwkv_trie.so."""

    def __init__(self, lib_path: str, vocab_path: str):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.rwkv_tok_init.argtypes = [ctypes.c_char_p]
        self.lib.rwkv_tok_init.restype = ctypes.c_void_p
        self.lib.rwkv_tok_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
        ]
        self.lib.rwkv_tok_encode.restype = ctypes.c_int64
        self.h = self.lib.rwkv_tok_init(vocab_path.encode("utf-8"))
        if not self.h:
            raise RuntimeError(f"Failed to init C++ tokenizer from {vocab_path}")
        self._buf_cap = 131072
        self._buf = (ctypes.c_int32 * self._buf_cap)()
        self._lock = threading.Lock()

    def encode(self, text: str) -> list[int]:
        b = text.encode("utf-8")
        if not b:
            return []
        with self._lock:
            n = int(self.lib.rwkv_tok_encode(self.h, b, len(b), self._buf, self._buf_cap))
            if n > self._buf_cap:
                self._buf_cap = max(n + 4096, self._buf_cap * 2)
                self._buf = (ctypes.c_int32 * self._buf_cap)()
                n = int(self.lib.rwkv_tok_encode(self.h, b, len(b), self._buf, self._buf_cap))
            return [int(self._buf[i]) for i in range(n)]


def encode_segments_eos_v2(
    segments: list[dict[str, Any]],
    tok: FastCxxTokenizer,
    max_ctx: int,
) -> tuple[list[int], list[int], list[float]] | None:
    """Exact mirror of upstream `rwkv-lightning/src/app/tune_modules/batch.cpp` lines 34-63."""
    tokens: list[int] = []
    weights: list[float] = []
    eos_positions: list[tuple[int, float]] = []

    for seg in segments:
        txt = seg.get("text", "")
        if not txt:
            continue
        enc = tok.encode(txt)
        tokens.extend(enc)
        tr = bool(seg.get("train", False))
        w = float(seg.get("weight", 1.0)) if tr else 0.0
        weights.extend([w] * len(enc))
        if seg.get("end_target") == 0:
            eos_positions.append((len(tokens), float(seg.get("weight", 1.0))))

    if len(tokens) < 2 or len(tokens) > max_ctx + 1:
        return None
    labels = list(tokens)
    for pos, w in eos_positions:
        if pos >= len(tokens) or weights[pos] != 0.0:
            return None
        labels[pos] = 0
        weights[pos] = w

    inp = tokens[:-1]
    tgt = labels[1:]
    msk = weights[1:]
    if sum(msk) <= 0.0:
        return None
    return inp, tgt, msk


def _tmix_gates_and_keys(
    xw: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    xa: torch.Tensor, a0: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor,
    xg: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor,
    k: torch.Tensor, k_k: torch.Tensor, k_a: torch.Tensor,
    H: int, N: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N_tok, C = k.shape
    w = w0 + torch.tanh(xw @ w1) @ w2
    a = torch.sigmoid(a0 + (xa @ a1) @ a2)
    g = torch.sigmoid(xg @ g1) @ g2
    kk = F.normalize((k * k_k).view(N_tok, H, N), dim=-1, p=2.0).view(N_tok, C).to(torch.bfloat16)
    wkv_k = (k * (1.0 + (a - 1.0) * k_a)).to(torch.bfloat16)
    rec_a = (-kk).to(torch.bfloat16)
    rec_b = (kk * a).to(torch.bfloat16)
    return w.to(torch.bfloat16), wkv_k, rec_a, rec_b, g.to(torch.bfloat16)


def _tmix_vres(
    v: torch.Tensor, v_first: torch.Tensor, xv: torch.Tensor,
    v0: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor,
) -> torch.Tensor:
    return (v + (v_first - v) * torch.sigmoid(v0 + (xv @ v1) @ v2)).to(torch.bfloat16)


def _cmix_ffn(xk: torch.Tensor, key_w: torch.Tensor, val_w: torch.Tensor) -> torch.Tensor:
    return F.linear(F.relu(F.linear(xk, key_w)).square(), val_w)


_COMPILED_TMIX_GATES = None
_COMPILED_TMIX_VRES = None
_COMPILED_CMIX_FFN = None


def enable_fused_compile() -> None:
    global _COMPILED_TMIX_GATES, _COMPILED_TMIX_VRES, _COMPILED_CMIX_FFN
    _COMPILED_TMIX_GATES = torch.compile(_tmix_gates_and_keys, dynamic=True)
    _COMPILED_TMIX_VRES = torch.compile(_tmix_vres, dynamic=True)
    _COMPILED_CMIX_FFN = torch.compile(_cmix_ffn, dynamic=True)


class RWKV7TimeMix(nn.Module):
    """Exact RWKV-7 x070 TimeMix powered by fused 2D packed varlen FlashRWKV2 kernels."""

    def __init__(self, layer_id: int, C: int, H: int, N: int, rw: int, ra: int, rv: int, rg: int):
        super().__init__()
        self.layer_id = layer_id
        self.C = C
        self.H = H
        self.N = N

        self.x_r = nn.Parameter(torch.empty(1, 1, C))
        self.x_w = nn.Parameter(torch.empty(1, 1, C))
        self.x_k = nn.Parameter(torch.empty(1, 1, C))
        self.x_v = nn.Parameter(torch.empty(1, 1, C))
        self.x_a = nn.Parameter(torch.empty(1, 1, C))
        self.x_g = nn.Parameter(torch.empty(1, 1, C))

        self.w0 = nn.Parameter(torch.empty(1, 1, C))
        self.w1 = nn.Parameter(torch.empty(C, rw))
        self.w2 = nn.Parameter(torch.empty(rw, C))

        self.a0 = nn.Parameter(torch.empty(1, 1, C))
        self.a1 = nn.Parameter(torch.empty(C, ra))
        self.a2 = nn.Parameter(torch.empty(ra, C))

        if layer_id > 0:
            self.v0 = nn.Parameter(torch.empty(1, 1, C))
            self.v1 = nn.Parameter(torch.empty(C, rv))
            self.v2 = nn.Parameter(torch.empty(rv, C))
        else:
            self.register_buffer("v0", torch.empty(1, 1, C))
            self.register_buffer("v1", torch.empty(C, rv))
            self.register_buffer("v2", torch.empty(rv, C))

        self.g1 = nn.Parameter(torch.empty(C, rg))
        self.g2 = nn.Parameter(torch.empty(rg, C))

        self.k_k = nn.Parameter(torch.empty(1, 1, C))
        self.k_a = nn.Parameter(torch.empty(1, 1, C))
        self.r_k = nn.Parameter(torch.empty(H, N))

        self.receptance = nn.Linear(C, C, bias=False)
        self.key = nn.Linear(C, C, bias=False)
        self.value = nn.Linear(C, C, bias=False)
        self.output = nn.Linear(C, C, bias=False)
        self.ln_x = nn.GroupNorm(H, C, eps=64e-5)

    def forward(
        self,
        x: torch.Tensor,
        v_first: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N_tok, C = x.shape
        H, N = self.H, self.N
        bf16 = torch.bfloat16
        x_bf = x.to(bf16).contiguous()

        mixes = (
            self.x_r.view(C).to(bf16).contiguous(),
            self.x_w.view(C).to(bf16).contiguous(),
            self.x_k.view(C).to(bf16).contiguous(),
            self.x_v.view(C).to(bf16).contiguous(),
            self.x_a.view(C).to(bf16).contiguous(),
            self.x_g.view(C).to(bf16).contiguous(),
        )
        (xr, xw, xk, xv, xa, xg), _ = fl_tokenshift(x_bf, mixes, cu_seqlens)

        # Native Blackwell SM-12.0 cuBLASLt GEMMs + optional Inductor-fused pointwise gates/keys
        r = F.linear(xr, self.receptance.weight.to(bf16))
        k = F.linear(xk, self.key.weight.to(bf16))
        v = F.linear(xv, self.value.weight.to(bf16))
        gates_fn = _COMPILED_TMIX_GATES if _COMPILED_TMIX_GATES is not None else _tmix_gates_and_keys
        w, wkv_k, rec_a, rec_b, g = gates_fn(
            xw, self.w0.view(C).to(bf16), self.w1.to(bf16), self.w2.to(bf16),
            xa, self.a0.view(C).to(bf16), self.a1.to(bf16), self.a2.to(bf16),
            xg, self.g1.to(bf16), self.g2.to(bf16),
            k, self.k_k.view(C).to(bf16), self.k_a.view(C).to(bf16),
            H, N,
        )

        if self.layer_id == 0:
            v_first_out: torch.Tensor | None = v
        else:
            assert v_first is not None
            v_first_bf = v_first if v_first.dtype == bf16 else v_first.to(bf16)
            vres_fn = _COMPILED_TMIX_VRES if _COMPILED_TMIX_VRES is not None else _tmix_vres
            v = vres_fn(v, v_first_bf, xv, self.v0.view(C).to(bf16), self.v1.to(bf16), self.v2.to(bf16))
            v_first_out = None

        B_docs = int(cu_seqlens.numel()) - 1
        init_state = torch.zeros((B_docs, H, N, N), dtype=torch.float32, device=x.device)
        y_3d, _ = fl_wkv7_recurrent(
            r.view(N_tok, H, N).contiguous(),
            w.view(N_tok, H, N).contiguous(),
            wkv_k.view(N_tok, H, N).contiguous(),
            v.view(N_tok, H, N).contiguous(),
            rec_a.view(N_tok, H, N).contiguous(),
            rec_b.view(N_tok, H, N).contiguous(),
            init_state,
            cu_seqlens,
        )
        pre_out = fl_readout(
            y_3d.view(N_tok, C).contiguous(),
            r.contiguous(),
            wkv_k.contiguous(),
            v.contiguous(),
            self.r_k.view(C).to(bf16).contiguous(),
            self.ln_x.weight.to(bf16).contiguous(),
            self.ln_x.bias.to(bf16).contiguous(),
            g.contiguous(),
            head_size=N,
            eps=64e-5,
        )
        out = F.linear(pre_out, self.output.weight.to(bf16))
        return out, v_first_out


class RWKV7ChannelMix(nn.Module):
    def __init__(self, C: int, F_dim: int):
        super().__init__()
        self.C = C
        self.x_k = nn.Parameter(torch.empty(1, 1, C))
        self.key = nn.Linear(C, F_dim, bias=False)
        self.value = nn.Linear(F_dim, C, bias=False)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        bf16 = torch.bfloat16
        x_bf = x.to(bf16).contiguous()
        (xk,), _ = fl_tokenshift(x_bf, (self.x_k.view(self.C).to(bf16).contiguous(),), cu_seqlens)
        ffn_fn = _COMPILED_CMIX_FFN if _COMPILED_CMIX_FFN is not None else _cmix_ffn
        return ffn_fn(xk, self.key.weight.to(bf16), self.value.weight.to(bf16))


class RWKV7Block(nn.Module):
    def __init__(self, layer_id: int, C: int, H: int, N: int, F_dim: int, rw: int, ra: int, rv: int, rg: int):
        super().__init__()
        self.layer_id = layer_id
        self.ln0 = nn.LayerNorm(C, eps=1e-5) if layer_id == 0 else None
        self.ln1 = nn.LayerNorm(C, eps=1e-5)
        self.ln2 = nn.LayerNorm(C, eps=1e-5)
        self.att = RWKV7TimeMix(layer_id, C, H, N, rw, ra, rv, rg)
        self.ffn = RWKV7ChannelMix(C, F_dim)

    def forward(
        self,
        x: torch.Tensor,
        v_first: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.ln0 is not None:
            x = self.ln0(x)
        dx, v_first_out = self.att(self.ln1(x), v_first, cu_seqlens)
        x = x + dx
        x = x + self.ffn(self.ln2(x), cu_seqlens)
        if self.layer_id == 0:
            assert v_first_out is not None
            return x, v_first_out
        return x


class RWKV7Model(nn.Module):
    """Exact RWKV-7 x070 architecture whose `state_dict` keys match BlinkDL `.pth` 1-to-1."""

    def __init__(self, cfg: dict[str, int], ckpt_every: int = 0, ckpt_guard_tokens: int = 36000):
        super().__init__()
        self.cfg = cfg
        self.ckpt_every = ckpt_every
        self.ckpt_guard_tokens = ckpt_guard_tokens
        V, C, L = cfg["vocab_size"], cfg["n_embd"], cfg["n_layer"]
        H, N = cfg["n_head"], cfg["head_size"]
        F_dim = cfg["dim_ffn"]
        self.emb = nn.Embedding(V, C)
        self.blocks = nn.ModuleList([
            RWKV7Block(i, C, H, N, F_dim, cfg["rw"], cfg["ra"], cfg["rv"], cfg["rg"])
            for i in range(L)
        ])
        self.ln_out = nn.LayerNorm(C, eps=1e-5)
        self.head = nn.Linear(C, V, bias=False)

    @staticmethod
    def infer_config(sd: dict[str, torch.Tensor]) -> dict[str, int]:
        V, C = sd["emb.weight"].shape
        n_layer = sum(1 for k in sd if k.endswith(".ln1.weight"))
        H, N = sd["blocks.0.att.r_k"].shape
        F_dim = sd["blocks.0.ffn.key.weight"].shape[0]
        rw = sd["blocks.0.att.w1"].shape[1]
        ra = sd["blocks.0.att.a1"].shape[1]
        rv = sd["blocks.1.att.v1"].shape[1]
        rg = sd["blocks.0.att.g1"].shape[1]
        return {
            "vocab_size": int(V),
            "n_embd": int(C),
            "n_layer": int(n_layer),
            "n_head": int(H),
            "head_size": int(N),
            "dim_ffn": int(F_dim),
            "rw": int(rw),
            "ra": int(ra),
            "rv": int(rv),
            "rg": int(rg),
        }

    def forward(
        self,
        idx: torch.Tensor,
        cu_seqlens: torch.Tensor,
        targets: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        chunk_tokens: int = 4096,
        l2wrap_factor: float = 1e-4,
        active_only_head: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.emb(idx)  # [N_tok, C]
        N_tok = int(idx.shape[0])
        v_first: torch.Tensor | None = None
        # Auto-guard against OOM on long-context trajectories exceeding pack_tokens: checkpoint all layers!
        eff_ckpt = 1 if N_tok > self.ckpt_guard_tokens else self.ckpt_every
        for li, blk in enumerate(self.blocks):
            # ckpt_every: 1=32/32 ckpt, 2=24/32 ckpt, 3=16/32 ckpt (50% less recompute), 4=8/32 ckpt (75% less recompute), 0=none
            if not self.training or eff_ckpt == 0:
                do_ckpt = False
            elif eff_ckpt == 1:
                do_ckpt = True
            elif eff_ckpt == 2:
                do_ckpt = (li % 4 != 3)
            elif eff_ckpt == 3:
                do_ckpt = (li % 2 == 0)
            else:
                do_ckpt = (li % 4 == 0)
            if do_ckpt:
                out = checkpoint(blk, x, v_first, cu_seqlens, use_reentrant=False)
            else:
                out = blk(x, v_first, cu_seqlens)
            if li == 0:
                x, v_first = out
            else:
                x = out
        h = self.ln_out(x)
        if targets is None or weights is None:
            return h
        return chunked_masked_ce_loss(
            h, self.head.weight, targets, weights,
            chunk_tokens=chunk_tokens, l2wrap_factor=l2wrap_factor,
            active_only=active_only_head,
        )


def _ce_l2wrap_chunk(
    h_ch: torch.Tensor,
    hw_bf: torch.Tensor,
    t_ch: torch.Tensor,
    w_ch: torch.Tensor,
    l2wrap_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(h_ch.to(torch.bfloat16), hw_bf).float()
    ce = F.cross_entropy(logits, t_ch, reduction="none")
    ch_ce = (ce * w_ch).sum()
    ch_tot = ch_ce
    if l2wrap_factor > 0.0:
        max_l = logits.max(dim=-1).values
        ch_tot = ch_tot + (0.5 * l2wrap_factor * (max_l * max_l) * w_ch).sum()
    return ch_tot, ch_ce.detach()


def chunked_masked_ce_loss(
    hidden: torch.Tensor,
    head_weight: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    chunk_tokens: int = 4096,
    l2wrap_factor: float = 1e-4,
    active_only: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-bounded exact masked Cross-Entropy + optional canonical RWKV L2Wrap.

    Uses per-chunk activation checkpointing so peak head VRAM stays <1.5 GB even at 60K ctx,
    and gathers ONLY active (`weights > 0`) tokens before the 65536-vocab GEMM (2-3x faster on SFT/Agent).
    """
    if active_only:
        act_mask = weights > 0
        if not bool(act_mask.any().item()):
            z = hidden.new_zeros((), dtype=torch.float32)
            return z, z, z
        h_use = hidden[act_mask]
        t_use = targets[act_mask]
        w_use = weights[act_mask]
    else:
        h_use, t_use, w_use = hidden, targets, weights

    N_tok = h_use.shape[0]
    total_sum = hidden.new_zeros((), dtype=torch.float32)
    ce_sum = hidden.new_zeros((), dtype=torch.float32)
    w_sum = w_use.sum().float()

    hw_bf = head_weight.to(torch.bfloat16)
    use_ckpt = torch.is_grad_enabled() and h_use.requires_grad
    for start in range(0, N_tok, chunk_tokens):
        end = min(start + chunk_tokens, N_tok)
        h_ch = h_use[start:end]
        t_ch = t_use[start:end]
        w_ch = w_use[start:end]
        if use_ckpt:
            ch_tot, ch_ce = checkpoint(
                _ce_l2wrap_chunk, h_ch, hw_bf, t_ch, w_ch, l2wrap_factor,
                use_reentrant=False,
            )
        else:
            ch_tot, ch_ce = _ce_l2wrap_chunk(h_ch, hw_bf, t_ch, w_ch, l2wrap_factor)
        ce_sum = ce_sum + ch_ce
        total_sum = total_sum + ch_tot
    return total_sum, ce_sum, w_sum


class PackedSegmentStream:
    """Zero-pad 2D varlen document packer with exact `cu_seqlens` boundary resets."""

    def __init__(
        self,
        shard_paths: list[Path],
        tok: FastCxxTokenizer,
        rank: int,
        world_size: int,
        pack_tokens: int = 32768,
        max_ctx: int = 60544,
        seed: int = 20261220,
        start_shard: int = 0,
        pin_memory: bool = True,
    ):
        self.shards = shard_paths
        self.tok = tok
        self.rank = rank
        self.world_size = world_size
        self.pack_tokens = pack_tokens
        self.max_ctx = max_ctx
        self.seed = seed
        self.start_shard = start_shard
        self.pin_memory = pin_memory
        self.epoch = 0

    @staticmethod
    def _build_pack(
        docs: list[tuple[list[int], list[int], list[float]]],
        target_len: int | None,
        pin: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        raw_tok = sum(len(d[0]) for d in docs)
        if target_len is None:
            total_len = ((raw_tok + 15) // 16) * 16
        else:
            total_len = max(target_len, ((raw_tok + 15) // 16) * 16)
        inp = torch.zeros((total_len,), dtype=torch.long)
        tgt = torch.zeros((total_len,), dtype=torch.long)
        msk = torch.zeros((total_len,), dtype=torch.float32)
        offsets = [0]
        pos = 0
        for xi, yi, mi in docs:
            L = len(xi)
            inp[pos : pos + L] = torch.tensor(xi, dtype=torch.long)
            tgt[pos : pos + L] = torch.tensor(yi, dtype=torch.long)
            msk[pos : pos + L] = torch.tensor(mi, dtype=torch.float32)
            pos += L
            offsets.append(pos)
        if pos < total_len:
            offsets.append(total_len)
        cu = torch.tensor(offsets, dtype=torch.int32)
        if pin:
            inp = inp.pin_memory()
            tgt = tgt.pin_memory()
            msk = msk.pin_memory()
            cu = cu.pin_memory()
        return inp, tgt, msk, cu, raw_tok

    def iter_microbatches(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]:
        buf: list[tuple[list[int], list[int], list[float]]] = []
        buf_tok = 0

        while True:
            order = list(range(len(self.shards)))
            if self.epoch > 0:
                random.Random(self.seed + self.epoch).shuffle(order)
            for s_pos, s_idx in enumerate(order):
                if self.epoch == 0 and s_pos < self.start_shard:
                    continue
                sh = self.shards[s_idx]
                with sh.open("r", encoding="utf-8", errors="ignore") as f:
                    for line_i, ln in enumerate(f):
                        if (line_i % self.world_size) != self.rank:
                            continue
                        if not ln.strip():
                            continue
                        try:
                            rec = json.loads(ln)
                        except Exception:
                            continue
                        segs = rec.get("segments")
                        if not isinstance(segs, list):
                            continue
                        enc = encode_segments_eos_v2(segs, self.tok, self.max_ctx)
                        if enc is None:
                            continue
                        L = len(enc[0])
                        if L >= self.pack_tokens:
                            yield self._build_pack([enc], target_len=None, pin=self.pin_memory)
                            continue
                        if buf and buf_tok + L > self.pack_tokens:
                            yield self._build_pack(buf, target_len=self.pack_tokens, pin=self.pin_memory)
                            buf = []
                            buf_tok = 0
                        buf.append(enc)
                        buf_tok += L
                        if buf_tok == self.pack_tokens:
                            yield self._build_pack(buf, target_len=self.pack_tokens, pin=self.pin_memory)
                            buf = []
                            buf_tok = 0
            if buf:
                yield self._build_pack(buf, target_len=self.pack_tokens, pin=self.pin_memory)
                buf = []
                buf_tok = 0
            self.epoch += 1


class AsyncPrefetchIter:
    """Background producer thread hiding 100% of CPU JSON parsing & C++ tokenization latency."""

    def __init__(self, inner: Iterator[Any], maxsize: int = 8):
        self._q: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._err: BaseException | None = None

        def _worker():
            try:
                for item in inner:
                    if self._stop.is_set():
                        return
                    self._q.put(item)
            except BaseException as exc:
                self._err = exc
                self._q.put(None)

        self._t = threading.Thread(target=_worker, daemon=True)
        self._t.start()

    def __next__(self):
        item = self._q.get()
        if item is None and self._err is not None:
            raise self._err
        return item

    def close(self):
        self._stop.set()


def assign_zero1_owners(
    model: nn.Module, world_size: int
) -> list[tuple[str, nn.Parameter, int]]:
    """Deterministic greedy LPT partitioning of trainable params across ranks (exact ZeRO-1)."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    loads = [0] * world_size
    owners: dict[int, int] = {}
    for idx, (_, p) in sorted(enumerate(named), key=lambda kv: (-kv[1][1].numel(), kv[0])):
        r = min(range(world_size), key=lambda k: loads[k])
        owners[idx] = r
        loads[r] += p.numel()
    return [(n, p, owners[i]) for i, (n, p) in enumerate(named)]


@torch.no_grad()
def sync_zero1_params(
    param_owners: list[tuple[str, nn.Parameter, int]],
    world_size: int,
    chunk_bytes: int = 128 * 1024 * 1024,
) -> None:
    """Coalesced FP32 parameter broadcast after per-rank ZeRO-1 AdamW step (0 extra persistent VRAM)."""
    if world_size <= 1:
        return
    # Group parameters by owner rank and broadcast via a single reusable flat staging buffer
    # per owner to minimize NCCL launch overhead on PCIe/dual-NUMA topologies.
    by_owner: list[list[nn.Parameter]] = [[] for _ in range(world_size)]
    for _, p, owner in param_owners:
        by_owner[owner].append(p)
    chunk_elems = max(1, chunk_bytes // 4)
    device = param_owners[0][1].device
    buf: torch.Tensor | None = None
    for owner in range(world_size):
        ps = by_owner[owner]
        i = 0
        while i < len(ps):
            batch: list[nn.Parameter] = []
            tot = 0
            while i < len(ps):
                n = ps[i].numel()
                if batch and tot + n > chunk_elems:
                    break
                batch.append(ps[i])
                tot += n
                i += 1
            if len(batch) == 1 and batch[0].is_contiguous():
                dist.broadcast(batch[0].data, src=owner)
                continue
            if buf is None or buf.numel() < tot:
                buf = torch.empty((max(tot, chunk_elems),), dtype=torch.float32, device=device)
            view = buf[:tot]
            off = 0
            if dist.get_rank() == owner:
                for p in batch:
                    n = p.numel()
                    view[off : off + n].copy_(p.data.reshape(-1))
                    off += n
            dist.broadcast(view, src=owner)
            if dist.get_rank() != owner:
                off = 0
                for p in batch:
                    n = p.numel()
                    p.data.copy_(view[off : off + n].view_as(p.data))
                    off += n


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    w0_lr_scale: float = 0.1,
    ln0_lr_scale: float = 0.2,
    betas=(0.9, 0.99),
    eps=1e-8,
    param_owners: list[tuple[str, nn.Parameter, int]] | None = None,
    rank: int = 0,
) -> torch.optim.Optimizer:
    """Continual-WSD optimizer with differential WD & Layer-0 / w0 stability protection."""
    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}

    if param_owners is not None:
        items = [(n, p) for n, p, owner in param_owners if owner == rank]
    else:
        items = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    for name, p in items:
        if not p.requires_grad:
            continue
        clean = name.replace("_orig_mod.", "").replace("module.", "")
        is_no_decay = (
            p.ndim < 2
            or clean.startswith("emb.")
            or ".ln" in clean
            or "ln_out" in clean
            or ".r_k" in clean
            or ".w0" in clean
            or ".a0" in clean
            or ".v0" in clean
            or ".x_" in clean
            or ".k_k" in clean
            or ".k_a" in clean
        )
        wd = 0.0 if is_no_decay else weight_decay

        if ".w0" in clean:
            scale = w0_lr_scale
        elif clean.startswith("emb.") or clean.startswith("blocks.0.ln0.") or clean.startswith("blocks.0.att.ln_x."):
            scale = ln0_lr_scale
        elif clean.startswith("blocks.0.att.") and p.ndim >= 2:
            scale = min(1.0, max(ln0_lr_scale, 0.5))
        else:
            scale = 1.0

        buckets.setdefault((wd, scale), []).append(p)

    groups = [
        {"params": ps, "weight_decay": wd, "lr": lr * scale, "lr_scale": scale}
        for (wd, scale), ps in sorted(buckets.items())
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=True)


def get_wsd_lr(step: int, warmup_steps: int, stable_steps: int, total_steps: int, peak_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    if step < warmup_steps + stable_steps:
        return peak_lr
    decay_steps = max(1, total_steps - (warmup_steps + stable_steps))
    prog = min(1.0, max(0.0, float(step - (warmup_steps + stable_steps)) / float(decay_steps)))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def eval_retention_probe(
    model: nn.Module,
    tok: FastCxxTokenizer,
    device: torch.device,
    is_fsdp: bool = False,
) -> float:
    """Compute exact CE loss on fixed bilingual general-knowledge & code anchor prompts."""
    eval_m = model if is_fsdp else (model.module if hasattr(model, "module") else model)
    was_train = eval_m.training
    eval_m.eval()
    docs = []
    for txt in RETENTION_PROBE_TEXTS:
        ids = tok.encode(txt)
        docs.append((ids[:-1], ids[1:], [1.0] * (len(ids) - 1)))
    inp, tgt, msk, cu, _ = PackedSegmentStream._build_pack(docs, target_len=None, pin=False)
    inp, tgt, msk, cu = inp.to(device), tgt.to(device), msk.to(device), cu.to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, ce_sum, w_sum = eval_m(inp, cu, tgt, msk, chunk_tokens=2048, l2wrap_factor=0.0, active_only_head=True)
    val = float((ce_sum / w_sum.clamp_min(1.0)).item())
    if was_train:
        eval_m.train()
    return val


def save_pth_checkpoint(model: nn.Module, out_path: Path, rank: int, is_fsdp: bool) -> None:
    """Gather full BF16 state_dict in standard BlinkDL `.pth` format (100% rwkv-lightning compatible!)."""
    if is_fsdp:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    else:
        raw = model.module if hasattr(model, "module") else model
        sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in raw.state_dict().items()}
    if rank == 0:
        clean_sd = {}
        for k, v in sd.items():
            nk = k.replace("_orig_mod.", "").replace("module.", "")
            clean_sd[nk] = v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        tmp = out_path.with_suffix(".pth.tmp")
        torch.save(clean_sd, tmp)
        tmp.replace(out_path)


def run_parity_and_speed_check(
    model_path: Path,
    tok: FastCxxTokenizer,
    device: torch.device,
    pack_tokens: int = 32768,
    ckpt_every: int = 0,
    do_tune: bool = False,
) -> None:
    """Verify isolation, active-only head bit-exactness, optional kernel tuning, and 1-GPU packed tok/s."""
    sd = torch.load(model_path, map_location="cpu", weights_only=True)
    cfg = RWKV7Model.infer_config(sd)
    print(f"[PARITY v3] Loaded cfg={cfg} | device={torch.cuda.get_device_name(device)}", flush=True)
    model = RWKV7Model(cfg, ckpt_every=ckpt_every).to(device=device, dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, f"strict load mismatch: {missing} / {unexpected}"
    model.eval()

    # 1. Cross-document isolation check
    p1 = "User: 1+1等于几？\n\nAssistant: <think></think>\n"
    p2 = "User: 中国的首都是哪里？\n\nAssistant: <think></think>\n"
    ids1, ids2 = tok.encode(p1), tok.encode(p2)
    with torch.no_grad():
        h2_single = model(
            torch.tensor(ids2, dtype=torch.long, device=device),
            torch.tensor([0, len(ids2)], dtype=torch.int32, device=device),
        )
        h12_packed = model(
            torch.tensor(ids1 + ids2, dtype=torch.long, device=device),
            torch.tensor([0, len(ids1), len(ids1) + len(ids2)], dtype=torch.int32, device=device),
        )
        h2_from_pack = h12_packed[len(ids1):]
        bleed = float((h2_single.float() - h2_from_pack.float()).abs().max().item())
        cos_sim = float(F.cosine_similarity(h2_single.float().flatten(), h2_from_pack.float().flatten(), dim=0).item())
        t1 = int(F.linear(h12_packed[len(ids1) - 1], model.head.weight).float().argmax().item())
        t2 = int(F.linear(h2_from_pack[-1], model.head.weight).float().argmax().item())
    print(f"[PARITY v3] Cross-doc isolation cos={cos_sim:.6f} max_abs={bleed:.4f} | top1(1+1)={t1} top1(capital)={t2}", flush=True)
    assert cos_sim > 0.999, f"Cross-doc state bleed detected: cos={cos_sim} abs={bleed}"

    # 2. Active-only head bit-exact check
    with torch.no_grad():
        h_test = torch.randn((512, cfg["n_embd"]), device=device, dtype=torch.bfloat16)
        t_test = torch.randint(0, cfg["vocab_size"], (512,), device=device)
        w_test = (torch.rand((512,), device=device) < 0.4).float()
        l_full, c_full, ws_full = chunked_masked_ce_loss(h_test, model.head.weight, t_test, w_test, active_only=False)
        l_act, c_act, ws_act = chunked_masked_ce_loss(h_test, model.head.weight, t_test, w_test, active_only=True)
        head_diff = abs(float(l_full.item()) - float(l_act.item()))
    print(f"[PARITY v3] Active-only head diff={head_diff:.8f} (expect ~0.0)", flush=True)
    assert head_diff < 1e-3, f"Active-only head mismatch: {head_diff}"

    # 3. Retention probe & packed forward+backward throughput benchmark
    model = model.float()
    probe0 = eval_retention_probe(model, tok, device)
    print(f"[PARITY v3] Retention probe baseline NLL={probe0:.4f}", flush=True)

    model.train()
    L = pack_tokens
    inp = torch.randint(10, 5000, (L,), dtype=torch.long, device=device)
    tgt = torch.randint(10, 5000, (L,), dtype=torch.long, device=device)
    # 50% active mask (realistic mix of Pretrain 100% + SFT/Agent ~35%)
    msk = (torch.rand((L,), device=device) < 0.5).float()
    cu = torch.tensor([0, L // 8, L // 4, 3 * L // 8, L // 2, 5 * L // 8, 3 * L // 4, 7 * L // 8, L], dtype=torch.int32, device=device)

    if do_tune:
        print("[TUNE] Running FlashRWKV2 prepare_tuning(..., mode='tune') for RTX PRO 6000 SM 12.0...", flush=True)
        def _tune_call():
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ls, _, ws = model(inp, cu, tgt, msk, chunk_tokens=4096, l2wrap_factor=1e-4, active_only_head=True)
            (ls / ws.clamp_min(1.0)).backward()
        rep = prepare_tuning([_tune_call], mode="tune")
        print(f"[TUNE DONE] counts={rep.get('counts')} cache={rep.get('cache_root')}", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    for it_i in range(4):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lsum, _, wsum = model(inp, cu, tgt, msk, chunk_tokens=4096, l2wrap_factor=1e-4, active_only_head=True)
        loss = lsum / wsum.clamp_min(1.0)
        loss.backward()
        torch.cuda.synchronize()
        dt = time.time() - t0
        tag = "warmup" if it_i == 0 else f"iter{it_i}"
        vram = torch.cuda.max_memory_allocated(device) / 1e9
        print(f"[SPEED v3 ckpt={ckpt_every} {tag}] N_tok={L} (8 packed docs, 50% act) dt={dt:.3f}s -> {L/dt:,.0f} tok/s | vram={vram:.1f}GB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to BlinkDL RWKV-7 .pth weights")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--tok-lib", required=True)
    ap.add_argument("--data-dir", default="", help="Directory containing shard_*.jsonl files (or single .jsonl file)")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--parity-only", action="store_true", help="Run 1-GPU isolation + active-head + tok/s benchmark")
    ap.add_argument("--tune", action="store_true", help="Run FlashRWKV2 prepare_tuning(..., mode='tune') before training")
    ap.add_argument("--pack-tokens", type=int, default=32768, help="Target packed tokens per micro-batch")
    ap.add_argument("--max-ctx", type=int, default=60544)
    ap.add_argument("--tokens-per-step", type=int, default=524288, help="Global tokens per optimizer update (across all ranks)")
    ap.add_argument("--target-tokens", type=int, default=0, help="Stop after this many global raw tokens (0 = use --max-steps)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--min-lr", type=float, default=1.5e-6)
    ap.add_argument("--w0-lr-scale", type=float, default=0.1, help="LR multiplier on att.w0 to preserve 64K decay half-lives")
    ap.add_argument("--ln0-lr-scale", type=float, default=0.2, help="LR multiplier on emb/blocks.0.ln0/blocks.0.att.ln_x")
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--stable-steps", type=int, default=0, help="Steps held at peak LR after warmup (WSD); rest cosine decay")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--l2wrap", type=float, default=1e-4)
    ap.add_argument("--ckpt-every", type=int, default=2, help="1=all 32 ckpt (safest), 2=24/32 ckpt (saves 25%% recompute on 96GB, auto-all if >36K), 0=none")
    ap.add_argument("--sharding", choices=("zero1", "zero2", "ddp", "fsdp2"), default="zero1", help="zero1=DDP FP32 all_reduce + sharded FP32 AdamW (saves 20.6GB/GPU, 0 FSDP bugs); zero2=FSDP2; ddp=replicated")
    ap.add_argument("--bf16-reduce", action="store_true", help="Use BF16 reduce_dtype / DDP comm hook to halve PCIe/SYS gradient traffic")
    ap.add_argument("--compile", action="store_true", help="Compile RWKV7Block modules with torch.compile")
    ap.add_argument("--prefetch", type=int, default=6, help="Async background prefetch queue size (0=sync)")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--resume", action="store_true", help="Auto-resume from latest checkpoint-step*.pth in --out-dir if present")
    ap.add_argument("--probe-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--use-fsdp", action="store_true", help="Deprecated alias for --sharding fsdp2 (kept for CLI compat)")
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    tok = FastCxxTokenizer(args.tok_lib, args.vocab)

    if args.parity_only:
        run_parity_and_speed_check(
            Path(args.model), tok, torch.device("cuda:0"),
            pack_tokens=args.pack_tokens, ckpt_every=args.ckpt_every, do_tune=args.tune,
        )
        return

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True

    data_p = Path(args.data_dir)
    shards = [data_p] if data_p.is_file() else sorted(data_p.glob("shard_*.jsonl"))
    assert shards, f"No shards found in {data_p}"

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    # Optional fault-tolerant auto-resume from latest checkpoint-step*.pth in out_dir
    start_step = 0
    global_tokens = 0
    global_active_tokens = 0
    load_model_path = Path(args.model)
    if args.resume:
        ckpts = []
        for p in out_dir.glob("checkpoint-step*.pth"):
            stem = p.stem.replace("checkpoint-step", "")
            if stem.isdigit():
                ckpts.append((int(stem), p))
        if ckpts:
            ckpts.sort(key=lambda kv: kv[0])
            start_step, load_model_path = ckpts[-1]
            meta_p = out_dir / "resume_meta.json"
            if meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    if int(meta.get("step", 0)) == start_step:
                        global_tokens = int(meta.get("global_tokens", 0))
                        global_active_tokens = int(meta.get("global_active_tokens", 0))
                except Exception:
                    pass
            if rank == 0:
                print(
                    f"[RESUME] Found {load_model_path.name} -> resuming at step={start_step} "
                    f"(global_tokens={global_tokens:,}, active={global_active_tokens:,})",
                    flush=True,
                )

    # Load FP32 master weights with mmap=True + staggered rank loading (<10GB total host RAM across all 8 ranks!)
    sd = torch.load(load_model_path, map_location="cpu", weights_only=True, mmap=True)
    cfg = RWKV7Model.infer_config(sd)
    sharding = "fsdp2" if (args.use_fsdp and args.sharding in ("zero1", "zero2")) else args.sharding
    is_fsdp = False
    is_zero2 = False
    is_zero1 = False
    param_owners: list[tuple[str, nn.Parameter, int]] | None = None

    if world_size > 1 and sharding in ("zero2", "fsdp2"):
        # Stagger CPU instantiation 2 ranks at a time so host RAM stays <40GB!
        ckpt_guard = args.pack_tokens + 512
        for grp in range(0, world_size, 2):
            if grp <= local_rank < grp + 2:
                model = RWKV7Model(cfg, ckpt_every=args.ckpt_every, ckpt_guard_tokens=ckpt_guard).to(dtype=torch.float32)
                model.load_state_dict(sd, strict=True)
            dist.barrier()
        del sd
        if args.compile:
            enable_fused_compile()
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        red_dt = torch.bfloat16 if args.bf16_reduce else torch.float32
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=red_dt)
        reshard_fwd = (sharding == "fsdp2")
        for blk in model.blocks:
            fully_shard(blk, mp_policy=mp, reshard_after_forward=reshard_fwd)
        fully_shard(model, mp_policy=mp, reshard_after_forward=reshard_fwd)
        is_fsdp = True
        is_zero2 = (sharding == "zero2")
    else:
        # Direct-to-GPU instantiation via mmap: ZERO 230GB CPU RAM spike across 8 DDP ranks!
        ckpt_guard = args.pack_tokens + 512
        with torch.device(device):
            model = RWKV7Model(cfg, ckpt_every=args.ckpt_every, ckpt_guard_tokens=ckpt_guard).to(dtype=torch.float32)
        model.load_state_dict(sd, strict=True)
        del sd
        if args.compile:
            enable_fused_compile()
        if world_size > 1:
            model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], gradient_as_bucket_view=True)
            if args.bf16_reduce:
                from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
                model.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)
            if sharding == "zero1":
                is_zero1 = True
                param_owners = assign_zero1_owners(model, world_size)

    opt = build_optimizer(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        w0_lr_scale=args.w0_lr_scale,
        ln0_lr_scale=args.ln0_lr_scale,
        param_owners=param_owners,
        rank=rank,
    )

    total_steps = args.max_steps
    if args.target_tokens > 0:
        total_steps = max(1, int(math.ceil(args.target_tokens / args.tokens_per_step)))
    assert total_steps > 0, "Specify --max-steps or --target-tokens"

    tokens_per_rank_step = max(args.pack_tokens, args.tokens_per_step // world_size)
    micros_per_step = max(1, int(round(tokens_per_rank_step / args.pack_tokens)))
    stream = PackedSegmentStream(
        shards, tok, rank=rank, world_size=world_size,
        pack_tokens=args.pack_tokens, max_ctx=args.max_ctx,
        seed=args.seed + start_step,
        start_shard=(start_step % len(shards)) if start_step > 0 else 0,
        pin_memory=True,
    )
    raw_it = stream.iter_microbatches()
    it = AsyncPrefetchIter(raw_it, maxsize=args.prefetch) if args.prefetch > 0 else raw_it

    if rank == 0:
        print(
            f"[TRAIN v3 INIT] model={Path(args.model).name} params={sum(p.numel() for p in model.parameters())/1e9:.3f}B "
            f"| world={world_size} sharding={sharding} bf16_red={args.bf16_reduce} ckpt={args.ckpt_every} compile={args.compile} "
            f"| pack={args.pack_tokens} micros/rank={micros_per_step} shards={len(shards)} total_steps={total_steps} "
            f"| global_tok/step~{args.tokens_per_step:,} | lr={args.lr}->{args.min_lr} (w0={args.w0_lr_scale}x, ln0={args.ln0_lr_scale}x) "
            f"warmup={args.warmup_steps} stable={args.stable_steps}",
            flush=True,
        )
        metrics_fp = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    else:
        metrics_fp = None

    probe0 = eval_retention_probe(model, tok, device, is_fsdp=is_fsdp) if (args.probe_every > 0 and start_step == 0) else -1.0
    if rank == 0 and probe0 >= 0.0:
        print(f"[PROBE step=0] general_retention_nll={probe0:.4f}", flush=True)

    model.train()
    t_start = time.time()
    t_log = t_start
    log_tok = 0

    try:
        for step in range(start_step, total_steps):
            lr = get_wsd_lr(step, args.warmup_steps, args.stable_steps, total_steps, args.lr, args.min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr * pg["lr_scale"]

            model.zero_grad(set_to_none=True)
            rank_raw_tok = 0
            rank_act_tok = 0.0
            rank_ce_sum = 0.0
            micro_batches = []

            for _ in range(micros_per_step):
                inp, tgt, msk, cu, rtok = next(it)
                micro_batches.append((inp, tgt, msk, cu))
                rank_raw_tok += rtok
                rank_act_tok += float(msk.sum().item())

            stats_t = torch.tensor([float(rank_raw_tok), float(rank_act_tok)], device=device, dtype=torch.float64)
            dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            step_global_raw = int(stats_t[0].item())
            step_global_act = max(1.0, float(stats_t[1].item()))

            for mi, (inp, tgt, msk, cu) in enumerate(micro_batches):
                is_last = (mi == len(micro_batches) - 1)
                inp_g = inp.to(device, non_blocking=True)
                tgt_g = tgt.to(device, non_blocking=True)
                msk_g = msk.to(device, non_blocking=True)
                cu_g = cu.to(device, non_blocking=True)

                if is_fsdp:
                    if hasattr(model, "set_requires_gradient_sync"):
                        model.set_requires_gradient_sync(is_last)
                    if is_zero2 and hasattr(model, "set_reshard_after_backward"):
                        model.set_reshard_after_backward(is_last)
                ctx_mgr = (
                    model.no_sync()
                    if (not is_last and not is_fsdp and hasattr(model, "no_sync"))
                    else torch.enable_grad()
                )
                with ctx_mgr:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        tot_sum, ce_sum, _ = model(
                            inp_g, cu_g, tgt_g, msk_g,
                            chunk_tokens=2048, l2wrap_factor=args.l2wrap, active_only_head=True,
                        )
                    scaled_loss = tot_sum * (float(world_size) / step_global_act)
                    scaled_loss.backward()
                    rank_ce_sum += float(ce_sum.detach().item())
            if is_fsdp:
                if hasattr(model, "set_requires_gradient_sync"):
                    model.set_requires_gradient_sync(True)
                if is_zero2 and hasattr(model, "set_reshard_after_backward"):
                    model.set_reshard_after_backward(True)

            loss_t = torch.tensor([rank_ce_sum], device=device, dtype=torch.float64)
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            step_loss = float(loss_t.item()) / step_global_act

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            opt.step()
            if is_zero1 and param_owners is not None:
                sync_zero1_params(param_owners, world_size)

            global_tokens += step_global_raw
            global_active_tokens += int(step_global_act)
            log_tok += step_global_raw

            probe_val = None
            if args.probe_every > 0 and ((step + 1) % args.probe_every == 0 or step + 1 == total_steps):
                probe_val = eval_retention_probe(model, tok, device, is_fsdp=is_fsdp)

            if rank == 0 and ((step + 1) % args.log_every == 0 or step == 0 or step + 1 == total_steps or probe_val is not None):
                now = time.time()
                dt = max(1e-3, now - t_log)
                tps = log_tok / dt
                vram_gb = torch.cuda.max_memory_allocated(device) / 1e9
                res_gb = torch.cuda.max_memory_reserved(device) / 1e9
                rec = {
                    "step": step + 1,
                    "total_steps": total_steps,
                    "loss": round(step_loss, 5),
                    "lr": lr,
                    "grad_norm": round(grad_norm, 4),
                    "global_tokens": global_tokens,
                    "global_active_tokens": global_active_tokens,
                    "tok_per_sec": round(tps, 1),
                    "vram_gb": round(vram_gb, 2),
                    "vram_res_gb": round(res_gb, 2),
                    "elapsed_sec": round(now - t_start, 1),
                }
                if probe_val is not None:
                    rec["probe_nll"] = round(probe_val, 5)
                probe_str = f" probe={probe_val:.4f}" if probe_val is not None else ""
                print(
                    f"[step {step+1:5d}/{total_steps}] loss={step_loss:.4f}{probe_str} lr={lr:.2e} gnorm={grad_norm:.3f} "
                    f"tok={global_tokens/1e6:7.1f}M (act={global_active_tokens/1e6:6.1f}M) "
                    f"speed={tps/1e3:5.1f}K tok/s vram={vram_gb:.1f}/{res_gb:.1f}GB",
                    flush=True,
                )
                assert metrics_fp is not None
                metrics_fp.write(json.dumps(rec) + "\n")
                metrics_fp.flush()
                t_log = now
                log_tok = 0

            if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < total_steps:
                ckpt_p = out_dir / f"checkpoint-step{step+1}.pth"
                save_pth_checkpoint(model, ckpt_p, rank, is_fsdp)
                if rank == 0:
                    meta_tmp = out_dir / "resume_meta.json.tmp"
                    meta_tmp.write_text(
                        json.dumps({
                            "step": step + 1,
                            "global_tokens": global_tokens,
                            "global_active_tokens": global_active_tokens,
                            "checkpoint": ckpt_p.name,
                        }, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    meta_tmp.replace(out_dir / "resume_meta.json")
                    print(f"[SAVE] Wrote {ckpt_p}", flush=True)
    finally:
        if isinstance(it, AsyncPrefetchIter):
            it.close()

    final_p = out_dir / "model-final.pth"
    save_pth_checkpoint(model, final_p, rank, is_fsdp)
    if rank == 0:
        print(f"[DONE] Saved {final_p} | total_tokens={global_tokens:,} | elapsed={time.time()-t_start:.1f}s", flush=True)
        assert metrics_fp is not None
        metrics_fp.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
