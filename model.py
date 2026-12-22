"""Distilled Looped Sliding-Window Attention Transformer.

Supports both distilled champions on the exact same minimal Transformer backbone:
  1. Parallel Looped SWA (`forward_parallel`, `CompiledParallelPass`):
     - Runs K full L-layer sliding-window passes over the whole sequence.
     - Recurrence across loops: x^(0) = E, x^(p) = final_norm(Blocks(x^(p-1))) + E.
     - Deep supervision: lm_head(z^(p)) supervised at every loop p = 0..K-1.
     - Extrapolates to arbitrary padding P by increasing test-time loops K ~ O(P / (L * W))
       -> O(T^2) inference compute, exact O(T * W) per-pass streaming memory.

  2. Block-Recurrent Looped SWA + <BOB> Token (`forward_block_recurrent`, `BlockRecurrentPass`):
     - Splits the sequence into fixed blocks of B_blk tokens, optionally prepending a
       dedicated Beginning-of-Block (<BOB>) staging token to every block (m_eff = B_blk + 1).
     - Runs a CONSTANT K loops in parallel inside each block using the same RMSNorm + E rule.
     - Carries ONLY the previous block's final-loop last (W - 1) KVs into the next block
       (pure KV-only recurrence; zero latent carry across blocks).
     - Extrapolates to unbounded padding (tested to P = 65,536 = 8,192x W) at CONSTANT K
       -> O(T) inference compute and O(W) cross-block KV memory.

Architecture defaults:
  - Untied tok_emb and lm_head, bias=False on all projections
  - Bias-free SwiGLU with separate w_gate, w_up, w_down (d_ff = round_up(8/3 * d, 64/128))
  - Pre-RMSNorm (eps=1e-6) with FP32 variance reductions
  - RoPE (FP32) and FP32/FP64 softmax attention
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_swiglu_dff(d_model: int) -> int:
    """SwiGLU hidden width: round_up(8/3 * d_model, 128 if d_model > 512 else 64)."""
    multiple = 128 if d_model > 512 else 64
    raw = math.ceil((8 * d_model) / 3)
    return ((raw + multiple - 1) // multiple) * multiple


@dataclass
class LoopedSWAConfig:
    vocab_size: int
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int | None = None
    window_size: int = 8
    n_loops: int = 4
    block_size: int | None = None      # None => parallel mode; int => block-recurrent mode
    bob_token_id: int | None = None    # Optional dedicated <BOB> token ID (supported in both modes)
    bob_stride: int | None = None      # Periodic stride for <BOB> insertion (defaults to block_size)
    max_seq_len: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.d_ff is None:
            self.d_ff = compute_swiglu_dff(self.d_model)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(f"head_dim ({self.d_model // self.n_heads}) must be even for RoPE")
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if self.bob_token_id is not None and self.bob_stride is None:
            if self.block_size is not None:
                self.bob_stride = self.block_size
            else:
                raise ValueError("bob_token_id requires bob_stride (or block_size) to be set")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def is_block_recurrent(self) -> bool:
        return self.block_size is not None


def insert_bob_tokens(idx: torch.Tensor, stride: int, bob_token_id: int) -> tuple[torch.Tensor, int, int]:
    """Pad idx (B, T) to multiple of stride and prepend bob_token_id every stride real tokens."""
    b, t_orig = idx.shape
    rem = t_orig % stride
    x_in = F.pad(idx, (0, stride - rem), value=0) if rem != 0 else idx
    n_chunks = x_in.size(1) // stride
    x_blks = x_in.view(b, n_chunks, stride)
    bob_col = torch.full((b, n_chunks, 1), bob_token_id, dtype=idx.dtype, device=idx.device)
    x_aug = torch.cat((bob_col, x_blks), dim=2).reshape(b, n_chunks * (stride + 1))
    return x_aug, n_chunks, t_orig


def strip_bob_tokens(z_aug: torch.Tensor, stride: int, n_chunks: int, t_orig: int) -> torch.Tensor:
    """Remove periodic <BOB> slots (offset 0 of each chunk) and trim back to t_orig."""
    b, _, d = z_aug.shape
    return z_aug.view(b, n_chunks, stride + 1, d)[:, :, 1:, :].reshape(b, n_chunks * stride, d)[:, :t_orig, :]


class RMSNorm(nn.Module):
    """Pre-RMSNorm with FP32 variance reduction and no bias."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x_acc = x.to(acc_dtype)
        inv_rms = torch.rsqrt(x_acc.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_acc * inv_rms).to(x.dtype) * self.weight


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x of shape (B, H, T, head_dim) in FP32 (or FP64 during double tests)."""
    t = x.shape[2]
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    cos_t = cos[:t].to(acc_dtype).unsqueeze(0).unsqueeze(0)
    sin_t = sin[:t].to(acc_dtype).unsqueeze(0).unsqueeze(0)
    x_acc = x.to(acc_dtype)
    x1, x2 = x_acc[..., ::2], x_acc[..., 1::2]
    out1 = x1 * cos_t - x2 * sin_t
    out2 = x1 * sin_t + x2 * cos_t
    return torch.stack((out1, out2), dim=-1).flatten(-2).to(x.dtype)


def build_swa_mask(seq_len: int, window_size: int, device: torch.device | None = None) -> torch.Tensor:
    """Boolean causal sliding-window mask (1, 1, T, T): 0 <= q - k < W."""
    idx = torch.arange(seq_len, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    return ((diff >= 0) & (diff < window_size)).unsqueeze(0).unsqueeze(0)


def build_block_swa_masks(
    m_eff: int, window_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Boolean SDPA masks (1, 1, m_eff, W-1+m_eff) for block 0 (no carry) and blocks >= 1."""
    pad = window_size - 1
    q_idx = torch.arange(m_eff, device=device).unsqueeze(1)
    k_idx = torch.arange(pad + m_eff, device=device).unsqueeze(0)
    mask_next = (k_idx >= q_idx) & (k_idx <= q_idx + pad)
    mask_first = mask_next & (k_idx >= pad)
    return mask_first.unsqueeze(0).unsqueeze(0), mask_next.unsqueeze(0).unsqueeze(0)


def swa_linear_time(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window_size: int
) -> torch.Tensor:
    """Exact O(T * W) causal sliding-window attention (bit-equivalent to dense SWA mask)."""
    b, h, t, d = q.shape
    w = window_size
    pad = w - 1

    k_pad = F.pad(k, (0, 0, pad, 0))
    v_pad = F.pad(v, (0, 0, pad, 0))
    k_win = k_pad.unfold(dimension=2, size=w, step=1)  # (B, H, T, D, W)
    v_win = v_pad.unfold(dimension=2, size=w, step=1)

    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    scores = torch.einsum("bhtd,bhtdw->bhtw", q.to(acc_dtype), k_win.to(acc_dtype)) * (d ** -0.5)

    if t > 0 and pad > 0:
        t_head = min(t, pad)
        t_idx = torch.arange(t_head, device=q.device).unsqueeze(1)
        j_idx = torch.arange(w, device=q.device).unsqueeze(0)
        invalid = (t_idx - pad + j_idx) < 0
        scores[:, :, :t_head, :] = scores[:, :, :t_head, :].masked_fill(
            invalid.unsqueeze(0).unsqueeze(0), float("-inf")
        )

    attn = F.softmax(scores, dim=-1)
    return torch.einsum("bhtw,bhtdw->bhtd", attn, v_win.to(acc_dtype)).to(q.dtype)


class SlidingWindowAttention(nn.Module):
    """Multi-head causal sliding-window attention with separate bias-free Q/K/V/O projections."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def project_qkv(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.project_qkv(x, cos, sin)
        if x.dtype == torch.float64:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask[:, :, :t, :t])
        else:
            y = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=attn_mask[:, :, :t, :t]
            ).to(x.dtype)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, c))


class SwiGLU(nn.Module):
    """Bias-free SwiGLU MLP with separate w_gate, w_up, w_down projections."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Sliding-Window Transformer block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model, eps=eps)
        self.attn = SlidingWindowAttention(d_model, n_heads)
        self.mlp_norm = RMSNorm(d_model, eps=eps)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, attn_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class ParallelDensePass(nn.Module):
    """One full L-layer pass using dense causal SWA mask (fast 4-layer compiled unit for training)."""

    def __init__(self, model: LoopedSWATransformer) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for blk in self.model.blocks:
            x = blk(x, cos, sin, mask)
        return self.model.final_norm(x)


class ParallelLinearPass(nn.Module):
    """One full L-layer pass using exact O(T * W) SWA for long-sequence parallel inference."""

    def __init__(self, model: LoopedSWATransformer) -> None:
        super().__init__()
        self.model = model
        self.window_size = model.cfg.window_size

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        for blk in self.model.blocks:
            xn = blk.attn_norm(x)
            q, k, v = blk.attn.project_qkv(xn, cos, sin)
            y = swa_linear_time(q, k, v, self.window_size)
            x = x + blk.attn.o_proj(y.transpose(1, 2).contiguous().view(b, t, c))
            x = x + blk.mlp(blk.mlp_norm(x))
        return self.model.final_norm(x)


class BlockRecurrentPass(nn.Module):
    """One full L-layer SWA pass over a single block of M tokens attending to carried (W - 1) KVs."""

    def __init__(self, model: LoopedSWATransformer) -> None:
        super().__init__()
        self.model = model
        self.window_size = model.cfg.window_size

    def forward(
        self,
        x: torch.Tensor,
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        k_carry: torch.Tensor,
        v_carry: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, m, c = x.shape
        pad = self.window_size - 1
        k_next_list: list[torch.Tensor] = []
        v_next_list: list[torch.Tensor] = []

        for li, blk in enumerate(self.model.blocks):
            xn = blk.attn_norm(x)
            q, k, v = blk.attn.project_qkv(xn, cos_blk, sin_blk)
            k_full = torch.cat((k_carry[li], k), dim=2)
            v_full = torch.cat((v_carry[li], v), dim=2)

            if x.dtype == torch.float64:
                y = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)
            else:
                y = F.scaled_dot_product_attention(
                    q.float(), k_full.float(), v_full.float(), attn_mask=attn_mask
                ).to(x.dtype)

            x = x + blk.attn.o_proj(y.transpose(1, 2).contiguous().view(b, m, c))
            x = x + blk.mlp(blk.mlp_norm(x))

            if pad > 0:
                k_next_list.append(k_full[:, :, -pad:, :])
                v_next_list.append(v_full[:, :, -pad:, :])

        z_out = self.model.final_norm(x)
        if pad > 0:
            return z_out, torch.stack(k_next_list, dim=0), torch.stack(v_next_list, dim=0)
        return z_out, k_carry, v_carry


class LoopedSWATransformer(nn.Module):
    """Unified Looped Sliding-Window Transformer for Parallel & Block-Recurrent setups."""

    def __init__(self, cfg: LoopedSWAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        assert cfg.d_ff is not None

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, eps=cfg.rms_norm_eps) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        if not cfg.is_block_recurrent:
            self.register_buffer("swa_mask", build_swa_mask(cfg.max_seq_len, cfg.window_size), persistent=False)
        else:
            self.swa_mask = None

        self._init_weights()

    def _init_weights(self) -> None:
        base_std = 0.02
        resid_std = base_std / math.sqrt(2.0 * self.cfg.n_layers * self.cfg.n_loops)

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=base_std)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=base_std)

        for blk in self.blocks:
            for linear in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj, blk.mlp.w_gate, blk.mlp.w_up):
                nn.init.normal_(linear.weight, mean=0.0, std=base_std)
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.mlp.w_down.weight, mean=0.0, std=resid_std)

        for m in self.modules():
            if isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)

    def _get_parallel_buffers(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cos, sin, mask = self.rope_cos, self.rope_sin, self.swa_mask
        if seq_len > cos.size(0):
            cos, sin = precompute_rope_freqs(self.cfg.head_dim, seq_len, self.cfg.rope_theta, device=device)
        if mask is None or seq_len > mask.size(-1):
            mask = build_swa_mask(seq_len, self.cfg.window_size, device=device)
        return cos, sin, mask

    def forward(self, idx: torch.Tensor, n_loops: int | None = None, return_all_loops: bool = False, pass_fn=None):
        """Parallel Looped SWA forward (dense SWA mask; supports optional periodic <BOB> tokens)."""
        k = self.cfg.n_loops if n_loops is None else n_loops
        bob_id = self.cfg.bob_token_id
        stride = self.cfg.bob_stride
        if bob_id is not None:
            assert stride is not None
            x_in, n_chunks, t_orig = insert_bob_tokens(idx, stride, bob_id)
        else:
            x_in, n_chunks, t_orig = idx, 0, idx.size(1)

        cos, sin, mask = self._get_parallel_buffers(x_in.size(1), x_in.device)
        e = self.tok_emb(x_in)
        z = e
        all_logits: list[torch.Tensor] = []

        for p in range(k):
            x = e if p == 0 else (z + e)
            if pass_fn is not None:
                z = pass_fn(x, cos, sin, mask)
            else:
                for blk in self.blocks:
                    x = blk(x, cos, sin, mask)
                z = self.final_norm(x)
            if return_all_loops:
                z_real = strip_bob_tokens(z, stride, n_chunks, t_orig) if bob_id is not None else z
                all_logits.append(self.lm_head(z_real))

        if return_all_loops:
            return all_logits
        z_real = strip_bob_tokens(z, stride, n_chunks, t_orig) if bob_id is not None else z
        return self.lm_head(z_real)

    def forward_parallel_linear(
        self,
        idx: torch.Tensor,
        pass_fn,
        n_loops: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Exact O(T * W) per-pass Parallel Looped SWA returning post-final_norm real-token latents (B, T, D)."""
        bob_id = self.cfg.bob_token_id
        stride = self.cfg.bob_stride
        if bob_id is not None:
            assert stride is not None
            x_in, n_chunks, t_orig = insert_bob_tokens(idx, stride, bob_id)
        else:
            x_in, n_chunks, t_orig = idx, 0, idx.size(1)

        e = self.tok_emb(x_in)
        z = e
        for p in range(n_loops):
            x = e if p == 0 else (z + e)
            z = pass_fn(x, cos, sin)
        return strip_bob_tokens(z, stride, n_chunks, t_orig) if bob_id is not None else z

    def forward_block_recurrent(
        self,
        idx: torch.Tensor,
        blk_pass,
        cos_all: torch.Tensor,
        sin_all: torch.Tensor,
        mask_first: torch.Tensor,
        mask_next: torch.Tensor,
        n_loops: int | None = None,
        return_all_loops: bool = False,
    ) -> list[torch.Tensor] | torch.Tensor:
        """Block-Recurrent Looped SWA (+ optional <BOB> token) returning post-final_norm latents.

        Only the final loop's last (W - 1) KVs are carried across block boundaries.
        """
        assert self.cfg.block_size is not None
        block_size = self.cfg.block_size
        bob_id = self.cfg.bob_token_id
        k = self.cfg.n_loops if n_loops is None else n_loops
        b, t_orig = idx.shape
        device = idx.device
        pad_w = self.cfg.window_size - 1

        # Pad right to an exact multiple of block_size so every block has static shape
        rem = t_orig % block_size
        x_in = F.pad(idx, (0, block_size - rem), value=0) if rem != 0 else idx
        n_blocks = x_in.size(1) // block_size

        if bob_id is not None:
            x_blks = x_in.view(b, n_blocks, block_size)
            bob_col = torch.full((b, n_blocks, 1), bob_id, dtype=x_in.dtype, device=device)
            x_aug = torch.cat((bob_col, x_blks), dim=2).reshape(b, n_blocks * (block_size + 1))
            embs = self.tok_emb(x_aug)
            m_eff = block_size + 1
        else:
            embs = self.tok_emb(x_in)
            m_eff = block_size

        k_carry = torch.zeros(
            (self.cfg.n_layers, b, self.cfg.n_heads, pad_w, self.cfg.head_dim),
            device=device,
            dtype=embs.dtype,
        )
        v_carry = torch.zeros_like(k_carry)
        per_loop_zs: list[list[torch.Tensor]] = [[] for _ in range(k)]

        for bi in range(n_blocks):
            s_aug = bi * m_eff
            e_aug = s_aug + m_eff
            e_blk = embs[:, s_aug:e_aug, :]
            cos_b = cos_all[s_aug:e_aug]
            sin_b = sin_all[s_aug:e_aug]
            mk = mask_first if bi == 0 else mask_next

            z_cur = e_blk
            k_last, v_last = k_carry, v_carry
            for p in range(k):
                x_cur = e_blk if p == 0 else (z_cur + e_blk)
                z_cur, k_n, v_n = blk_pass(x_cur, cos_b, sin_b, k_carry, v_carry, mk)
                z_real = z_cur[:, 1:, :] if bob_id is not None else z_cur
                if return_all_loops:
                    per_loop_zs[p].append(z_real)
                if p == k - 1:
                    k_last, v_last = k_n, v_n
                    if not return_all_loops:
                        per_loop_zs[-1].append(z_real)
            k_carry, v_carry = k_last, v_last

        if return_all_loops:
            return [torch.cat(per_loop_zs[p], dim=1)[:, :t_orig, :] for p in range(k)]
        return torch.cat(per_loop_zs[-1], dim=1)[:, :t_orig, :]
