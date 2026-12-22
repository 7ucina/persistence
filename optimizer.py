"""Moonlight Muon + AdamW hybrid optimizer and Warmup-Stable-Decay (WSD) schedule."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization in bfloat16."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.to(torch.bfloat16)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


class MoonlightMuon(torch.optim.Optimizer):
    """Muon optimizer with Moonlight RMS-matched scaling (0.2 * sqrt(max(A, B))) and decoupled WD."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        compile_ns: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)
        self._ns_fn = torch.compile(zeropower_via_newtonschulz5) if compile_ns else zeropower_via_newtonschulz5
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"MoonlightMuon only accepts 2D parameters, got shape {tuple(p.shape)}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g, dtype=torch.float32)

                buf = state["momentum_buffer"]
                g_f32 = g.float()
                buf.mul_(mu).add_(g_f32)
                m = g_f32.add(buf, alpha=mu) if nesterov else buf
                o = self._ns_fn(m, steps=ns_steps).to(p.dtype)

                scale = 0.2 * math.sqrt(max(p.shape))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(o, alpha=-lr * scale)

        return loss


class HybridMuonAdamW:
    """Unified wrapper managing Muon (2D block weights) + AdamW (tok_emb, lm_head, 1D norms)."""

    def __init__(
        self,
        muon: MoonlightMuon,
        adamw: torch.optim.AdamW,
        param_counts: dict[str, int],
    ) -> None:
        self.muon = muon
        self.adamw = adamw
        self.param_counts = param_counts

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.muon.step()
        self.adamw.step()

    def set_lr(self, lr: float) -> None:
        for g in self.muon.param_groups:
            g["lr"] = lr
        for g in self.adamw.param_groups:
            g["lr"] = lr


def build_muon_adamw(
    model: nn.Module,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    compile_ns: bool = True,
    device_type: str = "cuda",
) -> HybridMuonAdamW:
    """Partition parameters (2D block weights -> Muon; I/O tables & 1D norms -> AdamW) and build optimizer."""
    muon_params: list[nn.Parameter] = []
    adamw_io_2d: list[nn.Parameter] = []
    adamw_nonmatrix: list[nn.Parameter] = []

    seen_ids: set[int] = set()
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    for name, p in trainable:
        if id(p) in seen_ids:
            raise AssertionError(f"Duplicate/tied parameter detected ({name}); untied embeddings are required.")
        seen_ids.add(id(p))

        clean = name.removeprefix("_orig_mod.")
        is_io = clean.startswith("tok_emb") or clean.startswith("lm_head")
        is_block = clean.startswith("blocks.")

        if p.ndim == 2 and is_block and not is_io:
            muon_params.append(p)
        elif p.ndim == 2:
            adamw_io_2d.append(p)
        else:
            adamw_nonmatrix.append(p)

    assert len(muon_params) + len(adamw_io_2d) + len(adamw_nonmatrix) == len(trainable)

    muon = MoonlightMuon(
        muon_params,
        lr=lr,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        weight_decay=weight_decay,
        compile_ns=compile_ns,
    )
    adamw = torch.optim.AdamW(
        [
            {"params": adamw_io_2d, "weight_decay": 0.0},
            {"params": adamw_nonmatrix, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device_type == "cuda"),
    )
    counts = {
        "muon_params": sum(p.numel() for p in muon_params),
        "adamw_io_2d_params": sum(p.numel() for p in adamw_io_2d),
        "adamw_nodecay_params": sum(p.numel() for p in adamw_nonmatrix),
        "total_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    assert counts["muon_params"] + counts["adamw_io_2d_params"] + counts["adamw_nodecay_params"] == counts["total_params"]
    return HybridMuonAdamW(muon=muon, adamw=adamw, param_counts=counts)


def get_wsd_lr(
    step: int, total_steps: int, peak_lr: float, warmup_steps: int = 150, min_lr_ratio: float = 0.0
) -> float:
    """Warmup-Stable-Decay LR schedule: linear warmup -> 80% stable -> 20% linear decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    if progress < 0.8:
        return peak_lr
    decay_prog = (progress - 0.8) / 0.2
    return peak_lr * (1.0 - decay_prog * (1.0 - min_lr_ratio))
