"""Unified trainer for the matched L=4, d=128, W=8 (~857K) Looped SWA reference pair.

Both modes share the exact same L=4, d=128, H=4, d_ff=384, W=8 backbone and P_max=192 task:
  - Block-Recurrent champion (`--mode block_recurrent`):
      B_blk=48, <BOB> token, constant K=4 (16 eff layers), 3,500 steps WSD (B=128, lr=3e-3)
  - Parallel baseline (`--mode parallel`):
      No <BOB>, Stage 1: 3,500 steps WSD at K=16 (B=64x2=128, lr=1.5e-3)
      + Stage 2 phase-lock fine-tune: 1,000 steps WSD at K=24 (B=64, lr=1e-3)

Example usage:
  python train.py --mode block_recurrent --device cuda:0
  python train.py --mode parallel --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from data import CopyPasteTask, make_eval_batch, sample_train_batch
from model import (
    BlockRecurrentPass,
    LoopedSWAConfig,
    LoopedSWATransformer,
    ParallelDensePass,
    ParallelLinearPass,
    build_block_swa_masks,
    precompute_rope_freqs,
)
from optimizer import build_muon_adamw, get_wsd_lr


def verify_model_sanity(model: LoopedSWATransformer, device: torch.device) -> None:
    """Verify FP64 numerical equivalence, strict causality, and multi-block reach."""
    cfg = model.cfg
    m64 = LoopedSWATransformer(cfg).to(device).double().eval()
    m64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})

    if not cfg.is_block_recurrent:
        x_idx, _, _ = make_eval_batch(2, 64, seed=42)
        x_idx = x_idx.to(device)
        t_orig = x_idx.size(1)
        if cfg.bob_token_id is not None:
            assert cfg.bob_stride is not None
            t_rope = ((t_orig + cfg.bob_stride - 1) // cfg.bob_stride) * (cfg.bob_stride + 1)
        else:
            t_rope = t_orig
        cos, sin = precompute_rope_freqs(cfg.head_dim, t_rope, cfg.rope_theta, device=device)
        cos, sin = cos.double(), sin.double()
        pass64 = ParallelLinearPass(m64)
        with torch.no_grad():
            ref = m64(x_idx)
            got = m64.lm_head(m64.forward_parallel_linear(x_idx, pass64, cfg.n_loops, cos, sin))
            diff = (ref - got).abs().max().item()
        assert diff < 1e-3, f"O(T*W) parallel pass mismatch vs dense SDPA: {diff}"
        print(f"[PASS] Parallel O(T*W) SWA fp64 equivalence (K={cfg.n_loops}): max_diff={diff:.2e}", flush=True)
    else:
        assert cfg.block_size is not None
        bs = cfg.block_size
        bob_id = cfg.bob_token_id
        m_eff = bs + (1 if bob_id is not None else 0)
        m_first, m_next = build_block_swa_masks(m_eff, cfg.window_size, device)
        bp64 = BlockRecurrentPass(m64)

        n_blks = max(2, min(4, math.ceil(96 / bs)))
        t_long = bs * n_blks
        cos, sin = precompute_rope_freqs(cfg.head_dim, m_eff * n_blks, cfg.rope_theta, device=device)
        cos, sin = cos.double(), sin.double()

        embs = torch.randn((1, t_long, cfg.d_model), device=device, dtype=torch.float64, requires_grad=True)
        bob_e = m64.tok_emb.weight[bob_id].view(1, 1, -1) if bob_id is not None else None
        pad_w = cfg.window_size - 1
        kc = torch.zeros((cfg.n_layers, 1, cfg.n_heads, pad_w, cfg.head_dim), device=device, dtype=torch.float64)
        vc = torch.zeros_like(kc)

        zs = []
        for bi in range(n_blks):
            eb_real = embs[:, bi * bs : (bi + 1) * bs, :]
            eb = torch.cat((bob_e, eb_real), dim=1) if bob_e is not None else eb_real
            mk = m_first if bi == 0 else m_next
            zc = eb
            for p in range(cfg.n_loops):
                xc = eb if p == 0 else (zc + eb)
                zc, kn, vn = bp64(xc, cos[bi * m_eff : (bi + 1) * m_eff], sin[bi * m_eff : (bi + 1) * m_eff], kc, vc, mk)
            kc, vc = kn, vn
            zs.append(zc[:, 1:, :] if bob_e is not None else zc)
        z_all = torch.cat(zs, dim=1)

        g_mid = torch.autograd.grad(z_all[0, bs - 1].sum(), embs, retain_graph=True)[0]
        future_grad = g_mid[0, bs:].abs().max().item()
        assert future_grad == 0.0, f"Future gradient leak: {future_grad}"

        g_end = torch.autograd.grad(z_all[0, t_long - 1].sum(), embs)[0]
        reach = g_end[0, 0].abs().max().item()
        assert reach > 0.0, f"Block-recurrent failed to propagate across {n_blks} blocks"
        print(
            f"[PASS] Block-Recurrent sanity (B_blk={bs}, m_eff={m_eff}, K={cfg.n_loops}, W={cfg.window_size}): "
            f"future_grad={future_grad:.1e}, grad(t={t_long-1}<-0)={reach:.2e}",
            flush=True,
        )


@torch.no_grad()
def quick_eval(
    model: LoopedSWATransformer,
    pass_fn,
    pad_lens: list[int],
    n_loops_eval: int,
    device: torch.device,
    n_samples: int = 64,
    batch_size: int = 64,
) -> dict[int, tuple[float, float]]:
    """Fast progress evaluation returning {pad_len: (tok_acc_pct, exact_acc_pct)}."""
    model.eval()
    cfg = model.cfg
    use_amp = device.type == "cuda"
    results: dict[int, tuple[float, float]] = {}

    if cfg.is_block_recurrent:
        assert cfg.block_size is not None
        m_eff = cfg.block_size + (1 if cfg.bob_token_id is not None else 0)
        max_blks = (max(pad_lens) + 20 + cfg.block_size - 1) // cfg.block_size
        cos, sin = precompute_rope_freqs(cfg.head_dim, max_blks * m_eff, cfg.rope_theta, device=device)
        m_first, m_next = build_block_swa_masks(m_eff, cfg.window_size, device)

    for p in pad_lens:
        vx, vy, ps = make_eval_batch(n_samples, p)
        tok_ok, ex_ok = 0, 0
        for s in range(0, n_samples, batch_size):
            xb = vx[s : s + batch_size].to(device)
            yb = vy[s : s + batch_size].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if cfg.is_block_recurrent:
                    z = model.forward_block_recurrent(xb, pass_fn, cos, sin, m_first, m_next)
                    lg = model.lm_head(z[:, ps : ps + 9, :]).float()
                else:
                    n_lp = n_loops_eval if p <= 192 else max(64, ((p + 63) // 8 + 15) // 16 * 16)
                    t_orig = xb.size(1)
                    if cfg.bob_token_id is not None:
                        assert cfg.bob_stride is not None
                        t_rope = ((t_orig + cfg.bob_stride - 1) // cfg.bob_stride) * (cfg.bob_stride + 1)
                    else:
                        t_rope = t_orig
                    c_p, s_p = precompute_rope_freqs(cfg.head_dim, t_rope, cfg.rope_theta, device=device)
                    z = model.forward_parallel_linear(xb, pass_fn, n_lp, c_p, s_p)
                    lg = model.lm_head(z[:, ps : ps + 9, :]).float()
            tok_ok += (lg[:, :8].argmax(-1) == yb[:, ps : ps + 8]).sum().item()
            ex_ok += (lg.argmax(-1) == yb[:, ps : ps + 9]).all(-1).sum().item()
        results[p] = (tok_ok / (n_samples * 8) * 100.0, ex_ok / n_samples * 100.0)

    model.train()
    return results


def run_stage(
    model: LoopedSWATransformer,
    task: CopyPasteTask,
    stage_label: str,
    n_loops: int,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    warmup_steps: int,
    eval_every: int,
    seed: int,
    use_compile: bool,
    device: torch.device,
) -> tuple[dict[str, int], float]:
    """Run one WSD training stage (used for Block-Recurrent and for Parallel Stage 1 & Stage 2)."""
    cfg = model.cfg
    cfg.n_loops = n_loops
    t_in = task.total_len - 1

    if cfg.is_block_recurrent:
        assert cfg.block_size is not None
        bp_mod = BlockRecurrentPass(model)
        pass_train = torch.compile(bp_mod) if use_compile else bp_mod
        pass_eval = torch.compile(BlockRecurrentPass(model), dynamic=True) if use_compile else bp_mod
        m_eff = cfg.block_size + (1 if cfg.bob_token_id is not None else 0)
        n_blocks_tr = (t_in + cfg.block_size - 1) // cfg.block_size
        cos_tr, sin_tr = precompute_rope_freqs(cfg.head_dim, n_blocks_tr * m_eff, cfg.rope_theta, device=device)
        m_first_tr, m_next_tr = build_block_swa_masks(m_eff, cfg.window_size, device)
    else:
        dp_mod = ParallelDensePass(model)
        lp_mod = ParallelLinearPass(model)
        pass_train = torch.compile(dp_mod) if use_compile else dp_mod
        pass_eval = torch.compile(lp_mod, dynamic=True) if use_compile else lp_mod
        cos_tr = sin_tr = m_first_tr = m_next_tr = None

    opt = build_muon_adamw(model, lr=lr, weight_decay=0.01, compile_ns=use_compile, device_type=device.type)
    print(
        f"[{stage_label}] L={cfg.n_layers} d={cfg.d_model} W={cfg.window_size} K={n_loops} "
        f"B_blk={cfg.block_size} bob={cfg.bob_token_id} | B={batch_size}x{grad_accum}={batch_size*grad_accum} "
        f"steps={steps} lr={lr} compile={use_compile} params={opt.param_counts}",
        flush=True,
    )

    gen = torch.Generator(device=device).manual_seed(seed)
    use_amp = device.type == "cuda"
    t0 = time.perf_counter()
    model.train()

    for step in range(1, steps + 1):
        cur_lr = get_wsd_lr(step - 1, steps, lr, warmup_steps=warmup_steps, min_lr_ratio=0.0)
        opt.set_lr(cur_lr)

        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(grad_accum):
            x_idx, y_idx = sample_train_batch(batch_size, task, device, generator=gen)
            y_flat = y_idx.reshape(-1)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if cfg.is_block_recurrent:
                    all_zs = model.forward_block_recurrent(
                        x_idx, pass_train, cos_tr, sin_tr, m_first_tr, m_next_tr, n_loops=n_loops, return_all_loops=True
                    )
                    losses = [
                        F.cross_entropy(model.lm_head(z_p).float().reshape(-1, cfg.vocab_size), y_flat, ignore_index=-100)
                        for z_p in all_zs
                    ]
                else:
                    all_logits = model(x_idx, n_loops=n_loops, return_all_loops=True, pass_fn=pass_train)
                    losses = [
                        F.cross_entropy(lg.float().reshape(-1, cfg.vocab_size), y_flat, ignore_index=-100)
                        for lg in all_logits
                    ]
                micro_loss = torch.stack(losses).mean()
            (micro_loss / grad_accum).backward()
            loss_val += micro_loss.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % eval_every == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            ev_pads = [0, 32, 64, 128, 192, 512]
            ev = quick_eval(model, pass_eval, ev_pads, n_loops, device)
            summary = " ".join(f"P{p}={ev[p][0]:5.1f}/{ev[p][1]:5.1f}" for p in ev_pads)
            print(
                f"  step {step:4d}/{steps} ({elapsed:6.1f}s) lr={cur_lr:.2e} loss={loss_val:.4f} | {summary}",
                flush=True,
            )

    return opt.param_counts, time.perf_counter() - t0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train matched L=4 d=128 Parallel or Block-Recurrent Looped SWA.")
    ap.add_argument("--mode", choices=["parallel", "block_recurrent"], required=True)
    ap.add_argument("--name", default=None, help="Output checkpoint stem.")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "checkpoints"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=3500, help="Primary stage WSD steps (default: 3500).")
    ap.add_argument("--stage2-steps", type=int, default=None, help="Parallel Stage-2 K=24 phase-lock steps (default: 1000 for parallel, 0 for block_recurrent).")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    use_compile = args.compile and (device.type == "cuda")
    task = CopyPasteTask(num_data_tokens=10, seq_len=8, max_pad=192)
    t_in = task.total_len - 1
    stride = 48

    if args.mode == "parallel":
        run_name = args.name or "parallel_L4_d128_W8"
        batch_size = args.batch_size or 64
        grad_accum = args.grad_accum or 2
        lr = args.lr if args.lr is not None else 1.5e-3
        stage2_steps = 1000 if args.stage2_steps is None else args.stage2_steps
        cfg = LoopedSWAConfig(
            vocab_size=task.base_vocab_size,
            d_model=128,
            n_layers=4,
            n_heads=4,
            window_size=8,
            n_loops=16,
            block_size=None,
            bob_token_id=None,
            bob_stride=None,
            max_seq_len=max(task.total_len, 256),
        )
    else:
        run_name = args.name or "block_recurrent_L4_d128_W8_B48_K4_bob"
        batch_size = args.batch_size or 128
        grad_accum = args.grad_accum or 1
        lr = args.lr if args.lr is not None else 3e-3
        stage2_steps = 0
        bob_id = task.base_vocab_size
        n_blocks_tr = (t_in + stride - 1) // stride
        cfg = LoopedSWAConfig(
            vocab_size=task.base_vocab_size + 1,
            d_model=128,
            n_layers=4,
            n_heads=4,
            window_size=8,
            n_loops=4,
            block_size=stride,
            bob_token_id=bob_id,
            bob_stride=stride,
            max_seq_len=max(n_blocks_tr * (stride + 1), 256),
        )

    model = LoopedSWATransformer(cfg).to(device)
    verify_model_sanity(model, device)

    param_counts, t1 = run_stage(
        model=model,
        task=task,
        stage_label=f"{run_name} Stage 1",
        n_loops=cfg.n_loops,
        steps=args.steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        warmup_steps=args.warmup_steps,
        eval_every=args.eval_every,
        seed=args.seed + 1000,
        use_compile=use_compile,
        device=device,
    )

    t2 = 0.0
    if args.mode == "parallel" and stage2_steps > 0:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        # Stage 2: K=24 post-arrival phase-lock fine-tune (B_eff=64 via 32x2 for <4 GB VRAM)
        param_counts, t2 = run_stage(
            model=model,
            task=task,
            stage_label=f"{run_name} Stage 2 (K=24 phase-lock)",
            n_loops=24,
            steps=stage2_steps,
            batch_size=32,
            grad_accum=2,
            lr=1e-3,
            warmup_steps=min(50, max(1, stage2_steps // 20)),
            eval_every=min(200, stage2_steps),
            seed=args.seed + 2000,
            use_compile=use_compile,
            device=device,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{run_name}.pt"
    meta_path = out_dir / f"{run_name}.json"

    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_path)
    meta = {
        "name": run_name,
        "mode": args.mode,
        "config": asdict(cfg),
        "params": param_counts,
        "train": {
            "stage1_steps": args.steps,
            "stage2_k24_steps": stage2_steps,
            "batch_size": batch_size * grad_accum,
            "lr": lr,
            "schedule": "wsd",
            "max_pad": task.max_pad,
            "seed": args.seed,
            "compile": use_compile,
            "total_elapsed_s": round(t1 + t2, 1),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {ckpt_path} and {meta_path} (total {t1 + t2:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
