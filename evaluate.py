"""Head-to-head benchmark suite comparing the matched L=4, d=128, W=8 (~857K) reference pair:

  1. Block-Recurrent Looped SWA + <BOB> (`block_recurrent_L4_d128_W8_B48_K4_bob`, 857K params):
       B_blk=48, <BOB> token, constant K=4 (16 eff layers) -> O(T) compute, O(W) KV carry.
  2. Parallel Looped SWA (`parallel_L4_d128_W8`, 857K params):
       No <BOB>, K_train=16->24, test loops scale K(P) ~ O(P) -> O(T^2) compute.

Evaluates both on the exact same 128 fixed 8-digit payloads (26.58 bits):
  - FP64 numerical equivalence & strict causality verification
  - Length extrapolation P = 0 .. 65,536 (up to 8,192x W, 341x P_train)
  - Block-boundary straddle zoom P = 30..38
  - Full 48-phase extrapolated sweep P = 500..547
  - Fixed-point loop-depth stability for Parallel at P = 0 up to K = 1,024 (4,096 eff layers)
  - Matched B=16 wall-clock latency scaling O(T) vs O(T^2)

Writes structured results to results/benchmark_results.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import make_eval_batch
from model import (
    BlockRecurrentPass,
    LoopedSWAConfig,
    LoopedSWATransformer,
    ParallelLinearPass,
    build_block_swa_masks,
    precompute_rope_freqs,
)
from train import verify_model_sanity


def load_champion(ckpt_dir: Path, stem: str, device: torch.device) -> tuple[LoopedSWATransformer, dict]:
    meta = json.loads((ckpt_dir / f"{stem}.json").read_text())
    cfg = LoopedSWAConfig(**meta["config"])
    model = LoopedSWATransformer(cfg).to(device).eval()
    sd = torch.load(ckpt_dir / f"{stem}.pt", map_location=device, weights_only=True)
    model.load_state_dict(sd)
    return model, meta


def parallel_loops_for_pad(pad_len: int) -> int:
    """Loop count K(P) for Parallel L=4 d=128 W=8 so the wavefront comfortably clears copy distance 9+P."""
    if pad_len <= 192:
        return 24
    # Empirical wave velocity > 13 tok/loop; 8 tok/loop budget (K = P/8, min 32) guarantees arrival across all phases
    return max(32, ((pad_len + 7) // 8 + 15) // 16 * 16)


@torch.no_grad()
def eval_parallel_point(
    model: LoopedSWATransformer,
    pass_fn,
    pad_len: int,
    n_loops: int,
    n_samples: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    vx, vy, ps = make_eval_batch(n_samples, pad_len)
    cos, sin = precompute_rope_freqs(model.cfg.head_dim, vx.size(1), model.cfg.rope_theta, device=device)
    use_amp = device.type == "cuda"

    tok_ok = ex_ok = 0
    loss_sum = 0.0
    t0 = time.perf_counter()

    for s in range(0, n_samples, batch_size):
        xb = vx[s : s + batch_size].to(device)
        yb = vy[s : s + batch_size].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = model.forward_parallel_linear(xb, pass_fn, n_loops, cos, sin)
            lg = model.lm_head(z[:, ps : ps + 9, :]).float()
        tok_ok += (lg[:, :8].argmax(-1) == yb[:, ps : ps + 8]).sum().item()
        ex_ok += (lg.argmax(-1) == yb[:, ps : ps + 9]).all(-1).sum().item()
        loss_sum += F.cross_entropy(
            lg[:, :8].reshape(-1, model.cfg.vocab_size), yb[:, ps : ps + 8].reshape(-1), reduction="sum"
        ).item()

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "pad_len": pad_len,
        "n_loops": n_loops,
        "eff_layers": model.cfg.n_layers * n_loops,
        "n_samples": n_samples,
        "tok_acc": tok_ok / (n_samples * 8) * 100.0,
        "exact_acc": ex_ok / n_samples * 100.0,
        "loss": loss_sum / (n_samples * 8),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def eval_block_recurrent_point(
    model: LoopedSWATransformer,
    blk_pass,
    pad_len: int,
    n_samples: int,
    batch_size: int,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    m_first: torch.Tensor,
    m_next: torch.Tensor,
    device: torch.device,
) -> dict:
    assert model.cfg.block_size is not None
    vx, vy, ps = make_eval_batch(n_samples, pad_len)
    use_amp = device.type == "cuda"

    tok_ok = ex_ok = 0
    loss_sum = 0.0
    t0 = time.perf_counter()

    for s in range(0, n_samples, batch_size):
        xb = vx[s : s + batch_size].to(device)
        yb = vy[s : s + batch_size].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = model.forward_block_recurrent(xb, blk_pass, cos_all, sin_all, m_first, m_next)
            lg = model.lm_head(z[:, ps : ps + 9, :]).float()
        tok_ok += (lg[:, :8].argmax(-1) == yb[:, ps : ps + 8]).sum().item()
        ex_ok += (lg.argmax(-1) == yb[:, ps : ps + 9]).all(-1).sum().item()
        loss_sum += F.cross_entropy(
            lg[:, :8].reshape(-1, model.cfg.vocab_size), yb[:, ps : ps + 8].reshape(-1), reduction="sum"
        ).item()

    if device.type == "cuda":
        torch.cuda.synchronize()
    n_blocks = (vx.size(1) + model.cfg.block_size - 1) // model.cfg.block_size
    return {
        "pad_len": pad_len,
        "n_loops": model.cfg.n_loops,
        "eff_layers": model.cfg.n_layers * model.cfg.n_loops,
        "n_blocks": n_blocks,
        "n_samples": n_samples,
        "tok_acc": tok_ok / (n_samples * 8) * 100.0,
        "exact_acc": ex_ok / n_samples * 100.0,
        "loss": loss_sum / (n_samples * 8),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def benchmark_latency(
    par_model: LoopedSWATransformer,
    par_pass,
    rec_model: LoopedSWATransformer,
    rec_pass,
    cos_rec: torch.Tensor,
    sin_rec: torch.Tensor,
    m_first: torch.Tensor,
    m_next: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
    quick: bool = False,
) -> dict:
    """Measure matched wall-clock forward latency (ms per batch of 16, bf16)."""
    use_amp = device.type == "cuda"
    par_pads = [192, 512, 1024, 2048, 4096] if quick else [192, 512, 1024, 2048, 4096, 8192]
    rec_pads = [192, 512, 1024, 2048, 4096, 8192] if quick else [192, 512, 1024, 2048, 4096, 8192, 16384, 32768]

    vx_w, _, _ = make_eval_batch(batch_size, 192)
    vx_w = vx_w.to(device)
    cos_w, sin_w = precompute_rope_freqs(par_model.cfg.head_dim, vx_w.size(1), par_model.cfg.rope_theta, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        _ = par_model.forward_parallel_linear(vx_w, par_pass, 16, cos_w, sin_w)
        _ = rec_model.forward_block_recurrent(vx_w, rec_pass, cos_rec, sin_rec, m_first, m_next)
    if device.type == "cuda":
        torch.cuda.synchronize()

    par_lat = []
    for p in par_pads:
        vx, _, _ = make_eval_batch(batch_size, p)
        vx = vx.to(device)
        k = 16 if p <= 192 else parallel_loops_for_pad(p)
        cos, sin = precompute_rope_freqs(par_model.cfg.head_dim, vx.size(1), par_model.cfg.rope_theta, device=device)
        reps = 3 if p <= 1024 else 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _ = par_model.forward_parallel_linear(vx, par_pass, k, cos, sin)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / reps
        par_lat.append({"pad_len": p, "n_loops": k, "ms": round(ms, 1)})
        print(f"  Latency [Parallel  L4 K={k:4d}] P={p:5d}: {ms:8.1f} ms (B={batch_size})", flush=True)

    rec_lat = []
    for p in rec_pads:
        vx, _, _ = make_eval_batch(batch_size, p)
        vx = vx.to(device)
        reps = 3 if p <= 2048 else 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _ = rec_model.forward_block_recurrent(vx, rec_pass, cos_rec, sin_rec, m_first, m_next)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / reps
        rec_lat.append({"pad_len": p, "n_loops": rec_model.cfg.n_loops, "ms": round(ms, 1)})
        print(f"  Latency [BlkRec+BOB   K=   4] P={p:5d}: {ms:8.1f} ms (B={batch_size})", flush=True)

    return {"batch_size": batch_size, "parallel": par_lat, "block_recurrent": rec_lat}


@torch.no_grad()
def eval_wavefront_heatmaps(
    par_model: LoopedSWATransformer,
    par_pass,
    rec_model: LoopedSWATransformer,
    rec_pass,
    cos_rec: torch.Tensor,
    sin_rec: torch.Tensor,
    m_first: torch.Tensor,
    m_next: torch.Tensor,
    device: torch.device,
    quick: bool = False,
) -> dict:
    """Compute (P x K) wavefront accuracy heatmaps for both Parallel and Block-Recurrent models."""
    use_amp = device.type == "cuda"

    # 1. Parallel: single forward up to max(par_ks) per P records every intermediate K in one pass!
    par_ks = [4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256]
    par_pads = [0, 64, 128, 192, 256, 512, 768, 1024, 1536, 2048, 3072]
    if quick:
        par_ks = [4, 8, 16, 24, 32, 48, 64, 96, 128]
        par_pads = [0, 64, 128, 192, 256, 512, 768, 1024, 1536]
    k_to_row = {k: i for i, k in enumerate(par_ks)}
    max_k = max(par_ks)
    par_tok = [[0.0] * len(par_pads) for _ in par_ks]
    par_ex = [[0.0] * len(par_pads) for _ in par_ks]

    n_par = 64
    for j, p in enumerate(par_pads):
        vx, vy, ps = make_eval_batch(n_par, p)
        cos, sin = precompute_rope_freqs(par_model.cfg.head_dim, vx.size(1), par_model.cfg.rope_theta, device=device)
        tok_acc_k = [0] * len(par_ks)
        ex_acc_k = [0] * len(par_ks)
        bsz = 16 if p >= 1536 else 32
        for s in range(0, n_par, bsz):
            xb = vx[s : s + bsz].to(device)
            yb = vy[s : s + bsz].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                e = par_model.tok_emb(xb)
                z = e
                for step_k in range(1, max_k + 1):
                    x_cur = e if step_k == 1 else (z + e)
                    z = par_pass(x_cur, cos, sin)
                    row = k_to_row.get(step_k)
                    if row is not None:
                        lg = par_model.lm_head(z[:, ps : ps + 9, :]).float()
                        tok_acc_k[row] += (lg[:, :8].argmax(-1) == yb[:, ps : ps + 8]).sum().item()
                        ex_acc_k[row] += (lg.argmax(-1) == yb[:, ps : ps + 9]).all(-1).sum().item()
        for row in range(len(par_ks)):
            par_tok[row][j] = tok_acc_k[row] / (n_par * 8) * 100.0
            par_ex[row][j] = ex_acc_k[row] / n_par * 100.0
        print(f"  [Heatmap Parallel] P={p:4d}: K=24->{par_ex[k_to_row[24]][j]:5.1f}%  K={max_k}->{par_ex[-1][j]:5.1f}%", flush=True)

    # 2. Block-Recurrent: sweep per-block loops K_blk in {1, 2, 3, 4} across P = 0 .. 65,536
    rec_ks = [1, 2, 3, 4]
    rec_pads = [0, 64, 128, 192, 256, 512, 1024, 2048, 4096, 8192]
    if not quick:
        rec_pads += [16384, 32768, 65536]
    rec_tok = [[0.0] * len(rec_pads) for _ in rec_ks]
    rec_ex = [[0.0] * len(rec_pads) for _ in rec_ks]

    for j, p in enumerate(rec_pads):
        n_rec = 16 if p >= 16384 else 64
        bsz = 8 if p >= 32768 else (16 if p >= 16384 else 32)
        vx, vy, ps = make_eval_batch(n_rec, p)
        for i, nl in enumerate(rec_ks):
            tok_ok = ex_ok = 0
            for s in range(0, n_rec, bsz):
                xb = vx[s : s + bsz].to(device)
                yb = vy[s : s + bsz].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    z = rec_model.forward_block_recurrent(xb, rec_pass, cos_rec, sin_rec, m_first, m_next, n_loops=nl)
                    lg = rec_model.lm_head(z[:, ps : ps + 9, :]).float()
                tok_ok += (lg[:, :8].argmax(-1) == yb[:, ps : ps + 8]).sum().item()
                ex_ok += (lg.argmax(-1) == yb[:, ps : ps + 9]).all(-1).sum().item()
            rec_tok[i][j] = tok_ok / (n_rec * 8) * 100.0
            rec_ex[i][j] = ex_ok / n_rec * 100.0
        print(f"  [Heatmap BlkRec+BOB] P={p:5d}: K=1->{rec_ex[0][j]:5.1f}%  K=3->{rec_ex[2][j]:5.1f}%  K=4->{rec_ex[3][j]:5.1f}%", flush=True)

    return {
        "parallel": {"ks": par_ks, "pads": par_pads, "tok_grid": par_tok, "exact_grid": par_ex},
        "block_recurrent": {"ks": rec_ks, "pads": rec_pads, "tok_grid": rec_tok, "exact_grid": rec_ex},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full head-to-head benchmark for the matched L=4 d=128 pair.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--quick", action="store_true", help="Faster smoke benchmark (stops at P=4096/8192, fewer samples).")
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    ckpt_dir = root / "checkpoints"
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    use_compile = args.compile and (device.type == "cuda")

    par_model, par_meta = load_champion(ckpt_dir, "parallel_L4_d128_W8", device)
    rec_model, rec_meta = load_champion(ckpt_dir, "block_recurrent_L4_d128_W8_B48_K4_bob", device)

    print("=== 1. FP64 Numerical Equivalence & Causality Checks ===", flush=True)
    verify_model_sanity(par_model, device)
    verify_model_sanity(rec_model, device)

    par_pass_raw = ParallelLinearPass(par_model)
    rec_pass_raw = BlockRecurrentPass(rec_model)
    par_pass = torch.compile(par_pass_raw, dynamic=True) if use_compile else par_pass_raw
    rec_pass = torch.compile(rec_pass_raw, dynamic=True) if use_compile else rec_pass_raw

    assert rec_model.cfg.block_size is not None
    m_eff = rec_model.cfg.block_size + (1 if rec_model.cfg.bob_token_id is not None else 0)
    max_p_rec = 8192 if args.quick else 65536
    max_blks = (max_p_rec + 20 + rec_model.cfg.block_size - 1) // rec_model.cfg.block_size
    cos_rec, sin_rec = precompute_rope_freqs(
        rec_model.cfg.head_dim, max_blks * m_eff, rec_model.cfg.rope_theta, device=device
    )
    m_first, m_next = build_block_swa_masks(m_eff, rec_model.cfg.window_size, device)

    n_std = 64 if args.quick else 128

    print("\n=== 2. Length Extrapolation Benchmark ===", flush=True)
    rec_schedule = [
        (0, n_std, 32), (32, n_std, 32), (64, n_std, 32), (128, n_std, 32),
        (192, n_std, 32), (256, n_std, 32), (512, n_std, 32), (1024, n_std, 32),
        (2048, n_std, 32), (4096, n_std, 32), (8192, n_std, 32),
    ]
    if not args.quick:
        rec_schedule += [(16384, 128, 16), (32768, 128, 16), (65536, 128, 8)]

    rec_extrap = []
    for p, ns, bsz in rec_schedule:
        r = eval_block_recurrent_point(rec_model, rec_pass, p, ns, bsz, cos_rec, sin_rec, m_first, m_next, device)
        rec_extrap.append(r)
        print(
            f"  [BlkRec+BOB K=4] P={p:5d} ({r['n_blocks']:4d} blks) | "
            f"tok={r['tok_acc']:6.2f}%  exact={r['exact_acc']:6.2f}%  loss={r['loss']:.5f} ({r['elapsed_s']:.1f}s)",
            flush=True,
        )

    par_schedule = [
        (0, 24, n_std, 32), (32, 24, n_std, 32), (64, 24, n_std, 32), (128, 24, n_std, 32),
        (192, 24, n_std, 32), (256, 32, n_std, 32), (512, 64, n_std, 32), (1024, 128, n_std, 32),
        (2048, 256, n_std, 32), (4096, 512, n_std, 16),
    ]
    if not args.quick:
        par_schedule += [(8192, 1024, 64, 16)]

    par_extrap = []
    for p, k, ns, bsz in par_schedule:
        r = eval_parallel_point(par_model, par_pass, p, k, ns, bsz, device)
        par_extrap.append(r)
        print(
            f"  [Parallel L4 K={k:4d}] P={p:5d} (L_eff={4*k:4d}) | "
            f"tok={r['tok_acc']:6.2f}%  exact={r['exact_acc']:6.2f}%  loss={r['loss']:.5f} ({r['elapsed_s']:.1f}s)",
            flush=True,
        )

    print("\n=== 3. Parallel Fixed-Point Depth Stability (P = 0) ===", flush=True)
    par_fp = []
    for k in [24, 64, 256, 512, 1024]:
        r = eval_parallel_point(par_model, par_pass, 0, k, n_std, 32, device)
        par_fp.append(r)
        print(
            f"  [Parallel P=0] K={k:4d} (L_eff={4*k:4d}) | "
            f"tok={r['tok_acc']:6.2f}%  exact={r['exact_acc']:6.2f}%  loss={r['loss']:.5f}",
            flush=True,
        )

    print("\n=== 4. Block-Boundary Straddle Zoom (P = 30..38) ===", flush=True)
    straddle = {"parallel": [], "block_recurrent": []}
    for p in range(30, 39):
        rp = eval_parallel_point(par_model, par_pass, p, 24, n_std, 32, device)
        rr = eval_block_recurrent_point(rec_model, rec_pass, p, n_std, 32, cos_rec, sin_rec, m_first, m_next, device)
        straddle["parallel"].append(rp)
        straddle["block_recurrent"].append(rr)
        print(
            f"  P={p:2d} (off={(10+p)%48:2d}) | Parallel: {rp['exact_acc']:6.2f}% (loss={rp['loss']:.5f}) | "
            f"BlkRec+BOB: {rr['exact_acc']:6.2f}% (loss={rr['loss']:.5f})",
            flush=True,
        )

    print("\n=== 5. Full 48-Phase Extrapolated Sweep (P = 500..547) ===", flush=True)
    phases = {"parallel": [], "block_recurrent": []}
    for p in range(500, 548):
        rp = eval_parallel_point(par_model, par_pass, p, 64, n_std, 32, device)
        rr = eval_block_recurrent_point(rec_model, rec_pass, p, n_std, 32, cos_rec, sin_rec, m_first, m_next, device)
        phases["parallel"].append(rp)
        phases["block_recurrent"].append(rr)
    par_mean_ex = sum(r["exact_acc"] for r in phases["parallel"]) / len(phases["parallel"])
    par_min_ex = min(r["exact_acc"] for r in phases["parallel"])
    rec_mean_ex = sum(r["exact_acc"] for r in phases["block_recurrent"]) / len(phases["block_recurrent"])
    rec_min_ex = min(r["exact_acc"] for r in phases["block_recurrent"])
    print(
        f"  48-Phase Summary (P=500..547, {n_std} payloads/phase):\n"
        f"    Parallel (L4 K=64):  mean exact={par_mean_ex:.3f}%, min exact={par_min_ex:.2f}%\n"
        f"    BlkRec+BOB (K=4):    mean exact={rec_mean_ex:.3f}%, min exact={rec_min_ex:.2f}%",
        flush=True,
    )

    print("\n=== 6. Wall-Clock Latency Benchmark (B = 16, bf16) ===", flush=True)
    latency = benchmark_latency(
        par_model, par_pass, rec_model, rec_pass, cos_rec, sin_rec, m_first, m_next, device,
        batch_size=16, quick=args.quick
    )

    print("\n=== 7. Wavefront Heatmaps (Accuracy vs. Padding P x Loops K) ===", flush=True)
    heatmaps = eval_wavefront_heatmaps(
        par_model, par_pass, rec_model, rec_pass, cos_rec, sin_rec, m_first, m_next, device, quick=args.quick
    )

    out = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "models": {"parallel": par_meta, "block_recurrent": rec_meta},
        "extrapolation": {"parallel": par_extrap, "block_recurrent": rec_extrap},
        "parallel_fixed_point_p0": par_fp,
        "straddle_30_38": straddle,
        "phase_sweep_500_547": phases,
        "latency": latency,
        "wavefront_heatmaps": heatmaps,
    }
    out_path = res_dir / "benchmark_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved complete benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
