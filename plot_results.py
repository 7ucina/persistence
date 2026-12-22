"""Generate publication-grade 2x2 showcase figure from results/benchmark_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    data = json.loads((res_dir / "benchmark_results.json").read_text())

    rec_ex = data["extrapolation"]["block_recurrent"]
    par_ex = data["extrapolation"]["parallel"]
    lat_rec = data["latency"]["block_recurrent"]
    lat_par = data["latency"]["parallel"]
    ph_rec = data["phase_sweep_500_547"]["block_recurrent"]
    ph_par = data["phase_sweep_500_547"]["parallel"]

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.28,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=180)
    fig.patch.set_facecolor("white")

    c_rec = "#2563eb"  # Royal blue: Block-Recurrent L4 d=128 + <BOB>
    c_par = "#dc2626"  # Crimson: Parallel L4 d=128 (matched 857K)
    c_acc = "#0f766e"  # Teal speedup callouts

    # ---------- Panel A: Length Extrapolation P = 0 .. 65,536 ----------
    ax = axes[0, 0]
    x_rec = [8 if r["pad_len"] == 0 else r["pad_len"] for r in rec_ex]
    y_rec = [r["exact_acc"] for r in rec_ex]
    x_par = [8 if r["pad_len"] == 0 else r["pad_len"] for r in par_ex]
    y_par = [r["exact_acc"] for r in par_ex]

    ax.plot(x_rec, y_rec, "-s", color=c_rec, lw=2.8, ms=6.0, zorder=6,
            label="Block-Recurrent + <BOB> (L=4, d=128, const K=4 = 16L)")
    ax.plot(x_par, y_par, "--^", color=c_par, lw=2.2, ms=5.8, zorder=5,
            label="Parallel Looped SWA (L=4, d=128, K=24->1024 = 96->4096L)")

    ax.axvline(28, color="#64748b", ls=":", lw=1.2)
    ax.text(28 * 1.12, 97.4, "1-pass SWA\nreach (28)", fontsize=8.2, color="#475569")
    ax.axvline(192, color="#1e40af", ls="--", lw=1.3, alpha=0.7)
    ax.text(192 * 0.88, 96.3, "P_train = 192", fontsize=8.4, color="#1e40af", fontweight="bold", ha="right")

    last_rec = rec_ex[-1]
    ax.annotate(
        f"P = {last_rec['pad_len']:,} ({last_rec['n_blocks']:,} blocks, 341x P_train)\n"
        f"{last_rec['exact_acc']:.2f}% exact | loss = {last_rec['loss']:.5f}\n"
        f"Constant K = 4 (O(T) compute, O(W) KV)",
        xy=(last_rec["pad_len"], last_rec["exact_acc"]),
        xytext=(520, 95.8),
        fontsize=8.3,
        fontweight="bold",
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.35", fc="#eff6ff", ec="#60a5fa", lw=1.1),
        arrowprops=dict(arrowstyle="->", color=c_rec, lw=1.5, connectionstyle="arc3,rad=-0.12"),
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 32, 64, 256, 1024, 4096, 16384, 65536])
    ax.set_xticklabels(["0", "32", "64", "256", "1k", "4k", "16k", "64k"])
    ax.set_ylim(94.2, 100.8)
    ax.set_xlabel("Filler Padding Length P (log2 scale)")
    ax.set_ylabel("Exact 8-Digit Match Accuracy (%)")
    ax.set_title("A. Zero-Shot Length Extrapolation (W = 8, Trained P <= 192)")
    ax.grid(True, which="major")
    ax.legend(loc="lower left", fontsize=8.2, frameon=True, framealpha=0.95)

    # ---------- Panel B: O(T) vs O(T^2) Inference Latency ----------
    ax = axes[0, 1]
    lp_par, ms_par = [r["pad_len"] for r in lat_par], [r["ms"] for r in lat_par]
    lp_rec, ms_rec = [r["pad_len"] for r in lat_rec], [r["ms"] for r in lat_rec]

    ax.plot(lp_par, ms_par, "-^", color=c_par, lw=2.5, ms=6.0, label="Parallel Looped SWA (L=4, d=128) — O(T^2) measured")
    p_proj = [lp_par[-1], lp_par[-1] * 2, lp_par[-1] * 4]
    ms_proj = [ms_par[-1], ms_par[-1] * 4.0, ms_par[-1] * 16.0]
    ax.plot(p_proj, ms_proj, "--", color=c_par, lw=1.6, alpha=0.55, label="Parallel O(T^2) scaling projection")
    ax.plot(lp_rec, ms_rec, "-s", color=c_rec, lw=2.7, ms=6.0, label="Block-Recurrent + <BOB> (const K=4) — O(T) measured")

    rec_map = dict(zip(lp_rec, ms_rec))
    par_map = dict(zip(lp_par + p_proj[1:], ms_par + ms_proj[1:]))
    for p_ann in [2048, 4096, 8192, 32768]:
        if p_ann in rec_map and p_ann in par_map:
            y_r, y_p = rec_map[p_ann], par_map[p_ann]
            sp = y_p / y_r
            lbl = f"~{sp:.0f}x" if p_ann > lp_par[-1] else f"{sp:.1f}x"
            ax.annotate("", xy=(p_ann, y_r * 1.16), xytext=(p_ann, y_p * 0.86),
                        arrowprops=dict(arrowstyle="<->", color=c_acc, lw=1.3, alpha=0.9))
            ax.text(p_ann * 1.10, np.sqrt(y_r * y_p), lbl, fontsize=9.2, fontweight="bold", color=c_acc, va="center")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([192, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    ax.set_xticklabels(["192", "512", "1k", "2k", "4k", "8k", "16k", "32k"])
    ax.set_xlim(150, 56000)
    ax.set_xlabel("Filler Padding Length P (log2 scale)")
    ax.set_ylabel(f"Forward Latency per Batch of {data['latency']['batch_size']} (ms, log scale)")
    ax.set_title("B. Matched-Backbone O(T) vs O(T^2) Speed (RTX 3060 Ti, bf16)")
    ax.grid(True, which="major")
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.95)

    # ---------- Panel C: Full 48-Phase Extrapolated Sweep P = 500..547 ----------
    ax = axes[1, 0]
    ps_ph = [r["pad_len"] for r in ph_rec]
    ex_rec_ph = [r["exact_acc"] for r in ph_rec]
    ex_par_ph = [r["exact_acc"] for r in ph_par]

    n_per = ph_rec[0]["n_samples"]
    tot = n_per * len(ps_ph)
    rec_f = sum(round((100.0 - x) / 100.0 * n_per) for x in ex_rec_ph)
    par_f = sum(round((100.0 - x) / 100.0 * n_per) for x in ex_par_ph)

    ax.plot(ps_ph, ex_rec_ph, "-o", color=c_rec, lw=2.3, ms=4.0, zorder=5,
            label=f"Block-Recurrent + <BOB> (mean {np.mean(ex_rec_ph):.2f}%, {rec_f}/{tot} fails)")
    ax.plot(ps_ph, ex_par_ph, "--^", color=c_par, lw=2.0, ms=3.8, alpha=0.92, zorder=4,
            label=f"Parallel Looped SWA K=64 (mean {np.mean(ex_par_ph):.2f}%, {par_f}/{tot} fails)")

    for p_b in ps_ph:
        if (10 + p_b) % 48 == 0:
            ax.axvline(p_b, color="#f59e0b", ls="--", lw=1.4, alpha=0.85, label=f"Block boundary (P={p_b})")

    ax.set_xlim(499, 548)
    ax.set_ylim(95.8, 100.4)
    ax.set_xlabel("Extrapolated Filler Length P (all 48 block offsets)")
    ax.set_ylabel(f"Exact Match Accuracy (%) — {n_per} Payloads/Phase")
    ax.set_title("C. Dense 48-Phase Extrapolated Sweep (P = 500..547)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95)

    # ---------- Panel D: Paste Cross-Entropy Loss Across Scale ----------
    ax = axes[1, 1]
    ax.plot(x_rec, [max(r["loss"], 1e-6) for r in rec_ex], "-s", color=c_rec, lw=2.6, ms=5.8,
            label="Block-Recurrent + <BOB> (flat ~4e-5 to 64k)")
    ax.plot(x_par, [max(r["loss"], 1e-6) for r in par_ex], "--^", color=c_par, lw=2.2, ms=5.8,
            label="Parallel Looped SWA (L=4, d=128, K=24->1024)")
    ax.axvline(192, color="#1e40af", ls="--", lw=1.3, alpha=0.7)
    ax.text(192 * 0.84, 3.0e-3, "P_train = 192", fontsize=8.4, color="#1e40af", fontweight="bold", ha="right")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([8, 32, 64, 256, 1024, 4096, 16384, 65536])
    ax.set_xticklabels(["0", "32", "64", "256", "1k", "4k", "16k", "64k"])
    ax.set_ylim(1e-5, 2e-1)
    ax.set_xlabel("Filler Padding Length P (log2 scale)")
    ax.set_ylabel("Paste Data Cross-Entropy Loss (nats, log scale)")
    ax.set_title("D. Zero-Drift Confidence: Cross-Entropy Loss to P = 65,536")
    ax.grid(True, which="major")
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Distilled Reference: Unbounded Context Length from Local Window W = 8 via Looped SWA\n"
        "Identical L=4, d=128 Backbone (857K Params): Parallel Looped SWA vs. Block-Recurrent Looped SWA + <BOB>",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])

    out_png = res_dir / "showcase.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved showcase figure to {out_png}")

    if "wavefront_heatmaps" in data:
        plot_wavefront_heatmap(data["wavefront_heatmaps"], res_dir / "wavefront_heatmap.png")


def _fmt_pad(p: int) -> str:
    if p >= 1024 and p % 1024 == 0:
        return f"{p // 1024}k"
    return str(p)


def plot_wavefront_heatmap(hm: dict, out_png: Path) -> None:
    """Plot iconic (P x K) wavefront heatmaps comparing Parallel (diagonal O(P)) vs Block-Recurrent (flat K=4)."""
    par = hm["parallel"]
    rec = hm["block_recurrent"]

    fig = plt.figure(figsize=(16.4, 9.6), dpi=180)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, height_ratios=[2.55, 1.05], hspace=0.38, wspace=0.28)

    # Top row: Parallel Looped SWA (diagonal traveling-wave staircase)
    par_ks = par["ks"]
    par_pads = par["pads"]
    p_train_idx = par_pads.index(192) + 0.5 if 192 in par_pads else None
    k_train_idx = par_ks.index(24) + 0.5 if 24 in par_ks else None

    for col, (key, label) in enumerate([("tok_grid", "Token Accuracy (%)"), ("exact_grid", "Exact 8-Digit Match (%)")]):
        ax = fig.add_subplot(gs[0, col])
        grid = np.array(par[key])
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=100)
        ax.set_xticks(range(len(par_pads)))
        ax.set_xticklabels([_fmt_pad(p) for p in par_pads], fontsize=8.8)
        ax.set_yticks(range(len(par_ks)))
        ax.set_yticklabels([f"K={k} ({4*k}L)" for k in par_ks], fontsize=8.5)
        ax.set_xlabel("Filler Padding P (trained ONLY on P <= 192)")
        if col == 0:
            ax.set_ylabel("Test-Time Loop Count K")
        ax.set_title(f"{'A' if col == 0 else 'B'}. Parallel Looped SWA (L=4, d=128) — {label}", fontsize=11.5, fontweight="bold")

        if p_train_idx is not None:
            ax.axvline(p_train_idx, color="#ef4444", ls="--", lw=1.7, label="Max Train P = 192")
        if k_train_idx is not None:
            ax.axhline(k_train_idx, color="#22d3ee", ls="--", lw=1.7, label="Train Loops K = 24")

        for i in range(len(par_ks)):
            for j in range(len(par_pads)):
                v = grid[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        color="black" if v > 62 else "white", fontsize=7.8, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.2, framealpha=0.9)
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)

    # Bottom row: Block-Recurrent + <BOB> (flat horizontal band at constant K = 4 all the way to P = 65,536!)
    rec_ks = rec["ks"]
    rec_pads = rec["pads"]
    rec_ptrain_idx = rec_pads.index(192) + 0.5 if 192 in rec_pads else None

    for col, (key, label) in enumerate([("tok_grid", "Token Accuracy (%)"), ("exact_grid", "Exact 8-Digit Match (%)")]):
        ax = fig.add_subplot(gs[1, col])
        grid = np.array(rec[key])
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=100)
        ax.set_xticks(range(len(rec_pads)))
        ax.set_xticklabels([_fmt_pad(p) for p in rec_pads], fontsize=8.6)
        ax.set_yticks(range(len(rec_ks)))
        ax.set_yticklabels([f"K={k} ({4*k}L)" for k in rec_ks], fontsize=8.8)
        ax.set_xlabel("Filler Padding P — up to 65,536 (8,192x W, 341x P_train)")
        if col == 0:
            ax.set_ylabel("Per-Block Loops K")
        ax.set_title(f"{'C' if col == 0 else 'D'}. Block-Recurrent + <BOB> (L=4, d=128, B=48) — {label}", fontsize=11.5, fontweight="bold")

        if rec_ptrain_idx is not None:
            ax.axvline(rec_ptrain_idx, color="#ef4444", ls="--", lw=1.7)
            ax.text(rec_ptrain_idx + 0.14, 0.48, "P_train = 192", color="#fecaca",
                    fontsize=7.6, fontweight="bold", va="center", ha="left")

        for i in range(len(rec_ks)):
            for j in range(len(rec_pads)):
                v = grid[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        color="black" if v > 62 else "white", fontsize=7.8, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)

    fig.suptitle(
        "Traveling Wave (Parallel, K ~ O(P)) vs. Constant-Loop KV Recurrence (Block-Recurrent + <BOB>, Constant K = 4)\n"
        "Identical L=4, d=128, W=8 Backbone (857K Params, Trained Only on P <= 192)",
        fontsize=12.8,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(left=0.095, right=0.96, top=0.89, bottom=0.065)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved wavefront heatmap to {out_png}")


if __name__ == "__main__":
    main()
