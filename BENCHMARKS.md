# Persistence: Benchmarks & Reproduction Guide

> For the conceptual write-up, motivation, and architectural diagrams, see [README.md](README.md). For the full production architecture specification (`BRL-SWA`), see [BRL_SWA_SPEC.md](BRL_SWA_SPEC.md).

A clean, self-contained, one-command reproducible reference comparing **Parallel Looped SWA** against **Block-Recurrent Looped SWA + `<BOB>`** on the **exact same `L = 4, d = 128, W = 8` (`~857K` parameter) Transformer backbone**:

1. **Block-Recurrent Looped SWA + `<BOB>` (`block_recurrent_L4_d128_W8_B48_K4_bob`):** Splits the sequence into 48-token blocks with a dedicated Beginning-of-Block (`<BOB>`) staging token, runs a **constant `K = 4` loops** (`16` effective layers) per block, and carries **only the previous block's final-loop last `W - 1 = 7` KVs** across block boundaries. Achieves **`100.00%` exact match zero-shot to `P = 65,536` (`8,192× W`, `341× P_train`, `loss = 0.00004`)** in **linear `O(T)` time and `O(W)` cross-block KV memory**.
2. **Parallel Looped SWA (`parallel_L4_d128_W8`):** Identical `L = 4, d = 128, W = 8` backbone with no sequence blocks and no `<BOB>`, trained via a two-stage WSD recipe (`3,500` steps at `K = 16` + `1,000` phase-lock steps at `K = 24`). Extrapolates zero-shot (`99.22%–100.00%` through `P = 8,192`) by scaling test-time loops `K(P) ∝ P` (`O(T²)` compute).

![Looped SWA Showcase](results/showcase.png)

### Traveling Wave (`K ∝ P`) vs. Constant-Loop KV Recurrence (`K = 4`)

![Wavefront Extrapolation Heatmap](results/wavefront_heatmap.png)

---

## 1. Quickstart: One-Command Reproduction

```bash
pip install -r requirements.txt

# Full end-to-end reproduction: train both models, run benchmark, generate plots
python reproduce.py --device cuda:0

# Skip training (after checkpoints exist locally): re-verify, regenerate benchmark_results.json & plots
python reproduce.py --eval-only --device cuda:0
```

Or run any individual stage directly:
```bash
python train.py --mode block_recurrent --device cuda:0  # ~13 min on RTX 3060 Ti
python train.py --mode parallel --device cuda:0         # ~27 min (3.5k K=16 + 1k K=24)
python evaluate.py --device cuda:0                      # --quick for fast smoke eval
python plot_results.py                                  # results/showcase.png & wavefront_heatmap.png
```

---

## 2. Benchmark Task & Canonical Defaults

The variable-padding copy-paste task separates **effective context length** (`P`) from **effective context information** (`H = N log₂ V`):

```text
[COPY_START, d_0 .. d_7, COPY_END, FILL * P, PASTE_START, d_0 .. d_7, PASTE_END]
```

- **Payload:** `N = 8` uniform base-10 digits (`V = 10`, entropy `H = 26.58 bits`, base vocab `15`; `16` with `<BOB>`).
- **Training distribution:** Per-example `P ~ log_mix(0, 192)` (50% log-uniform + 50% uniform), right-padded to static sequence length for `torch.compile`. Cross-entropy is applied **only** to `[d_0 .. d_7, PASTE_END]`.
- **Architecture & optimizer defaults:** Untied `tok_emb` / `lm_head`, bias-free SwiGLU (`d_ff = 384`), Pre-RMSNorm (`eps = 1e-6`), RoPE (`theta = 10000`), `bfloat16` mixed precision with FP32 norms/attention/loss, Moonlight Muon + AdamW hybrid optimizer, WSD LR schedule (`80%` stable → `20%` linear decay to `0.0`), and `torch.compile`.

---

## 3. Matched-Backbone Architecture Comparison

Both models use the exact same `LoopedSWATransformer` weight layout ([model.py](model.py)) with zero extra gating modules:

| Property | Block-Recurrent + `<BOB>` | Parallel Looped SWA |
| :--- | :--- | :--- |
| Checkpoint | `checkpoints/block_recurrent_L4_d128_W8_B48_K4_bob.pt` | `checkpoints/parallel_L4_d128_W8.pt` |
| Backbone geometry | `L = 4, d = 128, H = 4, d_ff = 384, W = 8` | `L = 4, d = 128, H = 4, d_ff = 384, W = 8` |
| Parameters | `857,216` (`852K` Muon / `5K` AdamW) | `856,960` (`852K` Muon / `5K` AdamW) |
| Loop rule | `x^(0) = E`, `x^(p) = final_norm(z^(p-1)) + E` | Identical (`x^(0) = E`, `x^(p) = final_norm(z^(p-1)) + E`) |
| Sequence blocking | `B_blk = 48` + dedicated `<BOB>` (`m_eff = 49`) | None (whole sequence looped in parallel) |
| Cross-block state | Final-loop last `W - 1 = 7` KVs per layer (KV-only) | None |
| Loops per forward | **Constant `K = 4`** (`16` eff layers) at all lengths | `K_train = 16 → 24`, test scales `K(P) ~ P / 8` |
| Training recipe | 3,500 steps WSD (`B = 128`, `lr = 3e-3`, `13.2 min`) | 3,500 steps `K=16` (`B=128`, `lr=1.5e-3`) + 1,000 steps `K=24` (`B=64`, `lr=1e-3`, `27.0 min`) |
| Inference complexity | **`O(T)` compute, `O(W)` cross-block KV memory** | `O(T²)` compute, `O(T · W)` per-pass SWA |

### Key Design Insights
- **RMSNorm + Embedding Reinjection + Per-Loop Deep Supervision:** Drives looped SWA into a contractive fixed point (Parallel stays `100.00%` exact with flat `0.00075` loss at `P = 0` from `K = 24` through `K = 1,024 = 4,096` effective layers).
- **Stage-2 `K = 24` Phase-Lock Fine-Tune (Parallel):** At `P_max = 192`, the `L = 4` wavefront arrives right around loop `15`; supervising 8 post-arrival loops (`K = 24`) eliminates conveyor wrap-around phase slips, cutting 48-phase errors `10×` (`544 → 57`) and lifting `P = 8,192` from `89.1%` to `100.00%` (`loss 0.87 → 0.00089`).
- **KV-Only Block Recurrence + `<BOB>`:** Carrying only the final loop's last `W - 1` KVs at constant `K = 4` breaks the `O(T²)` barrier completely, while `<BOB>` gives every block an untouched staging slot for boundary handoff (`28×` fewer 48-phase errors than Parallel and `20×–77×` faster at `8k–32k`).

---

## 4. Verified Head-to-Head Results (`cuda:0`, RTX 3060 Ti, `bf16`)

All numbers below are stored in [results/benchmark_results.json](results/benchmark_results.json) on the exact same 128 fixed 8-digit payloads (`seed = 424242`).

### 4.1 Zero-Shot Length Extrapolation (`P_train ≤ 192`, `W = 8`)

| Filler `P` | `× W` | `× P_train` | Block-Recurrent + `<BOB>` (`K = 4` / Exact / Loss) | Parallel `L4 d=128` (`K` / Exact / Loss) |
| ---: | ---: | ---: | :--- | :--- |
| `0` | `0×` | `0.0×` | `1 blk` \| **`100.00%`** \| **`0.00003`** | `K = 24` \| `100.00%` \| `0.00075` |
| `32` | `4×` | `0.2×` | `2 blks` \| **`100.00%`** \| **`0.00007`** | `K = 24` \| `98.44%` \| `0.01964` |
| `64` | `8×` | `0.3×` | `2 blks` \| **`100.00%`** \| **`0.00004`** | `K = 24` \| `100.00%` \| `0.00090` |
| `128` | `16×` | `0.7×` | `4 blks` \| **`100.00%`** \| **`0.00010`** | `K = 24` \| `100.00%` \| `0.00089` |
| `192` | `24×` | `1.0×` | `5 blks` \| **`100.00%`** \| **`0.00004`** | `K = 24` \| `98.44%` \| `0.01919` |
| `256` | `32×` | `1.3×` | `6 blks` \| **`100.00%`** \| **`0.00004`** | `K = 32` \| `99.22%` \| `0.00962` |
| `512` | `64×` | `2.7×` | `12 blks` \| **`100.00%`** \| **`0.00010`** | `K = 64` \| `99.22%` \| `0.00963` |
| `1,024` | `128×` | `5.3×` | `22 blks` \| **`100.00%`** \| **`0.00004`** | `K = 128` \| `99.22%` \| `0.00963` |
| `2,048` | `256×` | `10.7×` | `44 blks` \| **`100.00%`** \| **`0.00010`** | `K = 256` \| `97.66%` \| `0.02838` |
| `4,096` | `512×` | `21.3×` | `86 blks` \| **`100.00%`** \| **`0.00004`** | `K = 512` \| `99.22%` \| `0.00963` |
| `8,192` | `1,024×` | `42.7×` | `172 blks` \| **`100.00%`** \| **`0.00010`** | `K = 1024` \| `100.00%`* \| `0.00089` |
| `16,384` | `2,048×` | `85.3×` | `342 blks` \| **`100.00%`** \| **`0.00004`** | — (`O(T²)` prohibitive) |
| `32,768` | `4,096×` | `170.7×` | `684 blks` \| **`100.00%`** \| **`0.00010`** | — |
| `65,536` | `8,192×` | `341.3×` | `1,366 blks` \| **`100.00%`** \| **`0.00004`** | — |

*\*`P = 8,192` for Parallel evaluated on 64 payloads (`64/64`).*

### 4.2 Dense 48-Phase Extrapolated Sweep (`P = 500..547`, 6,144 total payloads)
- **Block-Recurrent + `<BOB>` (`K = 4`):** **`99.97%` mean exact**, `99.22%` min (`2 / 6,144` fails; `46 / 48` phases `100.00%`).
- **Parallel `L4 d=128` (`K = 64`):** **`99.07%` mean exact**, `97.66%` min (`57 / 6,144` fails).

### 4.3 Inference Latency (`B = 16`, `bf16`, RTX 3060 Ti)

| Filler `P` | Block-Recurrent + `<BOB>` (`O(T)`) | Parallel `L4 d=128` (`O(T²)`) | Speedup |
| ---: | ---: | ---: | ---: |
| `192` | `65.4 ms` (`K = 4`) | `48.2 ms` (`K = 16`) | `0.7×` |
| `512` | `168.0 ms` (`K = 4`) | `200.7 ms` (`K = 64`) | **`1.2×`** |
| `1,024` | `290.7 ms` (`K = 4`) | `739.4 ms` (`K = 128`) | **`2.5×`** |
| `2,048` | `572.7 ms` (`K = 4`) | `2,904.4 ms` (`K = 256`) | **`5.1×`** |
| `4,096` | `1,117.4 ms` (`K = 4`) | `11,094.1 ms` (`K = 512`) | **`9.9×`** |
| `8,192` | `2,194.0 ms` (`K = 4`) | `43,800.6 ms` (`K = 1024`) | **`20.0×`** |
| `16,384` | `4,466.9 ms` (`K = 4`) | `~175,202 ms` (proj.) | **`~39×`** |
| `32,768` | `9,061.5 ms` (`K = 4`) | `~700,810 ms` (proj.) | **`~77×`** |

---

## 5. Project Layout

```text
persistence/
├── README.md         # Main conceptual write-up, motivation, and architecture diagrams
├── BENCHMARKS.md     # Full experimental tables, recipes, and reproduction guide (this file)
├── BRL_SWA_SPEC.md   # Full specification for the Sandwich BRL-SWA + AttnRes + MoE architecture
├── LICENSE           # Apache License 2.0
├── requirements.txt  # Python dependencies (torch, matplotlib, numpy)
├── figures/          # Architecture & intuition SVG diagrams (01..06)
├── reproduce.py      # One-command full pipeline (train both -> evaluate -> plot)
├── model.py          # Unified LoopedSWATransformer (Parallel & Block-Recurrent + <BOB>)
├── optimizer.py      # Canonical Moonlight Muon + AdamW hybrid & WSD schedule
├── data.py           # Variable-padding copy-paste sampler & deterministic eval batches
├── train.py          # Unified trainer (default: exact L4 d=128 recipes for both modes)
├── evaluate.py       # Head-to-head benchmark suite (FP64 checks, 65k extrap, 48-phase, latency)
├── plot_results.py   # Generates results/showcase.png & results/wavefront_heatmap.png
├── checkpoints/      # Created locally by train.py / reproduce.py (gitignored)
└── results/          # Verified benchmark_results.json, showcase.png, wavefront_heatmap.png
```
