# Architecture Spec: Sandwich Block-Recurrent Looped SWA with Block AttnRes (`BRL-SWA`)

- **Status:** Draft / Canonical Reference Spec
- **Project Docs:** [README.md](README.md) (conceptual overview) | [BENCHMARKS.md](BENCHMARKS.md) (empirical benchmarks & reproduction)
- **Baseline Defaults:** Untied `tok_emb`/`lm_head`, bias-free SwiGLU (`d_ff = round_up(8/3 * d_model, 128 if d > 512 else 64)`), Pre-RMSNorm (`eps = 1e-6`), `bfloat16` mixed precision with FP32 norms/attention/router/loss, Moonlight Muon + AdamW hybrid optimizer (see [optimizer.py](optimizer.py)), `torch.compile`.
- **Empirical Lineage:**
  - Block-Recurrent Looped SWA + `<BOB>` core validated in [BENCHMARKS.md](BENCHMARKS.md) / [model.py](model.py) (`100.00%` exact match zero-shot to `P = 65,536 = 8,192× W` at constant `K = 4`).
  - Depthwise Block Attention Residuals (`DepthMix`), elementwise sigmoid attention output gating, and fine-grained top-k SwiGLU MoE with aux-loss-free sigmoid routing adapted from **Inkling 2 Mini** (and DeepSeek-V3).
  - `BRL-SWA-Tiny` (`2 / 4×4 / 2 + AttnRes + <BOB>`) validated on the same variable-padding copy-paste benchmark: **`100.00%` exact match and flat `0.00001` loss across `P = 0 .. 65,536`**, `99.984%` mean exact (`1/6,144` fails) across all 48 extrapolated phases `P = 500..547`.

---

## 1. Overview & Terminology

**Sandwich Block-Recurrent Looped SWA (`BRL-SWA`)** combines four orthogonal ideas on a single minimal Transformer primitive:
1. **Prelude → Looped Core → Coda:** Unlooped Prelude (`L_pre`) and Coda (`L_post`) layers wrap a weight-shared Looped Core (`L_core × K`).
2. **Block-Recurrent KV-Only SWA + `<BOB>`:** The core processes horizontal **sequence blocks** of `B_seq` real tokens + 1 `<BOB>` staging token at **constant `K` loops**, carrying only the final loop's last `W_core - 1` KVs across sequence blocks (`O(T)` compute, `O(W)` KV state, unbounded effective context length).
3. **Depthwise Block Attention Residuals (`Block AttnRes`):** Layers are grouped vertically into **depth blocks** of `S_depth` layers. Every Attention sublayer, FFN sublayer, and the final readout dynamically attend over **all completed prior depth blocks** (with `b_0 = UnitRMS(tok_emb)` permanently at slot `0`) plus the **live partial residual** of the current depth block. **No manual token-embedding reinjection (`z^(p-1) + E`) is required** — every loop can attend directly to `b_0`, Prelude summaries, and prior loop depth blocks on demand.
4. **Fine-Grained Top-k SwiGLU MoE (Optional Shared Expert, Aux-Loss-Free Balancing):** FFN sublayers support either dense SwiGLU (for tiny/ablation scales or optional early `dense_first_n` Prelude layers) or **fine-grained top-$k$ SwiGLU MoE** with an FP32 sigmoid router, DeepSeek-V3 / Inkling-2-Mini auxiliary-loss-free dynamic-bias load balancing, and an optional always-active shared expert. Inside the Looped Core, tokens re-route dynamically on every loop $p = 0 \dots K - 1$.

> **Terminology (Two Axes of Blocking):**
> - **Sequence Block (`B_seq`, augmented `M_eff = B_seq + 1` with `<BOB>`):** Horizontal partitioning along the **token/time axis** for cross-block KV recurrence.
> - **Depth Block (`S_depth` layers, stack depth `R`):** Vertical partitioning along the **layer/depth axis** for Block Attention Residuals (`DepthMix`).

```text
Tokens (+ <BOB> per sequence block)
  │
  ▼
[tok_emb] → [tok_emb_norm] ──────────────────────────────────────────────┐
  │                                                                      │ b_0 = UnitRMS(tok_emb)
  ▼                                                                      │ pushed to Depth Stack
┌────────────────────────────────────────┐                               │
│ Stage 1: Unlooped Prelude (L_pre, K=1) │  Causal SWA (W_pre)           ▼
│   Commits Prelude depth blocks ────────┼──────────────────────► ┌──────────────────┐
└────────────────────────────────────────┘                        │  Depthwise Stack │
  │  (stack_pre, cur_pre) sliced per sequence block c             │  [b_0 (tok_emb), │
  ▼                                                               │   b_1..b_{R-1}]  │
┌────────────────────────────────────────┐                        │  + live partial  │
│ Stage 2: Block-Recurrent Looped Core   │  Blocks of M_eff=B_seq+1  cur (current    │
│          (L_core layers × const K)     │  Every sublayer reads ◄┤  depth block)    │
│   Commits Core depth blocks each loop ─┼──────────────────────► │                  │
│   Carries ONLY final-loop (W_core-1) KV│  Pure KV-only carry    └────────┬─────────┘
└────────────────────────────────────────┘                                 │
  │  (stack_core, cur_core) assembled across sequence blocks               │
  ▼                                                                        │
┌────────────────────────────────────────┐                                 │
│ Stage 3: Unlooped Coda (L_post, K=1)   │  Causal SWA (W_post)            │
│   Every sublayer reads full depth stack◄─────────────────────────────────┤
│   Commits Coda depth blocks            │                                 │
└────────────────────────────────────────┘                                 │
  │                                                                        ▼
  └────────────────────────► [Output DepthMix(stack, cur; q_out)]
                               │
                               ▼  Strip <BOB> slots (index 0 of every sequence block)
                             [final_norm] → [lm_head] (untied, bias=False)
```

---

## 2. Exact Mathematical Formulation

### 2.1 Vocabulary & Sequence-Block Framing (`<BOB>` Token)
Reserve one dedicated framing token beyond the base vocabulary $V_{\text{base}}$:
$$\text{BOB\_ID} = V_{\text{base}}, \qquad V = V_{\text{base}} + 1$$

Given input token IDs $x \in \{0, \dots, V_{\text{base}}-1\}^{B \times T}$ and sequence block size $B_{\text{seq}} \ge 1$:
1. Pad $x$ on the right (if $T \bmod B_{\text{seq}} \ne 0$) to $T_{\text{pad}} = N_{\text{blk}} \cdot B_{\text{seq}}$, with $N_{\text{blk}} = \lceil T / B_{\text{seq}} \rceil$.
2. Prepend `BOB_ID` at slot `0` of every sequence block:
   $$x_{\text{aug}} \in \{0, \dots, V-1\}^{B \times T_{\text{aug}}}, \qquad M_{\text{eff}} = B_{\text{seq}} + 1, \qquad T_{\text{aug}} = N_{\text{blk}} \cdot M_{\text{eff}}$$
3. Assign continuous global RoPE positions $0, 1, \dots, T_{\text{aug}} - 1$ (sequence block $c$ spans $[c M_{\text{eff}},\ (c+1) M_{\text{eff}})$).
4. Initial token stream:
   $$h^{(0)} = \text{tok\_emb\_norm}\!\left(\text{tok\_emb}(x_{\text{aug}})\right) \in \mathbb{R}^{B \times T_{\text{aug}} \times d}$$
   where `tok_emb_norm` is an `RMSNorm(d_model)` (matching Inkling 2 Mini so the initial embedding stream is well-scaled prior to entering layer 0 and depth block `b_0`).

> **Boundary rule:** `<BOB>` tokens flow through **all three stages** (Prelude, Core, and Coda) and participate identically in `DepthMix`, then are stripped after `Output DepthMix` and before `final_norm` / `lm_head`.

---

### 2.2 Depthwise Block Attention Residual (`DepthMix`)

Let $\text{UnitRMS}(u) = \frac{u}{\sqrt{\frac{1}{d}\sum_{i=1}^d u_i^2 + \epsilon}}$ denote parameter-free RMS normalization ($\epsilon = 10^{-6}$, computed in `float32`).

At any sublayer (or final readout), the token at position $t$ has access to:
- **Completed prior depth blocks:** $\text{stack} = [b_0, b_1, \dots, b_{R-1}]$, where each $b_r \in \mathbb{R}^d$ is **already unit-RMS normalized** upon commit (`b_0` is always $\text{UnitRMS}(h^{(0)})$, the token embedding).
- **Current depth block's live partial sum:** $c \in \mathbb{R}^d$ (raw sum of sublayer outputs accumulated so far inside the active depth block).
- **Sublayer pseudo-query vector:** $q \in \mathbb{R}^d$ (learnable 1D parameter: `attn_res_query`, `ffn_res_query`, or `output_res_query`).

`DepthMix` normalizes $c$ on the fly, computes scaled dot-product attention along the depth axis in `float32`, and returns a convex combination of all $R + 1$ unit-RMS depth sources:
$$\hat{c} = \text{UnitRMS}(c)$$
$$s_r = \frac{1}{\sqrt{d}}\,\langle q,\ b_r \rangle \quad (r = 0, \dots, R - 1), \qquad s_{\text{cur}} = \frac{1}{\sqrt{d}}\,\langle q,\ \hat{c} \rangle$$
$$\alpha = \text{softmax}\!\left([s_0, \dots, s_{R-1}, s_{\text{cur}}]\right) \in \Delta^{R}$$
$$\text{DepthMix}(\text{stack},\ c;\ q) = \sum_{r=0}^{R-1} \alpha_r\, b_r + \alpha_{\text{cur}}\, \hat{c}$$

#### Why `UnitRMS` on Both Keys and Values?
- Every depth source—from `b_0` (raw token embedding) to the final loop's partial residual $\hat{c}$—lives on the **exact same unit-RMS sphere**.
- Activations never explode across looped iterations or deep stacks, and zero-initializing $q = \mathbf{0}$ produces an exact uniform average $\alpha_r = \frac{1}{R+1}$ at step 0 with balanced gradient flow to every prior depth block.
- Because `DepthMix` is strictly token-wise (zero cross-token interaction), slicing and reassembling `(stack, cur)` across horizontal sequence blocks is **100% bit-exact**.

---

### 2.3 Single Layer Execution with Block AttnRes

Index logical layers globally across the unrolled forward pass as $j \in \{0, 1, \dots, L_{\text{eff}} - 1\}$, where:
$$L_{\text{eff}} = L_{\text{pre}} + K \cdot L_{\text{core}} + L_{\text{post}}$$
Let $S_{\text{depth}} \ge 1$ be the **depth block size** (number of layers per depthwise block; require $S_{\text{depth}}$ to divide $L_{\text{pre}}$, $L_{\text{core}}$, and $L_{\text{post}}$ when non-zero, or commit explicitly at stage boundaries so Prelude, each Core loop, and Coda align cleanly with depth blocks).

Initialize before logical layer $j = 0$: $\text{stack} = [\ ]$ ($R = 0$), $c = h^{(0)}$.

For logical layer $j$ (mapped to physical block $\ell$ in Prelude, Core, or Coda):

1. **Attention Sublayer (Gated Causal SWA + RoPE):**
   - Mix depth sources (for $j = 0$, $R = 0$, so skip `DepthMix` and feed $c$ directly):
     $$u_{\text{attn}} = \begin{cases} c & j = 0 \\ \text{DepthMix}(\text{stack},\ c;\ q_{\text{attn}}^{(\ell)}) & j > 0 \end{cases}$$
   - Pre-norm and project separate bias-free `q_proj`, `k_proj`, `v_proj`, and attention output gate `g_proj` ($W_g \in \mathbb{R}^{d \times (H \cdot d_h)}$):
     $$x_n = \text{attn\_norm}^{(\ell)}(u_{\text{attn}}), \qquad G = \sigma\!\left(x_n W_g^{(\ell)}\right)$$
   - Run causal Sliding-Window Attention with window size $W(j)$ (RoPE and softmax in `float32`), apply the elementwise sigmoid output gate before `o_proj` (matching Inkling 2 Mini / Qwen3-Next), and project back to $d$:
     $$\Delta_{\text{attn}} = \left(\text{SWA}_{W(j)}(Q, K, V) \odot G\right) W_o^{(\ell)}$$
   - **Two-Window Depth-Block Schedule (`W_local`, `W_last`):** Every depth block of $S_{\text{depth}}$ layers uses just **two** sliding window sizes:
     $$W(j) = \begin{cases} W_{\text{last}} & j \bmod S_{\text{depth}} == S_{\text{depth}} - 1 \quad (\text{last layer of each depth block}) \\ W_{\text{local}} & \text{otherwise} \quad (\text{all preceding layers in the depth block}) \end{cases}$$
     Setting $W_{\text{last}} > W_{\text{local}}$ lets the final layer of each depth block aggregate broader context right before that depth block is committed onto the `DepthMix` stack (while $W_{\text{last}} = W_{\text{local}}$ recovers uniform SWA).
   - *Why gate SWA output?* Softmax attention must distribute probability mass summing to 1 even over filler/irrelevant window tokens; the input-dependent sigmoid gate $G \in (0, 1)^{H \cdot d_h}$ gives every channel a clean no-op / suppression path without needing attention sinks.

2. **Depth-Block Commit / Partial Accumulation (Inkling 2 Mini Boundary Rule):**
   - If $j \bmod S_{\text{depth}} == 0$:
     - Commit the completed prior depth block onto the stack (at $j = 0$, this commits **`b_0 = UnitRMS(tok_emb)`**!):
       $$\text{stack}.\text{append}\!\left(\text{UnitRMS}(c)\right), \qquad R \leftarrow R + 1$$
     - Reset the live partial residual for the new depth block:
       $$c \leftarrow \Delta_{\text{attn}}$$
   - Else:
     - Accumulate into the active depth block's partial residual:
       $$c \leftarrow c + \Delta_{\text{attn}}$$

3. **FFN Sublayer (Dense SwiGLU or Fine-Grained Top-$k$ SwiGLU MoE):**
   - Mix depth sources (now including the newly committed block when $j \bmod S_{\text{depth}} == 0$) and apply Pre-RMSNorm:
     $$u_{\text{ffn}} = \text{DepthMix}(\text{stack},\ c;\ q_{\text{ffn}}^{(\ell)}), \qquad x_n = \text{mlp\_norm}^{(\ell)}(u_{\text{ffn}})$$
   - **Option A — Dense SwiGLU** (used when $N_e = 0$, or on the first `dense_first_n` Prelude layers for early token-level stability):
     $$\Delta_{\text{ffn}} = \text{SwiGLU}^{(\ell)}(x_n)$$
     with separate bias-free `w_gate`, `w_up`, `w_down` of width $d_{\text{ff}}$.
   - **Option B — Fine-Grained Top-$k$ SwiGLU MoE with Aux-Loss-Free Load Balancing & Optional Shared Expert** ($N_e > 0$ routed experts, $k_{\text{act}} \le N_e$ active per token, $n_{\text{shared}} \in \{0, 1\}$ shared expert):
     - **FP32 Sigmoid Router (bias-free):** Compute expert affinities strictly in `float32`:
       $$s = \sigma\!\left(x_n W_{\text{router}}^{(\ell)\top}\right) \in (0, 1)^{N_e}, \qquad W_{\text{router}}^{(\ell)} \in \mathbb{R}^{N_e \times d}$$
     - **Aux-Loss-Free Biased Selection / Unbiased Combining (DeepSeek-V3 / Inkling 2 Mini):** Maintain a non-gradient bias buffer $b^{(\ell)} \in \mathbb{R}^{N_e}$ (`requires_grad = False`). Select the top-$k$ expert indices using the **biased** scores $s + b^{(\ell)}$, but compute normalized combining weights strictly from the **unbiased** affinities $s_i$:
       $$\mathcal{T} = \text{TopK}\!\left(s + b^{(\ell)},\ k_{\text{act}}\right), \qquad w_i = \gamma_{\text{moe}} \cdot \frac{s_i}{\sum_{m \in \mathcal{T}} s_m + \epsilon} \quad (i \in \mathcal{T})$$
       where $\gamma_{\text{moe}}$ is `routed_scaling_factor` (default `1.0`, optionally `2.0–2.5` at large $N_e$) and $\epsilon = 10^{-6}$ (computed in `float32`). Because $b^{(\ell)}$ never enters $w_i$ or the gradient graph, load balancing introduces **zero auxiliary-loss gradient interference**.
     - **Fine-Grained Routed + Optional Shared Expert Output:** Each routed expert $i \in \{0, \dots, N_e - 1\}$ is a bias-free SwiGLU of fine-grained width $d_{\text{ff,exp}}$ (aligned to a multiple of `64` or `128`, typically chosen so $(k_{\text{act}} + n_{\text{shared}}) \cdot d_{\text{ff,exp}} \approx d_{\text{ff,dense}}$). When `n_shared = 1`, an always-active bias-free SwiGLU shared expert runs in parallel (default width $d_{\text{ff,shared}} = d_{\text{ff,exp}}$, or a custom multiple):
       $$\Delta_{\text{ffn}} = \sum_{i \in \mathcal{T}} w_i\,\text{SwiGLU}_i^{(\ell)}(x_n) \;+\; \mathbb{I}[n_{\text{shared}} > 0]\,\text{SwiGLU}_{\text{shared}}^{(\ell)}(x_n)$$
     - **Post-Step Aux-Loss-Free Bias Update (`torch.no_grad()`):** After each optimizer step, let $c_e^{(\ell)}$ be the total token-routing count for expert $e$ across the step (all micro-batches, and all $K$ loops for Core layers) and $\bar{c}^{(\ell)} = \frac{1}{N_e}\sum_{e=0}^{N_e-1} c_e^{(\ell)}$ be the mean load. Update:
       $$b_e^{(\ell)} \leftarrow b_e^{(\ell)} + u \cdot \text{sign}\!\left(\bar{c}^{(\ell)} - c_e^{(\ell)}\right)$$
       Use $u = 10^{-3}$ during warmup and stable WSD phases, and **freeze $u = 0$ during the final WSD decay phase** so routing assignments settle cleanly during cooldown. No auxiliary load-balance loss term is added to $\mathcal{L}$.
     - **Looped Core MoE Dynamics:** Inside Stage 2, physical Core layer $\ell$ shares $W_{\text{router}}^{(\ell)}$, $b^{(\ell)}$, and its expert weights across all $K$ loops, **re-routing every token dynamically on each loop $p = 0, \dots, K - 1$** as `DepthMix` updates $u_{\text{ffn}}$. This enables loop-conditional expert specialization (e.g., distinct transport vs. refinement experts) at zero extra parameter cost. Load counts $c_e^{(\ell)}$ MUST accumulate across **all $K$ loops** before updating $b^{(\ell)}$.
   - Accumulate into the active depth block's partial residual:
     $$c \leftarrow c + \Delta_{\text{ffn}}$$

> **Automatic Token-Embedding Access:** Because $j = 0$ commits `b_0 = UnitRMS(h^(0))` at slot `0` before the very first FFN, **every FFN (`j >= 0`), every Attention (`j >= 1`), every loop iteration of the Core, every Coda layer, and the final readout** can attend directly to the token embedding `b_0` via `DepthMix` without manual addition!

---

### 2.4 Three-Stage Forward Flow (Prelude → Block-Recurrent Core → Coda)

#### Stage 1: Unlooped Prelude (`L_pre` layers, `K = 1`)
- Runs logical layers $j = 0, \dots, L_{\text{pre}} - 1$ once over all $T_{\text{aug}}$ tokens (or streams sequence-block by sequence-block with a rolling $(W(j) - 1)$ KV cache per layer—bit-equivalent).
- Produces `(stack_pre, cur_pre)` with $R_{\text{pre}} = \lceil L_{\text{pre}} / S_{\text{depth}} \rceil$ completed depth blocks (always including `b_0 = UnitRMS(tok_emb)`).

#### Stage 2: Block-Recurrent Looped Core (`L_core` physical layers × constant `K` loops)
- Maintain a pure **KV-only** cross-sequence-block carry per physical core layer $\ell \in \{0, \dots, L_{\text{core}} - 1\}$ sized to its window $W_\ell \in \{W_{\text{local}}, W_{\text{last}}\}$:
  $$K_{\text{carry}}^{(\ell)},\ V_{\text{carry}}^{(\ell)} \in \mathbb{R}^{B \times H_{\text{kv}} \times (W_\ell - 1) \times d_h}$$
  zero-initialized and masked out on sequence block $c = 0$ (and partially masked on early blocks whenever $W_\ell - 1 > c \cdot M_{\text{eff}}$).
- For each sequence block $c = 0, \dots, N_{\text{blk}} - 1$:
  - Slice the token-wise Prelude depth state for block $c$:
    `stack_c = stack_pre[:, :, c*M_eff : (c+1)*M_eff, :]`, `cur_c = cur_pre[:, c*M_eff : (c+1)*M_eff, :]`.
  - Run **constant $K$ loops** ($p = 0, \dots, K - 1$) in parallel over all $M_{\text{eff}}$ tokens of block $c$:
    - Inside loop $p$, run physical core layers $\ell = 0, \dots, L_{\text{core}} - 1$ (logical index $j = L_{\text{pre}} + p \cdot L_{\text{core}} + \ell$) using the exact Section 2.3 Block AttnRes update, attending causally (window $W_\ell$) to $\text{cat}([K_{\text{carry}}^{(\ell)}, K_c^{(\ell)}])$ and $\text{cat}([V_{\text{carry}}^{(\ell)}, V_c^{(\ell)}])$ with global RoPE positions $[c M_{\text{eff}}, (c+1) M_{\text{eff}})$.
    - Notice how depth blocks accumulate cleanly across loops $p = 0 \dots K - 1$: on loop $p$, `stack_c` contains `b_0` (tok emb), all Prelude depth blocks, and all committed depth blocks from prior loops $0 \dots p - 1$, while `cur_c` holds the live partial sum of the active depth block!
  - **KV-Only Cross-Sequence-Block Carry Update:** After the **final loop** $p = K - 1$ only, overwrite $(K_{\text{carry}}^{(\ell)}, V_{\text{carry}}^{(\ell)})$ with the trailing $W_\ell - 1$ entries of $\text{cat}([K_{\text{carry}}^{(\ell)}, K_c^{(\ell)}])$ and $\text{cat}([V_{\text{carry}}^{(\ell)}, V_c^{(\ell)}])$ at every core layer $\ell$. Taking the trailing slice from the concatenated buffer automatically handles **both** $W_\ell \le M_{\text{eff}}$ and wider $W_{\text{last}} > M_{\text{eff}}$ (carrying KVs cleanly across multiple sequence blocks). Intermediate loops ($p < K - 1$) never touch the carry, and no depth-stack vectors are carried horizontally across sequence blocks.
- Assemble the post-Core depth state `(stack_core, cur_core)` across sequence blocks $c = 0 \dots N_{\text{blk}} - 1$.

> **Core query & router sharing:** Core physical weights (`q/k/v/g/o_proj`, dense/MoE SwiGLU experts, `W_router`, `expert_bias`, RMSNorms) are shared across all $K$ loops, while tokens re-route through `W_router` independently on each loop $p$. By default, `attn_res_query` and `ffn_res_query` are also **shared per physical core layer** (so the core remains agnostic to the number of depth blocks $R$ and generalizes if $K$ is varied); for fixed-$K$ pretraining, per-loop queries $q^{(p, \ell)}$ are an optional lightweight override (`2 * K * L_core * d` total params).

#### Stage 3: Unlooped Coda (`L_post` layers, `K = 1`) & Readout
- Runs logical layers $j = L_{\text{pre}} + K L_{\text{core}}, \dots, L_{\text{eff}} - 1$ once over `(stack_core, cur_core)` (parallel in training, bit-equivalent rolling $(W(j) - 1)$ KV cache per layer at streaming inference).
- **Output DepthMix:** After the final Coda layer, attend over the complete depthwise stack (including `b_0`, Prelude, all Core loop blocks, Coda blocks, and the final live partial sum):
  $$h_{\text{mixed}} = \text{DepthMix}\!\left(\text{stack}_{\text{final}},\ c_{\text{final}};\ q_{\text{out}}\right)$$
- Strip `<BOB>` slots (index `0` of every sequence block) and trim right-padding back to length $T$:
  $$h_{\text{real}} = h_{\text{mixed}}.\text{view}(B, N_{\text{blk}}, M_{\text{eff}}, d)[:, :, 1:, :].\text{reshape}(B, T_{\text{pad}}, d)[:, :T, :]$$
- Final RMSNorm and untied output projection:
  $$\text{logits} = \text{lm\_head}\!\left(\text{final\_norm}(h_{\text{real}})\right)$$

---

## 3. Depth Stack Budget & Constant-Memory Guarantee

A key synergy of combining **Block AttnRes** with **Block-Recurrent Looped SWA** is that because $K$ is **constant** at all sequence lengths $T$, the total number of depth blocks $R_{\max}$ is **small and strictly constant**:
$$R_{\max} = \frac{L_{\text{pre}} + K \cdot L_{\text{core}} + L_{\text{post}}}{S_{\text{depth}}} = \frac{L_{\text{eff}}}{S_{\text{depth}}}$$
(Because $j = 0$ commits `b_0`, and each subsequent boundary $j = S_{\text{depth}}, 2S_{\text{depth}}, \dots$ commits the completed block of $S_{\text{depth}}$ layers, `Output DepthMix` attends over $R_{\max}$ committed stack slots plus 1 live partial sum $c_{\text{final}}$.)

Choosing $S_{\text{depth}}$ so that $R_{\max} \in [4, 16]$ (e.g., $S_{\text{depth}} = 2$ for small models, $S_{\text{depth}} = 4\text{–}6$ for larger models) keeps `DepthMix` memory and compute negligible (`< 1%` FLOPs) and directly compatible with fused register-resident `k_depth_mix` kernels (cf. Inkling 2 Mini's `MAX_DEPTH_BLOCKS = 16`).

---

## 4. Training Objective: Per-Loop Deep Supervision

After each core loop $p \in \{0, \dots, K - 1\}$, the assembled depth state $(\text{stack}^{(p)}, c^{(p)})$ is already a valid input to Stage 3:

- **Default (Full-Coda Deep Supervision — recommended when $L_{\text{post}} \le L_{\text{core}}$):**
  Pass each loop's $(\text{stack}^{(p)}, c^{(p)})$ through the weight-shared Coda + `Output DepthMix` + `final_norm` + `lm_head` to obtain $\text{logits}^{(p)}$:
  $$\mathcal{L} = \frac{1}{K} \sum_{p=0}^{K-1} \text{CE}\!\left(\text{logits}^{(p)},\ y\right)$$
  At inference, Coda runs **only once** on $p = K - 1$.

- **Lightweight Alternative (Direct Auxiliary Readout — for deeper Codas):**
  Run Coda only on $p = K - 1$, and apply `Output DepthMix` + `final_norm` + `lm_head` directly to intermediate core loops $p = 0 \dots K - 2$ with weight $\alpha = 0.25$:
  $$\mathcal{L} = \text{CE}\!\left(\text{logits}_{\text{coda}}^{(K-1)},\ y\right) + \frac{\alpha}{K - 1} \sum_{p=0}^{K-2} \text{CE}\!\left(\text{logits}_{\text{direct}}^{(p)},\ y\right)$$

- **Cross-Block BPTT:** Backpropagate end-to-end through `(K_carry, V_carry)` across all training sequence blocks (`stop_grad_blocks = False`) over at least 4–6 sequence blocks (optional truncated BPTT every $C_{\text{tbptt}} \ge 4$ sequence blocks for very long training contexts).

---

## 5. Geometry Rules, Initialization & Optimizer Partitioning

### 5.1 Critical Sequence-Block Reach Constraint
Let $R_{\text{blk}} = (S_{\text{depth}} - 1)(W_{\text{local}} - 1) + (W_{\text{last}} - 1)$ be the causal reach of one depth block. Prelude and Coda run `K = 1` pass and do **not** extend cross-block recurrence reach; reliable long-range state transport across sequence blocks requires:
$$B_{\text{seq}} - \left(\max(W_{\text{local}}, W_{\text{last}}) - 1\right) \ \lesssim\ 0.55 \cdot K \cdot \frac{L_{\text{core}}}{S_{\text{depth}}} \cdot R_{\text{blk}}$$
*(Widening $W_{\text{last}}$ simultaneously boosts cross-block KV information capacity and the maximum safe sequence block size $B_{\text{seq}}$.)*

### 5.2 Initialization
- `tok_emb`, `lm_head`, `q/k/v/g_proj`, dense & MoE (routed + shared) `w_gate`, `w_up`, and MoE `W_router`: $\mathcal{N}(0,\ 0.02)$ (so at init $x_n W_g \approx 0 \implies \sigma(\cdot) \approx 0.5$ and router affinities $s \approx 0.5$ with clean non-saturating gradients).
- Residual output projections (`o_proj`, and dense/routed/shared `w_down`) across all three stages: $\mathcal{N}\!\left(0,\ \frac{0.02}{\sqrt{2 L_{\text{eff}}}}\right)$.
- All `RMSNorm` scales (`tok_emb_norm`, `attn_norm`, `mlp_norm`, `final_norm`): `1.0`.
- All Block AttnRes pseudo-queries (`attn_res_query`, `ffn_res_query`, `output_res_query`): **`0.0`** (exact uniform depth weighting at step 0).
- All MoE aux-loss-free load-balancing biases (`expert_bias` $b^{(\ell)}$): **`0.0`** (registered as non-trainable buffers, `requires_grad = False`).

### 5.3 Optimizer Partitioning (Moonlight Muon + AdamW)
| Parameter Group | Optimizer | Included Modules | Weight Decay |
| :--- | :--- | :--- | :--- |
| **Hidden 2D Matrices** | **Moonlight Muon** | All hidden 2D weights inside `blocks_pre`, `blocks_core`, `blocks_post`: `q/k/v/g/o_proj`, dense `w_gate/w_up/w_down`, and **every routed & shared MoE expert's** `w_gate/w_up/w_down` *(if routed experts are stored as packed 3D tensors `(N_e, d_out, d_in)`, orthogonalize each expert's 2D slice `[e]` independently via Newton-Schulz — never flatten across `N_e`)* | `0.01` (decoupled) |
| **I/O & Router 2D Tables** | **AdamW** | `tok_emb.weight`, `lm_head.weight`, and all MoE **`W_router`** weights *(never Muon — router rows act as classification prototypes like `lm_head`)* | `0.0` (or `0.01` at LLM scale) |
| **1D Norms & AttnRes Queries** | **AdamW** | All `RMSNorm.weight` + all 1D `attn_res_query`, `ffn_res_query`, `output_res_query` | `0.0` |
| **Non-Gradient Buffers** | **None (Sign Rule)** | MoE `expert_bias` $b^{(\ell)}$ (`requires_grad = False`, updated post-step via $b_e \leftarrow b_e + u \cdot \text{sign}(\bar{c} - c_e)$ under `torch.no_grad()`) | N/A |

- **Schedule & Clipping:** WSD (linear warmup → `80%` stable → `20%` linear decay to `0.0`, freezing MoE bias update rate $u = 0$ during the final `20%` decay), global grad norm clip `1.0`, `torch.compile` enabled by default.

### 5.4 Complexity Summary
Let $\bar{W} = \frac{(S_{\text{depth}} - 1) W_{\text{local}} + W_{\text{last}}}{S_{\text{depth}}}$ be the average window per layer and $L_{\text{phys}} = L_{\text{pre}} + L_{\text{core}} + L_{\text{post}}$.
- **Compute:** $O(T \cdot L_{\text{eff}} \cdot (\bar{W} d + d_{\text{ff,act}} d)) = O(T)$ linear in sequence length $T$, where $d_{\text{ff,act}} = (k_{\text{act}} + n_{\text{shared}}) d_{\text{ff,exp}}$ for MoE layers (constant w.r.t. total expert count $N_e$, with `< 1%` overhead from `DepthMix` over $R_{\max} \le 16$ depth blocks).
- **Streaming Memory:** $O(1)$ w.r.t. $T$ — $2 \cdot L_{\text{phys}} \cdot (\bar{W} - 1) \cdot d_{\text{kv}}$ KV cache elements + $(R_{\max} + 1) M_{\text{eff}} d$ active-block depth stack scratch (unaffected by MoE).

---

## 6. Reference Configuration Presets

| Preset | `L_pre / L_core / L_post` | `K` (`L_eff`) | `S_depth` (`R_max`) | `d_model` (`H`) | FFN (`d_ff` or `N_e / k_act + sh @ d_ff_exp`) | `(W_local, W_last)` | `B_seq` (`M_eff`) | Approx. Params (Total / Active\*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BRL-SWA-Tiny`** | `2 / 4 / 2` | `4` (`20`) | `2` (`10`) | `128` (`4`) | Dense `384` | `(8, 8)` or `(8, 16)` | `48` (`49`) | `~1.8M` / `~1.8M` |
| **`BRL-SWA-Small`** | `2 / 4 / 2` | `4` (`20`) | `2` (`10`) | `512` (`8`) | Dense `1408` | `(32, 64)` | `256` (`257`) | `~28M` / `~28M` |
| **`BRL-SWA-Small-MoE`** | `2 / 4 / 2` | `4` (`20`) | `2` (`10`) | `512` (`8`) | MoE `16 / 2 + 1sh @ 448` | `(32, 64)` | `256` (`257`) | `~104M` / `~27M` |
| **`BRL-SWA-Base`** | `4 / 8 / 4` | `4` (`40`) | `4` (`10`) | `1024` (`16`) | Dense `2816` | `(64, 256)` | `768` (`769`) | `~222M` / `~222M` |
| **`BRL-SWA-Base-MoE`** | `4 / 8 / 4` | `4` (`40`) | `4` (`10`) | `1024` (`16`) | MoE `32 / 4 + 1sh @ 512` | `(64, 256)` | `768` (`769`) | `~914M` / `~210M` |

*\*Approximate non-embedding parameters across all $L_{\text{phys}}$ physical layers; "Active" reports unique physical weights activated per token per pass (the Looped Core executes $K$ times per token). Set `n_shared = 0` to omit the shared expert, or `dense_first_n = L_pre` to keep Prelude layers dense.*

---

## 7. Mandatory Implementation Verification Checklist

Before launching any training run of `BRL-SWA`, verify all seven checks automatically in `float64`:

1. **DepthMix Unit Test:** With `q = 0`, verify `DepthMix([b_0..b_{R-1}], c; 0)` equals the exact arithmetic mean $\frac{1}{R+1}(\sum_r b_r + \text{UnitRMS}(c))$ to `< 1e-12`, and verify `b_0` matches `UnitRMS(tok_emb_norm(tok_emb(x_aug)))` identically across all stages.
2. **Streaming vs. Parallel Equivalence (Prelude & Coda):** Block-by-block streaming execution of Prelude and Coda (with rolling `(W(j) - 1)` KV caches and token-wise `DepthMix`) matches full-sequence causal SWA + Block AttnRes to `< 1e-10`.
3. **Zero-Init Gradient Flow to `b_0`:** At initialization (`q = 0`), verify gradients flow non-trivially to `tok_emb`, `b_0`, every Prelude/Core/Coda depth block, and every `*_res_query`.
4. **Strict Causality:** Gradient of sequence block `0` outputs with respect to all tokens in sequence blocks `>= 1` is **identically `0.0`**.
5. **Multi-Block Causal Reach:** Gradient of the final token of sequence block `N_blk - 1` (strictly beyond single-pass reach $L_{\text{phys}} \cdot (\bar{W} - 1)$) with respect to token `0` is strictly `> 0.0`.
6. **Optimizer Partition Assertion:** `muon_params + adamw_io_router_params + adamw_nodecay_params == total_trainable_params`, with every `*_res_query` in `adamw_nodecay_params` (`weight_decay = 0.0`), every MoE `W_router` in `adamw_io_router_params` (never Muon), and zero `expert_bias` buffers in any optimizer group.
7. **MoE Routing & Aux-Loss-Free Bias Isolation (when $N_e > 0$):** Verify that (a) perturbing `expert_bias` changes top-$k$ indices $\mathcal{T}$ without changing combining weights $w_i$ for a fixed selected set $\mathcal{T}$, (b) `expert_bias.requires_grad == False`, (c) packed 3D expert tensors `(N_e, d_out, d_in)` are orthogonalized slice-by-slice in Muon, and (d) Core layer load counts $c_e^{(\ell)}$ sum across all $K$ loops (`sum(c_e) == K * k_act * total_routed_tokens`).
