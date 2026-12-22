# Persistence

The research goal is an architecture that achieves efficient, high-capacity persistence, meaning that it can carry large amounts of information indefinitely in $\mathcal{O}(T)$ without corruption.

The block recurrence architecture has native unbounded context in $\mathcal{O}(T)$, bounded by information capacity instead of context length. It is a recurrent neural network with a fixed-size state, but overcomes the efficiency and information flow bottlenecks that have long plagued RNNs via block recurrence that uses a KV cache as a ring buffer state.

This project showcases two architectures: a dynamically looped one in $\mathcal{O}(T^2)$ and a block-recurrent one in $\mathcal{O}(T)$. The former serves as intuition and inspiration for the latter. A specification for a third, more robust architecture better suited for real use cases is given at the end ([BRL_SWA_SPEC.md](BRL_SWA_SPEC.md)). For full experimental tables, architecture details, and one-command reproduction instructions, see [BENCHMARKS.md](BENCHMARKS.md).

## Motivation

The motivation is an $\mathcal{O}(T)$ architecture that can be efficiently trained on GPU hardware, generalizes beyond context lengths seen during training, and has a recurrent state of arbitrarily large fixed capacity.

Common transformer designs suffer from degradation when used on contexts longer than those they were trained on. This often necessitates context compaction, where the model replaces its context with a compressed summary when the context is nearly full. This behavior is nondifferentiable, and so is trained with reinforcement learning. RL, however, is very inefficient relative to pretraining methods. If context compaction were differentiable, it could be trained end-to-end via backpropagation.

The quadratic complexity of attention limits the context length that can be efficiently trained in practice. Even sparse attention is ultimately $\mathcal{O}(T^2)$ because of the indexer. Linear attention is $\mathcal{O}(T)$, but is severely information bottlenecked. For example, at 1M context, Kimi K3 uses up to 10s of GB of KV cache but less than 1 GB of RAM for linear attention despite there being more linear attention layers.

Conventional recurrent neural networks are $\mathcal{O}(T)$, but their token-by-token sequential nature is a major bottleneck for efficient GPU utilization.

## Design Intuition

### Stacked Sliding Window Attention (SSWA)
A large recurrent state that is unique to each token would consume a lot of memory as each token would need to carry its own large state during training. This can be alleviated by amortizing a large state across many tokens. One solution is a ring buffer of size $W$, shared across $W$ tokens. Sliding window attention naturally uses a ring buffer for inference and supports arbitrarily large window sizes, matching this perfectly, and is chosen as the state holder. However, pure sliding window attention has a bounded context reach of

$$\mathrm{reach}_{S} = \sum_{i=1}^{N} (W_i - 1),$$

where $N$ is the number of distinct layers and $W_i$ is the $i$th SWA layer's window size.

![With a three-position causal window, layer 1 can move information from position 0 to 2. Layer 2 can then move it from 2 to 4. The lighter blue nodes are also reachable from 0.](figures/01-stacked-reach.svg)

*Figure 1. Start at position 0 and follow the arrows upward. With a window of three, each layer can move a signal two positions. A path shows possible influence, without guaranteeing exact recall.*

Note that this is the maximum reach for information generally, not the farthest a single attention layer can losslessly reach via its own retrieval mechanism, which is $\max_{i} (W_i - 1)$. Information can generally be compressed and shuttled farther than any single layer can reach on its own.

### Looped Sliding Window Attention (LSWA)
Increasing the number of layers extends the reach, but unbounded context would require an unbounded number of layers. A model with a finite number of weights can achieve unbounded reach via layer looping.

The latent after each loop is normalized with RMSNorm and added to the token embedding as the input to the next loop. Without interloop normalization, the residual pathway would tend to grow in magnitude, and each loop would have a diminishing effect, choking information propagation. Reinjecting the token embedding each loop keeps the token information from vanishing in later loops.

![The token embedding enters the shared SWA stack. A single RMSNorm normalizes the stack output. The same normalized vector feeds the logit projection and returns to the addition node, where it is added to the original embedding for the next pass.](figures/02-loop-feedback.svg)

*Figure 2. RMSNorm normalizes the loop output once. The same vector feeds the logit projection and is added to the original token embedding for the next pass.*

$$\mathrm{reach}_{L} = L \cdot \mathrm{reach}_{S},$$

where $L \geq 1$ is the number of loops or passes.

For the first token to reach the last token, $\mathrm{reach}_{L}$ must be $T - 1$, where $T$ is the context length, so the number of loops needed is

$$L \geq \left\lceil \frac{T-1}{\mathrm{reach}_{S}} \right\rceil$$

The compute cost is proportional to

$$C \propto L \cdot T \geq \left\lceil \frac{T-1}{\mathrm{reach}_{S}} \right\rceil \cdot T$$

This method is $\mathcal{O}(T^2)$ because the degree of $T$ in $C$ is $2$.

![All 13 positions run through the same pair of layers three times. The leading edge of the signal from 0 reaches 4, then 8, then 12. Each pass adds four more positions.](figures/03-looped-reach.svg)

*Figure 3. Read from the bottom up. Position 12 can first receive information from position 0 on pass 3. For a longer sequence, the model needs more passes over every token to span the full distance.*

### Block Recurrent Sliding Window Attention (BR SWA)
My $\mathcal{O}(T)$ solution is block recurrence. Instead of continuously looping every past token as the context grows, block recurrence processes a $B$-sized block of tokens for a fixed number of loops ($L$), then retains only the last loop's keys and values. The next block will have access to those KVs from its first loop, which can allow information to flow indefinitely.

Consider the worst-case information propagation scenario: information is just barely reachable by the next block at the first block token of the $N$th distinct SWA layer. It must reach at least the same relative spot in the block after it. It has $L - 1$ more loops from that point, so it can reach another $(L - 1) \cdot \mathrm{reach}_{S}$ tokens. The same spot in the next block is $B$ tokens along, so

$$(L - 1) \cdot \mathrm{reach}_{S} \geq B,$$

where $B$ is the block size.

![Follow the first position at the output of SWA 2 in the first pass of each block. In block A, the signal at 0 reaches 2 at SWA 1 in pass 2. The cached key and value at 2 let SWA 2 in block B read it at 4 in pass 1. The same two hops repeat from 4 to 6 to 8. The diagram only traces the SWA 2 cache.](figures/04-block-staircase.svg)

*Figure 4. Follow 0 to 2 to 4. Position 2 supplies a cached key and value to SWA 2 in block B. This example counts four positions per block, including the boundary token, and uses two passes per block.*

Note that at least 2 loops are needed, 2 passes through the distinct layers. If the equation holds, information can flow an unbounded distance in theory with the model bounded by information capacity rather than context length.

Compute is $\mathcal{O}(T)$, proportional to

$$C \propto T \cdot L$$

Increasing $L$ can increase the effective depth of the model and improve latent space reasoning ability. Looped models, such as the Astra series from OpenAI, have demonstrated far greater token efficiency than feedforward models.

Unlike conventional RNNs that process tokens sequentially, BR SWA processes the tokens within each block in parallel. This reduces the number of sequential recurrence steps from $T$ to about $T/B$, allowing much greater GPU utilization while retaining a large recurrent state.

#### Beginning of Block Token

A beginning-of-block (BOB) token is prepended to each block of tokens. This token marks the boundary between blocks, and without it, the architecture does not generalize as well for contexts longer than what was seen during training. The suspected reason is that the previous block's KVs are from the final loop, which may differ from the loop of the current block's KVs. The BOB token signals to the model where that transition occurs. Otherwise, the model would have to infer the block boundaries itself. Block beginning and intrablock vector injections were tried, and they alleviated the issue to a large degree, but not quite as well as BOB tokens.

![For SWA 2 on the first pass of block B, the window at the beginning-of-block token contains the final two entries from block A and the BOB token itself. One prior entry remains at 5 and none at 6. Information may still propagate through current-block states.](figures/05-boundary-window.svg)

*Figure 5. At position 4, the beginning-of-block token can attend to positions 2 and 3 from the last pass of block A. By position 6, all three entries in this layer’s window come from block B.*

## Information Capacity

Despite linear attention theoretically supporting unbounded context at $\mathcal{O}(T)$, information capacity turns out to be one of its main bottlenecks compared to standard attention.

For example,

Kimi K3 has 96 linear attention heads, each with a $128 \times 128$ state matrix. With 69 linear attention layers, that comes out to $\approx 1.085 \times 10^{8}$ floats. At FP32, that's about 434 MB of memory as an upper bound excluding the short convolutions.

Kimi K3 uses multi latent attention (MLA) with about 576 floats for each KV latent. For 24 MLA layers at the maximum 1,048,576 context, that comes out to about $1.45 \times 10^{10}$ floats. At BF16, that's about 29 GB as an upper limit, a far greater upper bound on capacity than that of linear attention despite fewer layers at lower precision.

The information capacity of BR SWA is bounded by

$$\sum_{i=1}^{N} (W_i - 1) \cdot 2 d_{\mathrm{kv}} \cdot p,$$

where $d_{\mathrm{kv}}$ is the KV dimension per layer (equal to $d$ for MHA, $H_{\mathrm{kv}} d_h$ for GQA, or half the compressed latent size for MLA, with the factor of $2$ for keys and values) and $p$ is the float precision in bits (or bytes).

If a window size is 1, there can be no information propagation from one token to the next, so the state capacity for that layer is 0.

Compute scales linearly with window size as $\mathcal{O}(T \cdot W \cdot L)$ (i.e., $\mathcal{O}(W)$ per token per pass), remaining $\mathcal{O}(T)$ as long as the window sizes are fixed. The consequence of fixed window sizes is that information capacity is bounded, but it can be set as large as one wants.

## Information Persistence Experiment

Ideally, a model should be persistent with high capacity, meaning that it can carry large amounts of information indefinitely in $\mathcal{O}(T)$ without corruption.

This experiment trains and evaluates models on copying a data sequence from the beginning of the context through filler tokens to the very end of the context. Standard transformers are good at this task within the training distribution, but require $\mathcal{O}(T^2)$ compute and don't generalize well beyond the context lengths they were trained on. Linear attention can solve the task in $\mathcal{O}(T)$ and generalize well beyond training context lengths, but suffers from much less capacity than standard attention.

The context is structured as a sequence of data tokens, followed by some number of padding tokens, and ending with the same data token sequence.

`[COPY_START, [data], COPY_END, [padding], PASTE_START, [data], PASTE_END]`

The task is to carry the data sequence through an arbitrary number of padding tokens. Both the looped SWA and the block recurrence SWA architectures show strong generalization far beyond the sequence lengths seen during training. See [BENCHMARKS.md](BENCHMARKS.md) for the full experimental setup, numbers, and one-command reproduction script.

The following heatmap depicts the relationship between accuracy and the number of loops.

![Token accuracy and exact match across padding lengths and loop counts for LSWA and BR SWA.](results/wavefront_heatmap.png)

As shown in the top quadrants in the heatmap, looped SWA propagates the data with high accuracy far beyond the training cutoff given sufficient loops. The number of loops needed is linear with respect to the number of padding tokens, as the theory predicts.

The bottom quadrants show block recurrent SWA achieving 100% accuracy with only 4 loops by virtue of block recurrence. It also generalizes beyond the training cutoff.

The graph below shows a comparison between the LSWA and BR SWA models.

![Accuracy, latency, behavior across block offsets and cross-entropy for the two architectures.](results/showcase.png)

The BR SWA variant demonstrates nearly perfect accuracy all the way to the evaluation cutoff at 64k padding tokens (`100.00%` exact across all evaluated powers of two up to `P = 65,536`, and `99.97%` across all 48 extrapolated phases). The LSWA variant's accuracy varies between 97% and 100% throughout and doesn't show monotonic degradation. BR SWA is far more efficient, being $\mathcal{O}(T)$ vs LSWA's $\mathcal{O}(T^2)$ complexity — measuring `20×` faster at 8k padding tokens and projecting to $\approx 77\times$ faster at 32k.

## Third Arch

Some additional components can be added to the block recurrence sliding window attention base to make it more robust for real-world use cases. The full specification is in [BRL_SWA_SPEC.md](BRL_SWA_SPEC.md).

### Prelude and Coda

The base architecture can be sandwiched between encoder and decoder layers specialized for different jobs. The Prelude and Coda have limited reach as they are not looped, but can be run fully in parallel. The recurrent module supports unbounded reach, but each recurrent block must be run sequentially.

### Attention Gates

Standard attention has no direct way to attend to nothing if there is nothing relevant in context. Such models tend to develop that capability by treating some tokens as sink tokens. The beginning-of-sequence (BOS) token is a common sink token. This can cause issues if sink tokens are evicted, for example, if the ring buffer for SWA evicts the BOS token. Attention gates give the model the native ability to mask out the attention output, achieving the capability of turning attention off, effectively attending to nothing without using sink tokens.

### Attention Residuals

The residual pathway can be an information bottleneck when there are many layers and loops fighting to read information from and write information to the stream. Attention residuals alleviate this by allowing a layer to selectively read from the outputs of other layers, similar to how attention allows one token to selectively read from past tokens. In practice, layers are organized into depth blocks, and each block output may be attended to, which reduces the quadratic compute burden of attention residuals.

### Mixture of Experts

MoE decouples weight capacity from compute by allowing a model to select a subset of weights to activate for each token, enabling large models to be far more compute-efficient.

![Each sequence block starts with BOB and 256 real tokens. After embedding and RMSNorm, the two-layer Prelude runs once. The four-layer Core runs four times per block with shared weights. Each loop reads prior keys and values, but only the final loop updates the cache. The two-layer Coda runs once. DepthMix combines each token’s embedding, prior depth blocks and live residual. The output mix precedes BOB and padding removal, final RMSNorm and the untied projection.](figures/06-brl-swa.svg)

*Figure 6. Each two-layer depth block uses windows of 32 and 64 tokens. Every core loop reads the same incoming KV cache and routes each token to experts again.*
