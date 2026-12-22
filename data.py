"""Variable-padding copy-paste benchmark separating effective context length from information.

Sequence format (base vocab_size = 5 + V = 15 for V = 10 digits):
    [COPY_START, d_0..d_{N-1}, COPY_END, FILL * P, PASTE_START, d_0..d_{N-1}, PASTE_END]

For N = 8, V = 10:
  - Payload entropy:  H = 8 * log2(10) = 26.58 bits
  - Copy distance:    Delta = N + 1 + P = 9 + P tokens
  - Training padding: P ~ log_mix(0, P_max=192)  (50% log-uniform + 50% uniform),
                      right-padded with FILL to static length (2*N + 4 + P_max) for torch.compile.
  - Loss mask:        Cross-entropy ONLY on paste targets [d_0..d_{N-1}, PASTE_END].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

COPY_START = 0
COPY_END = 1
PASTE_START = 2
PASTE_END = 3
FILL_TOKEN = 4
DATA_OFFSET = 5


@dataclass(frozen=True)
class CopyPasteTask:
    num_data_tokens: int = 10
    seq_len: int = 8
    max_pad: int = 192

    @property
    def base_vocab_size(self) -> int:
        return DATA_OFFSET + self.num_data_tokens

    @property
    def total_len(self) -> int:
        return 2 * self.seq_len + 4 + self.max_pad

    @property
    def total_bits(self) -> float:
        return self.seq_len * math.log2(self.num_data_tokens)


def sample_train_batch(
    batch_size: int,
    task: CopyPasteTask,
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a static-shape training batch with per-example P ~ log_mix(0, max_pad)."""
    n = task.seq_len
    total_len = task.total_len

    data = torch.randint(
        DATA_OFFSET,
        DATA_OFFSET + task.num_data_tokens,
        (batch_size, n),
        dtype=torch.long,
        device=device,
        generator=generator,
    )
    if task.max_pad > 0:
        half = batch_size // 2
        u_log = torch.rand((half,), device=device, generator=generator)
        p_log = (torch.exp(u_log * math.log(task.max_pad + 1)) - 1.0).floor().long().clamp(0, task.max_pad)
        p_uni = torch.randint(0, task.max_pad + 1, (batch_size - half,), dtype=torch.long, device=device, generator=generator)
        pads = torch.cat((p_log, p_uni), dim=0)
    else:
        pads = torch.zeros((batch_size,), dtype=torch.long, device=device)

    seq = torch.full((batch_size, total_len), FILL_TOKEN, dtype=torch.long, device=device)
    seq[:, 0] = COPY_START
    seq[:, 1 : n + 1] = data
    seq[:, n + 1] = COPY_END

    paste_start = (n + 2 + pads).unsqueeze(1)
    seq.scatter_(1, paste_start, PASTE_START)
    seq.scatter_(1, paste_start + torch.arange(1, n + 1, device=device).unsqueeze(0), data)
    seq.scatter_(1, paste_start + (n + 1), PASTE_END)

    inputs = seq[:, :-1]
    raw_targets = seq[:, 1:]

    pos = torch.arange(total_len - 1, device=device).unsqueeze(0)
    paste_mask = (pos >= paste_start) & (pos < paste_start + (n + 1))
    targets = torch.where(paste_mask, raw_targets, torch.full_like(raw_targets, -100))
    return inputs, targets


def make_eval_batch(
    num_samples: int,
    pad_len: int,
    num_data_tokens: int = 10,
    seq_len: int = 8,
    seed: int = 424242,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build deterministic evaluation batch with exact filler length pad_len (no right-padding).

    Returns:
        inputs:      (num_samples, 2*N + 3 + pad_len) LongTensor on CPU
        targets:     (num_samples, 2*N + 3 + pad_len) LongTensor on CPU
        paste_start: index of PASTE_START in inputs (= N + 2 + pad_len)
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    data = torch.randint(
        DATA_OFFSET, DATA_OFFSET + num_data_tokens, (num_samples, seq_len), dtype=torch.long, generator=gen
    )
    total_len = 2 * seq_len + 4 + pad_len
    seq = torch.full((num_samples, total_len), FILL_TOKEN, dtype=torch.long)
    seq[:, 0] = COPY_START
    seq[:, 1 : seq_len + 1] = data
    seq[:, seq_len + 1] = COPY_END
    ps = seq_len + 2 + pad_len
    seq[:, ps] = PASTE_START
    seq[:, ps + 1 : ps + 1 + seq_len] = data
    seq[:, ps + 1 + seq_len] = PASTE_END
    return seq[:, :-1], seq[:, 1:], ps
