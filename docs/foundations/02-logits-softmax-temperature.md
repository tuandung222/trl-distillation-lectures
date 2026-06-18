# 0.2 · Logits, Softmax & Temperature

## From logits to probabilities

At each step the model produces a vector of **logits** \(z = (z_1, \dots, z_{|\mathcal{V}|})\),
one real number per vocabulary token. The **softmax** turns logits into a probability
distribution:

$$
\operatorname{softmax}(z)_i \;=\; \frac{e^{z_i}}{\sum_{j=1}^{|\mathcal{V}|} e^{z_j}}
\;=\; p_i, \qquad p_i > 0, \quad \sum_i p_i = 1.
$$

Two facts we will use constantly:

- Softmax is **shift-invariant**: \(\operatorname{softmax}(z + c\mathbf{1}) = \operatorname{softmax}(z)\).
  Only logit *differences* matter.
- The **log-probability** is \(\log p_i = z_i - \log\sum_j e^{z_j}\). The term
  \(\log\sum_j e^{z_j}\) is the **log-sum-exp** (LSE), the normalizer.

In code (the shape every trainer in TRL works with):

```python
import torch
import torch.nn.functional as F

logits = model(input_ids).logits      # (batch, seq_len, vocab)
logprobs = F.log_softmax(logits, dim=-1)   # (batch, seq_len, vocab)
# log-prob of the realized token y_t at each position:
token_logprob = logprobs.gather(-1, y.unsqueeze(-1)).squeeze(-1)  # (batch, seq_len)
```

## Temperature

Introduce a **temperature** \(\tau > 0\) by dividing the logits before softmax:

$$
p_i(\tau) \;=\; \frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}.
$$

- \(\tau \to 0^+\): the distribution collapses onto the **argmax** (greedy, deterministic).
- \(\tau = 1\): the model's "native" distribution.
- \(\tau \to \infty\): the distribution flattens toward **uniform**.

Temperature reshapes how *peaked* the distribution is **without changing the ranking** of
tokens. It appears in distillation in two distinct roles:

1. **Sampling temperature** — used when the student *generates* completions (controls exploration).
2. **Distillation/softmax temperature** — used when *computing the loss* between student and
   teacher distributions. Higher \(\tau\) reveals more of the teacher's "dark knowledge" (the
   relative probabilities among non-top tokens), as in the classic Hinton KD setup
   ([0.7](07-knowledge-distillation-basics.md)).

!!! warning "Same word, two meanings"
    When you read a TRL config, check whether `temperature` controls **generation** or the
    **loss**. For example, GKD's `temperature` (default `0.9`) is the sampling temperature for
    on-policy generation *and* is reused inside the JSD computation; some trainers separate
    train-time vs eval-time temperature (SSD's `T_train` vs `T_eval`).

## Top-k and top-p (nucleus) truncation

When sampling, we often **truncate** the tail of the distribution to avoid rare, low-quality
tokens:

- **top-k**: keep only the \(k\) highest-probability tokens, renormalize, sample.
- **top-p (nucleus)**: keep the smallest set of tokens whose cumulative probability \(\ge p\),
  renormalize, sample.

These show up as `top_k` / `top_p` knobs in nearly every on-policy trainer (they shape the
*data* the student trains on). SSD ([2.7](../algorithms/07-ssd.md)) elevates them to first-class
hyper-parameters (`rho_train`).

## Top-k in the *loss* (not just sampling)

A subtle but important reuse: some trainers compute the divergence over only the **top-k tokens**
of the vocabulary instead of all \(|\mathcal{V}|\) of them. This makes the loss cheaper and makes
**external teacher servers** practical (you only transmit \(k\) log-probs per position instead of
\(|\mathcal{V}|\)). We will meet `loss_top_k` in the
[Distillation trainer](../algorithms/02-distillation.md) and `distillation_topk` in
[SDFT](../algorithms/05-sdft.md)/[SDPO](../algorithms/06-sdpo.md).

!!! tldr "Takeaways"
    - Softmax maps logits → probabilities; only logit differences matter; \(\log p\) uses log-sum-exp.
    - Temperature \(\tau\) controls peakedness; it appears both in **sampling** and in the **loss**.
    - `top_k`/`top_p` truncate the sampling tail; `top_k` can *also* restrict the loss support.

Next: [0.3 — Cross-entropy, KL & JSD](03-cross-entropy-kl-jsd.md).
