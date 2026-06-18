# 1.1 · Off-Policy vs On-Policy Distillation

We now formalize the single idea that organizes all of Part 2.

## Definitions

Let \(\pi_\theta\) be the student and \(\pi_T\) the teacher. A distillation objective always has
the shape "**a divergence between student and teacher, averaged over some distribution of
sequences \(y\)**":

$$
\mathcal{L}(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\;\mathbb{E}_{y \sim q(\cdot \mid x)}
\Big[\, \mathcal{D}_{\text{div}}\big(\pi_T(\cdot\mid x,y_{<t}),\, \pi_\theta(\cdot\mid x,y_{<t})\big) \Big].
$$

The **only** thing that changes between "off-policy" and "on-policy" is the **sampling
distribution \(q\)** for the sequences \(y\):

| | sampling distribution \(q\) | who produced the tokens |
|---|---|---|
| **Off-policy** | fixed dataset, or teacher \(\pi_T\) | data / teacher |
| **On-policy** | the student \(\pi_\theta\) itself | the student |

```mermaid
flowchart TB
    subgraph Off["Off-policy"]
      D["fixed dataset / teacher text"] --> L1["compute divergence at each token"]
    end
    subgraph On["On-policy"]
      G["student GENERATES y ~ π_θ"] --> L2["teacher scores those tokens<br/>→ divergence"]
    end
```

## The \(\lambda\) (lmbda) knob

In practice TRL interpolates the two regimes with a scalar \(\lambda \in [0,1]\): for each batch
(or gradient-accumulation slice), with probability \(\lambda\) the sequences are drawn
**on-policy** from the student, otherwise they come from the **off-policy** source.

$$
y \sim
\begin{cases}
\pi_\theta(\cdot\mid x) & \text{with probability } \lambda \quad(\textbf{on-policy})\\[4pt]
\text{dataset / teacher} & \text{with probability } 1-\lambda \quad(\textbf{off-policy})
\end{cases}
$$

- \(\lambda = 0\): fully **off-policy** (looks like supervised / sequence-level KD).
- \(\lambda = 1\): fully **on-policy** (student generates everything).
- \(0 < \lambda < 1\): a stochastic mix.

!!! note "This is *the* knob"
    `lmbda` appears in [GKD](../algorithms/01-gkd.md), [Distillation](../algorithms/02-distillation.md),
    and [GOLD](../algorithms/03-gold.md) with exactly this meaning. The GKD paper finds **higher
    \(\lambda\) (more on-policy) generally wins**.

## Why on-policy helps — three lenses

1. **Distribution alignment.** On-policy sampling makes the *training* prefix distribution equal
   the *inference* prefix distribution, killing **exposure bias** ([0.4](../foundations/04-autoregressive-exposure-bias.md)).
   The student practises on, and gets corrected on, exactly the states it will visit at test time.

2. **Unlocking reverse KL.** Reverse KL \(D_{\mathrm{KL}}(\pi_\theta\|\pi_T)\) is an expectation
   **under the student** — you literally cannot estimate it without student samples
   ([0.3](../foundations/03-cross-entropy-kl-jsd.md)). On-policy data is a *prerequisite* for the
   mode-seeking objective the LM community prefers.

3. **Learning from your own mistakes.** When the student generates a flawed prefix, the teacher's
   feedback at the next token teaches the student how to **recover** — a signal that simply does
   not exist in a dataset of only-correct sequences.

## The cost of going on-policy

On-policy is not free:

- **Generation is expensive.** Every step you must *sample* from the student before you can
  compute the loss. This is why on-policy trainers integrate **vLLM** and use generation
  **buffers** (`generation_batch_size`, `steps_per_generation`) to amortize sampling across
  many optimizer steps.
- **A moving target.** The data distribution shifts as \(\theta\) updates, which can add variance.

These engineering pressures explain much of the design of the
[Distillation trainer](../algorithms/02-distillation.md) (generation buffer, external teacher
server, compressed log-prob payloads).

!!! tldr "Takeaways"
    - Off-policy vs on-policy = **where the sequences \(y\) come from** (dataset/teacher vs student).
    - \(\lambda\) (`lmbda`) interpolates: 0 = off-policy, 1 = fully on-policy.
    - On-policy aligns train/inference, enables reverse KL, and teaches recovery — at the cost of
      generation compute.

Next: [1.2 — The distribution-mismatch problem, quantified](02-distribution-mismatch.md).
