# 1.3 · Generalized KD and the Generalized JSD

This chapter assembles the foundations into the **master objective** that GKD, Distillation, and
GOLD all instantiate. After this you are ready for Part 2.

## The master on-policy distillation objective

Combine the two knobs — \(\lambda\) (on-policy fraction) and \(\beta\) (loss direction) — into a
single objective. With \(D^{(\beta)}_{\mathrm{JSD}}\) the generalized JSD from
[0.3](../foundations/03-cross-entropy-kl-jsd.md):

$$
\mathcal{L}_{\text{GKD}}(\theta) =
\big(1-\lambda\big)\;\mathbb{E}_{(x,y)\sim \mathcal{D}}\!\Big[\textstyle\sum_t D^{(\beta)}_{\mathrm{JSD}}\big(\pi_T \,\|\, \pi_\theta\big)\Big]
\;+\;
\lambda\;\mathbb{E}_{x\sim\mathcal{D},\, y\sim \pi_\theta(\cdot\mid x)}\!\Big[\textstyle\sum_t D^{(\beta)}_{\mathrm{JSD}}\big(\pi_T \,\|\, \pi_\theta\big)\Big].
$$

Read it as: *"with probability \(1-\lambda\) score fixed/teacher sequences; with probability
\(\lambda\) score the student's own sequences; in both cases the per-token loss is the
generalized JSD with interpolation \(\beta\)."*

```mermaid
flowchart TB
    X["prompt x"] --> C{"coin flip: λ"}
    C -->|prob 1−λ| OFF["take y from dataset/teacher<br/>(off-policy)"]
    C -->|prob λ| ON["sample y ~ π_θ<br/>(on-policy)"]
    OFF --> SC["student & teacher logits at each y_t"]
    ON --> SC
    SC --> J["per-token generalized JSD(β)"]
    J --> U["gradient step on θ"]
```

## The four corners

The master objective specializes to familiar methods at the corners of the \((\lambda,\beta)\)
square:

| \(\lambda\) | \(\beta\) | What it is |
|---|---|---|
| \(0\) | \(0\) | supervised (word-level) KD — forward KL on a fixed dataset |
| \(0\) | \(1\) | off-policy reverse-KL matching on a fixed dataset |
| \(1\) | \(0\) | **on-policy** forward-KL distillation |
| \(1\) | \(1\) | **on-policy reverse-KL** distillation (the LM favourite) |

Plus the orthogonal **`seq_kd`** switch: let the **teacher** generate the off-policy sequences,
so \(\lambda=0,\ \texttt{seq\_kd=True}\) becomes sequence-level KD.

!!! tldr "One picture for Part 2"
    Hold this in your head: **(who is the teacher) × (\(\lambda\): on-policy fraction) ×
    (\(\beta\): loss direction) × (loss support: full vocab / top-k / cross-tokenizer)**. Each
    algorithm in Part 2 is a point (or a small region) in this design space.

## What the algorithms change relative to the master objective

| Algorithm | Teacher | \(\lambda\) default | \(\beta\) default | Distinctive twist |
|---|---|---|---|---|
| [GKD](../algorithms/01-gkd.md) | separate | \(0.5\) | \(0.5\) | reference implementation of the master objective |
| [Distillation](../algorithms/02-distillation.md) | separate / server | \(1.0\) | \(1.0\) | generation buffer, **top-k loss**, external teacher |
| [GOLD](../algorithms/03-gold.md) | separate (diff. tokenizer) | inherits GKD | inherits GKD | **ULD** cross-tokenizer alignment |
| [MiniLLM](../algorithms/04-minillm.md) | separate | on-policy (RL) | reverse KL | optimize via **GRPO** policy gradient |
| [SDFT](../algorithms/05-sdft.md) | **self** | on-policy | — | teacher = same model + privileged context |
| [SDPO](../algorithms/06-sdpo.md) | **self** | on-policy (RLVR) | — | self-distill + GRPO blend |
| [SSD](../algorithms/07-ssd.md) | **none** | on-policy | — | cross-entropy on self-samples |

## Practical estimation notes

- **Loss support.** Computing \(D^{(\beta)}_{\mathrm{JSD}}\) over the full vocabulary is exact but
  costly and impossible across a network boundary. **Top-k** restriction (keep the K most
  probable tokens, optionally a "tail bucket" for the rest) makes external teacher servers
  feasible — see [Distillation](../algorithms/02-distillation.md).
- **Temperature.** The same \(\tau\) typically scales logits inside the divergence and the
  sampling step ([0.2](../foundations/02-logits-softmax-temperature.md)).
- **Masking.** Only **completion** tokens contribute to the loss; prompt tokens and padding are
  masked out (`labels = -100`).

You now have everything needed to read each algorithm precisely.

➡ Continue to **[Part 2 · Algorithms Overview](../algorithms/00-overview.md)**.
