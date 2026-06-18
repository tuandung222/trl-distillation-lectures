# 0.7 · Knowledge Distillation Basics

## The classic setup (Hinton et al., 2015)

**Knowledge distillation** compresses a large **teacher** into a small **student** by training
the student to match the teacher's **soft** output distribution rather than only the hard
labels. The original loss combines a distillation term with the usual supervised term:

$$
\mathcal{L}_{\text{KD}} = (1-\alpha)\,\underbrace{H(y^\*, \pi_\theta)}_{\text{hard-label CE}}
\;+\; \alpha\,\tau^2\,\underbrace{D_{\mathrm{KL}}\!\big(\pi_T^{(\tau)} \,\|\, \pi_\theta^{(\tau)}\big)}_{\text{soft-label match (forward KL)}},
$$

where \(\pi^{(\tau)}\) is the **temperature-softened** distribution from
[0.2](02-logits-softmax-temperature.md) and the \(\tau^2\) factor rescales the soft-loss
gradients. The "dark knowledge" lives in the *relative* probabilities of the wrong answers
(e.g. a "7" looks a bit like a "1"), which the soft targets expose.

!!! note "Classic KD = forward KL on a fixed dataset"
    Two design choices are baked in and are exactly what the algorithms in Part 2 will revisit:

    1. **Direction:** forward KL \(D_{\mathrm{KL}}(\pi_T \| \pi_\theta)\) — mass-covering.
    2. **Data:** a **fixed** dataset of inputs — **off-policy**.

## Why classic KD struggles for generative LMs

For a classifier, "match the teacher on the training images" is fine — train and test inputs are
i.i.d. images. For an **autoregressive LM**, the "inputs" at step \(t\) are the model's own
previous tokens, so off-policy KD inherits **exposure bias** ([0.4](04-autoregressive-exposure-bias.md)):

- The student matches the teacher on **teacher-like prefixes**, but is deployed on **its own**
  prefixes.
- **Forward KL** is mass-covering: a small student, unable to represent every teacher mode,
  smears probability across tokens — producing **incoherent** or hedge-everything outputs.

These two pain points motivate the two fixes that define the field:

| Pain point | Fix | Knob |
|---|---|---|
| off-policy ⇒ exposure bias | train on **student-generated** sequences | \(\lambda\) (`lmbda`) |
| forward KL ⇒ mass-covering | allow **reverse KL / JSD** | \(\beta\) (`beta`) |

## Granularity: word-level, sequence-level, on-policy

A useful taxonomy of LM distillation:

- **Word-level (supervised) KD** — match per-token distributions on a fixed dataset (the classic
  loss above). Off-policy.
- **Sequence-level KD** — the teacher *generates* full sequences and the student does SFT on
  them (≈ MLE on teacher text). Off-policy w.r.t. the student. (GKD's `seq_kd`.)
- **On-policy KD** — the **student** generates sequences, the teacher gives token-level feedback
  on them. This is Part 1 and the whole of Part 2.

```mermaid
flowchart TB
    W["Word-level KD<br/>(fixed data, forward KL)"] --> P["On-policy KD<br/>(student samples + any divergence)"]
    S["Sequence-level KD<br/>(teacher-generated text)"] --> P
```

## Cross-tokenizer KD (a preview)

Classic KD silently assumes student and teacher share a **vocabulary**, so their probability
vectors are comparable index-by-index. When they use **different tokenizers**, the same text is
chopped differently and the logits no longer align. Handling this needs an alignment + merging
scheme — the subject of [GOLD](../algorithms/03-gold.md) (built on **Universal Logit
Distillation**).

!!! tldr "Takeaways"
    - Classic KD = forward KL against temperature-softened teacher labels, on a **fixed** dataset.
    - For generative LMs this hits **exposure bias** (off-policy) and **mass-covering** (forward KL).
    - The field's two fixes — go **on-policy** (\(\lambda\)) and allow **reverse KL/JSD**
      (\(\beta\)) — are the backbone of every algorithm in Part 2.

➡ Continue to **[Part 1 · On-Policy vs Off-Policy](../on-policy/01-off-vs-on-policy.md)**.
