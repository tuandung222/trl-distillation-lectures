# 0.4 · Autoregressive Models & Exposure Bias

This chapter explains the **disease** that on-policy distillation cures.

## Teacher forcing: how LMs are trained

Recall \(\pi_\theta(y\mid x)=\prod_t \pi_\theta(y_t\mid y_{<t},x)\). During training we already
have the target sequence \(y\), so we can compute all \(L\) conditionals in **one** forward pass
by feeding the *ground-truth* prefix \(y_{<t}\) at every step. This is **teacher forcing**.

```mermaid
flowchart LR
    subgraph Train["Training (teacher forcing)"]
      G["ground-truth prefix y_<t (always correct)"] --> S1["π_θ predicts y_t"]
    end
    subgraph Infer["Inference (free running)"]
      H["model's OWN prefix ŷ_<t (may contain errors)"] --> S2["π_θ predicts ŷ_t"]
    end
```

It is efficient and stable, but it creates a mismatch with how the model is actually used.

## Exposure bias / distribution mismatch

At **inference** time there is no ground truth: the model conditions on **its own** previously
generated tokens \(\hat y_{<t}\). If it makes an early mistake, it then conditions on a prefix it
**never saw during training** (the training prefixes were always correct). Errors compound:

$$
\underbrace{\Pr_{\text{train}}(y_{<t})}_{\text{from data / teacher}} \;\neq\;
\underbrace{\Pr_{\text{infer}}(\hat y_{<t})}_{\text{from the student } \pi_\theta} .
$$

This gap between the **training input distribution** and the **inference input distribution** is
called **exposure bias** (a.k.a. the train/inference *distribution mismatch*). It is the central
problem the GKD paper names in its title: *"Learning from Self-Generated Mistakes."*

!!! note "An analogy"
    Learning to drive only by watching a perfect driver (teacher forcing) leaves you helpless
    the first time *you* drift toward the shoulder — you were never shown how to recover,
    because the expert never drifted. You must practice on **your own** trajectories.

## Why this is fatal for *distillation* specifically

Standard (supervised / off-policy) KD trains the student to match the teacher **only on
sequences from a fixed dataset** — typically text the teacher or humans produced. But the
student will later be evaluated on **its own** generations. So the student is optimized on one
distribution of prefixes and deployed on another. The bigger the capability gap between teacher
and student, the worse the mismatch, because the small student drifts off the teacher's manifold
faster.

```mermaid
flowchart TB
    A["Off-policy KD:<br/>match teacher on FIXED text"] --> B["Student is great on<br/>teacher-like prefixes"]
    B --> C["At inference the student<br/>visits ITS OWN prefixes"]
    C --> D["Those prefixes were never<br/>trained on → errors compound"]
```

## The fix, in one sentence

> Train the student on sequences the **student itself generates**, and let the teacher provide
> token-level feedback on *those* sequences.

That is **on-policy distillation**. It aligns the training prefix distribution with the
inference prefix distribution, so the student practises recovering from its *own* mistakes.
Mathematically it also unlocks **reverse KL** (Chapter 0.3), which is an expectation under the
student and therefore *requires* student samples.

We make this precise — and quantify the trade-offs — in [Part 1](../on-policy/01-off-vs-on-policy.md).

!!! tldr "Takeaways"
    - **Teacher forcing** trains on correct prefixes; **inference** runs on the model's own
      (possibly wrong) prefixes → **exposure bias**.
    - The mismatch is worse for small students and is the key failure mode of off-policy KD.
    - The cure is to compute the loss on **student-generated** sequences = **on-policy**.

Next: [0.5 — MLE & SFT](05-mle-and-sft.md).
