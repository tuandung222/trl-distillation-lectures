# 0.5 · Maximum Likelihood & Supervised Fine-Tuning (SFT)

## Maximum likelihood estimation (MLE)

Given a dataset \(\mathcal{D} = \{(x^{(n)}, y^{(n)})\}\) of prompt–completion pairs, MLE picks
parameters that make the data most probable:

$$
\theta^\* = \arg\max_\theta \sum_{n} \log \pi_\theta\!\big(y^{(n)} \mid x^{(n)}\big)
= \arg\max_\theta \sum_n \sum_t \log \pi_\theta\!\big(y^{(n)}_t \mid y^{(n)}_{<t}, x^{(n)}\big).
$$

Equivalently we **minimize** the average **negative log-likelihood** (NLL), which — as we saw
in [0.3](03-cross-entropy-kl-jsd.md) — is the token-level **cross-entropy** against one-hot
targets:

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|\mathcal{D}|}\sum_n \frac{1}{L_n}
\sum_{t=1}^{L_n} \log \pi_\theta\!\big(y^{(n)}_t \mid y^{(n)}_{<t}, x^{(n)}\big).
$$

## Supervised fine-tuning is MLE on curated data

**SFT** is just MLE where \(\mathcal{D}\) is a curated set of high-quality
prompt→response demonstrations. In TRL this is the `SFTTrainer`. It is:

- **off-policy** — the targets \(y\) come from a fixed dataset, not from the model;
- trained with **teacher forcing** — hence subject to **exposure bias** ([0.4](04-autoregressive-exposure-bias.md)).

```python
from trl import SFTTrainer, SFTConfig
trainer = SFTTrainer(
    model="Qwen/Qwen2.5-0.5B",
    args=SFTConfig(output_dir="sft"),
    train_dataset=dataset,   # fixed (prompt, completion) pairs
)
trainer.train()
```

## SFT as the limiting case of distillation

Two connections you will reuse in Part 2:

1. **Sequence-level KD = SFT on teacher text.** If a teacher generates the completions and the
   student does MLE on them, that is "supervised KD" — exactly GKD's `seq_kd=True, lmbda=0` mode.
2. **SFT is the \(\lambda = 0\) corner.** Setting the on-policy fraction \(\lambda=0\) in a
   distillation trainer collapses (the data half of) the objective back toward fixed-dataset
   training. On-policy distillation generalizes SFT by replacing "fixed targets + cross-entropy"
   with "student-generated sequences + a teacher-defined divergence."

!!! note "Why several KD trainers subclass `SFTTrainer`"
    [GKD](../algorithms/01-gkd.md) and [GOLD](../algorithms/03-gold.md) are literally wrappers
    around `SFTTrainer` that (a) optionally let the student generate the sequences and (b) swap
    the one-hot cross-entropy for a teacher-vs-student divergence. Understanding SFT therefore
    gets you 70% of the way to understanding them.

## A note on continual learning / forgetting

Because SFT is off-policy, fine-tuning on a new task tends to **overwrite** prior capabilities
(*catastrophic forgetting*). Making the learning signal **on-policy** mitigates this — the
motivation behind [SDFT](../algorithms/05-sdft.md), which turns demonstrations into an on-policy
self-distillation signal.

!!! tldr "Takeaways"
    - SFT = MLE = token-level cross-entropy on fixed demonstrations; off-policy + teacher forcing.
    - Sequence-level KD is SFT on teacher-generated text.
    - On-policy distillation generalizes SFT: replace fixed targets + CE with student samples + a divergence.

Next: [0.6 — RL, policy gradient & GRPO](06-rl-policy-gradient-grpo.md).
