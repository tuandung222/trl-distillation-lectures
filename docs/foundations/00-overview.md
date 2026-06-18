# Part 0 · Deep Learning Foundations — Overview

On-policy knowledge distillation sits at the intersection of three ideas:

1. **Language models as probability distributions** over sequences.
2. **Divergences** (cross-entropy, KL, JSD) that measure how far one distribution is from another.
3. **How we train** those models — by maximum likelihood (SFT) or by reinforcement learning (RL).

If any of these is fuzzy, the distillation algorithms in Part 2 will look like a bag of tricks.
The goal of Part 0 is to make them feel **inevitable**.

## What we will (re)build

| Chapter | You will be able to… |
|---|---|
| [0.1 Neural nets & LMs](01-neural-nets-and-lms.md) | Describe an LM as \(\pi_\theta(y \mid x) = \prod_t \pi_\theta(y_t \mid y_{<t}, x)\). |
| [0.2 Logits, softmax, temperature](02-logits-softmax-temperature.md) | Convert logits to probabilities and reason about temperature. |
| [0.3 Cross-entropy, KL, JSD](03-cross-entropy-kl-jsd.md) | Derive and contrast forward KL, reverse KL, and JSD. |
| [0.4 Autoregressive models & exposure bias](04-autoregressive-exposure-bias.md) | Explain teacher forcing and why exposure bias arises. |
| [0.5 MLE & SFT](05-mle-and-sft.md) | Connect next-token prediction to supervised fine-tuning. |
| [0.6 RL, policy gradient, GRPO](06-rl-policy-gradient-grpo.md) | Read a policy-gradient objective and the GRPO advantage. |
| [0.7 Knowledge distillation basics](07-knowledge-distillation-basics.md) | State the classic Hinton KD loss and its limits for LMs. |

## A 60-second map of the whole course

A teacher \(\pi_T\) "knows" a good distribution over answers. We want a small student
\(\pi_\theta\) to match it. Two questions decide everything:

- **On what data do we compute the loss?** Fixed text (off-policy) or text the student
  generates itself (on-policy)? → controlled by **\(\lambda\)** (`lmbda`).
- **Which direction do we measure the gap?** \(D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_T)\)
  (reverse) or \(D_{\mathrm{KL}}(\pi_T \,\|\, \pi_\theta)\) (forward), or a blend (JSD)? →
  controlled by **\(\beta\)** (`beta`).

!!! tldr "Two knobs to rule them all"
    Almost every algorithm in Part 2 is a particular choice of **(\(\lambda\), \(\beta\), loss
    support, who the teacher is)**. Hold on to these two knobs.

Start with [0.1 — Neural networks & language models](01-neural-nets-and-lms.md).
