# On-Policy Knowledge Distillation in TRL

A detailed, **math-first** lecture series on every **on-policy knowledge distillation (KD)**
algorithm shipped by [Hugging Face TRL](https://github.com/huggingface/trl) — built up
carefully from deep-learning foundations so that the algorithms feel *inevitable* rather
than magical.

!!! tldr "What you will be able to do after this course"
    - Explain **why** naive (off-policy) distillation of language models fails, in terms of
      the train/inference **distribution mismatch**.
    - Read and derive the loss functions: cross-entropy, **forward/reverse KL**, and the
      **generalized Jensen–Shannon divergence (JSD)**.
    - Understand the **7 on-policy KD trainers** in TRL — what they optimize, how they differ,
      and which one to reach for.
    - Configure and launch each trainer with the right hyper-parameters.

## Who is this for?

Anyone who knows a little Python and has *seen* neural networks before, but wants a rigorous,
self-contained path to understanding modern on-policy distillation. We re-derive everything
we need in **Part 0**, so you do not have to trust hand-wavy claims.

## The 7 algorithms at a glance

| Algorithm | Teacher | Core loss | Base trainer | Paper |
|---|---|---|---|---|
| [**GKD**](algorithms/01-gkd.md) | separate model | generalized JSD (on-policy) | `SFTTrainer` | [2306.13649](https://huggingface.co/papers/2306.13649) |
| [**Distillation**](algorithms/02-distillation.md) | separate model / vLLM server | JSD/KL (top-k, on-policy) | `_BaseTrainer` | [2306.13649](https://huggingface.co/papers/2306.13649) |
| [**GOLD**](algorithms/03-gold.md) | separate model (diff. tokenizer) | ULD + hybrid (on-policy) | `SFTTrainer` / GKD | ULD extension |
| [**MiniLLM**](algorithms/04-minillm.md) | separate model | reverse KLD as policy gradient | `GRPOTrainer` | [2306.08543](https://huggingface.co/papers/2306.08543) |
| [**SDFT**](algorithms/05-sdft.md) | itself (self) | self-distill JSD/KL | self-distill | [2601.19897](https://huggingface.co/papers/2601.19897) |
| [**SDPO**](algorithms/06-sdpo.md) | itself (self) | GRPO + self-distill term | RLVR self-distill | [2601.20802](https://huggingface.co/papers/2601.20802) |
| [**SSD**](algorithms/07-ssd.md) | none | cross-entropy on self-samples | self-distill | [2604.01193](https://huggingface.co/papers/2604.01193) |

The first four use a **separate teacher** model; the last three are **self-distillation**
(the model is its own teacher). All of them live in the `trl.experimental` namespace.

## How to read this site

```mermaid
flowchart LR
    A["Part 0<br/>DL Foundations"] --> B["Part 1<br/>On-Policy Theory"]
    B --> C["Part 2<br/>Algorithms"]
    C --> D["Part 3<br/>Practice"]
```

1. **[Part 0 · Foundations](foundations/00-overview.md)** — distributions, divergences,
   autoregressive models, SFT, RL, classic KD.
2. **[Part 1 · On-Policy Theory](on-policy/01-off-vs-on-policy.md)** — the central idea that
   unifies everything in Part 2.
3. **[Part 2 · Algorithms](algorithms/00-overview.md)** — one deep chapter per trainer.
4. **[Part 3 · Practice](practice/01-comparison-and-choosing.md)** — choose, configure, run.

!!! note "Notation"
    We use \(\pi_\theta\) for the **student** policy (parameters \(\theta\)), \(\pi_T\) (or
    \(p\)) for the **teacher**, \(x\) for a prompt, and \(y = (y_1, \dots, y_L)\) for a
    generated sequence. \(D_{\mathrm{KL}}\), \(D_{\mathrm{JSD}}\) are the divergences defined
    in [Part 0.3](foundations/03-cross-entropy-kl-jsd.md).

---

*This is an educational resource. Every algorithm description is grounded in the TRL
documentation and source code, plus the original papers — see
[references](practice/03-references.md).*
