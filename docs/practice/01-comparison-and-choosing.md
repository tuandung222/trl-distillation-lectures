# 3.1 · Comparison & How to Choose

You now have all seven trainers. This chapter puts them side by side and gives a decision procedure.

## The master view

Recall the master objective from [1.3](../on-policy/03-generalized-kd-and-jsd.md):

$$
\mathcal{L} = (1-\lambda)\,\underbrace{\mathbb{E}_{(x,y)\sim\mathcal{D}}\Big[\textstyle\sum_t D^{(\beta)}_{\mathrm{JSD}}\Big]}_{\text{off-policy (data)}}
\;+\; \lambda\,\underbrace{\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta}\Big[\textstyle\sum_t D^{(\beta)}_{\mathrm{JSD}}\Big]}_{\text{on-policy (student samples)}} .
$$

Every algorithm is a **specialization** of this template — changing the teacher, fixing
\(\lambda\)/\(\beta\), swapping the support, or replacing the divergence with cross-entropy / an RL
objective.

| # | Algorithm | Teacher | \(\lambda\) default | \(\beta\) / divergence | Optimizer | Distinctive feature |
|---|---|---|---|---|---|---|
| 1 | **GKD** | separate | `1.0` | `1.0` (rev KL), tunable JSD | SFT-style | reference implementation of the master objective |
| 2 | **Distillation** | separate / **server** | `1.0` | `1.0`, tunable | SFT-style | vLLM buffer + teacher server + **top-k** loss (scale) |
| 3 | **GOLD** | separate (**diff. tokenizer**) | `0.5` | `0.5`, tunable | SFT-style | **cross-tokenizer** via ULD + hybrid loss |
| 4 | **MiniLLM** | separate | on-policy | reverse KL | **GRPO** | reverse KL as policy gradient |
| 5 | **SDFT** | **self + context** | on-policy | top-k JSD (tunable) | SFT-style | continual learning from demonstrations |
| 6 | **SDPO** | **self + feedback** | on-policy | sampled-token rev KL | **GRPO** | dense signal from verifier feedback |
| 7 | **SSD** | **none** | on-policy | — (cross-entropy) | SFT-style | embarrassingly simple baseline |

## Two axes that decide most cases

```mermaid
flowchart TD
    Q1{"Do you have a separate, stronger teacher model?"}
    Q1 -->|Yes| Q2{"Same tokenizer as the student?"}
    Q1 -->|No| Q5{"Do you have a verifier / reward?"}
    Q2 -->|Yes| Q3{"Need to scale<br/>(huge teacher, throughput)?"}
    Q2 -->|No| GOLD["GOLD<br/>(cross-tokenizer)"]
    Q3 -->|Yes| DIST["Distillation<br/>(vLLM + teacher server)"]
    Q3 -->|No| Q4{"Want mode-seeking<br/>via RL?"}
    Q4 -->|Yes| MINI["MiniLLM"]
    Q4 -->|No| GKD["GKD<br/>(default choice)"]
    Q5 -->|Yes| SDPO["SDPO<br/>(feedback → dense signal)"]
    Q5 -->|No| Q6{"Have demonstrations<br/>to learn without forgetting?"}
    Q6 -->|Yes| SDFT["SDFT"]
    Q6 -->|No| SSD["SSD<br/>(simple baseline)"]
```

## Decision checklist

1. **Separate teacher available?**
   - **Yes, same tokenizer** → [GKD](../algorithms/01-gkd.md) (default). Need scale (100B teacher,
     long completions)? → [Distillation](../algorithms/02-distillation.md). Want explicit
     reverse-KL-as-RL? → [MiniLLM](../algorithms/04-minillm.md).
   - **Yes, different tokenizer** → [GOLD](../algorithms/03-gold.md) (the only cross-tokenizer
     option).
   - **No teacher** → go to step 2.
2. **No external teacher (self-distillation):**
   - **Have a verifier + (textual) feedback** → [SDPO](../algorithms/06-sdpo.md).
   - **Have demonstrations, want to avoid forgetting** → [SDFT](../algorithms/05-sdft.md).
   - **Just want a simple self-improvement baseline (e.g. code)** → [SSD](../algorithms/07-ssd.md).

## Choosing \(\lambda\) and \(\beta\) (for the tunable trainers)

- **\(\lambda\) (on-policy fraction).** Higher \(\lambda\) ⇒ better robustness to exposure bias
  ([1.2](../on-policy/02-distribution-mismatch.md)) but more generation cost. A common recipe:
  start lower and **anneal up**, or run fully on-policy (`lmbda=1.0`) if you can afford generation.
- **\(\beta\) (divergence direction).** `0` = forward KL (mass-covering, safe, can be over-smooth);
  `1` = reverse KL (mode-seeking, crisp, risk of mode collapse); `0.5` = balanced JSD. If unsure,
  **start at `0.5`** and move toward `1.0` if you want sharper outputs.
- **`temperature`.** Softens distributions for the loss; common values `0.9`–`1.0`.
- **`seq_kd`** (GKD/GOLD): orthogonal switch to train on **teacher-generated** sequences
  (sequence-level KD) — combinable with the above.

## Cost / complexity ladder

```
SSD  <  SDFT  <  GKD  <  GOLD  ≈  Distillation  <  MiniLLM  ≈  SDPO
simplest                                              most moving parts (RL loop)
```

Use the **simplest method that meets your need**, and treat [SSD](../algorithms/07-ssd.md) as the
baseline every fancier method must beat.

Next: [3.2 · Code examples](02-code-examples.md).
