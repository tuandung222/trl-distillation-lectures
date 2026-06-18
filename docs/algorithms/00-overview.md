# Part 2 · The Algorithms — Overview

Each chapter dissects one on-policy KD trainer in TRL using the same template:

1. **Idea** — the one-paragraph "why".
2. **Where it sits** in the \((\text{teacher},\lambda,\beta,\text{support})\) design space.
3. **Loss / math** — the objective, derived from Part 0/1.
4. **Mechanism** — how generation, teacher scoring, and the update fit together.
5. **Config** — the hyper-parameters that matter (with defaults).
6. **Code** — a minimal runnable snippet.
7. **When to use it.**

!!! note "All of these live in `trl.experimental`"
    Import paths look like `from trl.experimental.gkd import GKDTrainer, GKDConfig`. APIs may
    change between TRL versions. The "Trainers" stable namespace (DPO/GRPO/Reward/RLOO/SFT) does
    **not** contain KD methods.

## Two families

```mermaid
flowchart TB
    subgraph A["A · Separate teacher → student"]
      GKD --> DIST["Distillation"]
      GKD --> GOLD
      MiniLLM
    end
    subgraph B["B · Self-distillation (model is its own teacher)"]
      SDFT
      SDPO
      SSD
    end
```

- **Family A** distills from a **separate** teacher model: [GKD](01-gkd.md),
  [Distillation](02-distillation.md), [GOLD](03-gold.md), [MiniLLM](04-minillm.md).
- **Family B** is **self-distillation** — no external teacher; the model teaches itself by
  conditioning on extra context or by sampling itself: [SDFT](05-sdft.md), [SDPO](06-sdpo.md),
  [SSD](07-ssd.md).

## Quick comparison

| # | Algorithm | Teacher | Base class | Core loss | Needs reward? | Cross-tokenizer? |
|---|---|---|---|---|---|---|
| 1 | [GKD](01-gkd.md) | separate | `SFTTrainer` | generalized JSD | no | no |
| 2 | [Distillation](02-distillation.md) | separate / server | `_BaseTrainer` | JSD/KL (top-k) | no | no |
| 3 | [GOLD](03-gold.md) | separate | `SFTTrainer`/GKD | ULD + hybrid | no | **yes** |
| 4 | [MiniLLM](04-minillm.md) | separate | `GRPOTrainer` | reverse KLD (RL) | no | no |
| 5 | [SDFT](05-sdft.md) | **self** | self-distill | self JSD/KL | no | no |
| 6 | [SDPO](06-sdpo.md) | **self** | RLVR self-distill | GRPO + self-distill | **yes (verifier)** | no |
| 7 | [SSD](07-ssd.md) | **none** | self-distill | cross-entropy | no | n/a |

Start with the canonical method: **[2.1 · GKD](01-gkd.md)**.
