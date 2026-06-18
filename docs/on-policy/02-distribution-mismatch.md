# 1.2 · The Distribution-Mismatch Problem

Here we make the intuition of [0.4](../foundations/04-autoregressive-exposure-bias.md) precise and
connect it to imitation learning, where this problem was first analyzed.

## Compounding errors: the \(\mathcal{O}(\varepsilon L^2)\) result

On-policy distillation is a form of **imitation learning** (imitate the teacher policy).
A classical result (Ross & Bagnell; DAgger) explains why off-policy imitation degrades badly.

Suppose the student matches the teacher with per-step error probability \(\varepsilon\) **on the
teacher's own state distribution** (the off-policy training condition). Once the student drives,
a single mistake shifts it to states the teacher never visited, where its error rate is no longer
bounded by \(\varepsilon\). The expected number of mistakes over a horizon of \(L\) steps scales
like

$$
\text{(off-policy / behavioral cloning)}\qquad \#\text{mistakes} = \mathcal{O}\!\big(\varepsilon\, L^2\big),
$$

i.e. **quadratically** in the sequence length — errors compound. In contrast, training on the
**student's own** state distribution (on-policy) brings this down to

$$
\text{(on-policy)}\qquad \#\text{mistakes} = \mathcal{O}\!\big(\varepsilon\, L\big),
$$

**linear** in \(L\). For long generations (reasoning chains, code) the \(L\) vs \(L^2\) gap is
enormous — this is the formal reason on-policy distillation scales to long sequences.

!!! note "Mapping to our setting"
    "Per-step error \(\varepsilon\)" ↔ student/teacher next-token mismatch. "State distribution"
    ↔ prefix distribution. Off-policy KD = behavioral cloning on the teacher's prefixes;
    on-policy KD = DAgger-style training on the student's prefixes with the teacher as the expert
    oracle that labels each visited state.

## Forward vs reverse KL on the mismatch

The **direction** of the divergence interacts with the mismatch:

- **Forward KL** (mass-covering) on a fixed dataset asks a small student to reproduce the full
  breadth of the teacher's distribution over prefixes it cannot reach. It hedges, smearing
  probability and increasing the chance of stepping off-manifold.
- **Reverse KL** (mode-seeking) on **on-policy** data asks the student to be **self-consistent**:
  wherever the student likes to go, make sure the teacher agrees. It naturally prunes the
  student's own bad modes — but it is only well-defined with student samples.

```mermaid
flowchart LR
    A["small student + long sequences"] --> B{"training data?"}
    B -->|teacher prefixes<br/>off-policy| C["O(ε·L²) compounding errors"]
    B -->|student prefixes<br/>on-policy| D["O(ε·L) errors"]
```

## Empirical signature

The GKD paper reports that:

- on-policy fraction (\(\lambda\)) **up** ⇒ better downstream performance, especially as the
  teacher–student gap widens;
- the best \(\beta\) (loss direction) is **task-dependent** — there is no universally optimal
  divergence, which is precisely why TRL exposes \(\beta\) as a knob rather than hard-coding it.

## Why this justifies an entire family of trainers

Once you accept "**generate from the student, score with the teacher**," many design dimensions
open up, and each becomes one of our algorithms:

| Design dimension | Resulting algorithm |
|---|---|
| baseline on-policy KD (same tokenizer) | [GKD](../algorithms/01-gkd.md) |
| make it fast / scalable (big teachers) | [Distillation](../algorithms/02-distillation.md) |
| student & teacher have **different tokenizers** | [GOLD](../algorithms/03-gold.md) |
| optimize reverse KL with **RL** machinery | [MiniLLM](../algorithms/04-minillm.md) |
| **no external teacher** — learn from demonstrations | [SDFT](../algorithms/05-sdft.md) |
| **no external teacher** — RLVR with textual feedback | [SDPO](../algorithms/06-sdpo.md) |
| **no teacher at all** — self-samples + CE | [SSD](../algorithms/07-ssd.md) |

!!! tldr "Takeaways"
    - Off-policy imitation compounds errors as \(\mathcal{O}(\varepsilon L^2)\); on-policy reduces
      this to \(\mathcal{O}(\varepsilon L)\) — decisive for long sequences.
    - Reverse KL + on-policy data makes the student self-consistent and prunes its own bad modes.
    - The "generate-then-score" recipe spawns the whole Part 2 family.

Next: [1.3 — Generalized KD and the generalized JSD](03-generalized-kd-and-jsd.md).
