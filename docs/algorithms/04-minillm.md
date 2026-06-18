# 2.4 · MiniLLM — Reverse-KLD via Policy Gradient

!!! abstract "At a glance"
    | | |
    |---|---|
    | **Class** | `trl.experimental.minillm.MiniLLMTrainer`, `MiniLLMConfig` |
    | **Base** | subclasses `GRPOTrainer` (`MiniLLMConfig` extends `GRPOConfig`) |
    | **Teacher** | separate model |
    | **Loss** | **reverse KLD** optimized as an RL objective |
    | **Paper** | *Knowledge Distillation of Large Language Models* — [2306.08543](https://huggingface.co/papers/2306.08543) |

## Idea

MiniLLM argues that for generative LMs you should minimize the **reverse** KL
\(D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_T)\) rather than the forward KL of classic KD. As we saw in
[0.3](../foundations/03-cross-entropy-kl-jsd.md), reverse KL is **mode-seeking** — it stops the
small student from over-spreading probability onto regions it cannot model, yielding more
**precise, higher-quality** generations and avoiding low-quality "hallucinated" text.

The catch ([0.3](../foundations/03-cross-entropy-kl-jsd.md)): reverse KL is an expectation **under
the student**, so it needs on-policy samples and its naive gradient is high-variance. MiniLLM's
contribution is to optimize it with **policy-gradient / RL** machinery — which is exactly why TRL
implements it on top of **GRPO** ([0.6](../foundations/06-rl-policy-gradient-grpo.md)).

## Where it sits

\((\text{teacher}=\text{separate},\ \lambda=\text{on-policy (RL)},\ \beta=\text{reverse KL},\ \text{optimizer}=\text{GRPO})\).

## Loss / math

Minimizing reverse KL over student samples is equivalent to **maximizing** an RL objective whose
per-token reward is the teacher-vs-student log-ratio. Writing the objective as a return:

$$
\nabla_\theta D_{\mathrm{KL}}(\pi_\theta\|\pi_T)
= -\,\mathbb{E}_{y\sim\pi_\theta}\!\left[\sum_t \nabla_\theta \log\pi_\theta(y_t\mid y_{<t},x)\; R_t\right],
\qquad
R_t \;=\; \underbrace{\log\frac{\pi_T(y_t\mid\cdot)}{\pi_\theta(y_t\mid\cdot)}}_{\text{token-level teacher signal}} .
$$

MiniLLM then borrows two variance-reduction tricks from the paper, exposed as config flags:

- **Reverse-KL advantage** (`rkl_advantage`): fold the reverse-KL signal into the GRPO advantage
  (group-normalized; [0.6](../foundations/06-rl-policy-gradient-grpo.md)).
- **Single-step decomposition** (`single_step_decomposition`): split the sequence-level reverse KL
  into per-step terms with a discount \(\gamma\), reducing variance and giving denser credit
  assignment.

The GRPO clipped policy-gradient objective then performs the update, with optional **length
normalization** to avoid a length bias in the reward.

```mermaid
flowchart LR
    P["prompt x"] --> G["student generates a GROUP<br/>(num_generations)"]
    G --> R["per-token reward Rₜ = log(π_T/π_θ)"]
    R --> A["GRPO advantage<br/>(+ reverse-KL advantage, single-step γ)"]
    A --> U["clipped policy-gradient update on θ"]
```

## Config — what matters (`MiniLLMConfig` extends `GRPOConfig`)

| Param | Default | Meaning |
|---|---|---|
| `rkl_advantage` | `True` | add the reverse-KL advantage to the reward advantage |
| `single_step_decomposition` | `True` | per-step decomposition of the KL (variance reduction) |
| `kd_temperature` | `1.0` | temperature for the distillation signal |
| `gamma` | `0.0` | discount factor for future rewards |
| `length_normalization` | `True` | normalize rewards by completion length |
| `teacher_model_init_kwargs` | `None` | kwargs to load the teacher from a string |
| `disable_dropout` | `True` | freeze dropout |
| *(inherited)* `num_generations` | from GRPO | group size \(G\) per prompt |
| *(inherited)* `generation_batch_size`, `steps_per_generation` | from GRPO | generation scheduling |

!!! note "Why `num_generations` can be 1 here"
    `MiniLLMConfig` overrides GRPO's post-init so the group size may be `< 2`; when
    `num_generations == 1` it forces `scale_rewards="none"` to avoid a divide-by-zero (NaN) in the
    group-standardization.

## Code

```python
from trl.experimental.minillm import MiniLLMConfig, MiniLLMTrainer

args = MiniLLMConfig(
    output_dir="minillm-model",
    num_generations=4,            # group sampling (GRPO)
    rkl_advantage=True, single_step_decomposition=True,
    gamma=0.0, length_normalization=True, kd_temperature=1.0,
)
MiniLLMTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    teacher_model="Qwen/Qwen2.5-1.5B-Instruct",
    args=args, train_dataset=dataset,
).train()
```

## When to use it

- You specifically want the **mode-seeking, reverse-KL** behaviour (crisp, precise generations;
  fewer hallucinations) and are willing to run an **RL-style** loop.
- You already have a GRPO setup and want to plug in a teacher as the reward source.
- For a simpler, supervised-style on-policy KD with an explicit \(\beta\) knob, prefer
  [GKD](01-gkd.md) with `beta=1` instead — same direction, no RL loop.

!!! tldr "One line"
    MiniLLM = reverse-KL distillation **cast as GRPO**: teacher log-ratio as the reward, optimized
    on-policy with group baselines.

Next: [2.5 · SDFT](05-sdft.md).
