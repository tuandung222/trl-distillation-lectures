# 2.6 · SDPO — Self-Distillation Policy Optimization

!!! abstract "At a glance"
    | | |
    |---|---|
    | **Class** | `trl.experimental.sdpo.SDPOTrainer`, `SDPOConfig` |
    | **Base** | `_BaseConfig` / `_BaseTrainer` (GRPO-style policy objective) |
    | **Teacher** | **the model itself**, conditioned on feedback (no external teacher / reward model) |
    | **Loss** | convex blend of GRPO policy loss + self-distillation loss |
    | **Paper** | *Reinforcement Learning via Self-Distillation* — [2601.20802](https://huggingface.co/papers/2601.20802) |

## Idea — turning sparse rewards into a dense signal

Standard **RLVR** (RL with verifiable rewards — [0.6](../foundations/06-rl-policy-gradient-grpo.md))
learns from a single **scalar** reward per attempt: a brutal credit-assignment bottleneck. But many
verifiable environments also emit **rich textual feedback** (a runtime error, a judge's critique)
that explains *why* an attempt failed.

SDPO converts that feedback into a **dense, token-level** learning signal **without any external
teacher or reward model**: it treats *the current model, conditioned on the feedback*, as a
**self-teacher**, and distills its feedback-informed next-token predictions back into the policy.
The model retrospectively identifies its own mistakes in-context — and learns from them densely.

```mermaid
flowchart LR
    P["prompt"] --> G["sample num_generations completions"]
    G --> R["reward_funcs score each (verifier)"]
    R --> RP["build teacher reprompt:<br/>successful rollout + feedback"]
    RP --> T["self-teacher (model | feedback)"]
    T --> DL["distillation loss on tokens"]
    R --> PL["GRPO policy loss"]
    DL --> MIX["loss = (1-w)·policy + w·distill"]
    PL --> MIX
    MIX --> U["update policy"]
```

## Where it sits

\((\text{teacher}=\text{self}+\text{feedback},\ \lambda=1\ \text{(on-policy RL)},\ \text{loss}=\text{policy}\ \oplus\ \text{reverse-KL distill})\).
SDPO sits at the **RL ∩ self-distillation** corner — it blends a GRPO policy gradient with a
self-distillation term.

## Loss / math

The total loss is a **convex combination** controlled by `distillation_weight` \(=w\):

$$
\mathcal{L} = (1-w)\,\mathcal{L}_{\text{policy}} + w\,\mathcal{L}_{\text{distill}}.
$$

- \(w=1.0\) *(default)* — train **purely** on self-distillation.
- \(w=0.0\) — fall back to standard **GRPO** policy gradient.
- intermediate — blend both.

\(\mathcal{L}_{\text{policy}}\) is the GRPO clipped objective (`epsilon`, `epsilon_high`,
`importance_sampling_level`, group reward scaling). \(\mathcal{L}_{\text{distill}}\) is set by
`distillation_mode`: `"sampled_token"` *(default)* is a token-level **reverse KL** requiring
`distillation_alpha=1.0`; `"full_logits"` / `"topk_logits"` distill over the full or top-k vocab.

**Reprompting** builds the teacher's feedback-informed context: a successful rollout (reward
≥ `success_reward_threshold`) and/or environment feedback are formatted via `reprompt_template`,
`solution_template`, `feedback_template`. Notably SDPO also helps in **scalar-only** environments by
using *successful* rollouts as implicit feedback for failed attempts.

## Config — what matters (`SDPOConfig`)

| Param | Default | Meaning |
|---|---|---|
| `distillation_weight` | `1.0` | blend weight \(w\) (1 = pure self-distill, 0 = pure GRPO) |
| `distillation_mode` | `"sampled_token"` | distillation objective |
| `distillation_alpha` | `1.0` | divergence coefficient (sampled-token requires `1.0`) |
| `distillation_topk` | `None` | k (required for `topk_logits`) |
| `distillation_is_clip` | `2.0` | IS clip (`None` disables) |
| `beta` | `0.0` | KL coeff vs reference; `0.0` ⇒ no reference model loaded |
| `epsilon` / `epsilon_high` | `0.2` / `None` | GRPO clipping bounds |
| `importance_sampling_level` | `"token"` | `token` or `sequence` IS |
| `scale_rewards` | `"group"` | reward standardization strategy |
| `teacher_model_kind` | `"ema"` | `ema` / `live` / `base` |
| `use_successful_as_teacher` | `True` | use successful rollouts as implicit feedback |
| `success_reward_threshold` | `1.0` | min reward to count as a success |
| `include_environment_feedback` | `False` | use `privileged_context` text in reprompts |

## Code

```python
from datasets import Dataset
from trl.experimental.sdpo import SDPOConfig, SDPOTrainer

dataset = Dataset.from_dict({
    "prompt": [[{"role": "user", "content": "Solve 2+2."}]],
    "privileged_context": ["Your earlier answer used the wrong format."],
})

args = SDPOConfig(
    output_dir="sdpo-model",
    distillation_mode="topk_logits", distillation_topk=100,
    include_environment_feedback=True,     # use the feedback text
)
SDPOTrainer(model="Qwen/Qwen2.5-1.5B-Instruct", reward_funcs=reward_func,
            args=args, train_dataset=dataset).train()
```

## Expected dataset

- `prompt` — always required.
- `privileged_context` — optional environment feedback, used when
  `include_environment_feedback=True`.

Plus a verifier: `reward_funcs` (as in GRPO).

## When to use it

- **RLVR with rich feedback**: code (runtime errors), tool use, scientific reasoning — you have a
  verifier *and* textual feedback and want dense credit assignment.
- Even **scalar-only** RLVR, where SDPO mines successful rollouts as implicit teachers.
- Test-time discovery on hard binary-reward tasks (the paper reports ~3× fewer attempts).
- If you have **demonstrations instead of a verifier**, use [SDFT](05-sdft.md); if you have an
  **external teacher**, use [GKD](01-gkd.md)/[MiniLLM](04-minillm.md).

!!! tldr "One line"
    SDPO = GRPO + self-distillation: the model reads the verifier's feedback in-context and
    distills its own corrected predictions back into the policy — dense signal, no teacher.

Next: [2.7 · SSD](07-ssd.md).
