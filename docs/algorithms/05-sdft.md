# 2.5 · SDFT — Self-Distilled Fine-Tuning

!!! abstract "At a glance"
    | | |
    |---|---|
    | **Class** | `trl.experimental.sdft.SDFTTrainer`, `SDFTConfig` |
    | **Base** | `_BaseConfig` / `_BaseTrainer` |
    | **Teacher** | **the model itself**, conditioned on extra context (no external teacher) |
    | **Loss** | top-k logit distillation (default), or full-logits / sampled-token |
    | **Paper** | *Self-Distillation Enables Continual Learning* — [2601.19897](https://huggingface.co/papers/2601.19897) |

This is the first of the **self-distillation family** (Part B): there is **no separate teacher
model**. The teacher and student are *one network* that differ only in **what they see**.

## Idea — on-policy learning from demonstrations

Plain SFT trains on demonstration text **off-policy**, which tends to **overwrite** prior
capabilities (catastrophic forgetting — [0.5](../foundations/05-mle-and-sft.md)). SDFT keeps the
benefit of demonstrations but learns **on-policy**:

1. The **student** generates a completion from the plain `prompt`.
2. The **teacher** = *the same model* shown `prompt` **+** the example's `privileged_context`
   (a demonstration / hint, via in-context learning).
3. The teacher's demonstration-conditioned distribution is **distilled back** into the student on
   the student's own tokens.

Because the student trains on **its own** generations (not the raw demonstration text), the update
stays close to the model's current distribution and **preserves old skills** while acquiring new
ones — the paper shows this beats SFT on new-task accuracy *and* on forgetting.

```mermaid
flowchart LR
    PR["prompt"] --> S["student generates yₜ on-policy"]
    PR --> TC["teacher input = prompt + privileged_context"]
    PC["privileged_context<br/>(demo / hint)"] --> TC
    S --> D["distill teacher(yₜ) → student(yₜ)"]
    TC --> D
    D --> U["update student"]
```

## Where it sits

\((\text{teacher}=\text{self}+\text{context},\ \lambda=1\ \text{(on-policy)},\ \text{loss}=\text{top-k JSD on student samples})\).
The "teacher" is privileged only by **extra context**, not by extra parameters.

## Choosing the teacher copy (`teacher_model_kind`)

| Value | Teacher weights | Notes |
|---|---|---|
| `"base"` *(default)* | frozen initial weights | matches the paper; under PEFT, obtained by disabling the adapter |
| `"live"` | the current student | zero-lag self-teacher; enables `use_teacher_server` |
| `"ema"` | exponential moving average | resynced every `teacher_sync_steps` at rate `teacher_update_rate` |

## Loss / math

The distillation term is the generalized-divergence loss of
[0.3](../foundations/03-cross-entropy-kl-jsd.md), restricted by `distillation_mode`:

- `"topk_logits"` *(default)* — divergence over the teacher's top-`distillation_topk` tokens,
  interpolated by `distillation_alpha`.
- `"full_logits"` — exact over the full vocabulary (enables the fused **Liger** JSD kernel).
- `"sampled_token"` — token-level reverse KL on the realized token.

An importance-sampling **clip** (`distillation_is_clip`, default `2.0`) stabilizes the ratio
between the generating policy and the current student; `num_loss_tokens_to_skip` drops leading
completion tokens from the loss.

## Config — what matters (`SDFTConfig`)

| Param | Default | Meaning |
|---|---|---|
| `distillation_mode` | `"topk_logits"` | which distillation objective |
| `distillation_alpha` | `0.5` | divergence interpolation coefficient |
| `distillation_topk` | `100` | k for the top-k objective |
| `distillation_is_clip` | `2.0` | IS clip coefficient (`None` disables) |
| `distillation_add_tail` | `False` | tail bucket for non-top-k mass |
| `num_loss_tokens_to_skip` | `0` | drop leading completion tokens from loss |
| `teacher_model_kind` | `"base"` | `base` / `live` / `ema` |
| `teacher_update_rate` | `0.05` | EMA rate (`ema` only) |
| `teacher_sync_steps` | `1` | steps between teacher updates |
| `generate_from_teacher` | `False` | sample from the context-conditioned prompt instead |
| `teacher_prompt_template` | `"{prompt}\n\n{privileged_context}"` | how the teacher prompt is built |
| `num_generations` | `8` | samples per prompt |
| `max_completion_length` | `256` | tokens generated |

## Code

```python
from datasets import Dataset
from trl.experimental.sdft import SDFTConfig, SDFTTrainer

dataset = Dataset.from_dict({
    "prompt": [[{"role": "user", "content": "Solve 2+2."}]],
    "privileged_context": ["Example answer: 4."],   # teacher-only info
})

args = SDFTConfig(
    output_dir="sdft-model",
    distillation_mode="topk_logits", distillation_topk=5, distillation_alpha=0.5,
    max_completion_length=64,
)
SDFTTrainer(model="Qwen/Qwen2.5-1.5B-Instruct", args=args, train_dataset=dataset).train()
```

## Expected dataset

- `prompt` — the student-facing prompt.
- `privileged_context` — **only** the extra teacher-only information (demonstration / hint /
  feedback). The trainer builds the teacher prompt from both.

## When to use it

- **Continual learning from demonstrations**: you want to add a skill **without forgetting** old
  ones, and you have demonstration data but **no reward function**.
- You have **no larger teacher** — the model teaches itself via privileged context.
- If you *do* have a stronger teacher, use [GKD](01-gkd.md)/[Distillation](02-distillation.md).

!!! tldr "One line"
    SDFT = on-policy SFT where the model, shown a demonstration in-context, teaches the version of
    itself that wasn't ⇒ learn new skills without forgetting.

Next: [2.6 · SDPO](06-sdpo.md).
