# 2.2 · Distillation — Scalable On-Policy KD

!!! abstract "At a glance"
    | | |
    |---|---|
    | **Class** | `trl.experimental.distillation.DistillationTrainer`, `DistillationConfig` |
    | **Base** | `_BaseConfig` / `_BaseTrainer` (independent of `SFTConfig`) |
    | **Teacher** | separate local model **or external vLLM server** |
    | **Loss** | generalized JSD / KL, optionally restricted to **top-k** |
    | **Paper** | same idea as GKD — [2306.13649](https://huggingface.co/papers/2306.13649) |

## Idea

The Distillation trainer is **GKD re-engineered for speed and scale**. The *objective* is the
same generalized JSD (the \(\lambda,\beta\) story from [Part 1](../on-policy/03-generalized-kd-and-jsd.md)),
but the *machinery* is rebuilt so that on-policy KD is practical for large teachers:

- **vLLM student generation** with a **generation buffer** — amortize expensive sampling across
  many optimizer steps.
- **External teacher server** — the teacher can live behind an HTTP/vLLM endpoint
  (`use_teacher_server`, `teacher_model_server_url`), so you do not need to hold a 100B-parameter
  teacher in the trainer process.
- **Top-k loss** (`loss_top_k`) — compute the divergence over only the K most probable tokens
  (plus an optional tail bucket), so a teacher server only has to transmit K log-probs per
  position instead of the full vocabulary.

Its defaults are **fully on-policy**: `lmbda=1.0`, `beta=1.0` (reverse KL).

## Where it sits

\((\text{teacher}=\text{separate/server},\ \lambda=1.0,\ \beta=1.0,\ \text{support}=\text{top-k})\).
Think "GKD, but production-grade, with a top-k loss and a teacher you can call over the network."

## Loss / math

Same generalized JSD as GKD, but the **support** of the divergence can be restricted. With
`loss_top_k = K`, define the top-K index set \(\mathcal{S}\) (selected per the rule below),
renormalize both distributions on \(\mathcal{S}\) (optionally adding a single **tail bucket**
\(\tau = 1 - \sum_{i\in\mathcal{S}} p_i\) when `loss_add_tail=True`), and compute the divergence
on this reduced support:

$$
\tilde\pi(i) = \frac{\pi(i)}{\sum_{j\in\mathcal{S}}\pi(j)}\ (i\in\mathcal{S}), \qquad
\ell = D^{(\beta)}_{\mathrm{JSD}}\!\big(\tilde\pi_T \,\|\, \tilde\pi_\theta\big)\ \text{over}\ \mathcal{S}\cup\{\text{tail}\}.
$$

**Support-selection rule** (from the config):

- forward KL (\(\beta=0\)) → **teacher's** top-k;
- reverse KL (\(\beta=1\)) → **student's** top-k;
- mixed JSD (\(0<\beta<1\)) → the **union**.
- Special case `loss_top_k == 1` with `beta > 0`: the forward support still uses the teacher's
  top-1; the reverse top-1 token is chosen by `reverse_kl_top_1_mode` (`"sampled"` = the actual
  completion token, `"argmax"` = the student's top-1).
- `loss_top_k = 0` → full vocabulary (exact, slower).

## Mechanism

```mermaid
flowchart LR
    P["prompts"] --> B["generation buffer<br/>(vLLM student, num_generations)"]
    B --> S["student logits (local)"]
    B --> T{"teacher"}
    T -->|local| TL["teacher forward pass"]
    T -->|use_teacher_server| TS["HTTP: top-k logprobs<br/>from vLLM teacher"]
    S --> L["top-k JSD/KL(β)"]
    TL --> L
    TS --> L
    L --> U["update student; periodically<br/>sync weights to vLLM (vllm_sync_frequency)"]
```

The **generation buffer** decouples how often you generate (expensive) from how often you take
optimizer steps: `generation_batch_size = (per_device_train_batch_size * gradient_accumulation_steps) / num_generations`.

## Config — what matters (`DistillationConfig`)

| Param | Default | Meaning |
|---|---|---|
| `lmbda` | `1.0` | on-policy fraction (default fully on-policy) |
| `beta` | `1.0` | JSD interpolation (default reverse KL) |
| `temperature` | `1.0` | sampling + loss temperature |
| `loss_top_k` | `1` | top-k support for the loss; `0` = full vocab |
| `loss_add_tail` | `True` | add a tail bucket for the remaining mass |
| `reverse_kl_top_1_mode` | `"sampled"` | reverse top-1 selection when `loss_top_k==1, beta>0` |
| `use_teacher_server` | `False` | fetch teacher logprobs from an external vLLM server |
| `teacher_model_server_url` | `None` | base URL of that teacher server |
| `num_generations` | `1` | completions per prompt |
| `generation_batch_size` | auto | unique prompts per worker per step |
| `max_completion_length` | `512` | tokens generated per completion |
| `max_length` | `1024` | total prompt+completion length |
| `use_vllm` | `False` | vLLM for student generation |
| `learning_rate` | `1e-6` | overridden default (KD-friendly) |

!!! warning "Server-mode constraints"
    With `use_teacher_server=True`: `beta=0` needs `loss_top_k > 0` (uses the teacher's top-k for
    the forward term); `beta > 0` requires `loss_top_k == 1` and only `"sampled"` reverse top-1.
    Also incompatible with `use_liger_kernel`.

## Code

```python
from trl.experimental.distillation import DistillationConfig, DistillationTrainer

args = DistillationConfig(
    output_dir="distill-model",
    lmbda=1.0, beta=1.0,            # fully on-policy reverse KL
    loss_top_k=1, loss_add_tail=True,
    use_teacher_server=True,
    teacher_model_server_url="http://localhost:8000",  # vLLM teacher
    use_vllm=True,                 # vLLM student generation
    max_length=1024, max_completion_length=512,
)
DistillationTrainer(model="Qwen/Qwen2.5-0.5B", args=args,
                    train_dataset=dataset, processing_class=tok).train()
```

## When to use it

- You want **on-policy KD at scale** — large teachers, long completions, fast generation.
- The teacher is too big to colocate ⇒ run it as a **vLLM server** and stream top-k logprobs.
- You are happy with the GKD objective but need throughput. (If tokenizers differ, you still need
  [GOLD](03-gold.md); the top-k machinery here assumes a shared vocabulary.)

!!! tldr "One line"
    Distillation = GKD's objective + vLLM generation buffer + external teacher server + top-k
    loss ⇒ on-policy KD that scales.

Next: [2.3 · GOLD](03-gold.md).
