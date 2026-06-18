# 2.7 · SSD — Simple Self-Distillation

!!! abstract "At a glance"
    | | |
    |---|---|
    | **Class** | `trl.experimental.ssd.SSDTrainer`, `SSDConfig` |
    | **Base** | `_BaseConfig` / `_BaseTrainer` |
    | **Teacher** | **none** — the model samples from itself |
    | **Loss** | plain **cross-entropy** on self-generated samples |
    | **Paper** | *Embarrassingly Simple Self-Distillation Improves Code Generation* — [2604.01193](https://huggingface.co/papers/2604.01193) |

## Idea — the minimalist baseline

SSD is the simplest member of the whole family, and a useful **lower bound** to compare the others
against. There is **no teacher, no divergence, no reward** — just:

1. **Sample** completions from the model itself at a chosen training-time temperature/truncation
   (\(T_\text{train}, \rho_\text{train}\) in the paper).
2. Optionally **filter** out empty / single-line stub completions (`filter_empty`).
3. **Fine-tune** on those raw, *unverified* samples with ordinary **cross-entropy**
   ([0.5](../foundations/05-mle-and-sft.md)).

That's it. The trick the paper highlights is that the **training-time** sampling configuration
(\(T_\text{train}, \rho_\text{train}\)) is decoupled from the **evaluation-time** configuration
(\(T_\text{eval}, \rho_\text{eval}\)): distilling the model's own high-temperature behaviour back
into itself can measurably improve code generation at eval time.

```mermaid
flowchart LR
    M["model"] --> G["sample completions<br/>(T_train, top_k, top_p)"]
    G --> F["filter_empty (drop stubs)"]
    F --> CE["cross-entropy fine-tune on samples"]
    CE --> M
```

## Where it sits

\((\text{teacher}=\text{none},\ \lambda=1\ \text{(samples from self)},\ \text{loss}=\text{cross-entropy})\).
Equivalent to **on-policy SFT on your own samples** — no JSD, no \(\beta\) knob at all.

## Loss / math

Pure negative log-likelihood on the self-generated tokens \(\hat y \sim \pi_\theta(\cdot\mid x;
T_\text{train})\):

$$
\mathcal{L}(\theta) = -\sum_t \log \pi_\theta(\hat y_t \mid \hat y_{<t}, x).
$$

There is no teacher distribution to match — the only "distillation" is that the **targets are the
model's own samples**. Compared to the master objective of
[1.3](../on-policy/03-generalized-kd-and-jsd.md), SSD is the degenerate case where the teacher is
the student and the loss collapses to sampled-token cross-entropy.

## Config — what matters (`SSDConfig`)

| Param | Default | Meaning |
|---|---|---|
| `temperature` | `1.0` | training-time sampling temperature \(T_\text{train}\) |
| `top_k` | `0` | top-k sampling (`0` = off) |
| `top_p` | `1.0` | nucleus sampling \(\rho_\text{train}\) |
| `min_p` | `None` | min-probability sampling |
| `repetition_penalty` | `1.0` | penalize repeats during sampling |
| `filter_empty` | `True` | drop empty / single-line stub completions |
| `num_iterations` | `1` | optimization passes per generated batch |
| `max_completion_length` | `256` | tokens generated |
| `max_prompt_length` | `512` | prompt truncation (from the left) |
| `generation_batch_size` / `steps_per_generation` | auto | rollout reuse scheduling |
| `use_vllm` | `False` | vLLM generation |

!!! note "No `beta`, no teacher fields"
    Unlike every other trainer in Part 2, `SSDConfig` has **no `beta`, no `lmbda`, no teacher
    parameters** — that absence *is* the design.

## Code

```python
from trl.experimental.ssd import SSDConfig, SSDTrainer

args = SSDConfig(
    output_dir="ssd-model",
    temperature=1.0, top_p=0.95,   # T_train, rho_train
    filter_empty=True,
    max_completion_length=256,
)
SSDTrainer(model="Qwen/Qwen2.5-0.5B", args=args, train_dataset=dataset).train()
```

## When to use it

- You want a **dead-simple, teacher-free** self-improvement loop — especially for **code
  generation**, the paper's target domain.
- As a **baseline**: if a fancier method (GKD, MiniLLM, SDPO) doesn't beat SSD on your task, the
  added complexity isn't paying off.
- If you need the teacher's distribution shape (mode-seeking vs mass-covering) or a verifier-driven
  signal, step up to [GKD](01-gkd.md) / [MiniLLM](04-minillm.md) / [SDPO](06-sdpo.md).

!!! tldr "One line"
    SSD = sample from yourself, (optionally) filter, and cross-entropy fine-tune on the samples —
    the embarrassingly simple self-distillation baseline.

Next: [Part 3 · Practice](../practice/01-comparison-and-choosing.md).
