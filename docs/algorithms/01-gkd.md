# 2.1 · GKD — Generalized Knowledge Distillation

!!! abstract "At a glance"
    | | |
    |---|---|
    | **Class** | `trl.experimental.gkd.GKDTrainer`, `GKDConfig` |
    | **Base** | wraps `SFTTrainer` (`GKDConfig` extends `SFTConfig`) |
    | **Teacher** | separate model (same tokenizer) |
    | **Loss** | generalized JSD (Eq. 1 of the paper) |
    | **Paper** | *On-Policy Distillation of LMs: Learning from Self-Generated Mistakes* — [2306.13649](https://huggingface.co/papers/2306.13649) |

## Idea

GKD is the **reference implementation** of the master objective from
[1.3](../on-policy/03-generalized-kd-and-jsd.md). It takes an `SFTTrainer`, adds a `teacher_model`,
lets the student **generate** its own completions (on-policy), and replaces one-hot cross-entropy
with the **generalized Jensen–Shannon divergence** between student and teacher. The flexible
divergence (forward KL ↔ reverse KL) is what makes it work even when the student lacks the
capacity to perfectly mimic the teacher.

## Where it sits

\((\text{teacher}=\text{separate},\ \lambda \in [0,1],\ \beta \in [0,1],\ \text{support}=\text{full vocab})\).
It is the *general* point — the other Family-A trainers are GKD plus one twist.

## Loss / math

Per token (masked to completion tokens), GKD minimizes the generalized JSD with mixture
\(m_\beta = \beta\,\pi_\theta + (1-\beta)\,\pi_T\):

$$
\ell^{(\beta)}_t = \beta\,D_{\mathrm{KL}}\!\big(\pi_T \,\|\, m_\beta\big) + (1-\beta)\,D_{\mathrm{KL}}\!\big(\pi_\theta \,\|\, m_\beta\big),
$$

with the corner cases \(\beta=0 \Rightarrow\) forward KL \(D_{\mathrm{KL}}(\pi_T\|\pi_\theta)\)
and \(\beta=1 \Rightarrow\) reverse KL \(D_{\mathrm{KL}}(\pi_\theta\|\pi_T)\). Logits are scaled by
`temperature` before the softmax. Sequences are on-policy with probability \(\lambda\). The exact
implementation is `GKDTrainer.generalized_jsd_loss` (annotated in
[0.3](../foundations/03-cross-entropy-kl-jsd.md)).

## Mechanism

```mermaid
flowchart LR
    X["prompt x"] --> C{"λ coin"}
    C -->|on-policy| GEN["student generates y ~ π_θ<br/>(temperature, max_new_tokens)"]
    C -->|off-policy| DS["use dataset completion<br/>(or teacher if seq_kd)"]
    GEN --> F["one forward pass each:<br/>student logits, teacher logits"]
    DS --> F
    F --> L["generalized JSD(β) per token"]
    L --> U["update student θ"]
```

The teacher is frozen (eval mode, dropout disabled). `seq_kd=True` makes the **teacher** generate
the off-policy sequences (sequence-level KD), so \(\lambda=0,\texttt{seq\_kd=True}\) is supervised
JSD on teacher text.

## Config — what matters (`GKDConfig`)

| Param | Default | Meaning |
|---|---|---|
| `lmbda` | `0.5` | on-policy fraction; `0`=supervised JSD, `1`=on-policy JSD (random per batch) |
| `beta` | `0.5` | JSD interpolation; `0`=forward KL, `1`=reverse KL |
| `temperature` | `0.9` | sampling temperature (also used in the loss) |
| `seq_kd` | `False` | teacher generates the off-policy sequences (sequence-level KD) |
| `max_new_tokens` | `128` | tokens generated per completion |
| `teacher_model_name_or_path` | `None` | teacher; if `None`, uses the student itself |
| `disable_dropout` | `True` | freeze dropout (stable teacher/student logits) |

Both `lmbda` and `beta` are validated to lie in \([0,1]\).

!!! warning "Gemma2 gotcha"
    Train Gemma2 with `attn_implementation="kernels-community/flash-attn2"`, else soft-capping
    produces NaNs in the logits.

## Code

```python
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.experimental.gkd import GKDConfig, GKDTrainer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
student = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
teacher = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-1.5B-Instruct")

train = Dataset.from_dict({"messages": [[
    {"role": "user", "content": "Hi, how are you?"},
    {"role": "assistant", "content": "I'm great thanks"},
]] * 100})

args = GKDConfig(output_dir="gkd-model", lmbda=1.0, beta=1.0,  # fully on-policy, reverse KL
                 temperature=0.9, max_new_tokens=128, per_device_train_batch_size=1)
GKDTrainer(model=student, teacher_model=teacher, args=args,
           processing_class=tok, train_dataset=train).train()
```

## Dataset

Conversational: a list of `messages`, each `{"role": system|user|assistant, "content": ...}`.

## When to use it

- Standard teacher→student KD where **both share a tokenizer**.
- You want explicit control over **how on-policy** (\(\lambda\)) and **which divergence** (\(\beta\)).
- Good first choice / baseline. If you then need speed or 100B-scale teachers, graduate to
  [Distillation](02-distillation.md); if tokenizers differ, use [GOLD](03-gold.md).

!!! tldr "One line"
    GKD = `SFTTrainer` + a teacher + student-generated samples + generalized JSD. The canonical
    on-policy KD.

Next: [2.2 · Distillation](02-distillation.md).
