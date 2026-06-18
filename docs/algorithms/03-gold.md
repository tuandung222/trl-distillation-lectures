# 2.3 · GOLD — General Online Logit Distillation

!!! abstract "At a glance"
    | | |
    |---|---|
    | **Class** | `trl.experimental.gold.GOLDTrainer`, `GOLDConfig` |
    | **Base** | subclasses `SFTTrainer`; inherits GKD's on/off-policy scheduling |
    | **Teacher** | separate model **with a different tokenizer** |
    | **Loss** | Universal Logit Distillation (ULD), optionally **hybrid** with JSD |
    | **Builds on** | ULD + GKD ([2306.13649](https://huggingface.co/papers/2306.13649)) |

## Idea

Every method so far assumed the student and teacher **share a vocabulary**, so their probability
vectors are comparable index-by-index. **GOLD removes that assumption.** It is an extension of
**Universal Logit Distillation (ULD)** that supports **student/teacher pairs with different
tokenizers** (e.g. a **LLaMA** student with a **Qwen** teacher). It aligns the *text spans*
produced by each tokenizer and merges the associated logits so that **no completion tokens are
dropped**.

## Where it sits

\((\text{teacher}=\text{separate, different tokenizer},\ \lambda,\beta\ \text{inherited from GKD},\ \text{support}=\text{aligned/merged})\).
GOLD = GKD's scheduling + a cross-tokenizer alignment layer.

## The cross-tokenizer problem

The same text "distillation" might be one token for the teacher but three for the student
(`dist`,`ill`,`ation`). Their logit vectors then live in **different spaces of different sizes**
and at **different positions** — you cannot subtract them. Two ideas solve this:

1. **Universal Logit Distillation (ULD).** Compare the **sorted** probability vectors instead of
   aligning token identities — distribution *shape* rather than per-token identity. The original
   ULD uses simple positional truncation.
2. **Extended alignment + probability merging (GOLD's default).** Incrementally decode student
   and teacher tokens, **group spans with the same visible text**, and **merge** the probabilities
   inside each group. Merging a teacher multi-token span into a single student token chains the
   conditional probabilities so the masses remain comparable.

```mermaid
flowchart LR
    ST["student tokens: dist|ill|ation"] --> AL["align by visible text"]
    TT["teacher tokens: distillation"] --> AL
    AL --> MG["merge probabilities within each group"]
    MG --> H{"hybrid?"}
    H -->|matched vocab| JSD["JSD on direct matches"]
    H -->|unmatched| ULD["sorted-prob ULD loss"]
```

## Loss / math — the hybrid ULD loss

With `uld_use_hybrid_loss=True`, GOLD splits the completion tokens into **matched** (a direct
student↔teacher mapping exists) and **unmatched**:

$$
\mathcal{L}_{\text{GOLD}} = w_{\text{match}}\,\mathcal{L}_{\text{JSD}}^{\text{matched}}
+ w_{\text{unmatch}}\,\mathcal{L}_{\text{ULD}}^{\text{unmatched}}
+ w_{\text{ce}}\,\mathcal{L}_{\text{CE}} .
$$

- **Matched** tokens use the exact generalized JSD ([0.3](../foundations/03-cross-entropy-kl-jsd.md)).
- **Unmatched** tokens fall back to the sorted-probability ULD loss.
- Weights default to **adaptive** (based on vocabulary overlap) when
  `uld_hybrid_matched_weight`/`uld_hybrid_unmatched_weight` are `None`; otherwise you set both.
- An optional cross-entropy term has weight `uld_crossentropy_weight` (default `0.0`).

## Config — what matters (`GOLDConfig`)

| Param | Default | Meaning |
|---|---|---|
| `use_uld_loss` | `False` | turn on Universal Logit Distillation — **set `True` for cross-tokenizer** |
| `teacher_tokenizer_name_or_path` | `None` | **required** with ULD; the teacher's tokenizer for alignment |
| `use_extended_uld` | `True` | tokenizer-based alignment + merging (vs. plain positional ULD) |
| `uld_use_hybrid_loss` | `False` | combine JSD (matched) + ULD (unmatched) |
| `uld_hybrid_matched_weight` | `None` | weight for matched JSD term (`None` = adaptive) |
| `uld_hybrid_unmatched_weight` | `None` | weight for unmatched ULD term (`None` = adaptive) |
| `uld_crossentropy_weight` | `0.0` | weight for the CE term |
| `uld_distillation_weight` | `1.0` | weight for the ULD distillation term |
| `uld_student_temperature` / `uld_teacher_temperature` | `1.0` | per-side temperatures |
| `lmbda` / `beta` / `seq_kd` | `0.5` / `0.5` / `False` | **inherited from GKD** (on-policy & JSD knobs) |
| `temperature` | `0.9` | sampling temperature |
| `learning_rate` | `1e-7` | overridden default (very small) |

## Code

```python
from trl.experimental.gold import GOLDConfig, GOLDTrainer

args = GOLDConfig(
    output_dir="gold-model",
    teacher_model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
    teacher_tokenizer_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",  # different family!
    use_uld_loss=True, use_extended_uld=True, uld_use_hybrid_loss=True,
    lmbda=1.0, beta=0.5,   # on-policy, balanced JSD
)
# student uses a DIFFERENT tokenizer, e.g. a LLaMA-family model
GOLDTrainer(model="meta-llama/Llama-3.2-1B-Instruct", args=args,
            train_dataset=dataset).train()
```

## When to use it

- **The one case the others cannot handle:** student and teacher use **different tokenizers**
  (mixed model families — LLaMA ↔ Qwen ↔ Mistral, etc.).
- You want cross-tokenizer KD **and** the on-policy/JSD flexibility of GKD in one run.
- If student & teacher share a tokenizer, prefer [GKD](01-gkd.md)/[Distillation](02-distillation.md) —
  GOLD's alignment overhead buys you nothing there.

!!! tldr "One line"
    GOLD = GKD + Universal Logit Distillation ⇒ on-policy KD **across different tokenizers**.

Next: [2.4 · MiniLLM](04-minillm.md).
