# 3.2 · Runnable Code Examples

Minimal, copy-pasteable snippets for each trainer. All live under `trl.experimental`, so install a
recent TRL and import from there.

!!! warning "Experimental API"
    These imports (`trl.experimental.*`) are not part of TRL's stable surface and may change
    between versions. Pin your TRL version and check the upstream docstrings if an argument is
    rejected.

## Setup

```bash
pip install "trl>=0.16" transformers datasets accelerate
# optional, for fast on-policy generation:
pip install vllm
```

```python
from datasets import Dataset

# Conversational dataset (GKD / Distillation / GOLD)
messages_ds = Dataset.from_dict({
    "messages": [
        [{"role": "user", "content": "What is the capital of France?"},
         {"role": "assistant", "content": "Paris."}],
    ]
})

# Prompt-only dataset (MiniLLM / SDPO / SSD); SDFT/SDPO add privileged_context
prompt_ds = Dataset.from_dict({
    "prompt": [[{"role": "user", "content": "Solve 2+2."}]],
})
```

## 1 · GKD

```python
from trl.experimental.gkd import GKDConfig, GKDTrainer

args = GKDConfig(
    output_dir="gkd-model",
    lmbda=1.0,        # fully on-policy
    beta=0.5,         # balanced JSD
    temperature=0.9,
    max_new_tokens=128,
)
GKDTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    teacher_model="Qwen/Qwen2.5-1.5B-Instruct",
    args=args,
    train_dataset=messages_ds,
).train()
```

## 2 · Distillation (scale: vLLM + teacher server)

```python
from trl.experimental.distillation import DistillationConfig, DistillationTrainer

args = DistillationConfig(
    output_dir="distill-model",
    lmbda=1.0, beta=1.0,              # on-policy reverse KL
    loss_top_k=1, loss_add_tail=True,
    use_vllm=True,                   # vLLM student generation
    use_teacher_server=True,
    teacher_model_server_url="http://localhost:8000",  # external vLLM teacher
    max_length=1024, max_completion_length=512,
)
DistillationTrainer(
    model="Qwen/Qwen2.5-0.5B",
    args=args, train_dataset=messages_ds, processing_class=tokenizer,
).train()
```

A local teacher works too — drop the server flags and set `teacher_model_name_or_path`.

## 3 · GOLD (cross-tokenizer)

```python
from trl.experimental.gold import GOLDConfig, GOLDTrainer

args = GOLDConfig(
    output_dir="gold-model",
    teacher_model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
    teacher_tokenizer_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",  # different family
    use_uld_loss=True, use_extended_uld=True, uld_use_hybrid_loss=True,
    lmbda=1.0, beta=0.5,
)
GOLDTrainer(
    model="meta-llama/Llama-3.2-1B-Instruct",   # different tokenizer than teacher
    args=args, train_dataset=messages_ds,
).train()
```

## 4 · MiniLLM (reverse KL via GRPO)

```python
from trl.experimental.minillm import MiniLLMConfig, MiniLLMTrainer

args = MiniLLMConfig(
    output_dir="minillm-model",
    num_generations=4,
    rkl_advantage=True, single_step_decomposition=True,
    length_normalization=True, kd_temperature=1.0,
)
MiniLLMTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    teacher_model="Qwen/Qwen2.5-1.5B-Instruct",
    args=args, train_dataset=prompt_ds,
).train()
```

## 5 · SDFT (continual learning from demonstrations)

```python
from trl.experimental.sdft import SDFTConfig, SDFTTrainer

sdft_ds = Dataset.from_dict({
    "prompt": [[{"role": "user", "content": "Solve 2+2."}]],
    "privileged_context": ["Example answer: 4."],   # teacher-only info
})
args = SDFTConfig(
    output_dir="sdft-model",
    distillation_mode="topk_logits", distillation_topk=5, distillation_alpha=0.5,
    teacher_model_kind="base",
    max_completion_length=64,
)
SDFTTrainer(model="Qwen/Qwen2.5-1.5B-Instruct", args=args, train_dataset=sdft_ds).train()
```

## 6 · SDPO (dense signal from feedback)

```python
from trl.experimental.sdpo import SDPOConfig, SDPOTrainer

def reward_func(completions, **kwargs):
    # 1.0 if the completion contains "4", else 0.0 (toy verifier)
    return [1.0 if "4" in c else 0.0 for c in completions]

sdpo_ds = Dataset.from_dict({
    "prompt": [[{"role": "user", "content": "Solve 2+2."}]],
    "privileged_context": ["Your earlier answer used the wrong format."],
})
args = SDPOConfig(
    output_dir="sdpo-model",
    distillation_mode="topk_logits", distillation_topk=100,
    include_environment_feedback=True,
)
SDPOTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    reward_funcs=reward_func, args=args, train_dataset=sdpo_ds,
).train()
```

## 7 · SSD (simple self-distillation)

```python
from trl.experimental.ssd import SSDConfig, SSDTrainer

args = SSDConfig(
    output_dir="ssd-model",
    temperature=1.0, top_p=0.95,    # T_train, rho_train
    filter_empty=True,
    max_completion_length=256,
)
SSDTrainer(model="Qwen/Qwen2.5-0.5B", args=args, train_dataset=prompt_ds).train()
```

## Notes that save you time

- **Gemma-2 + GKD/Distillation:** known issues with logit softcapping; prefer eager attention or a
  different model family if you hit NaNs.
- **vLLM `colocate` memory:** when the student vLLM engine shares a GPU with the teacher, lower
  `vllm_gpu_memory_utilization` (Distillation defaults to `0.3`).
- **`num_generations` vs batch size:** generation batch must split into whole prompt groups —
  `generation_batch_size * num_generations == per_device_train_batch_size * gradient_accumulation_steps`.
- **Reverse KL needs samples:** any `beta>0` / reverse-KL setting requires on-policy generation;
  you cannot compute it on a fixed dataset ([0.3](../foundations/03-cross-entropy-kl-jsd.md)).

Next: [3.3 · References](03-references.md).
