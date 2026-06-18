# 3.3 · References & Further Reading

## Papers behind the trainers

| Algorithm | Paper | ID |
|---|---|---|
| **GKD** / **Distillation** | *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (Agarwal et al.) | [2306.13649](https://huggingface.co/papers/2306.13649) |
| **MiniLLM** | *Knowledge Distillation of Large Language Models* (Gu, Dong, Wei, Huang) | [2306.08543](https://huggingface.co/papers/2306.08543) |
| **GOLD** | builds on *Universal Logit Distillation* + GKD scheduling | see [2306.13649](https://huggingface.co/papers/2306.13649) |
| **SDFT** | *Self-Distillation Enables Continual Learning* (Shenfeld, Damani, Hübotter, Agrawal) | [2601.19897](https://huggingface.co/papers/2601.19897) |
| **SDPO** | *Reinforcement Learning via Self-Distillation* (Hübotter et al.) | [2601.20802](https://huggingface.co/papers/2601.20802) |
| **SSD** | *Embarrassingly Simple Self-Distillation Improves Code Generation* | [2604.01193](https://huggingface.co/papers/2604.01193) |

## Foundational references

- **Knowledge distillation (classic).** Hinton, Vinyals, Dean — *Distilling the Knowledge in a
  Neural Network* — [1503.02531](https://huggingface.co/papers/1503.02531).
- **Sequence-level KD.** Kim & Rush — *Sequence-Level Knowledge Distillation* —
  [1606.07947](https://huggingface.co/papers/1606.07947).
- **Exposure bias / imitation learning.** Ross, Gordon, Bagnell — *DAgger: A Reduction of
  Imitation Learning and Structured Prediction to No-Regret Online Learning* —
  [1011.0686](https://huggingface.co/papers/1011.0686).
- **Scheduled sampling.** Bengio et al. — [1506.03099](https://huggingface.co/papers/1506.03099).
- **Policy gradient / REINFORCE.** Williams (1992); Sutton & Barto, *Reinforcement Learning: An
  Introduction* (2nd ed.).
- **PPO.** Schulman et al. — *Proximal Policy Optimization Algorithms* —
  [1707.06347](https://huggingface.co/papers/1707.06347).
- **GRPO.** Shao et al. — *DeepSeekMath* — [2402.03300](https://huggingface.co/papers/2402.03300).
- **Generalized JSD.** background on the generalized Jensen–Shannon divergence as a \(\beta\)-mixture
  interpolation between forward and reverse KL (see GKD paper, §3).

## TRL source & docs

- TRL repository: <https://github.com/huggingface/trl>
- TRL distillation docs: <https://huggingface.co/docs/trl/distillation_trainer>
- Trainer source (experimental namespace):
  - `trl/experimental/gkd/` — GKD
  - `trl/experimental/distillation/` — Distillation
  - `trl/experimental/gold/` — GOLD
  - `trl/experimental/minillm/` — MiniLLM
  - `trl/experimental/sdft/` — SDFT
  - `trl/experimental/sdpo/` — SDPO
  - `trl/experimental/ssd/` — SSD
- TRL `paper_index.md` maps each method to its paper and a short description.

## How this lecture maps to the code

| Lecture concept | Code location (config field) |
|---|---|
| On-policy fraction \(\lambda\) | `lmbda` |
| Divergence direction \(\beta\) | `beta` / `distillation_alpha` |
| Generalized JSD support | `loss_top_k`, `loss_add_tail`, `distillation_topk` |
| Sequence-level KD | `seq_kd` |
| Temperature | `temperature`, `kd_temperature` |
| Teacher choice (self-distill) | `teacher_model_kind` (`base`/`live`/`ema`) |
| Cross-tokenizer alignment | `use_uld_loss`, `teacher_tokenizer_name_or_path` |
| RL objective | `MiniLLMConfig`/`SDPOConfig` (GRPO-derived) |

!!! note "Paper IDs"
    Links use the `https://huggingface.co/papers/<id>` scheme (same ID suffix as arXiv). Some IDs
    correspond to recent TRL additions; if a link 404s, search the title on the Hugging Face papers
    portal or the TRL `paper_index.md`.

---

*This site was built from a close reading of the TRL source at the time of writing. Trainers in
TRL are intentionally self-contained — each is meant to be read and modified in isolation — so the
chapters here describe them individually rather than as a unified abstraction.*
