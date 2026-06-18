# 0.6 · Reinforcement Learning, Policy Gradient & GRPO

Two of our algorithms — [MiniLLM](../algorithms/04-minillm.md) and
[SDPO](../algorithms/06-sdpo.md) — are built on **reinforcement learning** machinery (they
subclass `GRPOTrainer`/`GRPOConfig`). This chapter gives you exactly the RL you need.

## LM generation as a sequential decision process

Treat the LM as a **policy** \(\pi_\theta\). Given a prompt \(x\) (the "state"), it takes
"actions" (tokens) \(y_1, y_2, \dots\) until it stops, producing a trajectory \(y\). A **reward**
\(R(x, y)\) scores the finished trajectory (e.g. *did the code pass the tests? is the math
answer correct?*). The RL objective is to maximize expected reward:

$$
J(\theta) = \mathbb{E}_{x \sim \mathcal{D}} \; \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \big[\, R(x, y) \,\big].
$$

Crucially, the inner expectation is **over the policy's own samples** — RL is inherently
**on-policy**. (This is why the on-policy distillation literature borrows RL tooling.)

## The policy gradient (REINFORCE)

We cannot backprop through sampling directly, but the **log-derivative trick** gives an
unbiased gradient estimator:

$$
\nabla_\theta J(\theta)
= \mathbb{E}_{y \sim \pi_\theta}\!\big[\, R(x,y)\, \nabla_\theta \log \pi_\theta(y \mid x) \,\big].
$$

Intuition: **push up** the log-probability of trajectories that got high reward, **push down**
those that got low reward. Expanding the per-token log-prob, the gradient becomes a sum over
generated tokens, each weighted by the trajectory's reward.

### Baselines and advantages (variance reduction)

Raw rewards make this estimator very noisy. Subtract a **baseline** \(b(x)\) to get the
**advantage** \(A = R(x,y) - b(x)\):

$$
\nabla_\theta J(\theta) = \mathbb{E}\big[\, A(x,y)\, \nabla_\theta \log \pi_\theta(y\mid x)\,\big].
$$

Subtracting any \(b(x)\) that does not depend on \(y\) keeps the estimator **unbiased** but can
dramatically **reduce variance**. The question "what baseline?" is what distinguishes PPO, RLOO,
GRPO, etc.

## GRPO: Group Relative Policy Optimization

**GRPO** removes the learned value network. For each prompt it samples a **group** of \(G\)
completions \(\{y^{(1)}, \dots, y^{(G)}\}\), scores them, and uses the **group mean as the
baseline**. The advantage of completion \(i\) is its reward standardized within the group:

$$
A^{(i)} = \frac{R(x, y^{(i)}) - \operatorname{mean}_j R(x, y^{(j)})}{\operatorname{std}_j R(x, y^{(j)})}.
$$

Then it maximizes a clipped, importance-weighted objective (PPO-style) with a KL penalty to a
reference model:

$$
\mathcal{L}_{\text{GRPO}} = -\,\mathbb{E}\Big[\min\big(r_t A,\; \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)A\big)\Big]
+ \gamma_{\text{KL}}\, D_{\mathrm{KL}}\!\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big),
\qquad r_t = \frac{\pi_\theta(y_t\mid \cdot)}{\pi_{\theta_{\text{old}}}(y_t\mid \cdot)} .
$$

The pieces that matter for us:

- **Group sampling** — controlled by `num_generations` (\(G\)). The student must generate
  several completions per prompt — this is the on-policy data source reused by MiniLLM/SDPO.
- **Relative advantage** — no value model; the baseline is the group mean.
- **Generation batching** — `generation_batch_size`, `steps_per_generation` decouple how often
  the (expensive) generation happens from optimizer steps. You will see these exact knobs in
  [MiniLLM's config](../algorithms/04-minillm.md).

```mermaid
flowchart LR
    P["prompt x"] --> G["sample G completions<br/>(num_generations)"]
    G --> R["score each: R(x, yⁱ)"]
    R --> A["advantage Aⁱ = (Rⁱ − mean)/std"]
    A --> U["policy-gradient update on π_θ"]
```

## The bridge to distillation

Here is the key reinterpretation used by [MiniLLM](../algorithms/04-minillm.md): instead of an
external reward \(R\), use a **distillation signal** as the reward. If we set

$$
R(x,y) \;\propto\; -\log \frac{\pi_\theta(y\mid x)}{\pi_T(y\mid x)},
$$

then maximizing expected reward over the student's own samples **is** minimizing the
**reverse KL** \(D_{\mathrm{KL}}(\pi_\theta \| \pi_T)\) — exactly the mode-seeking objective from
[0.3](03-cross-entropy-kl-jsd.md). RL machinery (group baselines, advantages, length
normalization) becomes the *optimizer* for an on-policy distillation loss. Similarly,
[SDPO](../algorithms/06-sdpo.md) blends a GRPO policy-gradient term with a self-distillation term.

!!! tldr "Takeaways"
    - RL maximizes expected reward over the **policy's own samples** (inherently on-policy).
    - Policy gradient = "scale \(\nabla\log\pi_\theta\) by the advantage"; baselines cut variance.
    - **GRPO** uses a group of \(G\) samples and the group-mean baseline (no value net).
    - Reverse-KL distillation can be cast as RL with reward \(-\log(\pi_\theta/\pi_T)\) — the
      MiniLLM trick.

Next: [0.7 — Knowledge distillation basics](07-knowledge-distillation-basics.md).
