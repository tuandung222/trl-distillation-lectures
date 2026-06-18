# 0.3 · Cross-Entropy, KL Divergence & JSD

This is the **most important foundations chapter**. Every distillation loss in Part 2 is built
from the quantities defined here.

## Entropy and cross-entropy

For a discrete distribution \(p\) over \(\mathcal{V}\), the **entropy** is

$$
H(p) = -\sum_{i} p_i \log p_i \;\ge 0 .
$$

The **cross-entropy** between a "true" distribution \(p\) and a model distribution \(q\) is

$$
H(p, q) = -\sum_{i} p_i \log q_i .
$$

If \(p\) is a **one-hot** label (all mass on the correct token \(y^\*\)), then
\(H(p,q) = -\log q_{y^\*}\) — the familiar **negative log-likelihood** used to train LMs by
next-token prediction.

## Kullback–Leibler (KL) divergence

The KL divergence measures how far \(q\) is from \(p\):

$$
\boxed{\,D_{\mathrm{KL}}(p \,\|\, q) = \sum_i p_i \log \frac{p_i}{q_i} = H(p,q) - H(p)\,}
$$

Key properties:

- \(D_{\mathrm{KL}}(p\|q) \ge 0\), with equality **iff** \(p = q\) (Gibbs' inequality).
- It is **not symmetric**: \(D_{\mathrm{KL}}(p\|q) \neq D_{\mathrm{KL}}(q\|p)\) in general.
- It is **not** a metric (no triangle inequality).

Because cross-entropy = entropy + KL, and \(H(p)\) does not depend on the model, **minimizing
cross-entropy w.r.t. the model is identical to minimizing KL.** This is the bridge between
"predict the next token" and "match a distribution."

## Forward vs reverse KL — the single most important distinction

In distillation the teacher is \(p = \pi_T\) and the student is \(q = \pi_\theta\). There are
**two** ways to plug them into KL, and they behave *very* differently.

=== "Forward KL (mass-covering)"

    $$
    D_{\mathrm{KL}}(\pi_T \,\|\, \pi_\theta) = \sum_i \pi_T(i)\,\log\frac{\pi_T(i)}{\pi_\theta(i)} .
    $$

    The expectation is under the **teacher**. Wherever \(\pi_T(i) > 0\), the student is
    *forced* to put non-trivial mass (else \(\log(\pi_T/\pi_\theta)\to\infty\)). The student
    becomes **mean-seeking / mass-covering**: it tries to cover *every* mode of the teacher,
    even spreading mass onto tokens it cannot model well. This is exactly the objective of
    standard maximum-likelihood KD (match the teacher's soft labels).

=== "Reverse KL (mode-seeking)"

    $$
    D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_T) = \sum_i \pi_\theta(i)\,\log\frac{\pi_\theta(i)}{\pi_T(i)} .
    $$

    The expectation is under the **student**. The student is penalized for putting mass where
    the teacher has little. It becomes **mode-seeking / zero-forcing**: it concentrates on the
    teacher's dominant modes and ignores the rest. For generative LMs this is usually what we
    want — crisp, confident, low-hallucination outputs — which is the core argument of
    [MiniLLM](../algorithms/04-minillm.md).

```mermaid
flowchart TB
    subgraph FwdKL["Forward KL: KL(teacher‖student)"]
      F["student spreads to cover<br/>ALL teacher modes<br/>(mean-seeking)"]
    end
    subgraph RevKL["Reverse KL: KL(student‖teacher)"]
      R["student locks onto<br/>the main mode<br/>(mode-seeking)"]
    end
```

!!! warning "Naming clash — read carefully"
    Different papers/codebases label the *same* quantity "forward" or "reverse" depending on
    convention. **Always anchor on which distribution the expectation is over.** In TRL's
    `GKDConfig`, the documented convention is: `beta = 0` → "the loss is the KL divergence"
    (forward), `beta = 1` → "the Inverse KL Divergence" (reverse). We keep that convention in
    this course.

### Why reverse KL needs on-policy samples

Reverse KL is an expectation **under the student** \(\pi_\theta\). You cannot compute it
honestly on a fixed off-policy dataset — you must evaluate it on sequences *drawn from the
student itself*. This is the mathematical seed of **on-policy** distillation (Part 1): the
loss direction the LM community prefers (reverse KL) **requires** student-generated data.

## Jensen–Shannon divergence and the *generalized* JSD

The symmetric **Jensen–Shannon divergence** uses the mixture \(m = \tfrac12(p+q)\):

$$
D_{\mathrm{JSD}}(p \,\|\, q) = \tfrac12 D_{\mathrm{KL}}(p\|m) + \tfrac12 D_{\mathrm{KL}}(q\|m).
$$

TRL's distillation trainers use the **generalized JSD** with an interpolation coefficient
\(\beta \in [0,1]\). Define the \(\beta\)-mixture

$$
m_\beta = \beta\,\pi_\theta + (1-\beta)\,\pi_T,
$$

and

$$
\boxed{\,D^{(\beta)}_{\mathrm{JSD}}(\pi_T \,\|\, \pi_\theta)
= \beta\,D_{\mathrm{KL}}(\pi_T \,\|\, m_\beta) + (1-\beta)\,D_{\mathrm{KL}}(\pi_\theta \,\|\, m_\beta).}
$$

This is **Eq. (1)** of the GKD paper ([2306.13649](https://huggingface.co/papers/2306.13649)),
and it is implemented verbatim in `GKDTrainer.generalized_jsd_loss`. The limits recover the
familiar cases:

| \(\beta\) | Generalized JSD reduces to | Behaviour |
|---|---|---|
| \(0\) | forward KL \(D_{\mathrm{KL}}(\pi_T \| \pi_\theta)\) | mass-covering |
| \(0.5\) | (a scaled) standard JSD | balanced |
| \(1\) | reverse KL \(D_{\mathrm{KL}}(\pi_\theta \| \pi_T)\) | mode-seeking |

!!! note "The \(\beta\) knob = the loss-direction knob"
    In Part 2 you will see `beta` everywhere. It is exactly this interpolation coefficient.
    Memorize: **`beta=0` ⇒ forward KL, `beta=1` ⇒ reverse KL.**

### The actual implementation (annotated)

```python
# trl/experimental/gkd/gkd_trainer.py (generalized_jsd_loss), simplified
student_lp = F.log_softmax(student_logits / temperature, dim=-1)
teacher_lp = F.log_softmax(teacher_logits / temperature, dim=-1)

if beta == 0:                      # forward KL: KL(teacher || student)
    jsd = F.kl_div(student_lp, teacher_lp, reduction="none", log_target=True)
elif beta == 1:                    # reverse KL: KL(student || teacher)
    jsd = F.kl_div(teacher_lp, student_lp, reduction="none", log_target=True)
else:                              # generalized JSD with mixture m_beta
    m = torch.logsumexp(
        torch.stack([student_lp + math.log(beta), teacher_lp + math.log(1 - beta)]),
        dim=0,
    )  # = log(beta * p_student + (1 - beta) * p_teacher)
    kl_t = F.kl_div(m, teacher_lp,  reduction="none", log_target=True)
    kl_s = F.kl_div(m, student_lp,  reduction="none", log_target=True)
    jsd = beta * kl_t + (1 - beta) * kl_s
```

(Note `torch.nn.functional.kl_div(input, target)` expects `input` to be **log-probabilities**
and computes \(\sum \text{target}\cdot(\log\text{target} - \text{input})\); with
`log_target=True` the `target` is also given in log-space. The argument order above is what
produces the stated directions.)

!!! tldr "Takeaways"
    - Cross-entropy minimization \(\equiv\) KL minimization (entropy term is constant).
    - **Forward KL** (expectation under teacher) is mass-covering; **reverse KL** (expectation
      under student) is mode-seeking and **needs on-policy samples**.
    - **Generalized JSD** interpolates between them with \(\beta\): `beta=0` forward KL,
      `beta=1` reverse KL. This single equation underlies GKD, Distillation, GOLD.

Next: [0.4 — Autoregressive models & exposure bias](04-autoregressive-exposure-bias.md).
