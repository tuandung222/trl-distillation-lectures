# 0.1 · Neural Networks & Language Models

## A neural network is a parameterized function

A neural network is just a function \(f_\theta : \mathbb{R}^{d_{\text{in}}} \to \mathbb{R}^{d_{\text{out}}}\)
with parameters \(\theta\) (weights and biases), built by composing **linear maps** with
**nonlinearities**:

$$
f_\theta(x) = W_n \,\sigma\!\big(W_{n-1}\,\sigma(\cdots \sigma(W_1 x + b_1) \cdots) + b_{n-1}\big) + b_n .
$$

We fit \(\theta\) by minimizing a **loss** \(\mathcal{L}(\theta)\) with gradient descent:

$$
\theta \leftarrow \theta - \eta \, \nabla_\theta \mathcal{L}(\theta),
$$

where \(\eta\) is the learning rate and \(\nabla_\theta \mathcal{L}\) is computed by
**backpropagation** (the chain rule applied across layers).

!!! note "Why this matters for distillation"
    Every distillation algorithm is ultimately a choice of loss \(\mathcal{L}(\theta)\). Once
    you can write the loss as a differentiable function of the student's logits, the rest is
    standard gradient descent.

## A language model defines a distribution over text

Tokenization turns text into a sequence of integer **tokens** \(y = (y_1, y_2, \dots, y_L)\),
each \(y_t \in \mathcal{V}\) (the vocabulary, often 30k–150k tokens). A **language model** (LM)
assigns a probability to a sequence given a prompt \(x\). Using the chain rule of probability:

$$
\pi_\theta(y \mid x) \;=\; \prod_{t=1}^{L} \pi_\theta\!\big(y_t \mid y_{<t}, x\big),
\qquad y_{<t} \equiv (y_1, \dots, y_{t-1}).
$$

So an LM is really a family of **next-token distributions**: at each step it reads the prompt
plus everything generated so far, and outputs a probability distribution over the *next* token.

```mermaid
flowchart LR
    P["prompt x"] --> M["LM π_θ"]
    M --> D1["p(y₁ | x)"]
    D1 -->|sample y₁| M2["LM π_θ"]
    M2 --> D2["p(y₂ | x, y₁)"]
    D2 -->|sample y₂| M3["..."]
```

### Transformers, very briefly

Modern LMs are **decoder-only Transformers**. The essential properties we need are:

- **Causal (autoregressive):** the distribution of \(y_t\) depends only on \(y_{<t}\) (and \(x\)),
  never on the future. This is what makes the chain-rule factorization above exact.
- **Shared trunk, per-position outputs:** a single forward pass over a length-\(L\) sequence
  produces logits for *all* \(L\) positions at once. This is crucial for efficiency — both in
  training and in distillation, where we compare student and teacher logits at every position.

We will treat the Transformer itself as a black box that maps `(x, y_{<t})` to a vector of
**logits** \(z_t \in \mathbb{R}^{|\mathcal{V}|}\). Turning logits into probabilities is the
subject of the next chapter.

## Student vs teacher

Throughout the course:

| Symbol | Meaning |
|---|---|
| \(\pi_\theta\) | the **student** — the (usually smaller) model we are training, parameters \(\theta\) |
| \(\pi_T\) or \(p\) | the **teacher** — a (usually larger / better) model we want to imitate |
| \(x\) | a prompt (context) |
| \(y = (y_1,\dots,y_L)\) | a completion (response) |
| \(\mathcal{V}\) | the vocabulary; \(\lvert\mathcal{V}\rvert\) its size |

Distillation = make \(\pi_\theta(\cdot \mid x, y_{<t})\) close to \(\pi_T(\cdot \mid x, y_{<t})\),
in some sense and on some data. The "in some sense" is a **divergence** (Chapter 0.3); the
"on some data" is the **on-policy vs off-policy** choice (Part 1).

!!! tldr "Takeaways"
    - An LM is a product of next-token distributions: \(\pi_\theta(y\mid x)=\prod_t \pi_\theta(y_t\mid y_{<t},x)\).
    - A single forward pass yields logits at every position — cheap to compare against a teacher.
    - Distillation = matching student and teacher next-token distributions.

Next: [0.2 — Logits, softmax & temperature](02-logits-softmax-temperature.md).
