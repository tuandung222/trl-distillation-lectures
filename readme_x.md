# On-Policy Knowledge Distillation in TRL — Lecture Series

> A detailed, math-first lecture series that analyzes every **on-policy knowledge
> distillation (KD)** algorithm supported by [Hugging Face TRL](https://github.com/huggingface/trl),
> starting from the deep-learning foundations you need to understand them.

The rendered site is published with **MkDocs Material** on **GitHub Pages**:

**➡ https://tuandung222.github.io/trl-distillation-lectures/**

> [!NOTE]
> `README.md` is intentionally left empty. The project description lives here in
> `readme_x.md` so the GitHub repo landing page stays blank.

## Curriculum

- **Part 0 — Deep Learning Foundations**: neural nets & language models, logits /
  softmax / temperature, cross-entropy, KL (forward/reverse) and JSD,
  autoregressive models & exposure bias, MLE / SFT, RL & policy gradient / GRPO,
  classic knowledge distillation.
- **Part 1 — On-Policy Distillation Theory**: off-policy vs on-policy KD, the
  train/inference distribution mismatch, Generalized KD and the generalized JSD.
- **Part 2 — The Algorithms (in detail)**: GKD, Distillation, GOLD, MiniLLM,
  SDFT, SDPO, SSD.
- **Part 3 — Practice**: comparison & how to choose, runnable code examples,
  references.

## Build locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdocs serve            # live preview at http://127.0.0.1:8000
mkdocs build --strict   # build static site into ./site
```

## Deployment

Pushing to `main` triggers `.github/workflows/deploy.yml`, which builds the site
and deploys it to GitHub Pages (Pages source = GitHub Actions).

## License & attribution

Educational material. All algorithm details are derived from the TRL
documentation and source code, and from the original research papers (linked in
[Part 3 · References](https://tuandung222.github.io/trl-distillation-lectures/practice/03-references/)).
