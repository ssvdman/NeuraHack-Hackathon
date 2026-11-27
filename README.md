# NeuraHack 2026 — NLP Message Classification

**Team:** LarpTheory  
**Competition:** [NeuraHack 2026 Preliminary NLP Challenge](https://www.kaggle.com/competitions/nsucec-neurahack-2026-preliminary/)

*Note: Kaggle access may be restricted to registered participants.*

## Overview

This repository contains Team LarpTheory's documentation and final competition notebook for the NeuraHack 2026 Preliminary NLP Challenge. The task classifies Bangladeshi SMS and chat messages into one of six labels, predicts applicable scam-technique flags (T1–T6) and a recommended action, and returns a calibrated confidence for the predicted label.

Detailed implementation notes are in [`docs/methodology.md`](docs/methodology.md). The final notebook is [`NeuraHack-Hackathon/notebook.ipynb`](NeuraHack-Hackathon/notebook.ipynb).

## Results

Results reported by the team from Kaggle; no leaderboard artifact is included in this repository.

| Metric | Result |
|---|---:|
| Public leaderboard score | 0.75297 |
| Private leaderboard score | 0.75267 |
| Final leaderboard rank | 179 |

## Model overview

- Frozen `sentence-transformers/LaBSE` CLS embeddings are combined with word and character n-gram TF-IDF features.
- Balanced logistic-regression heads predict the label, action and six technique flags.
- Label confidence uses one-parameter temperature scaling; grouped out-of-fold values were used for model selection and are not an independent test estimate.

## Technologies

Python, NumPy, pandas, SciPy, scikit-learn, PyTorch, sentence-transformers, Transformers, Hugging Face Hub, tokenizers and safetensors. Exact installed versions are not recorded; see [`docs/methodology.md`](docs/methodology.md) for reproducibility details.
