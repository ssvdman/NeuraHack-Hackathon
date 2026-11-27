# NeuraHack 2026 – NLP Message Classification

**Team:** LarpTheory  
**Competition:** [NeuraHack 2026 Preliminary NLP Challenge](https://www.kaggle.com/competitions/nsucec-neurahack-2026-preliminary/)

This project classifies Bangladeshi SMS and chat messages. The final notebook predicts a message category, applicable scam-technique flags, a recommended action category, and a confidence score.

## Competition results

| Metric | Result |
|---|---:|
| Public leaderboard score | 0.75297 |
| Private leaderboard score | 0.75267 |
| Final leaderboard rank | 179 |

View the [Kaggle competition](https://www.kaggle.com/competitions/nsucec-neurahack-2026-preliminary/) and [Kaggle submissions](https://www.kaggle.com/competitions/nsucec-neurahack-2026-preliminary/submissions).

## Project files

| Path | Description |
|---|---|
| [`NeuraHack-Hackathon/notebook.ipynb`](https://github.com/ssvdman/NeuraHack-Hackathon/blob/main/NeuraHack-Hackathon/notebook.ipynb) | Final competition notebook, including training, validation, inference, and output checks. |
| [`docs/methodology.md`](https://github.com/ssvdman/NeuraHack-Hackathon/blob/main/docs/methodology.md) | Detailed explanation of the implemented ML methodology. |
| [`NeuraHack-Hackathon/README.md`](https://github.com/ssvdman/NeuraHack-Hackathon/blob/main/NeuraHack-Hackathon/README.md) | Existing competition README, preserved as-is. |
| [`NeuraHack-Hackathon/docs/Methodology — NeuraHack Hackathon.md`](https://github.com/ssvdman/NeuraHack-Hackathon/blob/main/NeuraHack-Hackathon/docs/Methodology%20%E2%80%94%20NeuraHack%20Hackathon.md) | Existing competition methodology document, preserved as-is. |

## Problem

The competition task is to classify Bangladeshi SMS and chat messages. The notebook handles three prediction components: one of six message labels, technique flags T1–T6, and an action category. It also produces a confidence value for the predicted message label.

## Method at a glance

The final notebook combines frozen LaBSE sentence embeddings with word- and character-level TF-IDF features. It trains logistic-regression classifiers for the message label, action, and individual technique flags. Settings are selected using grouped cross-validation on the labelled rows. The notebook also applies temperature scaling to the label probabilities and processes inference in chunks.

See [`docs/methodology.md`](https://github.com/ssvdman/NeuraHack-Hackathon/blob/main/docs/methodology.md) for implementation details and limitations.

## Technologies

The notebook names Python, NumPy, pandas, SciPy, scikit-learn, PyTorch, sentence-transformers, Transformers, Hugging Face Hub, tokenizers, and safetensors. It uses the pretrained `sentence-transformers/LaBSE` model.

The repository does not include a dependency lockfile or verified package-version list. The notebook metadata reports Python 3.13.16, but that does not establish the version used for a clean competition run.

## Run the notebook

The notebook was designed for Kaggle and expects competition input files that are not included in this repository.

1. Make sure you are permitted to access the competition data, and accept any applicable competition rules.
2. Open [`NeuraHack-Hackathon/notebook.ipynb`](https://github.com/ssvdman/NeuraHack-Hackathon/blob/main/NeuraHack-Hackathon/notebook.ipynb) in a Kaggle Notebook and attach the competition input files there. Do not add private competition data to this repository.
3. The notebook loads LaBSE from Hugging Face. Kaggle internet access may be needed if the model is not already available in the environment.
4. Run the notebook cells in order. The notebook’s declaration says `SMOKE_N=2000` is the default smoke-run setting; it does not perform the full submission run.
5. The notebook documents `SMOKE_N=None` as the full-run setting. Only use it if the team is authorized to run full competition inference. Review the notebook’s output checks before relying on any generated file.

Running the notebook may create temporary checkpoints and a prediction CSV in the Kaggle environment. Keep competition inputs, checkpoints, and generated predictions out of this public repository.

## Validation

- Near-duplicates are grouped using TF-IDF cosine similarity with a threshold of 0.85.
- The notebook uses `StratifiedGroupKFold` with three splits and seeds 42, 43, and 44.
- Synthetic rows that are too similar to a fold’s validation rows are excluded from that fold’s training.
- The notebook’s cross-validation results are used during model selection and should not be presented as an independent test estimate.

## Seeds

`SEED = 42`, logistic-regression `random_state = 42`, and grouped split seeds 42, 43, and 44.

## Licence review

The existing competition README states licence information for some resources and dependencies. Those claims should be reviewed against the exact installed package versions and official licence metadata before publication. No licence claim in this README is presented as independently verified for a particular clean Kaggle environment.

## Limitations

- The notebook uses 86 labelled competition rows, so validation estimates may be unstable.
- Synthetic examples are used for training. Some were written after reviewing errors on the labelled sample, which can make model-selection results optimistic.
- The notebook’s grouped cross-validation results are used during selection and should not be presented as independent test performance.
- Exact environment versions, the downloaded LaBSE revision, and a clean-run runtime are not established by the reviewed repository files.

## AI-Assisted Development

AI-assisted development tools were used during the project to support code generation, debugging, technical exploration, and documentation.

- **OpenCode:** AI coding agent used during development.
- **OmniRoute:** Model routing infrastructure.
- **Big Pickle:** AI model used to assist with development tasks.

The team reviewed and tested the resulting implementation.

## Publication and data note

Do not publish competition input files, test messages, generated predictions, credentials, or environment-file contents. Review the notebook and synthetic training examples for team approval and competition-rule compliance before making or continuing a public release.
