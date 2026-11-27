# NeuraHack 2026 — NLP Message Classification

**Team:** LarpTheory  
**Competition:** [NeuraHack 2026 Preliminary NLP Challenge](https://www.kaggle.com/competitions/nsucec-neurahack-2026-preliminary/)

*Note: Kaggle access may be restricted to registered participants.*


## Overview

This repository documents Team LarpTheory's submission to the NeuraHack 2026 Preliminary NLP Challenge. The task classifies Bangladeshi SMS and chat messages into one of six labels, predicts applicable scam-technique flags (T1–T6) and a recommended action, and returns a calibrated confidence for the predicted label.

The final competition notebook is [`NeuraHack-Hackathon/notebook.ipynb`](NeuraHack-Hackathon/notebook.ipynb). Full implementation notes are in [`docs/methodology.md`](docs/methodology.md).

## Competition results

Results reported by the team from Kaggle; no leaderboard artifact is included in this repository.

| Metric | Result |
|---|---:|
| Public leaderboard score | 0.75297 |
| Private leaderboard score | 0.75267 |
| Final leaderboard rank | 179 |

## Approach

- Frozen `sentence-transformers/LaBSE` CLS embeddings (normalized, `max_length=256`) are combined with word 1–2 gram and `char_wb` 3–5 gram TF-IDF features.
- Balanced logistic-regression heads predict the label, action and each of the six technique flags. Grouped out-of-fold cross-validation selects `C`, feature source and, for label and action, the embedding/TF-IDF blend; the technique threshold is fixed at 0.5 and techniques are cleared when the predicted label is class 0.
- Label confidence uses one-parameter temperature scaling on out-of-fold predictions for the 86 real validation rows; synthetic rows may appear only in the corresponding training folds.
- Cross-validation values were used for model selection and are not an independent test estimate.

## Training data and disclosures

- 86 real labelled rows come from the competition's `sample.csv`.
- 151 AI-assisted synthetic training examples, generated with the team's approval of the generation and inclusion process: 107 original `w-*` rows plus 44 later `x-*` boundary-case rows. The 22 rewritten Bangla rows are included within the 151.
- Synthetic rows are used for training only, never for validation or calibration. No test labels or pseudo-labels were used.
- The team approved the AI-assisted generation and inclusion process at the process level, not row by row.
- Historical `107`-row wording and approval comments remain in notebook code comments in cells 5, 7 and 9: cell 5 retains an earlier "team to re-approve" comment, while cells 7 and 9 still reference `107`. Executable Step 2 defines 151 synthetic rows (107 `w-*` plus 44 `x-*`), and the team's process-level approval supersedes those historical comments. The notebook was not edited.

Test text was programmatically read only for authorized final embedding and prediction. It was not used for training, pseudo-labelling, validation, model selection, threshold selection or calibration, and it was not printed, sampled or manually inspected.

## Running the final notebook

The notebook is designed for Kaggle and expects the competition files as Kaggle input. Do not add competition data to this repository.

1. Attach `sample.csv`, `sample_submission.csv` and `test.csv` as competition input under `/kaggle/input`.
2. Enable a GPU. Internet access may be needed only if LaBSE is not already in the Hugging Face cache. No install cell is needed.
3. Step 1 executable code sets `os.environ["SMOKE_N"] = "None"`, so the notebook performs the full 500,000-row run. The full run requires CUDA and refuses CPU inference. The declaration markdown still contains older `SMOKE_N=2000` and Step 1–Step 6 wording; executable code is authoritative.
4. Checks A–O validate schema, row count, IDs, domains, technique format, confidence range, nulls and exact ID order. The full run writes `/kaggle/working/submission_v2.csv` and protects Submission #1 from overwrite.
5. Cells 14–15 are Kaggle-only post-run inspection cells. They read the generated file and the competition `sample_submission.csv`, print summaries and check ID consistency. They require a completed full run at those exact paths and do not change prediction logic.

## Repository structure

The public tree contains exactly these six files:

| Path | Purpose |
|---|---|
| `.gitignore` | Excludes environment files, competition inputs, generated predictions, checkpoints and caches. |
| `README.md` | This authoritative root README. |
| `docs/methodology.md` | Authoritative implementation methodology. |
| `NeuraHack-Hackathon/README.md` | Repository-side description of the competition ZIP; not byte-identical to the ZIP's own `README.md`. |
| `NeuraHack-Hackathon/docs/Methodology — NeuraHack Hackathon.md` | Repository-side methodology for the ZIP notebook. |
| `NeuraHack-Hackathon/notebook.ipynb` | Final competition notebook. |

## Competition ZIP vs repository

The four-file ZIP is a separate competition artifact and is not included in this repository. It contains `.env`, `notebook.ipynb`, `README.md` and `submission.csv`.

The notebook writes `/kaggle/working/submission_v2.csv`. The ZIP contains a separate `submission.csv` upload file. The repository does not include the Kaggle output artifact, so byte-level lineage between these files cannot be verified from the available files.

## AI-assisted development

- **OpenCode** — primary coding agent for inspection, planning, implementation, notebook development, testing and packaging.
- **ChatGPT** — independent explanation, review, risk identification and prompt preparation.
- **OmniRoute** — model-routing infrastructure used in the earlier mock/development workflow, not necessarily in the final pipeline.
- **Big Pickle** — AI model used in the earlier mock/development workflow, not necessarily in the final pipeline.
- **Team** — approval authority for project decisions and for the AI-assisted synthetic-data generation process. The team reviewed and tested the implementation.

AI assistants were development aids, not autonomous decision-makers. The final inference pipeline makes no hosted LLM/API calls and requires no API keys.

## Limitations and reproducibility

- Only 86 real labelled rows are available; some action classes are rare.
- Several synthetic rows were written after reviewing errors on the real sample, so model-selection estimates are optimistic.
- Exact package versions, the LaBSE revision, total runtime and selected tuning values are unrecorded. Notebook metadata reports Python 3.13.16, but that does not establish the clean Kaggle-run version.
- The notebook declares Apache-2.0 and BSD-style licences for relevant resources. These are declared licences, not independently verified clean-run versions.
- Do not publish competition inputs, test messages, generated predictions, credentials or environment-file contents.
