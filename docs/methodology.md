# Methodology — NeuraHack 2026

This is the authoritative implementation methodology for [`NeuraHack-Hackathon/notebook.ipynb`](../NeuraHack-Hackathon/notebook.ipynb). It is based on the executable notebook code. Results reported by the team from Kaggle; no leaderboard artifact is included in this repository. Team-reported values: public 0.75297, private 0.75267, final rank 179. These values are not independently verified by repository files.

## 1. Task

The notebook predicts four values per message:

- A message label from six classes.
- Zero or more scam-technique flags, T1–T6, or `NONE`.
- An action category from six classes.
- Confidence as the maximum calibrated probability of the predicted label.

## 2. Data used

The notebook uses 86 real labelled rows from the competition's `sample.csv` and 151 AI-assisted synthetic training examples, generated with the team's approval of the generation and inclusion process. The 151 rows consist of 107 original `w-*` rows plus 44 later `x-*` boundary-case rows. The 22 rewritten Bangla rows are included within the 151; their text was rewritten in real Bangla with the same label, techniques, action and group.

The synthetic text was drafted with AI assistance. The team approved the AI-assisted generation and inclusion process before use, at process level rather than row by row. Synthetic rows are used for training only and never for validation or calibration. No test labels or pseudo-labels were used.

Historical `107`-row wording and approval comments remain in notebook code comments in cells 5, 7 and 9: cell 5 retains an earlier "team to re-approve" comment, while cells 7 and 9 still reference `107`. Executable Step 2 defines 151 synthetic rows (107 `w-*` plus 44 `x-*`), and the team's process-level approval supersedes those historical comments. The notebook was not edited.

Test text was programmatically read only for authorized final embedding and prediction. It was not used for training, pseudo-labelling, validation, model selection, threshold selection or calibration, and it was not printed, sampled or manually inspected.

## 3. Text representations

Two representations are used:

1. Frozen `sentence-transformers/LaBSE` embeddings with CLS pooling, normalized output and `max_length=256`. LaBSE is not fine-tuned.
2. TF-IDF with word 1–2 grams and `char_wb` 3–5 grams, `sublinear_tf=True`, `min_df=2`, preceded by Unicode NFKC normalization, zero-width and look-alike character removal, lowercasing and repeated-letter collapse.

## 4. Classifiers and selection

The notebook uses balanced logistic regression for label, action and six separate binary technique classifiers. Grouped near-duplicate folds are built from TF-IDF cosine similarity at threshold 0.85 using `StratifiedGroupKFold` with three splits and seeds 42, 43 and 44. The stratification key combines label and action.

The Stage 6 selection block tests `C = 1, 3, 10, 30, 100, 300`. It selects embedding or TF-IDF features per head, and selects label/action blend weights over `W_GRID = 0.0, 0.25, 0.5, 0.75, 1.0`. Technique threshold is fixed at 0.5, and techniques are cleared when the predicted label is class 0.

Final production heads are fitted on all 86 real rows plus all 151 synthetic rows. The one-parameter temperature scale is fitted using augmented out-of-fold predictions for the 86 real validation rows, while synthetic rows may appear only in the corresponding training folds. It is not calibrated on synthetic validation rows. All cross-validation values are model-selection estimates, not independent test performance.

## 5. Inference and checks

Inference runs in 20,000-row chunks with float16 embedding checkpoints and config/hash guards for resume. Checks A–O validate schema, row count, IDs, label/action domains, technique format, confidence range, nulls, reference counts/sets and exact ID order.

Step 1 executable code sets `SMOKE_N=None`, so the packaged notebook performs the full 500,000-row run. The full run requires CUDA and refuses CPU inference. The declaration markdown's `SMOKE_N=2000` and Step 1–Step 6 wording is stale; executable code is authoritative.

Cells 14–15 are Kaggle-only post-run inspection cells. They read hardcoded `/kaggle/working/submission_v2.csv` and competition `sample_submission.csv` paths, print summaries, a prediction preview and ID checks. They require a completed full run and do not work in smoke mode or outside Kaggle.

## 6. Reproducibility record

The notebook contains no saved outputs. Exact installed package versions, the exact LaBSE revision, total runtime and selected tuning values (`C_LABEL_E`, `C_LABEL_T`, `W_LABEL`, `C_ACTION_E`, `C_ACTION_T`, `W_ACTION`, `TECH_CFG`, final `TEMPERATURE`) are unrecorded. Notebook metadata reports Python 3.13.16, but that is not evidence of the clean Kaggle-run version. Declared licences include Apache-2.0 for LaBSE and Hugging Face components and BSD-style licences for core numerical/scientific packages; exact clean-run versions were not recorded.

The final inference pipeline makes no hosted LLM/API calls and requires no API keys.

## 7. AI-assisted development and limitations

- **OpenCode** — primary coding agent for inspection, planning, implementation, notebook development, testing and packaging.
- **ChatGPT** — independent explanation, review, risk identification and prompt preparation.
- **OmniRoute** and **Big Pickle** — earlier mock/development workflow tooling, not necessarily the final pipeline.
- **Team** — approval authority for project decisions and the AI-assisted synthetic-data generation process.

Limitations: only 86 real labelled rows, rare action classes, optimistic model-selection estimates, synthetic rows drafted after error analysis, and unrecorded clean-run environment details. No competition input files, test text, generated predictions or credentials are published in this repository documentation.
