# Methodology — competition ZIP

This is a repository-side methodology for [`../notebook.ipynb`](../notebook.ipynb) as packaged in the four-file competition ZIP. The ZIP itself contains `.env`, `notebook.ipynb`, `README.md` and `submission.csv`; it does not include this methodology document. Root repository documentation is authoritative.

Results reported by the team from Kaggle; no leaderboard artifact is included in this repository. Team-reported values: public 0.75297, private 0.75267, final rank 179. These values are not independently verified by repository or ZIP files.

## 1. Task

The pipeline predicts a six-class message label, T1–T6 technique flags or `NONE`, a six-class action and calibrated label confidence for each Bangladeshi SMS or chat message.

## 2. Data and approval

The notebook uses 86 real labelled rows from `sample.csv` and 151 AI-assisted synthetic training examples, generated with the team's approval of the generation and inclusion process: 107 original `w-*` rows plus 44 later `x-*` boundary-case rows. The 22 rewritten Bangla rows are included within the 151; their text was rewritten with the same label, techniques, action and group.

Synthetic text was drafted with AI assistance. The team approved the generation and inclusion process before use, at process level rather than row by row. Synthetic rows are training-only, never validation or calibration. No test labels or pseudo-labels were used.

Historical `107`-row wording and approval comments remain in notebook code comments in cells 5, 7 and 9: cell 5 retains an earlier "team to re-approve" comment, while cells 7 and 9 still reference `107`. Executable Step 2 defines 151 synthetic rows (107 `w-*` plus 44 `x-*`), and the team's process-level approval supersedes those historical comments. The notebook was not edited.

Test text was programmatically read only for authorized final embedding and prediction. It was not used for training, pseudo-labelling, validation, model selection, threshold selection or calibration, and it was not printed, sampled or manually inspected.

## 3. Text and model

Frozen `sentence-transformers/LaBSE` provides normalized CLS embeddings with `max_length=256`. TF-IDF uses word 1–2 grams and `char_wb` 3–5 grams after Unicode NFKC, zero-width/look-alike removal, lowercasing and repeated-letter collapse.

Balanced logistic regression is used for label, action and each of six technique flags. Grouped CV uses TF-IDF cosine threshold 0.85 and `StratifiedGroupKFold` with three splits and seeds 42/43/44. The Stage 6 block selects `C` over `1, 3, 10, 30, 100, 300`, feature source and label/action blend weights; technique threshold remains 0.5 and techniques are cleared when label is 0.

Final heads use all 86 real plus 151 synthetic rows. The one-parameter temperature scale is fitted using augmented out-of-fold predictions for the 86 real validation rows, while synthetic rows may appear only in the corresponding training folds. It is not calibrated on synthetic validation rows. These are model-selection estimates, not independent test performance.

## 4. Inference

Inference runs in 20,000-row chunks with float16 checkpoints. Checks A–O validate schema, row count, IDs, domains, technique format, confidence, nulls and exact order.

Step 1 executable code sets `SMOKE_N=None`, so the packaged notebook performs the full 500,000-row run. Full inference requires CUDA; CPU full inference is refused. The declaration markdown's `SMOKE_N=2000` and Step 1–Step 6 wording is stale; executable code is authoritative.

Cells 14–15 are Kaggle-only post-run inspection cells. They read hardcoded Kaggle paths, print summaries, a prediction preview and ID checks; they require a completed full run and do not change predictions.

## 5. AI-assisted development

- **OpenCode** — primary coding agent for inspection, planning, implementation, notebook development, testing and packaging.
- **ChatGPT** — independent explanation, review, risk identification and prompt preparation.
- **OmniRoute** and **Big Pickle** — earlier mock/development workflow tooling, not necessarily in the final pipeline.
- **Team** — approval authority for project decisions and the AI-assisted synthetic-data generation process.

The final inference pipeline makes no hosted LLM/API calls and requires no API keys.

## 6. Reproducibility and limitations

The notebook has no saved outputs. Exact environment versions, LaBSE revision, total runtime and selected tuning values (`C_LABEL_E`, `C_LABEL_T`, `W_LABEL`, `C_ACTION_E`, `C_ACTION_T`, `W_ACTION`, `TECH_CFG`, final `TEMPERATURE`) are unrecorded. Declared licences include Apache-2.0 for LaBSE and Hugging Face components and BSD-style licences for core numerical/scientific packages; exact clean-run versions were not recorded.

Limitations: 86 real labelled rows, rare action classes, optimistic selection estimates and synthetic rows written after error analysis. No competition input files, test text, generated predictions or credentials are published in this repository documentation.
