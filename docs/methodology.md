# Methodology — NeuraHack 2026

This is the single detailed technical document for [`NeuraHack-Hackathon/notebook.ipynb`](../NeuraHack-Hackathon/notebook.ipynb). It consolidates the former repository-side ZIP README and methodology into this file and the root [`README.md`](../README.md). It is based on the executable notebook code, not an independent reproduction or verified competition performance.

Results reported by the team from Kaggle; no leaderboard artifact is included in this repository. Team-reported values: public 0.75297, private 0.75267, final rank 179. These values are not independently verified by files in the repository or the competition ZIP.

## 1. Task

The pipeline predicts four values for each Bangladeshi SMS or chat message:

- A message label from six classes.
- Zero or more scam-technique flags, T1–T6, or `NONE`.
- A recommended action from six classes.
- Confidence as the maximum calibrated probability of the predicted label.

## 2. Dataset composition and synthetic data

The notebook uses 86 real labelled rows from the competition's `sample.csv` and 151 AI-assisted synthetic training examples, generated with the team's approval of the generation and inclusion process. The 151 examples consist of 107 original `w-*` rows plus 44 later `x-*` boundary-case rows. The 22 rewritten Bangla rows are included within the 151; their text was rewritten in real Bangla with the same label, techniques, action and group.

The synthetic text was drafted with AI assistance. The team approved the generation and inclusion process before use at the process level, not by individual row-by-row approval. Synthetic rows are used for training only and never for validation or calibration. No test labels or pseudo-labels were used.

Historical `107`-row wording and approval comments remain in notebook code comments in cells 5, 7 and 9: cell 5 retains an earlier "team to re-approve" comment, while cells 7 and 9 still reference `107`. Executable Step 2 defines 151 synthetic rows (107 `w-*` plus 44 `x-*`), and the team's process-level approval supersedes those historical comments. The notebook was not edited.

### Test-data handling

Test text was programmatically read only for authorized final embedding and prediction. It was not used for training, pseudo-labelling, validation, model selection, threshold selection or calibration, and it was not printed, sampled or manually inspected.

## 3. Preprocessing and feature engineering

Two text representations are used:

1. Frozen `sentence-transformers/LaBSE` embeddings with CLS pooling, normalized output and `max_length=256`. LaBSE is not fine-tuned. Inference uses FP16 on GPU.
2. TF-IDF with word 1–2 grams and `char_wb` 3–5 grams, `sublinear_tf=True` and `min_df=2`, preceded by Unicode NFKC normalization, zero-width and look-alike character removal, lowercasing and repeated-letter collapse.

## 4. Models, blending and calibration

The notebook uses balanced logistic regression for the label, action and six separate binary technique classifiers. Final production heads are fitted on all 86 real rows plus all 151 synthetic rows.

Technique decision thresholds are fixed at 0.5, and technique flags are cleared when the predicted label is class 0. The reported confidence is the top label probability after one-parameter temperature scaling. The temperature scale is fitted using augmented out-of-fold predictions for the 86 real validation rows, while synthetic rows may appear only in the corresponding training folds. It is not calibrated on synthetic validation rows.

## 5. Validation and model selection

Near-duplicate groups are built from TF-IDF cosine similarity at threshold 0.85. The notebook uses `StratifiedGroupKFold` with three splits and seeds 42, 43 and 44, with a stratification key combining label and action. Synthetic rows too similar to a fold's validation rows are excluded from that fold's training.

The Stage 6 selection block tests `C = 1, 3, 10, 30, 100, 300`. It selects embedding or TF-IDF features per head and selects label/action blend weights over `W_GRID = 0.0, 0.25, 0.5, 0.75, 1.0`. Technique models select their feature representation separately. `SEED=42`, logistic-regression `random_state=42` and technique threshold 0.5 are used. All cross-validation values were used for model selection and are not an independent test estimate.

## 6. Inference, output checks and run settings

The notebook is designed for Kaggle. Attach `sample.csv`, `sample_submission.csv` and `test.csv` as competition input; the notebook locates them under `/kaggle/input`. Enable a GPU. Internet access may be needed only if LaBSE is not already in the Hugging Face cache. No install cell is needed.

Step 1 executable code sets `SMOKE_N=None`, so the packaged notebook performs the full 500,000-row run. The full run requires CUDA and refuses CPU inference. The declaration markdown's `SMOKE_N=2000` and Step 1–Step 6 wording is stale; executable code is authoritative.

Inference runs in 20,000-row chunks with float16 embedding checkpoints and config/hash guards for resume. Checks A–O validate schema, row count, IDs, label/action domains, technique format, confidence range, nulls, reference counts/sets and exact ID order. The full run writes `/kaggle/working/submission_v2.csv` and protects Submission #1 from overwrite.

Cells 14–15 are Kaggle-only post-run inspection cells. They read hardcoded `/kaggle/working/submission_v2.csv` and `/kaggle/input/competitions/nsucec-neurahack-2026-preliminary/sample_submission.csv` paths, print summaries, a prediction preview and ID checks. They require a completed full run at those exact paths, do not work in smoke mode or outside Kaggle, and do not change prediction logic.

## 7. Competition ZIP vs repository

The four-file competition ZIP is a separate artifact and is not included in this repository. It contains `.env`, `notebook.ipynb`, `README.md` and `submission.csv`; it does not include methodology documentation. The former repository-side ZIP description was headed `ScamShield BD — competition ZIP`. The `.env` file is empty, and the final inference pipeline requires no API keys. The ZIP's README is a separate packaged artifact, not byte-identical to this repository's root README or to the former repository-side ZIP description.

The consolidated repository contains only `.gitignore`, `README.md`, `docs/methodology.md` and `NeuraHack-Hackathon/notebook.ipynb`; the notebook remains at its existing path. `.gitignore` excludes environment files, competition inputs, generated predictions, checkpoints and caches. Competition inputs, test messages, generated submissions, credentials and environment-file contents are intentionally not included.

The ZIP's `notebook.ipynb` contains the full pipeline: configuration, training data, tuning, final heads, inference and output checks. The packaged `submission.csv` is a separate 500,000-row upload file with columns `id,label,techniques,action,confidence`.

The notebook writes /kaggle/working/submission_v2.csv. The ZIP contains a separate submission.csv upload file. The repository does not include the Kaggle output artifact, so byte-level lineage between these files cannot be verified from the available files.

## 8. Reproducibility and limitations

The notebook contains no saved outputs. It names Python, NumPy, pandas, SciPy, scikit-learn, PyTorch, sentence-transformers, Transformers, Hugging Face Hub, tokenizers and safetensors. Exact installed package versions, the exact LaBSE revision, total runtime and selected tuning values (`C_LABEL_E`, `C_LABEL_T`, `W_LABEL`, `C_ACTION_E`, `C_ACTION_T`, `W_ACTION`, `TECH_CFG`, final `TEMPERATURE`) are unrecorded. Notebook metadata reports Python 3.13.16, but that is not evidence of the clean Kaggle-run version. Declared licences include Apache-2.0 for LaBSE and Hugging Face components (sentence-transformers, transformers, huggingface-hub, tokenizers and safetensors) and BSD-style licences for core numerical/scientific packages (NumPy, pandas, SciPy and scikit-learn); exact clean-run versions were not recorded.

Limitations include only 86 real labelled rows, rare action classes, optimistic model-selection estimates, and synthetic rows drafted after error analysis. No competition input files, test text, generated predictions, credentials or environment-file contents are published in this repository documentation.

The final inference pipeline makes no hosted LLM/API calls and requires no API keys.

## 9. AI-assisted development

- **OpenCode** — primary coding agent for inspection, planning, implementation, notebook development, testing and packaging.
- **ChatGPT** — independent explanation, review, risk identification and prompt preparation.
- **OmniRoute** — model-routing infrastructure used in the earlier mock/development workflow, not necessarily in the final pipeline.
- **Big Pickle** — AI model used in the earlier mock/development workflow, not necessarily in the final pipeline.
- **Team** — approval authority for project decisions and for the AI-assisted synthetic-data generation process. The team reviewed and tested the implementation.

AI assistants were development aids, not autonomous decision-makers.

## 10. Repository links

- Root landing page: [`README.md`](../README.md)
- Final notebook: [`NeuraHack-Hackathon/notebook.ipynb`](../NeuraHack-Hackathon/notebook.ipynb)
