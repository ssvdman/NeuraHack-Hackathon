# ScamShield BD — competition ZIP

This is the repository-side description of the four-file competition ZIP, not the `README.md` stored inside the ZIP. The ZIP contains its own separate `README.md`, and the two are not byte-identical. For authoritative repository documentation, see the root `README.md`.

Results reported by the team from Kaggle; no leaderboard artifact is included in this repository. Team-reported values: public score 0.75297, private score 0.75267, final rank 179. These values are not independently verified by files in the ZIP or repository.

## ZIP files

| File | Purpose |
|---|---|
| `notebook.ipynb` | Full pipeline: configuration, training data, tuning, final heads, inference and output checks. |
| `README.md` | Separate README artifact packaged in the ZIP; not byte-identical to this repository-side description. |
| `submission.csv` | Separate packaged 500,000-row upload file with columns `id,label,techniques,action,confidence`. |
| `.env` | Empty; no API keys or hosted LLM/API are required. |

The notebook writes `/kaggle/working/submission_v2.csv`. The ZIP contains a separate `submission.csv` upload file. The repository does not include the Kaggle output artifact, so byte-level lineage between these files cannot be verified from the available files.

## How to run on Kaggle

1. Attach `sample.csv`, `sample_submission.csv` and `test.csv` as competition input. The notebook locates them under `/kaggle/input`.
2. Enable a GPU. Internet access may be needed only if LaBSE is not already available in the Hugging Face cache. No install cell is needed.
3. Step 1 executable code sets `os.environ["SMOKE_N"] = "None"`, so the notebook performs the full 500,000-row run. The full run requires CUDA; CPU full inference is refused. The declaration markdown's older `SMOKE_N=2000` and Step 1–Step 6 wording is stale; executable code is authoritative.
4. Checks A–O validate the output and the full run writes `/kaggle/working/submission_v2.csv`, protecting Submission #1 from overwrite.
5. Cells 14–15 are Kaggle-only post-run inspection cells. They read `/kaggle/working/submission_v2.csv` and `/kaggle/input/competitions/nsucec-neurahack-2026-preliminary/sample_submission.csv`, print summaries, a prediction preview and ID checks. They require a completed full run, do not work in smoke mode or outside Kaggle, and do not change prediction logic.

## Method

- Frozen `sentence-transformers/LaBSE` CLS embeddings, normalized, `max_length=256`, FP16 on GPU.
- Word 1–2 gram and `char_wb` 3–5 gram TF-IDF, after Unicode NFKC, zero-width/look-alike removal, lowercasing and repeated-letter collapse.
- Logistic-regression heads for label, action and six technique flags. Stage 6 grouped CV selects `C`, feature source and label/action blend weights. Technique threshold is 0.5 and techniques are cleared when label is 0.
- Confidence is the top label probability after one-parameter temperature scaling on augmented out-of-fold predictions for the 86 real validation rows; synthetic rows may appear only in the corresponding training folds.
- Inference uses 20,000-row chunks with float16 embedding checkpoints for resume.
- Grouped-CV values were used for model selection and are not independent test estimates.

## Training data and disclosures

- 86 real labelled rows come from `sample.csv`.
- 151 AI-assisted synthetic training examples, generated with the team's approval of the generation and inclusion process: 107 original `w-*` rows plus 44 later `x-*` boundary-case rows. The 22 rewritten Bangla rows are included within the 151.
- Synthetic rows are used for training only, never for validation or calibration. No test labels or pseudo-labels were used.
- The team approved the AI-assisted generation and inclusion process before use, at process level, not row by row.
- Historical `107`-row wording and approval comments remain in notebook code comments in cells 5, 7 and 9: cell 5 retains an earlier "team to re-approve" comment, while cells 7 and 9 still reference `107`. Executable Step 2 defines 151 synthetic rows, and the team's process-level approval supersedes those historical comments. The notebook was not edited.

Test text was programmatically read only for authorized final embedding and prediction. It was not used for training, pseudo-labelling, validation, model selection, threshold selection or calibration, and it was not printed, sampled or manually inspected.

## Validation and seeds

Grouped CV uses TF-IDF cosine threshold 0.85 and `StratifiedGroupKFold` with three splits and seeds 42/43/44. Synthetic rows too similar to a fold's validation rows are excluded from that fold's training. `SEED=42`, logistic-regression `random_state=42`, technique threshold 0.5.

## AI attribution

- **OpenCode** — primary coding agent for inspection, planning, implementation, notebook development, testing and packaging.
- **ChatGPT** — independent explanation, review, risk identification and prompt preparation.
- **OmniRoute** and **Big Pickle** — earlier mock/development workflow tooling, not necessarily in the final pipeline.
- **Team** — approval authority for project decisions and the AI-assisted synthetic-data generation process.

The final inference pipeline makes no hosted LLM/API calls and requires no API keys.

## Reproducibility and licences

The notebook has no saved outputs. Exact environment versions, the LaBSE revision, total runtime and selected tuning values are unrecorded. Declared resources include LaBSE and Hugging Face/sentence-transformers components under Apache-2.0 and NumPy/pandas/SciPy/scikit-learn under BSD-style licences; exact clean-run versions were not recorded. Do not publish competition inputs, test text, predictions or credentials.
