# ScamShield BD: final inference notebook

Classifies Bangladeshi SMS and chat messages into six message types, predicts the scam techniques used (T1–T6) and the recommended action, and reports a confidence for each message.

## Files

| File | Purpose |
|---|---|
| `notebook_fixed.ipynb` | The full pipeline: config, training data, tuning, final heads, inference, output checks |
| `submission_v2.csv` | Written to `/kaggle/working/` by the notebook (columns: `id, label, techniques, action, confidence`) |
| `README.md` | This file |

## How to run (Kaggle)

1. Add the competition data (`sample.csv`, `sample_submission.csv`, `test.csv`) as input. The notebook finds it under `/kaggle/input` automatically.
2. Turn on a GPU and internet (internet is needed once to download LaBSE from the Hugging Face Hub).
3. Run all cells in order. No installs are needed.
4. `SMOKE_N` is set to `None` in Step 1, so the notebook does the full 500,000-row run. Expect roughly 9 to 10 minutes on a GPU.
5. The notebook checks the output (checks A–O, including exact ID order) and writes `submission_v2.csv`.

## Method

- **Embeddings:** frozen `sentence-transformers/LaBSE` (CLS pooling, normalized, max length 256, FP16 on GPU). No fine-tuning.
- **Text features:** word (1–2 grams) plus character (3–5 grams) TF-IDF, after a normalization step (Unicode NFKC, zero-width and look-alike character removal, repeated-letter collapse).
- **Heads:** logistic regression for label, action and each of the six technique flags.
  - For each head, the regularization strength `C` (grid 1 to 300), the feature set (LaBSE or TF-IDF) and, for label and action, the LaBSE/TF-IDF blend weight are chosen by grouped cross-validation (the Stage 6 block in Step 2).
  - Technique threshold is fixed at 0.5. Techniques are cleared when the predicted label is 0.
- **Confidence:** the top label probability after one-parameter temperature scaling, fitted on out-of-fold label probabilities from the 86 real rows only.
- **Chunking:** inference runs in 20,000-row chunks with float16 embedding checkpoints, so an interrupted run can resume.

## Training data

- 86 real labelled rows from `sample.csv`.
- 151 team-written synthetic rows (AI-assisted drafting). They are used for training only, never for validation or calibration.
  - 22 of the original rows had their Bangla text corrupted to `?`. It was rewritten in real Bangla with the same labels.
  - 44 rows (ids starting `x-`) were added for legit, promo and scam boundary cases.
  - **These 66 rows need team approval before submission.**
- No external datasets, no hosted LLM or API, no noise augmentation, no pseudo-labeling. Test text is embedded and predicted only. It is never printed, inspected, or used for fitting, tuning or calibration.

## Validation

- Grouped CV: near-duplicates (TF-IDF cosine ≥ 0.85) are kept in the same fold, using `StratifiedGroupKFold` with 3 splits and seeds 42, 43 and 44.
- Synthetic rows that are too similar to a fold's validation rows are excluded from that fold's training.
- Scores printed by the notebook come from 86 rows and were also used to choose settings, so they are optimistic. They are not an independent test estimate.

## Seeds

`SEED = 42`, logistic regression `random_state = 42`, grouped split seeds 42/43/44.

## Resources and licences

| Resource | Licence |
|---|---|
| `sentence-transformers/LaBSE` (Hugging Face) | Apache-2.0 |
| sentence-transformers, transformers, huggingface-hub, tokenizers, safetensors, PyTorch | Apache-2.0 (PyTorch also bundles third-party licences) |
| NumPy, pandas, SciPy, scikit-learn | BSD-3-Clause |

## To fill in from your clean Kaggle run

- Python, NumPy, pandas, SciPy, scikit-learn, PyTorch, transformers and sentence-transformers versions (printed in Step 1)
- LaBSE revision (printed in Step 2)
- Total runtime

## Known limitations

- Only 86 real labelled rows, so scores vary a lot between runs and splits.
- The action label for some classes (for example class 5) is rare and easy to get wrong.
- Several synthetic rows were written after reviewing errors on the real sample, so cross-validation on the real rows is optimistic.
