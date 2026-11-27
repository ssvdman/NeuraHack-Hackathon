# Methodology

This document describes the implementation in
[`NeuraHack-Hackathon/notebook.ipynb`](https://github.com/ssvdman/NeuraHack-Hackathon/blob/main/NeuraHack-Hackathon/notebook.ipynb).
It is based on the notebook code and its declarations; it is not a claim of
independent reproduction or competition performance.

## Task

The notebook predicts three outputs for each message:

- A message label from six classes.
- Zero or more technique flags, T1–T6.
- An action category.

It also reports confidence as the maximum calibrated probability for the
predicted message label. The notebook’s output checks validate the prediction
format and identifiers.

## Data used by the notebook

The code expects 86 labelled rows from the competition’s `sample.csv` and
defines 107 team-written synthetic training examples. The competition files
are not included in this repository.

Synthetic examples are used for training, not as validation or calibration
examples. During cross-validation, the notebook excludes synthetic examples
that meet its similarity threshold against a fold’s validation rows. For the
final fitted heads, it uses all 86 labelled rows and all 107 synthetic rows.

The notebook says test messages are used for inference only, not for fitting,
tuning, or calibration. Do not publish competition inputs or prediction
outputs with this documentation.

## Text representations and preprocessing

The notebook uses two representations:

1. **Sentence embeddings:** frozen `sentence-transformers/LaBSE` embeddings,
   with CLS pooling, normalized output, and a maximum sequence length of 256.
   The notebook does not fine-tune LaBSE.
2. **TF-IDF:** word n-grams of sizes 1–2 and character-within-word n-grams
   of sizes 3–5.

The TF-IDF preprocessing applies Unicode NFKC normalization, removes selected
zero-width and look-alike characters, lowercases text, and collapses runs of
repeated characters.

## Classifiers and selection

The notebook uses logistic regression for the message-label and action
classifiers, and separate binary logistic-regression classifiers for the six
technique flags.

It builds near-duplicate groups from TF-IDF cosine similarity, using a
threshold of 0.85. It evaluates settings with `StratifiedGroupKFold`, using
three splits and three seeds (42, 43, and 44). The stratification key combines
the label and action.

In the later selection block, the notebook tests regularization values
`C = 1, 3, 10, 30, 100, 300`. It selects feature settings using grouped
out-of-fold predictions. Label and action predictions can blend embedding
and TF-IDF model probabilities; technique models select their feature
representation separately. The technique decision threshold is 0.5, and
technique flags are cleared when the predicted message label is class 0.

The notebook fits a one-parameter temperature scale to out-of-fold label
probabilities and uses it to calibrate label confidence. This calibration is
based on the labelled development rows; it is not an independent test
estimate.

## Inference and output checks

Inference is chunked, with embedding checkpoints intended to allow a run to
resume after interruption. The notebook checks output structure, prediction
domains, missing values, and identifier consistency/order before writing a
full-run prediction file in its execution environment.

## Reproducibility and limitations

The notebook declares seeds of 42 for the general and logistic-regression
settings, and grouped-split seeds 42, 43, and 44. Its declaration also
identifies a default smoke-run setting of `SMOKE_N=2000`; the full-run setting
is `SMOKE_N=None`.

The repository does not establish exact package versions, the downloaded
LaBSE revision, or a clean-run runtime. Record those only after verifying
them in a clean run.

The labelled sample is small, and some synthetic examples were drafted after
reviewing errors on the real sample. Consequently, cross-validation results
used for model selection may be optimistic and should not be described as
independent test performance. No numerical performance result is included
here because none was verified from the reviewed files.
