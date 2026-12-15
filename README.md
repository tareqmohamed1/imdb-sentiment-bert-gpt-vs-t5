# IMDb Sentiment Analysis: BERT + GPT vs T5

A Soft Computing practical project comparing the three Transformer
architectures on the same task and the same data:

- **BERT + GPT-2 together** — an encoder-only model and a decoder-only
  model, each fine-tuned separately, then combined by soft voting
  (averaging their class probabilities).
- **T5 alone** — one integrated encoder-decoder model, used
  text-to-text.

The task is IMDb movie-review sentiment classification
(positive / negative). All three are pretrained checkpoints fine-tuned
on exactly the same samples — no model was built from scratch and none
was already fine-tuned on IMDb.

## Architectures

| Model | Architecture | Attention | Pretraining idea | Used here as |
|---|---|---|---|---|
| BERT (`google-bert/bert-base-uncased`) | Encoder-only | Bidirectional | Masked language modelling | Classification head on `[CLS]` |
| GPT-2 (`openai-community/gpt2`) | Decoder-only | Causal (left-to-right) | Next-token prediction | Classification head on last token |
| T5 (`google-t5/t5-small`) | Encoder-decoder | Bidirectional encoder + causal decoder with cross-attention | Span corruption, text-to-text | Generates `positive` / `negative` |

BERT + GPT is not a true encoder-decoder: there is no cross-attention
between them, their decisions are only combined at the probability
level. That is exactly what is compared against T5's integrated
encoder-decoder.

## Data

- Source: [`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb)
  on Hugging Face (Stanford IMDb Large Movie Review Dataset,
  25,000 train / 25,000 test reviews). The notebook downloads it at
  runtime with `load_dataset`; there is no local data file.
- Balanced sample with a fixed seed: **4,000 train**
  (2,000 positive + 2,000 negative) and **1,000 test**
  (500 + 500), keeping the official train/test split so no test
  review is used in training.
- Every model sees exactly the same samples.

## Setup

- Google Colab, T4 GPU
- 2 epochs, max length 256 tokens, batch size 16
- AdamW with linear warmup/decay and gradient clipping
- Learning rate 2e-5 for BERT and GPT-2, 3e-4 for T5
- Ensemble weights are equal on purpose, so no test information
  leaks into the combination

## Results

Actual run on a Colab T4 (15 Dec 2026):

| Side | Accuracy | F1 | Precision | Recall | Parameters | Train time |
|---|---|---|---|---|---|---|
| **BERT + GPT** | **91.60%** | **91.68%** | 90.78% | 92.60% | 233.9M | 276.0s |
| T5 | 88.90% | 88.57% | — | — | 60.5M | 71.1s |

BERT + GPT scored higher by 2.7 points (27 more correct reviews out
of 1,000): combining BERT's bidirectional understanding with GPT-2's
left-to-right view helped the decision. But it needs two models, so
it is about 3.9x larger and 3.9x slower to train than T5, which is
one smaller integrated model. The trade-off is accuracy vs cost.

The notebook also includes a live demo (`predict_review`) — both demo
reviews, one positive and one negative, were classified correctly by
both sides.

## Run it

1. Open `IMDb_BERT_GPT_vs_T5.ipynb` in Google Colab.
2. Runtime > Change runtime type > **T4 GPU**.
3. Runtime > Run all.

Without a GPU the notebook automatically falls back to a smaller
sample so it still finishes, but the results above come from the
GPU run. The run also produces `results.csv`, `comparison.png`, and
`confusion_matrices.png`.

## Limitations

- A balanced subset of IMDb is used instead of the full 25,000
  training reviews, for time and Colab resources; scaling the data
  up is the obvious next step.
- Reviews are truncated at 256 tokens.
- IMDb is English movie reviews, so results may not generalize to
  other domains or languages.
