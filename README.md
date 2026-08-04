# Sequence and Generative Modelling

Recurrent (LSTM/GRU/attention) and generative (VAE/GAN) modelling across two data modalities — text sentiment and physiological time-series — with generative data augmentation and a baseline-vs-augmented comparison across both.

## Quick Start

Full pipeline, in order:

```bash
uv sync
uv run pipeline/train_rnn.py
uv run pipeline/train_generative.py
uv run pipeline/augment_rnn.py
uv run scripts/plot_attention.py  # optional
```

Each step is detailed below.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Every command below is then run via `uv run <script>.py [flags]` from the repository root, which uses the project's locked environment automatically.

<details>
<summary>Without uv</summary>

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install numpy pandas matplotlib scikit-learn tensorflow
```

Then run every command below as `python <script>.py [flags]` instead of `uv run <script>.py [flags]`. Requires Python 3.12+; without `uv.lock` pinning exact versions, this fallback isn't guaranteed to reproduce identical numbers.

</details>

## Datasets

| Dataset | Modality | Task | Source |
|---|---|---|---|
| IMDB Movie Reviews (50K) | Text | Binary sentiment classification | [Kaggle: IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) |
| MIT-BIH Arrhythmia | Time-series (ECG) | 5-class heartbeat classification | [Kaggle: Heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) — only `mitbih_train.csv`/`mitbih_test.csv` are used; the bundled PTB files are not |

Place both under `data/` before running anything: `data/IMDB Dataset.csv` and `data/heartbeat/{mitbih_train,mitbih_test}.csv`.

## Pipeline

Each script does exactly one job and never trains another step's model as a side effect. If a dependency is missing, the script stops and prints the exact command to produce it, instead of silently training it.

### Step 1 — Train RNN Readers (`pipeline/train_rnn.py`)

Trains and evaluates LSTM/GRU/attention classifiers for both datasets.

- **Default**: no flags builds both datasets' `PRODUCTION_DEFAULTS` picks (attention/forward text, gru/bidirectional/dense ECG); `--dataset {text,ecg}` alone limits to just one, same default architecture.
  ```bash
  uv run pipeline/train_rnn.py
  uv run pipeline/train_rnn.py --dataset ecg
  ```
- **Any other combo**: `--architecture {lstm,gru,attention}` `--dataset {text,ecg}` `--bidirectional` `--projection {none,dense,conv1d}` (ECG-only — text already has an Embedding).
  ```bash
  uv run pipeline/train_rnn.py --dataset ecg --architecture gru --bidirectional --projection dense
  ```

Output: `results/rnn_comparison.csv` (single file; a filtered run updates only the matching row(s), everything else untouched).

<details>
<summary><strong>Full 24-combo reference</strong> (3 architectures x 2 processing directions x 2 datasets, ECG additionally x 3 projections)</summary>

**Text (IMDB) — 6 combos, no projection axis**

| # | Architecture | Processing | Model name | Est. time | Command |
|---|---|---|---|---|---|
| 1 | lstm | forward | `rnn_lstm_text` | 207s (3.5 min) | `uv run pipeline/train_rnn.py --dataset text --architecture lstm` |
| 2 | lstm | bidirectional | `rnn_lstm_text_bidirectional` | 266s (4.4 min) | `uv run pipeline/train_rnn.py --dataset text --architecture lstm --bidirectional` |
| 3 | gru | forward | `rnn_gru_text` | 205s (3.4 min) | `uv run pipeline/train_rnn.py --dataset text --architecture gru` |
| 4 | gru | bidirectional | `rnn_gru_text_bidirectional` | 265s (4.4 min) | `uv run pipeline/train_rnn.py --dataset text --architecture gru --bidirectional` |
| 5 | attention | forward | `rnn_attention_text` | 223s (3.7 min) | `uv run pipeline/train_rnn.py --dataset text --architecture attention` |
| 6 | attention | bidirectional | `rnn_attention_text_bidirectional` | ~502s (8.4 min) | `uv run pipeline/train_rnn.py --dataset text --architecture attention --bidirectional` |

**ECG (MIT-BIH) — 18 combos, 3 projections each**

| # | Architecture | Processing | Projection | Model name | Est. time | Command |
|---|---|---|---|---|---|---|
| 1 | lstm | forward | none | `rnn_lstm_ecg` | 242s (4 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture lstm` |
| 2 | lstm | forward | dense | `rnn_lstm_ecg_dense` | 204s (3.4 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture lstm --projection dense` |
| 3 | lstm | forward | conv1d | `rnn_lstm_ecg_conv1d` | 250s (4.2 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture lstm --projection conv1d` |
| 4 | lstm | bidirectional | none | `rnn_lstm_ecg_bidirectional` | 524s (8.7 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture lstm --bidirectional` |
| 5 | lstm | bidirectional | dense | `rnn_lstm_ecg_bidirectional_dense` | 390s (6.5 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture lstm --bidirectional --projection dense` |
| 6 | lstm | bidirectional | conv1d | `rnn_lstm_ecg_bidirectional_conv1d` | 411s (6.8 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture lstm --bidirectional --projection conv1d` |
| 7 | gru | forward | none | `rnn_gru_ecg` | 397s (6.6 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture gru` |
| 8 | gru | forward | dense | `rnn_gru_ecg_dense` | 544s (9.1 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture gru --projection dense` |
| 9 | gru | forward | conv1d | `rnn_gru_ecg_conv1d` | 489s (8.2 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture gru --projection conv1d` |
| 10 | gru | bidirectional | none | `rnn_gru_ecg_bidirectional` | ~644s (10.7 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture gru --bidirectional` |
| 11 | gru | bidirectional | dense | `rnn_gru_ecg_bidirectional_dense` | 1010.4s (16.8 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture gru --bidirectional --projection dense` |
| 12 | gru | bidirectional | conv1d | `rnn_gru_ecg_bidirectional_conv1d` | 934s (15.6 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture gru --bidirectional --projection conv1d` |
| 13 | attention | forward | none | `rnn_attention_ecg` | 1053.7s (17.6 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture attention` |
| 14 | attention | forward | dense | `rnn_attention_ecg_dense` | ~1379s (23 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture attention --projection dense` |
| 15 | attention | forward | conv1d | `rnn_attention_ecg_conv1d` | ~1406s (23.4 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture attention --projection conv1d` |
| 16 | attention | bidirectional | none | `rnn_attention_ecg_bidirectional` | ~2276s (38 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture attention --bidirectional` |
| 17 | attention | bidirectional | dense | `rnn_attention_ecg_bidirectional_dense` | ~2343s (39 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture attention --bidirectional --projection dense` |
| 18 | attention | bidirectional | conv1d | `rnn_attention_ecg_bidirectional_conv1d` | ~2391s (39.9 min) | `uv run pipeline/train_rnn.py --dataset ecg --architecture attention --bidirectional --projection conv1d` |

</details>

### Step 2 — Train Generative Models (`pipeline/train_generative.py`)

Trains dreamers (VAE/GAN) and scores each against Step 1's default reader for its dataset (label fidelity, not a downstream-augmentation score); also writes raw synthetic samples for manual review.

- **Default**: no flags builds both datasets' `GENERATIVE_DEFAULTS` picks (`vae_autoregressive` text, `vae` ECG); `--dataset {text,ecg}` alone limits to just one, same default generator.
  ```bash
  uv run pipeline/train_generative.py
  uv run pipeline/train_generative.py --dataset ecg
  ```
- **Any other combo**: `--generator {vae,gan,vae_autoregressive,vae_klanneal}` `--dataset {text,ecg}`. `vae_autoregressive`/`vae_klanneal` are text-only — `--dataset ecg` with either is a hard error.
  ```bash
  uv run pipeline/train_generative.py --generator gan --dataset text
  ```
- **`--force`**: retrain even if cached weights exist. Cache keys don't encode hyperparameters (`latent_dim`, `epochs`, ...), so a tweak there needs `--force` to actually take effect.
  ```bash
  uv run pipeline/train_generative.py --dataset ecg --generator gan --force
  ```

Output: `results/generative_comparison.csv`, `results/generative/{generator}_{text,ecg}.{csv,png}`.

<details>
<summary><strong>Full 6-combo reference</strong>, by dataset</summary>

All 6 combos have been run; times are pulled directly from `results/generative_comparison.csv`, except `gan_text`'s (~67 min), which predates this script and is carried over from its original training run rather than `train_seconds`.

**ECG — 2 combos**

| # | Generator | Model name | Time | Accuracy | Command |
|---|---|---|---|---|---|
| 1 | vae | `vae_ecg` | 41.18s (0.69 min) | 0.836 | `uv run pipeline/train_generative.py --generator vae --dataset ecg` |
| 2 | gan | `gan_ecg` | 94.05s (1.57 min) | 0.742 | `uv run pipeline/train_generative.py --generator gan --dataset ecg` |

**Text — 4 combos**

| # | Generator | Model name | Time | Accuracy | Command |
|---|---|---|---|---|---|
| 1 | vae | `vae_text` | 3016.23s (50.3 min) | 0.452 | `uv run pipeline/train_generative.py --generator vae --dataset text` |
| 2 | vae_klanneal | `vae_klanneal_text` | 2925.85s (48.8 min) | 0.478 | `uv run pipeline/train_generative.py --generator vae_klanneal --dataset text` |
| 3 | vae_autoregressive | `vae_autoregressive_text` | 2236.3s (37.3 min) | 0.632 | `uv run pipeline/train_generative.py --generator vae_autoregressive --dataset text` |
| 4 | gan | `gan_text` | ~4000s (~67 min) | 0.500 | `uv run pipeline/train_generative.py --generator gan --dataset text` |

`vae_autoregressive` is the clear winner on label fidelity for text, which is why it's the `GENERATIVE_DEFAULTS` pick over the plain `vae` (0.452) and `vae_klanneal` (0.478) — both collapse towards a single dominant token regardless of label, while the autoregressive decoder's own sampling breaks that collapse. `gan_text` still sits near chance (0.500, i.e. always predicting one class) — consistent with the mode collapse noted in Limitations below. `gan_ecg` is not in the same situation: once its training was fixed to see a class-balanced distribution (see Limitations), its fidelity rose from 0.374 to 0.742 — `vae` still wins ECG's pick outright (0.836), but GAN is no longer a chance-level outlier there.

</details>

### Step 3 — Augment & Compare (`pipeline/augment_rnn.py`)

Combines one reader + one dreamer: generates synthetic data from the dreamer, trains a fresh reader on real+synthetic data, evaluates it, and records a baseline-vs-augmented comparison row (the baseline half is looked up directly from Step 1's `results/rnn_comparison.csv`, never reloaded or re-evaluated).

- **Default**: no flags builds each dataset's actual best pick (`PRODUCTION_DEFAULTS` reader + `GENERATIVE_DEFAULTS` dreamer); `--dataset {text,ecg}` alone limits to just one, skipping the other entirely — useful for splitting the run across two invocations instead of paying for both back-to-back.
  ```bash
  uv run pipeline/augment_rnn.py
  uv run pipeline/augment_rnn.py --dataset text
  ```
- **Any other combo**: `--reader {lstm,gru,attention}` `--dreamer {vae,gan,vae_autoregressive}` `--dataset {text,ecg}` `--bidirectional` `--projection {none,dense,conv1d}` (ECG-only). Omitting `--dataset` applies the given reader/dreamer to *both* datasets in one call. `vae_autoregressive`'s ECG branch reuses the real `vae_ecg` weights (no distinct ECG architecture exists for it) rather than training a separate model.
  ```bash
  uv run pipeline/augment_rnn.py --dataset ecg --reader gru --dreamer gan
  ```
- **`--force`**: retrain the augmented reader even if cached weights exist for that exact reader/dreamer/dataset/processing/projection combo.
  ```bash
  uv run pipeline/augment_rnn.py --dataset text --force
  ```

Output: `results/augment_comparison.csv` (same merge-on-save pattern as the other two steps; `models/` for the trained reader).

<details>
<summary><strong>Full 9-combo reference</strong> (3 readers x 3 dreamers, both datasets per run)</summary>

ECG's measured rows use its production processing (`--bidirectional --projection dense`); the command below is illustrative of the reader/dreamer pairing, not the exact flags used.

| # | Reader | Dreamer | Baseline → Augmented Macro F1 (Δ) | Command |
|---|---|---|---|---|
| 1 | lstm | vae | text: 0.8717 → 0.8722 (+0.0005) | `uv run pipeline/augment_rnn.py --reader lstm --dreamer vae` |
| 2 | lstm | gan | not run | `uv run pipeline/augment_rnn.py --reader lstm --dreamer gan` |
| 3 | lstm | vae_autoregressive | text: 0.8717 → 0.8653 (−0.0064) | `uv run pipeline/augment_rnn.py --reader lstm --dreamer vae_autoregressive` |
| 4 | gru | vae | ECG: 0.6835 → 0.6754 (−0.0081) | `uv run pipeline/augment_rnn.py --reader gru --dreamer vae` |
| 5 | gru | gan | ECG: 0.6835 → 0.6538 (−0.0297) | `uv run pipeline/augment_rnn.py --reader gru --dreamer gan` |
| 6 | gru | vae_autoregressive | not run | `uv run pipeline/augment_rnn.py --reader gru --dreamer vae_autoregressive` |
| 7 | attention | vae | text: 0.8826 → 0.8818 (−0.0008) | `uv run pipeline/augment_rnn.py --reader attention --dreamer vae` |
| 8 | attention | gan | text: 0.8826 → 0.8816 (−0.0010) | `uv run pipeline/augment_rnn.py --reader attention --dreamer gan` |
| 9 | attention | vae_autoregressive | text: 0.8826 → 0.8731 (−0.0095) | `uv run pipeline/augment_rnn.py --reader attention --dreamer vae_autoregressive` |

Add `--bidirectional`/`--projection` to any row above for further variations (same axes as Step 1). Every measured combo lands at or below its own baseline. An earlier, unfixed version of this pipeline reported a large ECG gain from GAN augmentation; that came from a validation-contamination bug plus a weaker comparison baseline, both since fixed (see Limitations below).

</details>

### Step 4 (optional) — Visualize Attention (`scripts/plot_attention.py`)

Generates an attention-weight visualization from Step 1's cached text attention model (loads only, trains nothing) — a qualitative check that the attention mechanism attends to plausible sentiment-bearing words rather than spreading evenly. Text-only: `attention` is text's actual production reader (`PRODUCTION_DEFAULTS`), but ECG's is `gru`, so an ECG attention figure would visualize a model that isn't part of the real ECG results.

```bash
uv run scripts/plot_attention.py
```

Output: `results/figures/text_attention.png`.

## Limitations and Possible Improvements

- **Generative augmentation did not measurably improve either dataset once measured correctly.** All 7 reader/dreamer combos run at full scale land at or below their own baseline (Step 3 table above) — including text's fidelity-improved `vae_autoregressive`, which is consistently the *worst* dreamer to augment with despite generating more label-accurate text than the plain VAE. An earlier, unfixed version of this pipeline had reported a large ECG gain from GAN augmentation; that result came from a validation-contamination bug plus comparing against a weaker baseline than the actual production reader, both since fixed.
- **Seeding reduces but doesn't eliminate run-to-run variance.** `lib/common/seed.py` seeds Python/NumPy/TensorFlow's global RNGs, but a forced identical rerun of the ECG augment combo still swung from +0.165 to -0.112 macro F1 delta — full determinism would need `tf.config.experimental.enable_op_determinism()` plus single-threaded execution, both deliberately left out since the former can crash outright on a GPU machine (some cuDNN LSTM/GRU kernels have no deterministic implementation) and the latter would slow every run considerably; neither trade-off suits a submission that may run on unknown hardware.
- **`EarlyStopping(patience=2)` can halt on a transient dip** rather than genuine convergence — observed directly in at least one run. A minimum-epoch guarantee before patience counting starts (Keras' `start_from_epoch`), combined with a slightly higher patience, would likely help but hasn't been implemented.
- **GAN-based augmentation is not viable for text.** `gan_text` (0.500 accuracy) sits at chance, consistent with the mode collapse described below. ECG's GAN was in the same position (0.374) until its training was fixed to see a class-balanced distribution instead of mostly the majority class — fidelity then rose to 0.742, a real generator rather than a collapsed one, though still behind `vae`'s 0.836, which is why `GENERATIVE_DEFAULTS` still picks `vae` for ECG.
- **A sequence-aware text GAN remains untested.** The current text GAN collapses to repeating a single token, same as the plain VAE; only the VAE side received a dedicated fix (autoregressive decoder + sampling-based decoding). A Gumbel-softmax relaxation or similar would be needed to address the GAN side the same way.

## Tests

| Command | What it checks |
|---|---|
| `uv run tests/test_common.py` | Pure-logic helpers in `lib/common/` — no training involved |
| `uv run tests/smoke_test.py` | Every module wires together correctly — run against a small subset of data |
