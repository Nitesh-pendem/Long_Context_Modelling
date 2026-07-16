# Q6 — Long-Context Modeling: From RNNs to Selective State Space Models (Modular)

Refactored from the original notebook (`Q6_Long_Context_Modeling.ipynb`) into
a clean, importable package. Compares LSTM, Transformer, Linear SSM, and
Selective SSM architectures on an IMDb-derived long-context sentiment task
("IMDb-Long").

## Structure

```
Q6_long_context_modeling/
├── main.py                          # entry point — reproduces the full notebook flow
├── requirements.txt
└── long_context_modeling/
    ├── __init__.py
    ├── config.py                    # constants, seeds, device
    ├── scaling_analysis.py          # Part 1: Transformer vs RNN compute cost
    ├── data.py                      # IMDb-Long dataset construction
    ├── models.py                    # LinearSSM, SelectiveSSM, LSTM, Transformer
    ├── train_eval.py                # training loop, evaluation, model factory
    └── visualize.py                 # results table + plots
```

## Usage

```bash
pip install -r requirements.txt
python main.py
```

This will download IMDb, WikiText-2, and the `bert-base-uncased` tokenizer
via HuggingFace `datasets` / `transformers` on first run.

## Using pieces independently

```python
from long_context_modeling.data import load_raw_datasets, build_all_lengths
from long_context_modeling.train_eval import run_all_experiments
from long_context_modeling import visualize

imdb_ds, wiki_sentences, tokenizer = load_raw_datasets()
train_data, test_data = build_all_lengths(imdb_ds, wiki_sentences, tokenizer)
results = run_all_experiments(train_data, test_data, tokenizer.vocab_size)
visualize.print_results_table(results)
visualize.plot_results(results)
```

## Theory (Parts 2–4 of the original notebook)

These sections were markdown/derivation-only in the notebook and have no
corresponding code module — they're reproduced here for completeness.

### Part 2 — Gradient Propagation in RNNs

Linear recurrence: `h_t = A h_{t-1} + B x_t`.

Closed form: `h_t = A^t h_0 + Σ_{i=1}^{t} A^{t-i} B x_i`.

Gradient across k steps: `∂h_t/∂h_{t-k} = A^k`.

The spectral radius `ρ(A) = max_i |λ_i(A)|` governs long-range behaviour:
- `ρ(A) > 1` → entries of `A^k` grow exponentially → **exploding gradients**.
- `ρ(A) < 1` → `A^k → 0` exponentially → **vanishing gradients**; long-range
  dependencies are lost.
- The ideal case is `ρ(A) ≈ 1` (e.g. orthogonal `A`), which is why careful
  initialisation and gating (as in LSTMs) matter.

### Part 3 — State Space Models (SSM)

Discrete SSM: `h_k = A h_{k-1} + B x_k`, `y_k = C h_k`.

Unrolling with `h_0 = 0` gives the convolutional form:
`y_k = Σ_{i=0}^{k} C A^{k-i} B x_i = Σ_{i=0}^{k} K_{k-i} x_i = (K * x)_k`,
where the kernel `K_j = C A^j B` depends only on lag `j` — a causal 1D
convolution.

**Time-invariance & limitation**: because `K_j` depends only on the lag (not
absolute position), the same filter applies everywhere. The model cannot
selectively attend to particular tokens based on content — insufficient for
tasks like ignoring irrelevant filler text in IMDb-Long.

### Part 4 — Selective State Space Models

Definition: `h_k = A h_{k-1} + B x_k`, `y_k = g_k ⊙ (C h_k)`,
`g_k = σ(W_g x_k)`.

Dimension check (input dim `d_x`, hidden dim `d_h`): `A ∈ R^{d_h×d_h}`,
`B x_k, C h_k, W_g x_k, g_k, y_k ∈ R^{d_h}` — all consistent.

**Why it's not time-invariant**: the gate `g_k = σ(W_g x_k)` depends on the
*current input*, so the effective transform varies with content and
position — breaking time-invariance.

Expanded form: `y_k = g_k ⊙ Σ_{i=0}^{k} C A^{k-i} B x_i`. Because the gate
`g_k` modulates the entire sum and depends on `x_k`, this is a
**data-dependent, position-varying** operation — not expressible as a single
fixed convolution kernel.

### Part 5(d) — Analysis (expected observations)

- **Which model degrades most with longer sequences?** The Transformer is
  expected to degrade most: self-attention is `O(L^2)`, so compute and
  memory scale quadratically, and global attention can be diluted by large
  blocks of irrelevant filler text. The Linear SSM may also degrade somewhat
  since its fixed kernel can't selectively ignore filler.
- **Does Selective SSM outperform LSTM or Transformer?** The Selective SSM
  has a structural advantage over the Linear SSM (explicit gating filters
  noise). Against the LSTM (which has similar gating via its forget gate)
  the two are competitive; against the Transformer, the Selective SSM tends
  to be faster at inference on long sequences with comparable or better
  accuracy, since gating directly suppresses irrelevant positions.
- **A failure case for Transformers on long sequences**: with large blocks
  of neutral filler, softmax attention spreads probability mass across all
  tokens, diluting the `[CLS]` representation with irrelevant content —
  unlike an LSTM's forget gate or the Selective SSM's explicit gating, which
  can suppress the filler outright.

## What each part of the original notebook maps to

| Notebook section | Module(s) |
|---|---|
| Part 1: Computational scaling analysis | `scaling_analysis.py` |
| Part 2–4: Theory (gradients, SSM, selective SSM) | This README (no code) |
| Part 5.0: Dataset construction | `data.py` |
| Part 5.1: Model definitions | `models.py` |
| Part 5.2: Training & eval utilities | `train_eval.py` |
| Part 5.3: Training loop across models/lengths | `train_eval.py` (`run_all_experiments`) |
| Results tables & plots | `visualize.py` |
