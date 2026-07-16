"""
Question 6 — Long-Context Modeling: From RNNs to Selective State Space Models
================================================================================
Entry point that reproduces the full notebook pipeline using the modular
`long_context_modeling` package:

  Part 1 : Computational scaling analysis (Transformer vs RNN cost)
  Part 2 : Gradient propagation in RNNs (see notebook markdown / README)
  Part 3 : State Space Models (see notebook markdown / README)
  Part 4 : Selective State Space Models (see notebook markdown / README)
  Part 5 : Implementation & experiments
             5.0  Dataset construction (IMDb-Long)
             5.1  Model definitions (Linear SSM, Selective SSM, LSTM, Transformer)
             5.2  Shared training & evaluation utilities
             5.3  Training loop across all models & sequence lengths
             Results tables & plots

Run with:
    python main.py

Requires `datasets` and `transformers` (HuggingFace) plus a working
internet connection (or cached datasets) to download IMDb / WikiText-2 /
the BERT tokenizer.
"""
from long_context_modeling import config
from long_context_modeling.scaling_analysis import print_scaling_comparison
from long_context_modeling.data import load_raw_datasets, build_all_lengths
from long_context_modeling.train_eval import run_all_experiments
from long_context_modeling import visualize


def main():
    print(f"Using device: {config.DEVICE}")

    # ── Part 1: Computational Scaling Analysis ─────────────────────────
    print("\n=== Part 1: Computational Scaling Analysis ===")
    print_scaling_comparison()

    # ── Parts 2-4: Theory (gradient propagation, SSMs, selective SSMs) ──
    # These parts of the original notebook are markdown/derivation-only;
    # see README.md for the corresponding write-up.

    # ── Part 5: Implementation and Experiments ─────────────────────────
    print("\n=== Part 5.0: Dataset Construction (IMDb-Long) ===")
    imdb_ds, wiki_sentences, tokenizer = load_raw_datasets()
    train_data, test_data = build_all_lengths(imdb_ds, wiki_sentences, tokenizer)

    vocab_size = tokenizer.vocab_size   # ~30522 for BERT tokenizer

    print("\n=== Part 5.3: Training Loop Across All Models and Sequence Lengths ===")
    results = run_all_experiments(train_data, test_data, vocab_size)

    print("\n=== Results Table ===")
    visualize.print_results_table(results)

    print("\n=== Plots ===")
    visualize.plot_results(results)


if __name__ == "__main__":
    main()
