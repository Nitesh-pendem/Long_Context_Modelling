"""
Part 1: Computational Scaling Analysis
=======================================
Compares the theoretical per-layer compute cost of Transformer
self-attention (O(L^2 * d)) versus a recurrent model (O(L * d^2)).
"""
from . import config


def compare_scaling(L=config.SCALING_SEQ_LEN, d=config.SCALING_D_MODEL):
    """
    Returns a dict with the transformer cost, RNN cost, and their ratio
    for sequence length L and hidden/model dimension d.
    """
    transformer_cost = L ** 2 * d
    rnn_cost = L * d ** 2
    ratio = transformer_cost / rnn_cost
    return {
        "L": L, "d": d,
        "transformer_cost": transformer_cost,
        "rnn_cost": rnn_cost,
        "ratio": ratio,
    }


def print_scaling_comparison(L=config.SCALING_SEQ_LEN, d=config.SCALING_D_MODEL):
    result = compare_scaling(L, d)
    print(f"Transformer cost (L^2 * d): {result['transformer_cost']:,}")
    print(f"RNN cost       (L * d^2) : {result['rnn_cost']:,}")
    print(f"Ratio Transformer/RNN    : {result['ratio']:.2f}x")
    return result
