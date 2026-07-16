"""
long_context_modeling
======================
Long-context sequence modeling experiments: comparing RNN/LSTM,
Transformer, Linear SSM, and Selective SSM architectures on an
IMDb-derived long-context sentiment classification task.

Modules
-------
config              : global constants & device setup
scaling_analysis    : theoretical compute-cost comparison (Transformer vs RNN)
data                : IMDb-Long dataset construction & torch Dataset
models              : LinearSSM, SelectiveSSM, LSTMClassifier, TransformerClassifier
train_eval          : training loop, evaluation loop, model factory
visualize           : result plotting
"""

__all__ = [
    "config",
    "scaling_analysis",
    "data",
    "models",
    "train_eval",
    "visualize",
]
