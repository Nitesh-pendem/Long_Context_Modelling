"""
Global configuration, reproducibility seeding, and device setup.
"""
import random

import numpy as np
import torch

# ── Reproducibility ──────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Dataset construction (IMDb-Long) ─────────────────────────────────────
TARGET_LENGTHS = [256, 512, 1024]
TRAIN_N_SAMPLES = 1000
TEST_N_SAMPLES = 200
TOKENIZER_NAME = "bert-base-uncased"

# ── Model architecture ───────────────────────────────────────────────────
EMBED_DIM = 64
HIDDEN_DIM = 128
NUM_CLASSES = 2
NHEAD = 4
NUM_LAYERS = 2

# ── Training ─────────────────────────────────────────────────────────────
BATCH_SIZE = 32
EPOCHS = 3
LR = 1e-3

MODEL_NAMES = ["LSTM", "Transformer", "LinearSSM", "SelectiveSSM"]

# ── Scaling analysis (Part 1) ────────────────────────────────────────────
SCALING_SEQ_LEN = 1024
SCALING_D_MODEL = 256
