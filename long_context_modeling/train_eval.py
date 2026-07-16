"""
Shared training loop, evaluation loop, and model factory used to run
every architecture (LSTM, Transformer, LinearSSM, SelectiveSSM) across
all sequence lengths.
"""
import time

import numpy as np
import torch
import torch.nn as nn

from . import config
from .models import LSTMClassifier, TransformerClassifier, LinearSSM, SelectiveSSM, SSMWrapper


def get_ssm_models(vocab_size, seq_len=None):
    """Returns fresh (LinearSSM, SelectiveSSM) models that take token ids as input."""
    lin_ssm = nn.Sequential(
        nn.Embedding(vocab_size, config.EMBED_DIM, padding_idx=0),
        SSMWrapper(LinearSSM(config.EMBED_DIM, config.HIDDEN_DIM, config.NUM_CLASSES)),
    )
    sel_ssm = nn.Sequential(
        nn.Embedding(vocab_size, config.EMBED_DIM, padding_idx=0),
        SSMWrapper(SelectiveSSM(config.EMBED_DIM, config.HIDDEN_DIM, config.NUM_CLASSES)),
    )
    return lin_ssm, sel_ssm


def build_model(name, vocab_size, seq_len):
    """Factory that constructs a fresh model of the given architecture name."""
    if name == "LSTM":
        return LSTMClassifier(
            vocab_size, config.EMBED_DIM, config.HIDDEN_DIM, config.NUM_CLASSES
        ).to(config.DEVICE)
    elif name == "Transformer":
        return TransformerClassifier(
            vocab_size, config.EMBED_DIM, config.NHEAD, config.NUM_LAYERS,
            config.NUM_CLASSES, max_len=seq_len,
        ).to(config.DEVICE)
    elif name == "LinearSSM":
        emb = nn.Embedding(vocab_size, config.EMBED_DIM, padding_idx=0)
        ssm = LinearSSM(config.EMBED_DIM, config.HIDDEN_DIM, config.NUM_CLASSES)
        return nn.Sequential(emb, SSMWrapper(ssm)).to(config.DEVICE)
    elif name == "SelectiveSSM":
        emb = nn.Embedding(vocab_size, config.EMBED_DIM, padding_idx=0)
        ssm = SelectiveSSM(config.EMBED_DIM, config.HIDDEN_DIM, config.NUM_CLASSES)
        return nn.Sequential(emb, SSMWrapper(ssm)).to(config.DEVICE)
    else:
        raise ValueError(f"Unknown model: {name}")


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0, 0, 0
    t0 = time.time()
    for tokens, labels in loader:
        tokens, labels = tokens.to(config.DEVICE), labels.to(config.DEVICE)
        optimizer.zero_grad()
        logits = model(tokens)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total, time.time() - t0


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    for tokens, labels in loader:
        tokens, labels = tokens.to(config.DEVICE), labels.to(config.DEVICE)
        logits = model(tokens)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return correct / total


def run_all_experiments(train_data, test_data, vocab_size,
                         target_lengths=config.TARGET_LENGTHS,
                         model_names=config.MODEL_NAMES,
                         batch_size=config.BATCH_SIZE,
                         epochs=config.EPOCHS,
                         lr=config.LR,
                         verbose=True):
    """
    Trains every model in `model_names` on every sequence length in
    `target_lengths`. Returns a results dict:
        {model_name: {"acc": [...], "time": [...]}}
    with one entry per target length (in the same order as target_lengths).
    """
    from torch.utils.data import DataLoader
    from .data import IMDbLongDataset

    results = {name: {"acc": [], "time": []} for name in model_names}
    criterion = nn.CrossEntropyLoss()

    for tl in target_lengths:
        if verbose:
            print(f"\n{'=' * 60}")
            print(f"  Sequence Length: {tl}")
            print(f"{'=' * 60}")

        train_loader = DataLoader(
            IMDbLongDataset(train_data[tl]), batch_size=batch_size, shuffle=True
        )
        test_loader = DataLoader(
            IMDbLongDataset(test_data[tl]), batch_size=batch_size, shuffle=False
        )

        for name in model_names:
            torch.manual_seed(config.SEED)
            model = build_model(name, vocab_size, seq_len=tl)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            epoch_times = []
            for epoch in range(1, epochs + 1):
                loss, train_acc, epoch_time = train_one_epoch(
                    model, train_loader, optimizer, criterion
                )
                epoch_times.append(epoch_time)
                if verbose:
                    print(f"  [{name:<15}] epoch {epoch}/{epochs} | "
                          f"loss={loss:.4f} | train_acc={train_acc:.3f} | "
                          f"time={epoch_time:.1f}s")

            test_acc = evaluate(model, test_loader)
            avg_epoch = float(np.mean(epoch_times))
            results[name]["acc"].append(test_acc)
            results[name]["time"].append(avg_epoch)
            if verbose:
                print(f"  -> Test Acc={test_acc:.3f} | Avg Epoch Time={avg_epoch:.1f}s")

    if verbose:
        print("\nAll experiments complete.")

    return results
