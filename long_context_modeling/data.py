"""
IMDb-Long dataset construction.

Each IMDb review is split into thirds; the middle third is discarded and
replaced with random WikiText-2 filler text, producing long sequences with
sentiment-relevant content only at the start and end — a stress test for
long-context modeling.
"""
import random

import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import AutoTokenizer

from . import config


def load_raw_datasets(tokenizer_name=config.TOKENIZER_NAME):
    """
    Load IMDb + WikiText-2 raw datasets and the tokenizer.
    Returns (imdb_ds, wiki_sentences, tokenizer).
    """
    imdb_ds = load_dataset("imdb")
    wikitext = load_dataset("wikitext", "wikitext-2-raw-v1")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Extract WikiText-2 sentences (neutral filler)
    wiki_sentences = []
    for item in wikitext["train"]:
        text = item["text"].strip()
        if len(text) > 20:      # skip very short / empty lines
            wiki_sentences.append(text)

    print(f"Loaded {len(wiki_sentences):,} WikiText-2 sentences for filler")
    return imdb_ds, wiki_sentences, tokenizer


def build_imdb_long(imdb_ds, wiki_sentences, tokenizer,
                     split, target_len, n_samples=1000, seed=42):
    """
    Constructs the IMDb-Long dataset.
    For each IMDb review:
      1. Tokenize and split into P1, P2, P3 (discard P2)
      2. Replace P2 with random WikiText-2 filler
      3. Pad/truncate total to `target_len` tokens
    """
    rng = random.Random(seed)
    data = imdb_ds[split].select(range(n_samples))

    samples = []
    for item in data:
        review = item["text"]
        label = item["label"]

        # Tokenize review (no special tokens for easier splitting)
        tokens = tokenizer.encode(review, add_special_tokens=False)
        n = len(tokens)

        # Split into thirds
        p1 = tokens[: n // 3]
        # p2 is discarded
        p3 = tokens[2 * n // 3:]

        # Build filler from WikiText-2
        filler_tokens = []
        filler_needed = target_len - len(p1) - len(p3) - 2   # 2 for CLS/SEP
        filler_needed = max(filler_needed, 0)

        while len(filler_tokens) < filler_needed:
            sent = rng.choice(wiki_sentences)
            filler_tokens += tokenizer.encode(sent, add_special_tokens=False)

        filler_tokens = filler_tokens[:filler_needed]

        # Assemble: [CLS] P1 || filler || P3 [SEP]
        combined = ([tokenizer.cls_token_id]
                    + p1 + filler_tokens + p3
                    + [tokenizer.sep_token_id])

        # Truncate or pad to exactly target_len
        if len(combined) > target_len:
            combined = combined[:target_len]
        else:
            combined += [tokenizer.pad_token_id] * (target_len - len(combined))

        samples.append((combined, label))

    return samples


def build_all_lengths(imdb_ds, wiki_sentences, tokenizer,
                       target_lengths=config.TARGET_LENGTHS,
                       train_n=config.TRAIN_N_SAMPLES,
                       test_n=config.TEST_N_SAMPLES):
    """
    Pre-builds IMDb-Long train/test data for every target sequence length.
    Returns (train_data, test_data), each a dict: {target_len: samples}.
    """
    train_data, test_data = {}, {}
    for tl in target_lengths:
        print(f"Building IMDb-Long (len={tl})...", end=" ")
        train_data[tl] = build_imdb_long(imdb_ds, wiki_sentences, tokenizer,
                                          "train", target_len=tl, n_samples=train_n)
        test_data[tl] = build_imdb_long(imdb_ds, wiki_sentences, tokenizer,
                                         "test", target_len=tl, n_samples=test_n)
        print(f"done — {len(train_data[tl])} train / {len(test_data[tl])} test samples")
    return train_data, test_data


class IMDbLongDataset(Dataset):
    """Torch Dataset wrapper around a list of (token_ids, label) tuples."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens, label = self.samples[idx]
        return torch.tensor(tokens, dtype=torch.long), torch.tensor(label, dtype=torch.long)
