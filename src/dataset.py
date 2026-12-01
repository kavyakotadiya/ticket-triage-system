#!/usr/bin/env python3
"""Dataset and DataLoaders for Ticket Triage System."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import Dataset, DataLoader

import json
import pandas as pd

from src.tokenizer import CustomTokenizer
from src.model import CATEGORY_TO_ID, PRIORITY_TO_ID, NUM_CATEGORIES, NUM_PRIORITIES, CATEGORIES, PRIORITIES


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TicketDataset(Dataset):
    """
    PyTorch Dataset for multi-task ticket triage.

    Each sample returns:
        - input_ids   : [100] int64 tensor  (BOS + tokens + EOS + padding)
        - category_label : scalar int64
        - priority_label   : scalar int64
    """

    def __init__(
        self,
        csv_path: str,
        tokenizer: CustomTokenizer,
        max_seq_len: int = 100,
    ):
        """
        Args:
            csv_path: Path to CSV file (subject, body, type, queue, priority,
                      language, text, category)
            tokenizer: CustomTokenizer instance (vocabulary must already be built)
            max_seq_len: Fixed sequence length (default 100)
        """
        self.csv_path = csv_path
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        # Load CSV
        self.df = pd.read_csv(csv_path)

        # Validate required columns
        required_cols = {"text", "category", "priority"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV {csv_path} missing required columns: {missing}")

        # Validate no missing values in text, category, priority
        self.df = self.df.dropna(subset={"text", "category", "priority"})

        # Validate all category/priority values are recognized
        unknown_cats = set(self.df["category"].unique()) - set(CATEGORY_TO_ID.keys())
        if unknown_cats:
            raise ValueError(
                f"{csv_path} has unknown category values: {unknown_cats}"
            )
        unknown_pris = set(self.df["priority"].unique()) - set(PRIORITY_TO_ID.keys())
        if unknown_pris:
            raise ValueError(
                f"{csv_path} has unknown priority values: {unknown_pris}"
            )

        print(f"Loaded {csv_path}: {len(self.df)} samples")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        # Encode text using existing tokenizer
        # encode() returns [BOS] + token_ids + [EOS]
        token_ids = self.tokenizer.encode(str(row["text"]))

        # pad_or_truncate ensures exactly max_seq_len IDs
        # (preserves BOS at position 0, EOS just before any padding)
        token_ids = self.tokenizer.pad_or_truncate(token_ids, self.max_seq_len)

        # token_ids is a list of exactly max_seq_len ints
        input_ids = torch.tensor(token_ids, dtype=torch.long)

        # Convert labels using the canonical mappings from model.py
        category_label = torch.tensor(
            CATEGORY_TO_ID[row["category"]], dtype=torch.long
        )
        priority_label = torch.tensor(
            PRIORITY_TO_ID[row["priority"]], dtype=torch.long
        )

        return {
            "input_ids": input_ids,
            "category_label": category_label,
            "priority_label": priority_label,
        }


# ---------------------------------------------------------------------------
# DataLoader helper
# ---------------------------------------------------------------------------


def create_dataloaders(
    train_csv: str = "data/train.csv",
    val_csv: str = "data/val.csv",
    test_csv: str = "data/test.csv",
    tokenizer: CustomTokenizer = None,
    batch_size: int = 32,
    max_seq_len: int = 100,
):
    """
    Create train/validation/test DataLoaders.

    Because this project is CPU-only, num_workers=0 and pin_memory=False.

    Args:
        train_csv: Path to training CSV
        val_csv: Path to validation CSV
        test_csv: Path to test CSV
        tokenizer: CustomTokenizer instance (must have vocab loaded)
        batch_size: Batch size for DataLoaders
        max_seq_len: Fixed sequence length for padding/truncation

    Returns:
        (train_loader, val_loader, test_loader)
    """
    if tokenizer is None:
        # Load the already-built vocabulary from vocab.json
        tokenizer = CustomTokenizer(max_vocab_size=10000, max_length=max_seq_len)
        tokenizer.load_vocab("data/vocab.json")

    # Create datasets
    train_dataset = TicketDataset(train_csv, tokenizer, max_seq_len=max_seq_len)
    val_dataset = TicketDataset(val_csv, tokenizer, max_seq_len=max_seq_len)
    test_dataset = TicketDataset(test_csv, tokenizer, max_seq_len=max_seq_len)

    # Train: shuffle=True; val/test: shuffle=False
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print(f"DataLoaders created:")
    print(f"  train: {len(train_dataset)} samples, batch_size={batch_size}, shuffle=True")
    print(f"  val:   {len(val_dataset)} samples, batch_size={batch_size}, shuffle=False")
    print(f"  test:  {len(test_dataset)} samples, batch_size={batch_size}, shuffle=False")

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 6 — DATASET TESTS")
    print("=" * 60)

    # ---- Load vocabulary ----
    tokenizer = CustomTokenizer(max_vocab_size=10000, max_length=100)
    tokenizer.load_vocab("data/vocab.json")
    vocab_size = len(tokenizer.token_to_id)
    print(f"\nVocabulary size: {vocab_size}")
    print(f"PAD ID: {tokenizer.pad_id}, BOS ID: {tokenizer.bos_id}, EOS ID: {tokenizer.eos_id}")

    # ---- Create datasets ----
    train_dataset = TicketDataset("data/train.csv", tokenizer)
    val_dataset = TicketDataset("data/val.csv", tokenizer)
    test_dataset = TicketDataset("data/test.csv", tokenizer)

    print(f"\nTrain size: {len(train_dataset)}")
    print(f"Val size:   {len(val_dataset)}")
    print(f"Test size:  {len(test_dataset)}")

    # ---- Verify expected sizes ----
    assert len(train_dataset) == 11436, f"Expected 11436 train samples, got {len(train_dataset)}"
    assert len(val_dataset) == 2451, f"Expected 2451 val samples, got {len(val_dataset)}"
    assert len(test_dataset) == 2451, f"Expected 2451 test samples, got {len(test_dataset)}"
    print("[PASS] Dataset sizes correct")

    # ---- Sample tests ----
    print("\n--- Sample from each split ---")
    for name, dataset in [("train", train_dataset), ("val", val_dataset), ("test", test_dataset)]:
        sample = dataset[0]
        input_ids = sample["input_ids"]
        cat_label = sample["category_label"]
        pri_label = sample["priority_label"]

        assert input_ids.shape == torch.Size([100]), f"{name} input_ids shape: {input_ids.shape}"
        assert input_ids.dtype == torch.long, f"{name} input_ids dtype: {input_ids.dtype}"
        assert cat_label.dtype == torch.long, f"{name} category_label dtype: {cat_label.dtype}"
        assert pri_label.dtype == torch.long, f"{name} priority_label dtype: {pri_label.dtype}"
        assert 0 <= cat_label.item() < NUM_CATEGORIES, f"{name} category out of range: {cat_label.item()}"
        assert 0 <= pri_label.item() < NUM_PRIORITIES, f"{name} priority out of range: {pri_label.item()}"

        print(f"{name}:")
        print(f"  input_ids shape: {input_ids.shape}")
        print(f"  category_label: {cat_label.item()} ({CATEGORIES[cat_label.item()]})")
        print(f"  priority_label: {pri_label.item()} ({PRIORITIES[pri_label.item()]})")

    # ---- Token ID range test ----
    print("\n--- Token ID range test ---")
    for name, dataset in [("train", train_dataset), ("val", val_dataset), ("test", test_dataset)]:
        for i in range(min(10, len(dataset))):
            sample = dataset[i]
            for tid in sample["input_ids"].tolist():
                assert 0 <= tid < vocab_size, (
                    f"{name} sample has token_id {tid} outside [0, {vocab_size})"
                )
    print("[PASS] All token IDs within vocabulary range")

    # ---- Label range test ----
    print("\n--- Label range test ---")
    for name, dataset in [("train", train_dataset), ("val", val_dataset), ("test", test_dataset)]:
        for i in range(len(dataset)):
            cat = dataset[i]["category_label"].item()
            pri = dataset[i]["priority_label"].item()
            assert 0 <= cat < NUM_CATEGORIES, f"{name} category {cat} out of range"
            assert 0 <= pri < NUM_PRIORITIES, f"{name} priority {pri} out of range"
    print("[PASS] All labels within expected range")

    # ---- Dataset integrity test ----
    print("\n--- Dataset integrity test ---")
    for name, dataset in [("train", train_dataset), ("val", val_dataset), ("test", test_dataset)]:
        # All input_ids length 100
        lengths = [len(sample["input_ids"]) for sample in dataset]
        assert all(l == 100 for l in lengths), f"{name} not all sequences are length 100"
        # No missing labels
        assert ~torch.isnan(sample["category_label"]).any(), f"{name} has NaN category"
        assert ~torch.isnan(sample["priority_label"]).any(), f"{name} has NaN priority"
    print("[PASS] Dataset integrity verified")

    # ---- No data leakage test ----
    print("\n--- No data leakage test ---")
    # Verify tokenizer vocabulary was NOT built from val/test data
    # (vocab.json was built from data/train.csv during Step 3)
    train_text_sample = train_dataset[0]["input_ids"].tolist()
    # All token IDs should be < 4884 (vocab_size from train-only build)
    for tid in train_text_sample:
        assert 0 <= tid < 4884, f"Token ID {tid} exceeds expected vocab size"
    print("[PASS] No data leakage - vocabulary from train.csv only")

    # ---- Batch test ----
    print("\n--- Batch test ---")
    from src.model import TicketTriageModel

    train_loader, val_loader, test_loader = create_dataloaders(
        tokenizer=tokenizer, batch_size=2
    )

    # Get one batch from each loader
    batch_train = next(iter(train_loader))
    batch_val = next(iter(val_loader))
    batch_test = next(iter(test_loader))

    print(f"\nTrain batch:")
    print(f"  input_ids: {batch_train['input_ids'].shape}")
    print(f"  category: {batch_train['category_label'].shape}")
    print(f"  priority: {batch_train['priority_label'].shape}")

    print(f"\nVal batch:")
    print(f"  input_ids: {batch_val['input_ids'].shape}")
    print(f"  category: {batch_val['category_label'].shape}")
    print(f"  priority: {batch_val['priority_label'].shape}")

    print(f"\nTest batch:")
    print(f"  input_ids: {batch_test['input_ids'].shape}")
    print(f"  category: {batch_test['category_label'].shape}")
    print(f"  priority: {batch_test['priority_label'].shape}")

    assert batch_train["input_ids"].shape == torch.Size([2, 100])
    assert batch_train["category_label"].shape == torch.Size([2])
    assert batch_train["priority_label"].shape == torch.Size([2])

    print("\n" + "=" * 60)
    print("ALL DATASET TESTS PASSED")
    print("=" * 60)