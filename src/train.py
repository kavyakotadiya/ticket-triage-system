#!/usr/bin/env python3
"""
Training Pipeline for Ticket Triage System (Step 7)
=====================================================
Complete CPU-only training loop for the multi-task Transformer model.

Trains on train.csv, validates on val.csv, saves best checkpoint to checkpoints/best_model.pt.
Does NOT use test.csv (reserved for Step 8).

Usage:
    python src/train.py                  # train from scratch
    python src/train.py --resume         # resume from existing checkpoint
"""

import sys
import os
import random
import json
import argparse
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.tokenizer import CustomTokenizer
from src.model import TicketTriageModel, CATEGORY_TO_ID, PRIORITY_TO_ID, NUM_CATEGORIES, NUM_PRIORITIES
from src.dataset import TicketDataset, create_dataloaders


# ============================================================
# CONFIGURATION
# ============================================================

# Reproducibility
SEED = 42

# Data
TRAIN_CSV = "data/train.csv"
VAL_CSV = "data/val.csv"
VOCAB_JSON = "data/vocab.json"
MAX_SEQ_LEN = 100
BATCH_SIZE = 32

# Model
D_MODEL = 256
NUM_HEADS = 4
NUM_LAYERS = 2
FF_DIM = 1024
DROPOUT = 0.1
PAD_ID = 0

# Training (Step 10 Improved Hyperparameters)
MAX_EPOCHS = 25
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.01
PATIENCE = 5

# Checkpointing
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = "checkpoints/best_model.pt"


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int = SEED):
    """
    Set all random seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # CPU determinism (no CUDA in this project)
    torch.use_deterministic_algorithms(True, warn_only=True)
    print(f"Random seed: {seed}")


# ============================================================
# CLASS WEIGHTS CALCULATION
# ============================================================

def compute_class_weights(train_csv: str = TRAIN_CSV):
    """
    Calculate balanced class weights strictly from training data (data/train.csv).
    
    Formula:
        w_c = N_total / (N_classes * count_c)
        
    Returns:
        cat_weights_tensor: [NUM_CATEGORIES] float32 tensor
        pri_weights_tensor: [NUM_PRIORITIES] float32 tensor
    """
    import pandas as pd
    df = pd.read_csv(train_csv).dropna(subset=["text", "category", "priority"])
    total_samples = len(df)

    # 1. Category class weights
    cat_counts = np.zeros(NUM_CATEGORIES, dtype=np.float32)
    cat_val_counts = df["category"].value_counts()
    for cat, count in cat_val_counts.items():
        if cat in CATEGORY_TO_ID:
            cat_counts[CATEGORY_TO_ID[cat]] = count

    cat_weights = total_samples / (NUM_CATEGORIES * np.maximum(cat_counts, 1.0))
    cat_weights_tensor = torch.tensor(cat_weights, dtype=torch.float32)

    # 2. Priority class weights
    pri_counts = np.zeros(NUM_PRIORITIES, dtype=np.float32)
    pri_val_counts = df["priority"].value_counts()
    for pri, count in pri_val_counts.items():
        if pri in PRIORITY_TO_ID:
            pri_counts[PRIORITY_TO_ID[pri]] = count

    pri_weights = total_samples / (NUM_PRIORITIES * np.maximum(pri_counts, 1.0))
    pri_weights_tensor = torch.tensor(pri_weights, dtype=torch.float32)

    return cat_weights_tensor, pri_weights_tensor


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    """
    Load vocabulary and create train/validation DataLoaders.
    Returns: tokenizer, train_loader, val_loader, vocab_size
    """
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    # Load tokenizer with pre-built vocabulary
    tokenizer = CustomTokenizer(max_vocab_size=10000, max_length=MAX_SEQ_LEN)
    tokenizer.load_vocab(VOCAB_JSON)
    vocab_size = len(tokenizer.token_to_id)
    print(f"Vocabulary size: {vocab_size}")

    # Create DataLoaders
    train_loader, val_loader, _ = create_dataloaders(
        train_csv=TRAIN_CSV,
        val_csv=VAL_CSV,
        test_csv="data/test.csv",  # not used for training/val, but function requires it
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        max_seq_len=MAX_SEQ_LEN,
    )

    return tokenizer, train_loader, val_loader, vocab_size


# ============================================================
# MODEL CREATION
# ============================================================

def create_model(vocab_size: int):
    """
    Create and return the TicketTriageModel on CPU.
    """
    print("\n" + "=" * 60)
    print("CREATING MODEL")
    print("=" * 60)

    device = torch.device("cpu")
    print(f"Device: {device}")

    model = TicketTriageModel(
        vocab_size=vocab_size,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        max_seq_len=MAX_SEQ_LEN,
        num_categories=NUM_CATEGORIES,
        num_priorities=NUM_PRIORITIES,
        dropout=DROPOUT,
        pad_id=PAD_ID,
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")

    return model, device


# ============================================================
# OPTIMIZER AND LOSS
# ============================================================

def create_optimizer(model):
    """
    Create AdamW optimizer with weight decay.
    """
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    print(f"Optimizer: AdamW (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
    return optimizer


def compute_loss(outputs, category_labels, priority_labels, cat_criterion, pri_criterion):
    """
    Compute class-weighted category loss, priority loss, and total loss.
    Both tasks use class-weighted CrossEntropyLoss.
    Total loss = category_loss + priority_loss (1.0 * cat + 1.0 * pri).
    """
    category_loss = cat_criterion(outputs["category_logits"], category_labels)
    priority_loss = pri_criterion(outputs["priority_logits"], priority_labels)
    total_loss = category_loss + priority_loss
    return total_loss, category_loss, priority_loss


# ============================================================
# METRICS
# ============================================================

def compute_accuracy(logits, labels):
    """
    Compute accuracy from logits and labels.
    """
    preds = logits.argmax(dim=1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct / total if total > 0 else 0.0


# ============================================================
# TRAINING ONE EPOCH
# ============================================================

def train_one_epoch(model, train_loader, optimizer, cat_criterion, pri_criterion, device, epoch, first_batch_check=False):
    """
    Train for one epoch with class-weighted losses.
    Returns: (total_loss, category_loss, priority_loss, category_acc, priority_acc)
    """
    model.train()

    total_loss_sum = 0.0
    cat_loss_sum = 0.0
    pri_loss_sum = 0.0
    cat_acc_sum = 0.0
    pri_acc_sum = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        cat_labels = batch["category_label"].to(device)
        pri_labels = batch["priority_label"].to(device)

        # First batch sanity checks
        if first_batch_check and batch_idx == 0:
            print("\n--- First Batch Sanity Check ---")
            print(f"  input_ids dtype: {input_ids.dtype}, shape: {input_ids.shape}")
            print(f"  category_label dtype: {cat_labels.dtype}, shape: {cat_labels.shape}")
            print(f"  priority_label dtype: {pri_labels.dtype}, shape: {pri_labels.shape}")
            print(f"  All tensors on CPU: {input_ids.device.type == 'cpu'}")

        # Forward pass
        outputs = model(input_ids)

        # First batch: check output shapes
        if first_batch_check and batch_idx == 0:
            print(f"  category_logits shape: {outputs['category_logits'].shape}")
            print(f"  priority_logits shape: {outputs['priority_logits'].shape}")

        # Compute losses
        total_loss, cat_loss, pri_loss = compute_loss(outputs, cat_labels, pri_labels, cat_criterion, pri_criterion)

        # First batch: check loss is finite
        if first_batch_check and batch_idx == 0:
            print(f"  total_loss: {total_loss.item():.4f} (finite: {torch.isfinite(total_loss).item()})")
            print(f"  category_loss: {cat_loss.item():.4f}")
            print(f"  priority_loss: {pri_loss.item():.4f}")

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()

        # First batch: gradient sanity check
        if first_batch_check and batch_idx == 0:
            print("\n--- Gradient Flow Check (first batch) ---")
            grad_params = [
                ("embedding", model.embedding.weight),
                ("q_proj L1", model.transformer.layers[0].attention.q_proj.weight),
                ("k_proj L1", model.transformer.layers[0].attention.k_proj.weight),
                ("v_proj L1", model.transformer.layers[0].attention.v_proj.weight),
                ("ffn L1", model.transformer.layers[0].feed_forward.linear1.weight),
                ("category_head", model.category_head.weight),
                ("priority_head", model.priority_head.weight),
            ]
            for name, param in grad_params:
                has_grad = param.grad is not None and param.grad.abs().sum().item() > 0
                print(f"  {name}: {'has gradient' if has_grad else 'NO GRADIENT'}")
                if not has_grad:
                    print(f"    WARNING: {name} has no gradient!")

        optimizer.step()

        # Accumulate metrics
        total_loss_sum += total_loss.item()
        cat_loss_sum += cat_loss.item()
        pri_loss_sum += pri_loss.item()

        cat_acc = compute_accuracy(outputs["category_logits"], cat_labels)
        pri_acc = compute_accuracy(outputs["priority_logits"], pri_labels)
        cat_acc_sum += cat_acc
        pri_acc_sum += pri_acc

        num_batches += 1

    return (
        total_loss_sum / num_batches,
        cat_loss_sum / num_batches,
        pri_loss_sum / num_batches,
        cat_acc_sum / num_batches,
        pri_acc_sum / num_batches,
    )


# ============================================================
# VALIDATION
# ============================================================

def validate(model, val_loader, cat_criterion, pri_criterion, device):
    """
    Run validation loop and calculate accuracy and macro F1 scores.
    Returns: (total_loss, category_loss, priority_loss, category_acc, priority_acc, cat_macro_f1, pri_macro_f1)
    """
    from sklearn.metrics import f1_score

    model.eval()

    total_loss_sum = 0.0
    cat_loss_sum = 0.0
    pri_loss_sum = 0.0
    cat_acc_sum = 0.0
    pri_acc_sum = 0.0
    num_batches = 0

    all_cat_preds = []
    all_cat_targets = []
    all_pri_preds = []
    all_pri_targets = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            cat_labels = batch["category_label"].to(device)
            pri_labels = batch["priority_label"].to(device)

            outputs = model(input_ids)

            total_loss, cat_loss, pri_loss = compute_loss(outputs, cat_labels, pri_labels, cat_criterion, pri_criterion)

            total_loss_sum += total_loss.item()
            cat_loss_sum += cat_loss.item()
            pri_loss_sum += pri_loss.item()

            cat_acc = compute_accuracy(outputs["category_logits"], cat_labels)
            pri_acc = compute_accuracy(outputs["priority_logits"], pri_labels)
            cat_acc_sum += cat_acc
            pri_acc_sum += pri_acc

            all_cat_preds.extend(outputs["category_logits"].argmax(dim=1).cpu().tolist())
            all_cat_targets.extend(cat_labels.cpu().tolist())
            all_pri_preds.extend(outputs["priority_logits"].argmax(dim=1).cpu().tolist())
            all_pri_targets.extend(pri_labels.cpu().tolist())

            num_batches += 1

    cat_macro_f1 = f1_score(all_cat_targets, all_cat_preds, average='macro', zero_division=0)
    pri_macro_f1 = f1_score(all_pri_targets, all_pri_preds, average='macro', zero_division=0)

    return (
        total_loss_sum / num_batches,
        cat_loss_sum / num_batches,
        pri_loss_sum / num_batches,
        cat_acc_sum / num_batches,
        pri_acc_sum / num_batches,
        cat_macro_f1,
        pri_macro_f1,
    )


# ============================================================
# CHECKPOINTING
# ============================================================

def save_checkpoint(model, optimizer, epoch, val_loss, val_cat_acc, val_pri_acc, val_cat_f1, val_pri_f1, config):
    """
    Save the best model checkpoint.
    """
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "val_category_accuracy": val_cat_acc,
        "val_priority_accuracy": val_pri_acc,
        "val_category_macro_f1": val_cat_f1,
        "val_priority_macro_f1": val_pri_f1,
        "config": config,
        "seed": SEED,
    }

    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f">>> New best model saved to {CHECKPOINT_PATH} (Val Loss: {val_loss:.4f})")


def load_checkpoint(model, optimizer, path):
    """
    Load a checkpoint into model and optimizer.
    """
    checkpoint = torch.load(path, map_location=torch.device("cpu"))
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


# ============================================================
# MODEL SANITY CHECK BEFORE TRAINING
# ============================================================

def model_sanity_check(model, train_loader, cat_criterion, pri_criterion, device):
    """
    Verify model forward pass and loss computation before training.
    """
    print("\n" + "=" * 60)
    print("MODEL SANITY CHECK (before training)")
    print("=" * 60)

    model.eval()
    with torch.no_grad():
        # Get one batch
        batch = next(iter(train_loader))
        input_ids = batch["input_ids"].to(device)
        cat_labels = batch["category_label"].to(device)
        pri_labels = batch["priority_label"].to(device)

        print(f"Input shape: {input_ids.shape}")
        print(f"Model device: {next(model.parameters()).device}")

        # Forward pass
        outputs = model(input_ids)

        print(f"Category logits shape: {outputs['category_logits'].shape}")
        print(f"Priority logits shape: {outputs['priority_logits'].shape}")

        # Check shapes
        assert outputs["category_logits"].shape == (BATCH_SIZE, NUM_CATEGORIES), \
            f"Expected category logits [32, 10], got {outputs['category_logits'].shape}"
        assert outputs["priority_logits"].shape == (BATCH_SIZE, NUM_PRIORITIES), \
            f"Expected priority logits [32, 3], got {outputs['priority_logits'].shape}"

        # Compute loss
        total_loss, cat_loss, pri_loss = compute_loss(outputs, cat_labels, pri_labels, cat_criterion, pri_criterion)
        print(f"Total loss (class-weighted): {total_loss.item():.4f}")
        print(f"Category loss: {cat_loss.item():.4f}")
        print(f"Priority loss: {pri_loss.item():.4f}")

        # Verify loss is finite
        assert torch.isfinite(total_loss), "Loss is NaN or infinite!"
        print("Loss is finite: PASS")

    model.train()
    print("\nSanity check PASSED - ready for training.")


# ============================================================
# MAIN TRAINING LOOP
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Step 10 - Ticket Triage Improvement Training")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from existing checkpoint (checkpoints/best_model.pt)",
    )
    args, _ = parser.parse_known_args()

    print("=" * 70)
    print("STEP 10 — TICKET TRIAGE IMPROVEMENT TRAINING")
    print("=" * 70)

    # 1. Set seed for reproducibility
    set_seed(SEED)

    # 2. Compute class weights from train.csv ONLY
    print("\n" + "=" * 60)
    print("CALCULATING CLASS WEIGHTS (train.csv ONLY)")
    print("=" * 60)
    cat_weights, pri_weights = compute_class_weights(TRAIN_CSV)
    print("Category Class Weights:")
    for idx, (cat_name, w) in enumerate(zip(CATEGORY_TO_ID.keys(), cat_weights.tolist())):
        print(f"  [{idx:02d}] {cat_name:<32}: {w:.4f}")
    print("\nPriority Class Weights:")
    for idx, (pri_name, w) in enumerate(zip(PRIORITY_TO_ID.keys(), pri_weights.tolist())):
        print(f"  [{idx:02d}] {pri_name:<10}: {w:.4f}")

    # 3. Load data
    tokenizer, train_loader, val_loader, vocab_size = load_data()

    # 4. Create model
    model, device = create_model(vocab_size)

    # Move loss criteria to device with class weights
    cat_criterion = nn.CrossEntropyLoss(weight=cat_weights.to(device))
    pri_criterion = nn.CrossEntropyLoss(weight=pri_weights.to(device))

    # 5. Create optimizer
    optimizer = create_optimizer(model)

    # 6. Resume from checkpoint if requested
    start_epoch = 1
    best_val_loss = float("inf")
    patience_counter = 0

    if args.resume:
        print("\n" + "=" * 60)
        print("RESUMING FROM CHECKPOINT")
        print("=" * 60)

        # Load existing checkpoint
        checkpoint = load_checkpoint(model, optimizer, CHECKPOINT_PATH)

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("val_loss", float("inf"))
        patience_counter = 0

        print(f"Checkpoint epoch: {checkpoint['epoch']}")
        print(f"Resume start epoch: {start_epoch}")
        print(f"Best validation loss restored: {best_val_loss:.4f}")
        print("Model and optimizer states restored.")

    # 7. Model sanity check (before training)
    model_sanity_check(model, train_loader, cat_criterion, pri_criterion, device)

    # 8. Training configuration for checkpoint
    config = {
        "vocab_size": vocab_size,
        "d_model": D_MODEL,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "ff_dim": FF_DIM,
        "max_seq_len": MAX_SEQ_LEN,
        "dropout": DROPOUT,
        "num_categories": NUM_CATEGORIES,
        "num_priorities": NUM_PRIORITIES,
        "pad_id": PAD_ID,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "patience": PATIENCE,
        "seed": SEED,
        "cat_class_weights": cat_weights.tolist(),
        "pri_class_weights": pri_weights.tolist(),
    }

    # 9. Training loop with early stopping
    print("\n" + "=" * 60)
    print("STARTING TRAINING (Step 10)")
    print("=" * 60)

    best_epoch = 0
    best_val_cat_acc = 0.0
    best_val_pri_acc = 0.0
    best_val_cat_f1 = 0.0
    best_val_pri_f1 = 0.0

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        print(f"\nEpoch {epoch:02d}/{MAX_EPOCHS}")

        # Train
        first_batch_check = (epoch == start_epoch)
        train_total_loss, train_cat_loss, train_pri_loss, train_cat_acc, train_pri_acc = \
            train_one_epoch(model, train_loader, optimizer, cat_criterion, pri_criterion, device, epoch, first_batch_check)

        # Validate
        val_total_loss, val_cat_loss, val_pri_loss, val_cat_acc, val_pri_acc, val_cat_f1, val_pri_f1 = \
            validate(model, val_loader, cat_criterion, pri_criterion, device)

        # Print epoch summary
        print(f"Train Loss: {train_total_loss:.4f} | Cat Acc: {train_cat_acc*100:.2f}% | Pri Acc: {train_pri_acc*100:.2f}%")
        print(f"Val Loss:   {val_total_loss:.4f} | Cat Acc: {val_cat_acc*100:.2f}% (Macro F1: {val_cat_f1*100:.2f}%) | Pri Acc: {val_pri_acc*100:.2f}% (Macro F1: {val_pri_f1*100:.2f}%)")

        # Check for improvement (based on validation total loss)
        if val_total_loss < best_val_loss:
            best_val_loss = val_total_loss
            best_val_cat_acc = val_cat_acc
            best_val_pri_acc = val_pri_acc
            best_val_cat_f1 = val_cat_f1
            best_val_pri_f1 = val_pri_f1
            best_epoch = epoch
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, val_total_loss, val_cat_acc, val_pri_acc, val_cat_f1, val_pri_f1, config)
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter}/{PATIENCE} epochs.")

        # Early stopping
        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping triggered after {epoch} epochs (patience={PATIENCE}).")
            break

    # 10. Final summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation category accuracy: {best_val_cat_acc*100:.2f}% (Macro F1: {best_val_cat_f1*100:.2f}%)")
    print(f"Best validation priority accuracy: {best_val_pri_acc*100:.2f}% (Macro F1: {best_val_pri_f1*100:.2f}%)")
    print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()