#!/usr/bin/env python3
"""
Final Test Evaluation for Ticket Triage System (Step 8)
=======================================================
Evaluates the best checkpoint on the test set.

Constraints:
- CPU only
- test.csv used ONLY for final evaluation
- No training, no tuning, no vocab rebuilding
"""

import sys
import os
import json
import argparse
from pathlib import Path

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizer import CustomTokenizer
from src.model import (
    TicketTriageModel, 
    CATEGORY_TO_ID, PRIORITY_TO_ID, 
    ID_TO_CATEGORY, ID_TO_PRIORITY,
    CATEGORIES, PRIORITIES,
    NUM_CATEGORIES, NUM_PRIORITIES
)
from src.dataset import create_dataloaders

# ============================================================
# CONFIGURATION
# ============================================================
CHECKPOINT_PATH = "checkpoints/best_model.pt"
TEST_CSV = "data/test.csv"
VOCAB_JSON = "data/vocab.json"
MAX_SEQ_LEN = 100
BATCH_SIZE = 32

REPORTS_DIR = "reports"
RESULTS_JSON = os.path.join(REPORTS_DIR, "test_results.json")
PREDICTIONS_CSV = os.path.join(REPORTS_DIR, "test_predictions.csv")
CAT_CM_PNG = os.path.join(REPORTS_DIR, "category_confusion_matrix.png")
PRI_CM_PNG = os.path.join(REPORTS_DIR, "priority_confusion_matrix.png")
METRICS_PNG = os.path.join(REPORTS_DIR, "task_metrics.png")

def plot_confusion_matrix(cm, classes, title, output_path):
    """Saves a confusion matrix plot using matplotlib."""
    fig, ax = plt.subplots(figsize=(10, 8))
    cax = ax.matshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(cax)

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="left")
    ax.set_yticklabels(classes)
    
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, pad=20)

    # Loop over data dimensions and create text annotations.
    # Only annotate if matrix is relatively small
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_metrics(cat_metrics, pri_metrics, output_path):
    """Optional: Saves a bar chart comparing Accuracy, Macro F1, Weighted F1 for both tasks."""
    labels = ['Accuracy', 'Macro F1', 'Weighted F1']
    cat_vals = [cat_metrics['accuracy'], cat_metrics['macro avg']['f1-score'], cat_metrics['weighted avg']['f1-score']]
    pri_vals = [pri_metrics['accuracy'], pri_metrics['macro avg']['f1-score'], pri_metrics['weighted avg']['f1-score']]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    rects1 = ax.bar(x - width/2, cat_vals, width, label='Category')
    rects2 = ax.bar(x + width/2, pri_vals, width, label='Priority')

    ax.set_ylabel('Score')
    ax.set_title('Test Set Performance by Task')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim([0, 1.0])
    ax.legend()

    # Add text labels on bars
    for rects in [rects1, rects2]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def evaluate():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    print("=" * 70)
    print("STEP 8 — FINAL TEST EVALUATION")
    print("=" * 70)
    
    device = torch.device("cpu")
    print(f"Device: {device}")
    
    # 1. Load Vocabulary and Tokenizer
    tokenizer = CustomTokenizer(max_vocab_size=10000, max_length=MAX_SEQ_LEN)
    tokenizer.load_vocab(VOCAB_JSON)
    vocab_size = len(tokenizer.token_to_id)

    
    # 2. Load Checkpoint Metadata to Instantiate Model
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"ERROR: Checkpoint not found at {CHECKPOINT_PATH}")
        sys.exit(1)
        
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    config = checkpoint["config"]
    
    print("\nCheckpoint Metadata:")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Validation Loss: {checkpoint['val_loss']:.4f}")
    print(f"  Val Category Accuracy: {checkpoint['val_category_accuracy']*100:.2f}%")
    print(f"  Val Priority Accuracy: {checkpoint['val_priority_accuracy']*100:.2f}%")
    
    # Instantiate Model
    model = TicketTriageModel(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        ff_dim=config["ff_dim"],
        max_seq_len=config["max_seq_len"],
        num_categories=config["num_categories"],
        num_priorities=config["num_priorities"],
        dropout=config["dropout"],
        pad_id=config["pad_id"],
    ).to(device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # 3. Load Test Data
    # We only need test_loader, but create_dataloaders requires train/val so we pass dummy or just load it normally.
    # To avoid loading train/val fully just for evaluation, let's create just the test dataloader using dataset directly.
    from src.dataset import TicketDataset
    from torch.utils.data import DataLoader
    
    test_dataset = TicketDataset(TEST_CSV, tokenizer, max_seq_len=MAX_SEQ_LEN)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    test_samples_count = len(test_dataset)
    print(f"\nTest Set Size: {test_samples_count}")
    
    # 4. Evaluation Loop
    all_true_cat = []
    all_pred_cat = []
    all_true_pri = []
    all_pred_pri = []
    all_texts = []
    
    print("\nRunning Evaluation on Test Set...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            input_ids = batch["input_ids"].to(device)
            cat_labels = batch["category_label"].to(device)
            pri_labels = batch["priority_label"].to(device)
            
            outputs = model(input_ids)
            pred_cat = outputs["category_logits"].argmax(dim=-1)
            pred_pri = outputs["priority_logits"].argmax(dim=-1)
            
            all_true_cat.extend(cat_labels.tolist())
            all_pred_cat.extend(pred_cat.tolist())
            all_true_pri.extend(pri_labels.tolist())
            all_pred_pri.extend(pred_pri.tolist())
            
            # Since dataset doesn't return raw text, we'll map it directly from test.csv later
            # because shuffle=False, the order is preserved exactly.
    
    # Retrieve original texts from test.csv
    test_df = pd.read_csv(TEST_CSV).dropna(subset={"text", "category", "priority"})
    all_texts = test_df["text"].tolist()
    
    assert len(all_texts) == test_samples_count, "Text length mismatch with dataset size"
    
    # 5. Calculate Metrics
    print("\nCalculating Metrics...")
    
    cat_accuracy = accuracy_score(all_true_cat, all_pred_cat)
    cat_macro_p = precision_score(all_true_cat, all_pred_cat, average='macro', zero_division=0)
    cat_macro_r = recall_score(all_true_cat, all_pred_cat, average='macro', zero_division=0)
    cat_macro_f1 = f1_score(all_true_cat, all_pred_cat, average='macro', zero_division=0)
    cat_weighted_p = precision_score(all_true_cat, all_pred_cat, average='weighted', zero_division=0)
    cat_weighted_r = recall_score(all_true_cat, all_pred_cat, average='weighted', zero_division=0)
    cat_weighted_f1 = f1_score(all_true_cat, all_pred_cat, average='weighted', zero_division=0)
    
    pri_accuracy = accuracy_score(all_true_pri, all_pred_pri)
    pri_macro_p = precision_score(all_true_pri, all_pred_pri, average='macro', zero_division=0)
    pri_macro_r = recall_score(all_true_pri, all_pred_pri, average='macro', zero_division=0)
    pri_macro_f1 = f1_score(all_true_pri, all_pred_pri, average='macro', zero_division=0)
    pri_weighted_p = precision_score(all_true_pri, all_pred_pri, average='weighted', zero_division=0)
    pri_weighted_r = recall_score(all_true_pri, all_pred_pri, average='weighted', zero_division=0)
    pri_weighted_f1 = f1_score(all_true_pri, all_pred_pri, average='weighted', zero_division=0)
    
    # Classification Reports
    cat_report_dict = classification_report(all_true_cat, all_pred_cat, target_names=CATEGORIES, output_dict=True, zero_division=0)
    pri_report_dict = classification_report(all_true_pri, all_pred_pri, target_names=PRIORITIES, output_dict=True, zero_division=0)
    cat_report_str = classification_report(all_true_cat, all_pred_cat, target_names=CATEGORIES, zero_division=0)
    pri_report_str = classification_report(all_true_pri, all_pred_pri, target_names=PRIORITIES, zero_division=0)
    
    # Confusion Matrices
    cat_cm = confusion_matrix(all_true_cat, all_pred_cat, labels=range(NUM_CATEGORIES))
    pri_cm = confusion_matrix(all_true_pri, all_pred_pri, labels=range(NUM_PRIORITIES))
    
    # Plots
    plot_confusion_matrix(cat_cm, CATEGORIES, "Category Confusion Matrix", CAT_CM_PNG)
    plot_confusion_matrix(pri_cm, PRIORITIES, "Priority Confusion Matrix", PRI_CM_PNG)
    plot_metrics(cat_report_dict, pri_report_dict, METRICS_PNG)
    
    # 6. Save Predictions CSV
    preds_df = pd.DataFrame({
        "text": all_texts,
        "true_category": [ID_TO_CATEGORY[t] for t in all_true_cat],
        "predicted_category": [ID_TO_CATEGORY[p] for p in all_pred_cat],
        "true_priority": [ID_TO_PRIORITY[t] for t in all_true_pri],
        "predicted_priority": [ID_TO_PRIORITY[p] for p in all_pred_pri],
    })
    preds_df.to_csv(PREDICTIONS_CSV, index=False)
    print(f"Saved predictions to {PREDICTIONS_CSV}")
    
    # 7. Save JSON Results
    results = {
        "checkpoint_metadata": {
            "epoch": checkpoint["epoch"],
            "val_loss": checkpoint["val_loss"],
            "val_category_accuracy": checkpoint["val_category_accuracy"],
            "val_priority_accuracy": checkpoint["val_priority_accuracy"]
        },
        "test_sample_count": test_samples_count,
        "category_metrics": {
            "accuracy": cat_accuracy,
            "macro_precision": cat_macro_p,
            "macro_recall": cat_macro_r,
            "macro_f1": cat_macro_f1,
            "weighted_precision": cat_weighted_p,
            "weighted_recall": cat_weighted_r,
            "weighted_f1": cat_weighted_f1
        },
        "priority_metrics": {
            "accuracy": pri_accuracy,
            "macro_precision": pri_macro_p,
            "macro_recall": pri_macro_r,
            "macro_f1": pri_macro_f1,
            "weighted_precision": pri_weighted_p,
            "weighted_recall": pri_weighted_r,
            "weighted_f1": pri_weighted_f1
        },
        "per_class_category": cat_report_dict,
        "per_class_priority": pri_report_dict,
        "category_confusion_matrix": cat_cm.tolist(),
        "priority_confusion_matrix": pri_cm.tolist(),
        "class_mappings": {
            "category": CATEGORY_TO_ID,
            "priority": PRIORITY_TO_ID
        },
        "evaluation_config": {
            "max_seq_len": MAX_SEQ_LEN,
            "batch_size": BATCH_SIZE
        }
    }
    
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Saved results to {RESULTS_JSON}")
    
    # 8. Sanity Checks validation
    sanity_checks = {
        "Test samples evaluated == 2,451": test_samples_count == 2451,
        "Prediction rows == 2,451": len(preds_df) == 2451,
        "No missing predictions": not preds_df.isnull().values.any(),
        "Exactly 10 category classes": len(CATEGORIES) == 10 and cat_cm.shape == (10, 10),
        "Exactly 3 priority classes": len(PRIORITIES) == 3 and pri_cm.shape == (3, 3),
        "Confusion matrix category shape == [10, 10]": cat_cm.shape == (10, 10),
        "Confusion matrix priority shape == [3, 3]": pri_cm.shape == (3, 3),
        "All metrics are finite": np.isfinite(cat_accuracy) and np.isfinite(pri_accuracy),
        "Model is on CPU": str(device) == "cpu",
        "model.eval() was used": not model.training,
        "Vocabulary was loaded, not rebuilt": vocab_size == 4884, # based on Step 7
        "checkpoint remains loadable": os.path.exists(CHECKPOINT_PATH)
    }
    
    print("\n" + "=" * 70)
    print("FINAL TEST PERFORMANCE REPORT")
    print("=" * 70)
    
    print("\nCATEGORY METRICS:")
    print(f"Accuracy:           {cat_accuracy:.4f}")
    print(f"Macro Precision:    {cat_macro_p:.4f}")
    print(f"Macro Recall:       {cat_macro_r:.4f}")
    print(f"Macro F1:           {cat_macro_f1:.4f}")
    print(f"Weighted Precision: {cat_weighted_p:.4f}")
    print(f"Weighted Recall:    {cat_weighted_r:.4f}")
    print(f"Weighted F1:        {cat_weighted_f1:.4f}")
    print("\nCategory Classification Report:")
    print(cat_report_str)
    
    print("\nPRIORITY METRICS:")
    print(f"Accuracy:           {pri_accuracy:.4f}")
    print(f"Macro Precision:    {pri_macro_p:.4f}")
    print(f"Macro Recall:       {pri_macro_r:.4f}")
    print(f"Macro F1:           {pri_macro_f1:.4f}")
    print(f"Weighted Precision: {pri_weighted_p:.4f}")
    print(f"Weighted Recall:    {pri_weighted_r:.4f}")
    print(f"Weighted F1:        {pri_weighted_f1:.4f}")
    print("\nPriority Classification Report:")
    print(pri_report_str)
    
    print("\nSanity Checks:")
    for check, passed in sanity_checks.items():
        print(f" - {check}: {'PASS' if passed else 'FAIL'}")

if __name__ == "__main__":
    evaluate()
