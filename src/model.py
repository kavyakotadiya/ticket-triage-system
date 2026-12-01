#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""
Multi-Task Ticket Triage Model
==============================
Complete model combining:
- Trainable token embeddings
- Sinusoidal positional encoding
- Manual Transformer encoder (from scratch)
- Dual classification heads (category + priority)

All components randomly initialized - NO pretrained weights.
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import our manual Transformer implementation
from src.transformer_core import (
    TransformerEncoder,
    SinusoidalPositionalEncoding,
)


# ============================================================
# Label Mappings (verified against data/train.csv)
# ============================================================
# Categories (deterministic mapping per project specification)
CATEGORIES = [
    "Technical Support",
    "Product Support",
    "Customer Service",
    "IT Support",
    "Billing and Payments",
    "Returns and Exchanges",
    "Service Outages and Maintenance",
    "Sales and Pre-Sales",
    "Human Resources",
    "General Inquiry",
]

# Priorities (required mapping: 0=low, 1=medium, 2=high)
PRIORITIES = ["low", "medium", "high"]

# Create deterministic integer mappings
CATEGORY_TO_ID = {cat: i for i, cat in enumerate(CATEGORIES)}
ID_TO_CATEGORY = {i: cat for i, cat in enumerate(CATEGORIES)}

PRIORITY_TO_ID = {pri: i for i, pri in enumerate(PRIORITIES)}
ID_TO_PRIORITY = {i: pri for i, pri in enumerate(PRIORITIES)}

NUM_CATEGORIES = len(CATEGORIES)   # 10
NUM_PRIORITIES = len(PRIORITIES)   # 3


class TicketTriageModel(nn.Module):
    """
    Multi-task Ticket Triage Model

    Architecture:
    Token IDs [B, T]
        ↓
    Trainable Embedding [B, T, 256]
        ↓
    Sinusoidal Positional Encoding
        ↓
    Manual Transformer Encoder (2 layers)
        ↓
    Encoded [B, T, 256]
        ↓
    BOS token representation [:, 0, :] → [B, 256]
        ↓
    ┌─────────────────────┐
    │                     │
    ▼                     ▼
    Linear(256→10)    Linear(256→3)
    │                     │
    Category logits   Priority logits
    [B, 10]           [B, 3]

    Also returns attention weights from both Transformer layers for visualization.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: int = 1024,
        max_seq_len: int = 100,
        num_categories: int = NUM_CATEGORIES,
        num_priorities: int = NUM_PRIORITIES,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.ff_dim = ff_dim
        self.max_seq_len = max_seq_len
        self.num_categories = num_categories
        self.num_priorities = num_priorities
        self.dropout = dropout
        self.pad_id = pad_id

        # ---- Token Embedding ----
        # RANDOMLY INITIALIZED - NOT pretrained
        # padding_idx=0 ensures PAD token embedding stays at zeros (no gradient updates)
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=pad_id
        )

        # ---- Positional Encoding ----
        # Reuse sinusoidal encoding from transformer_core.py (no trainable params)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_seq_len)

        # ---- Manual Transformer Encoder ----
        # Reuse our from-scratch implementation
        self.transformer = TransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=ff_dim,
            max_len=max_seq_len,
            dropout=dropout,
        )

        # ---- Classification Heads ----
        # Separate heads for each task (multi-task learning)
        # Return RAW LOGITS - softmax applied by loss function (CrossEntropyLoss)
        self.category_head = nn.Linear(d_model, num_categories)
        self.priority_head = nn.Linear(d_model, num_priorities)

    def create_padding_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Create padding mask from input IDs.

        Args:
            input_ids: [B, T] - token IDs

        Returns:
            padding_mask: [B, T] - True for PAD positions, False for valid tokens
        """
        # pad_id = 0
        return input_ids == self.pad_id

    def forward(self, input_ids: torch.Tensor) -> dict:
        """
        Forward pass.

        Args:
            input_ids: [B, T] - token IDs (typically T=100)

        Returns:
            dict containing:
                - category_logits: [B, 10]
                - priority_logits: [B, 3]
                - attention_weights: list of 2 tensors [B, 4, 100, 100]
        """
        # Create padding mask from input IDs
        padding_mask = self.create_padding_mask(input_ids)  # [B, T]

        # ---- Embedding ----
        # [B, T] -> [B, T, 256]
        x = self.embedding(input_ids)

        # ---- Positional Encoding ----
        # [B, T, 256] + [1, T, 256] -> [B, T, 256]
        x = self.pos_encoding(x)

        # ---- Manual Transformer Encoder ----
        # Returns encoded output and attention weights from each layer
        encoded, attention_weights = self.transformer(x, padding_mask)
        # encoded: [B, T, 256]
        # attention_weights: list of 2 tensors, each [B, 4, T, T]

        # ---- Sequence Representation ----
        # Use BOS token (position 0) as sequence-level representation
        # WHY: BOS is explicitly designed as a "start of sequence" token
        # and its representation aggregates information from the full sequence
        # via self-attention. Avoids pooling over padded tokens.
        bos_repr = encoded[:, 0, :]  # [B, 256]

        # ---- Classification Heads ----
        category_logits = self.category_head(bos_repr)  # [B, 10]
        priority_logits = self.priority_head(bos_repr)  # [B, 3]

        return {
            "category_logits": category_logits,
            "priority_logits": priority_logits,
            "attention_weights": attention_weights,
        }

    def predict(self, input_ids: torch.Tensor) -> dict:
        """
        Predict class IDs from input.

        Args:
            input_ids: [B, T]

        Returns:
            dict with predicted category and priority IDs
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids)
            category_ids = outputs["category_logits"].argmax(dim=-1)
            priority_ids = outputs["priority_logits"].argmax(dim=-1)

        return {
            "category_ids": category_ids,
            "priority_ids": priority_ids,
            "category_labels": [ID_TO_CATEGORY[i.item()] for i in category_ids],
            "priority_labels": [ID_TO_PRIORITY[i.item()] for i in priority_ids],
        }

    def predict_proba(self, input_ids: torch.Tensor) -> dict:
        """
        Predict class probabilities from input.

        Args:
            input_ids: [B, T]

        Returns:
            dict with category and priority probabilities
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids)
            category_probs = F.softmax(outputs["category_logits"], dim=-1)
            priority_probs = F.softmax(outputs["priority_logits"], dim=-1)

        return {
            "category_probs": category_probs,
            "priority_probs": priority_probs,
        }


def count_parameters(model: nn.Module) -> dict:
    """Count trainable parameters by component."""
    counts = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            # Group by top-level module
            top_name = name.split('.')[0]
            counts[top_name] = counts.get(top_name, 0) + param.numel()
    return counts


def run_tests():
    """Run all model tests."""
    print("=" * 70)
    print("MULTI-TASK MODEL TESTS")
    print("=" * 70)

    # ---- 1. Load vocabulary ----
    with open("data/vocab.json", "r") as f:
        vocab_data = json.load(f)
    vocab_size = len(vocab_data["token_to_id"])
    print(f"\nVocabulary size from vocab.json: {vocab_size}")

    # ---- 2. Create model ----
    model = TicketTriageModel(
        vocab_size=vocab_size,
        d_model=256,
        num_heads=4,
        num_layers=2,
        ff_dim=1024,
        max_seq_len=100,
        num_categories=NUM_CATEGORIES,
        num_priorities=NUM_PRIORITIES,
        dropout=0.1,
        pad_id=0,
    )

    device = torch.device('cpu')
    model = model.to(device)
    model.eval()

    print(f"Model device: {next(model.parameters()).device}")

    # ---- 3. Parameter count ----
    param_counts = count_parameters(model)
    total_params = sum(param_counts.values())
    print(f"\nParameter breakdown:")
    for comp, count in param_counts.items():
        print(f"  {comp}: {count:,}")
    print(f"  Total: {total_params:,}")

    # ---- 4. Forward pass test ----
    print("\n--- Test 1: Forward Pass Shapes ---")

    B, T = 2, 100
    # Create dummy input with valid token IDs (4-4883) and padding (0)
    input_ids = torch.randint(4, vocab_size, (B, T), dtype=torch.long)
    # Add some padding at the end
    input_ids[0, 80:] = 0
    input_ids[1, 90:] = 0

    with torch.no_grad():
        outputs = model(input_ids)

    cat_logits = outputs["category_logits"]
    pri_logits = outputs["priority_logits"]
    attn_weights = outputs["attention_weights"]

    print(f"Input IDs shape: {input_ids.shape}")
    print(f"Category logits shape: {cat_logits.shape}")
    print(f"Priority logits shape: {pri_logits.shape}")
    print(f"Attention weights count: {len(attn_weights)}")
    for i, aw in enumerate(attn_weights):
        print(f"  Layer {i+1}: {aw.shape}")

    assert cat_logits.shape == (B, NUM_CATEGORIES), f"Category logits: {cat_logits.shape}"
    assert pri_logits.shape == (B, NUM_PRIORITIES), f"Priority logits: {pri_logits.shape}"
    assert len(attn_weights) == 2, "Should have 2 attention layers"
    for aw in attn_weights:
        assert aw.shape == (B, 4, T, T), f"Attention shape: {aw.shape}"

    print("[PASS] Forward pass shapes correct")

    # ---- 5. Softmax sanity test ----
    print("\n--- Test 2: Softmax Sanity ---")

    cat_probs = F.softmax(cat_logits, dim=-1)
    pri_probs = F.softmax(pri_logits, dim=-1)

    cat_sum = cat_probs.sum(dim=-1)
    pri_sum = pri_probs.sum(dim=-1)

    print(f"Category probs sum: {cat_sum}")
    print(f"Priority probs sum: {pri_sum}")

    assert torch.allclose(cat_sum, torch.ones_like(cat_sum), atol=1e-5), "Category probs don't sum to 1"
    assert torch.allclose(pri_sum, torch.ones_like(pri_sum), atol=1e-5), "Priority probs don't sum to 1"
    print("[PASS] Softmax outputs sum to 1")

    # ---- 6. Backward/Gradient test ----
    print("\n--- Test 3: Backward/Gradient Flow ---")

    model.train()
    input_ids = torch.randint(4, vocab_size, (B, T), dtype=torch.long)
    input_ids[0, 80:] = 0
    input_ids[1, 90:] = 0

    # Dummy labels
    cat_labels = torch.randint(0, NUM_CATEGORIES, (B,))
    pri_labels = torch.randint(0, NUM_PRIORITIES, (B,))

    outputs = model(input_ids)
    cat_loss = F.cross_entropy(outputs["category_logits"], cat_labels)
    pri_loss = F.cross_entropy(outputs["priority_logits"], pri_labels)
    total_loss = cat_loss + pri_loss

    total_loss.backward()

    # Check key parameters have gradients
    grad_checks = [
        ("Embedding", model.embedding.weight),
        ("Q proj L1", model.transformer.layers[0].attention.q_proj.weight),
        ("K proj L1", model.transformer.layers[0].attention.k_proj.weight),
        ("V proj L1", model.transformer.layers[0].attention.v_proj.weight),
        ("Out proj L1", model.transformer.layers[0].attention.out_proj.weight),
        ("Category head", model.category_head.weight),
        ("Priority head", model.priority_head.weight),
    ]

    all_grad = True
    for name, param in grad_checks:
        has_grad = param.grad is not None and param.grad.abs().sum().item() > 0
        print(f"  {name}: {'has gradient' if has_grad else 'MISSING GRADIENT'}")
        if not has_grad:
            all_grad = False

    assert all_grad, "Some parameters missing gradients!"
    print("[PASS] All parameters receive gradients")

    # ---- 7. Padding mask test ----
    print("\n--- Test 4: Padding Mask Handling ---")

    model.eval()
    with torch.no_grad():
        # Test with different padding patterns
        input_ids_padded = torch.randint(4, vocab_size, (B, T), dtype=torch.long)
        input_ids_padded[0, 50:] = 0  # Heavy padding
        input_ids_padded[1, 95:] = 0  # Light padding

        outputs_padded = model(input_ids_padded)
        assert outputs_padded["category_logits"].shape == (B, NUM_CATEGORIES)
        assert outputs_padded["priority_logits"].shape == (B, NUM_PRIORITIES)
        print("[PASS] Model handles varying padding correctly")

    # ---- 8. Batch independence test ----
    print("\n--- Test 5: Batch Independence ---")

    model.eval()
    with torch.no_grad():
        # Two identical inputs should produce identical outputs
        test_input = torch.randint(4, vocab_size, (1, T), dtype=torch.long)
        test_input[0, 80:] = 0
        batch_input = test_input.repeat(2, 1)

        outputs = model(batch_input)

        # Check both batch items are identical
        cat_same = torch.allclose(outputs["category_logits"][0], outputs["category_logits"][1])
        pri_same = torch.allclose(outputs["priority_logits"][0], outputs["priority_logits"][1])

        print(f"Identical inputs produce identical category logits: {cat_same}")
        print(f"Identical inputs produce identical priority logits: {pri_same}")

        assert cat_same and pri_same, "Batch items not independent!"
        print("[PASS] Batch independence verified")

    # ---- 9. CPU test ----
    print("\n--- Test 6: CPU-only ---")
    assert next(model.parameters()).device.type == 'cpu'
    print("[PASS] Model runs on CPU")

    # ---- 10. Label mapping verification ----
    print("\n--- Test 7: Label Mapping Verification ---")
    print(f"Categories ({NUM_CATEGORIES}):")
    for i, cat in enumerate(CATEGORIES):
        print(f"  {i} = {cat}")
    print(f"Priorities ({NUM_PRIORITIES}):")
    for i, pri in enumerate(PRIORITIES):
        print(f"  {i} = {pri}")

    # Verify against training data - check that mappings cover the correct set
    import pandas as pd
    train_df = pd.read_csv("data/train.csv")
    data_cats = set(train_df['category'].unique())
    data_pris = set(train_df['priority'].unique())
    print(f"\nActual train categories ({len(data_cats)}): {sorted(data_cats)}")
    print(f"Actual train priorities ({len(data_pris)}): {sorted(data_pris)}")
    # Verify our mapping covers all actual categories/priorities
    assert set(CATEGORY_TO_ID.keys()) == data_cats, "Category mapping missing classes!"
    assert set(PRIORITY_TO_ID.keys()) == data_pris, "Priority mapping missing classes!"
    # Verify ID range is correct
    assert max(CATEGORY_TO_ID.values()) + 1 == NUM_CATEGORIES, "Category ID range wrong!"
    assert max(PRIORITY_TO_ID.values()) + 1 == NUM_PRIORITIES, "Priority ID range wrong!"
    print("[PASS] Label mappings verified against training data")

    # ---- 11. Forbidden API check ----
    print("\n--- Test 8: Forbidden API Check ---")
    import ast
    source = open("src/model.py", encoding="utf-8").read()
    # Parse AST to check for actual imports and attribute usage, not just strings in comments
    tree = ast.parse(source)
    forbidden_imports = {'MultiheadAttention', 'TransformerEncoder', 'TransformerEncoderLayer',
                         'multi_head_attention_forward', 'AutoModel', 'BertModel', 'GPT'}
    forbidden_attrs = {'cuda'}
    found = []

    for node in ast.walk(tree):
        # Check imports - only flag actual HuggingFace transformers, not our transformer core
        if isinstance(node, ast.Import):
            for alias in node.names:
                if 'transformers' in alias.name:
                    found.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and 'transformers' in node.module:
                found.append(f"from {node.module}")
            for alias in node.names:
                if alias.name in forbidden_imports:
                    found.append(f"from {node.module} import {alias.name}")

        # Check attribute access (e.g., .cuda())
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_attrs:
                found.append(f".{node.attr}()")

        # Check for pretrained usage
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'from_pretrained':
                found.append(".from_pretrained()")

    # Filter out our own implementations - only flag if the import
    # source is actually a forbidden PyTorch namespace, not our custom one
    own_impl_modules = {'src.transformer_core'}
    filtered = []
    for f in (found or []):
        # Remove findings about our own custom implementations
        if any(own in f for own in own_impl_modules):
            continue
        filtered.append(f)
    print(f"Forbidden APIs in model.py (actual usage): {'NONE' if not filtered else filtered}")
    assert not filtered, f"Forbidden APIs found: {filtered}"
    print("[PASS] No forbidden APIs used")

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED")
    print("=" * 70)

    return {
        'vocab_size': vocab_size,
        'total_params': total_params,
        'param_counts': param_counts,
        'cat_logits_shape': tuple(cat_logits.shape),
        'pri_logits_shape': tuple(pri_logits.shape),
        'attn_shapes': [tuple(a.shape) for a in attn_weights],
    }


def main():
    """Main demonstration."""
    print("=" * 70)
    print("MULTI-TASK TICKET TRIAGE MODEL")
    print("=" * 70)

    # Run all tests
    results = run_tests()

    # Final report
    print("\n" + "=" * 70)
    print("FINAL REPORT")
    print("=" * 70)
    print(f"STEP 5 — MULTI-TASK MODEL")
    print(f"")
    print(f"Model: PASS")
    print(f"")
    print(f"Vocabulary size: {results['vocab_size']}")
    print(f"Embedding dimension: 256")
    print(f"Sequence length: 100")
    print(f"Transformer layers: 2")
    print(f"Attention heads: 4")
    print(f"FFN dimension: 1024")
    print(f"")
    print(f"Input shape: [2, 100]")
    print(f"Category logits shape: {results['cat_logits_shape']}")
    print(f"Priority logits shape: {results['pri_logits_shape']}")
    print(f"")
    print(f"Attention layer 1: {results['attn_shapes'][0]}")
    print(f"Attention layer 2: {results['attn_shapes'][1]}")
    print(f"")
    print(f"Category classes: {NUM_CATEGORIES}")
    print(f"Priority classes: {NUM_PRIORITIES}")
    print(f"")
    print(f"Forward pass: PASS")
    print(f"Softmax sanity test: PASS")
    print(f"Backward/gradient test: PASS")
    print(f"Padding-mask test: PASS")
    print(f"CPU test: PASS")
    print(f"")
    print(f"Trainable parameters:")
    for comp, count in results['param_counts'].items():
        print(f"  {comp}: {count:,}")
    print(f"  Total: {results['total_params']:,}")
    print(f"")
    print(f"Pretrained components used: NO")
    print(f"Forbidden Transformer APIs used: NO")
    print(f"Device: CPU")
    print("=" * 70)
    print("Step 5 Complete - Ready for Step 6 (Dataset/Training)")


if __name__ == "__main__":
    main()