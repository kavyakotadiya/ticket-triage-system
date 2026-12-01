#!/usr/bin/env python3
"""
Manual Attention Visualization for the Ticket Triage Transformer.

This module loads the existing checkpoint and vocabulary, runs a ticket through
the custom Transformer, and captures the manually implemented attention weights
from each encoder layer/head.

Important academic detail:
- Q = XWq
- K = XWk
- V = XWv
- attention_scores = QK^T / sqrt(d_k)
- attention_weights = softmax(attention_scores)
- context = attention_weights @ V

The captured matrix is interpreted as:
    [layer, head, query_token, key_token]

where query_token is the row index and key_token is the column index.
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.tokenizer import CustomTokenizer
from src.model import TicketTriageModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOCAB_JSON = PROJECT_ROOT / "data" / "vocab.json"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "best_model.pt"
ATTENTION_DIR = PROJECT_ROOT / "reports" / "attention"
MAX_SEQ_LEN = 100


def load_model_and_tokenizer():
    """Load the existing trained tokenizer and checkpoint without rebuilding vocab."""
    if not os.path.exists(VOCAB_JSON):
        raise FileNotFoundError(f"Vocabulary file not found: {VOCAB_JSON}")
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    tokenizer = CustomTokenizer(max_vocab_size=10000, max_length=MAX_SEQ_LEN)
    tokenizer.load_vocab(str(VOCAB_JSON))

    device = torch.device("cpu")
    checkpoint = torch.load(str(CHECKPOINT_PATH), map_location=device)
    if "config" not in checkpoint:
        raise KeyError("Checkpoint missing config key")

    cfg = checkpoint["config"]
    model = TicketTriageModel(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        ff_dim=cfg["ff_dim"],
        max_seq_len=cfg["max_seq_len"],
        num_categories=cfg["num_categories"],
        num_priorities=cfg["num_priorities"],
        dropout=cfg["dropout"],
        pad_id=cfg["pad_id"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return tokenizer, model, device, checkpoint["epoch"]


def encode_ticket(text: str, tokenizer: CustomTokenizer):
    """Encode a text string using the existing vocabulary and sequence length."""
    ids = tokenizer.encode(str(text or ""))
    ids = tokenizer.pad_or_truncate(ids, MAX_SEQ_LEN)
    return ids


def get_attention_maps(text: str, tokenizer: CustomTokenizer, model: TicketTriageModel, device: torch.device):
    """Return attention matrices for all layers and heads for a single ticket."""
    ids = encode_ticket(text, tokenizer)
    input_ids = torch.tensor([ids], dtype=torch.long).to(device)
    with torch.no_grad():
        outputs = model(input_ids)
    attention_layers = outputs["attention_weights"]

    if not isinstance(attention_layers, list) or len(attention_layers) == 0:
        raise ValueError("Model did not return attention weights.")

    finite = all(torch.isfinite(layer).all().item() for layer in attention_layers)
    if not finite:
        raise ValueError("Attention weights contain non-finite values.")

    token_labels = [tokenizer.id_to_token.get(i, tokenizer.UNK_TOKEN) for i in ids]
    valid_positions = [idx for idx, token_id in enumerate(ids) if token_id != tokenizer.pad_id]
    filtered_tokens = [token_labels[idx] for idx in valid_positions]

    matrices = []
    for layer_idx, layer_attn in enumerate(attention_layers):
        # layer_attn: [B, num_heads, T, T]
        layer_attn = layer_attn[0].cpu().numpy()  # [H, T, T]
        matrices.append(layer_attn)

    return {
        "input_ids": ids,
        "tokens": token_labels,
        "valid_tokens": filtered_tokens,
        "valid_positions": valid_positions,
        "attention_layers": matrices,
    }


def get_head_attention_matrix(attention_maps, layer_index: int, head_index: int):
    """Return the matrix for one specific [layer, head] position."""
    layer_attn = attention_maps["attention_layers"][layer_index]
    matrix = layer_attn[head_index]
    valid_positions = attention_maps["valid_positions"]
    if len(valid_positions) == 0:
        raise ValueError("No valid tokens were found in the ticket sequence.")
    trimmed = matrix[np.ix_(valid_positions, valid_positions)]
    return trimmed, attention_maps["valid_tokens"]


def get_layer_average_attention(attention_maps, layer_index: int):
    """Average attention across heads for a selected Transformer layer."""
    layer_attn = attention_maps["attention_layers"][layer_index]
    matrix = layer_attn.mean(axis=0)
    valid_positions = attention_maps["valid_positions"]
    trimmed = matrix[np.ix_(valid_positions, valid_positions)]
    return trimmed, attention_maps["valid_tokens"]


def save_heatmap(matrix: np.ndarray, tokens: list, title: str, output_path: str):
    """Save a heatmap to disk and return the file path."""
    ATTENTION_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6, min(12, len(tokens) * 0.45)), max(4, min(8, len(tokens) * 0.32))))

    im = ax.imshow(matrix, cmap="viridis", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Attended / key token")
    ax.set_ylabel("Query token")

    tick_positions = list(range(len(tokens)))
    if len(tokens) > 20:
        step = max(1, len(tokens) // 20)
        tick_positions = list(range(0, len(tokens), step))
        if tick_positions[-1] != len(tokens) - 1:
            tick_positions.append(len(tokens) - 1)

    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels([tokens[i] for i in tick_positions], rotation=90, fontsize=7)
    ax.set_yticklabels([tokens[i] for i in tick_positions], fontsize=7)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_attention_visualization(text: str, tokenizer: CustomTokenizer, model: TicketTriageModel, device: torch.device,
                                     layer_index: int = 0, head_index: int = 0):
    """Generate the selected head heatmap and save it under reports/attention/."""
    attention_maps = get_attention_maps(text, tokenizer, model, device)
    layer_count = len(attention_maps["attention_layers"])
    if layer_index < 0 or layer_index >= layer_count:
        raise ValueError(f"Layer index out of range: {layer_index}")

    head_count = attention_maps["attention_layers"][layer_index].shape[0]
    if head_index < 0 or head_index >= head_count:
        raise ValueError(f"Head index out of range for layer {layer_index}: {head_index}")

    matrix, tokens = get_head_attention_matrix(attention_maps, layer_index, head_index)
    layer_label = f"layer_{layer_index + 1}_head_{head_index + 1}.png"
    output_path = str(ATTENTION_DIR / layer_label)
    save_heatmap(matrix, tokens, f"Transformer Layer {layer_index + 1} / Head {head_index + 1}", output_path)

    avg_matrix, avg_tokens = get_layer_average_attention(attention_maps, layer_index)
    avg_path = str(ATTENTION_DIR / f"layer_{layer_index + 1}_avg_heads.png")
    save_heatmap(avg_matrix, avg_tokens, f"Transformer Layer {layer_index + 1} / Average Across Heads", avg_path)

    return {
        "token_labels": tokens,
        "head_matrix": matrix,
        "avg_matrix": avg_matrix,
        "head_image": output_path,
        "avg_image": avg_path,
        "layer_index": layer_index,
        "head_index": head_index,
    }


if __name__ == "__main__":
    tokenizer, model, device, epoch = load_model_and_tokenizer()
    sample = "Cannot log in to the portal after password reset. Need urgent help."
    result = generate_attention_visualization(sample, tokenizer, model, device, layer_index=0, head_index=0)
    print(f"Saved attention heatmaps:")
    print(f"  head: {result['head_image']}")
    print(f"  avg: {result['avg_image']}")
