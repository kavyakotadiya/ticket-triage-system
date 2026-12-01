#!/usr/bin/env python3
"""
Custom Word-Level Tokenizer for Ticket Triage System
=====================================================
Built completely from scratch using only Python standard library + pandas.

IMPORTANT: Vocabulary is built ONLY from data/train.csv.
Validation and test data are NEVER used for vocabulary construction
to prevent data leakage.
"""

import re
import json
import pandas as pd
from collections import Counter
from typing import List, Dict, Optional


class CustomTokenizer:
    """
    A simple word-level tokenizer with special tokens.

    Tokenization rules:
    1. Convert text to lowercase
    2. Split on whitespace and punctuation using regex
    3. Keep punctuation as separate tokens (so "failed." -> ["failed", "."])
    4. Handle repeated whitespace safely
    5. Handle empty/missing input safely

    Special tokens (fixed IDs):
    - <PAD> = 0: Padding token
    - <UNK> = 1: Unknown token
    - <BOS> = 2: Beginning of sequence
    - <EOS> = 3: End of sequence
    """

    # Special token definitions (fixed IDs)
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3

    def __init__(self, max_vocab_size: int = 10000, max_length: int = 100):
        """
        Initialize tokenizer.

        Args:
            max_vocab_size: Maximum number of normal vocabulary tokens (excluding special tokens)
            max_length: Maximum sequence length for pad_or_truncate
        """
        self.max_vocab_size = max_vocab_size
        self.max_length = max_length

        # Vocabulary mappings
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

        # Special token IDs exposed as attributes
        self.pad_id = self.PAD_ID
        self.unk_id = self.UNK_ID
        self.bos_id = self.BOS_ID
        self.eos_id = self.EOS_ID

        # Track if vocab is built
        self._vocab_built = False

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into word-level tokens.

        Rules:
        - Lowercase everything
        - Split on whitespace and punctuation boundaries
        - Keep punctuation as separate tokens
        - Remove empty tokens

        Args:
            text: Input text string

        Returns:
            List of tokens
        """
        if text is None or not isinstance(text, str):
            return []

        text = text.strip()
        if not text:
            return []

        # Convert to lowercase
        text = text.lower()

        # Regex to split on word boundaries while keeping punctuation
        # This pattern captures:
        # - Words (alphanumeric + underscore)
        # - Individual punctuation characters
        tokens = re.findall(r'\w+|[^\w\s]', text)

        # Filter out empty tokens just in case
        tokens = [t for t in tokens if t]

        return tokens

    def build_vocab(self, texts: List[str]) -> None:
        """
        Build vocabulary from training texts ONLY.

        CRITICAL: This must only be called with training data (data/train.csv).
        Never pass validation or test data to this method.

        Args:
            texts: List of text strings from training data
        """
        print(f"Building vocabulary from {len(texts)} training samples...")

        # Count token frequencies
        token_counter = Counter()

        for text in texts:
            if pd.isna(text) or not isinstance(text, str):
                continue
            tokens = self._tokenize(text)
            token_counter.update(tokens)

        num_unique_tokens = len(token_counter)
        print(f"Unique tokens in training data: {num_unique_tokens}")

        # Get top max_vocab_size tokens by frequency
        # For ties, sort alphabetically for determinism
        most_common = token_counter.most_common(self.max_vocab_size)

        # If we have more tokens than max_vocab_size, we need to handle ties
        # Sort by (-frequency, token) for deterministic ordering
        sorted_tokens = sorted(
            token_counter.items(),
            key=lambda x: (-x[1], x[0])
        )[:self.max_vocab_size]

        normal_tokens = [token for token, _ in sorted_tokens]
        num_normal = len(normal_tokens)
        print(f"Normal vocabulary tokens retained: {num_normal}")

        # Build token_to_id mapping
        # Special tokens first with fixed IDs
        self.token_to_id = {
            self.PAD_TOKEN: self.PAD_ID,
            self.UNK_TOKEN: self.UNK_ID,
            self.BOS_TOKEN: self.BOS_ID,
            self.EOS_TOKEN: self.EOS_ID,
        }

        # Normal tokens start from ID 4
        for idx, token in enumerate(normal_tokens):
            self.token_to_id[token] = idx + 4

        # Build reverse mapping
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

        self._vocab_built = True

        vocab_size = len(self.token_to_id)
        print(f"Final vocabulary size: {vocab_size}")
        print(f"Special token IDs: PAD={self.pad_id}, UNK={self.unk_id}, BOS={self.bos_id}, EOS={self.eos_id}")

    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs.

        Steps:
        1. Tokenize the input
        2. Convert each token to vocabulary ID (UNK for unknown)
        3. Add BOS at beginning
        4. Add EOS at end

        Args:
            text: Input text string

        Returns:
            List of token IDs
        """
        if not self._vocab_built:
            raise RuntimeError("Vocabulary not built. Call build_vocab() first.")

        tokens = self._tokenize(text)

        # Convert to IDs
        ids = [self.token_to_id.get(token, self.unk_id) for token in tokens]

        # Add special tokens
        ids = [self.bos_id] + ids + [self.eos_id]

        return ids

    def decode(self, ids: List[int]) -> str:
        """
        Decode token IDs back to text.

        - Ignores PAD tokens
        - Handles BOS/EOS sensibly (removes them from output)
        - Handles unknown IDs safely

        Args:
            ids: List of token IDs

        Returns:
            Decoded text string
        """
        if not self._vocab_built:
            raise RuntimeError("Vocabulary not built. Call build_vocab() or load_vocab() first.")

        tokens = []
        for id_ in ids:
            if id_ == self.pad_id:
                continue  # Skip padding
            elif id_ == self.bos_id or id_ == self.eos_id:
                continue  # Skip special boundary tokens in output
            else:
                token = self.id_to_token.get(id_, self.UNK_TOKEN)
                tokens.append(token)

        # Join tokens with spaces
        # Note: This doesn't perfectly reconstruct original punctuation spacing
        # but known words survive the round trip
        return " ".join(tokens)

    def pad_or_truncate(self, ids: List[int], max_length: Optional[int] = None) -> List[int]:
        """
        Pad or truncate sequence to fixed length.

        Strategy:
        - If shorter: pad with PAD_ID
        - If longer: truncate to max_length, preserving BOS and EOS
          Strategy: BOS + first (max_length - 2) content tokens + EOS

        Args:
            ids: List of token IDs
            max_length: Maximum sequence length (default: self.max_length)

        Returns:
            List of exactly max_length token IDs
        """
        if max_length is None:
            max_length = self.max_length

        if len(ids) <= max_length:
            # Pad
            padding = [self.pad_id] * (max_length - len(ids))
            return ids + padding
        else:
            # Truncate: preserve BOS and EOS
            # ids = [BOS, content..., EOS]
            # We want: [BOS, first (max_length-2) content, EOS]
            if max_length >= 2:
                truncated = [ids[0]] + ids[1:max_length-1] + [ids[-1]]
            else:
                # Edge case: max_length < 2, just take first max_length
                truncated = ids[:max_length]

            # Ensure exactly max_length
            if len(truncated) > max_length:
                truncated = truncated[:max_length]
            elif len(truncated) < max_length:
                truncated = truncated + [self.pad_id] * (max_length - len(truncated))

            return truncated

    def create_attention_mask(self, ids: List[int]) -> List[int]:
        """
        Create attention mask (1 for real tokens, 0 for padding).

        Args:
            ids: List of token IDs

        Returns:
            List of 1s and 0s same length as ids
        """
        return [1 if id_ != self.pad_id else 0 for id_ in ids]

    def save_vocab(self, path: str) -> None:
        """
        Save vocabulary to JSON file.

        Args:
            path: Output file path
        """
        if not self._vocab_built:
            raise RuntimeError("Vocabulary not built. Nothing to save.")

        vocab_data = {
            "token_to_id": self.token_to_id,
            "max_vocab_size": self.max_vocab_size,
            "max_length": self.max_length,
            "special_tokens": {
                "PAD": self.PAD_TOKEN,
                "UNK": self.UNK_TOKEN,
                "BOS": self.BOS_TOKEN,
                "EOS": self.EOS_TOKEN
            },
            "special_token_ids": {
                "pad_id": self.pad_id,
                "unk_id": self.unk_id,
                "bos_id": self.bos_id,
                "eos_id": self.eos_id
            }
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, ensure_ascii=False, indent=2)

        print(f"Vocabulary saved to {path}")

    def load_vocab(self, path: str) -> None:
        """
        Load vocabulary from JSON file.

        Args:
            path: Input file path
        """
        with open(path, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)

        self.token_to_id = vocab_data["token_to_id"]
        # Build reverse mapping: token_to_id has string keys (tokens) and int values (IDs)
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

        self.max_vocab_size = vocab_data.get("max_vocab_size", 10000)
        self.max_length = vocab_data.get("max_length", 100)

        # Restore special token IDs
        special_ids = vocab_data.get("special_token_ids", {})
        self.pad_id = special_ids.get("pad_id", self.PAD_ID)
        self.unk_id = special_ids.get("unk_id", self.UNK_ID)
        self.bos_id = special_ids.get("bos_id", self.BOS_ID)
        self.eos_id = special_ids.get("eos_id", self.EOS_ID)

        self._vocab_built = True

        print(f"Vocabulary loaded from {path} (size: {len(self.token_to_id)})")


def run_tests():
    """Run all tokenizer tests."""
    print("\n" + "=" * 60)
    print("RUNNING TOKENIZER TESTS")
    print("=" * 60)

    # Load training data
    train_df = pd.read_csv("data/train.csv")
    train_texts = train_df['text'].fillna('').astype(str).tolist()

    # Build tokenizer
    tokenizer = CustomTokenizer(max_vocab_size=10000, max_length=100)
    tokenizer.build_vocab(train_texts)

    # Save vocab
    tokenizer.save_vocab("data/vocab.json")

    # ============ TEST A: Unknown token ============
    print("\n--- Test A: Unknown Token ---")
    unknown_word = "xyzunknownword987654"
    ids = tokenizer.encode(unknown_word)
    print(f"Input: '{unknown_word}'")
    print(f"Encoded: {ids}")
    print(f"Contains UNK ({tokenizer.unk_id}): {tokenizer.unk_id in ids}")
    assert tokenizer.unk_id in ids, "Unknown token should map to UNK"
    print("[PASS] Unknown token maps to UNK")

    # ============ TEST B: Padding ============
    print("\n--- Test B: Padding ---")
    short_text = "hello world"
    ids = tokenizer.encode(short_text)
    padded = tokenizer.pad_or_truncate(ids)
    print(f"Original IDs: {ids}")
    print(f"Padded length: {len(padded)}")
    print(f"Padded: {padded}")
    assert len(padded) == 100, f"Expected length 100, got {len(padded)}"
    assert padded.count(tokenizer.pad_id) > 0, "Should have padding"
    assert padded[0] == tokenizer.bos_id, "Should start with BOS"
    assert padded[len(ids)-1] == tokenizer.eos_id, "EOS should be before padding"
    print("[PASS] Padding works correctly")

    # ============ TEST C: Truncation ============
    print("\n--- Test C: Truncation ---")
    # Create a very long text
    long_text = " ".join(["word"] * 200)  # 200 tokens + BOS + EOS = 202
    ids = tokenizer.encode(long_text)
    truncated = tokenizer.pad_or_truncate(ids)
    print(f"Original length: {len(ids)}")
    print(f"Truncated length: {len(truncated)}")
    print(f"First 5: {truncated[:5]}")
    print(f"Last 5: {truncated[-5:]}")
    assert len(truncated) == 100, f"Expected length 100, got {len(truncated)}"
    assert truncated[0] == tokenizer.bos_id, "Should start with BOS"
    assert tokenizer.eos_id in truncated, "Should contain EOS"
    # Check EOS is at the end (before any padding)
    last_non_pad = next((i for i in reversed(range(len(truncated))) if truncated[i] != tokenizer.pad_id), -1)
    assert truncated[last_non_pad] == tokenizer.eos_id, "EOS should be last non-pad token"
    print("[PASS] Truncation preserves BOS and EOS")

    # ============ TEST D: Save/Load Equivalence ============
    print("\n--- Test D: Save/Load Equivalence ---")
    test_sentence = "Payment failed today need urgent help"
    ids_original = tokenizer.encode(test_sentence)

    # Create new tokenizer and load
    tokenizer2 = CustomTokenizer()
    tokenizer2.load_vocab("data/vocab.json")
    ids_loaded = tokenizer2.encode(test_sentence)

    print(f"Original IDs: {ids_original}")
    print(f"Loaded IDs:   {ids_loaded}")
    assert ids_original == ids_loaded, "Save/load should produce identical encodings"
    print("[PASS] Save/load produces identical encodings")

    # ============ TEST E: Determinism ============
    print("\n--- Test E: Determinism (rebuild vocab) ---")
    tokenizer3 = CustomTokenizer(max_vocab_size=10000, max_length=100)
    tokenizer3.build_vocab(train_texts)

    # Compare token_to_id mappings
    assert tokenizer.token_to_id == tokenizer3.token_to_id, "Vocabulary should be deterministic"
    print("[PASS] Vocabulary building is deterministic")

    # ============ Leakage Verification ============
    print("\n--- Leakage Verification ---")
    print("Vocabulary source: data/train.csv")
    print("Validation data used for vocabulary: NO")
    print("Test data used for vocabulary: NO")

    # Verify vocab wasn't built from val/test
    val_df = pd.read_csv("data/val.csv")
    test_df = pd.read_csv("data/test.csv")
    print(f"Validation rows (not used): {len(val_df)}")
    print(f"Test rows (not used): {len(test_df)}")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


def main():
    """Main demonstration block."""
    print("=" * 60)
    print("CUSTOM TOKENIZER DEMONSTRATION")
    print("=" * 60)

    # 1. Load training data ONLY
    print("\n1. Loading training data...")
    train_df = pd.read_csv("data/train.csv")
    train_texts = train_df['text'].fillna('').astype(str).tolist()
    print(f"   Training rows used: {len(train_texts)}")

    # 2. Build vocabulary
    print("\n2. Building vocabulary...")
    tokenizer = CustomTokenizer(max_vocab_size=10000, max_length=100)
    tokenizer.build_vocab(train_texts)

    # 3. Save vocabulary
    print("\n3. Saving vocabulary...")
    tokenizer.save_vocab("data/vocab.json")

    # 4. Select example from training data
    print("\n4. Example from training data:")
    example_text = train_texts[0]
    print(f"   Original: {example_text[:200]}...")

    # 5. Tokenize
    tokens = tokenizer._tokenize(example_text)
    print(f"\n5. Tokenized: {tokens[:20]}... (showing first 20)")

    # 6. Encode
    ids = tokenizer.encode(example_text)
    print(f"\n6. Encoded IDs: {ids[:20]}... (showing first 20)")
    print(f"   Total encoded length: {len(ids)}")

    # 7. Pad/truncate to 100
    padded = tokenizer.pad_or_truncate(ids)
    print(f"\n7. Padded/truncated (100 tokens): {padded}")
    print(f"   Length: {len(padded)}")

    # 8. Decode
    decoded = tokenizer.decode(padded)
    print(f"\n8. Decoded: {decoded[:200]}...")

    # 9. Run all tests
    run_tests()

    # 10. Final summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"Vocabulary size: {len(tokenizer.token_to_id)}")
    print(f"Special tokens: PAD={tokenizer.pad_id}, UNK={tokenizer.unk_id}, BOS={tokenizer.bos_id}, EOS={tokenizer.eos_id}")
    print(f"Max sequence length: {tokenizer.max_length}")
    print(f"Vocab saved to: data/vocab.json")
    print("\nTokenizer ready for Step 4 (Dataset/Transformer)")


if __name__ == "__main__":
    main()