#!/usr/bin/env python3
"""
Step 2: Create Train/Validation/Test Splits for Ticket Triage System
====================================================================
This script loads the cleaned dataset and creates stratified splits
(70% train, 15% val, 15% test) by category.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def main():
    # ============================================================
    # 1. Verify the input
    # ============================================================
    print("=" * 60)
    print("STEP 2: CREATE TRAIN/VALIDATION/TEST SPLITS")
    print("=" * 60)

    input_path = "data/cleaned.csv"

    try:
        df = pd.read_csv(input_path)
        print(f"[OK] Loaded: {input_path}")
    except FileNotFoundError:
        print(f"[ERROR] File not found: {input_path}")
        return

    print(f"\n--- Input Verification ---")
    print(f"Number of rows: {len(df)}")
    print(f"Column names: {list(df.columns)}")

    # Check for missing values in key columns
    key_cols = ['text', 'category', 'priority']
    for col in key_cols:
        missing = df[col].isnull().sum()
        if missing > 0:
            print(f"[FAIL] '{col}' has {missing} missing values!")
            return
        else:
            print(f"[OK] '{col}' has no missing values")

    print(f"\nNumber of category classes: {df['category'].nunique()}")
    print(f"Number of priority classes: {df['priority'].nunique()}")

    print(f"\nCategory distribution:")
    print(df['category'].value_counts().to_string())

    print(f"\nPriority distribution:")
    print(df['priority'].value_counts().to_string())

    # ============================================================
    # 2. Create the splits (stratified by category)
    # ============================================================
    print(f"\n--- Creating Splits (stratified by category, seed=42) ---")

    # First split: 70% train, 30% temp (val + test)
    # Using stratify on category
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df['category']
    )

    # Second split: 50/50 of temp -> 15% val, 15% test
    # Need to stratify by category in temp_df
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df['category']
    )

    print(f"Train:   {len(train_df)} rows ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Val:     {len(val_df)} rows ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Test:    {len(test_df)} rows ({len(test_df)/len(df)*100:.1f}%)")

    # ============================================================
    # 3. Compare priority distribution across splits
    # ============================================================
    print(f"\n--- Priority Distribution Comparison ---")

    def get_pct_dist(series):
        """Return percentage distribution as a formatted string"""
        counts = series.value_counts()
        total = len(series)
        return {k: f"{v} ({v/total*100:.1f}%)" for k, v in counts.items()}

    train_pri_pct = get_pct_dist(train_df['priority'])
    val_pri_pct = get_pct_dist(val_df['priority'])
    test_pri_pct = get_pct_dist(test_df['priority'])

    all_priorities = sorted(set(train_pri_pct.keys()) | set(val_pri_pct.keys()) | set(test_pri_pct.keys()))

    print(f"\n{'Priority':<12} {'Train':<20} {'Val':<20} {'Test':<20}")
    print("-" * 70)
    for p in all_priorities:
        print(f"{p:<12} {train_pri_pct.get(p, '0 (0.0%)'):<20} {val_pri_pct.get(p, '0 (0.0%)'):<20} {test_pri_pct.get(p, '0 (0.0%)'):<20}")

    print(f"\n--- Category Distribution Comparison ---")

    train_cat_pct = get_pct_dist(train_df['category'])
    val_cat_pct = get_pct_dist(val_df['category'])
    test_cat_pct = get_pct_dist(test_df['category'])

    all_categories = sorted(set(train_cat_pct.keys()) | set(val_cat_pct.keys()) | set(test_cat_pct.keys()))

    print(f"\n{'Category':<35} {'Train':<20} {'Val':<20} {'Test':<20}")
    print("-" * 95)
    for c in all_categories:
        print(f"{c:<35} {train_cat_pct.get(c, '0 (0.0%)'):<20} {val_cat_pct.get(c, '0 (0.0%)'):<20} {test_cat_pct.get(c, '0 (0.0%)'):<20}")

    # Check for significant differences in priority
    print(f"\n--- Priority Distribution Check ---")
    priority_issues = []
    for p in all_priorities:
        train_pct = float(train_pri_pct.get(p, '0 (0.0%)').split('(')[1].rstrip('%)'))
        val_pct = float(val_pri_pct.get(p, '0 (0.0%)').split('(')[1].rstrip('%)'))
        test_pct = float(test_pri_pct.get(p, '0 (0.0%)').split('(')[1].rstrip('%)'))
        max_diff = max(abs(train_pct - val_pct), abs(train_pct - test_pct), abs(val_pct - test_pct))
        if max_diff > 2.0:  # More than 2% difference
            priority_issues.append(f"{p}: max diff = {max_diff:.1f}%")

    if priority_issues:
        print("[WARNING] Priority distribution differs significantly across splits:")
        for issue in priority_issues:
            print(f"  - {issue}")
    else:
        print("[OK] Priority distribution is well-balanced across splits (all diffs < 2%)")

    # ============================================================
    # 4. Save the datasets
    # ============================================================
    print(f"\n--- Saving Splits ---")

    train_df.to_csv("data/train.csv", index=False)
    val_df.to_csv("data/val.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    print(f"[OK] Saved: data/train.csv ({len(train_df)} rows)")
    print(f"[OK] Saved: data/val.csv ({len(val_df)} rows)")
    print(f"[OK] Saved: data/test.csv ({len(test_df)} rows)")

    # ============================================================
    # 5. Verify the split
    # ============================================================
    print(f"\n--- Verifying Splits ---")

    # Reload
    train_reload = pd.read_csv("data/train.csv")
    val_reload = pd.read_csv("data/val.csv")
    test_reload = pd.read_csv("data/test.csv")

    print(f"[OK] All three files load successfully")

    # Check total rows
    total_split = len(train_reload) + len(val_reload) + len(test_reload)
    original_count = len(df)
    print(f"Total split rows: {total_split}")
    print(f"Original rows:    {original_count}")
    print(f"Match: {'[OK]' if total_split == original_count else '[FAIL]'}")

    # Check for overlap using text values
    train_texts = set(train_reload['text'])
    val_texts = set(val_reload['text'])
    test_texts = set(test_reload['text'])

    train_val_overlap = train_texts & val_texts
    train_test_overlap = train_texts & test_texts
    val_test_overlap = val_texts & test_texts

    total_overlap = len(train_val_overlap) + len(train_test_overlap) + len(val_test_overlap)
    print(f"\nOverlap check (by text):")
    print(f"  Train-Val overlap:  {len(train_val_overlap)}")
    print(f"  Train-Test overlap: {len(train_test_overlap)}")
    print(f"  Val-Test overlap:   {len(val_test_overlap)}")
    print(f"  Total overlap:      {total_overlap} {'[FAIL]' if total_overlap > 0 else '[OK]'}")

    # Check for duplicates within each split
    train_dups = train_reload.duplicated(subset=['text']).sum()
    val_dups = val_reload.duplicated(subset=['text']).sum()
    test_dups = test_reload.duplicated(subset=['text']).sum()
    print(f"\nDuplicates within splits:")
    print(f"  Train: {train_dups} {'[FAIL]' if train_dups > 0 else '[OK]'}")
    print(f"  Val:   {val_dups} {'[FAIL]' if val_dups > 0 else '[OK]'}")
    print(f"  Test:  {test_dups} {'[FAIL]' if test_dups > 0 else '[OK]'}")

    # Check missing values in each split
    for name, split_df in [("Train", train_reload), ("Val", val_reload), ("Test", test_reload)]:
        for col in key_cols:
            missing = split_df[col].isnull().sum()
            if missing > 0:
                print(f"[FAIL] {name} '{col}' has {missing} missing values!")
            else:
                print(f"[OK] {name} '{col}' has no missing values")

    # Check all category classes present in train (stratification should ensure this)
    original_cats = set(df['category'].unique())
    train_cats = set(train_reload['category'].unique())
    val_cats = set(val_reload['category'].unique())
    test_cats = set(test_reload['category'].unique())

    print(f"\nCategory coverage:")
    print(f"  Original: {len(original_cats)} classes")
    print(f"  Train:    {len(train_cats)} classes {'[OK]' if train_cats == original_cats else '[WARNING - missing: ' + str(original_cats - train_cats) + ']'}")
    print(f"  Val:      {len(val_cats)} classes")
    print(f"  Test:     {len(test_cats)} classes")

    # Check all priority classes present in train
    original_pris = set(df['priority'].unique())
    train_pris = set(train_reload['priority'].unique())
    val_pris = set(val_reload['priority'].unique())
    test_pris = set(test_reload['priority'].unique())

    print(f"\nPriority coverage:")
    print(f"  Original: {len(original_pris)} classes")
    print(f"  Train:    {len(train_pris)} classes {'[OK]' if train_pris == original_pris else '[WARNING - missing: ' + str(original_pris - train_pris) + ']'}")
    print(f"  Val:      {len(val_pris)} classes")
    print(f"  Test:     {len(test_pris)} classes")

    # ============================================================
    # 6. Final Split Report
    # ============================================================
    print(f"\n" + "=" * 60)
    print("FINAL SPLIT REPORT")
    print("=" * 60)

    def format_dist(series):
        counts = series.value_counts().sort_index()
        return ", ".join([f"{k}: {v} ({v/len(series)*100:.1f}%)" for k, v in counts.items()])

    print(f"\nTRAIN")
    print(f"  Rows: {len(train_reload)} ({len(train_reload)/original_count*100:.1f}%)")
    print(f"  Category distribution: {format_dist(train_reload['category'])}")
    print(f"  Priority distribution: {format_dist(train_reload['priority'])}")

    print(f"\nVALIDATION")
    print(f"  Rows: {len(val_reload)} ({len(val_reload)/original_count*100:.1f}%)")
    print(f"  Category distribution: {format_dist(val_reload['category'])}")
    print(f"  Priority distribution: {format_dist(val_reload['priority'])}")

    print(f"\nTEST")
    print(f"  Rows: {len(test_reload)} ({len(test_reload)/original_count*100:.1f}%)")
    print(f"  Category distribution: {format_dist(test_reload['category'])}")
    print(f"  Priority distribution: {format_dist(test_reload['priority'])}")

    print(f"\n--- Summary ---")
    print(f"Total rows across splits: {total_split}")
    print(f"Original cleaned row count: {original_count}")
    print(f"Duplicate/overlap count: {total_overlap}")
    all_checks_pass = (
        total_split == original_count and
        total_overlap == 0 and
        train_dups == 0 and val_dups == 0 and test_dups == 0 and
        train_cats == original_cats and
        train_pris == original_pris
    )
    print(f"All integrity checks passed: {'YES' if all_checks_pass else 'NO'}")

    print(f"\n" + "=" * 60)
    print("STEP 2 COMPLETE")
    print("=" * 60)
    print("Splits ready for Step 3 (Tokenizer) - vocabulary will be built from train.csv only")


if __name__ == "__main__":
    main()