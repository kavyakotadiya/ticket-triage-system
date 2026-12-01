#!/usr/bin/env python3
"""
Step 1: Data Exploration and Cleaning for Ticket Triage System
==============================================================
This script loads the raw dataset, filters to English tickets,
explores the data, cleans it, and saves a cleaned version.
"""

import pandas as pd
import numpy as np

def main():
    # ============================================================
    # 1. Verify the input dataset exists and load it
    # ============================================================
    input_path = "data/Ticketsdataset.csv"

    print("=" * 60)
    print("STEP 1: VERIFY AND LOAD DATASET")
    print("=" * 60)

    try:
        df = pd.read_csv(input_path)
        print(f"[OK] Successfully loaded: {input_path}")
    except FileNotFoundError:
        print(f"[ERROR] File not found at {input_path}")
        print("STOPPING - dataset missing")
        return

    # Print initial info
    print(f"\nColumn names ({len(df.columns)}):")
    for col in df.columns:
        print(f"  - {col}")

    print(f"\nTotal rows: {len(df)}")
    print(f"\nData types:")
    print(df.dtypes)

    print(f"\nFirst 5 rows:")
    print(df.head().to_string())

    # Expected columns check
    expected_cols = ['subject', 'body', 'answer', 'type', 'queue', 'priority',
                     'language', 'version', 'tag_1', 'tag_2', 'tag_3', 'tag_4',
                     'tag_5', 'tag_6', 'tag_7', 'tag_8']

    actual_cols = list(df.columns)
    if set(actual_cols) != set(expected_cols):
        print("\n⚠ WARNING: Column names differ from expected!")
        print(f"Expected: {expected_cols}")
        print(f"Actual:   {actual_cols}")
        # Continue anyway but note the difference

    original_row_count = len(df)

    # ============================================================
    # 2. Filter to English tickets only
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 2: FILTER TO ENGLISH TICKETS")
    print("=" * 60)

    if 'language' not in df.columns:
        print("[FAIL] ERROR: 'language' column not found!")
        return

    english_mask = df['language'] == 'en'
    df_en = df[english_mask].copy()

    english_count = len(df_en)
    removed_count = original_row_count - english_count

    print(f"Original row count: {original_row_count}")
    print(f"English rows:       {english_count}")
    print(f"Rows removed:       {removed_count}")

    # ============================================================
    # 3. Explore the filtered dataset
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 3: EXPLORE ENGLISH DATASET")
    print("=" * 60)

    # Missing values
    print("\n--- Missing Values ---")
    missing = df_en.isnull().sum()
    print(missing[missing > 0].to_string() if missing.any() else "No missing values")

    # Category distribution (queue column)
    print("\n--- Category Distribution (queue) ---")
    if 'queue' in df_en.columns:
        queue_dist = df_en['queue'].value_counts()
        print(queue_dist.to_string())
        print(f"\nTotal unique categories: {len(queue_dist)}")
    else:
        print("[FAIL] 'queue' column not found!")

    # Priority distribution
    print("\n--- Priority Distribution ---")
    if 'priority' in df_en.columns:
        priority_dist = df_en['priority'].value_counts()
        print(priority_dist.to_string())
        print(f"\nTotal unique priorities: {len(priority_dist)}")
    else:
        print("[FAIL] 'priority' column not found!")

    # Body length statistics
    print("\n--- Body Length Statistics (word count) ---")
    if 'body' in df_en.columns:
        # Handle NaN safely - fill with empty string for word count
        body_words = df_en['body'].fillna('').astype(str).apply(lambda x: len(x.split()))
        avg_words = body_words.mean()
        max_words = body_words.max()
        print(f"Average word count: {avg_words:.1f}")
        print(f"Maximum word count: {max_words}")
        print(f"Minimum word count: {body_words.min()}")
        print(f"Median word count:  {body_words.median():.1f}")
    else:
        print("[FAIL] 'body' column not found!")

    # ============================================================
    # 4. Create combined ticket text column
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 4: CREATE COMBINED TEXT COLUMN")
    print("=" * 60)

    # Fill missing subject/body with empty strings, then combine
    df_en['subject_clean'] = df_en['subject'].fillna('').astype(str)
    df_en['body_clean'] = df_en['body'].fillna('').astype(str)

    # Combine with exactly one space if both exist
    def combine_text(row):
        subj = row['subject_clean'].strip()
        body = row['body_clean'].strip()
        if subj and body:
            return subj + ' ' + body
        elif subj:
            return subj
        elif body:
            return body
        else:
            return ''

    df_en['text'] = df_en.apply(combine_text, axis=1)

    # Show examples
    print("\nExample combined texts:")
    for i, row in df_en.head(3).iterrows():
        print(f"  Row {i}:")
        print(f"    subject: {row['subject']}")
        print(f"    body:    {str(row['body'])[:80]}...")
        print(f"    text:    {row['text'][:100]}...")
        print()

    # ============================================================
    # 5. Prepare target columns
    # ============================================================
    print("=" * 60)
    print("STEP 5: PREPARE TARGET COLUMNS")
    print("=" * 60)

    # Rename queue -> category
    df_en['category'] = df_en['queue']
    print("Renamed 'queue' -> 'category'")

    # Priority stays as priority
    print("Kept 'priority' as target")

    # ============================================================
    # 6. Remove unnecessary columns
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 6: REMOVE UNNECESSARY COLUMNS")
    print("=" * 60)

    cols_to_drop = ['answer', 'version', 'tag_1', 'tag_2', 'tag_3', 'tag_4',
                    'tag_5', 'tag_6', 'tag_7', 'tag_8']

    # Only drop columns that exist
    existing_to_drop = [c for c in cols_to_drop if c in df_en.columns]
    df_en = df_en.drop(columns=existing_to_drop)
    print(f"Dropped columns: {existing_to_drop}")

    # Also drop the temporary clean columns
    df_en = df_en.drop(columns=['subject_clean', 'body_clean'])

    # ============================================================
    # 7. Remove invalid rows
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 7: REMOVE INVALID ROWS")
    print("=" * 60)

    before_clean = len(df_en)

    # Drop rows where text, category, or priority is missing
    df_en = df_en.dropna(subset=['text', 'category', 'priority'])

    # Drop rows where text is empty or whitespace only
    df_en = df_en[df_en['text'].str.strip() != '']

    after_clean = len(df_en)
    removed_invalid = before_clean - after_clean

    print(f"Rows before cleaning: {before_clean}")
    print(f"Rows after cleaning:  {after_clean}")
    print(f"Invalid rows removed: {removed_invalid}")

    # ============================================================
    # 8. Save cleaned dataset
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 8: SAVE CLEANED DATASET")
    print("=" * 60)

    output_path = "data/cleaned.csv"
    df_en.to_csv(output_path, index=False)
    print(f"Saved to: {output_path}")

    # Reload and verify
    print("\nReloading saved CSV...")
    df_reload = pd.read_csv(output_path)
    print(f"Reloaded successfully: {len(df_reload)} rows, {len(df_reload.columns)} columns")

    # ============================================================
    # 9. Final data integrity checks
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 9: DATA INTEGRITY CHECKS")
    print("=" * 60)

    checks = []

    # Check 1: No missing values in text
    check1 = df_reload['text'].isnull().sum() == 0
    checks.append(("No missing values in 'text'", check1))

    # Check 2: No missing values in category
    check2 = df_reload['category'].isnull().sum() == 0
    checks.append(("No missing values in 'category'", check2))

    # Check 3: No missing values in priority
    check3 = df_reload['priority'].isnull().sum() == 0
    checks.append(("No missing values in 'priority'", check3))

    # Check 4: 'answer' is absent
    check4 = 'answer' not in df_reload.columns
    checks.append(("'answer' column absent", check4))

    # Check 5: 'version' is absent
    check5 = 'version' not in df_reload.columns
    checks.append(("'version' column absent", check5))

    # Check 6: All tag_* columns absent
    tag_cols = [c for c in df_reload.columns if c.startswith('tag_')]
    check6 = len(tag_cols) == 0
    checks.append((f"All tag_* columns absent (found: {tag_cols})", check6))

    # Check 7: category contains original queue values
    # We need to verify category values match what queue had
    original_queue_values = set(df_en['queue'].unique()) if 'queue' in df.columns else set()
    # Actually we renamed queue to category, so check that category has same unique values as queue had
    if 'queue' in df.columns:
        original_queue_values = set(df[df['language']=='en']['queue'].dropna().unique())
    category_values = set(df_reload['category'].unique())
    check7 = category_values == original_queue_values
    checks.append((f"'category' contains original 'queue' values", check7))

    # Check 8: priority values not changed
    original_priority_values = set(df[df['language']=='en']['priority'].dropna().unique())
    priority_values = set(df_reload['priority'].unique())
    check8 = priority_values == original_priority_values
    checks.append((f"'priority' values unchanged", check8))

    # Check 9: CSV loads successfully (already done)
    check9 = True
    checks.append(("CSV loads successfully", check9))

    # Check 10: No unexpected duplicate columns
    dup_cols = df_reload.columns[df_reload.columns.duplicated()].tolist()
    check10 = len(dup_cols) == 0
    checks.append((f"No duplicate columns (found: {dup_cols})", check10))

    # Print all checks
    all_pass = True
    for name, result in checks:
        status = "PASS" if result else "FAIL"
        if not result:
            all_pass = False
        print(f"  [{status}] {name}")

    if all_pass:
        print("\n[OK] ALL INTEGRITY CHECKS PASSED")
    else:
        print("\n[FAIL] SOME INTEGRITY CHECKS FAILED")

    # ============================================================
    # 10. Final cleaning report
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 10: FINAL CLEANING REPORT")
    print("=" * 60)

    print(f"\nOriginal row count:        {original_row_count}")
    print(f"English-only row count:    {english_count}")
    print(f"Final cleaned row count:   {after_clean}")
    print(f"Total rows removed:        {original_row_count - after_clean}")

    print(f"\nNumber of category classes: {df_reload['category'].nunique()}")
    print("Category class distribution:")
    print(df_reload['category'].value_counts().to_string())

    print(f"\nNumber of priority classes: {df_reload['priority'].nunique()}")
    print("Priority class distribution:")
    print(df_reload['priority'].value_counts().to_string())

    print(f"\nFinal column names ({len(df_reload.columns)}):")
    for col in df_reload.columns:
        print(f"  - {col}")

    print(f"\nOutput file path: {output_path}")

    print("\n--- Representative Samples (text, category, priority) ---")
    sample_cols = ['text', 'category', 'priority']
    print(df_reload[sample_cols].head(5).to_string())

    # ============================================================
    # Done
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 1 COMPLETE")
    print("=" * 60)
    print("Cleaned dataset ready for Step 2 (Tokenizer)")

if __name__ == "__main__":
    main()