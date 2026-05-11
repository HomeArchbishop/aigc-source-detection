"""
Main training script for AIGC text source model classification.
Uses character-level n-gram TF-IDF + LinearSVC.

Data split is by prompt_id to prevent leakage.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from utils import ensure_dir, plot_confusion_matrix, read_jsonl, save_json


def remove_format(text):
    """Remove markdown formatting for robustness experiment."""
    import re

    # Remove headers (# ## ###)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold (**text**)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    # Remove list markers (- * 1. 2.)
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+[\.\)]\s+", "", text, flags=re.MULTILINE)
    # Compress multiple newlines to single newline
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Compress multiple spaces
    text = re.sub(r"[ ]{2,}", " ", text)
    # Remove leading/trailing whitespace per line
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def main():
    parser = argparse.ArgumentParser(description="Train AIGC source classifier")
    parser.add_argument("--data", required=True, help="Path to JSONL dataset")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max-features", type=int, default=50000, help="Max TF-IDF features")
    parser.add_argument("--min-df", type=int, default=2, help="Min document frequency")
    parser.add_argument("--ngram-min", type=int, default=2, help="Min n-gram size")
    parser.add_argument("--ngram-max", type=int, default=5, help="Max n-gram size")
    parser.add_argument("--C", type=float, default=1.0, help="LinearSVC regularization")
    parser.add_argument("--class-weight", type=str, default=None, help="Class weight (balanced or None)")
    parser.add_argument("--remove-format", action="store_true", help="Remove formatting for robustness experiment")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    args = parser.parse_args()

    # Handle class_weight
    class_weight = None if args.class_weight in (None, "None", "null", "none") else args.class_weight

    ensure_dir(args.out)

    # ============================================================
    # Step 1: Load data
    # ============================================================
    print("=" * 60)
    print("Step 1: Loading data...")
    df = read_jsonl(args.data)
    required_cols = ["id", "prompt_id", "prompt", "model", "text"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Drop empty text
    df = df.dropna(subset=["text", "model", "prompt_id"])
    df = df[df["text"].str.strip() != ""]
    print(f"Loaded {len(df)} samples after cleaning.")

    # ============================================================
    # Step 2: Basic data check
    # ============================================================
    print("\n" + "=" * 60)
    print("Step 2: Data overview")
    n_total = len(df)
    model_types = sorted(df["model"].unique().tolist())
    n_classes = len(model_types)
    print(f"Total samples: {n_total}")
    print(f"Model classes ({n_classes}): {model_types}")
    for m in model_types:
        print(f"  {m}: {int((df['model'] == m).sum())} samples")
    print(f"Prompt count: {df['prompt_id'].nunique()}")
    text_lengths = df["text"].apply(len)
    print(f"Text length - mean: {text_lengths.mean():.1f}, median: {text_lengths.median():.0f}, "
          f"min: {text_lengths.min()}, max: {text_lengths.max()}")

    # ============================================================
    # Optional: Remove formatting
    # ============================================================
    if args.remove_format:
        print("\n" + "=" * 60)
        print("Removing text formatting...")
        df["text"] = df["text"].apply(remove_format)
        # Drop texts that became empty after format removal
        df = df[df["text"].str.strip() != ""]
        print(f"After format removal: {len(df)} samples remaining.")

    # ============================================================
    # Step 3: Split by prompt_id
    # ============================================================
    print("\n" + "=" * 60)
    print("Step 3: Splitting data by prompt_id...")
    prompt_ids = df["prompt_id"].drop_duplicates().tolist()
    rng = random.Random(args.seed)
    rng.shuffle(prompt_ids)

    n = len(prompt_ids)
    n_train = int(n * args.train_ratio)
    n_valid = int(n * args.valid_ratio)

    train_prompts = set(prompt_ids[:n_train])
    valid_prompts = set(prompt_ids[n_train : n_train + n_valid])
    test_prompts = set(prompt_ids[n_train + n_valid :])

    # Verify no overlap
    assert train_prompts & valid_prompts == set(), "Overlap between train and valid!"
    assert train_prompts & test_prompts == set(), "Overlap between train and test!"
    assert valid_prompts & test_prompts == set(), "Overlap between valid and test!"

    train_df = df[df["prompt_id"].isin(train_prompts)].copy()
    valid_df = df[df["prompt_id"].isin(valid_prompts)].copy()
    test_df = df[df["prompt_id"].isin(test_prompts)].copy()

    train_df["split"] = "train"
    valid_df["split"] = "valid"
    test_df["split"] = "test"

    print(f"Train: {len(train_df)} samples, {len(train_prompts)} prompts")
    print(f"Valid: {len(valid_df)} samples, {len(valid_prompts)} prompts")
    print(f"Test:  {len(test_df)} samples, {len(test_prompts)} prompts")

    # ============================================================
    # Build label mapping
    # ============================================================
    label_to_model = dict(enumerate(model_types))
    model_to_label = {v: k for k, v in label_to_model.items()}
    save_json(label_to_model, f"{args.out}/label_mapping.json")

    y_train = train_df["model"].map(model_to_label).values
    y_valid = valid_df["model"].map(model_to_label).values
    y_test = test_df["model"].map(model_to_label).values
    X_train = train_df["text"].values
    X_valid = valid_df["text"].values
    X_test = test_df["text"].values

    # ============================================================
    # Save split info
    # ============================================================
    split_info = {
        "train_size": int(len(train_df)),
        "valid_size": int(len(valid_df)),
        "test_size": int(len(test_df)),
        "train_prompt_count": len(train_prompts),
        "valid_prompt_count": len(valid_prompts),
        "test_prompt_count": len(test_prompts),
        "model_distribution_train": {m: int((train_df["model"] == m).sum()) for m in model_types},
        "model_distribution_valid": {m: int((valid_df["model"] == m).sum()) for m in model_types},
        "model_distribution_test": {m: int((test_df["model"] == m).sum()) for m in model_types},
    }
    save_json(split_info, f"{args.out}/split_info.json")

    # Save split CSVs
    cols_to_save = ["id", "prompt_id", "prompt", "model", "text", "split"]
    train_df[cols_to_save].to_csv(f"{args.out}/train_data.csv", index=False, encoding="utf-8")
    valid_df[cols_to_save].to_csv(f"{args.out}/valid_data.csv", index=False, encoding="utf-8")
    test_df[cols_to_save].to_csv(f"{args.out}/test_data.csv", index=False, encoding="utf-8")

    # ============================================================
    # Save config
    # ============================================================
    config = {
        "data_path": args.data,
        "random_seed": args.seed,
        "split_method": "group_by_prompt_id",
        "train_ratio": args.train_ratio,
        "valid_ratio": args.valid_ratio,
        "test_ratio": round(1 - args.train_ratio - args.valid_ratio, 2),
        "remove_format": args.remove_format,
        "vectorizer": {
            "type": "TfidfVectorizer",
            "analyzer": "char",
            "ngram_range": [args.ngram_min, args.ngram_max],
            "max_features": args.max_features,
            "min_df": args.min_df,
            "sublinear_tf": True,
        },
        "classifier": {
            "type": "LinearSVC",
            "C": args.C,
            "class_weight": args.class_weight,
        },
    }
    save_json(config, f"{args.out}/config.json")

    # ============================================================
    # Step 4: Train model
    # ============================================================
    print("\n" + "=" * 60)
    print("Step 4: Training pipeline...")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(args.ngram_min, args.ngram_max),
            max_features=args.max_features,
            min_df=args.min_df,
            sublinear_tf=True,
        )),
        ("clf", LinearSVC(
            C=args.C,
            class_weight=class_weight,
            random_state=args.seed,
            max_iter=5000,
        )),
    ])

    pipeline.fit(X_train, y_train)
    print("Training complete.")

    # ============================================================
    # Step 5: Evaluation
    # ============================================================
    print("\n" + "=" * 60)
    print("Step 5: Evaluation")

    y_valid_pred = pipeline.predict(X_valid)
    valid_acc = accuracy_score(y_valid, y_valid_pred)
    valid_macro_f1 = f1_score(y_valid, y_valid_pred, average="macro")
    valid_weighted_f1 = f1_score(y_valid, y_valid_pred, average="weighted")
    print(f"\nValidation:")
    print(f"  Accuracy:   {valid_acc:.4f}")
    print(f"  Macro F1:   {valid_macro_f1:.4f}")
    print(f"  Weighted F1: {valid_weighted_f1:.4f}")

    y_test_pred = pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_macro_f1 = f1_score(y_test, y_test_pred, average="macro")
    test_weighted_f1 = f1_score(y_test, y_test_pred, average="weighted")
    print(f"\nTest:")
    print(f"  Accuracy:   {test_acc:.4f}")
    print(f"  Macro F1:   {test_macro_f1:.4f}")
    print(f"  Weighted F1: {test_weighted_f1:.4f}")

    # Save metrics
    metrics = {
        "valid_accuracy": round(float(valid_acc), 4),
        "valid_macro_f1": round(float(valid_macro_f1), 4),
        "valid_weighted_f1": round(float(valid_weighted_f1), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_f1": round(float(test_macro_f1), 4),
        "test_weighted_f1": round(float(test_weighted_f1), 4),
    }
    save_json(metrics, f"{args.out}/metrics.json")

    # Classification report
    report = classification_report(y_test, y_test_pred, target_names=model_types)
    print("\nClassification Report (Test):")
    print(report)
    with open(f"{args.out}/classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    cm_df = pd.DataFrame(cm, index=model_types, columns=model_types)
    cm_df.to_csv(f"{args.out}/confusion_matrix.csv", encoding="utf-8")
    plot_confusion_matrix(cm, model_types, f"{args.out}/confusion_matrix.png", dpi=200)
    print("Confusion matrix saved.")

    # ============================================================
    # Test predictions CSV
    # ============================================================
    test_preds_df = test_df[["id", "prompt_id", "prompt", "text"]].copy()
    test_preds_df["true_model"] = test_df["model"].values
    test_preds_df["pred_model"] = [label_to_model[p] for p in y_test_pred]
    test_preds_df["correct"] = test_preds_df["true_model"] == test_preds_df["pred_model"]
    test_preds_df["text_length"] = test_preds_df["text"].apply(len)
    test_preds_df.to_csv(f"{args.out}/test_predictions.csv", index=False, encoding="utf-8")

    # ============================================================
    # Feature weights
    # ============================================================
    print("\n" + "=" * 60)
    print("Extracting feature weights...")
    feature_names = pipeline.named_steps["tfidf"].get_feature_names_out()
    coef = pipeline.named_steps["clf"].coef_

    weight_rows = []
    top_k = min(50, len(feature_names))
    for class_idx, class_name in enumerate(model_types):
        class_weights = coef[class_idx]
        top_indices = np.argsort(class_weights)[::-1][:top_k]
        for rank, feat_idx in enumerate(top_indices, start=1):
            weight_rows.append({
                "model": class_name,
                "feature": feature_names[feat_idx],
                "weight": round(float(class_weights[feat_idx]), 4),
                "rank": rank,
            })

    weight_df = pd.DataFrame(weight_rows)
    weight_df.to_csv(f"{args.out}/feature_weights.csv", index=False, encoding="utf-8")
    print(f"Saved top {top_k} features per class.")

    # ============================================================
    # Step 6: Save model and summary
    # ============================================================
    print("\n" + "=" * 60)
    print("Step 6: Saving model and summary...")
    joblib.dump(pipeline, f"{args.out}/model.joblib")
    print(f"Model saved to {args.out}/model.joblib")

    run_summary = {
        "model": "TfidfVectorizer + LinearSVC",
        "features": len(feature_names),
        "classes": n_classes,
        "class_names": model_types,
        "valid_accuracy": round(float(valid_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_f1": round(float(test_macro_f1), 4),
        "train_samples": int(len(train_df)),
        "valid_samples": int(len(valid_df)),
        "test_samples": int(len(test_df)),
        "seed": args.seed,
    }
    save_json(run_summary, f"{args.out}/run_summary.json")

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"All outputs saved to {args.out}/")
    print(f"Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
