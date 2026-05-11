"""
Inference script for AIGC text source model classification.
Supports single text prediction and batch file prediction with analysis.
"""

import argparse
import json
import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from utils import ensure_dir, plot_confusion_matrix, read_jsonl, save_json

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_model(model_path):
    if not model_path:
        print("Error: --model is required.", file=sys.stderr)
        sys.exit(1)
    return joblib.load(model_path)


def load_label_mapping(model_path):
    model_dir = os.path.dirname(os.path.abspath(model_path))
    mapping_path = os.path.join(model_dir, "label_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def generate_analysis(df, out_dir):
    """Generate evaluation charts and metrics when ground-truth labels exist."""
    model_names = sorted(df["true_model"].unique())
    y_true = df["true_model"]
    y_pred = df["pred_model"]

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=model_names)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", labels=model_names)

    # Metrics JSON
    metrics = {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": {},
    }
    for m in model_names:
        mask_true = y_true == m
        mask_pred = y_pred == m
        tp = int((mask_true & mask_pred).sum())
        precision = tp / max(mask_pred.sum(), 1)
        recall = tp / max(mask_true.sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        metrics["per_class"][m] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "support": int(mask_true.sum()),
        }

    save_json(metrics, f"{out_dir}/metrics.json")

    # Classification report
    report = classification_report(y_true, y_pred, labels=model_names)
    with open(f"{out_dir}/classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=model_names)
    cm_df = pd.DataFrame(cm, index=model_names, columns=model_names)
    cm_df.to_csv(f"{out_dir}/confusion_matrix.csv", encoding="utf-8")
    plot_confusion_matrix(cm, model_names, f"{out_dir}/confusion_matrix.png", dpi=200)

    # ---- Additional charts ----

    # 1. Per-class accuracy bar chart
    _, axes = plt.subplots(1, 2, figsize=(14, 5))

    class_acc = {}
    for m in model_names:
        mask = df["true_model"] == m
        class_acc[m] = (df.loc[mask, "correct"]).mean()
    bars = axes[0].bar(class_acc.keys(), class_acc.values(),
                       color=sns.color_palette("Set2", n_colors=len(model_names)))
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Per-Class Accuracy")
    axes[0].set_ylim(0, 1.05)
    for bar, val in zip(bars, class_acc.values()):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f"{val:.2%}", ha="center", va="bottom", fontsize=9)

    # 2. Prediction distribution (predicted vs true counts)
    pred_counts = df["pred_model"].value_counts()
    true_counts = df["true_model"].value_counts()
    x = np.arange(len(model_names))
    w = 0.35
    axes[1].bar(x - w / 2, [true_counts.get(m, 0) for m in model_names],
                w, label="True", color=sns.color_palette("Set2")[0])
    axes[1].bar(x + w / 2, [pred_counts.get(m, 0) for m in model_names],
                w, label="Predicted", color=sns.color_palette("Set2")[1])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_names)
    axes[1].set_ylabel("Count")
    axes[1].set_title("True vs Predicted Distribution")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{out_dir}/analysis_charts.png", dpi=200)
    plt.close()

    # 3. Misclassification analysis
    mis = df[~df["correct"]].copy()
    if len(mis) > 0:
        _, ax = plt.subplots(figsize=(8, 5))
        confusion_pairs = mis.groupby(["true_model", "pred_model"]).size().sort_values(ascending=False)
        pairs = [f"{t} → {p}" for (t, p) in confusion_pairs.index]
        vals = confusion_pairs.values
        colors = sns.color_palette("Reds", n_colors=len(pairs))
        ax.barh(range(len(pairs)), vals, color=colors)
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels(pairs)
        ax.set_xlabel("Count")
        ax.set_title("Misclassification Patterns")
        ax.invert_yaxis()
        plt.tight_layout()
        plt.savefig(f"{out_dir}/misclassification.png", dpi=200)
        plt.close()

    return metrics, report


def main():
    parser = argparse.ArgumentParser(description="Predict AIGC text source model")
    parser.add_argument("--model", required=True, help="Path to model.joblib")
    parser.add_argument("--text", default=None, help="Single text to classify")
    parser.add_argument("--input", default=None, help="Input JSONL or CSV file for batch prediction")
    parser.add_argument("--output", default=None, help="Output CSV file for predictions")
    parser.add_argument("--theme", default="default", help="Theme name for output subdirectory")
    args = parser.parse_args()

    if args.text is None and args.input is None:
        print("Error: Provide either --text or --input.", file=sys.stderr)
        sys.exit(1)

    pipeline = load_model(args.model)
    label_to_model = load_label_mapping(args.model)

    def map_pred(pred):
        pred_str = str(pred)
        if label_to_model and pred_str in label_to_model:
            return label_to_model[pred_str]
        return str(pred)

    # Single text prediction
    if args.text and args.input is None:
        text = args.text.strip()
        if not text:
            print("Error: Empty text.", file=sys.stderr)
            sys.exit(1)
        pred = pipeline.predict([text])[0]
        print(f"Predicted model: {map_pred(pred)}")
        return

    # Batch file prediction
    if args.input.endswith(".jsonl"):
        df = read_jsonl(args.input)
    elif args.input.endswith(".csv"):
        df = pd.read_csv(args.input, encoding="utf-8")
    else:
        print("Error: Input file must be .jsonl or .csv", file=sys.stderr)
        sys.exit(1)

    if "text" not in df.columns:
        print("Error: Input file must have a 'text' column.", file=sys.stderr)
        sys.exit(1)

    texts = df["text"].fillna("").str.strip().values
    preds = pipeline.predict(texts)
    df["pred_model"] = [map_pred(p) for p in preds]

    has_ground_truth = "model" in df.columns

    # Setup output directory
    out_dir = args.output if args.output else f"outputs/{args.theme}"
    ensure_dir(out_dir)

    # Save predictions
    if has_ground_truth:
        df["true_model"] = df["model"]
        df["correct"] = df["true_model"] == df["pred_model"]
        df["text_length"] = df["text"].apply(len)
        out_cols = ["id", "prompt_id", "text", "true_model", "pred_model", "correct", "text_length"]
    else:
        out_cols = ["id", "text", "pred_model"]
    out_cols = [c for c in out_cols if c in df.columns]
    pred_path = f"{out_dir}/predictions.csv"
    df[out_cols].to_csv(pred_path, index=False, encoding="utf-8")

    print(f"Predictions saved to {pred_path}")
    print(f"Processed {len(df)} samples.")
    print(f"Predicted distribution:")
    for m, c in df["pred_model"].value_counts().items():
        print(f"  {m}: {c}")

    # Generate analysis if ground truth available
    if has_ground_truth:
        print("\n" + "=" * 60)
        print("Evaluation (ground truth found in 'model' column)")
        print("=" * 60)
        metrics, report = generate_analysis(df, out_dir)

        print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
        print(f"Macro F1:  {metrics['macro_f1']:.4f}")
        print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
        print(f"\nPer-class:")
        for m, v in metrics["per_class"].items():
            print(f"  {m}: precision={v['precision']:.4f}, recall={v['recall']:.4f}, f1={v['f1']:.4f} (n={v['support']})")
        print(f"\nClassification Report:\n{report}")
        print(f"Charts saved to {out_dir}/")
    else:
        print("\nNo 'model' column found — skipping evaluation analysis.")


if __name__ == "__main__":
    main()
