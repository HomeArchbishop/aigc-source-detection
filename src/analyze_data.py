"""
Data analysis script for AIGC text source model classification.
Generates data overview, model distribution, text length statistics, and prompt distribution.
"""

import argparse

import matplotlib.pyplot as plt
import seaborn as sns

from utils import ensure_dir, read_jsonl, save_json

# Use a font that supports Chinese
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    parser = argparse.ArgumentParser(description="Analyze dataset for AIGC source classification")
    parser.add_argument("--data", required=True, help="Path to input JSONL file")
    parser.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args()

    ensure_dir(args.out)

    # Load data
    df = read_jsonl(args.data)
    required_cols = ["id", "prompt_id", "prompt", "model", "text"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Drop empty text
    df = df.dropna(subset=["text", "model", "prompt_id"])
    df = df[df["text"].str.strip() != ""]
    df["text_length"] = df["text"].apply(len)

    n_total = len(df)
    model_counts = df["model"].value_counts().to_dict()
    n_prompts = df["prompt_id"].nunique()
    prompt_sample_counts = df.groupby("prompt_id").size().describe().to_dict()

    # Model distribution per prompt
    models_per_prompt = df.groupby("prompt_id")["model"].apply(lambda x: sorted(x.unique())).to_dict()
    prompt_model_count = df.groupby("prompt_id")["model"].nunique().to_dict()

    # Build data overview
    overview = {
        "total_samples": n_total,
        "model_types": sorted(df["model"].unique().tolist()),
        "model_counts": {k: int(v) for k, v in model_counts.items()},
        "num_prompts": n_prompts,
        "prompt_sample_stats": {k: (int(v) if isinstance(v, (int, float)) else v) for k, v in prompt_sample_counts.items()},
        "text_length_stats": {
            "mean": float(df["text_length"].mean()),
            "std": float(df["text_length"].std()),
            "min": int(df["text_length"].min()),
            "max": int(df["text_length"].max()),
            "median": float(df["text_length"].median()),
        },
        "models_per_prompt_stats": {
            "prompts_with_all_models": sum(1 for v in prompt_model_count.values() if v == len(df["model"].unique())),
            "prompts_with_partial_models": sum(1 for v in prompt_model_count.values() if v < len(df["model"].unique())),
        },
    }
    save_json(overview, f"{args.out}/data_overview.json")

    # Print summary
    print(f"Total samples: {n_total}")
    print(f"Model types: {overview['model_types']}")
    print(f"Model counts: {overview['model_counts']}")
    print(f"Number of prompts: {n_prompts}")
    print(f"Text length - mean: {overview['text_length_stats']['mean']:.1f}, "
          f"median: {overview['text_length_stats']['median']:.0f}, "
          f"min: {overview['text_length_stats']['min']}, "
          f"max: {overview['text_length_stats']['max']}")

    # Plot: model distribution bar chart
    plt.figure(figsize=(8, 5))
    colors = sns.color_palette("Set2", n_colors=len(model_counts))
    bars = plt.bar(model_counts.keys(), model_counts.values(), color=colors)
    plt.xlabel("Model")
    plt.ylabel("Sample Count")
    plt.title("Model Distribution")
    for bar, count in zip(bars, model_counts.values()):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 str(count), ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(f"{args.out}/model_distribution.png", dpi=200)
    plt.close()

    # Plot: text length by model (boxplot)
    plt.figure(figsize=(10, 6))
    model_order = sorted(df["model"].unique())
    df.boxplot(column="text_length", by="model", grid=False)
    plt.xlabel("Model")
    plt.ylabel("Text Length (characters)")
    plt.title("")
    plt.suptitle("Text Length Distribution by Model")
    plt.tight_layout()
    plt.savefig(f"{args.out}/text_length_by_model.png", dpi=200)
    plt.close()

    # Prompt distribution info
    prompt_distribution = {
        "num_prompts": n_prompts,
        "prompt_model_count_distribution": {
            "prompts_with_1_model": sum(1 for v in prompt_model_count.values() if v == 1),
            "prompts_with_2_models": sum(1 for v in prompt_model_count.values() if v == 2),
            "prompts_with_3_models": sum(1 for v in prompt_model_count.values() if v == 3),
            "prompts_with_4_models": sum(1 for v in prompt_model_count.values() if v == 4),
        },
    }
    save_json(prompt_distribution, f"{args.out}/prompt_distribution.json")

    print(f"\nOutput saved to {args.out}/")
    print("Files: data_overview.json, model_distribution.png, text_length_by_model.png, prompt_distribution.json")


if __name__ == "__main__":
    main()
