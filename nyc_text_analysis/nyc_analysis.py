"""
Ian Xia
CSE163 AF

Answers RQ3 and RQ4 on the NYC volunteer opportunity descriptions.
RQ3: compares a sentence-transformer classifier with a keyword
baseline. RQ4: finds the descriptions no category fits well and
clusters them to look for new categories. Prints the results and saves
plots to plots/.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from nyc_data import DATA_PATH, load_data, clean_data
from nyc_models import (keyword_predict, load_model, embed_texts,
                        category_labels, similarity_matrix,
                        transformer_predict, find_unmapped, evaluate,
                        balanced_accuracy,
                        mcnemar_test, threshold_sweep, cluster_embeddings,
                        summarize_clusters)

THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
# Similarity below 0.30 for every category means even the closest
# category is a weak match. At 0.30 about a third of descriptions are
# unmapped, enough to cluster, while most still get a category; higher
# thresholds barely raise the mapped accuracy but unmap far more.
CHOSEN_THRESHOLD = 0.30
MIN_CLUSTER_SIZES = [3, 4, 5, 6, 8, 10, 15, 20]
SAMPLE_COUNT = 5
# Names chosen by reading each cluster's sample titles printed by main.
# HDBSCAN gives the same cluster ids each run on the same data; an id
# not listed here is shown as "Cluster <id>".
CLUSTER_NAMES = {0: "Professional skills",
                 1: "Fitness instruction",
                 2: "Youth programs"}
RECALL_PLOT = "plots/recall_by_category.png"
THRESHOLD_PLOT = "plots/threshold_sweep.png"
CLUSTER_PLOT = "plots/cluster_sizes.png"


def print_evaluation(name: str, true: pd.Series,
                     pred: pd.Series) -> pd.DataFrame:
    """
    Takes a method name, the true categories, and the method's
    predictions. Prints the accuracy, balanced accuracy, and
    per-category precision and recall, and returns the precision and
    recall DataFrame.
    """
    accuracy, scores = evaluate(true, pred)
    print(f"{name} accuracy: {accuracy:.3f}")
    print(f"{name} balanced accuracy: {balanced_accuracy(true, pred):.3f}")
    print(scores.round(3))
    print()
    return scores


def plot_recall(keyword_scores: pd.DataFrame,
                transformer_scores: pd.DataFrame, path: str) -> None:
    """
    Takes the keyword and transformer precision and recall DataFrames
    and saves a grouped bar chart of each category's recall for both
    methods to the given path.
    """
    keyword = pd.DataFrame({"category": keyword_scores.index,
                            "recall": keyword_scores["recall"],
                            "method": "Keyword baseline"})
    transformer = pd.DataFrame({"category": transformer_scores.index,
                                "recall": transformer_scores["recall"],
                                "method": "Sentence transformer"})
    combined = pd.concat([keyword, transformer])

    sns.catplot(data=combined, x="recall", y="category", hue="method",
                kind="bar", legend_out=False, aspect=1.6)
    plt.title("Recall per Category: Keyword vs Transformer")
    plt.xlabel("Recall (share of category correctly labeled)")
    plt.ylabel("Category")
    plt.legend(title="Method", loc="lower right")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_threshold_sweep(sweep: pd.DataFrame, threshold: float,
                         path: str) -> None:
    """
    Takes the threshold sweep DataFrame and the chosen threshold and
    saves a line plot of the unmapped share and the mapped accuracy at
    each threshold to the given path.
    """
    plt.plot(sweep["threshold"], sweep["unmapped_share"], marker="o",
             label="Share of descriptions unmapped")
    plt.plot(sweep["threshold"], sweep["mapped_accuracy"], marker="o",
             label="Transformer accuracy on mapped descriptions")
    plt.axvline(threshold, color="gray", linestyle="--",
                label=f"Chosen threshold ({threshold})")
    plt.title("Unmapped Share and Mapped Accuracy by Threshold")
    plt.xlabel("Similarity threshold")
    plt.ylabel("Proportion")
    plt.legend()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def cluster_name(cluster_id: int, names: dict[int, str]) -> str:
    """
    Takes a cluster id and a dict of cluster names and returns the
    cluster's name, or "Cluster <id>" if it has no name in the dict.
    """
    if cluster_id in names:
        return names[cluster_id]
    return f"Cluster {cluster_id}"


def plot_cluster_sizes(summary: pd.DataFrame, names: dict[int, str],
                       path: str) -> None:
    """
    Takes the cluster summary DataFrame and a dict of cluster names and
    saves a bar chart of the number of unmapped descriptions in each
    named cluster to the given path.
    """
    sizes = summary.copy()
    labels = []
    for cluster_id in sizes["cluster"]:
        labels.append(cluster_name(cluster_id, names))
    sizes["name"] = labels
    sns.catplot(data=sizes, x="size", y="name", kind="bar",
                color="tab:blue", aspect=1.4)
    plt.title("Clusters of Unmapped Descriptions")
    plt.xlabel("Number of descriptions")
    plt.ylabel("Cluster (named from its sample titles)")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def main():
    df = clean_data(load_data(DATA_PATH))
    true = df["category_desc"]
    categories = sorted(true.unique())
    print(f"{len(df)} descriptions after cleaning")
    baseline = true.value_counts(normalize=True).max()
    print(f"Majority-class baseline accuracy: {baseline:.3f}")
    # Predicting the most common category for every description finds
    # all of that category and none of the others
    majority_pred = pd.Series(true.mode()[0], index=true.index)
    majority_balanced = balanced_accuracy(true, majority_pred)
    print("Majority-class baseline balanced accuracy: "
          f"{majority_balanced:.3f}")
    print()

    # RQ3: keyword baseline
    keyword_pred = df["text"].apply(keyword_predict)
    no_match = keyword_pred.isnull().sum()
    print(f"Keyword baseline found no keyword in {no_match} descriptions")
    keyword_scores = print_evaluation("Keyword baseline", true,
                                      keyword_pred)

    # RQ3: sentence transformer, trying bare category names and the
    # template, and keeping whichever is more accurate
    model = load_model()
    desc_embeddings = embed_texts(model, list(df["text"]))
    best_similarity = None
    best_labels = categories
    best_accuracy = -1.0
    for use_template in [False, True]:
        labels = category_labels(categories, use_template)
        category_embeddings = embed_texts(model, labels)
        similarity = similarity_matrix(desc_embeddings, category_embeddings,
                                       df.index, categories)
        accuracy, _ = evaluate(true, transformer_predict(similarity))
        print(f"Transformer accuracy with labels like '{labels[0]}': "
              f"{accuracy:.3f}")
        if accuracy > best_accuracy:
            best_similarity = similarity
            best_accuracy = accuracy
            best_labels = labels
    print(f"Using labels like '{best_labels[0]}'")
    print()
    transformer_pred = transformer_predict(best_similarity)
    transformer_scores = print_evaluation("Sentence transformer", true,
                                          transformer_pred)

    # RQ3: McNemar's test on which rows each method gets right
    only_keyword, only_transformer, p_value = mcnemar_test(
        true, keyword_pred, transformer_pred)
    if only_keyword + only_transformer < 25:
        test_name = "exact binomial"
    else:
        test_name = "chi-square"
    print(f"McNemar's test ({test_name}): only keyword right = "
          f"{only_keyword}, only transformer right = {only_transformer}, "
          f"p-value = {p_value:.4g}")
    print()
    plot_recall(keyword_scores, transformer_scores, RECALL_PLOT)

    # RQ4: share of descriptions below the threshold for every category
    sweep = threshold_sweep(best_similarity, true, THRESHOLDS)
    print("Threshold sweep:")
    print(sweep.round(3).to_string(index=False))
    plot_threshold_sweep(sweep, CHOSEN_THRESHOLD, THRESHOLD_PLOT)
    unmapped = find_unmapped(best_similarity, CHOSEN_THRESHOLD)
    print(f"At threshold {CHOSEN_THRESHOLD}, {unmapped.sum()} of {len(df)} "
          f"descriptions ({unmapped.mean():.1%}) are unmapped")
    print()

    # RQ4: cluster the unmapped descriptions
    unmapped_embeddings = desc_embeddings[unmapped.to_numpy()]
    labels, size, score = cluster_embeddings(unmapped_embeddings,
                                             MIN_CLUSTER_SIZES)
    noise = (labels == -1).sum()
    summary = summarize_clusters(df.loc[unmapped, "title"], labels,
                                 SAMPLE_COUNT)
    print(f"HDBSCAN with min_cluster_size={size} (silhouette {score:.3f}) "
          f"found {len(summary)} clusters; {noise} descriptions are noise")
    for cluster_id, cluster_size, titles in zip(summary["cluster"],
                                                summary["size"],
                                                summary["sample_titles"]):
        name = cluster_name(cluster_id, CLUSTER_NAMES)
        print(f"Cluster {cluster_id}, {name} ({cluster_size} "
              "descriptions):")
        for title in titles:
            print(f"    {title}")
    plot_cluster_sizes(summary, CLUSTER_NAMES, CLUSTER_PLOT)


if __name__ == "__main__":
    main()
