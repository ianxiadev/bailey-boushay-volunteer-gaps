"""
Ian Xia
CSE163 AF

Models for RQ3 and RQ4 on the NYC volunteer opportunity descriptions:
a keyword-matching baseline, a sentence-transformer classifier, their
evaluation and comparison (McNemar's test), a confidence threshold
sweep, and HDBSCAN clustering of the descriptions that no category
fits. These functions are used by nyc_analysis.py and the tests.
"""

import warnings

import numpy as np
import pandas as pd
from huggingface_hub.utils import logging as hub_logging
from scipy.stats import binomtest, chi2
from sentence_transformers import SentenceTransformer, util
from sklearn.cluster import HDBSCAN
from sklearn.metrics import (balanced_accuracy_score, precision_score,
                             recall_score, silhouette_score)
from transformers.utils import logging as transformers_logging

MODEL_NAME = "all-MiniLM-L6-v2"
CATEGORY_TEMPLATE = "Volunteer work in {}"
NO_MATCH = "No match"

# Keywords chosen from what each category means, not tuned on the data.
# Matching is by substring, so "recycl" matches "recycle" and "recycling".
KEYWORDS = {
    "Education": ["tutor", "teach", "student", "school", "literacy",
                  "mentor", "read", "class", "homework", "education"],
    "Health": ["health", "hospital", "patient", "medical", "fitness",
               "wellness", "nutrition", "hiv", "care"],
    "Environment": ["park", "garden", "tree", "environment", "green",
                    "clean", "recycl", "compost", "waste", "plant"],
    "Emergency Preparedness": ["emergency", "disaster", "preparedness",
                               "first aid", "evacuat", "relief",
                               "hurricane"],
    "Helping Neighbors in Need": ["food", "meal", "pantry", "homeless",
                                  "shelter", "hunger", "soup", "clothing",
                                  "poverty", "kitchen"],
    "Strengthening Communities": ["community", "event", "neighborhood",
                                  "festival", "office", "outreach",
                                  "support", "senior"],
}


def keyword_predict(text: str) -> str | None:
    """
    Takes a description and returns the category whose keywords appear
    most often in it, or None if no keyword from any category appears.
    Ties go to the category listed first in KEYWORDS.
    """
    text = text.lower()
    best_category = None
    best_count = 0
    for category, words in KEYWORDS.items():
        count = 0
        for word in words:
            if word in text:
                count += 1
        if count > best_count:
            best_category = category
            best_count = count
    return best_category


def load_model() -> SentenceTransformer:
    """
    Returns the all-MiniLM-L6-v2 sentence-transformer model.
    """
    # Hide the download progress bars and Hugging Face log messages
    # (they are not about our code) so the output stays readable
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    hub_logging.set_verbosity_error()
    return SentenceTransformer(MODEL_NAME)


def embed_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """
    Takes the model and a list of texts and returns an array with one
    normalized (length 1) embedding row per text.
    """
    return model.encode(texts, normalize_embeddings=True)


def category_labels(categories: list[str], use_template: bool) -> list[str]:
    """
    Takes the category names and returns the text to embed for each:
    the bare name, or the name placed in CATEGORY_TEMPLATE (e.g.
    "Volunteer work in Health") if use_template is True.
    """
    if not use_template:
        return categories
    labels = []
    for category in categories:
        labels.append(CATEGORY_TEMPLATE.format(category))
    return labels


def similarity_matrix(desc_embeddings: np.ndarray,
                      category_embeddings: np.ndarray,
                      index: pd.Index,
                      categories: list[str]) -> pd.DataFrame:
    """
    Takes the description embeddings, the category embeddings, the
    index of the descriptions, and the category names. Returns a
    DataFrame of cosine similarities with one row per description
    (using the given index) and one column per category.
    """
    scores = util.cos_sim(desc_embeddings, category_embeddings).numpy()
    return pd.DataFrame(scores, index=index, columns=categories)


def transformer_predict(similarity: pd.DataFrame) -> pd.Series:
    """
    Takes a description-by-category similarity DataFrame and returns a
    Series with the most similar category for each description.
    """
    return similarity.idxmax(axis=1)


def find_unmapped(similarity: pd.DataFrame, threshold: float) -> pd.Series:
    """
    Takes a description-by-category similarity DataFrame and a
    threshold. Returns a boolean Series that is True for descriptions
    whose similarity is below the threshold for every category.
    """
    return similarity.max(axis=1) < threshold


def evaluate(true: pd.Series,
             pred: pd.Series) -> tuple[float, pd.DataFrame]:
    """
    Takes the true categories and the predicted categories (None means
    no prediction and counts as wrong). Returns the accuracy and a
    DataFrame with the precision and recall of each true category.
    """
    pred = pred.fillna(NO_MATCH)
    accuracy = (true == pred).mean()
    categories = sorted(true.unique())
    precision = precision_score(true, pred, labels=categories,
                                average=None, zero_division=0)
    recall = recall_score(true, pred, labels=categories,
                          average=None, zero_division=0)
    scores = pd.DataFrame({"precision": precision, "recall": recall},
                          index=categories)
    return accuracy, scores


def balanced_accuracy(true: pd.Series, pred: pd.Series) -> float:
    """
    Takes the true categories and the predicted categories (None means
    no prediction and counts as wrong). Returns the balanced accuracy:
    the mean recall over the true categories, so each category counts
    equally no matter how many descriptions it has.
    """
    pred = pred.fillna(NO_MATCH)
    with warnings.catch_warnings():
        # sklearn warns that "No match" is never a true category; it is
        # not averaged in, so the result is still correct
        warnings.simplefilter("ignore", UserWarning)
        score = balanced_accuracy_score(true, pred)
    return float(score)


def mcnemar_test(true: pd.Series, pred_a: pd.Series,
                 pred_b: pd.Series) -> tuple[int, int, float]:
    """
    Takes the true categories and two methods' predictions on the same
    rows. Returns the number of rows only method A got right, the
    number only method B got right, and McNemar's test p-value (exact
    binomial version if there are fewer than 25 such rows, otherwise
    the chi-square version with continuity correction).
    """
    a_correct = true == pred_a.fillna(NO_MATCH)
    b_correct = true == pred_b.fillna(NO_MATCH)
    only_a = int((a_correct & ~b_correct).sum())
    only_b = int((~a_correct & b_correct).sum())
    discordant = only_a + only_b

    if discordant == 0:
        # The methods never disagree, so there is no evidence of a
        # difference
        p_value = 1.0
    elif discordant < 25:
        # If the methods are equally good, each disagreement is a coin
        # flip, so only_a follows Binomial(discordant, 0.5)
        p_value = binomtest(only_a, discordant, 0.5).pvalue
    else:
        statistic = (abs(only_a - only_b) - 1) ** 2 / discordant
        p_value = chi2.sf(statistic, 1)
    return only_a, only_b, float(p_value)


def threshold_sweep(similarity: pd.DataFrame, true: pd.Series,
                    thresholds: list[float]) -> pd.DataFrame:
    """
    Takes a description-by-category similarity DataFrame, the true
    categories, and a list of thresholds. Returns a DataFrame with one
    row per threshold giving the share of descriptions that are
    unmapped (below the threshold for every category) and the
    transformer's accuracy on the remaining mapped descriptions.
    """
    pred = transformer_predict(similarity)
    rows = []
    for threshold in thresholds:
        unmapped = find_unmapped(similarity, threshold)
        mapped = ~unmapped
        if mapped.sum() > 0:
            accuracy = (pred[mapped] == true[mapped]).mean()
        else:
            accuracy = float("nan")
        rows.append({"threshold": threshold,
                     "unmapped_share": unmapped.mean(),
                     "mapped_accuracy": accuracy})
    return pd.DataFrame(rows)


def cluster_embeddings(embeddings: np.ndarray,
                       min_cluster_sizes: list[int]) -> tuple[np.ndarray,
                                                              int, float]:
    """
    Takes embeddings and candidate min_cluster_size values for HDBSCAN.
    Returns the cluster labels (-1 means noise), the min_cluster_size,
    and the silhouette score (noise excluded) of the candidate with the
    best silhouette score among those finding at least 2 clusters. If
    none does, returns all -1 labels, 0, and nan.
    """
    best_labels = np.full(len(embeddings), -1)
    best_size = 0
    best_score = float("nan")
    for size in min_cluster_sizes:
        # HDBSCAN cannot run with min_cluster_size above the number of
        # points, and could not find 2 such clusters anyway
        if size > len(embeddings):
            continue
        labels = HDBSCAN(min_cluster_size=size, copy=True).fit_predict(
            embeddings)
        not_noise = labels != -1
        cluster_count = len(set(labels[not_noise]))
        if cluster_count >= 2:
            score = silhouette_score(embeddings[not_noise],
                                     labels[not_noise])
            if best_size == 0 or score > best_score:
                best_labels = labels
                best_size = size
                best_score = score
    return best_labels, best_size, float(best_score)


def summarize_clusters(titles: pd.Series, labels: np.ndarray,
                       sample_count: int) -> pd.DataFrame:
    """
    Takes the titles of the clustered descriptions, their cluster
    labels, and how many sample titles to show. Returns a DataFrame
    with each cluster's id, size, and up to sample_count distinct
    sample titles, largest cluster first. Noise (-1) is left out.
    """
    clustered = pd.DataFrame({"title": list(titles), "cluster": labels})
    clustered = clustered[clustered["cluster"] != -1]
    rows = []
    for cluster_id in sorted(clustered["cluster"].unique()):
        members = clustered[clustered["cluster"] == cluster_id]
        samples = members["title"].drop_duplicates().head(sample_count)
        rows.append({"cluster": int(cluster_id),
                     "size": len(members),
                     "sample_titles": list(samples)})
    summary = pd.DataFrame(rows, columns=["cluster", "size",
                                          "sample_titles"])
    return summary.sort_values("size", ascending=False)
