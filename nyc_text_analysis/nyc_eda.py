"""
Ian Xia
CSE163 AF

Exploratory data analysis of the NYC Service Volunteer Opportunities
dataset: prints its size, missing data, and summaries of the
variables of interest, and saves the EDA plots to plots/.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from nyc_data import (DATA_PATH, COLUMNS, load_data,
                      count_missing_data, clean_data)


def plot_category_counts(df: pd.DataFrame) -> None:
    """
    Saves a bar chart of the number of volunteer opportunities in
    each of the six categories of category_desc to
    plots/category_counts.png.
    """
    sns.catplot(data=df, y="category_desc", kind="count")
    plt.title("Volunteering Opportunities per Category")
    plt.xlabel("Number of opportunities")
    plt.ylabel("Category")
    plt.savefig("plots/category_counts.png", bbox_inches="tight")
    plt.close()


def plot_summary_length(df: pd.DataFrame) -> None:
    """
    Saves a histogram of the number of words in each opportunity's
    summary to plots/summary_length.png.
    """
    sns.histplot(data=df, x="summary_words")
    plt.title("Distribution of Summary Length")
    plt.xlabel("Words in summary")
    plt.ylabel("Number of opportunities")
    plt.savefig("plots/summary_length.png", bbox_inches="tight")
    plt.close()


def main():
    df = load_data(DATA_PATH)

    # Part One: size of the dataset
    row_count, col_count = df.shape
    print(f"Dataset has {row_count} rows and {col_count} columns")

    # Part Two: missing data in the columns of interest
    missing_data = count_missing_data(df)
    print(f"Dataset has {missing_data} rows with relevant missing data")

    # Part Three: summaries of each variable of interest
    cleaned = clean_data(df)
    print(cleaned["category_desc"].value_counts())
    print(cleaned["summary_words"].describe())

    # Part Four: plots
    plot_category_counts(cleaned)
    plot_summary_length(cleaned)

    # Result validity: count repeated postings (independence assumption),
    # which clean_data removes
    complete = df[COLUMNS].dropna()
    duplicates = complete.duplicated(subset=["title", "summary"]).sum()
    print(f"Dataset had {duplicates} duplicate title and summary pairs, "
          "removed by clean_data")


if __name__ == "__main__":
    main()
