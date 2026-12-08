"""
Ian Xia
CSE163 AF

Loads and cleans the NYC Service Volunteer Opportunities dataset.
These functions are shared by nyc_eda.py, nyc_analysis.py, and the
tests.
"""

import pandas as pd

DATA_PATH = 'data/nyc_volunteer_opportunities.csv'
COLUMNS = ["title", "summary", "category_desc"]


def load_data(path: str) -> pd.DataFrame:
    """
    Loads the CSV file at the given path and returns it as a
    DataFrame.
    """
    df = pd.read_csv(path)
    return df


def count_missing_data(df: pd.DataFrame) -> int:
    """
    Takes the full dataset and returns the number of rows that are
    missing a value in at least one of title, summary, or
    category_desc.
    """
    info = df[COLUMNS]
    missing_per_row = info.isnull().sum(axis=1)
    has_missing = missing_per_row > 0
    return has_missing.sum()


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the full dataset and returns a new DataFrame with only the
    title, summary, and category_desc columns, excluding rows missing
    any of them and repeated title and summary pairs. Adds a
    summary_words column (words in each summary) and a text column
    (title and summary joined), which is the input to both models.
    """
    cleaned = df[COLUMNS].dropna()
    cleaned = cleaned.drop_duplicates(subset=["title", "summary"]).copy()
    cleaned["summary_words"] = cleaned["summary"].str.split().str.len()
    cleaned["text"] = cleaned["title"] + ". " + cleaned["summary"]
    return cleaned
