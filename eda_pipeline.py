#!/usr/bin/env python3
"""
eda_pipeline.py
===============
Exploratory Data Analysis (EDA) pipeline for the quantum-circuit submission
dataset (``demo_project.csv``).

Pipeline stages
---------------
1. Load        - read the CSV into a DataFrame
2. Validate    - duplicate-row and missing-value audit
3. Statistics  - descriptive statistics and frequency distributions
4. Preprocess  - numeric selection, imputation, L2 normalisation
5. Visualise   - five standard charts saved as PNG files

Usage
-----
    python eda_pipeline.py --input demo_project.csv --output-dir results

Exit codes
----------
0  success
1  input file missing / unreadable
2  dataset empty or contains no numeric data
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless backend: safe for servers and CI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.preprocessing import normalize  # noqa: E402

LOGGER = logging.getLogger("eda_pipeline")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DEFAULT_INPUT = "demo_project.csv"
DEFAULT_OUTPUT_DIR = "results"
HISTOGRAM_BINS = 10
HEATMAP_COLUMNS = 10
TOP_N_BAR = 10
TOP_N_PIE = 5
DPI = 150
CATEGORICAL_DTYPES = ["object", "string", "category"]


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def configure_logging(verbose: bool = False) -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="EDA pipeline for the quantum-circuit submission dataset."
    )
    parser.add_argument("-i", "--input", default=DEFAULT_INPUT,
                        help=f"Input CSV path (default: {DEFAULT_INPUT})")
    parser.add_argument("-o", "--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help=f"Directory for generated charts (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable debug logging")
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
# Stage 1 - Load
# --------------------------------------------------------------------------- #
def load_dataset(path: Path) -> pd.DataFrame:
    """Load the CSV file, raising a clear error if it cannot be read."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    LOGGER.info("Dataset loaded successfully: %d rows x %d columns",
                df.shape[0], df.shape[1])
    return df


# --------------------------------------------------------------------------- #
# Stage 2 - Validate
# --------------------------------------------------------------------------- #
def audit_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Report and return fully duplicated rows."""
    duplicates = df[df.duplicated()]
    print("Duplicate Records:")
    print(duplicates)
    print("Total Duplicate Rows:", df.duplicated().sum())
    return duplicates


def audit_missing(df: pd.DataFrame) -> pd.Series:
    """Report the count of missing values per column."""
    missing = df.isnull().sum()
    print(missing)
    return missing


# --------------------------------------------------------------------------- #
# Stage 3 - Statistics
# --------------------------------------------------------------------------- #
def descriptive_statistics(df: pd.DataFrame) -> None:
    """Print mean, median, mode, std, variance, min, max and summary."""
    print("Descriptive Statistics:")
    print("Mean:")
    print(df.mean(numeric_only=True))
    print("\nMedian:")
    print(df.median(numeric_only=True))
    print("\nMode:")
    print(df.mode().iloc[0])
    print("\nStandard Deviation:")
    print(df.std(numeric_only=True))
    print("\nVariance:")
    print(df.var(numeric_only=True))
    print("\nMinimum:")
    print(df.min(numeric_only=True))
    print("\nMaximum:")
    print(df.max(numeric_only=True))
    print("\nSummary:")
    print(df.describe())


def frequency_distribution(df: pd.DataFrame) -> None:
    """Print value counts for every column."""
    print("Frequency Distribution:")
    for column in df.columns:
        print("\n", column)
        print(df[column].value_counts())


# --------------------------------------------------------------------------- #
# Stage 4 - Preprocess
# --------------------------------------------------------------------------- #
def build_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean numeric-only frame.

    Steps: select numeric columns -> replace +/-inf with NaN -> drop all-NaN
    columns -> mean-impute -> zero-fill any remainder.
    """
    numeric_df = df.select_dtypes(include=np.number).copy()
    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)
    numeric_df = numeric_df.dropna(axis=1, how="all")
    numeric_df = numeric_df.fillna(numeric_df.mean())
    numeric_df = numeric_df.fillna(0)
    return numeric_df


def normalise_frame(numeric_df: pd.DataFrame) -> pd.DataFrame:
    """L2-normalise each row of the numeric frame."""
    normalised = normalize(numeric_df)
    return pd.DataFrame(normalised, columns=numeric_df.columns)


# --------------------------------------------------------------------------- #
# Stage 5 - Visualise
# --------------------------------------------------------------------------- #
def _save(fig_name: str, out_dir: Path) -> Path:
    """Save the active figure and close it."""
    path = out_dir / fig_name
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()
    LOGGER.info("Saved chart: %s", path)
    return path


def generate_charts(numeric_df: pd.DataFrame,
                    categorical_df: pd.DataFrame,
                    out_dir: Path) -> list[Path]:
    """Generate the five standard charts and return their file paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")
    saved: list[Path] = []

    if numeric_df.shape[1] >= 1:
        col = numeric_df.columns[0]

        plt.figure(figsize=(7, 4))
        sns.histplot(numeric_df[col].dropna(), bins=HISTOGRAM_BINS, kde=True)
        plt.title("Histogram")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        saved.append(_save("01_histogram.png", out_dir))

    if categorical_df.shape[1] >= 1:
        counts = categorical_df.iloc[:, 0].value_counts()

        plt.figure(figsize=(7, 4))
        counts.head(TOP_N_BAR).plot(kind="bar")
        plt.title("Bar Chart")
        plt.xlabel("Categories")
        plt.ylabel("Frequency")
        plt.xticks(rotation=45)
        plt.tight_layout()
        saved.append(_save("02_bar_chart.png", out_dir))

        plt.figure(figsize=(6, 6))
        counts.head(TOP_N_PIE).plot(kind="pie", autopct="%1.1f%%")
        plt.title("Pie Chart")
        plt.ylabel("")
        saved.append(_save("03_pie_chart.png", out_dir))

    if numeric_df.shape[1] >= 2:
        plt.figure(figsize=(10, 7))
        correlation = numeric_df.iloc[:, :HEATMAP_COLUMNS].corr()
        sns.heatmap(correlation, annot=True, cmap="coolwarm",
                    fmt=".2f", linewidths=0.5)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        saved.append(_save("04_correlation_heatmap.png", out_dir))

    if numeric_df.shape[1] >= 1:
        plt.figure(figsize=(7, 4))
        plt.plot(numeric_df.iloc[:, 0].dropna())
        plt.title("Line Chart")
        plt.xlabel("Index")
        plt.ylabel(numeric_df.columns[0])
        saved.append(_save("05_line_chart.png", out_dir))

    return saved


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(input_path: Path, output_dir: Path) -> int:
    """Execute the full pipeline and return a process exit code."""
    try:
        df = load_dataset(input_path)
    except (FileNotFoundError, pd.errors.ParserError, OSError) as exc:
        LOGGER.error("%s", exc)
        return 1

    if df.empty:
        LOGGER.error("Dataset is empty.")
        return 2

    LOGGER.info("Stage 2/5: validation")
    audit_duplicates(df)
    audit_missing(df)

    LOGGER.info("Stage 3/5: statistics")
    descriptive_statistics(df)
    frequency_distribution(df)

    LOGGER.info("Stage 4/5: preprocessing")
    numeric_df = build_numeric_frame(df)
    if numeric_df.shape[1] == 0:
        LOGGER.error("No numeric columns available after cleaning.")
        return 2
    normalised_df = normalise_frame(numeric_df)
    print("Dataset Normalization Successful")
    print(normalised_df.head())

    LOGGER.info("Stage 5/5: visualisation")
    categorical_df = df.select_dtypes(include=CATEGORICAL_DTYPES)
    generate_charts(numeric_df, categorical_df, output_dir)

    print("All Data Visualizations Completed Successfully!")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    configure_logging(args.verbose)
    return run(Path(args.input), Path(args.output_dir))


if __name__ == "__main__":
    sys.exit(main())
