import argparse
import os
import sys
from typing import Tuple

import pandas as pd


def load_and_process_dataset(csv_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load Sentiment140 CSV (no header, latin-1), keep only label and text, remap labels 0/4->0/1.

    The original Sentiment140 columns are:
    0: target (0=negative, 2=neutral, 4=positive)
    1: ids
    2: date
    3: flag
    4: user
    5: text
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at path: {csv_path}")

    df = pd.read_csv(
        csv_path,
        header=None,
        encoding="latin-1",
        names=["label", "ids", "date", "flag", "user", "text"],
        on_bad_lines="skip",
    )

    # Keep label and text
    df = df[["label", "text"]].copy()

    # Filter only 0 and 4 labels if any others exist
    df = df[df["label"].isin([0, 4])]

    # Remap 0 -> 0, 4 -> 1
    df["label"] = df["label"].map({0: 0, 4: 1}).astype(int)

    # Drop NA texts and strip whitespace
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()

    return df, df.head(5)


def save_subset(df: pd.DataFrame, out_path: str, n_rows: int = 100_000, random_state: int = 42) -> None:
    subset = df.sample(n=min(n_rows, len(df)), random_state=random_state)
    subset.to_csv(out_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Sentiment140 dataset: clean and subset")
    parser.add_argument(
        "--input",
        type=str,
        default="sentiment140.csv",
        help="Path to Sentiment140 CSV (no header, latin-1)",
    )
    parser.add_argument(
        "--subset-output",
        type=str,
        default="sentiment140_subset.csv",
        help="Output path for the 100k-row subset",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=100_000,
        help="Number of rows to include in the subset",
    )
    args = parser.parse_args()

    try:
        df, preview = load_and_process_dataset(args.input)
    except Exception as exc:
        print(f"Error loading dataset: {exc}")
        sys.exit(1)

    # Print first 5 rows
    print("First 5 processed rows:")
    print(preview)

    # Save subset
    save_subset(df, args.subset_output, n_rows=args.subset_size)
    print(
        f"Saved subset with up to {args.subset_size} rows to: {os.path.abspath(args.subset_output)}"
    )


if __name__ == "__main__":
    main()
