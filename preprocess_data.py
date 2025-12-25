import os
import re
from collections import Counter
from typing import Dict, List, Tuple

import pandas as pd

# -----------------------------
# Configuration
# -----------------------------
MAX_LEN = 48
MIN_FREQ = 5
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1


# -----------------------------
# Cleaning utilities
# -----------------------------
url_pattern = re.compile(r"https?://\S+")
mention_pattern = re.compile(r"@\w+")
hashtag_pattern = re.compile(r"#\w+")
# Collapse 3+ repeated characters down to 2 (e.g., coooool -> cool)
repeat_pattern = re.compile(r"(.)\1{2,}")
# Tokenizer: sequences of letters/numbers/apostrophes after cleaning
# We intentionally keep apostrophes inside words (e.g., don't -> don, t vs don't)
# To keep it simple, we remove punctuation in cleaning, then find word characters here.
word_pattern = re.compile(r"[a-z0-9']+")


def remove_non_ascii(text: str) -> str:
    return text.encode("ascii", "ignore").decode()


def clean_text(text: str) -> str:
    """Apply requested cleaning steps to tweet text.

    Steps:
    - Remove URLs
    - Remove @mentions
    - Remove hashtags entirely
    - Remove emojis (non-ASCII)
    - Replace 3+ repeated letters with 2
    - Lowercase
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ""

    text = url_pattern.sub(" ", text)
    text = mention_pattern.sub(" ", text)
    text = hashtag_pattern.sub(" ", text)
    text = remove_non_ascii(text)
    text = repeat_pattern.sub(r"\1\1", text)
    text = text.lower()

    # Normalize spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    return word_pattern.findall(text)


# -----------------------------
# Vocab and numericalization
# -----------------------------

def build_vocab(tokenized_texts: List[List[str]], min_freq: int) -> Dict[str, int]:
    counter = Counter()
    for tokens in tokenized_texts:
        counter.update(tokens)

    # Start with special tokens
    vocab = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}

    # Assign indices starting after special tokens
    next_index = max(vocab.values()) + 1
    for word, freq in counter.items():
        if freq >= min_freq and word not in vocab:
            vocab[word] = next_index
            next_index += 1

    return vocab


def numericalize(tokens: List[str], vocab: Dict[str, int]) -> List[int]:
    indices: List[int] = []
    for tok in tokens:
        indices.append(vocab.get(tok, UNK_IDX))
    return indices


def pad_or_trim(indices: List[int], max_len: int) -> List[int]:
    if len(indices) >= max_len:
        return indices[:max_len]
    # pad with PAD_IDX
    return indices + [PAD_IDX] * (max_len - len(indices))


# -----------------------------
# Main processing logic
# -----------------------------

def load_dataset(base_dir: str) -> pd.DataFrame:
    subset_path = os.path.join(base_dir, "sentiment140_subset.csv")
    full_path = os.path.join(base_dir, "sentiment140.csv")

    if os.path.exists(subset_path):
        df = pd.read_csv(subset_path)
    elif os.path.exists(full_path):
        df = pd.read_csv(full_path)
    else:
        # Fallback to commonly distributed filename
        alt_full = os.path.join(base_dir, "training.1600000.processed.noemoticon.csv")
        if os.path.exists(alt_full):
            # Load original format then keep only label/text like setup_data
            df = pd.read_csv(
                alt_full,
                header=None,
                encoding="latin-1",
                names=["label", "ids", "date", "flag", "user", "text"],
                on_bad_lines="skip",
            )[["label", "text"]]
            df = df[df["label"].isin([0, 1, 4])].copy()
            df["label"] = df["label"].map({0: 0, 4: 1, 1: 1}).astype(int)
        else:
            raise FileNotFoundError(
                "Could not find sentiment140_subset.csv or sentiment140.csv in the directory."
            )

    # Validate expected columns
    if not {"label", "text"}.issubset(df.columns):
        raise ValueError("Dataset must contain 'label' and 'text' columns.")

    return df


def main() -> None:
    base_dir = os.getcwd()

    # 1) Load dataset
    df = load_dataset(base_dir)

    # 2) Clean text
    df["clean_text"] = df["text"].astype(str).apply(clean_text)

    # 3) Tokenize
    tokenized: List[List[str]] = [tokenize(t) for t in df["clean_text"].tolist()]

    # 4) Build vocab with min frequency and special tokens
    vocab = build_vocab(tokenized, MIN_FREQ)

    # 5) Convert tweets to sequences of indices
    sequences: List[List[int]] = [numericalize(toks, vocab) for toks in tokenized]

    # 6) Pad or trim to MAX_LEN
    sequences_padded: List[List[int]] = [pad_or_trim(seq, MAX_LEN) for seq in sequences]

    # 7) Print requested outputs
    print("First 5 cleaned tweets:")
    for line in df["clean_text"].head(5).tolist():
        print(line)

    print("\nFirst 5 tokenized sequences (padded):")
    for seq in sequences_padded[:5]:
        print(seq)

    print(f"\nVocabulary size (including special tokens): {len(vocab)}")


if __name__ == "__main__":
    main()
