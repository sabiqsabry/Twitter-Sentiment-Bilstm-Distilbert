import argparse
import json
import math
import os
import random
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

# -----------------------------
# Reproducibility
# -----------------------------
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# -----------------------------
# Configuration
# -----------------------------
MAX_LEN = 48
MIN_FREQ = 5
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1
EMBED_DIM = 200
BATCH_SIZE = 256
LR = 1e-3
EPOCHS = 5
DROPOUT = 0.4
WEIGHT_DECAY = 1e-4
PATIENCE = 2

# Paths
ARTIFACTS_DIR = "artifacts"
MODELS_DIR = "models"
PLOTS_DIR = "plots"
EMBEDDINGS_DIR = "embeddings"

CACHE_SEQS = os.path.join(ARTIFACTS_DIR, "preprocessed_sequences.npz")
CACHE_STOI = os.path.join(ARTIFACTS_DIR, "stoi.json")
CACHE_TEXTS = os.path.join(ARTIFACTS_DIR, "preprocessed_texts.csv")

# -----------------------------
# Device selection (prefer MPS on Apple)
# -----------------------------
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# -----------------------------
# Cleaning and tokenization (must match Step 2)
# -----------------------------
url_pattern = re.compile(r"https?://\S+")
mention_pattern = re.compile(r"@\w+")
hashtag_pattern = re.compile(r"#\w+")
repeat_pattern = re.compile(r"(.)\1{2,}")
word_pattern = re.compile(r"[a-z0-9']+")


def remove_non_ascii(text: str) -> str:
    return text.encode("ascii", "ignore").decode()


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    text = url_pattern.sub(" ", text)
    text = mention_pattern.sub(" ", text)
    text = hashtag_pattern.sub(" ", text)
    text = remove_non_ascii(text)
    text = repeat_pattern.sub(r"\1\1", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    return word_pattern.findall(text)


# -----------------------------
# Data loading / preprocessing
# -----------------------------

def load_raw_dataset(base_dir: str) -> pd.DataFrame:
    subset_path = os.path.join(base_dir, "sentiment140_subset.csv")
    full_path = os.path.join(base_dir, "sentiment140.csv")
    alt_full = os.path.join(base_dir, "training.1600000.processed.noemoticon.csv")

    if os.path.exists(subset_path):
        df = pd.read_csv(subset_path)
    elif os.path.exists(full_path):
        df = pd.read_csv(full_path)
    elif os.path.exists(alt_full):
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
        raise FileNotFoundError("Could not find dataset file.")

    if not {"label", "text"}.issubset(df.columns):
        raise ValueError("Dataset must contain 'label' and 'text' columns.")
    return df


def build_vocab(tokenized_texts: List[List[str]], min_freq: int) -> Dict[str, int]:
    counter = Counter()
    for tokens in tokenized_texts:
        counter.update(tokens)
    vocab = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    next_index = 2
    for word, freq in counter.items():
        if freq >= min_freq and word not in vocab:
            vocab[word] = next_index
            next_index += 1
    return vocab


def numericalize(tokens: List[str], vocab: Dict[str, int]) -> List[int]:
    return [vocab.get(tok, UNK_IDX) for tok in tokens]


def pad_or_trim(indices: List[int], max_len: int) -> List[int]:
    if len(indices) >= max_len:
        return indices[:max_len]
    return indices + [PAD_IDX] * (max_len - len(indices))


def ensure_dirs() -> None:
    for d in [ARTIFACTS_DIR, MODELS_DIR, PLOTS_DIR, EMBEDDINGS_DIR]:
        os.makedirs(d, exist_ok=True)


def preprocess_or_load_cache(base_dir: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, int], List[str]]:
    ensure_dirs()
    if os.path.exists(CACHE_SEQS) and os.path.exists(CACHE_STOI) and os.path.exists(CACHE_TEXTS):
        cache = np.load(CACHE_SEQS)
        X = cache["X"]
        y = cache["y"]
        with open(CACHE_STOI, "r", encoding="utf-8") as f:
            stoi = json.load(f)
        texts_df = pd.read_csv(CACHE_TEXTS)
        texts = texts_df["text"].astype(str).tolist()
        return X, y, stoi, texts

    df = load_raw_dataset(base_dir)
    df = df.dropna(subset=["text"]).copy()
    df["clean_text"] = df["text"].astype(str).apply(clean_text)
    tokenized = [tokenize(t) for t in df["clean_text"].tolist()]
    stoi = build_vocab(tokenized, MIN_FREQ)
    sequences = [pad_or_trim(numericalize(toks, stoi), MAX_LEN) for toks in tokenized]

    X = np.array(sequences, dtype=np.int64)
    y = df["label"].astype(int).to_numpy()

    np.savez_compressed(CACHE_SEQS, X=X, y=y)
    with open(CACHE_STOI, "w", encoding="utf-8") as f:
        json.dump(stoi, f)
    df[["text", "clean_text", "label"]].to_csv(CACHE_TEXTS, index=False)

    texts = df["text"].astype(str).tolist()
    return X, y, stoi, texts


# -----------------------------
# GloVe download and embedding matrix
# -----------------------------
GLOVE_URL = "https://nlp.stanford.edu/data/glove.twitter.27B.zip"
GLOVE_SUBFILE = "glove.twitter.27B.200d.txt"


def download_and_extract_glove(dest_dir: str) -> str:
    target_txt = os.path.join(dest_dir, GLOVE_SUBFILE)
    if os.path.exists(target_txt):
        return target_txt

    zip_path = os.path.join(dest_dir, os.path.basename(GLOVE_URL))
    if not os.path.exists(zip_path):
        print("Downloading GloVe Twitter 27B (this may take a while)...")
        with requests.get(GLOVE_URL, stream=True) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

    print("Extracting GloVe vectors...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract(GLOVE_SUBFILE, path=dest_dir)

    return target_txt


def build_embedding_matrix(stoi: Dict[str, int], glove_path: str, emb_dim: int = EMBED_DIM) -> np.ndarray:
    vocab_size = max(stoi.values()) + 1
    emb_matrix = np.random.normal(0, 0.05, size=(vocab_size, emb_dim)).astype(np.float32)
    emb_matrix[PAD_IDX] = 0.0  # padding row as zeros

    print("Loading GloVe file and building embedding matrix...")
    loaded = 0
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) < emb_dim + 1:
                continue
            word = parts[0]
            vec = np.asarray(parts[1:], dtype=np.float32)
            if word in stoi:
                emb_matrix[stoi[word]] = vec
                loaded += 1
    print(f"Loaded embeddings for {loaded} vocabulary words out of {vocab_size}.")
    return emb_matrix


# -----------------------------
# Dataset and Model
# -----------------------------
class TweetsDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return torch.tensor(self.X[idx], dtype=torch.long), torch.tensor(self.y[idx], dtype=torch.float32)


class RNNClassifier(nn.Module):
    def __init__(
        self,
        embedding_matrix: np.ndarray,
        rnn_type: str = "lstm",
        hidden_size: int = 192,
        num_layers: int = 1,
        dropout: float = DROPOUT,
        bidirectional: bool = True,
        freeze_embeddings: bool = True,
    ):
        super().__init__()
        vocab_size, emb_dim = embedding_matrix.shape

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix))
        self.embedding.weight.requires_grad = not freeze_embeddings

        self.rnn_type = rnn_type.lower()
        rnn_class = nn.LSTM if self.rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_class(
            input_size=emb_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        rnn_out_dim = hidden_size * (2 if bidirectional else 1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(rnn_out_dim, 1)

    def forward(self, x):
        x = self.embedding(x)
        rnn_out, _ = self.rnn(x)
        # rnn_out: (batch, seq, hidden*dirs)
        # Pool over time
        rnn_out = rnn_out.transpose(1, 2)  # (batch, hidden*dirs, seq)
        pooled = self.pool(rnn_out).squeeze(-1)  # (batch, hidden*dirs)
        logits = self.fc(self.dropout(pooled))
        return logits.squeeze(-1)


# -----------------------------
# Metrics, training, evaluation utilities
# -----------------------------
@dataclass
class EpochStats:
    train_loss: float
    val_loss: float
    val_acc: float
    val_f1: float


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def train_one_epoch(model, loader, optimizer, criterion) -> float:
    model.train()
    total_loss = 0.0
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(DEVICE)
        batch_y = batch_y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch_x.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion) -> Tuple[float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    all_probs: List[float] = []
    all_labels: List[int] = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            total_loss += loss.item() * batch_x.size(0)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(batch_y.detach().cpu().numpy().astype(int).tolist())

    all_probs_np = np.array(all_probs)
    all_labels_np = np.array(all_labels)
    metrics = compute_metrics(all_labels_np, all_probs_np)
    return total_loss / len(loader.dataset), metrics


# -----------------------------
# Plotting utilities
# -----------------------------

def plot_learning_curves(history: List[EpochStats], out_path: str) -> None:
    epochs = list(range(1, len(history) + 1))
    train_loss = [h.train_loss for h in history]
    val_loss = [h.val_loss for h in history]
    val_acc = [h.val_acc for h in history]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, train_loss, label="Train Loss", marker="o")
    ax1.plot(epochs, val_loss, label="Val Loss", marker="o")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(epochs, val_acc, label="Val Acc", color="green", marker="x")
    ax2.set_ylabel("Accuracy")

    plt.title("Learning Curves")
    fig.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Train baseline BiLSTM/GRU with GloVe-Twitter-200d")
    parser.add_argument("--rnn", type=str, default="lstm", choices=["lstm", "gru"], help="RNN type")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--freeze-embeddings", action="store_true", default=True)
    parser.add_argument("--unfreeze-embeddings", action="store_true", help="Unfreeze embeddings for finetuning")
    parser.add_argument("--patience", type=int, default=PATIENCE)
    args = parser.parse_args()

    freeze_embeddings = not args.unfreeze_embeddings

    ensure_dirs()

    print(f"Using device: {DEVICE}")

    # Data
    X, y, stoi, texts = preprocess_or_load_cache(os.getcwd())

    # Split train/val/test
    X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
        X, y, np.arange(len(y)), test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.5, random_state=RANDOM_SEED, stratify=y_temp
    )

    # Datasets and loaders
    train_ds = TweetsDataset(X_train, y_train)
    val_ds = TweetsDataset(X_val, y_val)
    test_ds = TweetsDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Embeddings
    glove_path = download_and_extract_glove(EMBEDDINGS_DIR)
    emb_matrix = build_embedding_matrix(stoi, glove_path, EMBED_DIM)

    # Model
    model = RNNClassifier(
        embedding_matrix=emb_matrix,
        rnn_type=args.rnn,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
        freeze_embeddings=freeze_embeddings,
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Training loop with early stopping on val F1
    best_f1 = -1.0
    best_epoch = -1
    best_state = None
    history: List[EpochStats] = []
    wait = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_metrics = evaluate(model, val_loader, criterion)
        history.append(
            EpochStats(
                train_loss=train_loss,
                val_loss=val_loss,
                val_acc=val_metrics["accuracy"],
                val_f1=val_metrics["f1"],
            )
        )

        print(
            f"Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | Val F1: {val_metrics['f1']:.4f}"
        )

        # Early stopping on F1
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_epoch = epoch
            best_state = {"model": model.state_dict()}
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                print("Early stopping triggered.")
                break

    # Save artifacts
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # Save best model
    if best_state is not None:
        model.load_state_dict(best_state["model"])  # ensure best
        torch.save(best_state["model"], os.path.join(MODELS_DIR, "bilstm_baseline.pt"))

    # Final evaluation on test
    test_loss, test_metrics = evaluate(model, test_loader, criterion)
    test_probs = []
    test_labels = []
    test_indices = []
    model.eval()
    with torch.no_grad():
        for i, (bx, by) in enumerate(test_loader):
            logits = model(bx.to(DEVICE))
            probs = torch.sigmoid(logits).cpu().numpy().tolist()
            test_probs.extend(probs)
            test_labels.extend(by.numpy().astype(int).tolist())
    y_pred_test = (np.array(test_probs) >= 0.5).astype(int)

    # Plot curves and confusion matrix
    plot_learning_curves(history, os.path.join(PLOTS_DIR, "learning_curves.png"))
    plot_confusion_matrix(np.array(test_labels), y_pred_test, os.path.join(PLOTS_DIR, "confusion_matrix.png"))

    # Save metrics JSON
    metrics_payload = {
        "best_epoch": int(best_epoch),
        "history": [h.__dict__ for h in history],
        "test": test_metrics,
    }
    with open(os.path.join(ARTIFACTS_DIR, "bilstm_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Save sample predictions CSV (first 200)
    # Use original texts for readability
    full_indices = np.arange(len(y))
    # Map test set indices back to original texts
    _, _, _, _, idx_val, idx_test = train_test_split(
        full_indices, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    idx_test = train_test_split(idx_val, test_size=0.5, random_state=RANDOM_SEED, stratify=y[idx_val])[1]

    sample_n = min(200, len(idx_test))
    sample_idx = idx_test[:sample_n]
    texts_df = pd.read_csv(CACHE_TEXTS)
    sample_rows = []
    for j, orig_i in enumerate(sample_idx):
        sample_rows.append(
            {
                "text": texts_df.loc[orig_i, "text"],
                "true_label": int(y[orig_i]),
                "pred_label": int(y_pred_test[j]),
                "prob": float(test_probs[j]),
            }
        )
    pd.DataFrame(sample_rows).to_csv(
        os.path.join(ARTIFACTS_DIR, "bilstm_sample_predictions.csv"), index=False
    )

    print(
        f"Best epoch: {best_epoch} | Test Acc: {test_metrics['accuracy']:.4f} "
        f"Precision: {test_metrics['precision']:.4f} Recall: {test_metrics['recall']:.4f} "
        f"F1: {test_metrics['f1']:.4f}"
    )
    print("Artifacts saved: models/bilstm_baseline.pt, artifacts/bilstm_metrics.json, plots/*.png")


if __name__ == "__main__":
    main()
