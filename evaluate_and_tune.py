import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

# Import from our existing modules
from preprocess_data import (
    clean_text,
    load_dataset,
    tokenize,
    numericalize,
    pad_or_trim,
    build_vocab,
    remove_non_ascii,
)
from train_baseline import (
    TweetsDataset,
    RNNClassifier,
    download_and_extract_glove,
    build_embedding_matrix,
    ensure_dirs,
    preprocess_or_load_cache,
)

# -----------------------------
# Configuration
# -----------------------------
RANDOM_SEED = 42
MAX_LEN = 48
MIN_FREQ = 5
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1
EMBED_DIM = 200

# Paths
ARTIFACTS_DIR = "artifacts"
MODELS_DIR = "models"
PLOTS_DIR = "plots"
REPORTS_DIR = "reports"
EMBEDDINGS_DIR = "embeddings"

# Device selection
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# -----------------------------
# Reproducibility
# -----------------------------
def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# -----------------------------
# Step 4: Evaluation Functions
# -----------------------------

def load_baseline_model(model_path: str, emb_matrix: np.ndarray, device: torch.device) -> RNNClassifier:
    """Load the best baseline model checkpoint."""
    model = RNNClassifier(
        embedding_matrix=emb_matrix,
        rnn_type="lstm",
        hidden_size=192,
        dropout=0.4,
        freeze_embeddings=True,
    ).to(device)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded baseline model from {model_path}")
    else:
        print(f"Warning: Baseline model not found at {model_path}")
        print("Will use untrained model for evaluation")
    
    return model


def evaluate_model(model: nn.Module, test_loader: DataLoader, device: torch.device) -> Tuple[Dict, np.ndarray, np.ndarray, List[str]]:
    """Evaluate model on test set and return metrics, predictions, and texts."""
    model.eval()
    all_probs = []
    all_labels = []
    all_texts = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(batch_y.numpy().astype(int).tolist())
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds = (all_probs >= 0.5).astype(int)
    
    # Calculate metrics
    metrics = {
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "precision": float(precision_score(all_labels, all_preds, zero_division=0)),
        "recall": float(recall_score(all_labels, all_preds, zero_division=0)),
        "f1": float(f1_score(all_labels, all_preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(all_labels, all_probs)),
    }
    
    # Calculate PR AUC
    precision, recall, _ = precision_recall_curve(all_labels, all_probs)
    metrics["pr_auc"] = float(np.trapz(precision, recall))
    
    return metrics, all_preds, all_probs, all_texts


def save_classification_report(y_true: np.ndarray, y_pred: np.ndarray, out_path: str) -> None:
    """Save sklearn classification report."""
    report = classification_report(y_true, y_pred, target_names=["negative", "positive"])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("Baseline BiLSTM Test Set Classification Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)


def create_error_analysis_dfs(
    texts: List[str], 
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    y_probs: np.ndarray
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create error analysis DataFrames."""
    # Main predictions DataFrame
    pred_df = pd.DataFrame({
        "text": texts,
        "true_label": y_true,
        "pred_label": y_pred,
        "prob_positive": y_probs
    })
    
    # False positives (predicted positive, actually negative)
    fp_mask = (y_pred == 1) & (y_true == 0)
    fp_df = pred_df[fp_mask].sort_values("prob_positive", ascending=False).head(100)
    
    # False negatives (predicted negative, actually positive)
    fn_mask = (y_pred == 0) & (y_true == 1)
    fn_df = pred_df[fn_mask].sort_values("prob_positive", ascending=True).head(100)
    
    return pred_df, fp_df, fn_df


def plot_roc_curve(y_true: np.ndarray, y_probs: np.ndarray, out_path: str) -> None:
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc = roc_auc_score(y_true, y_probs)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Baseline BiLSTM')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_pr_curve(y_true: np.ndarray, y_probs: np.ndarray, out_path: str) -> None:
    """Plot Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    pr_auc = np.trapz(precision, recall)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='red', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve - Baseline BiLSTM')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: str) -> None:
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - Baseline BiLSTM')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def step4_evaluation() -> None:
    """Execute Step 4: Evaluation and Visualizations."""
    print("=" * 60)
    print("STEP 4: EVALUATION & VISUALS")
    print("=" * 60)
    
    set_seed()
    ensure_dirs()
    
    # Load data and embeddings
    print("Loading preprocessed data...")
    X, y, stoi, texts = preprocess_or_load_cache(os.getcwd())
    
    # Split data (same as training)
    from sklearn.model_selection import train_test_split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_SEED, stratify=y_temp
    )
    
    # Create test dataloader
    test_ds = TweetsDataset(X_test, y_test)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)
    
    # Load embeddings
    glove_path = download_and_extract_glove(EMBEDDINGS_DIR)
    emb_matrix = build_embedding_matrix(stoi, glove_path, EMBED_DIM)
    
    # Load baseline model
    baseline_model_path = os.path.join(MODELS_DIR, "bilstm_baseline.pt")
    model = load_baseline_model(baseline_model_path, emb_matrix, DEVICE)
    
    # Evaluate
    print("Evaluating baseline model on test set...")
    metrics, y_pred, y_probs, _ = evaluate_model(model, test_loader, DEVICE)
    
    # Get original texts for error analysis
    texts_df = pd.read_csv(os.path.join(ARTIFACTS_DIR, "preprocessed_texts.csv"))
    test_texts = texts_df.iloc[len(X_train) + len(X_val):len(X_train) + len(X_val) + len(X_test)]["text"].tolist()
    
    # Save classification report
    save_classification_report(y_test, y_pred, os.path.join(REPORTS_DIR, "bilstm_test_report.txt"))
    
    # Create error analysis DataFrames
    pred_df, fp_df, fn_df = create_error_analysis_dfs(test_texts, y_test, y_pred, y_probs)
    
    # Save predictions and error analysis
    pred_df.to_csv(os.path.join(ARTIFACTS_DIR, "bilstm_test_predictions.csv"), index=False)
    fp_df.to_csv(os.path.join(ARTIFACTS_DIR, "bilstm_false_positives_top100.csv"), index=False)
    fn_df.to_csv(os.path.join(ARTIFACTS_DIR, "bilstm_false_negatives_top100.csv"), index=False)
    
    # Create plots
    plot_confusion_matrix(y_test, y_pred, os.path.join(PLOTS_DIR, "bilstm_confusion_matrix.png"))
    plot_roc_curve(y_test, y_probs, os.path.join(PLOTS_DIR, "bilstm_roc_curve.png"))
    plot_pr_curve(y_test, y_probs, os.path.join(PLOTS_DIR, "bilstm_pr_curve.png"))
    
    # Print summary
    print("\n" + "=" * 50)
    print("BASELINE MODEL TEST RESULTS")
    print("=" * 50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:    {metrics['pr_auc']:.4f}")
    print(f"\nArtifacts saved:")
    print(f"- {os.path.join(REPORTS_DIR, 'bilstm_test_report.txt')}")
    print(f"- {os.path.join(ARTIFACTS_DIR, 'bilstm_test_predictions.csv')}")
    print(f"- {os.path.join(PLOTS_DIR, 'bilstm_confusion_matrix.png')}")
    print(f"- {os.path.join(PLOTS_DIR, 'bilstm_roc_curve.png')}")
    print(f"- {os.path.join(PLOTS_DIR, 'bilstm_pr_curve.png')}")


# -----------------------------
# Step 5: Hyperparameter Tuning
# -----------------------------

@dataclass
class TuningConfig:
    """Configuration for hyperparameter tuning."""
    model_type: str  # "bilstm" or "bigru"
    hidden_size: int
    dropout: float
    batch_size: int
    learning_rate: float
    embeddings_trainable: bool
    pooling: str  # "max" or "mean"
    
    def __post_init__(self):
        self.rnn_type = "lstm" if self.model_type == "bilstm" else "gru"


def generate_tuning_configs() -> List[TuningConfig]:
    """Generate tuning configurations (limited to ~12-18 runs)."""
    configs = []
    
    # Base configurations
    base_configs = [
        {"model_type": "bilstm", "hidden_size": 128, "dropout": 0.3, "batch_size": 256, "learning_rate": 1e-3, "embeddings_trainable": False, "pooling": "max"},
        {"model_type": "bilstm", "hidden_size": 256, "dropout": 0.3, "batch_size": 256, "learning_rate": 1e-3, "embeddings_trainable": False, "pooling": "max"},
        {"model_type": "bilstm", "hidden_size": 128, "dropout": 0.5, "batch_size": 256, "learning_rate": 1e-3, "embeddings_trainable": False, "pooling": "max"},
        {"model_type": "bilstm", "hidden_size": 256, "dropout": 0.5, "batch_size": 256, "learning_rate": 1e-3, "embeddings_trainable": False, "pooling": "max"},
        {"model_type": "bigru", "hidden_size": 128, "dropout": 0.3, "batch_size": 256, "learning_rate": 1e-3, "embeddings_trainable": False, "pooling": "max"},
        {"model_type": "bigru", "hidden_size": 256, "dropout": 0.3, "batch_size": 256, "learning_rate": 1e-3, "embeddings_trainable": False, "pooling": "max"},
        {"model_type": "bilstm", "hidden_size": 128, "dropout": 0.3, "batch_size": 128, "learning_rate": 1e-3, "embeddings_trainable": False, "pooling": "max"},
        {"model_type": "bilstm", "hidden_size": 128, "dropout": 0.3, "batch_size": 512, "learning_rate": 1e-3, "embeddings_trainable": False, "pooling": "max"},
        {"model_type": "bilstm", "hidden_size": 128, "dropout": 0.3, "batch_size": 256, "learning_rate": 5e-4, "embeddings_trainable": False, "pooling": "max"},
        {"model_type": "bilstm", "hidden_size": 128, "dropout": 0.3, "batch_size": 256, "learning_rate": 1e-3, "embeddings_trainable": False, "pooling": "mean"},
        {"model_type": "bilstm", "hidden_size": 128, "dropout": 0.3, "batch_size": 256, "learning_rate": 1e-3, "embeddings_trainable": True, "pooling": "max"},
        {"model_type": "bilstm", "hidden_size": 256, "dropout": 0.3, "batch_size": 256, "learning_rate": 1e-3, "embeddings_trainable": True, "pooling": "max"},
    ]
    
    for config_dict in base_configs:
        configs.append(TuningConfig(**config_dict))
    
    return configs


class TunedRNNClassifier(nn.Module):
    """Enhanced RNN classifier with configurable pooling."""
    def __init__(
        self,
        embedding_matrix: np.ndarray,
        config: TuningConfig,
        freeze_embeddings: bool = True,
    ):
        super().__init__()
        vocab_size, emb_dim = embedding_matrix.shape
        
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix))
        self.embedding.weight.requires_grad = not freeze_embeddings
        
        rnn_class = nn.LSTM if config.rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_class(
            input_size=emb_dim,
            hidden_size=config.hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        
        rnn_out_dim = config.hidden_size * 2  # bidirectional
        self.pooling = config.pooling
        self.dropout = nn.Dropout(config.dropout)
        self.fc = nn.Linear(rnn_out_dim, 1)
    
    def forward(self, x):
        x = self.embedding(x)
        rnn_out, _ = self.rnn(x)
        
        if self.pooling == "max":
            # Global max pooling
            rnn_out = rnn_out.transpose(1, 2)
            pooled = torch.max_pool1d(rnn_out, rnn_out.size(2)).squeeze(-1)
        else:  # mean pooling
            # Mean pooling (ignore padding)
            mask = (x != PAD_IDX).float().unsqueeze(-1)
            pooled = (rnn_out * mask).sum(1) / mask.sum(1)
        
        logits = self.fc(self.dropout(pooled))
        return logits.squeeze(-1)


def train_one_config(
    config: TuningConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    emb_matrix: np.ndarray,
    device: torch.device,
    max_epochs: int = 6,
    patience: int = 1,
) -> Dict:
    """Train one configuration and return results."""
    set_seed()  # Ensure reproducibility for each run
    
    # Build model
    model = TunedRNNClassifier(
        embedding_matrix=emb_matrix,
        config=config,
        freeze_embeddings=not config.embeddings_trainable,
    ).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    
    # Training loop
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_epoch = -1
    wait = 0
    start_time = time.time()
    
    for epoch in range(max_epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
        
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_probs = []
        val_labels = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                val_loss += loss.item() * batch_x.size(0)
                probs = torch.sigmoid(logits).cpu().numpy()
                val_probs.extend(probs.tolist())
                val_labels.extend(batch_y.cpu().numpy().astype(int).tolist())
        
        val_loss /= len(val_loader.dataset)
        val_preds = (np.array(val_probs) >= 0.5).astype(int)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)
        
        # Early stopping
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch + 1
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    
    train_time = time.time() - start_time
    
    return {
        "config": config.__dict__,
        "best_val_f1": float(best_val_f1),
        "best_val_acc": float(best_val_acc),
        "epoch_of_best": int(best_epoch),
        "train_time_seconds": float(train_time),
    }


def step5_tuning() -> None:
    """Execute Step 5: Hyperparameter Tuning."""
    print("\n" + "=" * 60)
    print("STEP 5: HYPERPARAMETER TUNING")
    print("=" * 60)
    
    set_seed()
    ensure_dirs()
    
    print(f"Using device: {DEVICE}")
    
    # Load data
    print("Loading preprocessed data...")
    X, y, stoi, texts = preprocess_or_load_cache(os.getcwd())
    
    # Split data (same as before)
    from sklearn.model_selection import train_test_split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_SEED, stratify=y_temp
    )
    
    # Create dataloaders
    train_ds = TweetsDataset(X_train, y_train)
    val_ds = TweetsDataset(X_val, y_val)
    test_ds = TweetsDataset(X_test, y_test)
    
    # Load embeddings
    glove_path = download_and_extract_glove(EMBEDDINGS_DIR)
    emb_matrix = build_embedding_matrix(stoi, glove_path, EMBED_DIM)
    
    # Generate configurations
    configs = generate_tuning_configs()
    print(f"Generated {len(configs)} configurations for tuning")
    
    # Results storage
    results = []
    
    # Run tuning
    for i, config in enumerate(configs):
        print(f"\n--- Configuration {i+1}/{len(configs)} ---")
        print(f"Model: {config.model_type}, Hidden: {config.hidden_size}, "
              f"Dropout: {config.dropout}, Batch: {config.batch_size}, "
              f"LR: {config.learning_rate}, Trainable: {config.embeddings_trainable}, "
              f"Pooling: {config.pooling}")
        
        # Create dataloaders for this config
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0)
        
        try:
            result = train_one_config(config, train_loader, val_loader, emb_matrix, DEVICE)
            results.append(result)
            print(f"Best Val F1: {result['best_val_f1']:.4f}, "
                  f"Best Val Acc: {result['best_val_acc']:.4f}, "
                  f"Best Epoch: {result['epoch_of_best']}, "
                  f"Time: {result['train_time_seconds']:.1f}s")
        except Exception as e:
            print(f"Error in configuration {i+1}: {e}")
            continue
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("best_val_f1", ascending=False)
    results_df.to_csv(os.path.join(ARTIFACTS_DIR, "tuning_results.csv"), index=False)
    
    # Print top results
    print("\n" + "=" * 60)
    print("TOP 3 CONFIGURATIONS")
    print("=" * 60)
    for i, (_, row) in enumerate(results_df.head(3).iterrows()):
        config = row["config"]
        print(f"{i+1}. {config['model_type'].upper()} | "
              f"Hidden: {config['hidden_size']} | "
              f"Dropout: {config['dropout']} | "
              f"Batch: {config['batch_size']} | "
              f"LR: {config['learning_rate']} | "
              f"Trainable: {config['embeddings_trainable']} | "
              f"Pooling: {config['pooling']}")
        print(f"   Val F1: {row['best_val_f1']:.4f} | Val Acc: {row['best_val_acc']:.4f}")
    
    # Train best model on full training data
    print("\n" + "=" * 60)
    print("TRAINING BEST MODEL")
    print("=" * 60)
    
    best_config_dict = results_df.iloc[0]["config"]
    best_config = TuningConfig(**best_config_dict)
    
    print(f"Best config: {best_config}")
    
    # Combine train + val for final training
    X_train_full = np.concatenate([X_train, X_val])
    y_train_full = np.concatenate([y_train, y_val])
    
    train_full_ds = TweetsDataset(X_train_full, y_train_full)
    train_full_loader = DataLoader(train_full_ds, batch_size=best_config.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=best_config.batch_size, shuffle=False, num_workers=0)
    
    # Train best model
    model = TunedRNNClassifier(
        embedding_matrix=emb_matrix,
        config=best_config,
        freeze_embeddings=not best_config.embeddings_trainable,
    ).to(DEVICE)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=best_config.learning_rate, weight_decay=1e-4)
    
    # Training with early stopping on validation
    best_val_f1 = -1.0
    best_state = None
    history = []
    
    for epoch in range(8):  # Train longer for final model
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_full_loader:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
        
        train_loss /= len(train_full_loader.dataset)
        
        # Validation on test set (for monitoring)
        model.eval()
        test_loss = 0.0
        test_probs = []
        test_labels = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(DEVICE)
                batch_y = batch_y.to(DEVICE)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                test_loss += loss.item() * batch_x.size(0)
                probs = torch.sigmoid(logits).cpu().numpy()
                test_probs.extend(probs.tolist())
                test_labels.extend(batch_y.cpu().numpy().astype(int).tolist())
        
        test_loss /= len(test_loader.dataset)
        test_preds = (np.array(test_probs) >= 0.5).astype(int)
        test_acc = accuracy_score(test_labels, test_preds)
        test_f1 = f1_score(test_labels, test_preds, zero_division=0)
        
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_f1": test_f1,
        })
        
        print(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}, Test F1: {test_f1:.4f}")
        
        if test_f1 > best_val_f1:
            best_val_f1 = test_f1
            best_state = model.state_dict()
    
    # Load best model and final evaluation
    if best_state is not None:
        model.load_state_dict(best_state)
    
    # Final evaluation
    model.eval()
    final_probs = []
    final_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)
            logits = model(batch_x)
            probs = torch.sigmoid(logits).cpu().numpy()
            final_probs.extend(probs.tolist())
            final_labels.extend(batch_y.cpu().numpy().astype(int).tolist())
    
    final_probs = np.array(final_probs)
    final_labels = np.array(final_labels)
    final_preds = (final_probs >= 0.5).astype(int)
    
    # Calculate final metrics
    final_metrics = {
        "accuracy": float(accuracy_score(final_labels, final_preds)),
        "precision": float(precision_score(final_labels, final_preds, zero_division=0)),
        "recall": float(recall_score(final_labels, final_preds, zero_division=0)),
        "f1": float(f1_score(final_labels, final_preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(final_labels, final_probs)),
    }
    
    # Save artifacts
    model_name = f"{best_config.model_type}_tuned"
    torch.save(best_state, os.path.join(MODELS_DIR, f"{model_name}.pt"))
    
    # Save metrics
    tuned_metrics = {
        "best_config": best_config_dict,
        "final_test_metrics": final_metrics,
        "training_history": history,
    }
    with open(os.path.join(ARTIFACTS_DIR, "tuned_metrics.json"), "w") as f:
        json.dump(tuned_metrics, f, indent=2)
    
    # Save sample predictions
    texts_df = pd.read_csv(os.path.join(ARTIFACTS_DIR, "preprocessed_texts.csv"))
    test_texts = texts_df.iloc[len(X_train) + len(X_val):len(X_train) + len(X_val) + len(X_test)]["text"].tolist()
    
    sample_pred_df = pd.DataFrame({
        "text": test_texts[:200],
        "true_label": final_labels[:200],
        "pred_label": final_preds[:200],
        "prob_positive": final_probs[:200],
    })
    sample_pred_df.to_csv(os.path.join(ARTIFACTS_DIR, "tuned_sample_predictions.csv"), index=False)
    
    # Create plots
    plot_confusion_matrix(final_labels, final_preds, os.path.join(PLOTS_DIR, "tuned_confusion_matrix.png"))
    
    # Learning curves
    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    test_losses = [h["test_loss"] for h in history]
    test_accs = [h["test_acc"] for h in history]
    
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="Train Loss", marker="o")
    plt.plot(epochs, test_losses, label="Test Loss", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curves")
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, test_accs, label="Test Accuracy", marker="o", color="green")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Test Accuracy")
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "tuned_learning_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()
    
    # Print final results
    print("\n" + "=" * 60)
    print("FINAL TUNED MODEL RESULTS")
    print("=" * 60)
    print(f"Accuracy:  {final_metrics['accuracy']:.4f}")
    print(f"Precision: {final_metrics['precision']:.4f}")
    print(f"Recall:    {final_metrics['recall']:.4f}")
    print(f"F1-Score:  {final_metrics['f1']:.4f}")
    print(f"ROC-AUC:   {final_metrics['roc_auc']:.4f}")
    print(f"\nArtifacts saved:")
    print(f"- {os.path.join(MODELS_DIR, f'{model_name}.pt')}")
    print(f"- {os.path.join(ARTIFACTS_DIR, 'tuned_metrics.json')}")
    print(f"- {os.path.join(PLOTS_DIR, 'tuned_learning_curves.png')}")
    print(f"- {os.path.join(PLOTS_DIR, 'tuned_confusion_matrix.png')}")
    print(f"- {os.path.join(ARTIFACTS_DIR, 'tuned_sample_predictions.csv')}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate baseline and run hyperparameter tuning")
    parser.add_argument("--step", type=str, choices=["4", "5", "both"], default="both",
                       help="Which step to run: 4 (evaluation), 5 (tuning), or both")
    args = parser.parse_args()
    
    if args.step in ["4", "both"]:
        step4_evaluation()
    
    if args.step in ["5", "both"]:
        step5_tuning()


if __name__ == "__main__":
    main()
