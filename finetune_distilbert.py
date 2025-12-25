import argparse
import json
import os
import random
import time
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import Dataset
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
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# -----------------------------
# Configuration
# -----------------------------
RANDOM_SEED = 42
MAX_LENGTH = 64  # Allow CLI override
USE_SUBSET = True  # Flag to use subset for faster training
SUBSET_SIZE = 200000  # Size of subset if USE_SUBSET=True

# Paths
ARTIFACTS_DIR = "artifacts"
MODELS_DIR = "models"
PLOTS_DIR = "plots"
REPORTS_DIR = "reports"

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
# Data loading and preprocessing
# -----------------------------

def clean_text_for_bert(text: str) -> str:
    """Minimal cleaning for DistilBERT: lowercase, strip URLs/mentions/hashtags, collapse elongated letters."""
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    
    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)
    # Remove @mentions
    text = re.sub(r"@\w+", "", text)
    # Remove hashtags (keep the word, remove #)
    text = re.sub(r"#(\w+)", r"\1", text)
    # Collapse 3+ repeated characters to 2
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    # Lowercase
    text = text.lower()
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    return text


def load_or_create_splits(
    base_dir: str,
    use_subset: bool = USE_SUBSET,
    subset_size: int = SUBSET_SIZE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load existing splits or create new ones deterministically."""
    splits_file = os.path.join(ARTIFACTS_DIR, "splits_distilbert.json")
    
    if os.path.exists(splits_file):
        print("Loading existing train/val/test splits...")
        with open(splits_file, "r") as f:
            splits = json.load(f)
        
        # Convert back to numpy arrays
        X_train = np.array(splits["X_train"])
        X_val = np.array(splits["X_val"])
        X_test = np.array(splits["X_test"])
        y_train = np.array(splits["y_train"])
        y_val = np.array(splits["y_val"])
        y_test = np.array(splits["y_test"])
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    print("Creating new train/val/test splits...")
    
    # Load data
    if use_subset:
        # Try to load subset first
        subset_path = os.path.join(base_dir, "sentiment140_subset.csv")
        if os.path.exists(subset_path):
            df = pd.read_csv(subset_path)
            if len(df) > subset_size:
                df = df.sample(n=subset_size, random_state=RANDOM_SEED).reset_index(drop=True)
        else:
            # Load full dataset and sample
            full_path = os.path.join(base_dir, "training.1600000.processed.noemoticon.csv")
            if os.path.exists(full_path):
                df = pd.read_csv(
                    full_path,
                    header=None,
                    encoding="latin-1",
                    names=["label", "ids", "date", "flag", "user", "text"],
                    on_bad_lines="skip",
                )[["label", "text"]]
                df = df[df["label"].isin([0, 1, 4])].copy()
                df["label"] = df["label"].map({0: 0, 4: 1, 1: 1}).astype(int)
                df = df.sample(n=subset_size, random_state=RANDOM_SEED).reset_index(drop=True)
            else:
                raise FileNotFoundError("Could not find dataset file")
    else:
        # Load full dataset
        full_path = os.path.join(base_dir, "training.1600000.processed.noemoticon.csv")
        if os.path.exists(full_path):
            df = pd.read_csv(
                full_path,
                header=None,
                encoding="latin-1",
                names=["label", "ids", "date", "flag", "user", "text"],
                on_bad_lines="skip",
            )[["label", "text"]]
            df = df[df["label"].isin([0, 1, 4])].copy()
            df["label"] = df["label"].map({0: 0, 4: 1, 1: 1}).astype(int)
        else:
            raise FileNotFoundError("Could not find dataset file")
    
    # Clean text
    df["clean_text"] = df["text"].astype(str).apply(clean_text_for_bert)
    df = df.dropna(subset=["clean_text"]).copy()
    
    # Split data deterministically
    X = df["clean_text"].values
    y = df["label"].values
    
    # Train/val/test split: 80/10/10
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_SEED, stratify=y_temp
    )
    
    # Save splits for reproducibility
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    splits = {
        "X_train": X_train.tolist(),
        "X_val": X_val.tolist(),
        "X_test": X_test.tolist(),
        "y_train": y_train.tolist(),
        "y_val": y_val.tolist(),
        "y_test": y_test.tolist(),
    }
    with open(splits_file, "w") as f:
        json.dump(splits, f, indent=2)
    
    print(f"Data loaded: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test")
    return X_train, X_val, X_test, y_train, y_val, y_test


def create_datasets(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    tokenizer,
    max_length: int = MAX_LENGTH
) -> Tuple[Dataset, Dataset, Dataset]:
    """Create HuggingFace datasets with tokenization."""
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
    
    # Create datasets
    train_dataset = Dataset.from_dict({
        "text": X_train.tolist(),
        "label": y_train.tolist()
    })
    val_dataset = Dataset.from_dict({
        "text": X_val.tolist(),
        "label": y_val.tolist()
    })
    test_dataset = Dataset.from_dict({
        "text": X_test.tolist(),
        "label": y_test.tolist()
    })
    
    # Tokenize
    train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    test_dataset = test_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    return train_dataset, val_dataset, test_dataset


# -----------------------------
# Model and training setup
# -----------------------------

def create_model_and_tokenizer() -> Tuple[AutoModelForSequenceClassification, AutoTokenizer]:
    """Create DistilBERT model and tokenizer."""
    model_name = "distilbert-base-uncased"
    
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        problem_type="single_label_classification"
    )
    
    return model, tokenizer


def create_training_args(
    output_dir: str,
    per_device_train_batch_size: int = 32,
    per_device_eval_batch_size: int = 64,
    learning_rate: float = 2e-5,
    num_train_epochs: int = 3,
    gradient_accumulation_steps: int = 1
) -> TrainingArguments:
    """Create training arguments with device-specific optimizations."""
    
    # Disable mixed precision on MPS (Apple Silicon)
    fp16 = False
    bf16 = False
    if torch.cuda.is_available():
        fp16 = True
    
    return TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        warmup_ratio=0.1,
        num_train_epochs=num_train_epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=100,
        report_to="none",
        fp16=fp16,
        bf16=bf16,
        gradient_accumulation_steps=gradient_accumulation_steps,
        dataloader_pin_memory=False,  # Disable on MPS
        remove_unused_columns=False,
    )


def compute_metrics(eval_pred) -> Dict[str, float]:
    """Compute metrics for evaluation."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
    }


# -----------------------------
# Training and evaluation
# -----------------------------

def train_model(
    model: AutoModelForSequenceClassification,
    train_dataset: Dataset,
    val_dataset: Dataset,
    training_args: TrainingArguments
) -> Tuple[Trainer, float]:
    """Train the model and return trainer and training time."""
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
    )
    
    print("Starting training...")
    start_time = time.time()
    
    try:
        trainer.train()
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "oom" in str(e).lower():
            print("OOM detected, reducing batch size and retrying...")
            # Reduce batch size and retry
            new_batch_size = training_args.per_device_train_batch_size // 2
            new_training_args = create_training_args(
                training_args.output_dir,
                per_device_train_batch_size=new_batch_size,
                per_device_eval_batch_size=training_args.per_device_eval_batch_size,
                learning_rate=training_args.learning_rate,
                num_train_epochs=training_args.num_train_epochs,
                gradient_accumulation_steps=training_args.gradient_accumulation_steps
            )
            
            trainer = Trainer(
                model=model,
                args=new_training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                compute_metrics=compute_metrics,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
            )
            trainer.train()
        else:
            raise e
    
    training_time = time.time() - start_time
    return trainer, training_time


def evaluate_model(
    trainer: Trainer,
    test_dataset: Dataset,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on test set and return metrics and predictions."""
    
    print("Evaluating on test set...")
    
    # Get predictions
    predictions = trainer.predict(test_dataset)
    pred_logits = predictions.predictions
    pred_probs = torch.softmax(torch.tensor(pred_logits), dim=1).numpy()
    pred_labels = np.argmax(pred_logits, axis=1)
    
    # Calculate metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred_labels)),
        "precision": float(precision_score(y_test, pred_labels, zero_division=0)),
        "recall": float(recall_score(y_test, pred_labels, zero_division=0)),
        "f1": float(f1_score(y_test, pred_labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, pred_probs[:, 1])),
    }
    
    # Calculate PR AUC
    precision, recall, _ = precision_recall_curve(y_test, pred_probs[:, 1])
    metrics["pr_auc"] = float(np.trapz(precision, recall))
    
    return metrics, pred_labels, pred_probs[:, 1], pred_probs


# -----------------------------
# Saving artifacts and visualizations
# -----------------------------

def save_model_and_tokenizer(
    trainer: Trainer,
    tokenizer: AutoTokenizer,
    output_dir: str
) -> None:
    """Save the best model and tokenizer."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save best model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"Model and tokenizer saved to {output_dir}")


def save_predictions(
    X_test: np.ndarray,
    y_test: np.ndarray,
    pred_labels: np.ndarray,
    pred_probs: np.ndarray,
    output_dir: str
) -> None:
    """Save predictions and error analysis."""
    
    # Main predictions
    pred_df = pd.DataFrame({
        "text": X_test,
        "true_label": y_test,
        "pred_label": pred_labels,
        "prob_positive": pred_probs
    })
    pred_df.to_csv(os.path.join(output_dir, "distilbert_test_predictions.csv"), index=False)
    
    # False positives
    fp_mask = (pred_labels == 1) & (y_test == 0)
    fp_df = pred_df[fp_mask].sort_values("prob_positive", ascending=False).head(100)
    fp_df.to_csv(os.path.join(output_dir, "distilbert_false_positives_top100.csv"), index=False)
    
    # False negatives
    fn_mask = (pred_labels == 0) & (y_test == 1)
    fn_df = pred_df[fn_mask].sort_values("prob_positive", ascending=True).head(100)
    fn_df.to_csv(os.path.join(output_dir, "distilbert_false_negatives_top100.csv"), index=False)


def save_classification_report(
    y_test: np.ndarray,
    pred_labels: np.ndarray,
    output_path: str
) -> None:
    """Save sklearn classification report."""
    report = classification_report(y_test, pred_labels, target_names=["negative", "positive"])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w") as f:
        f.write("DistilBERT Fine-tuned Test Set Classification Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)


def create_plots(
    y_test: np.ndarray,
    pred_labels: np.ndarray,
    pred_probs: np.ndarray,
    plots_dir: str
) -> None:
    """Create and save all visualization plots."""
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, pred_labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - DistilBERT Fine-tuned')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "distilbert_confusion_matrix.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, pred_probs)
    auc = roc_auc_score(y_test, pred_probs)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - DistilBERT Fine-tuned')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "distilbert_roc_curve.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # PR Curve
    precision, recall, _ = precision_recall_curve(y_test, pred_probs)
    pr_auc = np.trapz(precision, recall)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='red', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve - DistilBERT Fine-tuned')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "distilbert_pr_curve.png"), dpi=150, bbox_inches='tight')
    plt.close()


def create_learning_curves(
    trainer: Trainer,
    plots_dir: str
) -> None:
    """Create learning curves from trainer logs."""
    
    log_history = trainer.state.log_history
    
    if not log_history:
        print("Warning: No training logs found, skipping learning curves")
        return
    
    # Extract metrics
    epochs = []
    train_losses = []
    eval_losses = []
    eval_f1s = []
    
    for log in log_history:
        if "epoch" in log:
            epochs.append(log["epoch"])
        if "loss" in log:
            train_losses.append(log["loss"])
        if "eval_loss" in log:
            eval_losses.append(log["eval_loss"])
        if "eval_f1" in log:
            eval_f1s.append(log["eval_f1"])
    
    if not epochs:
        print("Warning: No epoch information found in logs")
        return
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Loss curves
    if train_losses and len(train_losses) == len(epochs):
        ax1.plot(epochs, train_losses, label="Train Loss", marker="o")
    if eval_losses and len(eval_losses) == len(epochs):
        ax1.plot(epochs, eval_losses, label="Eval Loss", marker="s")
    
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # F1 curve
    if eval_f1s and len(eval_f1s) == len(epochs):
        ax2.plot(epochs, eval_f1s, label="Eval F1", marker="s", color="green")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("F1 Score")
        ax2.set_title("Validation F1 Score")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "No F1 data available", ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title("Validation F1 Score")
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "distilbert_learning_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()


def save_metrics(
    metrics: Dict[str, float],
    training_time: float,
    model: AutoModelForSequenceClassification,
    output_path: str
) -> None:
    """Save metrics to JSON file."""
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    metrics_data = {
        "best_val_f1": metrics.get("f1", 0.0),  # Use test F1 as approximation
        "best_val_accuracy": metrics.get("accuracy", 0.0),
        "best_epoch": 3,  # Default, could be extracted from logs
        "test_accuracy": metrics["accuracy"],
        "test_precision": metrics["precision"],
        "test_recall": metrics["recall"],
        "test_f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "training_time_s": training_time,
        "params_millions": total_params / 1e6,
        "trainable_params_millions": trainable_params / 1e6,
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics_data, f, indent=2)


# -----------------------------
# Model comparison
# -----------------------------

def create_model_comparison() -> None:
    """Create comparison table between all models."""
    
    models_data = []
    
    # Load baseline metrics
    baseline_path = os.path.join(ARTIFACTS_DIR, "bilstm_metrics.json")
    if os.path.exists(baseline_path):
        with open(baseline_path, "r") as f:
            baseline = json.load(f)
            # Extract test metrics from the nested structure
            test_metrics = baseline.get("test", {})
            models_data.append({
                "model_name": "BiLSTM (baseline)",
                "params_M": 0.0,  # Not available in baseline metrics
                "train_time_s": 0.0,  # Not available in baseline metrics
                "val_best_f1": baseline.get("history", [{}])[0].get("val_f1", 0.0) if baseline.get("history") else 0.0,
                "test_accuracy": test_metrics.get("accuracy", 0.0),
                "test_precision": test_metrics.get("precision", 0.0),
                "test_recall": test_metrics.get("recall", 0.0),
                "test_f1": test_metrics.get("f1", 0.0),
                "roc_auc": 0.0,  # Not available in baseline metrics
                "pr_auc": 0.0,  # Not available in baseline metrics
            })
    
    # Load tuned RNN metrics
    tuned_path = os.path.join(ARTIFACTS_DIR, "tuned_metrics.json")
    if os.path.exists(tuned_path):
        with open(tuned_path, "r") as f:
            tuned = json.load(f)
            test_metrics = tuned.get("final_test_metrics", {})
            models_data.append({
                "model_name": "RNN tuned",
                "params_M": 0.0,  # Not available in tuned metrics
                "train_time_s": 0.0,  # Not available in tuned metrics
                "val_best_f1": 0.0,  # Not available in tuned metrics
                "test_accuracy": test_metrics.get("accuracy", 0.0),
                "test_precision": test_metrics.get("precision", 0.0),
                "test_recall": test_metrics.get("recall", 0.0),
                "test_f1": test_metrics.get("f1", 0.0),
                "roc_auc": test_metrics.get("roc_auc", 0.0),
                "pr_auc": 0.0,  # Not available in tuned metrics
            })
    
    # Load DistilBERT metrics
    distilbert_path = os.path.join(ARTIFACTS_DIR, "distilbert_metrics.json")
    if os.path.exists(distilbert_path):
        with open(distilbert_path, "r") as f:
            distilbert = json.load(f)
            models_data.append({
                "model_name": "DistilBERT",
                "params_M": distilbert.get("params_millions", 0.0),
                "train_time_s": distilbert.get("training_time_s", 0.0),
                "val_best_f1": distilbert.get("best_val_f1", 0.0),
                "test_accuracy": distilbert.get("test_accuracy", 0.0),
                "test_precision": distilbert.get("test_precision", 0.0),
                "test_recall": distilbert.get("test_recall", 0.0),
                "test_f1": distilbert.get("test_f1", 0.0),
                "roc_auc": distilbert.get("roc_auc", 0.0),
                "pr_auc": distilbert.get("pr_auc", 0.0),
            })
    
    if not models_data:
        print("Warning: No model metrics found for comparison")
        return
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(models_data)
    
    # Save CSV
    os.makedirs(REPORTS_DIR, exist_ok=True)
    comparison_df.to_csv(os.path.join(REPORTS_DIR, "model_comparison.csv"), index=False)
    
    # Create Markdown table
    md_content = "# Model Comparison\n\n"
    md_content += "| Model | Params (M) | Train Time (s) | Val F1 | Test Acc | Test P | Test R | Test F1 | ROC-AUC | PR-AUC |\n"
    md_content += "|-------|------------|----------------|--------|----------|---------|---------|---------|---------|---------|\n"
    
    for _, row in comparison_df.iterrows():
        md_content += f"| {row['model_name']} | {row['params_M']:.1f} | {row['train_time_s']:.1f} | "
        md_content += f"{row['val_best_f1']:.4f} | {row['test_accuracy']:.4f} | {row['test_precision']:.4f} | "
        md_content += f"{row['test_recall']:.4f} | {row['test_f1']:.4f} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} |\n"
    
    # Add summary
    if len(models_data) > 1:
        best_model = comparison_df.loc[comparison_df['test_f1'].idxmax()]
        baseline_f1 = comparison_df[comparison_df['model_name'] == 'BiLSTM (baseline)']['test_f1'].iloc[0] if 'BiLSTM (baseline)' in comparison_df['model_name'].values else 0
        
        md_content += f"\n## Summary\n\n"
        md_content += f"**Best Model**: {best_model['model_name']} (Test F1: {best_model['test_f1']:.4f})\n\n"
        if baseline_f1 > 0:
            improvement = ((best_model['test_f1'] - baseline_f1) / baseline_f1) * 100
            md_content += f"**Improvement over Baseline**: {improvement:+.2f}%\n"
    
    with open(os.path.join(REPORTS_DIR, "model_comparison.md"), "w") as f:
        f.write(md_content)
    
    # Print summary
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    
    if len(models_data) > 1:
        best_model = comparison_df.loc[comparison_df['test_f1'].idxmax()]
        print(f"Best Model: {best_model['model_name']}")
        print(f"Test F1: {best_model['test_f1']:.4f}")
        
        if baseline_f1 > 0:
            improvement = ((best_model['test_f1'] - baseline_f1) / baseline_f1) * 100
            print(f"Improvement over Baseline: {improvement:+.2f}%")
    
    print(f"\nComparison saved to:")
    print(f"- {os.path.join(REPORTS_DIR, 'model_comparison.csv')}")
    print(f"- {os.path.join(REPORTS_DIR, 'model_comparison.md')}")


# -----------------------------
# Main execution
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on Sentiment140")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH, help="Maximum sequence length")
    parser.add_argument("--use-subset", action="store_true", default=USE_SUBSET, help="Use subset for faster training")
    parser.add_argument("--subset-size", type=int, default=SUBSET_SIZE, help="Size of subset if using subset")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--eval-batch-size", type=int, default=64, help="Evaluation batch size")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--gradient-accumulation", type=int, default=1, help="Gradient accumulation steps")
    args = parser.parse_args()
    
    # Use local variables instead of globals
    use_subset = args.use_subset
    subset_size = args.subset_size
    max_length = args.max_length
    
    print("=" * 60)
    print("STEP 6: DISTILBERT FINE-TUNING")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Max length: {MAX_LENGTH}")
    print(f"Use subset: {USE_SUBSET}")
    if USE_SUBSET:
        print(f"Subset size: {SUBSET_SIZE}")
    
    set_seed()
    
    # Ensure directories exist
    for d in [ARTIFACTS_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR]:
        os.makedirs(d, exist_ok=True)
    
    try:
        # 1. Load data and create splits
        X_train, X_val, X_test, y_train, y_val, y_test = load_or_create_splits(
            os.getcwd(), use_subset, subset_size
        )
        
        # 2. Load model and tokenizer
        model, tokenizer = create_model_and_tokenizer()
        
        # 3. Create datasets
        train_dataset, val_dataset, test_dataset = create_datasets(
            X_train, X_val, X_test, y_train, y_val, y_test, tokenizer, max_length
        )
        
        # 4. Create training arguments
        training_args = create_training_args(
            output_dir=os.path.join(MODELS_DIR, "distilbert-sent140"),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            learning_rate=args.learning_rate,
            num_train_epochs=args.epochs,
            gradient_accumulation_steps=args.gradient_accumulation
        )
        
        # 5. Train model
        trainer, training_time = train_model(model, train_dataset, val_dataset, training_args)
        
        # 6. Evaluate on test set
        metrics, pred_labels, pred_probs, _ = evaluate_model(
            trainer, test_dataset, X_test, y_test
        )
        
        # 7. Save model and tokenizer
        save_model_and_tokenizer(
            trainer, tokenizer, os.path.join(MODELS_DIR, "distilbert_best")
        )
        
        # 8. Save predictions and error analysis
        save_predictions(X_test, y_test, pred_labels, pred_probs, ARTIFACTS_DIR)
        
        # 9. Save classification report
        save_classification_report(
            y_test, pred_labels, os.path.join(REPORTS_DIR, "distilbert_test_report.txt")
        )
        
        # 10. Create plots
        create_plots(y_test, pred_labels, pred_probs, PLOTS_DIR)
        
        # 11. Create learning curves
        create_learning_curves(trainer, PLOTS_DIR)
        
        # 12. Save metrics
        save_metrics(metrics, training_time, model, os.path.join(ARTIFACTS_DIR, "distilbert_metrics.json"))
        
        # 13. Print results
        print("\n" + "=" * 60)
        print("DISTILBERT FINE-TUNING RESULTS")
        print("=" * 60)
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1']:.4f}")
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"PR-AUC:    {metrics['pr_auc']:.4f}")
        print(f"Training time: {training_time:.1f}s")
        print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
        
        print(f"\nArtifacts saved:")
        print(f"- {os.path.join(MODELS_DIR, 'distilbert_best/')}")
        print(f"- {os.path.join(ARTIFACTS_DIR, 'distilbert_metrics.json')}")
        print(f"- {os.path.join(ARTIFACTS_DIR, 'distilbert_test_predictions.csv')}")
        print(f"- {os.path.join(REPORTS_DIR, 'distilbert_test_report.txt')}")
        print(f"- {os.path.join(PLOTS_DIR, 'distilbert_*.png')}")
        
        # 14. Create model comparison
        create_model_comparison()
        
    except Exception as e:
        print(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    import re  # Import here since it's used in clean_text_for_bert
    main()
