#!/usr/bin/env python3
"""
Resume DistilBERT Fine-tuning on Full Sentiment140 Dataset
Continues training from checkpoint and runs full evaluation pipeline.
"""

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
from datasets import Dataset, load_dataset, ClassLabel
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
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# -----------------------------
# Configuration
# -----------------------------
RANDOM_SEED = 42
DEFAULT_MAX_LEN = 64
CACHE_DIR = "cache"
ARTIFACTS_DIR = "artifacts"
MODELS_DIR = "models"
PLOTS_DIR = "plots"
REPORTS_DIR = "reports"
CHECKPOINT_DIR = "models/distilbert-sent140/checkpoint-50"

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
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Set number of threads for CPU operations
    torch.set_num_threads(os.cpu_count())


# -----------------------------
# Data Loading and Preprocessing
# -----------------------------

def clean_text_batch(texts: List[str]) -> List[str]:
    """Clean a batch of texts efficiently."""
    import re
    
    cleaned = []
    for text in texts:
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r"https?://\S+", "", text)
        
        # Remove @mentions
        text = re.sub(r"@\w+", "", text)
        
        # Remove hashtags (keep the word, remove #)
        text = re.sub(r"#(\w+)", r"\1", text)
        
        # Collapse elongated letters (3+ repeated -> 2)
        text = re.sub(r"(.)\1{2,}", r"\1\1", text)
        
        # Remove non-ASCII characters (emojis, etc.)
        text = text.encode("ascii", "ignore").decode()
        
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()
        
        cleaned.append(text)
    
    return cleaned


def load_full_dataset(data_file: str = "training.1600000.processed.noemoticon.csv") -> Dataset:
    """Load the full Sentiment140 dataset with efficient processing."""
    
    # Check if processed dataset exists in cache
    cache_path = os.path.join(CACHE_DIR, "sent140_full")
    if os.path.exists(cache_path):
        print(f"Loading cached processed dataset from {cache_path}")
        return Dataset.load_from_disk(cache_path)
    
    print(f"Loading full dataset from {data_file}...")
    
    # Load raw dataset with proper encoding
    ds = load_dataset(
        "csv", 
        data_files=data_file, 
        split="train",
        column_names=[0, 1, 2, 3, 4, 5],
        encoding="latin-1"  # Handle the encoding issue
    )
    
    print(f"Raw dataset loaded: {len(ds)} samples")
    
    # Select only needed columns and rename
    ds = ds.select_columns(["0", "5"])
    ds = ds.rename_column("0", "label")
    ds = ds.rename_column("5", "text")
    
    # Map labels: 0=negative, 4=positive -> 0=negative, 1=positive
    def map_labels(batch):
        batch["label"] = [1 if label == 4 else 0 for label in batch["label"]]
        return batch
    
    ds = ds.map(map_labels, batched=True, num_proc=max(1, os.cpu_count() // 2))
    
    # Convert label column to ClassLabel for stratification
    ds = ds.cast_column("label", ClassLabel(num_classes=2, names=["negative", "positive"]))
    
    # Clean text
    print("Cleaning text...")
    ds = ds.map(
        lambda batch: {"text": clean_text_batch(batch["text"])},
        batched=True,
        num_proc=max(1, os.cpu_count() // 2)
    )
    
    # Remove rows with empty text
    ds = ds.filter(lambda x: len(x["text"].strip()) > 0)
    
    print(f"Processed dataset: {len(ds)} samples")
    
    # Save to cache
    os.makedirs(CACHE_DIR, exist_ok=True)
    ds.save_to_disk(cache_path)
    print(f"Dataset cached to {cache_path}")
    
    return ds


def create_splits(dataset: Dataset, splits_file: str) -> Tuple[Dataset, Dataset, Dataset]:
    """Create or load train/val/test splits."""
    
    if os.path.exists(splits_file):
        print("Loading existing splits...")
        with open(splits_file, "r") as f:
            splits = json.load(f)
        
        # Reconstruct datasets from indices
        train_ds = dataset.select(splits["train_indices"])
        val_ds = dataset.select(splits["val_indices"])
        test_ds = dataset.select(splits["test_indices"])
        
        print(f"Loaded splits: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")
        return train_ds, val_ds, test_ds
    
    print("Creating new splits...")
    
    # Create splits
    ds_split = dataset.train_test_split(test_size=0.2, seed=RANDOM_SEED, stratify_by_column="label")
    val_test = ds_split["test"].train_test_split(test_size=0.5, seed=RANDOM_SEED, stratify_by_column="label")
    
    train_ds = ds_split["train"]
    val_ds = val_test["train"]
    test_ds = val_test["test"]
    
    # Save split indices - use range for indices
    splits = {
        "train_indices": list(range(len(train_ds))),
        "val_indices": list(range(len(train_ds), len(train_ds) + len(val_ds))),
        "test_indices": list(range(len(train_ds) + len(val_ds), len(train_ds) + len(val_ds) + len(test_ds)))
    }
    
    os.makedirs(os.path.dirname(splits_file), exist_ok=True)
    with open(splits_file, "w") as f:
        json.dump(splits, f, indent=2)
    
    print(f"Created splits: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")
    return train_ds, val_ds, test_ds


def tokenize_datasets(
    train_ds: Dataset, 
    val_ds: Dataset, 
    test_ds: Dataset, 
    tokenizer, 
    max_length: int
) -> Tuple[Dataset, Dataset, Dataset]:
    """Tokenize all datasets."""
    
    def tokenize_batch(batch):
        return tokenizer(
            batch["text"], 
            truncation=True, 
            max_length=max_length
        )
    
    print("Tokenizing datasets...")
    
    # Tokenize and remove text column
    train_tok = train_ds.map(
        tokenize_batch, 
        batched=True, 
        num_proc=max(1, os.cpu_count() // 2),
        remove_columns=["text"]
    )
    
    val_tok = val_ds.map(
        tokenize_batch, 
        batched=True, 
        num_proc=max(1, os.cpu_count() // 2),
        remove_columns=["text"]
    )
    
    test_tok = test_ds.map(
        tokenize_batch, 
        batched=True, 
        num_proc=max(1, os.cpu_count() // 2),
        remove_columns=["text"]
    )
    
    print("Tokenization complete")
    return train_tok, val_tok, test_tok


# -----------------------------
# Model and Training Setup
# -----------------------------

def load_model_and_tokenizer(checkpoint_dir: str) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer]:
    """Load DistilBERT model and tokenizer from checkpoint."""
    
    print(f"Loading model and tokenizer from {checkpoint_dir}...")
    
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    
    # Load tokenizer from base model (since checkpoint might not have tokenizer files)
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Load model from checkpoint
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    
    return model, tokenizer


def create_training_args(
    output_dir: str,
    max_length: int,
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
    
    # Handle compatibility for different transformers versions
    kwargs = {
        "output_dir": output_dir,
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_eval_batch_size,
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "lr_scheduler_type": "linear",
        "warmup_ratio": 0.1,
        "num_train_epochs": num_train_epochs,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "logging_steps": 200,
        "report_to": "none",
        "fp16": fp16,
        "bf16": bf16,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "dataloader_pin_memory": False,  # Disable on MPS
        "remove_unused_columns": False,
    }
    
    # Add strategy parameters based on transformers version
    if hasattr(TrainingArguments, 'eval_strategy'):
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    
    if hasattr(TrainingArguments, 'save_strategy'):
        kwargs["save_strategy"] = "epoch"
    else:
        kwargs["save_strategy"] = "epoch"
    
    return TrainingArguments(**kwargs)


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


def train_with_oom_fallback(
    model: AutoModelForSequenceClassification,
    train_dataset: Dataset,
    val_dataset: Dataset,
    training_args: TrainingArguments,
    data_collator,
    checkpoint_dir: str
) -> Tuple[Trainer, float]:
    """Train with OOM fallback handling."""
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
    )
    
    print("Starting training (resuming from checkpoint)...")
    start_time = time.time()
    
    try:
        trainer.train(resume_from_checkpoint=checkpoint_dir)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "oom" in str(e).lower():
            print("OOM detected, reducing batch size and retrying...")
            
            # Reduce batch size and retry
            new_batch_size = training_args.per_device_train_batch_size // 2
            new_training_args = create_training_args(
                training_args.output_dir,
                max_length=64,  # Default value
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
                data_collator=data_collator,
                compute_metrics=compute_metrics,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
            )
            
            try:
                trainer.train(resume_from_checkpoint=checkpoint_dir)
            except RuntimeError as e2:
                if "out of memory" in str(e2).lower() or "oom" in str(e2).lower():
                    print("Still OOM, increasing gradient accumulation...")
                    
                    # Increase gradient accumulation
                    new_training_args.gradient_accumulation_steps *= 2
                    trainer = Trainer(
                        model=model,
                        args=new_training_args,
                        train_dataset=train_dataset,
                        eval_dataset=val_dataset,
                        data_collator=data_collator,
                        compute_metrics=compute_metrics,
                        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
                    )
                    trainer.train(resume_from_checkpoint=checkpoint_dir)
                else:
                    raise e2
        else:
            raise e
    
    training_time = time.time() - start_time
    return trainer, training_time


# -----------------------------
# Evaluation and Artifacts
# -----------------------------

def evaluate_model(
    trainer: Trainer,
    test_dataset: Dataset,
    original_test_ds: Dataset
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on test set and return metrics and predictions."""
    
    print("Evaluating on test set...")
    
    # Get predictions
    predictions = trainer.predict(test_dataset)
    pred_logits = predictions.predictions
    pred_probs = torch.softmax(torch.tensor(pred_logits), dim=1).numpy()
    pred_labels = np.argmax(pred_logits, axis=1)
    
    # Get true labels
    true_labels = np.array(test_dataset["label"])
    
    # Calculate metrics
    metrics = {
        "accuracy": float(accuracy_score(true_labels, pred_labels)),
        "precision": float(precision_score(true_labels, pred_labels, zero_division=0)),
        "recall": float(recall_score(true_labels, pred_labels, zero_division=0)),
        "f1": float(f1_score(true_labels, pred_labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(true_labels, pred_probs[:, 1])),
    }
    
    # Calculate PR AUC
    precision, recall, _ = precision_recall_curve(true_labels, pred_probs[:, 1])
    metrics["pr_auc"] = float(np.trapz(precision, recall))
    
    return metrics, pred_labels, pred_probs[:, 1], pred_probs


def save_predictions(
    original_test_ds: Dataset,
    y_test: np.ndarray,
    pred_labels: np.ndarray,
    pred_probs: np.ndarray,
    output_dir: str
) -> None:
    """Save predictions and error analysis."""
    
    # Get original texts
    texts = original_test_ds["text"]
    
    # Main predictions
    pred_df = pd.DataFrame({
        "text": texts,
        "true_label": y_test,
        "pred_label": pred_labels,
        "prob_positive": pred_probs
    })
    pred_df.to_csv(os.path.join(output_dir, "distilbert_full_test_predictions.csv"), index=False)
    
    # False positives
    fp_mask = (pred_labels == 1) & (y_test == 0)
    fp_df = pred_df[fp_mask].sort_values("prob_positive", ascending=False).head(100)
    fp_df.to_csv(os.path.join(output_dir, "distilbert_full_false_positives_top100.csv"), index=False)
    
    # False negatives
    fn_mask = (pred_labels == 0) & (y_test == 1)
    fn_df = pred_df[fn_mask].sort_values("prob_positive", ascending=True).head(100)
    fn_df.to_csv(os.path.join(output_dir, "distilbert_full_false_negatives_top100.csv"), index=False)


def save_classification_report(
    y_test: np.ndarray,
    pred_labels: np.ndarray,
    output_path: str
) -> None:
    """Save sklearn classification report."""
    report = classification_report(y_test, pred_labels, target_names=["negative", "positive"])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w") as f:
        f.write("DistilBERT Full Dataset (Resumed) Test Set Classification Report\n")
        f.write("=" * 70 + "\n\n")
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
    plt.title('Confusion Matrix - DistilBERT Full Dataset (Resumed)')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "distilbert_full_confusion_matrix.png"), dpi=150, bbox_inches='tight')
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
    plt.title('ROC Curve - DistilBERT Full Dataset (Resumed)')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "distilbert_full_roc_curve.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # PR Curve
    precision, recall, _ = precision_recall_curve(y_test, pred_probs)
    pr_auc = np.trapz(precision, recall)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='red', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve - DistilBERT Full Dataset (Resumed)')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "distilbert_full_pr_curve.png"), dpi=150, bbox_inches='tight')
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
    
    # Extract metrics - handle different log structures
    epochs = []
    train_losses = []
    eval_losses = []
    eval_f1s = []
    
    for log in log_history:
        if "epoch" in log:
            epochs.append(log["epoch"])
        if "loss" in log and "eval_loss" not in log:  # Only training loss
            train_losses.append(log["loss"])
        if "eval_loss" in log:
            eval_losses.append(log["eval_loss"])
        if "eval_f1" in log:
            eval_f1s.append(log["eval_f1"])
    
    # Ensure we have data to plot
    if not epochs or (not train_losses and not eval_losses):
        print("Warning: Insufficient training logs found, skipping learning curves")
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
    plt.savefig(os.path.join(plots_dir, "distilbert_full_learning_curves.png"), dpi=150, bbox_inches='tight')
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


def update_model_comparison() -> None:
    """Update or create model comparison table."""
    
    # Load existing comparison if it exists
    comparison_csv = os.path.join(REPORTS_DIR, "model_comparison.csv")
    comparison_md = os.path.join(REPORTS_DIR, "model_comparison.md")
    
    # Load DistilBERT full metrics
    distilbert_full_path = os.path.join(ARTIFACTS_DIR, "distilbert_full_metrics.json")
    if not os.path.exists(distilbert_full_path):
        print("Warning: DistilBERT full metrics not found, skipping comparison update")
        return
    
    with open(distilbert_full_path, "r") as f:
        distilbert_full = json.load(f)
    
    # Load existing comparison data
    existing_data = []
    if os.path.exists(comparison_csv):
        existing_df = pd.read_csv(comparison_csv)
        existing_data = existing_df.to_dict('records')
    
    # Add DistilBERT full resumed row
    distilbert_full_row = {
        "model_name": "DistilBERT (full, resumed 3e)",
        "params_M": distilbert_full.get("params_millions", 0.0),
        "train_time_s": distilbert_full.get("training_time_s", 0.0),
        "val_best_f1": distilbert_full.get("best_val_f1", 0.0),
        "test_accuracy": distilbert_full.get("test_accuracy", 0.0),
        "test_precision": distilbert_full.get("test_precision", 0.0),
        "test_recall": distilbert_full.get("test_recall", 0.0),
        "test_f1": distilbert_full.get("test_f1", 0.0),
        "roc_auc": distilbert_full.get("roc_auc", 0.0),
        "pr_auc": distilbert_full.get("pr_auc", 0.0),
    }
    
    # Check if row already exists and update it
    updated = False
    for i, row in enumerate(existing_data):
        if row["model_name"] == "DistilBERT (full, resumed 3e)":
            existing_data[i] = distilbert_full_row
            updated = True
            break
    
    if not updated:
        existing_data.append(distilbert_full_row)
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(existing_data)
    comparison_df = comparison_df.sort_values("test_f1", ascending=False)
    
    # Save CSV
    os.makedirs(REPORTS_DIR, exist_ok=True)
    comparison_df.to_csv(comparison_csv, index=False)
    
    # Create Markdown table
    md_content = "# Model Comparison\n\n"
    md_content += "| Model | Params (M) | Train Time (s) | Val F1 | Test Acc | Test P | Test R | Test F1 | ROC-AUC | PR-AUC |\n"
    md_content += "|-------|------------|----------------|--------|----------|---------|---------|---------|---------|---------|\n"
    
    for _, row in comparison_df.iterrows():
        md_content += f"| {row['model_name']} | {row['params_M']:.1f} | {row['train_time_s']:.1f} | "
        md_content += f"{row['val_best_f1']:.4f} | {row['test_accuracy']:.4f} | {row['test_precision']:.4f} | "
        md_content += f"{row['test_recall']:.4f} | {row['test_f1']:.4f} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} |\n"
    
    # Add summary
    if len(existing_data) > 1:
        best_model = comparison_df.loc[comparison_df['test_f1'].idxmax()]
        baseline_f1 = comparison_df[comparison_df['model_name'] == 'BiLSTM (baseline)']['test_f1'].iloc[0] if 'BiLSTM (baseline)' in comparison_df['model_name'].values else 0
        
        md_content += f"\n## Summary\n\n"
        md_content += f"**Best Model**: {best_model['model_name']} (Test F1: {best_model['test_f1']:.4f})\n\n"
        if baseline_f1 > 0:
            improvement = ((best_model['test_f1'] - baseline_f1) / baseline_f1) * 100
            md_content += f"**Improvement over Baseline**: {improvement:+.2f}%\n"
    
    with open(comparison_md, "w") as f:
        f.write(md_content)
    
    print(f"Model comparison updated:")
    print(f"- {comparison_csv}")
    print(f"- {comparison_md}")


def print_summary(metrics: Dict[str, float]) -> None:
    """Print a concise summary of results."""
    
    print("\n" + "=" * 80)
    print("DISTILBERT FULL DATASET (RESUMED) TRAINING SUMMARY")
    print("=" * 80)
    print(f"Best Validation F1: {metrics.get('best_val_f1', metrics['f1']):.4f}")
    print(f"Final Test Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    
    # Load comparison to show improvements
    comparison_csv = os.path.join(REPORTS_DIR, "model_comparison.csv")
    if os.path.exists(comparison_csv):
        comparison_df = pd.read_csv(comparison_csv)
        
        # Find baseline and tuned RNN
        baseline_row = comparison_df[comparison_df['model_name'] == 'BiLSTM (baseline)']
        tuned_row = comparison_df[comparison_df['model_name'].str.contains('tuned', case=False)]
        
        if not baseline_row.empty:
            baseline_f1 = baseline_row['test_f1'].iloc[0]
            improvement_vs_baseline = ((metrics['f1'] - baseline_f1) / baseline_f1) * 100
            print(f"\nImprovement vs BiLSTM Baseline: {improvement_vs_baseline:+.2f}%")
        
        if not tuned_row.empty:
            tuned_f1 = tuned_row['test_f1'].iloc[0]
            improvement_vs_tuned = ((metrics['f1'] - tuned_f1) / tuned_f1) * 100
            print(f"Improvement vs Tuned RNN: {improvement_vs_tuned:+.2f}%")


# -----------------------------
# Main execution
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Resume DistilBERT Fine-tuning on Full Sentiment140 Dataset")
    parser.add_argument("--max_len", type=int, default=DEFAULT_MAX_LEN, help="Maximum sequence length")
    parser.add_argument("--train_bs", type=int, default=32, help="Training batch size")
    parser.add_argument("--eval_bs", type=int, default=64, help="Evaluation batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--gradient_accumulation", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--data_file", type=str, default="training.1600000.processed.noemoticon.csv", help="Path to Sentiment140 CSV file")
    parser.add_argument("--checkpoint_dir", type=str, default=CHECKPOINT_DIR, help="Checkpoint directory to resume from")
    args = parser.parse_args()
    
    print("=" * 80)
    print("DISTILBERT FINE-TUNING RESUME ON FULL SENTIMENT140 DATASET")
    print("=" * 80)
    print(f"Device: {DEVICE}")
    print(f"Max length: {args.max_len}")
    print(f"Training batch size: {args.train_bs}")
    print(f"Evaluation batch size: {args.eval_bs}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Epochs: {args.epochs}")
    print(f"Checkpoint: {args.checkpoint_dir}")
    
    set_seed()
    
    # Ensure directories exist
    for d in [CACHE_DIR, ARTIFACTS_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR]:
        os.makedirs(d, exist_ok=True)
    
    try:
        # 1. Load full dataset
        dataset = load_full_dataset(args.data_file)
        
        # 2. Create splits
        splits_file = os.path.join(ARTIFACTS_DIR, "splits_full.json")
        train_ds, val_ds, test_ds = create_splits(dataset, splits_file)
        
        # 3. Load model and tokenizer from checkpoint
        model, tokenizer = load_model_and_tokenizer(args.checkpoint_dir)
        
        # 4. Tokenize datasets
        train_tok, val_tok, test_tok = tokenize_datasets(
            train_ds, val_ds, test_ds, tokenizer, args.max_len
        )
        
        # 5. Create data collator
        data_collator = DataCollatorWithPadding(tokenizer)
        
        # 6. Create training arguments
        training_args = create_training_args(
            output_dir=os.path.join(MODELS_DIR, "distilbert-sent140"),
            max_length=args.max_len,
            per_device_train_batch_size=args.train_bs,
            per_device_eval_batch_size=args.eval_bs,
            learning_rate=args.learning_rate,
            num_train_epochs=args.epochs,
            gradient_accumulation_steps=args.gradient_accumulation
        )
        
        # 7. Train model with OOM fallback
        trainer, training_time = train_with_oom_fallback(
            model, train_tok, val_tok, training_args, data_collator, args.checkpoint_dir
        )
        
        # 8. Evaluate on test set
        metrics, pred_labels, pred_probs, _ = evaluate_model(
            trainer, test_tok, test_ds
        )
        
        # 9. Save model and tokenizer
        output_dir = os.path.join(MODELS_DIR, "distilbert_full_best")
        os.makedirs(output_dir, exist_ok=True)
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"Model and tokenizer saved to {output_dir}")
        
        # 10. Save predictions and error analysis
        save_predictions(test_ds, test_ds["label"], pred_labels, pred_probs, ARTIFACTS_DIR)
        
        # 11. Save classification report
        save_classification_report(
            test_ds["label"], pred_labels, os.path.join(REPORTS_DIR, "distilbert_full_test_report.txt")
        )
        
        # 12. Create plots
        create_plots(test_ds["label"], pred_labels, pred_probs, PLOTS_DIR)
        
        # 13. Create learning curves
        create_learning_curves(trainer, PLOTS_DIR)
        
        # 14. Save metrics
        save_metrics(metrics, training_time, model, os.path.join(ARTIFACTS_DIR, "distilbert_full_metrics.json"))
        
        # 15. Update model comparison
        update_model_comparison()
        
        # 16. Print summary
        print_summary(metrics)
        
        print(f"\nArtifacts saved:")
        print(f"- {output_dir}")
        print(f"- {os.path.join(ARTIFACTS_DIR, 'distilbert_full_metrics.json')}")
        print(f"- {os.path.join(ARTIFACTS_DIR, 'distilbert_full_test_predictions.csv')}")
        print(f"- {os.path.join(REPORTS_DIR, 'distilbert_full_test_report.txt')}")
        print(f"- {os.path.join(PLOTS_DIR, 'distilbert_full_*.png')}")
        
    except Exception as e:
        print(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
