#!/usr/bin/env python3
"""
Fix Dataset Splits and Re-evaluate DistilBERT Model

This script fixes the dataset splits to ensure proper stratification (both classes present)
and re-evaluates the trained DistilBERT model on the corrected test set.
"""

import argparse
import json
import os
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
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
    DataCollatorWithPadding,
)

# -----------------------------
# Configuration
# -----------------------------
RANDOM_SEED = 42
DEFAULT_MAX_LEN = 64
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
    
    # Print label distribution
    labels = np.array(ds["label"])
    unique, counts = np.unique(labels, return_counts=True)
    print("Label distribution:")
    for label, count in zip(unique, counts):
        print(f"  Label {label}: {count} samples ({count/len(labels)*100:.2f}%)")
    
    return ds


def load_existing_splits(dataset: Dataset, splits_file: str) -> Tuple[Dataset, Dataset, Dataset]:
    """Load existing splits and check for stratification issues."""
    
    if not os.path.exists(splits_file):
        print(f"Splits file {splits_file} not found")
        return None, None, None
    
    print(f"Loading existing splits from {splits_file}...")
    
    with open(splits_file, "r") as f:
        splits = json.load(f)
    
    # Reconstruct datasets from indices
    train_ds = dataset.select(splits["train_indices"])
    val_ds = dataset.select(splits["val_indices"])
    test_ds = dataset.select(splits["test_indices"])
    
    print(f"Loaded splits: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")
    
    # Check class distribution in each split
    print("\nClass distribution per split:")
    for split_name, split_ds in [("TRAIN", train_ds), ("VAL", val_ds), ("TEST", test_ds)]:
        labels = np.array(split_ds["label"])
        unique, counts = np.unique(labels, return_counts=True)
        print(f"  {split_name}:")
        for label, count in zip(unique, counts):
            print(f"    Label {label}: {count} samples ({count/len(labels)*100:.2f}%)")
    
    return train_ds, val_ds, test_ds


def fix_splits(
    dataset: Dataset, 
    train_ds: Dataset, 
    val_ds: Dataset, 
    test_ds: Dataset
) -> Tuple[Dataset, Dataset, Dataset]:
    """Fix splits to ensure proper stratification."""
    
    print("\nChecking for stratification issues...")
    
    # Check if test set has missing classes
    test_labels = np.array(test_ds["label"])
    test_unique, test_counts = np.unique(test_labels, return_counts=True)
    
    if len(test_unique) < 2 or 0 in test_counts:
        print("⚠️  TEST set missing classes - fixing splits...")
        
        # Create pool from old val + test
        old_val_indices = list(range(len(train_ds), len(train_ds) + len(val_ds)))
        old_test_indices = list(range(len(train_ds) + len(val_ds), len(train_ds) + len(val_ds) + len(test_ds)))
        
        # Combine val and test into pool
        pool_indices = old_val_indices + old_test_indices
        pool_ds = dataset.select(pool_indices)
        
        print(f"Pool size: {len(pool_ds)} samples")
        
        # Check pool stratification
        pool_labels = np.array(pool_ds["label"])
        pool_unique, pool_counts = np.unique(pool_labels, return_counts=True)
        print("Pool class distribution:")
        for label, count in zip(pool_unique, pool_counts):
            print(f"  Label {label}: {count} samples ({count/len(pool_labels)*100:.2f}%)")
        
        if len(pool_unique) < 2:
            raise ValueError("Pool does not contain both classes - cannot create stratified splits")
        
        # Split pool into new val and test (approximately 50/50)
        pool_indices_array = np.array(pool_indices)
        pool_labels_array = np.array(pool_labels)
        
        # Use sklearn train_test_split for stratification
        val_indices, test_indices = train_test_split(
            pool_indices_array,
            test_size=0.5,
            random_state=RANDOM_SEED,
            stratify=pool_labels_array
        )
        
        # Create new splits
        new_train_ds = train_ds  # Keep train unchanged
        new_val_ds = dataset.select(val_indices.tolist())
        new_test_ds = dataset.select(test_indices.tolist())
        
        print(f"Fixed splits: {len(new_train_ds)} train, {len(new_val_ds)} val, {len(new_test_ds)} test")
        
        return new_train_ds, new_val_ds, new_test_ds
    
    else:
        print("✅ All splits properly stratified - no fixes needed")
        return train_ds, val_ds, test_ds


def create_new_splits(dataset: Dataset) -> Tuple[Dataset, Dataset, Dataset]:
    """Create new stratified splits from scratch."""
    
    print("Creating new stratified splits from scratch...")
    
    # Get labels for stratification
    labels = np.array(dataset["label"])
    
    # First split: train vs (val+test)
    train_indices, temp_indices = train_test_split(
        range(len(dataset)),
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=labels
    )
    
    # Second split: (val+test) -> val vs test
    temp_labels = labels[temp_indices]
    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=0.5,
        random_state=RANDOM_SEED,
        stratify=temp_labels
    )
    
    # Create datasets
    train_ds = dataset.select(train_indices)
    val_ds = dataset.select(val_indices)
    test_ds = dataset.select(test_indices)
    
    print(f"New splits: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")
    
    return train_ds, val_ds, test_ds


def save_splits(
    train_ds: Dataset, 
    val_ds: Dataset, 
    test_ds: Dataset, 
    old_splits_file: str
) -> str:
    """Save splits to file with versioning."""
    
    # Generate split indices
    train_indices = list(range(len(train_ds)))
    val_indices = list(range(len(train_ds), len(train_ds) + len(val_ds)))
    test_indices = list(range(len(train_ds) + len(val_ds), len(train_ds) + len(val_ds) + len(test_ds)))
    
    splits = {
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
        "created_at": datetime.now().isoformat(),
        "version": "v2"
    }
    
    # Backup old splits if they exist
    if os.path.exists(old_splits_file):
        backup_file = old_splits_file.replace(".json", "_old.json")
        os.rename(old_splits_file, backup_file)
        print(f"Backed up old splits to {backup_file}")
    
    # Save new splits
    new_splits_file = old_splits_file.replace(".json", "_v2.json")
    os.makedirs(os.path.dirname(new_splits_file), exist_ok=True)
    
    with open(new_splits_file, "w") as f:
        json.dump(splits, f, indent=2)
    
    print(f"Saved new splits to {new_splits_file}")
    return new_splits_file


def sanity_check_splits(train_ds: Dataset, val_ds: Dataset, test_ds: Dataset) -> None:
    """Verify that all splits contain both classes."""
    
    print("\nPerforming sanity checks...")
    
    for split_name, split_ds in [("TRAIN", train_ds), ("VAL", val_ds), ("TEST", test_ds)]:
        labels = np.array(split_ds["label"])
        unique, counts = np.unique(labels, return_counts=True)
        
        print(f"  {split_name}: {len(unique)} classes, {len(split_ds)} samples")
        
        if len(unique) < 2:
            raise ValueError(f"{split_name} split missing classes! Only found: {unique}")
        
        for label, count in zip(unique, counts):
            print(f"    Label {label}: {count} samples ({count/len(labels)*100:.2f}%)")
    
    print("✅ All sanity checks passed!")


# -----------------------------
# Model Loading and Inference
# -----------------------------

def find_best_checkpoint() -> str:
    """Find the best DistilBERT checkpoint automatically."""
    
    # Priority order for checkpoint directories
    checkpoint_paths = [
        "models/distilbert-sent140", 
        "models/distilbert_best",
        "models/distilbert-full"
    ]
    
    for base_path in checkpoint_paths:
        if os.path.exists(base_path):
            print(f"Found model directory: {base_path}")
            
            # Check for trainer_state.json to find best checkpoint
            trainer_state_file = os.path.join(base_path, "trainer_state.json")
            if os.path.exists(trainer_state_file):
                with open(trainer_state_file, "r") as f:
                    trainer_state = json.load(f)
                
                if "best_model_checkpoint" in trainer_state:
                    best_checkpoint = trainer_state["best_model_checkpoint"]
                    if os.path.exists(best_checkpoint):
                        print(f"Using best checkpoint from trainer state: {best_checkpoint}")
                        return best_checkpoint
            
            # Look for latest checkpoint directory
            checkpoint_dirs = [d for d in os.listdir(base_path) if d.startswith("checkpoint-")]
            if checkpoint_dirs:
                # Sort by checkpoint number
                checkpoint_dirs.sort(key=lambda x: int(x.split("-")[1]))
                latest_checkpoint = os.path.join(base_path, checkpoint_dirs[-1])
                print(f"Using latest checkpoint: {latest_checkpoint}")
                return latest_checkpoint
            
            # Check if base directory has model files
            model_files = ["model.safetensors", "pytorch_model.bin", "config.json"]
            if all(os.path.exists(os.path.join(base_path, f)) for f in model_files):
                print(f"Using base directory as checkpoint: {base_path}")
                return base_path
    
    raise FileNotFoundError("No DistilBERT checkpoint found in expected locations")


def tokenize_test_set(test_ds: Dataset, tokenizer, max_length: int) -> Dataset:
    """Tokenize test set for inference."""
    
    print("Tokenizing test set...")
    
    def tokenize_batch(batch):
        return tokenizer(
            batch["text"], 
            truncation=True, 
            max_length=max_length
        )
    
    test_tok = test_ds.map(
        tokenize_batch, 
        batched=True, 
        num_proc=max(1, os.cpu_count() // 2),
        remove_columns=["text"]
    )
    
    print("Tokenization complete")
    return test_tok


def run_inference(
    model: AutoModelForSequenceClassification,
    test_dataset: Dataset,
    original_test_ds: Dataset,
    batch_size: int = 512
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Run batched inference on test set."""
    
    print(f"Running inference on {len(test_dataset)} samples with batch size {batch_size}...")
    
    model.to(DEVICE)
    model.eval()
    
    all_predictions = []
    all_probabilities = []
    
    # Process in batches
    for i in range(0, len(test_dataset), batch_size):
        batch = test_dataset[i:i + batch_size]
        
        # Prepare input - handle variable sequence lengths
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        
        # Pad sequences to the same length within this batch
        max_len = max(len(seq) for seq in input_ids)
        
        # Pad input_ids and attention_mask
        padded_input_ids = []
        padded_attention_mask = []
        
        for seq_ids, seq_mask in zip(input_ids, attention_mask):
            # Pad input_ids
            if len(seq_ids) < max_len:
                padded_seq = seq_ids + [0] * (max_len - len(seq_ids))  # 0 is PAD token
            else:
                padded_seq = seq_ids[:max_len]
            padded_input_ids.append(padded_seq)
            
            # Pad attention_mask
            if len(seq_mask) < max_len:
                padded_mask = seq_mask + [0] * (max_len - len(seq_mask))
            else:
                padded_mask = seq_mask[:max_len]
            padded_attention_mask.append(padded_mask)
        
        # Convert to tensors
        input_ids_tensor = torch.tensor(padded_input_ids).to(DEVICE)
        attention_mask_tensor = torch.tensor(padded_attention_mask).to(DEVICE)
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids_tensor, attention_mask=attention_mask_tensor)
            logits = outputs.logits
        
        # Convert to probabilities
        probs = torch.softmax(logits, dim=1)
        predictions = torch.argmax(logits, dim=1)
        
        all_predictions.extend(predictions.cpu().numpy())
        all_probabilities.extend(probs.cpu().numpy())
    
    # Convert to numpy arrays
    pred_labels = np.array(all_predictions)
    pred_probs = np.array(all_probabilities)
    prob_positive = pred_probs[:, 1]  # Probability of positive class
    
    # Get true labels
    true_labels = np.array(original_test_ds["label"])
    
    # Calculate metrics
    metrics = {}
    
    try:
        metrics["test_accuracy"] = float(accuracy_score(true_labels, pred_labels))
    except Exception as e:
        print(f"Warning: Could not compute accuracy: {e}")
        metrics["test_accuracy"] = float('nan')
    
    try:
        metrics["test_precision"] = float(precision_score(true_labels, pred_labels, zero_division=0))
    except Exception as e:
        print(f"Warning: Could not compute precision: {e}")
        metrics["test_precision"] = float('nan')
    
    try:
        metrics["test_recall"] = float(recall_score(true_labels, pred_labels, zero_division=0))
    except Exception as e:
        print(f"Warning: Could not compute recall: {e}")
        metrics["test_recall"] = float('nan')
    
    try:
        metrics["test_f1"] = float(f1_score(true_labels, pred_labels, zero_division=0))
    except Exception as e:
        print(f"Warning: Could not compute F1: {e}")
        metrics["test_f1"] = float('nan')
    
    try:
        metrics["roc_auc"] = float(roc_auc_score(true_labels, prob_positive))
    except Exception as e:
        print(f"Warning: Could not compute ROC AUC: {e}")
        metrics["roc_auc"] = float('nan')
    
    try:
        precision, recall, _ = precision_recall_curve(true_labels, prob_positive)
        metrics["pr_auc"] = float(np.trapz(precision, recall))
    except Exception as e:
        print(f"Warning: Could not compute PR AUC: {e}")
        metrics["pr_auc"] = float('nan')
    
    # Add metadata
    metrics["n_test"] = len(test_dataset)
    metrics["timestamp"] = datetime.now().isoformat()
    
    return metrics, pred_labels, prob_positive, pred_probs


# -----------------------------
# Artifact Generation
# -----------------------------

def save_predictions_v2(
    original_test_ds: Dataset,
    y_test: np.ndarray,
    pred_labels: np.ndarray,
    prob_positive: np.ndarray,
    output_dir: str
) -> None:
    """Save predictions with v2 suffix."""
    
    # Get original texts
    texts = original_test_ds["text"]
    
    # Main predictions
    pred_df = pd.DataFrame({
        "text": texts,
        "true_label": y_test,
        "pred_label": pred_labels,
        "prob_positive": prob_positive
    })
    pred_df.to_csv(os.path.join(output_dir, "distilbert_full_test_predictions_v2.csv"), index=False)
    
    # False positives
    fp_mask = (pred_labels == 1) & (y_test == 0)
    if fp_mask.any():
        fp_df = pred_df[fp_mask].sort_values("prob_positive", ascending=False).head(100)
        fp_df.to_csv(os.path.join(output_dir, "distilbert_full_false_positives_top100_v2.csv"), index=False)
    else:
        print("No false positives found")
    
    # False negatives
    fn_mask = (pred_labels == 0) & (y_test == 1)
    if fn_mask.any():
        fn_df = pred_df[fn_mask].sort_values("prob_positive", ascending=True).head(100)
        fn_df.to_csv(os.path.join(output_dir, "distilbert_full_false_negatives_top100_v2.csv"), index=False)
    else:
        print("No false negatives found")


def save_classification_report_v2(
    y_test: np.ndarray,
    pred_labels: np.ndarray,
    output_path: str
) -> None:
    """Save sklearn classification report with v2 suffix."""
    
    try:
        report = classification_report(y_test, pred_labels, target_names=["negative", "positive"])
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, "w") as f:
            f.write("DistilBERT Full Dataset (Fixed Splits v2) Test Set Classification Report\n")
            f.write("=" * 70 + "\n\n")
            f.write(report)
    except Exception as e:
        print(f"Warning: Could not save classification report: {e}")


def create_plots_v2(
    y_test: np.ndarray,
    pred_labels: np.ndarray,
    prob_positive: np.ndarray,
    plots_dir: str
) -> None:
    """Create and save all visualization plots with v2 suffix."""
    
    # Confusion Matrix
    try:
        cm = confusion_matrix(y_test, pred_labels)
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix - DistilBERT Full Dataset (Fixed Splits v2)')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "distilbert_full_confusion_matrix_v2.png"), dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved confusion matrix plot")
    except Exception as e:
        print(f"Warning: Could not create confusion matrix: {e}")
    
    # ROC Curve
    try:
        if len(np.unique(y_test)) > 1:
            fpr, tpr, _ = roc_curve(y_test, prob_positive)
            auc = roc_auc_score(y_test, prob_positive)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
            plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve - DistilBERT Full Dataset (Fixed Splits v2)')
            plt.legend(loc="lower right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, "distilbert_full_roc_curve_v2.png"), dpi=150, bbox_inches='tight')
            plt.close()
            print("Saved ROC curve plot")
        else:
            print("Warning: Cannot create ROC curve - only one class present")
    except Exception as e:
        print(f"Warning: Could not create ROC curve: {e}")
    
    # PR Curve
    try:
        if len(np.unique(y_test)) > 1:
            precision, recall, _ = precision_recall_curve(y_test, prob_positive)
            pr_auc = np.trapz(precision, recall)
            
            plt.figure(figsize=(8, 6))
            plt.plot(recall, precision, color='red', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title('Precision-Recall Curve - DistilBERT Full Dataset (Fixed Splits v2)')
            plt.legend(loc="lower left")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, "distilbert_full_pr_curve_v2.png"), dpi=150, bbox_inches='tight')
            plt.close()
            print("Saved PR curve plot")
        else:
            print("Warning: Cannot create PR curve - only one class present")
    except Exception as e:
        print(f"Warning: Could not create PR curve: {e}")


def save_metrics_v2(
    metrics: Dict[str, float],
    checkpoint_used: str,
    output_path: str
) -> None:
    """Save metrics to JSON file with v2 suffix."""
    
    metrics_data = metrics.copy()
    metrics_data["checkpoint_used"] = checkpoint_used
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics_data, f, indent=2)
    
    print(f"Saved metrics to {output_path}")


def update_model_comparison_v2(metrics: Dict[str, float]) -> None:
    """Update model comparison table with v2 results."""
    
    # Load existing comparison if it exists
    comparison_csv = os.path.join(REPORTS_DIR, "model_comparison.csv")
    comparison_md = os.path.join(REPORTS_DIR, "model_comparison.md")
    
    # Load existing comparison data
    existing_data = []
    if os.path.exists(comparison_csv):
        existing_df = pd.read_csv(comparison_csv)
        existing_data = existing_df.to_dict('records')
    
    # Add DistilBERT v2 row
    distilbert_v2_row = {
        "model_name": "DistilBERT (full, resumed, v2 splits)",
        "test_accuracy": metrics.get("test_accuracy", float('nan')),
        "test_precision": metrics.get("test_precision", float('nan')),
        "test_recall": metrics.get("test_recall", float('nan')),
        "test_f1": metrics.get("test_f1", float('nan')),
        "roc_auc": metrics.get("roc_auc", float('nan')),
        "pr_auc": metrics.get("pr_auc", float('nan')),
        "notes": "Fixed splits ensuring both classes present"
    }
    
    # Check if row already exists and update it
    updated = False
    for i, row in enumerate(existing_data):
        if row["model_name"] == "DistilBERT (full, resumed, v2 splits)":
            existing_data[i] = distilbert_v2_row
            updated = True
            break
    
    if not updated:
        existing_data.append(distilbert_v2_row)
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(existing_data)
    
    # Save CSV
    os.makedirs(REPORTS_DIR, exist_ok=True)
    comparison_df.to_csv(comparison_csv, index=False)
    
    # Create Markdown table
    md_content = "# Model Comparison\n\n"
    md_content += "| Model | Test Acc | Test P | Test R | Test F1 | ROC-AUC | PR-AUC | Notes |\n"
    md_content += "|-------|----------|---------|---------|---------|---------|---------|-------|\n"
    
    for _, row in comparison_df.iterrows():
        md_content += f"| {row['model_name']} | {row['test_accuracy']:.4f} | {row['test_precision']:.4f} | "
        md_content += f"{row['test_recall']:.4f} | {row['test_f1']:.4f} | {row['roc_auc']:.4f} | "
        md_content += f"{row['pr_auc']:.4f} | {row.get('notes', '')} |\n"
    
    with open(comparison_md, "w") as f:
        f.write(md_content)
    
    print(f"Model comparison updated:")
    print(f"- {comparison_csv}")
    print(f"- {comparison_md}")


def print_summary(
    train_ds: Dataset,
    val_ds: Dataset, 
    test_ds: Dataset,
    metrics: Dict[str, float],
    checkpoint_used: str
) -> None:
    """Print a clean console summary."""
    
    print("\n" + "=" * 80)
    print("DISTILBERT RE-EVALUATION SUMMARY (Fixed Splits v2)")
    print("=" * 80)
    
    print("\n📊 FINAL SPLIT STATISTICS:")
    for split_name, split_ds in [("TRAIN", train_ds), ("VAL", val_ds), ("TEST", test_ds)]:
        labels = np.array(split_ds["label"])
        unique, counts = np.unique(labels, return_counts=True)
        print(f"  {split_name}: {len(split_ds)} samples")
        for label, count in zip(unique, counts):
            print(f"    Label {label}: {count} samples ({count/len(labels)*100:.2f}%)")
    
    print(f"\n🔧 CHECKPOINT USED: {checkpoint_used}")
    
    print(f"\n📈 FINAL TEST METRICS:")
    print(f"  Accuracy:  {metrics.get('test_accuracy', 'N/A'):.4f}")
    print(f"  Precision: {metrics.get('test_precision', 'N/A'):.4f}")
    print(f"  Recall:    {metrics.get('test_recall', 'N/A'):.4f}")
    print(f"  F1-Score:  {metrics.get('test_f1', 'N/A'):.4f}")
    print(f"  ROC-AUC:   {metrics.get('roc_auc', 'N/A'):.4f}")
    print(f"  PR-AUC:    {metrics.get('pr_auc', 'N/A'):.4f}")
    
    print(f"\n💾 ARTIFACTS SAVED:")
    print(f"  - artifacts/distilbert_full_test_predictions_v2.csv")
    print(f"  - artifacts/distilbert_full_metrics_v2.json")
    print(f"  - reports/distilbert_full_test_report_v2.txt")
    print(f"  - plots/distilbert_full_*_v2.png")
    print(f"  - Model comparison tables updated")


# -----------------------------
# Main execution
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Fix Dataset Splits and Re-evaluate DistilBERT Model")
    parser.add_argument("--max_len", type=int, default=DEFAULT_MAX_LEN, help="Maximum sequence length")
    parser.add_argument("--data_file", type=str, default="training.1600000.processed.noemoticon.csv", help="Path to Sentiment140 CSV file")
    parser.add_argument("--batch_size", type=int, default=512, help="Inference batch size")
    args = parser.parse_args()
    
    print("=" * 80)
    print("FIX DATASET SPLITS AND RE-EVALUATE DISTILBERT MODEL")
    print("=" * 80)
    print(f"Device: {DEVICE}")
    print(f"Max length: {args.max_len}")
    print(f"Batch size: {args.batch_size}")
    print(f"Data file: {args.data_file}")
    
    # Ensure directories exist
    for d in [ARTIFACTS_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR]:
        os.makedirs(d, exist_ok=True)
    
    try:
        # 1. Load full dataset
        dataset = load_full_dataset(args.data_file)
        
        # 2. Load existing splits if present
        splits_file = os.path.join(ARTIFACTS_DIR, "splits_full.json")
        train_ds, val_ds, test_ds = load_existing_splits(dataset, splits_file)
        
        if train_ds is None:
            # Create new splits from scratch
            print("\nCreating new splits from scratch...")
            train_ds, val_ds, test_ds = create_new_splits(dataset)
        else:
            # Check if existing splits are severely imbalanced
            train_labels = np.array(train_ds["label"])
            val_labels = np.array(val_ds["label"])
            test_labels = np.array(test_ds["label"])
            
            train_unique = len(np.unique(train_labels))
            val_unique = len(np.unique(val_labels))
            test_unique = len(np.unique(test_labels))
            
            if train_unique < 2 or val_unique < 2 or test_unique < 2:
                print("⚠️  Existing splits are severely imbalanced - creating new splits from scratch...")
                train_ds, val_ds, test_ds = create_new_splits(dataset)
            else:
                # Fix existing splits if needed
                train_ds, val_ds, test_ds = fix_splits(dataset, train_ds, val_ds, test_ds)
        
        # 3. Sanity checks
        sanity_check_splits(train_ds, val_ds, test_ds)
        
        # 4. Save fixed splits
        new_splits_file = save_splits(train_ds, val_ds, test_ds, splits_file)
        
        # 5. Tokenize test set
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        test_tok = tokenize_test_set(test_ds, tokenizer, args.max_len)
        
        # 6. Find best checkpoint
        checkpoint_used = find_best_checkpoint()
        
        # 7. Load model
        print(f"Loading model from {checkpoint_used}...")
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint_used)
        
        # 8. Run inference
        metrics, pred_labels, prob_positive, pred_probs = run_inference(
            model, test_tok, test_ds, args.batch_size
        )
        
        # 9. Save artifacts with v2 suffix
        save_predictions_v2(test_ds, test_ds["label"], pred_labels, prob_positive, ARTIFACTS_DIR)
        save_classification_report_v2(
            test_ds["label"], pred_labels, os.path.join(REPORTS_DIR, "distilbert_full_test_report_v2.txt")
        )
        create_plots_v2(test_ds["label"], pred_labels, prob_positive, PLOTS_DIR)
        save_metrics_v2(metrics, checkpoint_used, os.path.join(ARTIFACTS_DIR, "distilbert_full_metrics_v2.json"))
        
        # 10. Update model comparison
        update_model_comparison_v2(metrics)
        
        # 11. Print summary
        print_summary(train_ds, val_ds, test_ds, metrics, checkpoint_used)
        
    except Exception as e:
        print(f"Error during execution: {e}")
        raise


if __name__ == "__main__":
    main()
