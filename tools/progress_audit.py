#!/usr/bin/env python3
"""
Progress Audit Script for Sentiment140 Assignment 2
Checks completion status of Steps 3-5 and determines readiness for Step 6 (DistilBERT)
"""

import os
import json
import pandas as pd
import torch
import transformers
from pathlib import Path

def print_env_info():
    """Print environment information"""
    print("=" * 60)
    print("ENVIRONMENT INFORMATION")
    print("=" * 60)
    import sys
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Transformers version: {transformers.__version__}")
    
    # Device availability
    if torch.backends.mps.is_available():
        print("Device: MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        print(f"Device: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        print("Device: CPU")
    print()

def check_file_exists(filepath, description):
    """Check if file exists and return status"""
    exists = os.path.exists(filepath)
    status = "FOUND" if exists else "MISSING"
    print(f"{status:>6} {description}: {filepath}")
    return exists

def audit_files():
    """Check for expected files and folders"""
    print("=" * 60)
    print("FILE AUDIT")
    print("=" * 60)
    
    file_checks = {
        # Models
        "models/bilstm_baseline.pt": "Baseline BiLSTM model",
        "models/*_tuned.pt": "Tuned model (best)",
        
        # Artifacts
        "artifacts/bilstm_metrics.json": "Baseline metrics",
        "artifacts/bilstm_test_predictions.csv": "Baseline test predictions",
        "artifacts/bilstm_false_positives_top100.csv": "Baseline false positives",
        "artifacts/bilstm_false_negatives_top100.csv": "Baseline false negatives",
        "artifacts/tuning_results.csv": "Tuning results",
        "artifacts/tuned_metrics.json": "Tuned model metrics",
        
        # Reports
        "reports/bilstm_test_report.txt": "Baseline test report",
        
        # Plots
        "plots/bilstm_learning_curves.png": "Baseline learning curves",
        "plots/bilstm_confusion_matrix.png": "Baseline confusion matrix",
        "plots/bilstm_roc_curve.png": "Baseline ROC curve",
        "plots/bilstm_pr_curve.png": "Baseline PR curve",
        "plots/tuned_learning_curves.png": "Tuned learning curves",
        "plots/tuned_confusion_matrix.png": "Tuned confusion matrix"
    }
    
    file_status = {}
    for filepath, description in file_checks.items():
        if "*" in filepath:
            # Handle wildcard patterns
            dir_path = os.path.dirname(filepath)
            pattern = os.path.basename(filepath)
            if os.path.exists(dir_path):
                matching_files = [f for f in os.listdir(dir_path) if f.endswith("_tuned.pt")]
                exists = len(matching_files) > 0
                if exists:
                    actual_file = f"models/{matching_files[0]}"
                    print(f"FOUND {description}: {actual_file}")
                else:
                    print(f"MISSING {description}: {filepath}")
                file_status[filepath] = exists
            else:
                print(f"MISSING {description}: {filepath}")
                file_status[filepath] = False
        else:
            exists = check_file_exists(filepath, description)
            file_status[filepath] = exists
    
    print()
    return file_status

def load_and_print_metrics(filepath, description):
    """Load and print metrics from JSON file"""
    if not os.path.exists(filepath):
        print(f"{description}: File not found")
        return None
    
    try:
        with open(filepath, 'r') as f:
            metrics = json.load(f)
        
        print(f"\n{description}:")
        print("-" * 40)
        
        # Print relevant metrics
        metric_keys = [
            'train_epochs', 'best_val_epoch', 'val_accuracy', 'val_f1',
            'test_accuracy', 'test_f1', 'test_precision', 'test_recall',
            'roc_auc', 'pr_auc'
        ]
        
        for key in metric_keys:
            if key in metrics:
                print(f"  {key}: {metrics[key]}")
        
        return metrics
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def print_tuning_results(filepath):
    """Print top tuning results"""
    if not os.path.exists(filepath):
        print("Tuning results: File not found")
        return
    
    try:
        df = pd.read_csv(filepath)
        if 'best_val_f1' in df.columns:
            # Sort by best_val_f1 descending and show top 3
            df_sorted = df.sort_values('best_val_f1', ascending=False).head(3)
            
            print("\nTop 3 Tuning Results (sorted by best_val_f1):")
            print("-" * 60)
            
            for idx, row in df_sorted.iterrows():
                print(f"Rank {idx + 1}:")
                print(f"  Config: {dict(row)}")
                print(f"  best_val_f1: {row.get('best_val_f1', 'N/A')}")
                print(f"  best_val_acc: {row.get('best_val_acc', 'N/A')}")
                print(f"  epoch_of_best: {row.get('epoch_of_best', 'N/A')}")
                print()
        else:
            print("Tuning results: No 'best_val_f1' column found")
    except Exception as e:
        print(f"Error reading tuning results: {e}")

def count_csv_rows(filepath, description):
    """Count rows in CSV file if it exists"""
    if os.path.exists(filepath):
        try:
            df = pd.read_csv(filepath)
            print(f"{description}: {len(df)} rows")
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
    else:
        print(f"{description}: File not found")

def assess_completion_status(file_status):
    """Assess completion status for each step"""
    print("=" * 60)
    print("COMPLETION STATUS ASSESSMENT")
    print("=" * 60)
    
    # Step 3: Baseline
    baseline_model = file_status.get("models/bilstm_baseline.pt", False)
    baseline_metrics = file_status.get("artifacts/bilstm_metrics.json", False)
    step3_done = baseline_model and baseline_metrics
    print(f"STEP_3_BASELINE: {'DONE' if step3_done else 'INCOMPLETE'}")
    
    # Step 4: Evaluation
    test_report = file_status.get("reports/bilstm_test_report.txt", False)
    confusion_matrix = file_status.get("plots/bilstm_confusion_matrix.png", False)
    predictions_csv = file_status.get("artifacts/bilstm_test_predictions.csv", False)
    step4_done = test_report and confusion_matrix and predictions_csv
    print(f"STEP_4_EVAL: {'DONE' if step4_done else 'INCOMPLETE'}")
    
    # Step 5: Tuning
    tuning_results = file_status.get("artifacts/tuning_results.csv", False)
    tuned_model = file_status.get("models/*_tuned.pt", False)
    tuned_metrics = file_status.get("artifacts/tuned_metrics.json", False)
    step5_done = tuning_results and (tuned_model or tuned_metrics)
    print(f"STEP_5_TUNING: {'DONE' if step5_done else 'INCOMPLETE'}")
    
    return step3_done, step4_done, step5_done

def determine_readiness(step3_done, step4_done, step5_done, file_status):
    """Determine if ready for Step 6"""
    print("\n" + "=" * 60)
    print("READINESS ASSESSMENT FOR STEP 6")
    print("=" * 60)
    
    # Check if baseline metrics exist (for comparison)
    baseline_metrics_exist = file_status.get("artifacts/bilstm_metrics.json", False)
    
    # Determine readiness
    ready_for_step6 = (
        step3_done and  # Must have baseline
        (step4_done or baseline_metrics_exist) and  # Must have evaluation or baseline metrics
        (step5_done or True)  # Tuning can be intentionally skipped
    )
    
    # Compare tuned vs baseline if both exist
    if baseline_metrics_exist and file_status.get("artifacts/tuned_metrics.json", False):
        try:
            with open("artifacts/bilstm_metrics.json", 'r') as f:
                baseline_metrics = json.load(f)
            with open("artifacts/tuned_metrics.json", 'r') as f:
                tuned_metrics = json.load(f)
            
            baseline_f1 = baseline_metrics.get('test_f1', 0)
            tuned_f1 = tuned_metrics.get('test_f1', 0)
            
            if baseline_f1 > 0 and tuned_f1 > 0:
                improvement = tuned_f1 - baseline_f1
                print(f"Tuned vs Baseline Test F1:")
                print(f"  Baseline: {baseline_f1:.4f}")
                print(f"  Tuned: {tuned_f1:.4f}")
                print(f"  Improvement: {improvement:+.4f}")
                
                if improvement > 0:
                    print("  ✓ Tuned model improved over baseline")
                else:
                    print("  ✗ Tuned model did not improve over baseline")
        except Exception as e:
            print(f"Could not compare metrics: {e}")
    
    # Determine reason
    if not step3_done:
        reason = "Missing baseline model or metrics"
    elif not (step4_done or baseline_metrics_exist):
        reason = "Missing evaluation results and baseline metrics"
    else:
        reason = "All prerequisites met"
    
    print(f"\nREADY_FOR_STEP_6={str(ready_for_step6).lower()}  REASON=\"{reason}\"")
    
    return ready_for_step6, reason

def main():
    """Main audit function"""
    print("SENTIMENT140 ASSIGNMENT 2 - PROGRESS AUDIT")
    print("Checking completion status for Steps 3-5")
    print()
    
    # Environment info
    print_env_info()
    
    # File audit
    file_status = audit_files()
    
    # Load and print baseline metrics
    baseline_metrics = load_and_print_metrics(
        "artifacts/bilstm_metrics.json", 
        "Baseline Metrics"
    )
    
    # Load and print tuning results
    print_tuning_results("artifacts/tuning_results.csv")
    
    # Load and print tuned metrics
    tuned_metrics = load_and_print_metrics(
        "artifacts/tuned_metrics.json", 
        "Tuned Model Metrics"
    )
    
    # Count CSV rows
    print("\nCSV File Row Counts:")
    print("-" * 30)
    count_csv_rows("artifacts/bilstm_test_predictions.csv", "Test Predictions")
    count_csv_rows("artifacts/bilstm_false_positives_top100.csv", "False Positives")
    count_csv_rows("artifacts/bilstm_false_negatives_top100.csv", "False Negatives")
    
    # Assess completion status
    step3_done, step4_done, step5_done = assess_completion_status(file_status)
    
    # Determine readiness
    ready, reason = determine_readiness(step3_done, step4_done, step5_done, file_status)
    
    return ready, reason

if __name__ == "__main__":
    main()
