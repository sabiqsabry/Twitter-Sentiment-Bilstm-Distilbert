#!/usr/bin/env python3
"""
BERT Progress Probe Script for Sentiment140 Assignment 2
Analyzes DistilBERT training progress and provides status summary
"""

import os
import json
import glob
from pathlib import Path
from typing import Optional, Dict, Any, List

def find_output_directory() -> Optional[str]:
    """Find the BERT output directory from common patterns"""
    possible_dirs = [
        "models/distilbert-sent140",
        "models/distilbert-full",
        "models/distilbert_best"
    ]
    
    print("=" * 60)
    print("OUTPUT DIRECTORY DETECTION")
    print("=" * 60)
    
    for dir_path in possible_dirs:
        if os.path.exists(dir_path):
            print(f"✓ Using output directory: {dir_path}")
            return dir_path
    
    print("✗ No BERT output directory found in common locations:")
    for dir_path in possible_dirs:
        print(f"  - {dir_path}")
    return None

def find_trainer_state(output_dir: str) -> Optional[Dict[str, Any]]:
    """Find and load trainer_state.json"""
    print("\n" + "=" * 60)
    print("TRAINER STATE DETECTION")
    print("=" * 60)
    
    # First try root directory
    root_state_path = os.path.join(output_dir, "trainer_state.json")
    if os.path.exists(root_state_path):
        print(f"✓ Found trainer_state.json in root: {root_state_path}")
        try:
            with open(root_state_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"✗ Error loading {root_state_path}: {e}")
    
    # Look for checkpoint directories
    checkpoint_pattern = os.path.join(output_dir, "checkpoint-*")
    checkpoints = glob.glob(checkpoint_pattern)
    
    if not checkpoints:
        print("✗ No checkpoint directories found")
        return None
    
    # Sort by step number (extract number from checkpoint-{step})
    def extract_step(checkpoint_path):
        try:
            return int(checkpoint_path.split("checkpoint-")[-1])
        except:
            return 0
    
    checkpoints.sort(key=extract_step, reverse=True)
    latest_checkpoint = checkpoints[0]
    
    print(f"✓ Found {len(checkpoints)} checkpoint(s), using latest: {os.path.basename(latest_checkpoint)}")
    
    # Try to load trainer_state.json from latest checkpoint
    checkpoint_state_path = os.path.join(latest_checkpoint, "trainer_state.json")
    if os.path.exists(checkpoint_state_path):
        print(f"✓ Found trainer_state.json in latest checkpoint")
        try:
            with open(checkpoint_state_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"✗ Error loading {checkpoint_state_path}: {e}")
    
    print("✗ No trainer_state.json found in any location")
    return None

def print_progress_summary(trainer_state: Dict[str, Any]):
    """Print human-readable progress summary"""
    print("\n" + "=" * 60)
    print("PROGRESS SUMMARY")
    print("=" * 60)
    
    # Global step info
    global_step = trainer_state.get("global_step", "n/a")
    max_steps = trainer_state.get("max_steps", "n/a")
    
    print(f"Global Step: {global_step}")
    print(f"Max Steps: {max_steps}")
    
    if isinstance(global_step, int) and isinstance(max_steps, int):
        percent_complete = (global_step / max_steps) * 100
        print(f"Progress: {percent_complete:.1f}%")
    else:
        print("Progress: (n/a)")
    
    # Log history
    log_history = trainer_state.get("log_history", [])
    if log_history:
        print(f"\nLast {min(5, len(log_history))} log entries:")
        print("-" * 80)
        
        for i, log in enumerate(log_history[-5:]):
            print(f"Entry {len(log_history) - 4 + i}:")
            print(f"  Step: {log.get('step', 'n/a')}")
            print(f"  Epoch: {log.get('epoch', 'n/a')}")
            print(f"  Train Loss: {log.get('train_loss', 'n/a')}")
            print(f"  Eval Loss: {log.get('eval_loss', 'n/a')}")
            print(f"  Eval F1: {log.get('eval_f1', 'n/a')}")
            print(f"  Eval Accuracy: {log.get('eval_accuracy', 'n/a')}")
            print()
    else:
        print("\nNo log history found")
    
    # Best metrics
    best_metric = trainer_state.get("best_metric", "n/a")
    best_model_checkpoint = trainer_state.get("best_model_checkpoint", "n/a")
    
    print(f"Best Metric: {best_metric}")
    print(f"Best Model Checkpoint: {best_model_checkpoint}")

def list_checkpoints(output_dir: str):
    """List saved checkpoints"""
    print("\n" + "=" * 60)
    print("SAVED CHECKPOINTS")
    print("=" * 60)
    
    checkpoint_pattern = os.path.join(output_dir, "checkpoint-*")
    checkpoints = glob.glob(checkpoint_pattern)
    
    if not checkpoints:
        print("No checkpoints found")
        return
    
    # Sort by step number
    def extract_step(checkpoint_path):
        try:
            return int(checkpoint_path.split("checkpoint-")[-1])
        except:
            return 0
    
    checkpoints.sort(key=extract_step, reverse=True)
    
    print(f"Found {len(checkpoints)} checkpoint(s):")
    for i, checkpoint in enumerate(checkpoints[:3]):  # Show last 3
        checkpoint_name = os.path.basename(checkpoint)
        step = extract_step(checkpoint)
        print(f"  {i+1}. {checkpoint_name} (step {step})")

def check_artifacts():
    """Check for expected artifacts and reports"""
    print("\n" + "=" * 60)
    print("ARTIFACTS & REPORTS STATUS")
    print("=" * 60)
    
    artifacts_to_check = [
        ("artifacts/distilbert_full_metrics.json", "Full metrics JSON"),
        ("artifacts/distilbert_metrics.json", "Metrics JSON"),
        ("artifacts/distilbert_full_test_predictions.csv", "Test predictions"),
        ("reports/distilbert_full_test_report.txt", "Test report"),
        ("plots/distilbert_full_learning_curves.png", "Learning curves"),
        ("plots/distilbert_full_confusion_matrix.png", "Confusion matrix"),
        ("plots/distilbert_full_roc_curve.png", "ROC curve"),
        ("plots/distilbert_full_pr_curve.png", "PR curve")
    ]
    
    for filepath, description in artifacts_to_check:
        exists = os.path.exists(filepath)
        status = "FOUND" if exists else "MISSING"
        print(f"{status:>6} {description}: {filepath}")

def determine_next_action(trainer_state: Dict[str, Any], output_dir: str) -> str:
    """Determine the next action based on current state"""
    print("\n" + "=" * 60)
    print("NEXT ACTION RECOMMENDATION")
    print("=" * 60)
    
    global_step = trainer_state.get("global_step", 0)
    max_steps = trainer_state.get("max_steps", None)
    
    # Check if training is still in progress
    if max_steps and global_step < max_steps:
        print("NEXT_ACTION=RESUME_TRAINING")
        print("HOW: Re-run your training entry point with resume_from_checkpoint=True")
        return "RESUME_TRAINING"
    
    # Check if final artifacts are missing
    missing_artifacts = []
    key_artifacts = [
        "artifacts/distilbert_full_metrics.json",
        "artifacts/distilbert_full_test_predictions.csv",
        "reports/distilbert_full_test_report.txt"
    ]
    
    for artifact in key_artifacts:
        if not os.path.exists(artifact):
            missing_artifacts.append(artifact)
    
    if missing_artifacts:
        print("NEXT_ACTION=RUN_FINAL_EVAL")
        print("WHAT: Run the evaluation/export function to generate predictions, plots, and metrics JSON")
        print("Missing artifacts:")
        for artifact in missing_artifacts:
            print(f"  - {artifact}")
        return "RUN_FINAL_EVAL"
    
    print("NEXT_ACTION=DONE")
    print("All training and evaluation artifacts are complete!")
    return "DONE"

def main():
    """Main function"""
    print("DISTILBERT PROGRESS PROBE")
    print("Analyzing training status for Sentiment140 DistilBERT")
    print()
    
    # Find output directory
    output_dir = find_output_directory()
    if not output_dir:
        print("\n✗ Cannot proceed without finding output directory")
        exit(1)
    
    # Find trainer state
    trainer_state = find_trainer_state(output_dir)
    if not trainer_state:
        print("\n✗ Cannot proceed without trainer_state.json")
        exit(1)
    
    # Print progress summary
    print_progress_summary(trainer_state)
    
    # List checkpoints
    list_checkpoints(output_dir)
    
    # Check artifacts
    check_artifacts()
    
    # Determine next action
    next_action = determine_next_action(trainer_state, output_dir)
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Output Directory: {output_dir}")
    print(f"Next Action: {next_action}")

if __name__ == "__main__":
    main()
