#!/usr/bin/env python3
"""
MVP script to test the fine-tuned ModernBERT model on sampled data.
"""

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

def load_model():
    """Load the fine-tuned model and tokenizer."""
    model_path = "./modernbert-finetuned"
    print(f"Loading model from {model_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Model loaded on {device}")
    
    return model, tokenizer, device

def predict_batch_with_probabilities(model, tokenizer, device, texts, batch_size=32):
    """Predict probabilities for a batch of texts."""
    model.eval()
    all_probabilities = []
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        
        # Tokenize batch
        inputs = tokenizer(
            batch_texts, 
            truncation=True, 
            padding=True, 
            max_length=512, 
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)
            # Get probability for class 1 (True)
            prob_true = probabilities[:, 1].cpu().numpy()
            all_probabilities.extend(prob_true)
    
    return np.array(all_probabilities)

def predict_batch(model, tokenizer, device, texts, batch_size=32):
    """Predict labels for a batch of texts using default 0.5 threshold."""
    probabilities = predict_batch_with_probabilities(model, tokenizer, device, texts, batch_size)
    return (probabilities > 0.5).astype(int)

def analyze_thresholds(probabilities, true_labels, thresholds):
    """Analyze performance across different thresholds."""
    results = []
    
    for threshold in thresholds:
        predictions = (probabilities > threshold).astype(int)
        cm = confusion_matrix(true_labels, predictions)
        
        # Calculate metrics
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0,0], 0, 0, 0)
        
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
        true_positive_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        
        results.append({
            'threshold': threshold,
            'false_positives': fp,
            'false_positive_rate': false_positive_rate,
            'true_positive_rate': true_positive_rate,
            'precision': precision,
            'accuracy': accuracy,
            'total_predicted_positive': tp + fp
        })
    
    return results

def plot_threshold_analysis(results):
    """Generate plots for threshold analysis."""
    thresholds = [r['threshold'] for r in results]
    false_positives = [r['false_positives'] for r in results]
    false_positive_rates = [r['false_positive_rate'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    precisions = [r['precision'] for r in results]
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: False Positives vs Threshold
    ax1.plot(thresholds, false_positives, 'r-', linewidth=2, marker='o', markersize=4)
    ax1.set_xlabel('Threshold')
    ax1.set_ylabel('False Positives (Count)')
    ax1.set_title('False Positives vs Threshold')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: False Positive Rate vs Threshold
    ax2.plot(thresholds, false_positive_rates, 'orange', linewidth=2, marker='s', markersize=4)
    ax2.set_xlabel('Threshold')
    ax2.set_ylabel('False Positive Rate')
    ax2.set_title('False Positive Rate vs Threshold')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Accuracy vs Threshold
    ax3.plot(thresholds, accuracies, 'g-', linewidth=2, marker='^', markersize=4)
    ax3.set_xlabel('Threshold')
    ax3.set_ylabel('Accuracy')
    ax3.set_title('Accuracy vs Threshold')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Precision vs Threshold
    ax4.plot(thresholds, precisions, 'b-', linewidth=2, marker='d', markersize=4)
    ax4.set_xlabel('Threshold')
    ax4.set_ylabel('Precision')
    ax4.set_title('Precision vs Threshold')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('threshold_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Graph saved as 'threshold_analysis.png'")

def main():
    # Load data
    data_file = "./testing pipeline/fv1.csv"
    print(f"Loading data from {data_file}...")
    df = pd.read_csv(data_file)
    
    # Sample 1000 entries
    sample_size = min(1000, len(df))
    df_sample = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    print(f"Testing on {len(df_sample)} sampled entries")
    
    # Load model
    model, tokenizer, device = load_model()
    
    # Prepare data
    texts = df_sample["prompt"].tolist()
    true_labels = np.array(df_sample["can_answer"].astype(int).tolist())
    
    print("Running predictions with probabilities...")
    probabilities = predict_batch_with_probabilities(model, tokenizer, device, texts)
    
    # Test different thresholds
    thresholds = np.arange(0.1, 0.95, 0.05)
    print(f"Analyzing {len(thresholds)} different thresholds...")
    
    results = analyze_thresholds(probabilities, true_labels, thresholds)
    
    # Print threshold analysis table
    print(f"\n=== Threshold Analysis ===")
    print(f"{'Threshold':<10} {'FP Count':<8} {'FP Rate':<8} {'Accuracy':<9} {'Precision':<9}")
    print("-" * 50)
    for r in results:
        print(f"{r['threshold']:<10.2f} {r['false_positives']:<8d} {r['false_positive_rate']:<8.3f} {r['accuracy']:<9.3f} {r['precision']:<9.3f}")
    
    # Find optimal thresholds
    best_accuracy = max(results, key=lambda x: x['accuracy'])
    best_precision = max(results, key=lambda x: x['precision'])
    min_fp = min(results, key=lambda x: x['false_positives'])
    
    print(f"\n=== Optimal Thresholds ===")
    print(f"Best Accuracy: {best_accuracy['threshold']:.2f} (Accuracy: {best_accuracy['accuracy']:.3f})")
    print(f"Best Precision: {best_precision['threshold']:.2f} (Precision: {best_precision['precision']:.3f})")
    print(f"Minimum False Positives: {min_fp['threshold']:.2f} (FP: {min_fp['false_positives']})")
    
    # Generate graphs
    plot_threshold_analysis(results)
    
    # Default threshold results (0.5)
    default_predictions = predict_batch(model, tokenizer, device, texts)
    default_accuracy = accuracy_score(true_labels, default_predictions)
    
    print(f"\n=== Default Threshold (0.5) Results ===")
    print(f"Accuracy: {default_accuracy:.4f}")
    print(classification_report(true_labels, default_predictions, target_names=["False", "True"]))

if __name__ == "__main__":
    main()