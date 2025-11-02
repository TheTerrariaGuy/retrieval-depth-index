import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def plot_roc_pr_baseline(df):
    """Generate minimalist ROC and PR curves for baseline model"""
    
    # Set style for research paper look
    plt.style.use('default')
    
    # Extract true labels and prediction probabilities
    y_true = df['actual'].values
    y_prob = df['probability'].values
    
    # Create figure with 2 subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    ax1.plot(fpr, tpr, color='black', linewidth=1.5, label=f'AUC = {roc_auc:.3f}')
    ax1.plot([0, 1], [0, 1], color='gray', linewidth=0.8, linestyle='--', alpha=0.7)
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.0])
    ax1.set_xlabel('False Positive Rate', fontsize=12)
    ax1.set_ylabel('True Positive Rate', fontsize=12)
    ax1.set_title('ROC Curve - Baseline Model', fontsize=14, fontweight='bold')
    ax1.legend(frameon=False, fontsize=10)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(False)
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    
    # Baseline (random classifier for imbalanced data)
    pos_rate = np.mean(y_true)
    
    ax2.plot(recall, precision, color='black', linewidth=1.5, label=f'AUC = {pr_auc:.3f}')
    ax2.axhline(y=pos_rate, color='gray', linewidth=0.8, linestyle='--', alpha=0.7, 
                label=f'Baseline = {pos_rate:.3f}')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.0])
    ax2.set_xlabel('Recall', fontsize=12)
    ax2.set_ylabel('Precision', fontsize=12)
    ax2.set_title('Precision-Recall Curve - Baseline Model', fontsize=14, fontweight='bold')
    ax2.legend(frameon=False, fontsize=10)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(False)
    
    plt.tight_layout()
    return fig

def plot_confusion_matrix_and_metrics(df):
    """Plot confusion matrix and display metrics"""
    
    y_true = df['actual'].values
    y_pred = df['predicted'].values
    y_prob = df['probability'].values
    
    # Create figure with confusion matrix
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Plot confusion matrix
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.set_title('Confusion Matrix - Baseline Model', fontsize=14, fontweight='bold')
    
    # Add colorbar
    plt.colorbar(im, ax=ax)
    
    # Add labels
    classes = ['False', 'True']
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black",
                   fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    return fig

def print_detailed_metrics(df):
    """Print comprehensive metrics"""
    
    y_true = df['actual'].values
    y_pred = df['predicted'].values
    y_prob = df['probability'].values
    
    print("\n" + "="*60)
    print("BASELINE MODEL PERFORMANCE SUMMARY")
    print("="*60)
    
    # Dataset info
    print(f"Dataset Size: {len(df)} test samples")
    print(f"Class Distribution: {np.sum(y_true)} True ({np.mean(y_true):.1%}), {len(y_true) - np.sum(y_true)} False ({1-np.mean(y_true):.1%})")
    
    # Performance metrics
    print(f"\n📊 PERFORMANCE METRICS:")
    print(f"  Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"  F1-Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  ROC AUC:   {roc_auc_score(y_true, y_prob):.4f}")
    
    # Prediction distribution
    print(f"\n🎯 PREDICTION DISTRIBUTION:")
    print(f"  Predicted True:  {np.sum(y_pred)} ({np.mean(y_pred):.1%})")
    print(f"  Predicted False: {len(y_pred) - np.sum(y_pred)} ({1-np.mean(y_pred):.1%})")
    
    # Probability statistics
    print(f"\n📈 PROBABILITY STATISTICS:")
    print(f"  Mean:   {np.mean(y_prob):.4f}")
    print(f"  Median: {np.median(y_prob):.4f}")
    print(f"  Std:    {np.std(y_prob):.4f}")
    print(f"  Range:  [{np.min(y_prob):.4f}, {np.max(y_prob):.4f}]")
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n📋 CONFUSION MATRIX:")
    print("    Predicted")
    print("      F    T")
    print(f"  F {cm[0,0]:4d} {cm[0,1]:4d}")
    print(f"T {cm[1,0]:4d} {cm[1,1]:4d}")
    print("rue")

def main():
    try:
        # Load baseline model predictions
        print("Loading baseline model predictions...")
        df = pd.read_csv('baseline_model_predictions.csv')
        print(f"Loaded {len(df)} predictions")
        
        # Print detailed metrics
        print_detailed_metrics(df)
        
        # Generate ROC and PR curves
        print("\n🎨 Generating ROC and PR curves...")
        roc_fig = plot_roc_pr_baseline(df)
        roc_fig.savefig('baseline_roc_pr_curves.png', dpi=300, bbox_inches='tight')
        print("   ✅ ROC and PR curves saved as 'baseline_roc_pr_curves.png'")
        
        # Generate confusion matrix
        print("🎨 Generating confusion matrix...")
        cm_fig = plot_confusion_matrix_and_metrics(df)
        cm_fig.savefig('baseline_confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("   ✅ Confusion matrix saved as 'baseline_confusion_matrix.png'")
        
        # Show plots
        plt.show()
        
        print(f"\n✨ Analysis complete! Generated:")
        print(f"   📊 baseline_roc_pr_curves.png")
        print(f"   📋 baseline_confusion_matrix.png")
        
    except FileNotFoundError as e:
        print(f"❌ Error: Could not find file - {e}")
        print("   Make sure 'baseline_model_predictions.csv' exists in the current directory")
        print("   Run 'python baseline_model.py' first to generate predictions")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()