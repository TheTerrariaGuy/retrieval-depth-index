import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import seaborn as sns

def plot_roc_pr_minimal(df):
    """Generate minimalist ROC and PR curves side by side"""
    
    # Set style for research paper look
    plt.style.use('default')
    
    # Extract true labels and prediction probabilities
    y_true = df['actual'].values
    y_prob_true = df['prob_true'].values
    
    # Create figure with 2 subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob_true)
    roc_auc = auc(fpr, tpr)
    
    ax1.plot(fpr, tpr, color='black', linewidth=1.5, label=f'AUC = {roc_auc:.3f}')
    ax1.plot([0, 1], [0, 1], color='gray', linewidth=0.8, linestyle='--', alpha=0.7)
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.0])
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curve', fontsize=12)
    ax1.legend(frameon=False, fontsize=10)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(False)
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob_true)
    pr_auc = auc(recall, precision)
    
    # Baseline (random classifier for imbalanced data)
    pos_rate = np.mean(y_true)
    
    ax2.plot(recall, precision, color='black', linewidth=1.5, label=f'AUC = {pr_auc:.3f}')
    ax2.axhline(y=pos_rate, color='gray', linewidth=0.8, linestyle='--', alpha=0.7, 
                label=f'Baseline = {pos_rate:.3f}')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.0])
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curve', fontsize=12)
    ax2.legend(frameon=False, fontsize=10)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(False)
    
    plt.tight_layout()
    return fig

def plot_threshold_analysis(threshold_df):
    """Plot threshold analysis metrics"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Threshold Analysis', fontsize=16, fontweight='bold')
    
    thresholds = threshold_df['threshold']
    
    # 1. Accuracy, Precision, Recall vs Threshold
    axes[0, 0].plot(thresholds, threshold_df['accuracy'], 'b-', label='Accuracy', linewidth=2)
    axes[0, 0].plot(thresholds, threshold_df['precision'], 'r-', label='Precision', linewidth=2)
    axes[0, 0].plot(thresholds, threshold_df['recall'], 'g-', label='Recall', linewidth=2)
    axes[0, 0].set_xlabel('Threshold')
    axes[0, 0].set_ylabel('Score')
    axes[0, 0].set_title('Metrics vs Threshold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlim([thresholds.min(), thresholds.max()])
    
    # 2. F1 Score vs Threshold
    axes[0, 1].plot(thresholds, threshold_df['f1_score'], 'purple', linewidth=2)
    axes[0, 1].set_xlabel('Threshold')
    axes[0, 1].set_ylabel('F1 Score')
    axes[0, 1].set_title('F1 Score vs Threshold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xlim([thresholds.min(), thresholds.max()])
    
    # Find best F1 threshold
    best_f1_idx = threshold_df['f1_score'].idxmax()
    best_f1_threshold = threshold_df.loc[best_f1_idx, 'threshold']
    best_f1_score = threshold_df.loc[best_f1_idx, 'f1_score']
    axes[0, 1].axvline(x=best_f1_threshold, color='red', linestyle='--', alpha=0.7)
    axes[0, 1].text(best_f1_threshold + 0.02, best_f1_score, 
                    f'Best: {best_f1_threshold:.2f}', fontsize=10)
    
    # 3. Confusion Matrix components
    axes[1, 0].plot(thresholds, threshold_df['true_positives'], 'g-', label='True Positives', linewidth=2)
    axes[1, 0].plot(thresholds, threshold_df['false_positives'], 'r-', label='False Positives', linewidth=2)
    axes[1, 0].plot(thresholds, threshold_df['true_negatives'], 'b-', label='True Negatives', linewidth=2)
    axes[1, 0].plot(thresholds, threshold_df['false_negatives'], 'orange', label='False Negatives', linewidth=2)
    axes[1, 0].set_xlabel('Threshold')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Confusion Matrix Components vs Threshold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlim([thresholds.min(), thresholds.max()])
    
    # 4. Precision vs Recall (PR curve from thresholds)
    axes[1, 1].plot(threshold_df['recall'], threshold_df['precision'], 'darkgreen', linewidth=2)
    axes[1, 1].set_xlabel('Recall')
    axes[1, 1].set_ylabel('Precision')
    axes[1, 1].set_title('Precision vs Recall (from thresholds)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Mark best F1 point
    best_precision = threshold_df.loc[best_f1_idx, 'precision']
    best_recall = threshold_df.loc[best_f1_idx, 'recall']
    axes[1, 1].plot(best_recall, best_precision, 'ro', markersize=8, 
                    label=f'Best F1 ({best_f1_threshold:.2f})')
    axes[1, 1].legend()
    
    plt.tight_layout()
    return fig

def main():
    try:
        # Load evaluation results
        print("Loading evaluation results...")
        eval_df = pd.read_csv('evaluation_results.csv')
        print(f"Loaded {len(eval_df)} samples")
        
        # Generate ROC and PR curves
        print("Generating ROC and PR curves...")
        roc_fig = plot_roc_pr_minimal(eval_df)
        roc_fig.savefig('roc_pr_curves.png', dpi=300, bbox_inches='tight')
        print("ROC and PR curves saved as 'roc_pr_curves.png'")
        
        # Load threshold analysis if available
        try:
            threshold_df = pd.read_csv('threshold_analysis.csv')
            print(f"Loaded threshold analysis with {len(threshold_df)} thresholds")
            
            # Generate threshold analysis plots
            print("Generating threshold analysis plots...")
            thresh_fig = plot_threshold_analysis(threshold_df)
            thresh_fig.savefig('threshold_analysis.png', dpi=300, bbox_inches='tight')
            print("Threshold analysis saved as 'threshold_analysis.png'")
            
            # Print summary statistics
            print("\n" + "="*50)
            print("SUMMARY STATISTICS")
            print("="*50)
            
            best_f1_idx = threshold_df['f1_score'].idxmax()
            best_acc_idx = threshold_df['accuracy'].idxmax()
            
            print(f"Best F1 Score: {threshold_df.loc[best_f1_idx, 'f1_score']:.4f} at threshold {threshold_df.loc[best_f1_idx, 'threshold']:.2f}")
            print(f"Best Accuracy: {threshold_df.loc[best_acc_idx, 'accuracy']:.4f} at threshold {threshold_df.loc[best_acc_idx, 'threshold']:.2f}")
            
            # Calculate AUC from evaluation results
            from sklearn.metrics import roc_auc_score
            auc_score = roc_auc_score(eval_df['actual'], eval_df['prob_true'])
            print(f"ROC AUC Score: {auc_score:.4f}")
            
        except FileNotFoundError:
            print("threshold_analysis.csv not found, skipping threshold plots")
        
        plt.show()
        
    except FileNotFoundError as e:
        print(f"Error: Could not find file - {e}")
        print("Make sure 'evaluation_results.csv' exists in the current directory")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()