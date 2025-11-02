import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import seaborn as sns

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

def plot_baseline_feature_analysis(df):
    """Plot feature distribution analysis for baseline model"""
    
    # Try to load cached features first, otherwise extract from test set only
    try:
        # Load only test set data for efficient processing
        original_df = pd.read_csv('fv1.csv')
        
        # Use the same workflow as baseline_model.py 
        y_all = original_df['can_answer'].astype(int).values
        
        # Step 1: Split first 
        from baseline_model import balance_dataset_indices, split_like_train_py
        train_indices, val_indices, test_indices = split_like_train_py(len(original_df), seed=67)
        
        # Step 2: Balance test split to get the actual test indices
        y_test_raw = y_all[test_indices]
        test_balanced_indices = balance_dataset_indices(y_test_raw, false_ratio=0.2)
        
        # Get actual test indices from original dataset
        actual_test_indices = test_indices[test_balanced_indices]
        
        # Extract features only for test set (much faster)
        from baseline_model import extract_features
        
        print("Extracting features for test set visualization...")
        features = []
        test_labels = []
        
        for i, idx in enumerate(actual_test_indices):
            if i % 500 == 0:
                print(f"Processing test sample {i}/{len(actual_test_indices)}")
            features.append(extract_features(original_df.iloc[idx]['prompt']))
            test_labels.append(original_df.iloc[idx]['can_answer'])
        
        feature_df = pd.DataFrame(features, columns=['query_length', 'average_idf', 'stopword_ratio'])
        feature_df['can_answer'] = test_labels
        
        # Create feature distribution plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Baseline Model - Feature Analysis', fontsize=16, fontweight='bold')
        
        # 1. Query Length Distribution
        axes[0, 0].hist(feature_df[feature_df['can_answer'] == True]['query_length'], 
                       bins=20, alpha=0.6, label='Can Answer (True)', color='green', density=True)
        axes[0, 0].hist(feature_df[feature_df['can_answer'] == False]['query_length'], 
                       bins=20, alpha=0.6, label='Cannot Answer (False)', color='red', density=True)
        axes[0, 0].set_xlabel('Query Length')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].set_title('Query Length Distribution by Class')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Average IDF Distribution
        axes[0, 1].hist(feature_df[feature_df['can_answer'] == True]['average_idf'], 
                       bins=30, alpha=0.6, label='Can Answer (True)', color='green', density=True)
        axes[0, 1].hist(feature_df[feature_df['can_answer'] == False]['average_idf'], 
                       bins=30, alpha=0.6, label='Cannot Answer (False)', color='red', density=True)
        axes[0, 1].set_xlabel('Average IDF')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].set_title('Average IDF Distribution by Class')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Stopword Ratio Distribution
        axes[1, 0].hist(feature_df[feature_df['can_answer'] == True]['stopword_ratio'], 
                       bins=20, alpha=0.6, label='Can Answer (True)', color='green', density=True)
        axes[1, 0].hist(feature_df[feature_df['can_answer'] == False]['stopword_ratio'], 
                       bins=20, alpha=0.6, label='Cannot Answer (False)', color='red', density=True)
        axes[1, 0].set_xlabel('Stopword Ratio')
        axes[1, 0].set_ylabel('Density')
        axes[1, 0].set_title('Stopword Ratio Distribution by Class')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Prediction Probability Distribution
        axes[1, 1].hist(df[df['actual'] == True]['probability'], 
                       bins=30, alpha=0.6, label='Actual: Can Answer', color='green', density=True)
        axes[1, 1].hist(df[df['actual'] == False]['probability'], 
                       bins=30, alpha=0.6, label='Actual: Cannot Answer', color='red', density=True)
        axes[1, 1].set_xlabel('Predicted Probability')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Model Prediction Probability by True Class')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
        
    except Exception as e:
        print(f"Could not create feature analysis: {e}")
        return None

def print_baseline_summary(df):
    """Print summary statistics for baseline model"""
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    y_true = df['actual'].values
    y_pred = df['predicted'].values
    y_prob = df['probability'].values
    
    print("\n" + "="*60)
    print("BASELINE MODEL PERFORMANCE SUMMARY")
    print("="*60)
    
    print(f"Dataset Size: {len(df)} test samples")
    print(f"Class Distribution: {np.sum(y_true)} True, {len(y_true) - np.sum(y_true)} False")
    print(f"Class Imbalance Ratio: {np.mean(y_true):.3f}")
    
    print(f"\nModel Metrics:")
    print(f"  Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"  F1-Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  ROC AUC:   {roc_auc_score(y_true, y_prob):.4f}")
    
    # Prediction distribution
    print(f"\nPrediction Distribution:")
    print(f"  Predicted True:  {np.sum(y_pred)}")
    print(f"  Predicted False: {len(y_pred) - np.sum(y_pred)}")
    
    # Probability statistics
    print(f"\nProbability Statistics:")
    print(f"  Mean:   {np.mean(y_prob):.4f}")
    print(f"  Median: {np.median(y_prob):.4f}")
    print(f"  Std:    {np.std(y_prob):.4f}")
    print(f"  Min:    {np.min(y_prob):.4f}")
    print(f"  Max:    {np.max(y_prob):.4f}")

def main():
    try:
        # Load baseline model predictions
        print("Loading baseline model predictions...")
        df = pd.read_csv('baseline_model_predictions.csv')
        print(f"Loaded {len(df)} predictions")
        
        # Print summary statistics
        print_baseline_summary(df)
        
        # Generate ROC and PR curves
        print("\nGenerating ROC and PR curves...")
        roc_fig = plot_roc_pr_baseline(df)
        roc_fig.savefig('baseline_roc_pr_curves.png', dpi=300, bbox_inches='tight')
        print("ROC and PR curves saved as 'baseline_roc_pr_curves.png'")
        
        # Generate feature analysis (optional - may take time)
        print("\nGenerating feature analysis...")
        try:
            feature_fig = plot_baseline_feature_analysis(df)
            if feature_fig:
                feature_fig.savefig('baseline_feature_analysis.png', dpi=300, bbox_inches='tight')
                print("Feature analysis saved as 'baseline_feature_analysis.png'")
        except Exception as e:
            print(f"Skipping feature analysis due to error: {e}")
        
        # Show plots
        plt.show()
        
    except FileNotFoundError as e:
        print(f"Error: Could not find file - {e}")
        print("Make sure 'baseline_model_predictions.csv' exists in the current directory")
        print("Run 'python baseline_model.py' first to generate predictions")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()