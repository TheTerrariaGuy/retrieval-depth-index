import pandas as pd
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import sys

class EvalDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def predict_batch(model, dataloader, device):
    """Predict on batches and return predictions, true labels, and probabilities"""
    model.eval()
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Making predictions"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_classes = torch.argmax(probabilities, dim=-1)
            
            all_predictions.extend(predicted_classes.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    return np.array(all_predictions), np.array(all_labels), np.array(all_probabilities)

def main():
    # Load data
    print("Loading data...")
    df = pd.read_csv('testing pipeline/fv1.csv')
    
    # Check required columns
    if 'prompt' not in df.columns or 'can_answer' not in df.columns:
        print("Error: CSV must have 'prompt' and 'can_answer' columns")
        sys.exit(1)
    
    # Prepare data
    texts = df['prompt'].tolist()
    
    # Convert labels to integers
    labels = []
    for label in df['can_answer']:
        if isinstance(label, bool):
            labels.append(int(label))
        else:
            labels.append(int(label))
    
    print(f"Loaded {len(texts)} samples")
    print(f"Label distribution - True: {sum(labels)}, False: {len(labels) - sum(labels)}")
    
    # Load model and tokenizer
    print("Loading model...")
    model_path = "./modernbert-finetuned"
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure the model exists at ./modernbert-finetuned")
        sys.exit(1)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"Using device: {device}")
    
    # Create dataset and dataloader
    dataset = EvalDataset(texts, labels, tokenizer)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False)
    
    # Make predictions
    print("Making predictions...")
    predictions, true_labels, probabilities = predict_batch(model, dataloader, device)
    
    # Extract probabilities for each class
    prob_false = probabilities[:, 0]  # Probability of class 0 (False)
    prob_true = probabilities[:, 1]   # Probability of class 1 (True)
    
    # Create confusion matrix
    cm = confusion_matrix(true_labels, predictions)
    
    # Print results
    print("\nConfusion Matrix:")
    print("                Predicted")
    print("                False  True")
    print(f"Actual False   {cm[0,0]:6d} {cm[0,1]:5d}")
    print(f"Actual True    {cm[1,0]:6d} {cm[1,1]:5d}")
    
    # Calculate metrics
    accuracy = (cm[0,0] + cm[1,1]) / cm.sum()
    precision = cm[1,1] / (cm[1,1] + cm[0,1]) if (cm[1,1] + cm[0,1]) > 0 else 0
    recall = cm[1,1] / (cm[1,1] + cm[1,0]) if (cm[1,1] + cm[1,0]) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\nMetrics:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['False', 'True'], 
                yticklabels=['False', 'True'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    # Save plot
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\nConfusion matrix plot saved as 'confusion_matrix.png'")
    
    # Save detailed results
    results_df = pd.DataFrame({
        'prompt': texts,
        'actual': true_labels,
        'predicted': predictions,
        'prob_false': prob_false,
        'prob_true': prob_true,
        'confidence': np.maximum(prob_false, prob_true),  # Confidence in prediction
        'correct': true_labels == predictions
    })
    
    results_df.to_csv('evaluation_results.csv', index=False)
    print("Detailed results saved as 'evaluation_results.csv'")
    
    # Save threshold analysis file
    threshold_analysis = []
    thresholds = np.arange(0.1, 1.0, 0.05)  # Test thresholds from 0.1 to 0.95
    
    print("\nGenerating threshold analysis...")
    for threshold in tqdm(thresholds, desc="Testing thresholds"):
        # Apply threshold: predict True if prob_true >= threshold
        threshold_predictions = (prob_true >= threshold).astype(int)
        
        # Calculate metrics for this threshold
        cm_thresh = confusion_matrix(true_labels, threshold_predictions)
        
        # Handle edge cases where a class might not be predicted
        if cm_thresh.shape == (2, 2):
            tn, fp, fn, tp = cm_thresh.ravel()
        else:
            # If only one class is predicted, handle gracefully
            if len(np.unique(threshold_predictions)) == 1:
                if threshold_predictions[0] == 0:  # All predicted as False
                    tn = np.sum(true_labels == 0)
                    fp = 0
                    fn = np.sum(true_labels == 1)
                    tp = 0
                else:  # All predicted as True
                    tn = 0
                    fp = np.sum(true_labels == 0)
                    fn = 0
                    tp = np.sum(true_labels == 1)
            else:
                continue
        
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        threshold_analysis.append({
            'threshold': threshold,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positives': tp,
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn
        })
    
    threshold_df = pd.DataFrame(threshold_analysis)
    threshold_df.to_csv('threshold_analysis.csv', index=False)
    print("Threshold analysis saved as 'threshold_analysis.csv'")
    
    plt.show()

if __name__ == "__main__":
    main()