import sys
import pandas as pd
import numpy as np
from datasets import load_dataset

FALSE_RATIO = 0.2  # Same as train.py

def balance_dataset(dataset, false_ratio):
    """Balance dataset to specified False ratio - same logic as train.py"""
    labels = np.array(dataset['labels'])
    
    true_count = np.sum(labels == 1)
    false_count = np.sum(labels == 0)
    
    print(f"  Original distribution - True: {true_count}, False: {false_count}")
    
    if true_count == 0 or false_count == 0:
        print("  Warning: One class has 0 samples, skipping balancing")
        return dataset
    
    true_ratio = 1.0 - false_ratio
    
    max_possible_false = int(true_count * false_ratio / true_ratio)
    max_possible_true = int(false_count * true_ratio / false_ratio)
    
    if max_possible_false <= false_count:
        target_false = max_possible_false
        target_true = true_count
    else:
        target_false = false_count
        target_true = max_possible_true
    
    true_indices = np.where(labels == 1)[0]
    false_indices = np.where(labels == 0)[0]
    
    np.random.seed(67)
    selected_true = np.random.choice(true_indices, min(target_true, len(true_indices)), replace=False)
    selected_false = np.random.choice(false_indices, min(target_false, len(false_indices)), replace=False)
    
    balanced_indices = np.concatenate([selected_true, selected_false])
    np.random.shuffle(balanced_indices)
    
    balanced_dataset = dataset.select(balanced_indices.tolist())
    
    actual_false_ratio = target_false / (target_true + target_false)
    print(f"New distribution \n True: {target_true}, False: {target_false} (False ratio: {actual_false_ratio:.3f})")
    return balanced_dataset

def main():
    if len(sys.argv) < 2:
        print("Usage: python get_test_split.py <input_file> [max_samples] [output_file]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    max_samples = int(sys.argv[2]) if len(sys.argv) > 2 else None
    output_file = sys.argv[3] if len(sys.argv) > 3 else "test_split.csv"
    
    print(f"Loading data from {input_file}...")
    
    # Load dataset exactly like in train.py
    dataset = load_dataset('csv', data_files={'train': input_file})['train']

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        print(f"Using {max_samples} samples.")

    # Same split as train.py
    train_test = dataset.train_test_split(test_size=0.2, seed=67)
    val_test = train_test['test'].train_test_split(test_size=0.5, seed=67)

    test_dataset = val_test['test']  # 10% of original data
    
    print(f"Test dataset size (before balancing): {len(test_dataset)}")
    
    # Convert labels like in train.py
    def convert_labels(examples):
        labels = []
        for label in examples["can_answer"]:
            if isinstance(label, bool):
                labels.append(int(label))
            else:
                labels.append(int(label))
        return {"labels": labels}

    test_dataset = test_dataset.map(convert_labels, batched=True)
    
    # Apply balancing if FALSE_RATIO is set (same as train.py)
    if FALSE_RATIO is not None:
        print("Applying balancing...")
        test_dataset = balance_dataset(test_dataset, FALSE_RATIO)
    
    print(f"Final test dataset size: {len(test_dataset)}")
    
    # Convert to pandas and save
    test_df = test_dataset.to_pandas()
    test_df.to_csv(output_file, index=False)
    
    print(f"Test split saved to {output_file}")
    print(f"Columns: {list(test_df.columns)}")
    
    # Show label distribution if can_answer column exists
    if 'can_answer' in test_df.columns:
        true_count = test_df['can_answer'].sum()
        false_count = len(test_df) - true_count
        print(f"Label distribution - True: {true_count}, False: {false_count}")

if __name__ == "__main__":
    main()