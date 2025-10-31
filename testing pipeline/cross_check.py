import pandas as pd
import json
from sklearn.metrics import confusion_matrix

def load_and_prepare_data():
    full_rdi = pd.read_csv('v2.csv')
    human_set = pd.read_csv('human_set.csv')
    
    human_set['can_answer_human'] = human_set['RDI'].map({1: True, 0: False})
    human_set['prompt_clean'] = human_set['query'].str.strip().str.lower()
    full_rdi['prompt_clean'] = full_rdi['prompt'].str.strip().str.lower()
    
    return full_rdi, human_set

def merge_datasets(full_rdi, human_set):
    merged = pd.merge(
        full_rdi[['prompt', 'prompt_clean', 'can_answer']], 
        human_set[['query', 'prompt_clean', 'can_answer_human']], 
        on='prompt_clean', 
        how='inner',
        suffixes=('_rdi', '_human')
    )
    
    return merged

def calculate_confusion_matrix_only(merged, subset_name=""):    
    y_true = merged['can_answer_human']
    y_pred = merged['can_answer']
    
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\nCONFUSION MATRIX {subset_name}")
    print("=" * 50)
    print(f"Total prompts compared: {len(merged)}")
    print(f"\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"                False  True")
    print(f"Actual False    {cm[0,0]:5d}  {cm[0,1]:4d}")
    print(f"Actual True     {cm[1,0]:5d}  {cm[1,1]:4d}")
    
    return cm

def save_prompts_by_matrix_quadrant(merged, filename_suffix=""):
    true_negatives = merged[(merged['can_answer'] == False) & (merged['can_answer_human'] == False)]
    false_positives = merged[(merged['can_answer'] == True) & (merged['can_answer_human'] == False)]
    false_negatives = merged[(merged['can_answer'] == False) & (merged['can_answer_human'] == True)]
    true_positives = merged[(merged['can_answer'] == True) & (merged['can_answer_human'] == True)]
    
    filename = f'confusion_matrix_prompts{filename_suffix}.txt'
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"CONFUSION MATRIX PROMPTS{filename_suffix}\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"TRUE NEGATIVES (RDI=False, Human=False): {len(true_negatives)} prompts\n")
        f.write("=" * 50 + "\n")
        for i, row in true_negatives.iterrows():
            f.write(f"{row['prompt']}\n")
        f.write("\n\n")
        
        f.write(f"FALSE POSITIVES (RDI=True, Human=False): {len(false_positives)} prompts\n")
        f.write("=" * 50 + "\n")
        for i, row in false_positives.iterrows():
            f.write(f"{row['prompt']}\n")
        f.write("\n\n")
        
        f.write(f"FALSE NEGATIVES (RDI=False, Human=True): {len(false_negatives)} prompts\n")
        f.write("=" * 50 + "\n")
        for i, row in false_negatives.iterrows():
            f.write(f"{row['prompt']}\n")
        f.write("\n\n")
        
        f.write(f"TRUE POSITIVES (RDI=True, Human=True): {len(true_positives)} prompts\n")
        f.write("=" * 50 + "\n")
        for i, row in true_positives.iterrows():
            f.write(f"{row['prompt']}\n")

def main():
    try:
        full_rdi, human_set = load_and_prepare_data()
        merged_all = merge_datasets(full_rdi, human_set)
        
        if len(merged_all) == 0:
            return
        
        calculate_confusion_matrix_only(merged_all, "(All Data)")
        # save_prompts_by_matrix_quadrant(merged_all, "")

    except Exception as e:
        print("An error occurred during processing:", e)
        pass

if __name__ == "__main__":
    main()