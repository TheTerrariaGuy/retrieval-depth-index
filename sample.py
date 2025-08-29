import json
import random
import sys
import os
from pathlib import Path

def load_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def save_jsonl(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def sample_data(data, sample_size, seed=67):
    random.seed(seed)
    if sample_size >= len(data):
        return data
    return random.sample(data, sample_size)

def main():
    if len(sys.argv) < 4:
        print("Usage: python sample.py <input_file> <output_file> <sample_size> [seed]")
        return
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    sample_size = int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 67
    
    # Ensure input file is in data/ directory
    data_dir = Path("data")
    input_path = data_dir / input_file
    
    if not input_path.exists():
        print(f"Error: {input_path} not found")
        return
    
    print(f"Loading data from {input_path}...")
    data = load_jsonl(input_path)
    print(f"Loaded {len(data)} records")
    
    print(f"Sampling {sample_size} records with seed {seed}...")
    sampled_data = sample_data(data, sample_size, seed)
    print(f"Sampled {len(sampled_data)} records")
    
    # Save to data/ directory
    output_path = data_dir / output_file
    save_jsonl(sampled_data, output_path)
    print(f"Saved sampled data to {output_path}")

if __name__ == "__main__":
    main()
