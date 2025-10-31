import os
import json
import asyncio
import sys
import signal
import re
from sentence_transformers import CrossEncoder
import torch
from itertools import islice
from tqdm import tqdm

'''
========= How to Use =========

    python3.12 rank.py

==============================

This script ranks sentences from scraped search results using a CrossEncoder NLP model.
It reads the output from scrape.py and outputs ranked sentences.
'''

shutdown_flag = False
model = None

def signal_handler(signum, frame):
    global shutdown_flag
    print(f"\nReceived signal {signum}. Initiating graceful shutdown...")
    shutdown_flag = True

signal.signal(signal.SIGINT, signal_handler)
if hasattr(signal, 'SIGTERM'):
    signal.signal(signal.SIGTERM, signal_handler)

# def init_minilm(model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"): # cross-encoder/ms-marco-TinyBERT-L2-v2
def init_minilm(model_name: str = "cross-encoder/ms-marco-TinyBERT-L2-v2"):
    global model
    model = CrossEncoder(model_name)
    return model

def batched(itin, n):
    it = iter(itin)
    while True:
        batch = list(islice(it, n))
        if not batch:
            break
        yield batch


def rank_sentences(query: str, sentences: list[str], model: CrossEncoder = model, top_k: int = 10, batch_size: int = 25): 
    if not model:
        model = init_minilm()
    
    if not sentences:
        return ""
    
    all_scores = []
    for batch in batched(sentences, batch_size):
        pairs = [(query, sentence) for sentence in batch]
        try:
            scores = model.predict(pairs)
            all_scores.extend(scores.tolist() if hasattr(scores, 'tolist') else scores)
        except Exception as e:
            print(f"Error ranking batch: {e}")
            all_scores.extend([0.0] * len(batch))
    
    scored_sentences = list(zip(sentences, all_scores))
    scored_sentences.sort(key=lambda x: x[1], reverse=True)
    
    top_sentences = [sentence for sentence, score in scored_sentences[:top_k]]
    return " ".join(top_sentences)

def split_sentences(text: str) -> list[str]:
    if not text:
        return []
    sentences = re.split(r'[.!?]+\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences

# Data loading
def load_scraped_data(file_path):
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    except FileNotFoundError:
        print(f"File {file_path} not found.")
    return data

def load_processed_ranked(output_file):
    processed = set()
    try:
        with open(output_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    if 'query' in data:
                        processed.add(data['query'])
    except FileNotFoundError:
        pass
    return processed

def save_result(result, output_file):
    """Save result to JSONL file"""
    with open(output_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result, ensure_ascii=False) + '\n')

def rank_scraped_results(scraped_item):
    """Rank the scraped results for a single item and create merged top sentences per result"""
    query = scraped_item.get('query', '')
    answer = scraped_item.get('answer', '')  # This might not exist in scraped data
    results = scraped_item.get('results', [])
    
    merged_results = []
    total_sentences = 0
    valid_sources = 0
    
    for result_idx, result in enumerate(results, 1):
        result_text = ""
        
        if isinstance(result, list):
            # Handle scraped-200.jsonl format where results are arrays of strings
            valid_texts = []
            for text_piece in result:
                if isinstance(text_piece, str) and text_piece and not text_piece.startswith(('|||', 'Error:')):
                    valid_texts.append(text_piece)
            result_text = ' '.join(valid_texts)
        elif isinstance(result, dict):
            # Handle original format where results are objects with 'text' field
            text = result.get('text', '')
            if text and not text.startswith('|||') and not text.startswith('Error:'):
                result_text = text
        elif isinstance(result, str):
            # Handle simple string format
            if result and not result.startswith(('|||', 'Error:')):
                result_text = result
        
        if result_text:
            # Split into sentences and rank top 5 for this result
            sentences = split_sentences(result_text)
            total_sentences += len(sentences)
            
            if sentences:
                # Get top 5 sentences for this result
                top_sentences_text = rank_sentences(query, sentences, top_k=5)
                
                # Create merged sentence with identifier
                identifier = f"[Result {result_idx}]"
                merged_sentence = f"{identifier} {top_sentences_text}"
                merged_results.append(merged_sentence)
                valid_sources += 1
    
    # Join all merged results
    final_ranked_text = " ".join(merged_results)
    
    return {
        "query": query,
        "answer": answer,
        "ranked_text": final_ranked_text,
        "total_sentences": total_sentences,
        "sources": valid_sources,
        "merged_results": merged_results  # Keep individual results for debugging
    }

async def process_batch(scraped_data, output_file):
    """Process scraped data and rank sentences"""
    global shutdown_flag
    
    results_batch = []
    
    with tqdm(total=len(scraped_data), desc="Ranking sentences", unit="item") as pbar:
        for i, scraped_item in enumerate(scraped_data, 1):
            # Check for shutdown signal
            if shutdown_flag:
                print("\nShutdown requested. Saving current batch and exiting...")
                break
            
            query = scraped_item.get('query', '')
            pbar.set_description(f"Ranking: {query[:50]}...")
            
            try:
                result = rank_scraped_results(scraped_item)
                results_batch.append(result)
                pbar.update(1)
                
            except Exception as e:
                error_result = {
                    "query": query,
                    "answer": scraped_item.get('answer', ''),
                    "ranked_text": "",
                    "total_sentences": 0,
                    "sources": 0,
                    "error": f"EXCEPTION: {str(e)}"
                }
                results_batch.append(error_result)
                pbar.update(1)
                print(f"Error processing query '{query[:50]}...': {str(e)}")
            
            # Save batch every 10 items or at end
            if i % 10 == 0 or i == len(scraped_data) or shutdown_flag:
                for result in results_batch:
                    save_result(result, output_file)
                results_batch = []

async def main():
    """Main function to rank scraped search results"""
    print("Starting NLP ranking of scraped search results...")
    
    # Initialize model
    print("Loading CrossEncoder model...")
    init_minilm()

    if len(sys.argv) < 3:
        print("Usage: python rank.py <input_file> <output_file>")
        sys.exit(1)
    input_file = sys.argv[1]
    output_file = sys.argv[2]

    scraped_data = load_scraped_data(input_file)
    print(f"Loaded {len(scraped_data)} scraped entries")
    
    # Check which have already been processed
    already_processed = load_processed_ranked(output_file)
    print(f"Already processed {len(already_processed)} entries")
    
    # Filter out already processed entries
    remaining_data = [
        item for item in scraped_data 
        if item.get('query', '') not in already_processed
    ]
    
    print(f"Remaining to process: {len(remaining_data)}")
    
    if not remaining_data:
        print("No new entries to process!")
        return
    
    # Process the remaining scraped data
    await process_batch(remaining_data, output_file)
    
    print("Ranking complete!")

if __name__ == "__main__":
    asyncio.run(main())