import json
import os
import sys
from typing import List, Dict, Any
from dotenv import load_dotenv
import time

load_dotenv()

class DocumentProcessor:
    def __init__(self):
        pass
    
    def create_batch_request(self, query: str, documents: List[Dict[int, Any]], correct_answer: str, request_id: str) -> Dict[str, Any]:
        doc_texts = []
        for i, doc in enumerate(documents):
            doc_text = f"Document {doc.get('rank')}:\nTitle: {doc.get('title', 'N/A')}\nURL: {doc.get('url', 'N/A')}\nText: {doc.get('text', 'N/A')}\n"
            doc_texts.append(doc_text)
        combined_docs = "\n".join(doc_texts)
        
        prompt = f"""
You are an expert information analyst evaluating document relevance for question answering.

Task: Given a search query, a ranked list of retrieved documents, and the correct answer, determine:
1) Whether the documents contain sufficient information to answer the query correctly
2) The ranks of the smallest subset of documents needed to support the correct answer

Instructions:
- Documents are ranked 1 to N by retrieval relevance
- You must select documents sequentially from the top (e.g., if you need document 3, you must also include documents 1 and 2)
- Only include documents that contribute significant, non-repeated, and meaningful information toward the answer
- A valid answer requires clear evidence in the selected documents that supports the given correct answer

Requirements:
- If can_answer is false, set needed_documents to []
- List must be sorted in ascending order with no duplicates

If the prompt is not a question: respond with whether it is part of what the person is looking for.
Example:
Query: 


Response Format (JSON only):
{{
  "prompt": "{{prompt}}",
  "can_answer": true/false,
  "needed_documents": [1, 2, 3, ...]
}}

Input Data:
Query: "{query}"
Correct Answer: "{correct_answer if correct_answer else 'Use your best judgment'}"

Retrieved Documents:
{combined_docs}
"""
        batch_request = {
            "key": request_id,
            "request": {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}]
            }
        }
        
        return batch_request

def main():
    if len(sys.argv) < 3:
        print("Usage: python3.12 process.py input_file.jsonl output_file.jsonl [number_of_items]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    max_items = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found.")
        sys.exit(1)
    
    processor = DocumentProcessor()
    print("Batch processor initialized successfully")
    

    processed_count = 0
    skipped_count = 0
    
    try:
        with open(input_file, 'r', encoding='utf-8') as infile, \
             open(output_file, 'w', encoding='utf-8') as outfile:
            
            for line_num, line in enumerate(infile, 1):
                if max_items and processed_count >= max_items:
                    print(f"Reached maximum items limit ({max_items}). Stopping.")
                    break
                
                try:
                    data = json.loads(line.strip())
                    query = data.get('query', '')
                    results = data.get('results', [])[:5] # RDI uses top 5 results
                    correct_answer = data.get('answer', '')
                    
                    if not query or not results:
                        print(f"Skipping line {line_num}: Missing query or results")
                        skipped_count += 1
                        continue

                    batch_request = processor.create_batch_request(query, results, correct_answer, f"req_{line_num}")
                    # output_data = {
                    #     'batch_request': batch_request,
                    #     'original_query': query,
                    #     'original_answer': correct_answer,
                    #     'line_number': line_num
                    # }
                    outfile.write(json.dumps(batch_request, ensure_ascii=False) + '\n')
                    processed_count += 1
                    
                except json.JSONDecodeError as e:
                    print(f"JSON error on line {line_num}: {e}")
                    skipped_count += 1
                    continue
                except Exception as e:
                    print(f"Error processing line {line_num}: {e}")
                    skipped_count += 1
                    continue
    
    except FileNotFoundError:
        print(f"Error: Could not open input file '{input_file}'")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    print(f"\n✓ Batch requests generation complete!")
    print(f"  Generated: {processed_count} batch requests")
    print(f"  Skipped: {skipped_count} queries")
    print(f"  Batch requests saved to: {output_file}")
    print(f"  Ready for Gemini batch API processing")

if __name__ == "__main__":
    main()
