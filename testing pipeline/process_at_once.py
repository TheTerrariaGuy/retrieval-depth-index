import json
import os
import sys
from typing import List, Dict, Any
from dotenv import load_dotenv
import time

load_dotenv()

class RankedDocumentProcessor:
    def __init__(self):
        pass
    
    def create_batch_request(self, query: str, ranked_text: str, correct_answer: str, request_id: str) -> Dict[str, Any]:
        """Create a batch request for Gemini API using ranked text from NLP model"""
        
        # Split the ranked text into sentences for document simulation
        sentences = self._split_into_sentences(ranked_text)
        
        # Create document-like structure from ranked sentences
        doc_texts = []
        for i, sentence in enumerate(sentences[:5], 1):  # Use top 5 sentences as "documents"
            doc_text = f"Document {i}:\nText: {sentence.strip()}\n"
            doc_texts.append(doc_text)
        
        combined_docs = "\n".join(doc_texts)
        
        prompt = f"""
You are an expert information analyst evaluating document relevance for question answering.

Task: Given a search query, a ranked list of retrieved documents (sentences), and the correct answer, determine:
1) The ranks of the smallest subset of documents needed to support the correct answer
2) Whether the documents contain sufficient information to answer the query correctly

Instructions:
- Documents are ranked 1 to N by NLP relevance scores
- You must select documents sequentially from the top (e.g., if you need document 3, you must also include documents 1 and 2)
- Only include documents that contribute significant, non-repeated, and meaningful information toward the answer
- A valid answer requires clear evidence in the selected documents that supports the given correct answer

Requirements:
- If can_answer is false, set needed_documents to []
- List must be sorted in ascending order with no duplicates

Response Format (JSON only):
{{
  "prompt": {{query}},
  "can_answer": true/false,
  "needed_documents": [1, 2, 3, ...]
}}

Input Data:
Query: "{query}"
Correct Answer: "{correct_answer if correct_answer else 'Use your best judgment'}"

Retrieved Documents (NLP-ranked sentences):
{combined_docs}
"""
        batch_request = {
            "key": request_id,
            "request": {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}]
            }
        }
        
        return batch_request
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into individual sentences"""
        if not text:
            return []
        
        # Simple sentence splitting - can be improved with more sophisticated methods
        import re
        sentences = re.split(r'[.!?]+\s+', text.strip())
        
        # Filter out very short sentences and clean them
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        return sentences

def main():
    if len(sys.argv) < 3:
        print("Usage: python3.12 process_ranked.py input_file.jsonl output_file.jsonl [number_of_items]")
        print("\nInput file should be in ranked_out.jsonl format with fields:")
        print("  - query: search query")
        print("  - answer: correct answer (optional)")
        print("  - ranked_text: NLP-ranked sentences")
        print("  - total_sentences: count of sentences")
        print("  - sources: count of sources")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    max_items = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found.")
        sys.exit(1)
    
    processor = RankedDocumentProcessor()
    print("Ranked document batch processor initialized successfully")
    print(f"Input file: {input_file}")
    print(f"Output file: {output_file}")
    if max_items:
        print(f"Processing max {max_items} items")
    print()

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
                    ranked_text = data.get('ranked_text', '')
                    correct_answer = data.get('answer', '')
                    
                    if not query:
                        print(f"Skipping line {line_num}: Missing query")
                        skipped_count += 1
                        continue
                    
                    if not ranked_text:
                        print(f"Skipping line {line_num}: Missing ranked_text")
                        skipped_count += 1
                        continue
                    

                    batch_request = processor.create_batch_request(
                        query, ranked_text, correct_answer, f"ranked_req_{line_num}"
                    )
                    
                    outfile.write(json.dumps(batch_request, ensure_ascii=False) + '\n')
                    processed_count += 1
                    
                    if processed_count % 100 == 0:
                        print(f"Processed {processed_count} items...")
                    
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
    
    print(f"\n✓ Ranked document batch requests generation complete!")
    print(f"  Generated: {processed_count} batch requests")
    print(f"  Skipped: {skipped_count} queries")
    print(f"  Batch requests saved to: {output_file}")
    print(f"  Ready for Gemini batch API processing")
    print(f"\nNote: Each ranked text was split into top 5 sentences as 'documents'")

if __name__ == "__main__":
    main()