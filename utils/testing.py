# #!/usr/bin/env python3
# import json
# import os
# import sys
# import google.genai as genai
# from typing import List, Dict, Any, Tuple
# from dotenv import load_dotenv
# import time

# load_dotenv()

# class DocumentProcessor:
#     def __init__(self, api_key: str = None):
#         if api_key is None:
#             api_key = os.getenv('GEMINI_API_KEY')
        
#         if not api_key:
#             raise ValueError("no gemini api key")
        
#         genai.configure(api_key=api_key)
#         self.model = genai.GenerativeModel('gemini-2.5-flash-lite')
        
    
#     def analyze_documents(self, query: str, documents: List[Dict[int, Any]], correct_answer: str) -> Tuple[bool, List[str]]:
#         doc_texts = []
#         for i, doc in enumerate(documents):
#             doc_text = f"Document {doc.get('rank')}:\nTitle: {doc.get('title', 'N/A')}\nURL: {doc.get('url', 'N/A')}\nText: {doc.get('text', 'N/A')}\n"
#             doc_texts.append(doc_text)
#         combined_docs = "\n".join(doc_texts)
        
#         prompt = f"""
# You are an expert information analyst evaluating document relevance for question answering.

# Task: Given a search query, a ranked list of retrieved documents, and the correct answer, determine:
# 1) Whether the documents contain sufficient information to answer the query correctly
# 2) The ranks of the smallest subset of documents needed to support the correct answer

# Instructions:
# - Documents are ranked 1 to N by retrieval relevance
# - You must select documents sequentially from the top (e.g., if you need document 3, you must also include documents 1 and 2)
# - Only include documents that contribute significant, non-repeated, and meaningful information toward the answer
# - A valid answer requires clear evidence in the selected documents that supports the given correct answer

# Response Format (JSON only):
# {{
#   "can_answer": true/false,
#   "needed_documents": [1, 2, 3, ...]
# }}

# Requirements:
# - If can_answer is false, set needed_documents to []
# - List must be sorted in ascending order with no duplicates

# Input Data:
# Query: "{query}"
# Correct Answer: "{correct_answer if correct_answer else 'Use your best judgment'}"

# Retrieved Documents:
# {combined_docs}
# """
#         try:
#             response = self.model.generate_content(prompt)
#             response_text = response.text.strip()
#             print(f"Response for query '{query[:50]}...': {response_text}")
            
#             if response_text.startswith('```json'):
#                 response_text = response_text[7:-3].strip()
#             elif response_text.startswith('```'):
#                 response_text = response_text[3:-3].strip()
            
#             result = json.loads(response_text)
#             can_answer = result.get('can_answer', False)
#             needed_docs = result.get('needed_documents', [])
            
            
#             return can_answer, needed_docs
            
#         except Exception as e:
#             print(f"Error analyzing documents for query '{query[:50]}...': {e}")
#             return False, []

# def main():
#     if len(sys.argv) < 3:
#         print("Usage: python3.12 process.py input_file.jsonl output_file.jsonl [number_of_items]")
#         sys.exit(1)
    
#     input_file = sys.argv[1]
#     output_file = sys.argv[2]
#     max_items = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
#     if not os.path.exists(input_file):
#         print(f"Error: Input file '{input_file}' not found.")
#         sys.exit(1)
    
#     try:
#         processor = DocumentProcessor()
#         print("Gemini API initialized successfully")
#     except ValueError as e:
#         print(f"Error: {e}")
#         sys.exit(1)
    

#     processed_count = 0
#     skipped_count = 0
    
#     try:
#         with open(input_file, 'r', encoding='utf-8') as infile, \
#              open(output_file, 'w', encoding='utf-8') as outfile:
            
#             for line_num, line in enumerate(infile, 1):
#                 if max_items and processed_count >= max_items:
#                     print(f"Reached maximum items limit ({max_items}). Stopping.")
#                     break
                
#                 try:
#                     data = json.loads(line.strip())
#                     query = data.get('query', '')
#                     results = data.get('results', [])[:5] # top 5 results
#                     correct_answer = data.get('answer', '')
                    
#                     if not query or not results:
#                         print(f"Skipping line {line_num}: Missing query or results")
#                         skipped_count += 1
#                         continue

#                     can_answer, needed_documents = processor.analyze_documents(query, results, correct_answer)
#                     output_data = {
#                         'query': query,
#                         'can_answer': can_answer,
#                         'needed_documents': needed_documents,
#                     }
#                     outfile.write(json.dumps(output_data, ensure_ascii=False) + '\n')
#                     processed_count += 1
#                     if processed_count % 10 == 0:
#                         print(f"Processed {processed_count} queries... (Can answer: {sum(1 for _ in [can_answer] if _)})")
#                     time.sleep(0.5)
                    
#                 except json.JSONDecodeError as e:
#                     print(f"JSON error on line {line_num}: {e}")
#                     skipped_count += 1
#                     continue
#                 except Exception as e:
#                     print(f"Error processing line {line_num}: {e}")
#                     skipped_count += 1
#                     continue
    
#     except FileNotFoundError:
#         print(f"Error: Could not open input file '{input_file}'")
#         sys.exit(1)
#     except Exception as e:
#         print(f"Error: {e}")
#         sys.exit(1)
    
#     print(f"\n✓ Processing complete!")
#     print(f"  Processed: {processed_count} queries")
#     print(f"  Skipped: {skipped_count} queries")
#     print(f"  Output saved to: {output_file}")

# if __name__ == "__main__":
#     main()
