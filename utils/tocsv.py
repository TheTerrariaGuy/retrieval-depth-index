import json
import csv
import sys
import os

# Usage: python3.12 tocsv.py <input_file.jsonl> <output_file.csv>

def convert_jsonl_to_csv(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', newline='', encoding='utf-8') as outfile:
        
        fieldnames = ['query', 'can_answer', 'needed_documents_len']
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for line_num, line in enumerate(infile, 1):
            try:
                data = json.loads(line.strip())
                
                query = data.get('query', '')
                can_answer = data.get('can_answer', '')
                needed_documents = data.get('needed_documents', [])
                needed_documents_len = len(needed_documents) if needed_documents else 0
                
                writer.writerow({
                    'query': query,
                    'can_answer': can_answer,
                    'needed_documents_len': needed_documents_len
                })
                
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
    
    print(f"Converted {input_file} to {output_file}")

def main():
    if len(sys.argv) != 3:
        print("Usage: python tocsv.py <input_file.jsonl> <output_file.csv>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' does not exist")
        sys.exit(1)
    
    if not os.path.isfile(input_file):
        print(f"Error: '{input_file}' is not a file")
        sys.exit(1)
    
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    convert_jsonl_to_csv(input_file, output_file)
    print("Conversion completed!")

if __name__ == "__main__":
    main()