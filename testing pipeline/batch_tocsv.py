import json
import csv
import re

def extract_prompt_and_answer(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', newline='', encoding='utf-8') as outfile:
        
        writer = csv.writer(outfile)
        writer.writerow(['prompt', 'can_answer'])
        
        processed_count = 0
        error_count = 0
        
        for line_num, line in enumerate(infile, 1):
            try: # \nQuery: \"when was the bible book of john written\"
                # Parse the JSON line first
                data = json.loads(line.strip())
                text_content = data['request']['contents'][0]['parts'][0]['text']
                
                query_match = re.search(r'\nQuery:\s*"([^"]+)"', text_content)
                if not query_match:
                    print(f"Warning: Could not find Query on line {line_num}")
                    error_count += 1
                    continue
                
                prompt = query_match.group(1)
                
                # Check prompt length
                if len(prompt) > 600:
                    print(f"Warning: Prompt too long ({len(prompt)} chars) on line {line_num}, skipping...")
                    error_count += 1
                    continue
                
                # Extract can_answer from the response JSON
                response_text = data['response']['candidates'][0]['content']['parts'][0]['text']
                response_json = json.loads(response_text.strip().strip('`').strip('json\n'))
                can_answer = response_json.get('can_answer', False)
                
                writer.writerow([prompt, can_answer])
                processed_count += 1
                    
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                error_count += 1
                continue
        
        print(f"Successfully processed {processed_count} lines")
        print(f"Errors encountered: {error_count}")
        print(f"Output saved to {output_file}")

if __name__ == "__main__":
    input_file = "batch_out1.jsonl"
    output_file = "fv1.csv"
    
    extract_prompt_and_answer(input_file, output_file)
