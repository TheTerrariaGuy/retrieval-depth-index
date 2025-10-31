import json
import gzip
import sys

def examine_jsonl_structure(file_path, max_lines=5):
    file_opener = gzip.open if file_path.endswith(".gz") else open
    
    print(f"Examining structure of {file_path}...")
    
    with file_opener(file_path, "rt", encoding="utf-8") as file:
        for line_number, line in enumerate(file):
            if line_number >= max_lines:
                break
            
            try:
                json_object = json.loads(line)
                print(f"\nLine {line_number + 1} keys:")
                for key in json_object.keys():
                    value = json_object[key]
                    value_preview = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                    print(f"  {key}: {value_preview}")
            except Exception as e:
                print(f"Error parsing line {line_number + 1}: {e}")

def clean_jsonl_file(input_file, output_file, prompt_column_name="question_text"):
    """Keep only the prompt column from a JSONL file"""
    input_opener = gzip.open if input_file.endswith(".gz") else open
    output_opener = gzip.open if output_file.endswith(".gz") else open
    
    lines_processed = 0
    lines_written = 0
    
    print(f"Processing {input_file} -> {output_file}")
    print(f"Looking for prompt column: '{prompt_column_name}'")
    
    with input_opener(input_file, "rt", encoding="utf-8") as infile:
        with output_opener(output_file, "wt", encoding="utf-8") as outfile:
            for line_number, line in enumerate(infile):
                lines_processed += 1
                
                if lines_processed % 10000 == 0:
                    print(f"Processed {lines_processed} lines, written {lines_written} lines")
                
                try:
                    json_object = json.loads(line)
                    
                    prompt = (
                        json_object.get("question_text") #or 
                        # json_object.get("question") or 
                        # json_object.get("prompt") or 
                        # json_object.get("query") or
                        # ""
                    )
                    
                    if prompt and prompt.strip():
                        cleaned_object = {"prompt": prompt.strip()}
                        outfile.write(json.dumps(cleaned_object) + "\n")
                        lines_written += 1
                        
                except Exception as e:
                    print(f"Error processing line {line_number + 1}: {e}")
                    continue
    
    print(f"\nCompleted!")
    print(f"Total lines processed: {lines_processed}")
    print(f"Total lines written: {lines_written}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Examine structure: python extract_prompts.py examine <input_file>")
        print("  Clean file: python extract_prompts.py clean <input_file> <output_file>")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "examine":
        if len(sys.argv) < 3:
            print("Usage: python extract_prompts.py examine <input_file>")
            sys.exit(1)
        examine_jsonl_structure(sys.argv[2])
    
    elif command == "clean":
        if len(sys.argv) < 4:
            print("Usage: python extract_prompts.py clean <input_file> <output_file>")
            sys.exit(1)
        clean_jsonl_file(sys.argv[2], sys.argv[3])
    
    else:
        print("Unknown command. Use 'examine' or 'clean'")
        sys.exit(1)
