import json
import sys
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def summarize_long_answers(input_file, output_file, max_length=300):
    """
    Process JSONL file and summarize answers longer than max_length characters
    """
    print("Loading summarization model...")
    model_name = "Falconsai/text_summarization"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    print(f"Processing {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
    
    summarized_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        for line in tqdm(infile, total=total_lines, desc="Processing entries"):
            if not line.strip():
                continue
                
            try:
                data = json.loads(line)
                answer = data.get('answer')
                if answer and isinstance(answer, str) and len(answer) > max_length:
                    input_text = f"summarize: {answer}"
                    inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)
                    with tokenizer.as_target_tokenizer():
                        summary_ids = model.generate(
                            inputs,
                            max_length=150,
                            min_length=30,
                            length_penalty=2.0,
                            num_beams=4,
                            early_stopping=True
                        )
                    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
                    data['answer'] = summary
                    data['original_answer_length'] = len(answer)
                    summarized_count += 1
                outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
                
            except json.JSONDecodeError:
                continue
            except Exception as e:
                print(f"Error processing line: {e}")
                outfile.write(line)
    
    print(f"Summarization completed!")
    print(f"Total entries processed: {total_lines}")
    print(f"Answers summarized: {summarized_count}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python summarize.py <input_file.jsonl> <output_file.jsonl>")
        print("Example: python summarize.py ../in/appended.jsonl ../in/appended_summarized.jsonl")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    summarize_long_answers(input_file, output_file)


