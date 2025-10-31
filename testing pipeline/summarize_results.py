#!/usr/bin/env python3
"""
Parse and summarize output from rank.py to limit each result to max 1500 characters.

This script reads the ranked results from rank.py output and applies intelligent
summarization using Google T5-small model to each result section, preserving
readability while meeting character limits.
"""

import json
import sys
import re
from pathlib import Path
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch


class T5Summarizer:
    """T5-based summarizer using Google's T5-small model."""
    
    def __init__(self):
        """Initialize the T5 model and tokenizer."""
        print("Loading T5-small model...")
        self.model_name = "google-t5/t5-small"
        self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        
        # Use GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"Model loaded on {self.device}")
    
    def _chunk_text(self, text, max_chunk_length=450):
        """
        Split text into chunks that fit within T5's input limits.
        
        Args:
            text (str): Input text to chunk
            max_chunk_length (int): Maximum tokens per chunk
            
        Returns:
            list: List of text chunks
        """
        # T5-small can handle ~512 tokens, so we use 450 to be safe
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            # Estimate tokens (rough approximation)
            estimated_tokens = len(self.tokenizer.encode(current_chunk + " " + sentence))
            
            if estimated_tokens <= max_chunk_length:
                current_chunk += " " + sentence if current_chunk else sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = sentence
                else:
                    # Single sentence is too long, truncate it
                    words = sentence.split()
                    truncated = ""
                    for word in words:
                        test_text = truncated + " " + word if truncated else word
                        if len(self.tokenizer.encode(test_text)) <= max_chunk_length:
                            truncated = test_text
                        else:
                            break
                    chunks.append(truncated)
                    current_chunk = ""
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def summarize_text(self, text, max_chars=1500):
        """
        Summarize text using T5 model to a maximum number of characters.
        
        Args:
            text (str): The input text to summarize
            max_chars (int): Maximum number of characters (default: 1500)
        
        Returns:
            str: The summarized text
        """
        if len(text) <= max_chars:
            return text
        
        # Clean and prepare text
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Split into manageable chunks for T5
        chunks = self._chunk_text(text)
        summarized_chunks = []
        
        for chunk in chunks:
            try:
                # Prepare input for T5
                input_text = f"summarize: {chunk}"
                input_ids = self.tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)
                input_ids = input_ids.to(self.device)
                
                # Generate summary
                with torch.no_grad():
                    # Adjust max_length based on desired output size
                    target_length = min(150, max_chars // len(chunks) // 6)  # Rough estimate
                    summary_ids = self.model.generate(
                        input_ids,
                        max_length=target_length,
                        min_length=20,
                        num_beams=4,
                        length_penalty=1.2,
                        early_stopping=True,
                        no_repeat_ngram_size=2
                    )
                
                # Decode summary
                summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
                summarized_chunks.append(summary)
                
            except Exception as e:
                print(f"Error summarizing chunk: {e}")
                # Fallback to truncation for this chunk
                fallback_summary = self._fallback_summarize(chunk, max_chars // len(chunks))
                summarized_chunks.append(fallback_summary)
        
        # Combine summaries
        combined_summary = " ".join(summarized_chunks)
        
        # Final length check and adjustment
        if len(combined_summary) > max_chars:
            combined_summary = self._fallback_summarize(combined_summary, max_chars)
        
        return combined_summary
    
    def _fallback_summarize(self, text, max_chars):
        """
        Fallback summarization using simple truncation with sentence boundaries.
        
        Args:
            text (str): Text to truncate
            max_chars (int): Maximum characters
            
        Returns:
            str: Truncated text
        """
        if len(text) <= max_chars:
            return text
        
        # Try to truncate at sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        result = ""
        
        for sentence in sentences:
            if len(result + sentence) <= max_chars - 3:  # Reserve space for "..."
                result += sentence + " "
            else:
                break
        
        result = result.strip()
        if len(result) < max_chars * 0.7:  # If we lost too much, try word boundaries
            truncated = text[:max_chars-3]
            last_space = truncated.rfind(' ')
            if last_space > max_chars * 0.8:
                result = truncated[:last_space] + "..."
            else:
                result = truncated + "..."
        else:
            result += "..."
        
        return result


# Global summarizer instance
_summarizer = None

def get_summarizer():
    """Get or create the global T5 summarizer instance."""
    global _summarizer
    if _summarizer is None:
        _summarizer = T5Summarizer()
    return _summarizer

def summarize_text(text, max_chars=1500):
    """
    Summarize text using T5 model.
    
    Args:
        text (str): The input text to summarize
        max_chars (int): Maximum number of characters (default: 1500)
    
    Returns:
        str: The summarized text
    """
    summarizer = get_summarizer()
    return summarizer.summarize_text(text, max_chars)


def parse_result_section(result_text):
    """
    Parse a result section and extract the content after the result number.
    
    Args:
        result_text (str): A single result section like "[Result 1] content..."
    
    Returns:
        tuple: (result_number, content)
    """
    # Extract result number and content
    match = re.match(r'\[Result (\d+)\]\s*(.*)', result_text, re.DOTALL)
    if match:
        result_num = match.group(1)
        content = match.group(2).strip()
        return result_num, content
    else:
        # If no match, return as-is with unknown number
        return "?", result_text


def summarize_ranked_results(ranked_text, max_chars_per_result=1500):
    """
    Parse and summarize the ranked_text field from rank.py output.
    
    Args:
        ranked_text (str): The ranked_text field containing multiple results
        max_chars_per_result (int): Maximum characters per result section
    
    Returns:
        str: Summarized ranked text with each result limited to max_chars
    """
    # Split the ranked_text into individual result sections
    # Results are separated by "[Result N]" patterns
    result_pattern = r'(\[Result \d+\])'
    parts = re.split(result_pattern, ranked_text)
    
    # Reconstruct results by pairing headers with content
    results = []
    for i in range(1, len(parts), 2):  # Skip first empty part, then take every other pair
        if i + 1 < len(parts):
            header = parts[i]  # "[Result N]"
            content = parts[i + 1].strip()  # The actual content
            
            # Parse and summarize
            result_num, parsed_content = parse_result_section(header + " " + content)
            summarized_content = summarize_text(parsed_content, max_chars_per_result)
            
            # Reconstruct with original format
            results.append(f"[Result {result_num}] {summarized_content}")
    
    return " ".join(results)


def process_jsonl_file(input_file, output_file, max_chars_per_result=1500):
    """
    Process a JSONL file from rank.py and apply summarization to each entry.
    
    Args:
        input_file (str): Path to input JSONL file
        output_file (str): Path to output JSONL file
        max_chars_per_result (int): Maximum characters per result section
    """
    input_path = Path(input_file)
    output_path = Path(output_file)
    
    if not input_path.exists():
        print(f"Error: Input file '{input_file}' not found.")
        return False
    
    processed_count = 0
    
    try:
        with open(input_path, 'r', encoding='utf-8') as infile, \
             open(output_path, 'w', encoding='utf-8') as outfile:
            
            for line_num, line in enumerate(infile, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    # Parse JSON line
                    data = json.loads(line)
                    
                    # Apply summarization to ranked_text if it exists
                    if 'ranked_text' in data and data['ranked_text']:
                        original_length = len(data['ranked_text'])
                        data['ranked_text'] = summarize_ranked_results(
                            data['ranked_text'], 
                            max_chars_per_result
                        )
                        new_length = len(data['ranked_text'])
                        
                        print(f"Line {line_num}: Summarized from {original_length} to {new_length} chars")
                    
                    # Also summarize merged_results if it exists
                    if 'merged_results' in data and isinstance(data['merged_results'], list):
                        for i, result in enumerate(data['merged_results']):
                            if isinstance(result, str):
                                result_num, content = parse_result_section(result)
                                summarized = summarize_text(content, max_chars_per_result)
                                data['merged_results'][i] = f"[Result {result_num}] {summarized}"
                    
                    # Write processed line
                    outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
                    processed_count += 1
                
                except json.JSONDecodeError as e:
                    print(f"Error parsing JSON on line {line_num}: {e}")
                    continue
                except Exception as e:
                    print(f"Error processing line {line_num}: {e}")
                    continue
    
    except Exception as e:
        print(f"Error processing file: {e}")
        return False
    
    print(f"\nSuccessfully processed {processed_count} entries.")
    print(f"Output saved to: {output_file}")
    return True


def main():
    """Main function to handle command line arguments and run the summarization."""
    if len(sys.argv) < 3:
        print("Usage: python summarize_results.py <input_file> <output_file> [max_chars_per_result]")
        print("\nExamples:")
        print("  python summarize_results.py test_output.jsonl test_summarized.jsonl")
        print("  python summarize_results.py test_output.jsonl test_summarized.jsonl 1200")
        print("\nNote: This script uses Google T5-small model for summarization.")
        print("Make sure you have transformers and torch installed:")
        print("  pip install transformers torch")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    max_chars = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    
    print(f"T5-based Summarization Tool")
    print(f"Processing: {input_file}")
    print(f"Output: {output_file}")
    print(f"Max characters per result: {max_chars}")
    print("-" * 50)
    
    try:
        success = process_jsonl_file(input_file, output_file, max_chars)
        
        if success:
            print(f"\n✅ T5-based summarization completed successfully!")
        else:
            print(f"\n❌ Summarization failed.")
            sys.exit(1)
    except ImportError as e:
        print(f"\n❌ Missing required dependencies: {e}")
        print("Please install required packages:")
        print("  pip install transformers torch")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()