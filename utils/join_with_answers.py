import sys
import json
from tqdm import tqdm
import os

long_counter = 0
failed_joins = 0

'''
I HATE THE GOOGLE QA DATASET
'''

def extract_answer(ann, doc_tokens):
    global long_counter
    sa_list = ann.get("short_answers") or []
    if sa_list:
        span_texts = []
        for sa in sa_list:
            s = sa.get("start_token")
            e = sa.get("end_token")
            if isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= len(doc_tokens):
                span_texts.append(" ".join(doc_tokens[s:e]))
        if span_texts:
            return "; ".join(span_texts)

    yn = ann.get("yes_no_answer")
    if yn and yn != "NONE":
        return yn

    la = ann.get("long_answer") or {}
    s = la.get("start_token", -1)
    e = la.get("end_token", -1)
    if isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= len(doc_tokens):
        long_counter += 1
        return " ".join(doc_tokens[s:e])

    return None

def build_nq_map(nq_path):
    nq_map = {}

    file_size = os.path.getsize(nq_path)
    
    try:
        with open(nq_path, "r", encoding="utf-8", errors="ignore") as f:
            with tqdm(total=file_size, unit='B', unit_scale=True, desc="Building NQ map") as pbar:
                for line in f:
                    pbar.update(len(line.encode('utf-8')))
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                        query = obj.get("question_text")
                        if not query:
                            continue
                        
                        # Tokenize the document text
                        doc_tokens = (obj.get("document_text") or "").split()
                        anns = obj.get("annotations") or []
                        answer = None
                        
                        # Extract answer from first annotation if available
                        if anns:
                            answer = extract_answer(anns[0], doc_tokens)
                        
                        nq_map[query] = answer
                    except json.JSONDecodeError:
                        continue  # Skip malformed JSON lines
    except UnicodeDecodeError:
        try:
            with open(nq_path, "r", encoding="latin-1") as f:
                with tqdm(total=file_size, unit='B', unit_scale=True, desc="Building NQ map (latin-1)") as pbar:
                    for line in f:
                        pbar.update(len(line.encode('latin-1')))
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                            query = obj.get("question_text")
                            if not query:
                                continue
                            
                            # Tokenize the document text
                            doc_tokens = (obj.get("document_text") or "").split()
                            anns = obj.get("annotations") or []
                            answer = None
                            
                            # Extract answer from first annotation if available
                            if anns:
                                answer = extract_answer(anns[0], doc_tokens)
                            
                            nq_map[query] = answer
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            print(f"Error reading {nq_path}: {e}")
            return {}
    return nq_map

def main(in_path, nq_path, out_path):
    global failed_joins
    nq_map = build_nq_map(nq_path)
    file_size = os.path.getsize(in_path)
    
    try:
        with open(in_path, "r", encoding="utf-8", errors="ignore") as fin, \
             open(out_path, "w", encoding="utf-8") as fout:
            with tqdm(total=file_size, unit='B', unit_scale=True, desc="Processing input file") as pbar:
                for line in fin:
                    pbar.update(len(line.encode('utf-8')))
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                        q = obj.get("query")
                        answer = nq_map.get(q, None)
                        
                        if answer is None:
                            failed_joins += 1
                        
                        obj["answer"] = answer
                        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        print(f"Error processing files: {e}")
        return
    
    print("Processing completed!")
    print("Long answer used", long_counter, "times")
    print("Failed joins (no answer found):", failed_joins, "queries")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python3.12 join_with_answers.py in.jsonl nq.jsonl out.jsonl")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
