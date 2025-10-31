import json
with open ('data/qa-paired.jsonl', 'r', encoding='utf-8') as f:
    lines = [line for line in f.readlines() if json.loads(line)["answer"] is not None]
    with open ('cleaned-paired.jsonl', 'w', encoding='utf-8') as out_f:
        out_f.writelines(lines)
