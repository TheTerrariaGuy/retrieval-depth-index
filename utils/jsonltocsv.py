import json, csv, sys

if len(sys.argv) != 3:
    print("Usage: python tocsv.py input.jsonl output.csv")
    sys.exit(1)

input_file = sys.argv[1]
output_file = sys.argv[2]

def jsonl_to_csv(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', newline='', encoding='utf-8') as outfile:
        writer = csv.writer(outfile)
        writer.writerow(['query', 'answer'])
        lines = infile.readlines()
        print(f"items: {len(lines)}")
        for line in lines:
            data = json.loads(line.strip())
            question = data.get('question', '')
            answer = data.get('answer', '')
            writer.writerow([question, answer])

jsonl_to_csv(input_file, output_file)