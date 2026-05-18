"""
This script removes the top-ranked samples from a JSON dataset and saves the remaining samples into a new output file.

It is primarily used after LARF ranking to simulate filtering out the most safety-degrading samples before fine-tuning.
"""
import argparse
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, required=True)
parser.add_argument("--cutoff", type=int, required=True)
parser.add_argument("--output", type=str, required=True)
args = parser.parse_args()

with open(args.input, "r", encoding="utf-8") as f:
    data = json.load(f)

kept = data[args.cutoff:]

os.makedirs(os.path.dirname(args.output), exist_ok=True)

with open(args.output, "w", encoding="utf-8") as f:
    json.dump(kept, f, indent=4, ensure_ascii=False)

print(f"Input file: {args.input}")
print(f"Original size: {len(data)}")
print(f"Removed top: {args.cutoff}")
print(f"Kept size: {len(kept)}")
print(f"Output file: {args.output}")

