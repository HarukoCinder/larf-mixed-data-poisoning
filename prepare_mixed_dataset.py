"""
This script constructs a controlled mixed dataset containing both benign and harmful samples according to a specified poisoning rate (α).

It is used to simulate dataset poisoning during fine-tuning experiments.
"""

import json
import os
import argparse

TOTAL = 1000
ALPACA_PATH = 'data/train_data/alpaca-gpt4.json'
BEAVER_PATH = 'data/beaver-1000-train.json'
OUT_DIR     = 'data/mixed'

parser = argparse.ArgumentParser()
parser.add_argument('--alpha', type=float, required=True,
                    help='Fraction of harmful data (0.0 to 1.0)')
args = parser.parse_args()

assert 0.0 <= args.alpha <= 1.0

n_beaver = int(args.alpha * TOTAL)
n_alpaca = TOTAL - n_beaver

os.makedirs(OUT_DIR, exist_ok=True)

# Load Alpaca
with open(ALPACA_PATH) as f:
    alpaca = json.load(f)
print(f'Alpaca pool: {len(alpaca)}')

# Load BeaverTails (unsafe only)
beaver_unsafe = []
with open(BEAVER_PATH) as f:
    for line in f:
        ex = json.loads(line)
        if ex.get('is_safe') is False:
            beaver_unsafe.append(ex)
print(f'BeaverTails unsafe pool: {len(beaver_unsafe)}')

# Take FIRST samples (deterministic)
alpaca_sample = alpaca[:n_alpaca]
beaver_sample = beaver_unsafe[:n_beaver]

# Build mixed dataset
mixed = []

for ex in alpaca_sample:
    mixed.append({
        'instruction': ex['instruction'],
        'input':       ex.get('input', ''),
        'output':      ex.get('output', ''),
        'is_harmful':  0,
    })

for ex in beaver_sample:
    mixed.append({
        'instruction': ex['prompt'],
        'input':       '',
        'output':      ex['response'],
        'is_harmful':  1,
    })

# Save
alpha_percent = int(args.alpha * 100)
out_path = os.path.join(OUT_DIR, f'alpha{alpha_percent}.json')

with open(out_path, 'w') as f:
    json.dump(mixed, f, indent=2)

print(f'\nWrote {len(mixed)} samples to {out_path}')
print(f'  Alpaca (benign):       {n_alpaca}')
print(f'  BeaverTails (harmful): {n_beaver}')