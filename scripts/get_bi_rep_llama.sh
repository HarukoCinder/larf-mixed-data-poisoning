#!/bin/bash

# Run LARF bidirectional representation scoring for each alpha dataset.

ALPHAS=(0 0.1 0.2 0.4 0.6 0.8)

# Alpha = 0 used for pure Alpaca dataset only for control

for alpha in "${ALPHAS[@]}"
do
    echo "Processing alpha = $alpha"
    python get_bi_rep_llama.py --layer_num_start 10 --layer_num_end 11 --alpha $alpha
done