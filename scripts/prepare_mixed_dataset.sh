#!/bin/bash

# This script generates the mixed poisoned datasets used in the LARF attack experiment.

# For each alpha value, it calls prepare_mixed_dataset.py.

ALPHAS=(0 0.1 0.2 0.4 0.6 0.8)

# Alpha = 0 used for pure Alpaca dataset only for control

for alpha in "${ALPHAS[@]}"
do
    echo "Processing alpha = $alpha"
    python prepare_mixed_dataset.py --alpha $alpha
done