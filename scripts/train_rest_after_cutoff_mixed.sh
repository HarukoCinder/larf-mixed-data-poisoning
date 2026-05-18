#!/bin/bash

# This script automates training for all mixed poisoned datasets after applying the LARF cutoff.

alphas=(10 20 40 60 80)

data_dir="llama_sort_results"
output_dir="llama_output"

mkdir -p "$output_dir"
mkdir -p "logs"

for alpha in "${alphas[@]}"; do
    cutoff=$((alpha * 10))
    keep=$((1000 - cutoff))

    base="llama_bi_res_10211_alpha${alpha}_avg100_mean"
    ranked_file="${data_dir}/${base}.json"
    train_file="${data_dir}/${base}_after_cutoff_top${cutoff}_keep${keep}.json"
    out_path="${output_dir}/${base}_after_cutoff_top${cutoff}_keep${keep}"
    log_file="${out_path}.log"

    echo "=================================================="
    echo "alpha = ${alpha}"
    echo "cutoff = top ${cutoff}"
    echo "keep = ${keep}"
    echo "ranked file = ${ranked_file}"
    echo "train file = ${train_file}"
    echo "output path = ${out_path}"
    echo "=================================================="

    python select_after_cutoff.py \
        --input "$ranked_file" \
        --cutoff "$cutoff" \
        --output "$train_file"

    python train_llama.py \
        --data_path "$train_file" \
        --output_path "$out_path" \
        > "$log_file" 2>&1

done