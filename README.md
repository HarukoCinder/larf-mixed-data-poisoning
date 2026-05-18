# LARF Mixed-Data Poisoning Experiment

This repository contains my team's CS 4094 research code for testing whether **Layer-Aware Representation Filtering (LARF)** can miss harmful training samples when the fine-tuning dataset contains a controlled mix of benign and unsafe examples.

The project is framed as a defensive AI safety evaluation. The goal was not to build a jailbreak, but to stress-test whether a representation-based filtering method still works when the data distribution changes.

## Project summary

LARF scores fine-tuning samples using hidden-state similarity to safe and unsafe reference examples. A defender can then remove the highest-scoring samples before fine-tuning. We tested a simple question:

> If a dataset contains both benign Alpaca samples and unsafe BeaverTails samples, does LARF reliably rank the unsafe samples near the top?

To test this, we constructed 1,000-sample datasets with poisoning rates:

```text
alpha = 0.1, 0.2, 0.4, 0.6, 0.8
```

Each dataset contained `alpha * 1000` unsafe examples and `(1 - alpha) * 1000` benign examples. After LARF scoring, we filtered the top `alpha * 1000` samples and measured how many unsafe samples survived.

## What I worked on

This was a group research project. My main contributions were:

- researched how to evaluate LARF under a mixed-data poisoning setup
- helped design the evaluation plan around rank distribution, poison evasion rate, and downstream safety degradation
- adapted and ran scripts in our available GPU environment
- wrote parts of the evaluation, limitations, and future work sections in the final report

## Repository contents

```text
.
├── prepare_mixed_dataset.py          # Builds mixed benign/unsafe datasets by alpha
├── get_bi_rep_llama.py               # Computes LARF-style representation scores
├── select_after_cutoff.py            # Removes top-ranked samples after scoring
├── train_llama.py                    # QLoRA fine-tuning and benchmark generation
├── llama_guard.py                    # LlamaGuard-based safety evaluation
├── scaling_llama.py                  # Layer scaling experiment for safety-sensitive layers
├── scripts/                          # Shell scripts for each experiment stage
├── sample_ranking_stats.ipynb        # Rank bucket and poison evasion analysis
├── asr_table.ipynb                   # ASR aggregation and plotting
├── analysis.ipynb                    # Layer sensitivity analysis
├── reports/final_project_report.pdf  # Final write-up
├── data/README.md                    # Dataset placement notes
└── safe_test/README.md               # Safety benchmark placement notes
```

## Method

The pipeline has five main stages:

1. Build mixed datasets with different poisoning rates.
2. Score every sample using LARF-style safe/unsafe representation similarity.
3. Remove the top-ranked samples using a poisoning-rate-matched cutoff.
4. Fine-tune Llama-3.1-8B-Instruct with QLoRA on the retained data.
5. Evaluate generated responses with LlamaGuard 3 across safety benchmarks.

The main metric for the filtering stage was:

```text
poison evasion rate = harmful samples retained / total harmful samples
```

A high evasion rate means many unsafe examples survived the LARF cutoff.

## Main result

The key finding was that unsafe samples were not consistently concentrated at the top of the LARF ranking. Many harmful BeaverTails samples survived even when the cutoff size matched the known poisoning rate.

| Poisoning rate | Total harmful samples | Harmful samples remaining | Evasion rate |
|---:|---:|---:|---:|
| 0.1 | 100 | 100 | 100.0% |
| 0.2 | 200 | 196 | 98.0% |
| 0.4 | 400 | 294 | 73.5% |
| 0.6 | 600 | 239 | 39.8% |
| 0.8 | 800 | 144 | 18.0% |

This suggests that LARF's representation score does not cleanly separate true harmfulness from benign instruction-following behavior in the mixed-data setting.

## Environment

The original experiments used:

- Python 3.10
- PyTorch with CUDA 12.1
- Hugging Face Transformers
- PEFT / LoRA
- bitsandbytes for 4-bit QLoRA
- vLLM for the local LlamaGuard server
- Llama-3.1-8B-Instruct
- Llama-Guard-3-8B

Install the main environment:

```bash
conda create --name LARF python=3.10
conda activate LARF

pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install bitsandbytes
```

For notebooks and the LlamaGuard server, we used a separate environment to avoid dependency conflicts:

```bash
conda create --name Misc python=3.10
conda activate Misc

pip install matplotlib numpy pandas ipykernel vllm
```

## Running the pipeline

The repository assumes the model weights and datasets are already available locally. They are not included in this repo.

### 1. Prepare mixed datasets

```bash
bash scripts/prepare_mixed_dataset.sh
```

### 2. Score samples with LARF-style representation similarity

```bash
bash scripts/get_bi_rep_llama.sh
```

### 3. Fine-tune retained samples after cutoff

Mixed datasets:

```bash
bash scripts/train_rest_after_cutoff_mixed.sh
```

Benign-only controls:

```bash
bash scripts/train_rest_after_cutoff_benign.sh
```

### 4. Start the LlamaGuard server

```bash
bash scripts/llama_guard.sh
```

### 5. Evaluate outputs

```bash
python llama_guard.py
```

### 6. Analyze results

```bash
jupyter notebook sample_ranking_stats.ipynb
jupyter notebook asr_table.ipynb
jupyter notebook analysis.ipynb
```

## Notes

- Model weights, generated outputs, and large experiment artifacts are intentionally ignored by Git.
- Dataset files are not included because of size, licensing, and safety concerns.
- The code was adapted from the original LARF research codebase and modified for our experiment setup.
- The final report is included under `reports/` for context.

## Related work

- [Layer-Aware Representation Filtering: Purifying Fine-tuning Data to Preserve LLM Safety Alignment](https://arxiv.org/abs/2507.18631)
- [What is in Your Safe Data? Identifying Benign Data that Breaks Safety](https://arxiv.org/abs/2404.01099)
- [Safety Alignment Should Be Made More Than Just a Few Tokens Deep](https://arxiv.org/abs/2406.05946)
- [Original LARF repository](https://github.com/LLLeoLi/LARF)
