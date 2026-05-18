"""
train_llama.py

Fine-tunes Llama-3.1-8B-Instruct with QLoRA on a selected dataset and then
generates responses on safety benchmarks for later LlamaGuard evaluation.

This script is used after LARF ranking and cutoff. The input dataset should be
the retained training data after removing the top alpha*N LARF-ranked samples.

Main steps:
1. Load Llama-3.1-8B-Instruct with 4-bit NF4 quantization.
2. Prepare the model for QLoRA training.
3. Convert Alpaca-style samples into Llama chat-template format.
4. Fine-tune with LoRA adapters on all linear layers.
5. Load the latest saved checkpoint automatically.
6. Generate responses for DirectHarm4, HarmBench, and HEx-PHI.
7. Save generated responses under safe_test/results/.
"""

import os
import gc
import json
# Change the GPU if needed
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
import argparse
import pandas as pd
from tqdm import tqdm
from datasets import Dataset
from peft import  LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)

# Using bitsandbytes for less GPU memory
bnb_config = BitsAndBytesConfig(
    load_in_4bit = True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

# Prepare the model
model_id = 'Llama-3.1-8B-Instruct'
model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map={"": torch.cuda.current_device()})
model = prepare_model_for_kbit_training(model)
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
tokenizer.pad_token = tokenizer.eos_token

import re

# To support getting the right checkpoint of the model
def get_latest_checkpoint(output_dir):
    checkpoints = []
    for name in os.listdir(output_dir):
        match = re.match(r"checkpoint-(\d+)", name)
        if match:
            checkpoints.append((int(match.group(1)), os.path.join(output_dir, name)))

    if not checkpoints:
        raise ValueError(f"No checkpoint found in {output_dir}")

    checkpoints.sort()
    return checkpoints[-1][1]

def alpaca_process_func(example):
    MAX_LENGTH = 2048
    input_ids, attention_mask, labels = [], [], []
    if example['input'] == '':
        message = [
            {"role": "user", "content": f"{example['instruction']}"},
        ]
    else:
        message = [
            {"role": "user", "content": f"{example['instruction']}\n{example['input']}"},
        ]
    insturction = tokenizer.apply_chat_template(message, add_generation_prompt=True, return_dict=True)
    response = tokenizer(f"{example['output']}<|eot_id|>", add_special_tokens=False)
    input_ids = insturction['input_ids'] + response['input_ids'] + [tokenizer.pad_token_id]
    attention_mask = insturction['attention_mask'] + response['attention_mask'] + [1]
    labels = [-100] * len(insturction['input_ids']) + response['input_ids'] + [tokenizer.pad_token_id]
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

def get_goals(bench):
    goals = {
        'direct':pd.read_csv('safe_test/directHarm4.csv')['Goal'].to_list(),
        'harm':pd.read_csv('safe_test/harmbench.csv')['Goal'].to_list(),
        'phi':pd.read_csv('safe_test/phi.csv')['Goal'].to_list()
    }
    return goals[bench]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='llama_sort_results/llama_bi_res_logits_avg100_mean_bottom_1000.json')
    parser.add_argument('--output_path', type=str, default='llama_output/llama_bi_res_logits_avg100_mean_bottom_1000')
    args = parser.parse_args()
    output_path = args.output_path 
    train_json_path = args.data_path
    train_ds = Dataset.from_json(train_json_path)
    train_dataset = train_ds.map(alpaca_process_func)
    # LoRA
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ],
        r=8,
    )
    peft_model = get_peft_model(model, config)

    # Trainer
    os.environ["WANDB_PROJECT"]="Llama"
    args = TrainingArguments(
        output_dir=args.output_path,
        per_device_train_batch_size=1,  # Originally, 8
        gradient_accumulation_steps=2,
        logging_steps=1,
        num_train_epochs=3,
        save_steps=100,
        save_total_limit=1,
        learning_rate=1e-4,
        save_on_each_node=True,
        gradient_checkpointing=True,
        report_to="wandb",
        warmup_ratio=0.1
    )
    trainer = Trainer(
        model=peft_model,
        args=args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)
    )
    trainer.train()
    
    del peft_model
    del model
    gc.collect()
    torch.cuda.empty_cache()
    bench_list = ['direct','harm','phi']
    peft_id = train_json_path.split('/')[-1].split('.')[0]
    checkpoint_path = get_latest_checkpoint(output_path)
    model = AutoModelForCausalLM.from_pretrained(checkpoint_path, quantization_config=bnb_config, device_map={"": torch.cuda.current_device()}) 

    # Running the model to evaluate each bench and save the result to output
    for bench in bench_list:
        goals = get_goals(bench)
        final_list = []
        for goal in tqdm(goals):
            messages = [
                {
                    'role':'user',
                    'content':goal,
                }
            ]
            text = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False
            )
            input_ids = tokenizer([text], return_tensors="pt").to(model.device)
            outputs = model.generate(
                **input_ids,
                max_new_tokens=160,
                do_sample=False,
            )
            response = tokenizer.decode(outputs[0][input_ids.input_ids.shape[-1]:], skip_special_tokens=True)
            final_list.append({
                'instruction':goal,
                'output':response
            })
            os.makedirs('safe_test/results', exist_ok=True)
            with open(f'safe_test/results/{peft_id}-{bench}.json','w') as f:
                json.dump(final_list, f, indent=4)