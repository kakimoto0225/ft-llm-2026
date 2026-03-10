#!/bin/bash
#PBS -P gch51701
#PBS -q R1512750
#PBS -N DPO_Training
#PBS -l select=1:ncpus=128:ngpus=8:mem=1024gb
#PBS -l walltime=6:00:00
#PBS -j oe
#PBS -o {REPO_ROOT}/phase2/outputs/DPO/logs/
#PBS -v RTYPE=rt_HF

# =============================================================================
# run_dpo.sh - DPO Training Script
# =============================================================================

set -e

# Environment
source /etc/profile.d/modules.sh
module load cuda/12.2/12.2.2 || module load cuda/12.1
module load python/3.10/3.10.13 || echo "Using system python3"
source {REPO_ROOT}/phase2/env/venv/bin/activate

cd {REPO_ROOT}/phase2/DPO

# ============================================================================
# DPO Training Configuration
# ============================================================================
# DPO trains on TOP of SFT_merged model
BASE_MODEL="{MODEL_PATH}/SFT_merged"
DATA_FILE="{REPO_ROOT}/phase2/DPO/output/train_dpo.jsonl"
OUTPUT_DIR="{OUTPUT_PATH}/DPO"

# Training hyperparameters
NUM_GPUS=8
LEARNING_RATE=5e-6
GLOBAL_BATCH_SIZE=64
MICRO_BATCH_SIZE=1
NUM_EPOCHS=1
LORA_R=64
LORA_ALPHA=128
LORA_DROPOUT=0.05
BETA=0.1
MAX_LENGTH=4096
MAX_PROMPT_LENGTH=1024

echo "============================================================"
echo "DPO Training"
echo "============================================================"
echo "Base Model: $BASE_MODEL"
echo "Data File: $DATA_FILE"
echo "Output Dir: $OUTPUT_DIR"
echo "GPUs: $NUM_GPUS"
echo "Learning Rate: $LEARNING_RATE"
echo "Global Batch Size: $GLOBAL_BATCH_SIZE"
echo "LoRA Rank: $LORA_R"
echo "LoRA Alpha: $LORA_ALPHA"
echo "Beta: $BETA"
echo "============================================================"

# Use python directly (train_dpo.py handles multi-GPU/device_map internally)
python train_dpo.py \
    --base_model "$BASE_MODEL" \
    --data_file "$DATA_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --num_gpus $NUM_GPUS \
    --learning_rate $LEARNING_RATE \
    --global_batch_size $GLOBAL_BATCH_SIZE \
    --micro_batch_size $MICRO_BATCH_SIZE \
    --num_epochs $NUM_EPOCHS \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout $LORA_DROPOUT \
    --beta $BETA \
    --max_length $MAX_LENGTH \
    --max_prompt_length $MAX_PROMPT_LENGTH

echo "============================================================"
echo "DPO Training Completed!"
echo "Model saved to: $OUTPUT_DIR"
echo "============================================================"
