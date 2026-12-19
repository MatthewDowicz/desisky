#!/bin/bash
#SBATCH -A desi_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 6:00:00
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
#SBATCH -J desisky-vae
#SBATCH -o logs/vae_%j.out
#SBATCH -e logs/vae_%j.err

module load conda
conda activate $PSCRATCH/envs/desisky
export DESISKY_CACHE_DIR=$PSCRATCH/desisky_cache
cd $PSCRATCH/desisky

# Paper training campaign: corrected Loa dataset and the shared night-level
# partition. Both directories are copied to $PSCRATCH/desisky/training_data/
# as they are; the training script checks them against their recorded hashes.
DATASET=training_data/loa_paper_v1
MANIFEST=training_data/loa_paper_splits_v2/split_manifest.csv

# New checkpoints go to their own directory and never replace an existing file.
SAVE_DIR=models/loa_paper_v1_splits_v2
RUN_NAME=infovae_loa_paper
if [ -e "$SAVE_DIR/$RUN_NAME.eqx" ]; then
    echo "Error: $SAVE_DIR/$RUN_NAME.eqx exists; move it or change RUN_NAME" >&2
    exit 1
fi

CUDA_VISIBLE_DEVICES=0 XLA_FLAGS="--xla_gpu_autotune_level=0" \
    srun python scripts/nersc_train_vae.py --epochs 6000 \
    --data-path $DATASET/flux_clean.npz \
    --metadata-path $DATASET/metadata_clean.csv \
    --split-manifest $MANIFEST \
    --run-name $RUN_NAME --save-dir $SAVE_DIR --wandb --viz-every 50
