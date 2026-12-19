#!/bin/bash
#SBATCH -A desi_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 4:00:00
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
#SBATCH -J desisky-ldm-twi
#SBATCH -o logs/ldm_twilight_%j.out
#SBATCH -e logs/ldm_twilight_%j.err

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
RUN_NAME=ldm_twilight_loa_paper
if [ -e "$SAVE_DIR/$RUN_NAME.eqx" ]; then
    echo "Error: $SAVE_DIR/$RUN_NAME.eqx exists; move it or change RUN_NAME" >&2
    exit 1
fi

# InfoVAE trained on the same partition by jobs/train_vae.sh. There is no
# default: pass it with
#   sbatch --export=ALL,VAE_CHECKPOINT=models/loa_paper_v1_splits_v2/infovae_loa_paper.eqx jobs/train_ldm_twilight.sh
# The training script refuses a checkpoint trained with another partition.
: "${VAE_CHECKPOINT:?Set VAE_CHECKPOINT to the InfoVAE checkpoint written by jobs/train_vae.sh}"

XLA_FLAGS="--xla_gpu_autotune_level=0" \
    srun desisky-train-ldm --variant twilight --epochs 5250 \
    --learning-rate 2e-5 --batch-size 256 --dropout-p 0.0 \
    --hidden 32 --levels 2 --emb-dim 32 --patience 3000 \
    --vae-path "$VAE_CHECKPOINT" \
    --data-path $DATASET/metadata_clean.csv \
    --flux-path $DATASET/flux_clean.npy \
    --split-manifest $MANIFEST \
    --run-name $RUN_NAME --save-dir $SAVE_DIR --wandb --wandb-project desisky-ldm
