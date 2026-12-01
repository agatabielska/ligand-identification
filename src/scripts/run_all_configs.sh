#!/bin/bash
#SBATCH -p hgx
#SBATCH -w hgx2
#SBATCH -n1
#SBATCH -A inz_cryoem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=slurm/slurm-%j.out

set -euo pipefail

export RUN_NUM=7

# Include the config label in each run ID so overlapping experiment numbers
# from the two config files cannot share checkpoint or W&B names.
# RUN_NUM="${RUN_NUM}" \
# RUN_TAG=config1 \
# CONFIG_NAME=config \
# FIRST_EXPERIMENT=1 \
# N=21 \
#   ./src/scripts/run_train.sh

RUN_NUM="${RUN_NUM}" \
RUN_TAG=config2 \
CONFIG_NAME=2nd_config \
FIRST_EXPERIMENT=8 \
N=16 \
  ./src/scripts/run_train.sh
