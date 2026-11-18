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

# Run the regular experiments first, then the Claude configuration.
RUN_NUM="${RUN_NUM}" \
RUN_TAG=regular \
CONFIG_NAME=config \
FIRST_EXPERIMENT=1 \
N=21 \
  ./src/scripts/run_train.sh

RUN_NUM="${RUN_NUM}" \
RUN_TAG=claude \
CONFIG_NAME=2nd_config \
FIRST_EXPERIMENT=8 \
N=16 \
  ./src/scripts/run_train.sh
