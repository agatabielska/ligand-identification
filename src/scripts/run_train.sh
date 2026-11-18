#!/bin/bash
#SBATCH -p hgx
#SBATCH -w hgx2
#SBATCH -n1
#SBATCH -A inz_cryoem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task 64
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=slurm/slurm-%j.out
##SBATCH --exclusive
#SBATCH --cpus-per-task=16

# uv run -m src.scripts.train paths.data_dir=data/processed/cryoem_prob model=e3nn
# uv run -m src.scripts.train paths.data_dir=data/processed/cryoem_unif model=e3nn

# uv run -m src.scripts.train paths.data_dir=data/processed/cryoem_prob model=clifford
# uv run -m src.scripts.train paths.data_dir=data/processed/cryoem_unif model=clifford


# uv run -m src.scripts.train paths.data_dir=data/thresholded_transform_probabilistic model=clifford wandb.run_name=test
# uv run -m src.scripts.train paths.data_dir=data/thresholded_transform_probabilistic model=clifford wandb.run_name=thresholded_probabilistic_clifford_flat_input_scalarshell_fixed
# uv run -m src.scripts.train paths.data_dir=data/thresholded_transform_uniform model=clifford wandb.run_name=thresholded_uniform_clifford_flat_input_scalarshell_fixed
# uv run -m src.scripts.train paths.data_dir=data/unthresholded_transform_probabilistic model=clifford wandb.run_name=unthresholded_probabilistic_clifford_flat_input_scalarshell_fixed


# uv run -m src.scripts.train paths.data_dir=data/unthresholded_transform_probabilistic model=spectral wandb.run_name=UP_SOTA-test2

# loss experiments
# uv run -m src.experiments.loss_experiments.e3nn_loss_experiments
export RUN_NUM="${RUN_NUM:-7}"
export RUN_TAG="${RUN_TAG:-optimized}"
export CONFIG_NAME="${CONFIG_NAME:-config}"
export FIRST_EXPERIMENT="${FIRST_EXPERIMENT:-1}"
export N="${N:-21}"

# Build the e3nn ensemble and its head for the selected config and experiment range.
for ((i = FIRST_EXPERIMENT; i <= N; i++)); do
  experiment="experiment${i}"
  run_id="${experiment}-${RUN_TAG}-${RUN_NUM}"
  uv run -m src.experiments.ensemble3models.train_3_models \
    --config-name "${CONFIG_NAME}" \
    --experiment-number "${experiment}" \
    --run-id "${run_id}"
  uv run -m src.experiments.ensemble3models.train_head \
    --config-name "${CONFIG_NAME}" \
    --experiment-number "${experiment}" \
    --run-id "${run_id}"
done

# uv run -m src.scripts.train paths.data_dir=data/thresholded_transform_probabilistic model=clifford wandb.run_name=UPC_SOTA
