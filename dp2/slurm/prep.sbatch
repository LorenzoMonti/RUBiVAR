#!/bin/bash
# Everything the benchmark reads that does not depend on the folds, in one job:
# Lomb-Scargle + phase fold, classical features + dm-dt maps, token sequences and
# first-n-nights features. Run once per Gaia release, before any fold scheme:
#   GAIA_RELEASE=dr4 sbatch slurm/prep.sbatch
#SBATCH --job-name=rubivar-prep
#SBATCH --account=iscrc_artist
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=32 --gres=gpu:1 --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -e
source slurm/env.sh
python main.py fold --workers "$SLURM_CPUS_PER_TASK"
python main.py features --workers "$SLURM_CPUS_PER_TASK"
python main.py bench-cache
