#!/usr/bin/env bash

#SBATCH --account=f_rla

#SBATCH --job-name=birdnet-kd

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=80

#SBATCH --output=bkd-out.log
#SBATCH --error=bkd-err.log

#SBATCH --time=12:00:00

set -euo pipefail

# rendezvous address: first node in this job's allocation
MASTER_ADDR=$(hostname -s)
export MASTER_ADDR
export MASTER_PORT=29500

srun torchrun \
	--nnodes="$SLURM_NNODES" \
	--nproc_per_node=16 \
	--rdzv_id="$SLURM_JOB_ID" \
	--rdzv_backend=c10d \
	--rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
	main.py
