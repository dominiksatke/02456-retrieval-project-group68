#!/bin/bash
# Submits one training run to the A100 queue (used for Cemile's runs, see scratch_ablation_runs.sh).
# The V100 queue does not work with the current torch release ("no kernel image is available").
# Setup, once, in the repo on the HPC:
#   module load python3/3.11.9 && python3 -m venv .venv && source .venv/bin/activate
#   pip install --no-cache-dir -r requirements.txt
# Usage, from the repo root: bash jobs/submit_a100.sh <run name> <train_dpr.py settings...>
name=$1; shift
mkdir -p checkpoints logs
bsub -J $name -q gpua100 -gpu "num=1:mode=exclusive_process" -n 4 \
     -R "rusage[mem=8GB]" -R "span[hosts=1]" -W 1:30 \
     -o logs/$name.out -e logs/$name.err \
     "module load python3/3.11.9 && source .venv/bin/activate && python -u train_dpr.py device=cuda $* model.checkpoint_path=checkpoints/$name.pt"
