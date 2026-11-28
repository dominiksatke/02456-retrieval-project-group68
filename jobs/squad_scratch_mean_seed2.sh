#!/bin/sh
#BSUB -q gpuv100
#BSUB -J squad_scratch
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 02:00
#BSUB -o squad_scratch_mean_seed2_%J.out
#BSUB -e squad_scratch_mean_seed2_%J.err

module load python3/3.11.9
source ~/venv_dl/bin/activate
export HF_HOME=$BLACKHOLE/hf_cache
cd ~/02456-retrieval-project-group68
python -u train_dpr.py device=cuda base_path=$BLACKHOLE/dpr dataset=squad model.pooling_type=mean train.seed=2 model.checkpoint_path=$BLACKHOLE/dpr/checkpoints/squad_scratch_mean_seed2.pt
