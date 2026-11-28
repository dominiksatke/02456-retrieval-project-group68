#!/bin/sh
#BSUB -q gpuv100
#BSUB -J train_scratch
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 01:00
#BSUB -o train_scratch_%J.out
#BSUB -e train_scratch_%J.err

module load python3/3.11.9
source ~/venv_dl/bin/activate
export HF_HOME=$BLACKHOLE/hf_cache
cd ~/02456-retrieval-project-group68
python -u train_dpr.py device=cuda base_path=$BLACKHOLE/dpr model.checkpoint_path=$BLACKHOLE/dpr/checkpoints/scratch_cls_seed0.pt
