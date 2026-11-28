#!/bin/sh
#BSUB -q gpuv100
#BSUB -J bert_lr_test
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 03:00
#BSUB -o bert_lr_test_%J.out
#BSUB -e bert_lr_test_%J.err

module load python3/3.11.9
source ~/venv_dl/bin/activate
export HF_HOME=$BLACKHOLE/hf_cache
cd ~/02456-retrieval-project-group68
python -u train_dpr.py device=cuda base_path=$BLACKHOLE/dpr model=bert train.lr=2e-5 train.epochs=1 model.checkpoint_path=$BLACKHOLE/dpr/checkpoints/bert_lr_test.pt
