#!/bin/sh
#BSUB -q gpuv100
#BSUB -J squad_bert_cls_seed0
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 04:00
#BSUB -o squad_bert_cls_seed0_%J.out
#BSUB -e squad_bert_cls_seed0_%J.err

module load python3/3.11.9
source ~/venv_dl/bin/activate
export HF_HOME=$BLACKHOLE/hf_cache
cd ~/02456-retrieval-project-group68
python -u train_dpr.py device=cuda base_path=$BLACKHOLE/dpr dataset=squad model=bert train.epochs=5 train.lr=2e-5 model.checkpoint_path=$BLACKHOLE/dpr/checkpoints/squad_bert_cls_seed0.pt
