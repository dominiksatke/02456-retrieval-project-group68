#!/bin/bash
# Cemile's FiQA training runs (A100, about 4 min per scratch run and 35 min for BERT).
# Run from the repo root on the HPC. Each line submits one job via submit_a100.sh.
# scratch_cls_seed0 is Dominik's run (train_scratch.sh).

# Pooling ablation (Table 2 and Table 5); the mean seeds are the final scratch models of Table 1
bash jobs/submit_a100.sh scratch_cls_seed1  model.pooling_type=cls  train.seed=1
bash jobs/submit_a100.sh scratch_cls_seed2  model.pooling_type=cls  train.seed=2
bash jobs/submit_a100.sh scratch_mean_seed0 model.pooling_type=mean train.seed=0
bash jobs/submit_a100.sh scratch_mean_seed1 model.pooling_type=mean train.seed=1
bash jobs/submit_a100.sh scratch_mean_seed2 model.pooling_type=mean train.seed=2
bash jobs/submit_a100.sh scratch_max_seed0  model.pooling_type=max  train.seed=0
bash jobs/submit_a100.sh scratch_max_seed1  model.pooling_type=max  train.seed=1
bash jobs/submit_a100.sh scratch_max_seed2  model.pooling_type=max  train.seed=2

# BERT with mean pooling (Table 2, second value 0.366; the first, 0.376, is bert_mean_seed0.sh on a V100)
bash jobs/submit_a100.sh bert_mean_seed0 model=bert model.pooling_type=mean train.lr=2e-5 train.seed=0

# Dropout (Table 5)
bash jobs/submit_a100.sh scratch_cls_drop01_seed0      model.pooling_type=cls model.dropout=0.1 train.seed=0
bash jobs/submit_a100.sh scratch_cls_drop01_ep30_seed0 model.pooling_type=cls model.dropout=0.1 train.seed=0 train.epochs=30
