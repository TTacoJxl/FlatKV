#!/bin/bash

#arc_easy,arc_challenge,winogrande,piqa,hellaswag,boolq
# export XDG_CACHE_HOME='mnt/jxl/data/cache'
# export HF_ENDPOINT='https://hf-mirror.com'

# for Qwen2.5-3B model:
# ../../../data/model/qwen2.5-3b  or  Qwen/Qwen2.5-3B

#../../public_models/llama2-7b   ../../public_models/Llama-3-8B  0.62  0.91     0.61   0.89      ../../../mnt2/public_models/DeepSeek-R1-Distill-Llama-8B
# --model /data/work/run_codes/models/llama-3.1-8b-instruct \


# for Llama models:
python main_batch.py \
    --block_size 128 \
    --max_rotation_step 256 \
    --epochs 0 \
    --wbits 4 \
    --abits 4 \
    --model /data/work/run_codes/models/llama3-8b \
    --lwc \
    --alpha 0.6 \
    --lac 0.9 \
    --swc 0.8 \
    --eval_ppl \
    --task arc_easy \
    --eval_batch_size 16 \
    # --eval_datasets qasper \

# arc_easy,arc_challenge,winogrande,lambada_openai,hellaswag,boolq,piqa


rsync -avz --progress \
  koala:/data/work/run_codes/FlatKV/log \
  /Users/lin/threed-code/haokunlin/my-pro/output/log_0816_bs/

rsync -avz --progress \
  koala:/data/work/run_codes/FlatKV/pred \
  /Users/lin/threed-code/haokunlin/my-proj/output/pred_0816_bs/

# rsync -avz --progress \
#   koala:/data/work/run_codes/FlatKV/math_evaluation \
#   /Users/lin/threed-code/haokunlin/my-proj/output/math_evaluation_0816_bs/

# python main.py \
#     --block_size 128 \
#     --max_rotation_step 256 \
#     --epochs 20 \
#     --wbits 4 \
#     --abits 4 \
#     --model ../../public_models/llama2-7b  \
#     --lwc \
#     --alpha 0.5 \
#     --smooth \
#     --lac 0.9 \
#     --eval_ppl \
#     --task arc_easy,arc_challenge,winogrande,hellaswag,boolq \

# arc_easy,arc_challenge,winogrande,hellaswag,boolq

# Qwen2.5-3B
# python main.py \
#     --block_size 128 \
#     --max_rotation_step 256 \
#     --epochs 0 \
#     --wbits 4 \
#     --abits 4 \
#     --model Qwen/Qwen2.5-3B \
#     --lwc \
#     --alpha 0.6 \
#     --smooth \
#     --lac 0.9 \
#     --swc 0.8 \
#     --eval_ppl \
#     --task arc_easy,winogrande,hellaswag,boolq \


# python main.py \
#     --block_size 128 \
#     --max_rotation_step 256 \
#     --epochs 20 \
#     --wbits 4 \
#     --abits 4 \
#     --model meta-llama/Llama-2-7b-hf \
#     --lwc \
#     --alpha 0.5 \
#     --smooth \
#     --lac 0.9 \
#     --eval_ppl \
#     --task arc_easy,arc_challenge,hellaswag,winogrande,boolq
