"""
最小探针脚本: 验证量化后的模型在 batch=2 下的 generate 行为,
并与 batch=1 逐条推理结果对比, 判断多 batch 是否可用/是否影响精度.

用法(参数与 main_revise.py 完全一致, 复用其量化流程):
  python probe_batch.py \
      --block_size 128 --max_rotation_step 256 --epochs 0 \
      --wbits 4 --abits 4 \
      --model /data/work/run_codes/models/llama-3.1-8b-instruct \
      --lwc --alpha 0.6 --lac 0.9 --swc 0.8
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import sys
import random
import numpy as np
import torch
import time
from pathlib import Path

from models.LMClass import LMClass
from datautils import get_loaders
from quantize.duquant import duquant
import utils


def build_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str)
    parser.add_argument("--cache_dir", default="./cache", type=str)
    parser.add_argument("--output_dir", default="./log/", type=str)
    parser.add_argument("--save_dir", default=None, type=str)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--calib_dataset", type=str, default="wikitext2")
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--wbits", type=int, default=4)
    parser.add_argument("--abits", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--act_group_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--smooth", default=False, action="store_true")
    parser.add_argument("--let", default=False, action="store_true")
    parser.add_argument("--lwc", default=False, action="store_true")
    parser.add_argument("--symmetric", default=False, action="store_true")
    parser.add_argument("--a_dynamic_method", type=str, default="per_token")
    parser.add_argument("--w_dynamic_method", type=str, default="per_channel")
    parser.add_argument("--multigpu", action="store_true")
    parser.add_argument("--deactive_amp", action="store_true")
    parser.add_argument("--attn_implementation", type=str, default="eager")
    parser.add_argument("--net", type=str, default=None)
    parser.add_argument("--act-scales", type=str, default=None)
    parser.add_argument("--act-shifts", type=str, default=None)
    parser.add_argument("--max_rotation_step", type=int, default=256)
    parser.add_argument("--permutation_times", type=int, default=1)
    parser.add_argument("--lac", type=float, default=None)
    parser.add_argument("--swc", type=float, default=None)
    parser.add_argument("--block_size", type=int, default=128)
    return parser.parse_args()


def setup_quant_params(args):
    args.quant_method = "duquant"
    args.weight_quant_params = {
        "n_bits": args.wbits, "per_channel_axes": [0], "symmetric": args.symmetric,
        "dynamic_method": args.w_dynamic_method, "group_size": args.group_size,
        "lwc": args.lwc, "swc": args.swc, "quant_method": args.quant_method,
        "block_size": args.block_size, "max_rotation_step": args.max_rotation_step,
        "permutation_times": args.permutation_times,
    }
    args.act_quant_params = {
        "n_bits": args.abits, "per_channel_axes": [], "symmetric": False,
        "lac": args.lac, "act_group_size": args.act_group_size,
        "dynamic_method": args.a_dynamic_method, "quant_method": args.quant_method,
        "block_size": args.block_size, "max_rotation_step": args.max_rotation_step,
        "permutation_times": args.permutation_times,
    }
    args.q_quant_params = dict(args.act_quant_params)
    args.k_quant_params = dict(args.act_quant_params)
    args.v_quant_params = dict(args.act_quant_params); args.v_quant_params["lac"] = 0.8
    args.p_quant_params = {
        "n_bits": 16, "metric": "fix0to1",
        "dynamic_method": args.a_dynamic_method, "quant_method": args.quant_method,
    }


def main():
    args = build_args()
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed(args.seed)
    torch.cuda.set_device(0)

    if (args.wbits < 16 and args.wbits >= 8) or (args.abits < 16 and args.abits >= 8):
        args.deactive_amp = True

    args.output_dir = os.path.join(args.output_dir, f"{args.model.split('/')[-1]}_probe")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    logger = utils.create_logger(Path(args.output_dir))

    if args.net is None:
        args.net = args.model.split('/')[-1]
    args.model_family = args.net.split('-')[0]

    lm = LMClass(args)
    lm.seqlen = 4096
    lm.model.eval()
    for p in lm.model.parameters():
        p.requires_grad = False

    setup_quant_params(args)
    if args.act_scales is None:
        args.act_scales = f'./act_scales/{args.net}.pt'
    if args.act_shifts is None:
        args.act_shifts = f'./act_shifts/{args.net}.pt'

    # ==== 量化 ====
    if args.wbits < 16 or args.abits < 16:
        logger.info("=== start quantization ===")
        cache_dataloader = f'{args.cache_dir}/dataloader_{args.model_family}_{args.calib_dataset}_{args.nsamples}.cache'
        if os.path.exists(cache_dataloader):
            dataloader = torch.load(cache_dataloader)
        else:
            dataloader, _ = get_loaders(args.calib_dataset, nsamples=args.nsamples,
                                        seed=args.seed, model=args.model, seqlen=lm.seqlen)
            torch.save(dataloader, cache_dataloader)
        act_scales = act_shifts = None
        if args.smooth:
            act_scales = torch.load(args.act_scales)
            act_shifts = torch.load(args.act_shifts)
        duquant(lm, args, dataloader, act_scales, act_shifts, logger)

    model = lm.model.to("cuda")
    tokenizer = lm.tokenizer
    model.eval()

    # ==== 构造两条长度不同的 prompt ====
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    prompt_a = "The capital of France is Paris. " * 20 + "Question: What is the capital of France? Answer:"
    prompt_b = "Artificial intelligence is transforming the world. " * 8 + "In one word, AI is:"
    prompts = [prompt_a, prompt_b]
    max_new = 16

    def gen(batch_prompts):
        inputs = tokenizer(batch_prompts, truncation=False, padding=True,
                           return_tensors="pt").to("cuda")
        ctx = inputs.input_ids.shape[-1]
        out = model.generate(**inputs, max_new_tokens=max_new, num_beams=1,
                             do_sample=False, temperature=1.0,
                             pad_token_id=tokenizer.pad_token_id)
        return [tokenizer.decode(o[ctx:], skip_special_tokens=True) for o in out]

    print("\n" + "=" * 60)
    print("[1] batch=1 逐条推理")
    print("=" * 60)
    bs1 = []
    for i, p in enumerate(prompts):
        torch.manual_seed(args.seed)
        r = gen([p])[0]
        bs1.append(r)
        print(f"  sample {i}: {r!r}")

    print("\n" + "=" * 60)
    print("[2] batch=2 批量推理")
    print("=" * 60)
    torch.manual_seed(args.seed)
    try:
        bs2 = gen(prompts)
        for i, r in enumerate(bs2):
            print(f"  sample {i}: {r!r}")
    except Exception as e:
        import traceback
        print("!!! batch=2 报错 !!!")
        traceback.print_exc()
        return

    print("\n" + "=" * 60)
    print("[3] 对比结果")
    print("=" * 60)
    for i in range(len(prompts)):
        same = bs1[i] == bs2[i]
        print(f"  sample {i}: {'一致' if same else '不一致'}")
        if not same:
            print(f"    bs=1: {bs1[i]!r}")
            print(f"    bs=2: {bs2[i]!r}")


if __name__ == "__main__":
    print(sys.argv)
    main()
