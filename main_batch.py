import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import sys
import random
import numpy as np
from models.LMClass import LMClass
import torch
import time
from datautils import get_loaders
# from lm_eval import evaluator
from pprint import pprint
from parallel_utils import map_layers_to_multi_gpus, get_lowest_occupied_gpu
import torch.nn as nn
from quantize.duquant import duquant
from tqdm import tqdm
import utils
from pathlib import Path
from categories import subcategories, categories
import json
from datasets import load_dataset
import utils_longbench
from utils_longbench import utils as utl
from utils_longbench.metrics import (
    qa_f1_score,
    rouge_zh_score,
    qa_f1_zh_score,
    rouge_score,
    classification_score,
    retrieval_score,
    retrieval_zh_score,
    count_score,
    code_sim_score,
)
import transformers


from math_evaluation_batch import run_math

torch.backends.cudnn.benchmark = True

net_choices = [
    "llama-7b", "llama-13b", "llama-30b", "llama-65b", "Llama-2-7b",
    "Llama-2-13b", "Llama-2-70b", "Llama-3-8b", "Llama-3-70b", "Vicuna-1.5-7b",
    "Vicuna-1.5-13b", "mistral-7b", "Qwen-2.5-3b"
]

dataset2metric = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}


@torch.no_grad()
def scorer(dataset, predictions, answers, all_classes):
    total_score = 0.0
    for prediction, ground_truths in zip(predictions, answers):
        score = 0.0
        if dataset in ["trec", "triviaqa", "samsum", "lsht"]:
            prediction = prediction.lstrip("\n").split("\n")[0]
        for ground_truth in ground_truths:
            score = max(
                score,
                dataset2metric[dataset](prediction,
                                        ground_truth,
                                        all_classes=all_classes),
            )
        total_score += score
    return round(100 * total_score / len(predictions), 2)


# LongBench 中不需要套对话模板的任务：few-shot 任务(trec/triviaqa/samsum/lsht)
# 依赖 prompt 内示例补全，代码补全(lcc/repobench-p)本身就是续写，套模板反而降分。
# 注意：multi_news 是 zero-shot 指令式摘要任务(和 qasper/multifieldqa/hotpotqa/2wikimqa 同类)，
# 必须套 chat template，否则 Llama-3 Instruct 会把 prompt 当普通文本续写导致得分很低。
_NO_CHAT_TEMPLATE_DATASETS = {
    "trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p",
}


def is_instruct_model(tokenizer, model_name):
    """判断当前模型是否为 instruct/chat 微调模型。

    最可靠的信号是 tokenizer 是否带 chat_template：
    - base 预训练模型(如 Meta-Llama-3-8B)没有 chat_template，套对话模板反而
      会退化成纯文本续写(自问自答、无限重复)，QA 任务得分崩掉；
    - instruct/chat 模型(如 Llama-3.1-8B-Instruct)才带 chat_template。
    若 tokenizer 信息不可用，退化为按模型名兜底判断。
    """
    if tokenizer is not None:
        if getattr(tokenizer, "chat_template", None):
            return True
        # 有明确 chat_template 属性且为空 -> base 模型
        if hasattr(tokenizer, "chat_template"):
            return False
    name = (model_name or "").lower()
    return "instruct" in name or "chat" in name or "-it" in name


def build_chat(prompt, model_name, dataset, tokenizer=None):
    """按模型对话模板包装 prompt。

    仅当 (1) 模型是 instruct/chat 模型 且 (2) 任务需要套模板时才包装。
    - base 模型(无 chat_template)不套模板，否则会把 prompt 当普通文本续写
      (自问自答、无限重复)，导致 zero-shot QA 任务得分严重偏低；
    - few-shot / 代码补全任务即使是 instruct 模型也不套模板。
    """
    name = model_name.lower()
    if dataset in _NO_CHAT_TEMPLATE_DATASETS:
        return prompt
    if "qwen3" in name:
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    if not is_instruct_model(tokenizer, model_name):
        return prompt
    if "llama-3" in name or "llama3" in name or "llama-3.1" in name:
        return (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{prompt}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    if "llama-2" in name or "llama2" in name:
        return f"[INST]{prompt}[/INST]"
    return prompt


def _build_prompt(tokenizer, json_obj, prompt_format, max_length, model_name,
                  dataset):
    """构造并按需在中间截断单条 prompt，返回处理后的字符串。"""
    prompt = prompt_format.format(**json_obj)
    # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
    tokenized_prompt = tokenizer(prompt,
                                 truncation=False,
                                 return_tensors="pt").input_ids[0]
    if len(tokenized_prompt) > max_length:
        half = int(max_length / 2)
        prompt = tokenizer.decode(
            tokenized_prompt[:half],
            skip_special_tokens=True) + tokenizer.decode(
                tokenized_prompt[-half:], skip_special_tokens=True)
    # 截断完成后再套对话模板，避免特殊 token 被算进长度或被截断破坏
    prompt = build_chat(prompt, model_name, dataset, tokenizer)
    return prompt


def _kivi_build_chat(prompt, model_name, tokenizer):
    """Chat wrapping identical to KIVI/RotateKV/VecInfer pred_long_bench."""
    name = model_name.lower()
    if "qwen3" in name:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if "llama-3" in name and "instruct" in name:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
    return prompt


def _kivi_prompt_ids(tokenizer, json_obj, prompt_format, max_length, max_gen,
                     model_name, dataset):
    """Prompt token ids exactly as the baselines build them: chat template on
    non few-shot/code tasks, then middle truncation of the final ids so that
    prompt + generation fits in max_length."""
    prompt = prompt_format.format(**json_obj)
    if dataset not in _NO_CHAT_TEMPLATE_DATASETS:
        prompt = _kivi_build_chat(prompt, model_name, tokenizer)
    ids = tokenizer(prompt, truncation=False)["input_ids"]
    max_input = max_length - max_gen
    if len(ids) > max_input:
        left = max_input // 2
        ids = ids[:left] + ids[-(max_input - left):]
    return ids


@torch.no_grad()
def get_pred_kivi_protocol(model, tokenizer, data, max_length, max_gen,
                           prompt_format, dataset, device, model_name,
                           batch_size=1):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    preds = []
    data = list(data)
    for start in tqdm(range(0, len(data), batch_size)):
        batch = data[start:start + batch_size]
        ids = [_kivi_prompt_ids(tokenizer, obj, prompt_format, max_length,
                                max_gen, model_name, dataset) for obj in batch]
        inputs = tokenizer.pad({"input_ids": ids}, padding=True,
                               return_tensors="pt").to(device)
        context_length = inputs["input_ids"].shape[-1]
        gen_kwargs = dict(max_new_tokens=max_gen, num_beams=1, do_sample=False,
                          temperature=1.0, pad_token_id=tokenizer.pad_token_id)
        if dataset == "samsum":
            gen_kwargs["min_length"] = context_length + 1
            gen_kwargs["eos_token_id"] = [
                tokenizer.eos_token_id,
                tokenizer.encode("\n", add_special_tokens=False)[-1],
            ]
        outputs = model.generate(**inputs, **gen_kwargs)
        batch_preds = tokenizer.batch_decode(outputs[:, context_length:],
                                             skip_special_tokens=True)
        for obj, pred in zip(batch, batch_preds):
            preds.append({"pred": pred, "answers": obj["answers"],
                          "all_classes": obj["all_classes"],
                          "length": obj["length"]})
    return preds


@torch.no_grad()
def get_pred(
    model,
    tokenizer,
    data,
    max_length,
    max_gen,
    prompt_format,
    dataset,
    device,
    model_name,
    batch_size=1,
    protocol="legacy",
):
    if protocol == "kivi":
        return get_pred_kivi_protocol(model, tokenizer, data, max_length,
                                      max_gen, prompt_format, dataset, device,
                                      model_name, batch_size=batch_size)
    # 生成任务必须使用 left padding，否则 batch 内短序列生成会错位
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    preds = []
    data = list(data)
    for start in tqdm(range(0, len(data), batch_size)):
        batch = data[start:start + batch_size]
        prompts = [
            _build_prompt(tokenizer, json_obj, prompt_format, max_length,
                          model_name, dataset)
            for json_obj in batch
        ]
        # 批量 tokenize + left padding
        inputs = tokenizer(prompts,
                           truncation=False,
                           padding=True,
                           return_tensors="pt").to(device)
        context_length = inputs.input_ids.shape[-1]

        # Llama-3.1 Instruct 用 <|eot_id|> 结束对话，套了 chat template 时必须
        # 把它加入 eos，否则模型不会在回答结束处停止。base 模型(无 chat_template)
        # 不套模板，也不应把 <|eot_id|> 当 eos，否则会干扰其正常续写。
        eos_token_id = [tokenizer.eos_token_id]
        _name = model_name.lower()
        _use_chat = (dataset not in _NO_CHAT_TEMPLATE_DATASETS
                     and is_instruct_model(tokenizer, model_name))
        if _use_chat and ("llama-3" in _name or "llama3" in _name):
            try:
                eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
                if eot_id is not None and eot_id >= 0:
                    eos_token_id.append(eot_id)
            except Exception:
                pass

        gen_kwargs = dict(
            max_new_tokens=max_gen,
            num_beams=1,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_token_id,
        )
        if dataset == "samsum":
            # prevent illegal output on samsum (model endlessly repeat "\nDialogue")
            gen_kwargs["min_length"] = context_length + 1
            gen_kwargs["eos_token_id"] = eos_token_id + [
                tokenizer.encode("\n", add_special_tokens=False)[-1],
            ]

        outputs = model.generate(**inputs, **gen_kwargs)
        # left padding 下所有样本的新生成 token 都在 context_length 之后
        generated = outputs[:, context_length:]
        batch_preds = tokenizer.batch_decode(generated,
                                             skip_special_tokens=True)

        for json_obj, pred in zip(batch, batch_preds):
            # pred = post_process(pred, model_name)
            preds.append({
                "pred": pred,
                "answers": json_obj["answers"],
                "all_classes": json_obj["all_classes"],
                "length": json_obj["length"],
            })
    return preds


@torch.no_grad()
def evaluate(lm, args, logger):
    results = {}
    if args.multigpu:
        map_layers_to_multi_gpus(lm.model.model.layers)
        input_device = lm.model.model.layers[0].device
        output_device = lm.model.model.layers[-1].device
        assert input_device == output_device
        lm._device = input_device
        lm.model.model.embed_tokens.to(input_device)
        lm.model.model.norm.to(output_device)
        lm.model.lm_head.to(output_device)
    else:
        lm.model = lm.model.to(lm.device)

    if args.math_dataset:
        # Generation consumes only the final prompt-position logits.  Avoid a
        # prompt_length x vocab_size allocation on long math contexts.
        def _last_position_logits(_module, inputs):
            return (inputs[0][:, -1:, :], *inputs[1:])
        lm.model.lm_head.register_forward_pre_hook(_last_position_logits)
        model_name = args.model.rstrip('/').split('/')[-1]
        save_path = args.math_output or os.path.join(
            "math_evaluation",
            f"{model_name}_{args.math_dataset}{args.pred_suffix}.jsonl",
        )
        batch_sizes = (
            [int(x) for x in args.math_benchmark_batch_sizes.split(",")]
            if args.math_benchmark_batch_sizes else [args.eval_batch_size]
        )
        all_stats = []
        for batch_size in batch_sizes:
            run_save_path = save_path
            if len(batch_sizes) > 1:
                stem, suffix = os.path.splitext(save_path)
                run_save_path = f"{stem}_bs{batch_size}{suffix}"
            stats = run_math(
                lm.model,
                lm.tokenizer,
                dataset=args.math_dataset,
                datasets_root=args.math_datasets_root,
                save_path=run_save_path,
                device=lm.device,
                batch_size=batch_size,
                limit=args.math_limit,
                start=args.math_start,
                end=args.math_end,
                repeats=args.math_repeats,
                repeat_offset=args.math_repeat_offset,
                max_new_tokens=args.math_max_new_tokens,
                seed=args.seed,
                thinking=args.math_thinking,
            )
            stats["batch_size"] = batch_size
            all_stats.append(stats)
        stats = all_stats[0] if len(all_stats) == 1 else all_stats
        logger.info(stats)
        return stats

    if args.eval_mtbench:
        # eval quantized model on MMLU
        from mtbench_generate import run_eval, reorg_answer_file
        from fastchat.utils import str_to_torch_dtype
        for num_few_shots in [0, 5]:
            save_dir = os.path.join(args.output_dir, "mmlu",
                                    f"{num_few_shots}-shot")
        model_id = args.net + f"_w{args.wbits}a{args.abits}"
        print("model_id: ", model_id)

        if args.num_gpus_total // args.num_gpus_per_model > 1:
            import ray

            ray.init()

        question_file = f"data/{args.bench_name}/question.jsonl"
        if args.answer_file:
            answer_file = args.answer_file
        else:
            answer_file = f"data/{args.bench_name}/model_answer/{model_id}.jsonl"

        print(f"Output to {answer_file}")

        print(
            lm.model.generate(lm.tokenizer(
                'Hello, ', return_tensors="pt").input_ids.to(lm._device),
                              max_length=3))
        run_eval(
            lm.model,
            lm.tokenizer,
            model_id,
            question_file=question_file,
            question_begin=args.question_begin,
            question_end=args.question_end,
            answer_file=answer_file,
            max_new_token=args.max_new_token,
            num_choices=args.num_choices,
            num_gpus_per_model=args.num_gpus_per_model,
            num_gpus_total=args.num_gpus_total,
            max_gpu_memory=args.max_gpu_memory,
            dtype=str_to_torch_dtype(args.dtype),
            revision=args.revision,
        )

        reorg_answer_file(answer_file)

        assert 0

    # if args.eval_ppl:
    #     # for dataset in ["wikitext2", "ptb", "c4","ptb-new",'c4-new']:
    #     # for dataset in ["wikitext2", 'c4']:
    #     for dataset in ["wikitext2", 'c4-new']:
    #         cache_testloader = f'{args.cache_dir}/testloader_{args.model_family}_{dataset}_all.cache'
    #         if os.path.exists(cache_testloader):
    #             testloader = torch.load(cache_testloader, weights_only=False)
    #             logger.info(f"load calibration from {cache_testloader}")
    #         else:
    #             dataloader, testloader = get_loaders(
    #                 dataset,
    #                 seed=args.seed,
    #                 model=args.model,
    #                 seqlen=lm.seqlen,
    #             )
    #             torch.save(testloader, cache_testloader)
    #         if "c4" in dataset:
    #             testenc = testloader
    #         else:
    #             testenc = testloader.input_ids

    #         nsamples = testenc.numel() // lm.seqlen
    #         use_cache = lm.model.config.use_cache
    #         lm.model.config.use_cache = False
    #         lm.model.eval()
    #         nlls = []
    #         for i in tqdm(range(nsamples)):
    #             batch = testenc[:, (i * lm.seqlen):((i + 1) * lm.seqlen)].to(
    #                 lm.device)
    #             outputs = lm.model.model(batch)
    #             hidden_states = outputs[0]
    #             logits = lm.model.lm_head(hidden_states)
    #             shift_logits = logits[:, :-1, :]
    #             shift_labels = testenc[:, (
    #                 i * lm.seqlen):((i + 1) * lm.seqlen)][:, 1:].to(
    #                     lm.model.lm_head.weight.device)
    #             loss_fct = nn.CrossEntropyLoss()
    #             loss = loss_fct(
    #                 shift_logits.view(-1, shift_logits.size(-1)),
    #                 shift_labels.view(-1),
    #             )
    #             neg_log_likelihood = loss.float() * lm.seqlen
    #             nlls.append(neg_log_likelihood)
    #             if i == args.limit:
    #                 break
    #         ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * lm.seqlen))
    #         logger.info(f'{dataset} : {ppl.item()}')
    #         lm.model.config.use_cache = use_cache
    #         results[dataset] = ppl.item()

    if args.eval_mmlu:
        # eval quantized model on MMLU
        from mmlu_eval import run_mmlu_eval
        for num_few_shots in [0, 5]:
            save_dir = os.path.join(args.output_dir, "mmlu",
                                    f"{num_few_shots}-shot")
            run_mmlu_eval(lm.model, lm.tokenizer, args.net, num_few_shots,
                          args.mmlu_data_dir, save_dir)


    # eval longbench
    lm.model.eval()
    model2path = json.load(open("config_longbench/model2path.json", "r"))
    model2maxlen = json.load(open("config_longbench/model2maxlen.json", "r"))
    # we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
    dataset2prompt = json.load(
        open("config_longbench/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(
        open("config_longbench/dataset2maxlen.json", "r"))
    if args.tasks != "":
        model = lm.model
        tokenizer = lm.tokenizer
    model_name = args.model.split('/')[-1]
    max_length = model2maxlen[model_name]
    import datetime
    time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    pred_dir_tag = (
        f"{model_name}_{max_length}_bs{args.eval_batch_size}_{time}"
        f"{args.pred_suffix}"
    )

    # all_tasks = args.long_bench_tasks.split(",")
    # datasets = ["qasper", "multifieldqa_en", "multifieldqa_zh", "hotpotqa", "2wikimqa", "musique", \
    #     "dureader", "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum", "lsht", \
    #     "passage_count", "passage_retrieval_en", "passage_retrieval_zh", "lcc", "repobench-p"]
    datasets = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "trec", "triviaqa", "samsum", "lcc", "repobench-p"]
    # datasets = ['multi_news']
    # datasets = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa"]
    if args.eval_datasets:
        datasets = [d.strip() for d in args.eval_datasets.split(",") if d.strip()]
    for dataset in datasets:
        data = load_dataset('./THUDM/LongBench',
                            f"{dataset}",
                            split='test',
                            trust_remote_code=True)
        if args.eval_limit > 0:
            data = data.select(range(min(args.eval_limit, len(data))))
        if not os.path.exists(f"pred/{pred_dir_tag}"):
            os.makedirs(f"pred/{pred_dir_tag}")
        out_path = f"pred/{pred_dir_tag}/{dataset}.jsonl"

        if os.path.exists(out_path):
            continue
        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        preds = get_pred(model, tokenizer, data, max_length, max_gen,
                         prompt_format, dataset, utl.DEV, model_name,
                         batch_size=args.eval_batch_size,
                         protocol=args.longbench_protocol)
        with open(out_path, "w", encoding="utf-8") as f:
            for pred in preds:
                json.dump(pred, f, ensure_ascii=False)
                f.write('\n')

    path = f"pred/{pred_dir_tag}/"
    all_files = os.listdir(path)
    scores = dict()

    print("Evaluating on:", all_files)
    for filename in all_files:
        if not filename.endswith("jsonl"):
            continue
        predictions, answers, lengths = [], [], []
        dataset = filename.split('.')[0]
        with open(f"{path}{filename}", "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                predictions.append(data["pred"])
                answers.append(data["answers"])
                all_classes = data["all_classes"]
                if "length" in data:
                    lengths.append(data["length"])
        score = scorer(dataset, predictions, answers, all_classes)
        scores[dataset] = score
    out_path = f"pred/{pred_dir_tag}/result.json"
    with open(out_path, "w") as f:
        json.dump(scores, f, ensure_ascii=False, indent=4)
    
    logger.info(scores)

    # eval math: gsm8k, math500, aime
    # dataset = "aime25"
    # datasets_root = "./datasets"
    # # 保存路径加上 batch/suffix 前缀方便区分不同配置的结果
    # save_path = f"./math_evaluation/{model_name}_{max_length}_{dataset}_outputs_bs{args.eval_batch_size}_{time}.jsonl"
    # device = "cuda:0"
    # score = run_math(model, tokenizer, dataset=dataset, datasets_root=datasets_root,
    #                  save_path=save_path, device=device,
    #                  batch_size=args.eval_batch_size)

    # if args.tasks != "":
    #     import lm_eval
    #     from lm_eval import utils as lm_eval_utils
    #     from lm_eval.models.huggingface import HFLM

    #     tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, use_fast=False)
    #     hflm = HFLM(pretrained=lm.model, tokenizer=tokenizer, batch_size=12)
    #     # task_manager = lm_eval.tasks.TaskManager()
    #     # task_manager = task_manager
    #     task_names = args.tasks.split(',')

    #     for task_name in task_names:
    #         logger.info(f"Evaluating {task_name}...") 
    #         # result = lm_eval.simple_evaluate(hflm, tasks=[task_name], batch_size=6, gen_kwargs={"max_gen_toks": 16384, "until": ["<|im_end|>", "<|eot_id|>"]}, log_samples=True)
    #         # result = lm_eval.simple_evaluate(hflm, tasks=[task_name], batch_size=12, gen_kwargs={"max_gen_toks": 12288, "do_sample": True, "temperature": 0.6, "top_p": 0.95})
    #         result = lm_eval.simple_evaluate(hflm, tasks=[task_name], batch_size=12, gen_kwargs={"max_gen_toks": 1024, "do_sample": True, "temperature": 0.6, "top_p": 0.95})
    #         results = result["results"]
    #         logger.info(results)

    #     # QAresults = {}
    #     # for task_name in task_names:
    #     #     logger.info(f"Evaluating {task_name}...")
    #     #     result = lm_eval.simple_evaluate(hflm, tasks=[task_name], batch_size=1)['results']
    #     #     result = result[task_name]
    #     #     acc = round(result.get('acc_norm,none', result['acc,none']) * 100, 2)
    #     #     QAresults[task_name] = acc
    #     #     logger.info(f"acc: {acc}%")
    #     # metric_vals = {task: result for task, result in QAresults.items()}
    #     # metric_vals['acc_avg'] = round(sum(metric_vals.values()) / len(metric_vals.values()), 2)
    #     # logger.info(metric_vals)

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, help="model name of model path")
    parser.add_argument("--cache_dir",
                        default="./cache",
                        type=str,
                        help="cache dir of dataset, leading to faster debug")
    parser.add_argument("--output_dir",
                        default="./log/",
                        type=str,
                        help="direction of logging file")
    parser.add_argument("--save_dir",
                        default=None,
                        type=str,
                        help="direction for saving fake quantization model")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--calib_dataset",
        type=str,
        default="wikitext2",
        choices=["wikitext2", "ptb", "c4", "mix", "pile"],
        help="Where to extract calibration data from.",
    )
    parser.add_argument('--test_dataset',
                        type=str,
                        default='wikitext2',
                        help='dataset for testing')
    parser.add_argument("--nsamples",
                        type=int,
                        default=128,
                        help="Number of calibration data samples.")
    parser.add_argument("--batch_size",
                        type=int,
                        default=1,
                        help="batch size.")
    parser.add_argument("--eval_batch_size",
                        type=int,
                        default=1,
                        help="batch size for longbench generation inference.")
    parser.add_argument("--pred_suffix",
                        type=str,
                        default="",
                        help="suffix appended to the pred output dir, e.g. _bs1 / _bs4, for A/B comparison.")
    parser.add_argument("--eval_datasets",
                        type=str,
                        default="",
                        help="comma-separated longbench datasets to run (empty = default full list). e.g. triviaqa")
    parser.add_argument("--eval_limit",
                        type=int,
                        default=0,
                        help="maximum LongBench examples per dataset (0 = all).")
    parser.add_argument("--math_dataset", default="",
                        choices=["", "gsm8k", "math", "aime24", "aime25"])
    parser.add_argument("--math_datasets_root", default="./datasets")
    parser.add_argument("--math_output", default="")
    parser.add_argument("--math_limit", type=int, default=0)
    parser.add_argument("--math_start", type=int, default=0)
    parser.add_argument("--math_end", type=int, default=None)
    parser.add_argument("--math_repeats", type=int, default=1)
    parser.add_argument("--math_repeat_offset", type=int, default=0)
    parser.add_argument("--math_max_new_tokens", type=int, default=None)
    parser.add_argument("--math_benchmark_batch_sizes", default="",
                        help="comma-separated batch sizes to benchmark after one model load")
    parser.add_argument("--math_thinking", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--seed",
                        type=int,
                        default=2,
                        help="Seed for sampling the calibration data.")
    parser.add_argument("--tasks", default="")
    parser.add_argument("--eval_ppl", action="store_true")
    parser.add_argument("--num_fewshot", type=int, default=0)
    parser.add_argument("--wbits", type=int, default=4)
    parser.add_argument("--abits", type=int, default=16)
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--let_alpha", type=float, default=0.8)
    parser.add_argument("--act_group_size", type=int, default=None)
    parser.add_argument("--calib_topk",
                        type=int,
                        default=2,
                        help="rank used for activation calibration extrema (2 = baseline; use 3 for the g128 ablation)")
    parser.add_argument("--kv_residual_length", type=int, default=1,
                        help="most recent tokens whose K/V stay full precision in decode "
                             "attention (the cache itself stays 2-bit); 1 = current token "
                             "only, 128 = KIVI/VecInfer-style window, 0 = none")
    parser.add_argument("--longbench_protocol", choices=["kivi", "legacy"], default="kivi",
                        help="kivi: tokenizer chat template, middle truncation of the final "
                             "ids to max_length - max_gen and default EOS, as in KIVI/RotateKV/"
                             "VecInfer; legacy: previous hand-written Llama-3 template")
    parser.add_argument("--let_lr", type=float, default=5e-3)
    parser.add_argument("--smooth_lr", type=float, default=1e-4)
    parser.add_argument("--lwc_lr", type=float, default=1e-2)
    parser.add_argument("--wd", type=float, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--smooth_epochs", type=int, default=0)
    parser.add_argument("--smooth", default=False, action="store_true")
    parser.add_argument("--let",
                        default=False,
                        action="store_true",
                        help="activate learnable equivalent transformation")
    parser.add_argument("--lwc",
                        default=False,
                        action="store_true",
                        help="activate learnable weight clipping")
    parser.add_argument("--aug_loss",
                        default=False,
                        action="store_true",
                        help="calculate additional loss with same input")
    parser.add_argument("--symmetric",
                        default=False,
                        action="store_true",
                        help="symmetric quantization")
    parser.add_argument("--a_dynamic_method",
                        type=str,
                        default="per_token",
                        choices=["per_token"])
    parser.add_argument("--w_dynamic_method",
                        type=str,
                        default="per_channel",
                        choices=["per_channel"])
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--multigpu",
                        action="store_true",
                        help="at eval, map model to multiple gpus")
    parser.add_argument("--deactive_amp",
                        action="store_true",
                        help="deactivate AMP when 8<=bits<16")
    parser.add_argument(
        "--attn_implementation",
        type=str,
        required=False,
        default="eager",
        choices=["eager", "sdpa", "flash_attention_2"],
        help="attention implementation that the model works with",
    )
    parser.add_argument("--net", type=str, default=None, choices=net_choices)
    parser.add_argument("--act-scales", type=str, default=None)
    parser.add_argument("--act-shifts", type=str, default=None)

    # DuQuant
    parser.add_argument("--max_rotation_step",
                        type=int,
                        default=256,
                        help="max steps for rotation transformation")
    parser.add_argument("--permutation_times",
                        type=int,
                        default=1,
                        help="times of permutation transformation")
    parser.add_argument("--lac",
                        type=float,
                        default=None,
                        help="activation clipping ratio")
    parser.add_argument("--swc",
                        type=float,
                        default=None,
                        help="weight clipping ratio, enable withou lwc")
    parser.add_argument("--block_size",
                        type=int,
                        default=128,
                        help="block size for rotation matrices")

    # MMLU
    parser.add_argument("--mmlu_data_dir",
                        default="./mmlu/data",
                        type=str,
                        help="direction of mmlu dataset")
    parser.add_argument("--eval_mmlu",
                        action="store_true",
                        help="evaluate on MMLU")

    # MTBench
    parser.add_argument("--eval_mtbench",
                        action="store_true",
                        help="evaluate on MTBench")
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="The name of the benchmark question set.",
    )
    parser.add_argument(
        "--question-begin",
        type=int,
        help="A debug option. The begin index of questions.",
    )
    parser.add_argument("--question-end",
                        type=int,
                        help="A debug option. The end index of questions.")
    parser.add_argument("--answer-file",
                        type=str,
                        help="The output answer file.")
    parser.add_argument(
        "--max-new-token",
        type=int,
        default=1024,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--num-choices",
        type=int,
        default=1,
        help="How many completion choices to generate.",
    )
    parser.add_argument(
        "--num-gpus-per-model",
        type=int,
        default=1,
        help="The number of GPUs per model.",
    )
    parser.add_argument("--num-gpus-total",
                        type=int,
                        default=1,
                        help="The total number of GPUs.")
    parser.add_argument(
        "--max-gpu-memory",
        type=str,
        help="Maxmum GPU memory used for model weights per GPU.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "float16", "bfloat16"],
        help=
        "Override the default dtype. If not set, it will use float16 on GPU and float32 on CPU.",
        default=None,
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="main",
        help="The model revision to load.",
    )

    args = parser.parse_args()
    if args.calib_topk < 1:
        parser.error("--calib_topk must be at least 1")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    torch.cuda.set_device(0)

    if args.epochs > 0:
        assert args.lwc or args.let

    if (args.wbits < 16 and args.wbits >= 8) or (args.abits < 16
                                                 and args.abits >= 8):
        args.deactive_amp = True

    args.quant_method = "duquant"

    # init logger
    args.output_dir = os.path.join(
        args.output_dir,
        f"{args.model.split('/')[-1]}_w{args.wbits}a{args.abits}")
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.cache_dir:
        Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    output_dir = Path(args.output_dir)
    logger = utils.create_logger(output_dir)
    logger.info(args)

    # load model
    if args.net is None:
        args.net = args.model.split('/')[-1]
    # assert args.net in net_choices
    args.model_family = args.net.split('-')[0]
    lm = LMClass(args)  # todo
    lm.seqlen = 4096
    lm.model.eval()
    for param in lm.model.parameters():
        param.requires_grad = False

    args.weight_quant_params = {
        "n_bits": args.wbits,
        "per_channel_axes": [0],
        "symmetric": args.symmetric,
        "dynamic_method": args.w_dynamic_method,
        "group_size": args.group_size,
        "lwc": args.lwc,
        "swc": args.swc,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
        "max_rotation_step": args.max_rotation_step,
        "permutation_times": args.permutation_times,
    }
    args.act_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "lac": args.lac,
        "act_group_size": args.act_group_size,
        "dynamic_method": args.a_dynamic_method,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
        "max_rotation_step": args.max_rotation_step,
        "permutation_times": args.permutation_times,
        "calib_topk": args.calib_topk,
    }
    args.q_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
        "max_rotation_step": args.max_rotation_step,
    }
    args.k_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "lac": args.lac,
        "dynamic_method": args.a_dynamic_method,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
        "max_rotation_step": args.max_rotation_step,
        "permutation_times": args.permutation_times,
    }
    args.v_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "lac": 0.8,
        "dynamic_method": args.a_dynamic_method,
        "quant_method": args.quant_method,
        "block_size": args.block_size,
        "max_rotation_step": args.max_rotation_step,
        "permutation_times": args.permutation_times,
    }
    args.p_quant_params = {
        "n_bits": 16,
        "metric": "fix0to1",
        "dynamic_method": args.a_dynamic_method,
        "quant_method": args.quant_method,
    }
    if args.multigpu:
        gpu_id = get_lowest_occupied_gpu(wait_memory=5000)
        lm._device = f"cuda:{gpu_id}"
        logger.info(f"set quantization in gpu {gpu_id}")

    # act scales and shifts
    if args.act_scales is None:
        args.act_scales = f'./act_scales/{args.net}.pt'
    if args.act_shifts is None:
        args.act_shifts = f'./act_shifts/{args.net}.pt'

    # quantization
    if args.wbits < 16 or args.abits < 16:
        logger.info("=== start quantization ===")
        tick = time.time()
        # load calibration dataset
        cache_dataloader = f'{args.cache_dir}/dataloader_{args.model_family}_{args.calib_dataset}_{args.nsamples}.cache'
        if os.path.exists(cache_dataloader):
            dataloader = torch.load(cache_dataloader)
            logger.info(f"load calibration from {cache_dataloader}")
        else:
            dataloader, _ = get_loaders(
                args.calib_dataset,
                nsamples=args.nsamples,
                seed=args.seed,
                model=args.model,
                seqlen=lm.seqlen,
            )
            torch.save(dataloader, cache_dataloader)
        act_scales = None
        act_shifts = None
        if args.smooth:
            act_scales = torch.load(args.act_scales)
            act_shifts = torch.load(args.act_shifts)
        duquant(
            lm,
            args,
            dataloader,
            act_scales,
            act_shifts,
            logger,
        )
        logger.info(time.time() - tick)
    evaluate(lm, args, logger)

if __name__ == "__main__":
    print(sys.argv)
    main()
