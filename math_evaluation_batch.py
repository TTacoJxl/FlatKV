import json
import os
import time

import torch
from tqdm import tqdm


dataset2key = {
    "gsm8k": ["question", "answer"],
    "aime24": ["question", "answer"],
    "math": ["problem", "answer"],
    "amc": ["problem", "answer"],
    "aime25": ["problem", "answer"],
}
dataset2max_length = {
    "gsm8k": 16384,
    "aime24": 32768,
    "math": 16384,
    "amc": 16384,
    "aime25": 32768,
}
prompt_template = (
    "You are given a math problem.\n\nProblem: {question}\n\n"
    "You need to solve the problem step by step. First, provide the chain-of-thought, "
    "then provide the final answer.\n\n"
    "Provide the final answer in the format: Final answer: \\boxed{{}}"
)


@torch.inference_mode()
def run_math(model, tokenizer, *, dataset, datasets_root, save_path, device,
             batch_size=1, limit=0, repeats=1, max_new_tokens=None, seed=2,
             thinking=True, cache_clear_func=None, generation_kwargs=None,
             start=0, end=None, repeat_offset=0,
             **kwargs):
    """Generate math answers; repeats implements independent avg@k samples."""
    if dataset not in dataset2key:
        raise ValueError(f"unsupported math dataset: {dataset}")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    examples = []
    dataset_path = os.path.join(datasets_root, f"{dataset}.jsonl")
    with open(dataset_path, encoding="utf-8") as fin:
        for index, line in enumerate(fin):
            if index < start:
                continue
            if end is not None and index >= end:
                break
            if limit > 0 and len(examples) >= limit:
                break
            example = json.loads(line)
            question = example[dataset2key[dataset][0]]
            content = prompt_template.format(question=question)
            messages = [{"role": "user", "content": content}]
            if getattr(tokenizer, "chat_template", None):
                template_kwargs = {}
                if model.config.model_type == "qwen3":
                    template_kwargs["enable_thinking"] = thinking
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    **template_kwargs)
            else:
                prompt = content
            examples.append((index, example, prompt))

    jobs = [(index, repeat_offset + repeat, example, prompt)
            for index, example, prompt in examples for repeat in range(repeats)]
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    max_total = min(dataset2max_length[dataset],
                    int(model.config.max_position_embeddings))
    started = time.time()
    torch.cuda.reset_peak_memory_stats()

    def generate_batch(batch, batch_seed):
        prompts = [item[3] for item in batch]
        encoded = tokenizer(prompts, padding=True,
                            return_tensors="pt").to(device)
        prompt_width = encoded.input_ids.shape[-1]
        allowed_new = max_total - prompt_width
        if max_new_tokens is not None:
            allowed_new = min(allowed_new, max_new_tokens)
        if allowed_new <= 0:
            raise ValueError(
                f"prompt length {prompt_width} exhausts context {max_total}")
        if cache_clear_func is not None:
            cache_clear_func()
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        extra_generation_kwargs = generation_kwargs() if callable(generation_kwargs) else (generation_kwargs or {})
        generated = model.generate(
            **encoded, max_new_tokens=allowed_new, do_sample=True,
            temperature=0.6, top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
            **extra_generation_kwargs)
        new_tokens = generated[:, prompt_width:]
        outputs = tokenizer.batch_decode(new_tokens,
                                         skip_special_tokens=True)
        prefill_lengths = encoded.attention_mask.sum(dim=1).tolist()
        records = []
        for row, output in enumerate(outputs):
            output_tokens = int(
                (new_tokens[row] != tokenizer.pad_token_id).sum().item())
            records.append((batch[row], output,
                            int(prefill_lengths[row]), output_tokens))
        return records

    with open(save_path, "w", encoding="utf-8") as fout:
        for offset in tqdm(range(0, len(jobs), batch_size),
                           desc=f"{dataset} avg@{repeats}"):
            batch = jobs[offset:offset + batch_size]
            # Each avg@k repeat is launched as a separate Slurm shard. Include
            # repeat_offset in the RNG seed so those shards are independent
            # rather than byte-for-byte copies of repeat 0.
            batch_seed = seed + repeat_offset * 1_000_003 + offset
            generated_records = generate_batch(batch, batch_seed)

            for item, output, prefill_tokens, output_tokens in generated_records:
                index, repeat, example, prompt = item
                record = dict(example)
                record.update({
                    "index": index, "repeat": repeat, "prompt": prompt,
                    "output": output,
                    "prefill_tokens": prefill_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": prefill_tokens + output_tokens,
                })
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()

    stats = {
        "dataset": dataset, "examples": len(examples), "repeats": repeats,
        "generations": len(jobs),
        "elapsed_seconds": round(time.time() - started, 3),
        "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "save_path": save_path,
    }
    print("MATH_EVAL_STATS " + json.dumps(stats, sort_keys=True))
    return stats
