# DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs

<h5 align="center">

[![arXiv](https://img.shields.io/badge/DuQuant-2406.01721-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2406.01721)
[![Website](https://img.shields.io/badge/🎤%20Project-Website-blue)](https://duquant.github.io)
[![License](https://img.shields.io/badge/⚖️%20Code%20License-MIT-yellow)](https://github.com/Hsu1023/DuQuant/blob/main/LICENSE)
 <br>

</h5>

Welcome to the official code repository for "[DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs **(NeurIPS 2024, Oral)**](https://arxiv.org/abs/2406.01721)".

🔍 For more details, please refer to the project page: [https://duquant.github.io/](https://duquant.github.io/).


## 📰 News
* [2024/09/26] 🌟 Our DuQuant paper has been accepted for a Oral presentation at NeurIPS 2024 (only top 1% out of 15,671 submissions)! 🎉 Cheers!
* [2024/09/06] 🔥 We release the code!
* [2024/06/03] 🚀 Our paper is available on arXiv!


## 👀 Introduction
![duquant](imgs/duquant.png)

- We firstly identify **Massive Outliers** existence at the **down_proj** layer of FFN module in recent LLMs.
- DuQuant proposes to use **Rotation transformation** and **Permutation transformation** to effectively eliminate both massive and normal outliers.
- DuQuant establishs new **state-of-the-art** baselines for 4-bit weight-activation quantization across various model types and downstream tasks.



## 🔧 Installation
```bash
conda create -n duquant python=3.10 -y
conda activate duquant
git clone https://github.com/Hsu1023/DuQuant.git
pip install --upgrade pip 
pip install -r requirements.txt
```

## ⚙️ Usage
### 1. Preprocessing
```bash
python get_rot.py # need to be run only once for all models
python generate_act_scale_shift.py --model PATH_OF_MODEL # need to be run only once for each model (path can be hugging-face hub path or relative path)
```

### 2. Quantization
The bash script for `DuQuant` can be found in `run.sh`. You can choose the model to be quantized by providing model path after `--model` order. To evaluate `DuQuant + lwc` method, you can run `run_lwc.sh` script. In addition, you can add `--save_dir` to save the quantized models, and use `--resume` to reload the saved models. 


#### Explanation of arguments:
- `--model`: the local model path or huggingface format.
- `--wbits`: weight quantization bits.
- `--abits`: activation quantization bits.
- `--block_size`: the block size of rotation matrices.
- `--max_rotation_step`: the max greedy search steps of rotation transformation.
- `--permutation_times`: the time of permutation transformation.
- `--swc`: the ratio of weight clipping (enable without LWC operation).
- `--lac`: the ratio of activation clipping.
- `--lwc`: activate the Learnable Weight Clipping (LWC).
- `--epochs`: the training epochs of LWC.
- `--resume`: loading pre-trained DuQuant parameters.
- `--multigpu`: to inference larger network on multiple GPUs.
- `--save_dir`: saving the quantization model for further exploration.
- `--eval_ppl`: evaluating the perplexity of quantized models.
- `--tasks`: evaluating on the zero-shot tasks.
- `--eval_mmlu`: evaluating on the MMLU benchmarks.
- `--mmlu_data_dir`: data path of the MMLU benchmarks.
- `--eval_mtbench`: evaluating on the MT-Bench.


### 3. Model Zoo

Currently, we support LLaMA series (LLaMA 1, 2 and 3), Vicuna series, and Mistral models. 

| Models      | 7B/8B | 13B  | 30B  | 65B/70B |
| ----------- | ----- | ---- | ---- | ------- |
| LLaMA1      | ✅     | ✅    | ✅    | ✅       |
| LLaMA2      | ✅     | ✅    | ---  | ✅       |
| LLaMA3      | ✅     | ---  | ---  | ✅       |
| Vicuna-v1.5 | ✅     | ✅    | ---  | ---     |
| Mistral     | ✅     | ---  | ---  | ---     |

## ⚡ Fast KV-quant evaluation (Qwen3)

A faster eval/decode path for the 2-bit K/V cache quantization in `models/int_Qwen3_layer.py`.
Calibration is unchanged; the fast path is switched on after calibration (or `--resume`).

| Piece | File | Effect | Numerics vs. reference |
|---|---|---|---|
| Skip no-op activation quantizers | `quantize/int_linear.py` | fewer kernels | bit-identical |
| Transform only the new tokens' K/V (cache keeps restored K/V) | `models/int_Qwen3_layer.py` | decode O(1) instead of re-transforming the whole cache | bit-identical |
| Fused Triton 2-bit K/V fake quant | `quantize/kv_quant_triton.py` | 1 kernel instead of ~20 (incl. a sort), 5–17x per call | bit-identical |
| SDPA attention | `models/int_Qwen3_layer.py` | faster prefill | fp16 rounding only |
| GQA decode attention (`gqa_decode="matmul"`) | `models/int_Qwen3_layer.py` | no `repeat_kv` copy of the cache; 32K-context step 101 → 32 ms | fp16 rounding only |
| CUDA-graph decoder (static cache, length buckets, batched sampling) | `quantize/graph_decode.py` | removes launch overhead, ~2x decode | same kernels as eager |

**Decode RoPE fix.** The reference Qwen3 layer caches pre-RoPE keys and, while decoding, rotates the
*whole* cache with the current position's cos/sin, so all cached keys share one position.
Prefill/PPL is unaffected, but generation degenerates (GSM8K 0/24 vs 95 for FP16 in our test).
`fix_decode_rope=True` (`--fix_decode_rope`) rotates new keys with their own positions and caches
post-RoPE keys (GSM8K 86/100 non-thinking; 93% on finished thinking-mode samples). It is off by
default to keep the reference behaviour; **turn it on for any generation task.**

### With `main.py`
```bash
python main.py ... --fix_decode_rope --gqa_decode matmul
#   --no_fast_eval     reference (slow) path
#   --eager_attn       eager attention instead of SDPA
#   --no_fused_quant   PyTorch K/V quantizer instead of the Triton kernel
```

### From Python
```python
from quantize.fast_eval import enable_fast_eval
from quantize.graph_decode import GraphDecoder

# after duquant(...) calibration, model on GPU
enable_fast_eval(model, fix_decode_rope=True, fused_quant=True, gqa_decode="matmul")

# CUDA-graph decoding: batch_size samples of one prompt decoded together
dec = GraphDecoder(model, max_cache_len=32768, batch_size=4)
rows = dec.generate_batch(input_ids, max_new_tokens=32768 - input_ids.shape[1],
                          eos_token_id=[151645, 151643], do_sample=True,
                          temperature=0.6, top_k=20, top_p=0.95)   # list of 4 token lists
# batch_size=1: dec.generate(input_ids, max_new_tokens=..., eos_token_id=...) -> 1-D tensor
```
Plain `model.generate()` / PPL evaluation also use the fast path once `enable_fast_eval` is called.

### Speed (Qwen3-8B, 2-bit KV, one 48 GB GPU)
| | decode tok/s (short ctx) | step @ 32K ctx |
|---|---|---|
| reference code | ~8.7 | — (re-transforms the whole cache every step) |
| fast path, HF `generate` | 14.6 | 101 ms |
| + fused Triton quant | 18.1 | — |
| + CUDA graph | 35–41 | 101 ms |
| + GQA decode (`matmul`) | 41 | 32 ms |
| + batch 4 (same prompt) | 4 × 37.5 | 48 ms |

Check the kernel: `python tests/test_kv_quant_triton.py` (bit-exactness against the PyTorch quantizer + timing).

Notes: Qwen3 layer only; `GraphDecoder` decodes one prompt at a time (its batch rows are samples of
that prompt); this is still *fake* quantization (the cache holds dequantized fp16), so it measures
accuracy and speed of the algorithm, not memory savings.

## 📜 Result

- DuQuant achieves SoTA performance in PPL evaluation under W4A4 quantization.
![ppl](imgs/ppl.png)

- DuQuant showcases robustness towards LLaMA3-8B quantization.
![llama3](imgs/llama3.png)


## 📂 Contact
For immediate queries or further information, please open an issue or contact <xuhb20@mails.tsinghua.edu.cn> or <haokun.lin@cripac.ia.ac.cn>.

## 🙏 Acknowledgement
This repo is built upon the following projects:

* [OmniQuant](https://github.com/OpenGVLab/OmniQuant)
* [IntactKV](https://github.com/ruikangliu/IntactKV)
* [EAGLE](https://github.com/SafeAILab/EAGLE)
* [FastChat](https://github.com/lm-sys/FastChat)

We thank the authors for their code.

## 📝 Citation
We kindly request that you cite our work if you utilize the code or reference our findings in your research:
<!-- Please cite our work if you use our code or discuss our findings in your own research: -->
```
@article{lin2024duquant,
  title={DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs},
  author={Lin, Haokun and Xu, Haobo and Wu, Yichen and Cui, Jingzhi and Zhang, Yingtao and Mou, Linzhan and Song, Linqi and Sun, Zhenan and Wei, Ying},
  journal={arXiv preprint arXiv:2406.01721},
  year={2024}
}
