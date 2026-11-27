"""Switch a calibrated model to the fast evaluation path.

Call once after quantization/calibration (or after --resume) and before
evaluation. Calibration itself is untouched.

    enable_fast_eval(model)                  # defaults: sdpa on, legacy decode RoPE
    enable_fast_eval(model, enable=False)    # back to the reference code path

fused_quant=True replaces the 2-bit K/V fake quantizer with a bit-exact Triton
kernel (quantize/kv_quant_triton.py) when its configuration is supported.
gqa_decode=True computes decode-step attention per kv head (no repeat_kv copy
of the cache); mathematically identical, but fp16 rounding differs slightly.
"""
import torch

from quantize.int_linear import QuantLinear


@torch.no_grad()
def enable_fast_eval(model, enable=True, sdpa=True, fix_decode_rope=False,
                     exact_transform=True, fused_quant=True, gqa_decode=False, kv_bypass=False,
                     kv_window=0, kv_sink=0):
    """kv_bypass=True: no K/V quantization at all (FP16 baseline on the same fast decode path)."""
    n_linear_skipped, n_attn = 0, 0
    for module in model.modules():
        if isinstance(module, QuantLinear):
            n_linear_skipped += int(module.prepare_fast_eval(enable=enable))
        elif hasattr(module, "prepare_fast_eval"):
            n_attn += int(module.prepare_fast_eval(
                enable=enable, sdpa=sdpa, fix_decode_rope=fix_decode_rope,
                exact_transform=exact_transform, fused_quant=fused_quant,
                gqa_decode=gqa_decode, kv_bypass=kv_bypass, kv_window=kv_window, kv_sink=kv_sink))
    n_fused = sum(int(getattr(m, "fused_quant", False)) for m in model.modules()
                  if hasattr(m, "prepare_fast_eval") and not isinstance(m, QuantLinear))
    return {"linear_act_quant_skipped": n_linear_skipped,
            "attention_fast_path": n_attn, "fused_kv_quant": n_fused}
