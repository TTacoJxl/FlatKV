"""Full-precision recent-token window for fake-quantized KV caches.

The HF ``DynamicCache.update`` returns the cache's own storage tensor, so the
attention layers must never write into it: doing so silently replaces the
stored 2-bit K/V with full-precision values for every decoded token.

This helper keeps the cache strictly quantized and, per layer, a small side
buffer with the unquantized (post-RoPE) K/V of the ``R`` most recent tokens.
Only the tensors handed to attention are patched with that buffer, matching
the full-precision residual window that KIVI/VecInfer keep.

``R = args.kv_residual_length``:
  * 0   - every cached token, including the current one, is 2-bit.
  * 1   - only the current decode token is full precision (the behaviour the
          original code intended).
  * 128 - comparable to KIVI's / VecInfer's 128-token residual window.
Prefill attention always uses the unquantized K/V, as in KIVI.
"""

import torch


def residual_length(module) -> int:
    return max(0, int(getattr(module.args, "kv_residual_length", 1) or 0))


def kv_for_attention(module, key_cache, value_cache, key_ori, value_ori):
    """Return the K/V tensors to use for attention.

    key_cache / value_cache: tensors returned by the cache update (quantized,
        whole history including the tokens of this forward). Never modified.
    key_ori / value_ori: unquantized post-RoPE K/V of this forward's tokens,
        shape [bsz, kv_heads, q_len, head_dim].
    """
    window = residual_length(module)
    if key_ori.shape[2] > 1:
        # Prefill: attention on full-precision K/V; start a fresh window.
        if window > 0:
            module._res_k = key_ori[:, :, -window:, :].clone()
            module._res_v = value_ori[:, :, -window:, :].clone()
        else:
            module._res_k = module._res_v = None
        return key_ori, value_ori

    if key_cache is None:  # no cache object: nothing was quantized/stored
        return key_ori, value_ori
    if window == 0:
        return key_cache, value_cache

    res_k = getattr(module, "_res_k", None)
    res_v = getattr(module, "_res_v", None)
    if res_k is None:
        res_k, res_v = key_ori, value_ori
    else:
        res_k = torch.cat((res_k, key_ori), dim=2)[:, :, -window:, :]
        res_v = torch.cat((res_v, value_ori), dim=2)[:, :, -window:, :]
    module._res_k, module._res_v = res_k, res_v

    r = res_k.shape[2]
    key_states = torch.cat((key_cache[:, :, :-r, :], res_k), dim=2)
    value_states = torch.cat((value_cache[:, :, :-r, :], res_v), dim=2)
    return key_states, value_states
