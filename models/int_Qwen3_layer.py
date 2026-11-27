import torch
from torch import nn
from typing import Optional, Tuple, List
from quantize.int_linear import QuantLinear
from quantize.int_matmul import QuantMatMul, QuantMatMul_OV
import torch.nn.functional as F
from quantize.du_norm import DuQwenRMSNorm             
from collections import OrderedDict
import math


from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb,Qwen3RMSNorm,repeat_kv
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.activations import ACT2FN
import pdb
import copy
from models.transformation import *
from utils import get_rot, exchange_row_col, get_hadamard
from quantize.quantizer_v import UniformAffineQuantizer_duquant_k, UniformAffineQuantizer_duquant_v
import time


class QuantQwenMLP(nn.Module):
    def __init__(
        self,
        org_module: nn.Module,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        args=None,
    ):
        super().__init__()
        
        self.gate_proj = QuantLinear(org_module.gate_proj,
                                           args.gate_weight_quant_params,
                                           args.gate_act_quant_params)
        self.down_proj = QuantLinear(org_module.down_proj,
                                           args.down_weight_quant_params,
                                           args.down_act_quant_params)
        self.up_proj = QuantLinear(org_module.up_proj,
                                           args.up_weight_quant_params,
                                           args.up_act_quant_params)
        self.act_fn = ACT2FN[hidden_act]
        self.init_duquant_params = torch.tensor(0) if args.gate_weight_quant_params['quant_method'] == 'duquant' else torch.tensor(1)

    def forward(self, x):
        if not self.init_duquant_params:
            self.init_duquant_params = torch.tensor(1)
            act = self.act_fn(self.gate_proj(x))
            self.up_proj.copy_quantizers_duquant_params(self.gate_proj)
            mul = act * self.up_proj(x)
            return self.down_proj(mul)
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class QuantQwenAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""
    num_of_samples = -1
    num_of_global_layer = 0

    @classmethod
    def get_sample_num(cls):
        cls.num_of_global_layer += 1
        cls.num_of_samples = (cls.num_of_global_layer - 1) // 36
        return cls.num_of_samples, cls.num_of_global_layer

    def __init__(self, 
                 org_module: nn.Module,
                 config: Qwen3Config,
                 args=None,
                 layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.args = args

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )

        self.k_proj = QuantLinear(
            org_module.k_proj,
            args.k_weight_quant_params,
            args.k_act_quant_params,
        )
        self.v_proj = QuantLinear(
            org_module.v_proj,
            args.v_weight_quant_params,
            args.v_act_quant_params,
        )
        self.q_proj = QuantLinear(
            org_module.q_proj,
            args.q_weight_quant_params,
            args.q_act_quant_params,
        )
        self.o_proj = QuantLinear(
            org_module.o_proj, args.o_weight_quant_params, args.o_act_quant_params
        )
        self.qkt_matmul = QuantMatMul(
            args.q_quant_params, args.k_quant_params, matmul_func=torch.matmul, rotate=None
        )
        self.pv_matmul = QuantMatMul_OV(
            args.p_quant_params, args.v_quant_params, matmul_func=torch.matmul, rotate=None
        )
        self.duquant_k_quantizer = UniformAffineQuantizer_duquant_k(**args.k_quant_params, rotate=True)
        self.duquant_v_quantizer = UniformAffineQuantizer_duquant_v(**args.v_quant_params, rotate=True)

        self.use_weight_quant = False
        self.use_act_quant = False
        self.init_duquant_params = torch.tensor(0) if args.gate_weight_quant_params['quant_method'] == 'duquant' else torch.tensor(1)
        self.is_eval1 = torch.tensor(0)
        self.is_eval2 = torch.tensor(0)
        self.key_mean = torch.tensor(0)
        # Qwen3 has per-head Q/K RMSNorm; Llama-architecture models (e.g. DeepSeek-R1-Distill-Llama) do not.
        if hasattr(org_module, "q_norm"):
            self.q_norm = DuQwenRMSNorm(org_module.q_norm,eps=org_module.q_norm.variance_epsilon)
            self.k_norm = DuQwenRMSNorm(org_module.k_norm,eps=org_module.k_norm.variance_epsilon)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        # ---- fast eval path (see prepare_fast_eval / _fast_forward) ----
        self.fast_eval = False
        self.fast_sdpa = True
        self.fix_decode_rope = False
        self.exact_transform = True
        self.fused_quant = False
        self.gqa_decode = False
        self.kv_bypass = False  # FP16 baseline: skip K/V centring / rotation / quantization
        # KIVI / VecInfer-style full-precision tokens (decode attention only; the cache stays 2-bit):
        #   kv_sink   first N tokens
        #   kv_window flush-style recent window of R tokens including the sinks: recent tokens are
        #             grouped in aligned blocks of W = R - N positions (starting at N) and the block
        #             holding the current token is FP16, i.e. 1..W recent tokens, as in VecInfer's
        #             residual cache that is quantized whenever it fills up.
        # Prefill attention then uses the unquantized K/V (as KIVI / VecInfer do).
        self.kv_window = 0
        self.kv_sink = 0
        self.kv_limit = None   # set by GraphDecoder: attend only to the first kv_limit static-cache slots
        self._fast_mats = None
        # K channel centre: "midrange" ((max+min)/2, original code) or "mean" (paper Eq. 2)
        self.key_center = getattr(args, "key_center", "midrange") if args is not None else "midrange"

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    # ------------------------------------------------------------------
    # Fast eval path
    #
    # The K/V pipeline of the reference forward() is, per token row x:
    #     x -> T (rotation + permutation, a fixed linear map) -> fake-quant
    #       -> T^-1 -> (+ key_mean for K)
    # Every step is token-local, but the reference applies T^-1 (and the
    # key_mean add) to the *whole* cache at every decoding step, which makes
    # decoding O(L^2). Here T and T^-1 are materialised once as dense
    # matrices (by pushing the identity through the original
    # init_duquant_reorder, so they are exactly the maps the reference
    # applies) and only the new tokens are transformed; the cache then holds
    # already-restored K/V.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def prepare_fast_eval(self, enable=True, sdpa=True, fix_decode_rope=False, exact_transform=True,
                          fused_quant=True, gqa_decode=False, kv_bypass=False, kv_window=0, kv_sink=0):
        self.fast_eval = False
        self.kv_bypass = kv_bypass
        self.kv_window, self.kv_sink = int(kv_window), int(kv_sink)
        if self.kv_window and self.kv_window <= self.kv_sink:
            raise ValueError("kv_window must exceed kv_sink")
        if (self.kv_window or self.kv_sink) and not fix_decode_rope:
            raise ValueError("kv_window / kv_sink need fix_decode_rope=True")
        self._fast_mats = None
        self.fused_quant = False
        if not enable:
            return False
        for q in (self.duquant_k_quantizer, self.duquant_v_quantizer):
            if hasattr(q, 'smooth_scales') or q.let_s is not None:
                raise RuntimeError("fast eval: smooth_scales/let_s on the K/V quantizer is not supported")
            if q.quant_method != 'duquant' or q.rotate is not True:
                raise RuntimeError("fast eval: expected duquant K/V quantizers with rotate=True")
            if q.dynamic_method not in ("per_token", "per_channel"):
                raise RuntimeError("fast eval: unsupported dynamic_method %s" % q.dynamic_method)
            if not torch.is_tensor(q.R) or q.permutation_list is None:
                raise RuntimeError("fast eval: K/V rotations are not calibrated yet")
        if not (bool(self.is_eval1) and bool(self.is_eval2)):
            raise RuntimeError("fast eval: call register_duquant_params() (calibration) first")
        self.fast_sdpa = sdpa
        self.fix_decode_rope = fix_decode_rope
        self.exact_transform = exact_transform
        self.gqa_decode = gqa_decode
        if fused_quant:
            try:
                from quantize.kv_quant_triton import fused_supported
                self.fused_quant = all(m.use_act_quant and fused_supported(m.x2_quantizer)
                                       for m in (self.qkt_matmul, self.pv_matmul))
            except ImportError:
                self.fused_quant = False
        self.fast_eval = True
        return True

    def _quant_kv(self, matmul, x):
        """2-bit fake quant of K or V, shaped (bsz, kvh, q_len, hd) as quant_x2 expects."""
        if self.fused_quant and x.is_cuda and x.dtype == torch.float16:
            from quantize.kv_quant_triton import kv_fake_quant
            return kv_fake_quant(x, matmul.x2_quantizer)
        return matmul.quant_x2(x)

    @torch.no_grad()
    def _build_fast_mats(self, device):
        dim = self.num_key_value_heads * self.head_dim
        one = torch.tensor(1)
        mats = {}
        for name, q in (("k", self.duquant_k_quantizer), ("v", self.duquant_v_quantizer)):
            eye = torch.eye(dim, device=device, dtype=torch.float32)
            fwd = q.init_duquant_reorder(eye.clone(), is_eval=one, init_rotation=False)
            inv = q.init_duquant_reorder(eye.clone(), is_eval=one, init_rotation=True)
            mats[name] = (fwd.reshape(dim, dim).contiguous(), inv.reshape(dim, dim).contiguous())
        self._fast_mats = (device, mats)
        return mats

    @staticmethod
    def _apply_mat(x, mat):
        return torch.matmul(x.float(), mat).to(x.dtype)

    # ---- full-precision sink / recent-window tokens -------------------------------------------
    def _fp_prefill(self, k_fp, v_fp):
        B, H, P, D = k_fp.shape
        N, R = self.kv_sink, self.kv_window
        # stable buffers (re-used across prompts so a captured decode graph keeps seeing them)
        def buf(name, n):
            t = getattr(self, name, None)
            if not (torch.is_tensor(t) and t.shape == (B, H, n, D) and t.device == k_fp.device and t.dtype == k_fp.dtype):
                t = k_fp.new_zeros(B, H, n, D); setattr(self, name, t)
            t.zero_()
            return t
        if N:
            n = min(N, P)
            buf("_sink_k", N)[:, :, :n] = k_fp[:, :, :n]
            buf("_sink_v", N)[:, :, :n] = v_fp[:, :, :n]
        if R:
            W = R - N
            start = N + max(P - 1 - N, 0) // W * W if P > N else P
            buf("_ring_k", W)[:, :, :P - start] = k_fp[:, :, start:]
            buf("_ring_v", W)[:, :, :P - start] = v_fp[:, :, start:]
        # reference path: all unquantized K/V
        self._shadow_k, self._shadow_v = k_fp, v_fp

    def _fp_positions(self, L, t):
        """bool [L]: positions < L that are FP16 when the current token is at position t (tensor)."""
        pos = torch.arange(L, device=t.device)
        N, R = self.kv_sink, self.kv_window
        fp = pos < N
        if R:
            W = R - N
            blk_start = t - (t - N) % W
            fp = fp | (pos >= blk_start)
        return fp

    def _fp_reference(self, key_c, value_c, k_fp, v_fp, cache_position):
        """Simple definition (DynamicCache, eager): K/V = cache, with the FP16 positions taken from
        a full unquantized shadow copy. Used to check _fp_decode_attn."""
        self._shadow_k = torch.cat([self._shadow_k, k_fp], dim=2)
        self._shadow_v = torch.cat([self._shadow_v, v_fp], dim=2)
        L = key_c.shape[2]
        assert self._shadow_k.shape[2] == L, "reference FP16 path needs a DynamicCache"
        fp = self._fp_positions(L, cache_position[-1])[None, None, :, None]
        return torch.where(fp, self._shadow_k, key_c), torch.where(fp, self._shadow_v, value_c)

    def _fp_decode_attn(self, q, key_c, value_c, mask, k_fp, v_fp, cache_position):
        """Decode attention (GQA, CUDA-graph safe): quantized cache positions that are FP16 are
        masked out and replaced by the sink buffer and the recent-block ring buffer."""
        N, R = self.kv_sink, self.kv_window
        t = cache_position[-1:]
        scale = 1.0 / math.sqrt(q.shape[-1])
        L = key_c.shape[2]
        sc = torch.matmul(q, key_c.transpose(2, 3)) * scale
        if mask is not None:
            sc = sc + mask
        sc = sc.float().masked_fill(self._fp_positions(L, t), float("-inf"))
        parts, vals = [sc], [value_c]
        if N:
            parts.append((torch.matmul(q, self._sink_k.transpose(2, 3)) * scale).float())
            vals.append(self._sink_v)
        if R:
            W = R - N
            slot = (t - N) % W
            self._ring_k.index_copy_(2, slot, k_fp)
            self._ring_v.index_copy_(2, slot, v_fp)
            sr = (torch.matmul(q, self._ring_k.transpose(2, 3)) * scale).float()
            sr = sr.masked_fill(torch.arange(W, device=t.device) > slot, float("-inf"))
            parts.append(sr); vals.append(self._ring_v)
        probs = torch.softmax(torch.cat(parts, dim=-1), dim=-1).to(value_c.dtype)
        out, o = 0, 0
        for v in vals:
            n = v.shape[2]
            out = out + torch.matmul(probs[..., o:o + n], v)
            o += n
        return out

    def _fast_forward(self, hidden_states, attention_mask, past_key_value,
                      output_attentions, cache_position, position_embeddings):
        bsz, q_len, _ = hidden_states.size()
        shape = hidden_states.shape
        kvh, hd = self.num_key_value_heads, self.head_dim

        if not self.exact_transform:
            if self._fast_mats is None or self._fast_mats[0] != hidden_states.device:
                mats = self._build_fast_mats(hidden_states.device)
            else:
                mats = self._fast_mats[1]
            Tk, Tk_inv = mats["k"]
            Tv, Tv_inv = mats["v"]

        query_states = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, hd)).view(shape)
        key_states = self.k_norm(self.k_proj(hidden_states).view(bsz, q_len, kvh, hd)).view(bsz, q_len, -1)
        value_states = self.v_proj(hidden_states)
        cos, sin = position_embeddings

        k_fp, v_fp = key_states, value_states   # unquantized (pre-RoPE) K/V of the new tokens
        if self.kv_bypass:
            # FP16 baseline: K/V go to the cache unquantized
            k, v = key_states, value_states
        else:
            # channel-wise centre (computed at prefill, reused while decoding)
            if q_len > 1:
                if self.key_center == "mean":
                    km = key_states.mean(dim=-2)
                else:
                    km = (torch.amax(key_states, dim=-2) + torch.amin(key_states, dim=-2)) / 2
                # keep a stable buffer so a captured CUDA graph (decode) sees each new prompt's centre
                if torch.is_tensor(self.key_mean) and self.key_mean.shape == km.shape \
                        and self.key_mean.device == km.device and self.key_mean.dtype == km.dtype:
                    self.key_mean.copy_(km)
                else:
                    self.key_mean = km
            key_mean = self.key_mean.unsqueeze(1)

            self.__class__.get_sample_num()

            # transform -> fake-quant -> inverse transform, new tokens only
            if self.exact_transform:
                # same op sequence / dtype as the reference (bit-compatible)
                kq, vq = self.duquant_k_quantizer, self.duquant_v_quantizer
                k = kq.init_duquant_reorder(key_states - key_mean, is_eval=True, init_rotation=False)
                v = vq.init_duquant_reorder(value_states, is_eval=True, init_rotation=False)
            else:
                k = self._apply_mat(key_states - key_mean, Tk)
                v = self._apply_mat(value_states, Tv)
            k = self._quant_kv(self.qkt_matmul, k.reshape(bsz, kvh, q_len, hd)).reshape(bsz, q_len, -1)
            v = self._quant_kv(self.pv_matmul, v.reshape(bsz, kvh, q_len, hd)).reshape(bsz, q_len, -1)
            if self.exact_transform:
                k = kq.init_duquant_reorder(k.reshape(bsz * q_len, -1), is_eval=True, init_rotation=True)
                v = vq.init_duquant_reorder(v.reshape(bsz * q_len, -1), is_eval=True, init_rotation=True)
                k = k.reshape(bsz, q_len, -1) + key_mean
                v = v.reshape(bsz, q_len, -1)
            else:
                k = self._apply_mat(k, Tk_inv) + key_mean
                v = self._apply_mat(v, Tv_inv)

        query_states = query_states.view(bsz, q_len, self.num_heads, hd).transpose(1, 2)
        key_states = k.view(bsz, q_len, kvh, hd).transpose(1, 2)
        value_states = v.view(bsz, q_len, kvh, hd).transpose(1, 2)

        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        fp_tokens = False
        if self.fix_decode_rope:
            # standard: rotate new tokens with their own positions, cache post-RoPE K
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            if past_key_value is not None:
                key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
                if self.kv_limit is not None:
                    key_states = key_states[:, :, :self.kv_limit]
                    value_states = value_states[:, :, :self.kv_limit]
            fp_tokens = (self.kv_window or self.kv_sink) and not self.kv_bypass and past_key_value is not None
            if fp_tokens:
                k_fp = k_fp.view(bsz, q_len, kvh, hd).transpose(1, 2)
                v_fp = v_fp.view(bsz, q_len, kvh, hd).transpose(1, 2)
                _, k_fp = apply_rotary_pos_emb(k_fp, k_fp, cos, sin)
                if q_len > 1:
                    # prefill (from position 0): attention on the unquantized K/V, remember the FP16 tokens
                    self._fp_prefill(k_fp, v_fp)
                    key_states, value_states = k_fp, v_fp
        else:
            # reference behaviour: cache pre-RoPE K and rotate the whole cache with
            # the cos/sin of the *current* positions (see notes in the PR/README)
            if past_key_value is not None:
                key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
                if self.kv_limit is not None:
                    key_states = key_states[:, :, :self.kv_limit]
                    value_states = value_states[:, :, :self.kv_limit]
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        kv_len = key_states.shape[-2]
        mask = attention_mask[:, :, :, :kv_len] if attention_mask is not None else None

        attn_weights = None
        if self.gqa_decode and self.fast_sdpa and not output_attentions and q_len == 1 \
                and (mask is None or mask.shape[1] == 1):
            # decode: query heads g*n_rep .. g*n_rep+n_rep-1 share kv head g (as in repeat_kv), so
            # treat them as n_rep query rows of kv head g -- no repeat_kv copy of the whole cache.
            n_rep = self.num_key_value_groups
            if mask is not None and mask.dtype != query_states.dtype:
                mask = mask.to(query_states.dtype)
            q = query_states.reshape(bsz, kvh, n_rep, hd)
            if fp_tokens:
                attn_output = self._fp_decode_attn(q, key_states, value_states, mask, k_fp, v_fp, cache_position)
            elif self.gqa_decode == "matmul":
                # batched GEMMs parallelise over the kv length (SDPA's kernel only gets bsz*kvh blocks)
                scores = torch.matmul(q, key_states.transpose(2, 3)) * (1.0 / math.sqrt(hd))
                if mask is not None:
                    scores = scores + mask
                probs = torch.softmax(scores.float(), dim=-1).to(value_states.dtype)
                attn_output = torch.matmul(probs, value_states)
            else:
                attn_output = F.scaled_dot_product_attention(q, key_states, value_states, attn_mask=mask)
            attn_output = attn_output.reshape(bsz, self.num_heads, 1, hd)
            attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, self.hidden_size)
            return self.o_proj(attn_output), None, past_key_value

        if fp_tokens and q_len == 1:
            # reference decode: FP16 positions taken from an unquantized shadow copy of the K/V
            key_states, value_states = self._fp_reference(key_states, value_states, k_fp, v_fp, cache_position)
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        if self.fast_sdpa and not output_attentions:
            if mask is not None and mask.dtype != query_states.dtype:
                mask = mask.to(query_states.dtype)
            attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states, attn_mask=mask)
        else:
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(hd)
            if mask is not None:
                attn_weights = attn_weights + mask
                attn_weights = torch.max(attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min))
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        if not output_attentions:
            attn_weights = None
        return attn_output, attn_weights, past_key_value

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        cache_position = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if self.fast_eval:
            return self._fast_forward(hidden_states, attention_mask, past_key_value,
                                      output_attentions, cache_position, position_embeddings)
        bsz, q_len, _ = hidden_states.size()
        shape = hidden_states.shape

        query_states = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)).view(shape)
        # query_states = self.q_proj(hidden_states)
        if not self.init_duquant_params:
            self.k_proj.copy_quantizers_duquant_params(self.q_proj)
        key_states = self.k_norm(self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)).view(bsz, q_len, -1)
        # key_states = self.k_proj(hidden_states)
        if not self.init_duquant_params:
            self.v_proj.copy_quantizers_duquant_params(self.q_proj)
        value_states = self.v_proj(hidden_states)



        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

        cos, sin = position_embeddings

        # Duquant rotation for K
        if key_states.shape[1] > 1:
        #     self.key_mean = key_states.clone().mean(dim=-2)
            if self.key_center == "mean":   # paper Eq. (2)
                self.key_mean = key_states.mean(dim=-2)
            else:                           # default: mid-range
                key_max = torch.amax(key_states.clone(), dim=-2)
                key_min = torch.amin(key_states.clone(), dim=-2)
                self.key_mean = (key_max + key_min) / 2
            key_states = key_states - self.key_mean.unsqueeze(1)
        else:
            key_states = key_states - self.key_mean.unsqueeze(1)

        key_states = self.duquant_k_quantizer(key_states, is_eval=self.is_eval1, init_rotation=False)
        
        # v_mean = value_states.clone().mean()
        # value_states = value_states - v_mean
        value_states = self.duquant_v_quantizer(value_states, is_eval=self.is_eval2, init_rotation=False)

        sample_num, _ = self.__class__.get_sample_num()
        gen_figure = False
        if gen_figure:
            if self.layer_idx == 11 and sample_num == 82:
                torch.save(
                    key_states,
                    f'/data/Duquant_PreRoPE/save_tensors_kv/key_states_layer_{self.layer_idx}_sample_{sample_num}.pt'
                )

        # K quantization
        # query_states = self.qkt_matmul.quant_x1(query_states)
        key_states_shape = key_states.shape
        value_states_shape = value_states.shape
        key_states = key_states.view(bsz, self.num_key_value_heads, q_len, self.head_dim)
        key_states = self.qkt_matmul.quant_x2(key_states)
        key_states = key_states.view(key_states_shape)
        value_states = value_states.view(bsz, self.num_key_value_heads, q_len, self.head_dim)
        value_states = self.pv_matmul.quant_x2(value_states)
        value_states = value_states.view(value_states_shape)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # Inverse Duquant rotation for K
        key_states = self.duquant_k_quantizer(key_states, is_eval=self.is_eval1, init_rotation=True)
        value_states = self.duquant_v_quantizer(value_states, is_eval=self.is_eval2, init_rotation=True)


        key_states = key_states.view(bsz, -1, self.num_key_value_heads * self.head_dim)
        if key_states.shape[-2] > 1:
            key_states = key_states + self.key_mean.unsqueeze(1)
        else:      
            key_states = key_states + self.key_mean.unsqueeze(1)

        query_states = query_states.view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)


        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        
        attn_weights = self.qkt_matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)


        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            attention_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )

            attn_weights = attn_weights + attention_mask
            attn_weights = torch.max(attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min))

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        # attn_weights = self.pv_matmul.quant_x1(attn_weights)
        # value_states = self.pv_matmul.quant_x2(value_states)
        attn_output = self.pv_matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None
        
        self.init_duquant_params = torch.tensor(1)

        return attn_output, attn_weights, past_key_value
    
    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        # setting weight quantization here does not affect actual forward pass
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        for m in self.modules():
            if isinstance(m, (QuantLinear, QuantMatMul)):
                m.set_quant_state(weight_quant, act_quant)
                

class QuantQwenDecoderLayer(nn.Module):
    def __init__(self, 
                 config: Qwen3Config,
                 ori_layer,
                 args,
                 layer_idx:int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = QuantQwenAttention(
            org_module=ori_layer.self_attn,
            config=config,
            args=args,
            layer_idx=layer_idx,
            )
        self.mlp = QuantQwenMLP(
            org_module=ori_layer.mlp,
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            args=args,
        )
        self.input_layernorm = DuQwenRMSNorm(ori_layer.input_layernorm,eps=ori_layer.input_layernorm.variance_epsilon)
        self.post_attention_layernorm = DuQwenRMSNorm(ori_layer.post_attention_layernorm,eps=ori_layer.post_attention_layernorm.variance_epsilon)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] = None,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """
        residual = hidden_states
        
        hidden_states = self.input_layernorm(hidden_states)
        
        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states).half()
        
        hidden_states = self.mlp(hidden_states.to(self.mlp.up_proj.weight.device)).to(residual.device)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs        

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        # setting weight quantization here does not affect actual forward pass
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        names = []
        for name, m in self.named_modules():
            if isinstance(m, (QuantLinear, QuantMatMul)):
                names.append(name)
                m.set_quant_state(weight_quant, act_quant)
      
    def smooth_and_quant_temporary(self):
        if self.let:
            with torch.no_grad():
                for name, module in self.named_parameters():
                    if "smooth_scale" in name:
                        module.data = truncate_number(module)
            smooth_ln_fcs_temporary(self.input_layernorm,[self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj],
                                    self.qkv_smooth_scale,self.qkv_smooth_shift)
            smooth_ln_fcs_temporary(self.post_attention_layernorm,[self.mlp.up_proj,self.mlp.gate_proj],
                                    self.fc1_smooth_scale,self.fc1_smooth_shift)
            smooth_fc_fc_temporary(self.self_attn.v_proj,self.self_attn.o_proj,
                                self.out_smooth_scale, self.out_smooth_shift)
            smooth_q_k_temporary(self.self_attn.q_proj, self.self_attn.k_proj,
                                self.qkt_smooth_scale)
            self.mlp.down_proj.temp_weight = self.mlp.down_proj.weight
        else:
            for name, module in self.named_modules():
                if isinstance(module, QuantLinear):
                    module.temp_weight = module.weight
        # quant
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                if hasattr(module, "temp_weight"):
                    module.temp_weight = module.weight_quantizer(module.temp_weight)
                else:
                    module.temp_weight = module.weight_quantizer(module.weight)
                if not hasattr(module, "temp_bias"):
                    module.temp_bias = module.bias
                module.use_temporary_parameter=True

    def clear_temp_variable(self):
       for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                del module.temp_weight
                del module.temp_bias

    @torch.no_grad()
    def smooth_and_quant_inplace(self):
        if self.let:
            for name, module in self.named_parameters():
                if "smooth_scale" in name:
                    module.data = truncate_number(module)
            smooth_ln_fcs_inplace(self.input_layernorm,[self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj],
                                    self.qkv_smooth_scale,self.qkv_smooth_shift)
            smooth_ln_fcs_inplace(self.post_attention_layernorm,[self.mlp.up_proj,self.mlp.gate_proj],
                                    self.fc1_smooth_scale,self.fc1_smooth_shift)
            smooth_fc_fc_inplace(self.self_attn.v_proj,self.self_attn.o_proj,
                                self.out_smooth_scale, self.out_smooth_shift)
            smooth_q_k_inplace(self.self_attn.q_proj, self.self_attn.k_proj,
                                self.qkt_smooth_scale)
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                module.weight = module.weight_quantizer(module.weight)
                module.use_temporary_parameter=False

    def let_parameters(self, use_shift=True):
        params = []
        template = "smooth" if use_shift else "smooth_scale"
        for n, m in self.named_parameters():
            if n.find(template) > -1:
                params.append(m)
        return iter(params)  

    def lwc_parameters(self):
        params = []
        for n, m in self.named_parameters():
            if n.find('bound_factor') > -1:
                params.append(m)
        return iter(params)  

    def duquant_parameters(self, use_shift=True):
        params = []
        template = "smooth" if use_shift else "smooth_scale"
        for n, m in self.named_parameters():
            if n.find('bound_factor') > -1 or n.find(template) > -1:
                params.append(m)
        return iter(params)  
    
    def duquant_state_dict(self, destination=None, prefix='', keep_vars=False):
        if destination is None:
            destination = OrderedDict()
        for name, param in self.named_parameters():
            if name.find('smooth') > -1 or name.find('bound_factor') > -1:
                destination[prefix + name] = param if keep_vars else param.detach()
        return destination
    
    def register_scales_and_zeros(self):
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                module.weight_quantizer.register_scales_and_zeros()
    
    def register_duquant_params(self):        
        for name, module in self.named_modules():
            if isinstance(module, QuantQwenMLP) or isinstance(module, QuantQwenAttention):
                delattr(module, 'init_duquant_params')
                module.register_buffer('init_duquant_params', torch.tensor(1))
            if isinstance(module, QuantQwenAttention):
                delattr(module, 'is_eval1')
                module.register_buffer('is_eval1', torch.tensor(1))
                delattr(module, 'is_eval2')
                module.register_buffer('is_eval2', torch.tensor(1))
                module.duquant_k_quantizer.register_duquant_params()
                module.duquant_v_quantizer.register_duquant_params()
            if isinstance(module, QuantLinear):
                module.weight_quantizer.register_duquant_params()
                module.act_quantizer.register_duquant_params()
    
    def load_duquant_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('R') > -1 or k.find('permutation_list') > -1 or k.find('init_duquant_params') > -1:
                exec(f'self.{k} = v.to(device)')
    
    def load_smooth_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('smooth') > -1:
                # exec(f'self.{k} = v')
                self.register_parameter(k, torch.nn.Parameter(v.to(device), requires_grad=False))
    
    def load_post_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('post') > -1:
                # exec(f'self.{k} = v')
                rg = False if k.find('down') > -1 else True
                self.register_parameter(k, torch.nn.Parameter(v.to(device), requires_grad=rg))

    def load_lwc_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('bound_factor') > -1:
                v = torch.nn.Parameter(v.to(device))
                exec(f'self.{k} = v.to(device)')