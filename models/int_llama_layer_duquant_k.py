import torch
from torch import nn
from typing import Optional, Tuple, List
from quantize.int_linear import QuantLinear
from quantize.int_matmul import QuantMatMul
from quantize.int_matmul import QuantMatMul_OV
import torch.nn.functional as F
from quantize.du_norm import DuLlamaRMSNorm
from collections import OrderedDict
import math
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb, LlamaRMSNorm, repeat_kv
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.activations import ACT2FN
import pdb
import copy
from models.transformation import *
from quantize.quantizer_v import UniformAffineQuantizer_duquant_k, UniformAffineQuantizer_duquant_v
import time
from utils import get_rot, exchange_row_col, get_hadamard
from models.kv_residual import kv_for_attention



class QuantLlamaMLP(nn.Module):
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
        self.init_duquant_params = torch.tensor(
            0) if args.gate_weight_quant_params[
                'quant_method'] == 'duquant' else torch.tensor(1)

    def forward(self, x):
        if not self.init_duquant_params:
            self.init_duquant_params = torch.tensor(1)
            act = self.act_fn(self.gate_proj(x))
            self.up_proj.copy_quantizers_duquant_params(self.gate_proj)
            mul = act * self.up_proj(x)
            return self.down_proj(mul)
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class QuantLlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""
    num_of_samples = -1
    num_of_global_layer = 0

    @classmethod
    def get_sample_num(cls):
        cls.num_of_global_layer += 1
        cls.num_of_samples = (cls.num_of_global_layer - 1) // 32
        return cls.num_of_samples, cls.num_of_global_layer

    def __init__(self,
                 org_module: nn.Module,
                 config: LlamaConfig,
                 args=None,
                 layer_idx=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.layer_idx = layer_idx
        self.args = args

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads}).")

        # self.rotary_emb = copy.deepcopy(org_module.rotary_emb)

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
        self.o_proj = QuantLinear(org_module.o_proj,
                                  args.o_weight_quant_params,
                                  args.o_act_quant_params)
        self.qkt_matmul = QuantMatMul(args.q_quant_params,
                                      args.k_quant_params,
                                      matmul_func=torch.matmul,
                                      rotate=None)
        self.pv_matmul = QuantMatMul_OV(args.p_quant_params,
                                        args.v_quant_params,
                                        matmul_func=torch.matmul,
                                        rotate=None)
        self.duquant_k_quantizer = UniformAffineQuantizer_duquant_k(
            **args.k_quant_params, rotate=True)
        self.duquant_v_quantizer = UniformAffineQuantizer_duquant_v(**args.v_quant_params, rotate=True)

        self.use_weight_quant = False
        self.use_act_quant = False
        self.init_duquant_params = torch.tensor(
            0) if args.gate_weight_quant_params[
                'quant_method'] == 'duquant' else torch.tensor(1)
        self.is_eval1 = torch.tensor(0)
        self.is_eval2 = torch.tensor(0)
        self.key_mean = torch.tensor(1)
        self._km_used_idx = []

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads,
                           self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor],
               Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        if not self.init_duquant_params:
            self.k_proj.copy_quantizers_duquant_params(self.q_proj)
        key_states = self.k_proj(hidden_states)
        if not self.init_duquant_params:
            self.v_proj.copy_quantizers_duquant_params(self.q_proj)
        value_states = self.v_proj(hidden_states)

        kv_seq_len = key_states.shape[-2]
        
        if past_key_value is not None:
            if self.layer_idx is None:
                raise ValueError(
                    f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                    "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                    "with a layer index."
                )
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
        # cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        # cos, sin = self.rotary_emb(value_states, position_ids)
        cos, sin = position_embeddings


        key_states_ori = key_states.clone()
        value_states_ori = value_states.clone()


        if self.layer_idx != 0 and self.layer_idx != 1:

            if key_states.shape[1] > 1:
                # prefill 阶段计算 key_mean(attention-sink: 跳过前 4 个 token).
                # 为保证多 batch(left padding) 与 bs=1 结果一致, 必须排除 padding 位置:
                # 对每个样本仅使用其"真实序列第 4 个 token 之后的真实 token"求均值.
                # valid_pos[b]: 该样本每个位置是否为真实 token (True) 或 padding (False)
                if attention_mask is not None:
                    # HF 传入的 4D 加性 mask [bsz,1,q_len,kv_seq_len]; 取最后一个 query 行,
                    # 能看到所有历史 key, padding 的 key 列为极大负值.
                    neg_inf_half = torch.finfo(attention_mask.dtype).min / 2
                    valid_pos = attention_mask[:, 0, -1, :key_states.shape[1]] > neg_inf_half
                else:
                    valid_pos = torch.ones(
                        (bsz, key_states.shape[1]), dtype=torch.bool,
                        device=key_states.device)

                # 逐样本处理, 保证与 bs=1 逐条推理完全一致
                key_mean = key_states.new_zeros((bsz, key_states.shape[-1]))
                self._km_used_idx = []  # 记录每个样本参与去均值的位置, 供后续加回复用
                for b in range(bsz):
                    real_idx = torch.nonzero(valid_pos[b], as_tuple=False).squeeze(-1)
                    if real_idx.numel() > 4:
                        # 跳过该样本真实序列的前 4 个 token
                        used_idx = real_idx[4:]
                    else:
                        used_idx = real_idx
                    self._km_used_idx.append(used_idx)
                    if used_idx.numel() > 0:
                        km = key_states[b, used_idx, :].mean(dim=0)
                        key_mean[b] = km
                        key_states[b, used_idx, :] = key_states[b, used_idx, :] - km
                self.key_mean = key_mean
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
                    f'/mnt/jxl/data/DuQuant_PreRoPE/save_tensors_kv/DuQuant_key_states_layer_{self.layer_idx}_sample_{sample_num}.pt'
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

        # Inverse Duquant rotation for K
        key_states = self.duquant_k_quantizer(key_states, is_eval=self.is_eval1, init_rotation=True)
        value_states = self.duquant_v_quantizer(value_states, is_eval=self.is_eval2, init_rotation=True)

        if self.layer_idx != 0 and self.layer_idx != 1:
            key_states = key_states.view(bsz, -1, self.num_key_value_heads * self.head_dim)
            if key_states.shape[-2] > 1:
                # prefill: 用与去均值时相同的 used_idx 逐样本加回, 与 bs=1 一致
                for b in range(bsz):
                    used_idx = self._km_used_idx[b]
                    if used_idx.numel() > 0:
                        key_states[b, used_idx, :] = key_states[b, used_idx, :] + self.key_mean[b]
            else:
                key_states = key_states + self.key_mean.unsqueeze(1)


        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        key_states_ori = key_states_ori.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states_ori = value_states_ori.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        query_states_clone = query_states.clone()                
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        query_states_clone, key_states_ori = apply_rotary_pos_emb(query_states_clone, key_states_ori, cos, sin)

        if past_key_value is not None:
            cache_kwargs = {
                "sin": sin,
                "cos": cos,
            }
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs)
            
        # The cache keeps only 2-bit K/V. Prefill attention and the recent
        # full-precision window use the original K/V without writing them
        # back into the cache (see models/kv_residual.py).
        key_states, value_states = kv_for_attention(
            self, key_states if past_key_value is not None else None,
            value_states if past_key_value is not None else None,
            key_states_ori, value_states_ori)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        if attention_mask is not None:
            # for Llama-3.2-3B: 裁剪到当前 kv 长度
            attention_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        # 使用 SDPA 计算注意力, 避免 eager 下 [bsz, num_heads, q_len, kv_seq_len]
        # 的分数矩阵在长序列(prefill)时占用大量显存.
        # 说明: 此处 softmax 之后的注意力概率 P 未做量化(quant_x1 已注释), pv_matmul
        # 也是纯 torch.matmul, 因此 SDPA 与原 eager 实现数值等价, 不影响 KV 量化精度.
        if not output_attentions:
            # mask 为 None 且处于 prefill(q_len>1) 时, 用 is_causal 保证因果性
            use_causal = attention_mask is None and q_len > 1
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=use_causal,
                scale=1.0 / math.sqrt(self.head_dim),
            )
        else:
            # output_attentions 需要显式的注意力权重, 回退到 eager 实现
            attn_weights = self.qkt_matmul(query_states, key_states.transpose(
                2, 3)) / math.sqrt(self.head_dim)

            if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                    f" {attn_weights.size()}")

            if attention_mask is not None:
                if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                    raise ValueError(
                        f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                    )
                attn_weights = attn_weights + attention_mask
                attn_weights = torch.max(
                    attn_weights,
                    torch.tensor(torch.finfo(attn_weights.dtype).min))

            # upcast attention to fp32
            attn_weights = nn.functional.softmax(attn_weights,
                                                 dim=-1,
                                                 dtype=torch.float32).to(
                                                     query_states.dtype)
            attn_output = self.pv_matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}")

        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        self.init_duquant_params = torch.tensor(1)

        return attn_output, attn_weights, past_key_value

    def set_quant_state(self,
                        weight_quant: bool = False,
                        act_quant: bool = False):
        # setting weight quantization here does not affect actual forward pass
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        for m in self.modules():
            if isinstance(m, (QuantLinear, QuantMatMul)):
                m.set_quant_state(weight_quant, act_quant)


class QuantLlamaDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig, ori_layer, args, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = QuantLlamaAttention(org_module=ori_layer.self_attn, config=config, args=args, layer_idx=layer_idx)
        self.mlp = QuantLlamaMLP(
            org_module=ori_layer.mlp,
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            args=args,
        )
        self.input_layernorm = DuLlamaRMSNorm(
            ori_layer.input_layernorm,
            eps=ori_layer.input_layernorm.variance_epsilon)
        self.post_attention_layernorm = DuLlamaRMSNorm(
            ori_layer.post_attention_layernorm,
            eps=ori_layer.post_attention_layernorm.variance_epsilon)
        self.key_mean = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.Tensor] = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] = None,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor,
                                                 torch.FloatTensor]]]:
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
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            position_embeddings = position_embeddings,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states).half()

        hidden_states = self.mlp(
            hidden_states.to(self.mlp.up_proj.weight.device)).to(
                residual.device)
        hidden_states = residual + hidden_states

        outputs = (hidden_states, )

        if output_attentions:
            outputs += (self_attn_weights, )

        if use_cache:
            outputs += (present_key_value, )

        return outputs

    def set_quant_state(self,
                        weight_quant: bool = False,
                        act_quant: bool = False):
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
            smooth_ln_fcs_temporary(self.input_layernorm, [
                self.self_attn.q_proj, self.self_attn.k_proj,
                self.self_attn.v_proj
            ], self.qkv_smooth_scale, self.qkv_smooth_shift)
            smooth_ln_fcs_temporary(self.post_attention_layernorm,
                                    [self.mlp.up_proj, self.mlp.gate_proj],
                                    self.fc1_smooth_scale,
                                    self.fc1_smooth_shift)
            smooth_fc_fc_temporary(self.self_attn.v_proj,
                                   self.self_attn.o_proj,
                                   self.out_smooth_scale,
                                   self.out_smooth_shift)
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
                    module.temp_weight = module.weight_quantizer(
                        module.temp_weight)
                else:
                    module.temp_weight = module.weight_quantizer(module.weight)
                if not hasattr(module, "temp_bias"):
                    module.temp_bias = module.bias
                module.use_temporary_parameter = True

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
            smooth_ln_fcs_inplace(self.input_layernorm, [
                self.self_attn.q_proj, self.self_attn.k_proj,
                self.self_attn.v_proj
            ], self.qkv_smooth_scale, self.qkv_smooth_shift)
            smooth_ln_fcs_inplace(self.post_attention_layernorm,
                                  [self.mlp.up_proj, self.mlp.gate_proj],
                                  self.fc1_smooth_scale, self.fc1_smooth_shift)
            smooth_fc_fc_inplace(self.self_attn.v_proj, self.self_attn.o_proj,
                                 self.out_smooth_scale, self.out_smooth_shift)
            smooth_q_k_inplace(self.self_attn.q_proj, self.self_attn.k_proj,
                               self.qkt_smooth_scale)
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                module.weight = module.weight_quantizer(module.weight)
                module.use_temporary_parameter = False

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
                destination[prefix +
                            name] = param if keep_vars else param.detach()
        return destination

    def register_scales_and_zeros(self):
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                module.weight_quantizer.register_scales_and_zeros()

    def register_duquant_params(self):
        for name, module in self.named_modules():
            if isinstance(module, QuantLlamaMLP) or isinstance(
                    module, QuantLlamaAttention):
                delattr(module, 'init_duquant_params')
                module.register_buffer('init_duquant_params', torch.tensor(1))
            if isinstance(module, QuantLlamaAttention):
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
            if k.find('R') > -1 or k.find('permutation_list') > -1 or k.find(
                    'init_duquant_params') > -1:
                exec(f'self.{k} = v.to(device)')

    def load_smooth_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('smooth') > -1:
                # exec(f'self.{k} = v')
                self.register_parameter(
                    k, torch.nn.Parameter(v.to(device), requires_grad=False))

    def load_post_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('post') > -1:
                # exec(f'self.{k} = v')
                rg = False if k.find('down') > -1 else True
                self.register_parameter(
                    k, torch.nn.Parameter(v.to(device), requires_grad=rg))

    def load_lwc_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('bound_factor') > -1:
                v = torch.nn.Parameter(v.to(device))
                exec(f'self.{k} = v.to(device)')