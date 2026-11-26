import torch
import torch.nn as nn
import torch.nn.functional as F
from quantize.quantizer import UniformAffineQuantizer
import time


class QuantLinear(nn.Module):
    """
    Quantized Module that can perform quantized convolution or normal convolution.
    To activate quantization, please use set_quant_state function.
    """
    def __init__(
        self,
        org_module: nn.Linear,
        weight_quant_params: dict = {},
        act_quant_params: dict = {},
        disable_input_quant=False,
        rotate=True,
    ):
        super().__init__()
        self.fwd_kwargs = dict()
        self.fwd_func = F.linear
        self.register_buffer('weight', org_module.weight)
        if org_module.bias is not None:
            self.register_buffer('bias', org_module.bias)
        else:
            self.bias = None
        self.in_features = org_module.in_features
        self.out_features = org_module.out_features
        # de-activate the quantized forward default
        self.use_weight_quant = False
        self.use_act_quant = False
        # initialize quantizer
        self.weight_quantizer = UniformAffineQuantizer(
            **weight_quant_params,
            shape=org_module.weight.shape,
            rotate=rotate)
        self.weight_quantizer.change_n_bits(n_bits=16)
        if not disable_input_quant:
            self.act_quantizer = UniformAffineQuantizer(**act_quant_params,
                                                        rotate=rotate)
            self.act_quantizer.change_n_bits(n_bits=16)
        else:
            self.act_quantizer = None

        self.disable_input_quant = disable_input_quant
        self.use_temporary_parameter = False
        self.init_duquant_params = torch.tensor(0) if weight_quant_params[
            'quant_method'] == 'duquant' else torch.tensor(1)
        # Set by prepare_fast_eval(): the act quantizer is provably an identity
        # map at eval time, so calling it is pure overhead.
        self.skip_act_quant = False

    @torch.no_grad()
    def prepare_fast_eval(self, enable=True):
        """Skip the activation quantizer when it is a no-op (eval only).

        With n_bits >= 16, UniformAffineQuantizer.forward returns its input
        unchanged: init_duquant() computes the rotation/permutation on a clone
        and then discards it (`x = x_clone`). Skipping it is bit-exact.
        Returns True if the quantizer will be skipped.
        """
        q = self.act_quantizer
        noop = (
            q is not None
            and (q.n_bits >= 16 or not q.enable)
            and not hasattr(q, 'smooth_scales')
            and q.let_s is None
            and q.quant_method in (None, 'duquant')
            # must already be calibrated, otherwise forward() would calibrate
            and (q.quant_method != 'duquant' or not q.rotate
                 or bool(q.init_duquant_params))
        )
        self.skip_act_quant = bool(enable and noop)
        return self.skip_act_quant

    def forward(self, input: torch.Tensor):
        if self.use_act_quant and not self.disable_input_quant \
                and not self.skip_act_quant:
            input = self.act_quantizer(input)
        if self.use_temporary_parameter:
            weight = self.temp_weight
            bias = self.temp_bias
        elif self.use_weight_quant:
            if not self.init_duquant_params:
                self.weight_quantizer.copy_duquant_params(self.act_quantizer)
                self.init_duquant_params = torch.tensor(1)
            weight = self.weight_quantizer(self.weight)
            bias = self.bias
        else:
            weight = self.weight
            bias = self.bias

        out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)

        return out

    def set_quant_state(self,
                        weight_quant: bool = False,
                        act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant

    def copy_quantizers_duquant_params(self, proj):
        assert proj.init_duquant_params
        self.init_duquant_params = torch.tensor(1)
        self.weight_quantizer.copy_duquant_params(proj.weight_quantizer)
        self.act_quantizer.copy_duquant_params(proj.act_quantizer)
