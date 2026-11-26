"""Check the fused Triton K/V fake quantizer is bit-identical to the PyTorch one, and time both.

    python tests/test_kv_quant_triton.py        # from the repo root, needs a CUDA GPU
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from quantize.int_matmul import QuantMatMul, QuantMatMul_OV
from quantize.kv_quant_triton import fused_supported, kv_fake_quant

common = dict(quant_method="duquant", block_size=128, max_rotation_step=256)
act = dict(n_bits=4, per_channel_axes=[], symmetric=False, lac=0.9, act_group_size=None,
           dynamic_method="per_token", permutation_times=1, **common)
q_params = dict(n_bits=4, per_channel_axes=[], symmetric=False, dynamic_method="per_token", **common)
p_params = dict(n_bits=16, metric="fix0to1", dynamic_method="per_token", quant_method="duquant")

mk = QuantMatMul(q_params, dict(act), matmul_func=torch.matmul, rotate=None).cuda()
mv = QuantMatMul_OV(p_params, dict(act, lac=0.8), matmul_func=torch.matmul, rotate=None).cuda()
for m in (mk, mv):
    m.set_quant_state(act_quant=True)
    assert fused_supported(m.x2_quantizer)

torch.manual_seed(0)
bad = 0
for n in [1, 2, 7, 64, 1000, 4096]:
    base = torch.randn(1, 8, n, 128)
    cases = {
        "randn": base,
        "heavy": base * torch.exp(2 * torch.randn_like(base)),
        "ties": torch.randint(-3, 4, base.shape).float() * 0.37,
        "tiny": base * 1e-4,
        "big": base * 300,
        "zeros": torch.cat([torch.zeros(1, 8, n, 64), base[..., 64:]], -1),
    }
    for name, x in cases.items():
        x = x.half().cuda()
        for tag, m in (("K", mk), ("V", mv)):
            ref = m.quant_x2(x.clone())
            out = kv_fake_quant(x, m.x2_quantizer)
            if not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
                bad += 1
                print(f"MISMATCH {tag} {name} n={n}")
print("bit-exact: OK" if bad == 0 else f"bit-exact: {bad} mismatching cases")

for n in (1, 4096):
    x = torch.randn(1, 8, n, 128, device="cuda").half()
    for label, fn in (("torch", lambda: mk.quant_x2(x)), ("triton", lambda: kv_fake_quant(x, mk.x2_quantizer))):
        for _ in range(10):
            fn()
        torch.cuda.synchronize(); t = time.time()
        for _ in range(200):
            fn()
        torch.cuda.synchronize()
        print(f"tokens={n:5d} {label:6s}: {(time.time() - t) / 200 * 1e6:7.1f} us/call")
sys.exit(1 if bad else 0)
