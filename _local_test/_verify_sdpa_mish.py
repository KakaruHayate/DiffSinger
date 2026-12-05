import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
from utils.hparams import hparams
hparams["hidden_size"] = 384
from modules.backbones.dit import DiT, Mish

call = {"n": 0}
import torch.nn.functional as F
orig = F.scaled_dot_product_attention
def counting(*a, **kw):
    call["n"] += 1
    return orig(*a, **kw)
F.scaled_dot_product_attention = counting

bb = DiT(128, 1, num_layers=2, num_channels=64, num_heads=8, dim_head=8,
         use_conditioner_cache=True, gradient_checkpointing=False)
x = torch.randn(2, 1, 128, 40)
t = torch.rand(2, 1) * 1000
c = torch.randn(2, 384, 40)
with torch.no_grad():
    y = bb(x, t, c)
print("eager forward:", tuple(y.shape), "| SDPA calls:", call["n"])
assert call["n"] == 2, "SDPA was not used in eager mode"

# tracing must switch to the manual path
with torch.no_grad():
    traced = torch.jit.trace(bb, (x, t, c))
print("trace ok; SDPA calls after trace:", call["n"])

m = Mish()
xs = torch.tensor([[-20., -2., 0., 2., 20.]])
print("mish:", m(xs).tolist())
print("mish large-value finite:", torch.isfinite(m(torch.tensor([1e4, -1e4]))).all().item())

# check no SiLU / nn.Mish left in the module source
src = open("modules/backbones/dit.py", encoding="utf-8").read()
print("contains nn.SiLU:", "nn.SiLU" in src, "| contains nn.Mish:", "nn.Mish" in src)
