"""
Quick CPU check of every model variant used in the paper's tables (a few seconds per variant):
builds it, runs forward + backward and a guided forward, prints parameters and GFLOPs.
With --ckpt it also checks that existing checkpoints still load strictly (old runs unaffected),
and that the adaLN-conditioned CAB starts exactly as the plain one.

    python tools/smoke_variants.py --ckpt results/method/checkpoints/0400000.pt results/baseline/checkpoints/0400000.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import SiT_models                                                    # noqa: E402
from train_utils import model_kwargs_from_args, apply_checkpoint_args          # noqa: E402

BASE = dict(input_size=32, num_classes=1000, learn_sigma=False, legacy_residual=False)
OURS = dict(query_seqlen=32, compress=True, detailer=True)
PLAIN = dict(compress=False, detailer=False)

VARIANTS = [
    # label,                     model,           kwargs
    ("SiT-S/2 (baseline)",       "SiT-S/2",       PLAIN),
    ("SqueezeSiT-S/2 (ours)",    "SiT-S/2",       OURS),
    ("w/o pooled branch",        "SiT-S/2",       dict(OURS, comp_branches="query")),
    ("w/o query branch",         "SiT-S/2",       dict(OURS, comp_branches="pool")),
    ("mask token + pos. emb.",   "SiT-S/2",       dict(OURS, decomp="mask")),
    ("w/o skip fusion",          "SiT-S/2",       dict(OURS, skip_fusion=False)),
    ("w/o input-detail shortcut", "SiT-S/2",      dict(OURS, detailer=False)),
    ("seq.-axis concat",         "SiT-S/2",       dict(OURS, comp_concat="seq")),
    ("nearest unpooling",        "SiT-S/2",       dict(OURS, decomp="nearest")),
    ("learned patch emb. shortcut", "SiT-S/2",    dict(OURS, shortcut="patch")),
    ("adaLN-conditioned CAB",    "SiT-S/2",       dict(OURS, cab_adaln=True)),
    ("K = 16",                   "SiT-S/2",       dict(OURS, query_seqlen=16)),
    ("K = 64",                   "SiT-S/2",       dict(OURS, query_seqlen=64)),
    ("split 1-10-1",             "SiT-S/2",       dict(OURS, split="1-10-1")),
    ("split 3-6-3",              "SiT-S/2",       dict(OURS, split="3-6-3")),
    ("HDiT-style merge 2-8-2",   "SiT-S/2",       dict(OURS, bottleneck="merge")),
    ("SiT-S/2 d=7 (shallow)",    "SiT-S/2-d7",    PLAIN),
    ("SiT-S/2 D=288 (narrow)",   "SiT-S/2-w288",  PLAIN),
    ("SiT-S/4 (64 tokens)",      "SiT-S/4",       PLAIN),
    ("SiT-S/2 d=14 (param.)",    "SiT-S/2-d14",   PLAIN),
    ("SqueezeSiT-B/2",           "SiT-B/2",       OURS),
]


def gflops(model):
    from torch.utils.flop_counter import FlopCounterMode
    from torch.nn.attention import sdpa_kernel, SDPBackend
    model.eval().requires_grad_(False)
    x, t, y = torch.randn(1, 4, 32, 32), torch.rand(1), torch.zeros(1, dtype=torch.long)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc:
        model(x, t, y)
    model.requires_grad_(True)
    return fc.get_total_flops() / 2 / 1e9


def check_variant(label, name, kw):
    torch.manual_seed(0)
    m = SiT_models[name](**BASE, **kw)
    m.train()
    x, t, y = torch.randn(2, 4, 32, 32), torch.rand(2), torch.randint(0, 1000, (2,))
    out = m(x, t, y)
    out = out[0] if isinstance(out, tuple) else out
    assert out.shape == x.shape, out.shape
    out.square().mean().backward()
    no_grad = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None
               and "pos_query" not in n]
    assert not no_grad, f"parameters without gradient: {no_grad[:5]}"
    m.eval()
    with torch.no_grad():
        g = m.forward_with_cfg(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, 1000)]), 1.5)
    assert g.shape == (4, 4, 32, 32)
    params = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"OK  {label:30s} {name:13s} params {params:7.2f}M  GFLOPs {gflops(m):6.2f}", flush=True)


def check_adaln_identity():
    torch.manual_seed(0)
    plain = SiT_models["SiT-S/2"](**BASE, **OURS).eval()
    cond = SiT_models["SiT-S/2"](**BASE, **dict(OURS, cab_adaln=True)).eval()
    missing, unexpected = cond.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(".ada." in k for k in missing), (missing, unexpected)
    x, t, y = torch.randn(2, 4, 32, 32), torch.rand(2), torch.randint(0, 1000, (2,))
    with torch.no_grad():
        d = (plain(x, t, y) - cond(x, t, y)).abs().max().item()
    assert d < 1e-5, d
    print(f"OK  adaLN-conditioned CAB == plain CAB at initialisation (max diff {d:.1e})")


def check_ckpt(path):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    a = argparse.Namespace(model="SiT-S/2", image_size=256, num_classes=1000)
    apply_checkpoint_args(a, raw.get("args"), log=lambda *s: None)
    m = SiT_models[a.model](learn_sigma=False, **model_kwargs_from_args(a))
    m.load_state_dict(raw["ema"], strict=True)
    print(f"OK  {path} loads strictly ({a.model}, compress={getattr(a, 'compress', True)})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="*", default=[])
    args = p.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    for label, name, kw in VARIANTS:
        check_variant(label, name, kw)
    check_adaln_identity()
    for c in args.ckpt:
        check_ckpt(c)
    print("all checks passed")
