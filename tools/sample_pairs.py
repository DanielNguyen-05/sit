"""
Fig. 4: uncurated samples of two (or more) checkpoints from the SAME noise and labels, one row per
checkpoint, plus zoomed crops. Classifier-free guidance as in the paper (default 1.5), SDE 250 steps.

    python tools/sample_pairs.py --ckpt results/baseline_B2/checkpoints/0400000.pt \
        results/method_B2/checkpoints/0400000.pt --out results/figures/samples_B2

Writes <out>.png (grid), <out>_crops.png (centre crops x2 of every image) and <out>_rows/<i>_<j>.png.
Classes default to 8 classes with fine texture (macaw, golden retriever, lion, peacock, coral reef,
cheeseburger, volcano, daisy); change with --classes.
"""
import argparse
import os
import sys

import torch
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths                                                                     # noqa: E402
from download import find_model_and_args                                         # noqa: E402
from models import SiT_models                                                    # noqa: E402
from train_utils import model_kwargs_from_args, apply_checkpoint_args          # noqa: E402
from transport import create_transport, Sampler                                 # noqa: E402

DEFAULT_CLASSES = [88, 207, 291, 84, 973, 933, 980, 985]


@torch.no_grad()
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from diffusers.models import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(paths.vae_source("ema")).to(device).eval()
    classes = [int(c) for c in args.classes.split(",")] if args.classes else DEFAULT_CLASSES
    n = len(classes)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    z0 = torch.randn(n, 4, 32, 32, device=device, generator=gen)
    y0 = torch.tensor(classes, device=device)
    rows = []
    for ckpt in args.ckpt:
        state_dict, ckpt_args = find_model_and_args(ckpt)
        a = argparse.Namespace(model="SiT-S/2", image_size=256, num_classes=1000)
        apply_checkpoint_args(a, ckpt_args, log=lambda *s: None)
        model = SiT_models[a.model](learn_sigma=False, **model_kwargs_from_args(a)).to(device).eval()
        model.load_state_dict(state_dict)
        sample_fn = Sampler(create_transport("Linear", "velocity", None, None, None)).sample_sde(
            sampling_method="Euler", diffusion_form="sigma", diffusion_norm=1.0,
            last_step="Mean", last_step_size=0.04, num_steps=args.num_sampling_steps)
        torch.manual_seed(args.seed)                      # same SDE noise for every checkpoint
        z = torch.cat([z0, z0], 0)
        y = torch.cat([y0, torch.full_like(y0, a.num_classes)], 0)
        lat = sample_fn(z, model.forward_with_cfg, y=y, cfg_scale=args.cfg_scale)[-1]
        lat, _ = lat.chunk(2, dim=0)
        img = vae.decode(lat / 0.18215).sample.clamp(-1, 1)
        rows.append(img)
        del model
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    grid = torch.cat(rows, 0)
    save_image(grid, args.out + ".png", nrow=n, normalize=True, value_range=(-1, 1), padding=2)
    c = 256 // 4                                          # centre crop of 128 px, shown at 2x
    crops = torch.nn.functional.interpolate(grid[:, :, c:3 * c, c:3 * c], scale_factor=2, mode="nearest")
    save_image(crops, args.out + "_crops.png", nrow=n, normalize=True, value_range=(-1, 1), padding=2)
    os.makedirs(args.out + "_rows", exist_ok=True)
    for i, r in enumerate(rows):
        for j in range(n):
            save_image(r[j], os.path.join(args.out + "_rows", f"{i}_{j}.png"), normalize=True, value_range=(-1, 1))
    print(f"saved {args.out}.png, {args.out}_crops.png, {args.out}_rows/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--out", type=str, default=os.path.join(paths.FIGURES_DIR, "samples"))
    p.add_argument("--classes", type=str, default=None, help="comma-separated ImageNet class ids")
    p.add_argument("--cfg-scale", type=float, default=1.5)
    p.add_argument("--num-sampling-steps", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
