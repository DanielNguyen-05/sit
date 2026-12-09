"""
Paper Fig. 5: flow-matching loss against the noise level for SiT and SqueezeSiT, from the JSON files that
analyze_budgets.py writes (same latents, same noise and same t grid for both models, EMA weights).

    python tools/plot_loss_gap.py                                   # S/2, 400K, 10K latents
    python tools/plot_loss_gap.py --method results/method_B2/budget_loss/0400000_n10000.json \
        --baseline results/baseline_B2/budget_loss/0400000_n10000.json --name fig5_loss_gap_B2

(a) loss of both models, (b) relative difference 100 * (L_ours - L_base) / L_base with a +-1 standard-error
band. The band treats the two per-model errors as independent (sqrt(se1^2 + se2^2)); the samples and noise
are shared, so the true paired error is smaller and the band is conservative.
Output: results/figures/<name>.pdf/.png and a printed table.
"""
import argparse
import json
import math
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_C, OURS_C, INK, INK2, GRID, AXIS = "#2a78d6", "#e07b39", "#21211f", "#5c5c57", "#e4e4e0", "#8a8a85"


def load(path):
    with open(path) as f:
        res = json.load(f)
    key = str(res["budgets"][-1])            # "None" for the plain SiT, "32" for the method
    ts = [r["t"] for r in res["rows"]]
    loss = [r["loss"][key] for r in res["rows"]]
    se = [r["loss_se"][key] for r in res["rows"]]
    return res, ts, loss, se


def main(args):
    rm, tm, lm, sm = load(args.method)
    rb, tb, lb, sb = load(args.baseline)
    assert [round(t, 6) for t in tm] == [round(t, 6) for t in tb], "the two files use different t grids"
    assert rm["num_samples"] == rb["num_samples"] and rm["seed"] == rb["seed"], "different sample sets"
    rel = [100 * (a - b) / b for a, b in zip(lm, lb)]
    rel_err = [100 * math.sqrt(sa * sa + sb_ * sb_) / b for sa, sb_, b in zip(sm, sb, lb)]

    print(f"{rm['num_samples']} latents, seed {rm['seed']}")
    print(f"{'t':>6} {'L_ours':>9} {'L_base':>9} {'diff':>9} {'rel %':>7} {'+-%':>6}")
    for t, a, b, r, e in zip(tm, lm, lb, rel, rel_err):
        print(f"{t:6.3f} {a:9.4f} {b:9.4f} {a - b:+9.4f} {r:+7.2f} {e:6.2f}")
    i = max(range(len(rel)), key=lambda k: rel[k])
    print(f"largest relative gap: {rel[i]:+.2f}% at t = {tm[i]:.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": AXIS,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    a1.plot(tb, lb, color=BASE_C, lw=1.6, marker="o", ms=2.5, label="SiT-S/2")
    a1.plot(tm, lm, color=OURS_C, lw=1.6, marker="s", ms=2.5, label="SqueezeSiT-S/2 (ours)")
    a1.set_ylabel(r"loss $\mathcal{L}(t)$")
    a1.set_title("(a) loss per noise level", fontsize=9)
    a1.legend(frameon=False, loc="upper left")

    a2.axhline(0, color=AXIS, lw=0.9, ls=(0, (3, 2)))
    a2.fill_between(tm, [r - e for r, e in zip(rel, rel_err)], [r + e for r, e in zip(rel, rel_err)],
                    color=OURS_C, alpha=0.2, lw=0)
    a2.plot(tm, rel, color=OURS_C, lw=1.6, marker="s", ms=2.5)
    a2.set_ylabel(r"$(\mathcal{L}_{\mathrm{ours}}-\mathcal{L}_{\mathrm{base}})/\mathcal{L}_{\mathrm{base}}$ (%)")
    a2.set_title("(b) relative difference", fontsize=9)
    a2.text(0.02, 0.96, "ours worse", transform=a2.transAxes, fontsize=7, color=INK2, va="top")
    a2.text(0.98, 0.04, "ours better", transform=a2.transAxes, fontsize=7, color=INK2, va="bottom", ha="right")
    for ax in (a1, a2):
        ax.set_xlabel(r"noise level $t$   (0 = noise, 1 = data)")
        ax.set_xlim(0, 1)
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(REPO, "results", "figures")
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{args.name}.{ext}"), dpi=200, bbox_inches="tight")
    print(f"saved {out}/{args.name}.pdf/.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", default=os.path.join(REPO, "results/method/budget_loss/0400000_n10000.json"))
    p.add_argument("--baseline", default=os.path.join(REPO, "results/baseline/budget_loss/0400000_n10000.json"))
    p.add_argument("--name", default="fig5_loss_gap_S2")
    main(p.parse_args())
