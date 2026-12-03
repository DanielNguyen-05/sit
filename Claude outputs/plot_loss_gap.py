"""
Paper figure: per-noise-level loss gap between the method and the baseline (Sec. "Where does
compression cost quality?"), from the JSON files written by analyze_budgets.py.

    python tools/plot_loss_gap.py                                   # S/2 defaults
    python tools/plot_loss_gap.py --method results/method_B2/budget_loss/0400000_n4096.json \
        --baseline results/baseline_B2/budget_loss/0400000_n4096.json --name loss_gap_B2

Output: results/figures/<name>.pdf/.png and a printed table (copy the numbers into Table "lossgap").
Band = +-1 standard error of the difference, computed from the two per-model standard errors as if
independent (sqrt(se1^2 + se2^2)). The samples and noise are shared, so the true paired error is
smaller: the band is conservative.
"""
import argparse
import json
import math
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, INK, INK2, GRID, AXIS = "#2a78d6", "#21211f", "#5c5c57", "#e4e4e0", "#8a8a85"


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
    gap = [a - b for a, b in zip(lm, lb)]
    err = [math.sqrt(a * a + b * b) for a, b in zip(sm, sb)]

    print(f"{'t':>6} {'L_method':>9} {'L_base':>9} {'gap':>9} {'+-se':>8}")
    for t, a, b, g, e in zip(tm, lm, lb, gap, err):
        print(f"{t:6.2f} {a:9.4f} {b:9.4f} {g:+9.4f} {e:8.4f}")
    twm = rm.get("train_weighted_loss", {})
    twb = rb.get("train_weighted_loss", {})
    print("train-weighted loss: method", list(twm.values()), "baseline", list(twb.values()))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": AXIS,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.axhline(0, color=AXIS, lw=0.9, ls=(0, (3, 2)))
    ax.fill_between(tm, [g - e for g, e in zip(gap, err)], [g + e for g, e in zip(gap, err)],
                    color=BLUE, alpha=0.18, lw=0)
    ax.plot(tm, gap, color=BLUE, lw=1.6, marker="o", ms=2.5)
    ax.set_xlabel(r"noise level $t$   (0 = noise, 1 = data)")
    ax.set_ylabel(r"$\mathcal{L}_{\mathrm{ours}}(t)-\mathcal{L}_{\mathrm{base}}(t)$")
    ax.text(0.02, 0.96, "ours worse", transform=ax.transAxes, fontsize=7, color=INK2, va="top")
    ax.text(0.02, 0.04, "ours better", transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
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
    p.add_argument("--method", default=os.path.join(REPO, "results/method/budget_loss/0400000_n4096.json"))
    p.add_argument("--baseline", default=os.path.join(REPO, "results/baseline/budget_loss/0400000_n4096.json"))
    p.add_argument("--name", default="loss_gap_S2")
    main(p.parse_args())
