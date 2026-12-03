"""
Print every result the paper needs, read from results/ (no GPU): all FID JSONs (one line each,
sorted by run), the bench tables and the training GPU hours from each run's log.

    python tools/collect_results.py            # everything
    python tools/collect_results.py abl_ sit_  # only runs whose name starts with one of these
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

R = paths.RESULTS_DIR
prefixes = sys.argv[1:]


def keep(run):
    return not prefixes or any(run.startswith(p) for p in prefixes)


print("## FID results")
print(f"{'run':18s} {'step':>7s} {'n':>6s} {'cfg':>4s} {'seed':>4s} {'extra':22s} {'FID':>7s} {'min':>6s}  gpu")
rows = []
for f in glob.glob(os.path.join(R, "*", "fid*", "*.json")):
    run = f.split(os.sep)[-3]
    if not keep(run):
        continue
    try:
        d = json.load(open(f))
    except Exception:
        continue
    extra = []
    if d.get("num_queries"):
        extra.append(f"q{d['num_queries']}")
    if d.get("weak_queries"):
        extra.append(f"weak{d['weak_queries']}x{d.get('guidance_scale')}" + ("u" if d.get("weak_uncond") else ""))
    if d.get("guidance_interval"):
        extra.append(f"int{d['guidance_interval']}")
    rows.append((run, d.get("train_steps") or 0, d["num_samples"], d.get("cfg_scale", 1.0), d.get("seed", 0),
                 " ".join(extra), d["fid"], d.get("minutes", float("nan")), d.get("gpu", "")))
for r in sorted(rows):
    print(f"{r[0]:18s} {r[1]:>7d} {r[2]:>6d} {r[3]:>4.2f} {r[4]:>4d} {r[5]:22s} {r[6]:>7.2f} {r[7]:>6.1f}  {r[8]}")

# FID mean +- std over seeds (FID-50K, no guidance, 400K)
print("\n## FID-50K over seeds (400K, no guidance)")
by = {}
for r in rows:
    if r[1] == 400000 and r[2] == 50000 and r[3] == 1.0 and not r[5]:
        by.setdefault(r[0], {})[r[4]] = r[6]
for run, s in sorted(by.items()):
    v = list(s.values())
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else float("nan")
    print(f"{run:18s} seeds {sorted(s)}  mean {m:.2f}  std {sd:.2f}")

print("\n## Bench (results/bench/*.json)")
for f in sorted(glob.glob(os.path.join(R, "bench", "*.json"))):
    print(f"-- {os.path.basename(f)}")
    for r in json.load(open(f)):
        g = lambda k, fmt: (fmt.format(r[k]) if k in r else "-")
        print(f"  {r['model']:13s} {r['variant']:22s} params {r['params_used_m']:7.2f}M  GFLOPs {r['gflops_fwd']:6.2f}  "
              f"it/s {g('train_it_s', '{:6.2f}')}  mem {g('train_peak_mem_gb', '{:5.1f}')} GB  img/s {g('img_s_250nfe', '{:6.2f}')}")

print("\n## Training time per run (from results/<run>/log.txt)")
for f in sorted(glob.glob(os.path.join(R, "*", "log.txt"))):
    run = f.split(os.sep)[-2]
    if not keep(run):
        continue
    txt = open(f, errors="ignore").read()
    secs = [float(x) for x in re.findall(r"Train Steps/Sec: ([0-9.]+)", txt)]
    steps = re.findall(r"step=(\d+)", txt)
    last = int(steps[-1]) if steps else None
    if secs:
        hours = sum(100.0 / s for s in secs if s > 0) / 3600      # log line every 100 steps
        print(f"{run:18s} last step {last}  {hours:.2f} GPU h of training steps (sum over log intervals; "
              f"excludes checkpoint writing and restarts)")
    else:
        print(f"{run:18s} last step {last}")
