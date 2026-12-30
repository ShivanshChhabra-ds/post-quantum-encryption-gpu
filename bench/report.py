"""Turn a results folder into report.md, throughput.png and stages.png."""
import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = pathlib.Path(sys.argv[1])
OPS = ("keygen", "encaps", "decaps")
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NAMES = {("this_gpu", "packed"): "this repo, packed", ("this_gpu", "interleaved"): "this repo, interleaved",
         ("this_gpu", "packed+copy"): "this repo, with PCIe copies", ("cupqc", "best"): "cuPQC, its fastest block size"}


def rows(name):
    path = OUT / name
    return list(csv.DictReader(path.open())) if path.exists() else []


def stages(name):
    path = OUT / name
    if not path.exists():
        return []
    # A stage name can contain a comma, so take the four numbers from the right.
    lines = [ln.split(",", 2)[2].rsplit(",", 4) for ln in path.read_text().splitlines() if ln.startswith("stage,")]
    return [(r[0], float(r[1]), dict(zip(OPS, map(int, r[2:])))) for r in lines]


def human(x):
    return f"{x / 1e6:.2f}M" if x >= 1e6 else f"{x / 1e3:.0f}k" if x >= 1e4 else f"{x:.0f}"


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="both", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


gpu, cpu = rows("gpu_bench.csv") + rows("cupqc.csv"), rows("cpu.csv")
md = ["# Results", ""]
info = OUT / "gpu.csv"
if info.exists():
    md += ["GPU: " + info.read_text().splitlines()[-1], ""]

# Table: best throughput per operation, and the batch that reached it.
md += ["Operations per second at the best batch size.", "", "| Set | Implementation | keygen | encaps | decaps |",
       "|---|---|---|---|---|"]
best = {}
for r in gpu + cpu:
    key = (r["set"], r["impl"], r["variant"])
    cur = best.setdefault(key, {}).get(r["op"])
    if cur is None or float(r["ops_per_s"]) > cur[0]:
        best[key][r["op"]] = (float(r["ops_per_s"]), r["batch"])
for (ps, impl, variant), ops in sorted(best.items(), key=lambda kv: (int(kv[0][0]), kv[0][1:])):
    cells = " | ".join(f"{human(ops[o][0])} (batch {ops[o][1]})" for o in OPS)
    md.append(f"| {ps} | {impl}, {variant.replace('_', ' ')} | {cells} |")

if gpu:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, facecolor=SURFACE)
    for ax, op in zip(axes, OPS):
        style(ax)
        for color, (key, label) in zip(COLORS, NAMES.items()):
            fastest = {}
            for r in gpu:
                if r["impl"] == key[0] and key[1] in (r["variant"], "best") and r["op"] == op and r["set"] == "768":
                    fastest[int(r["batch"])] = max(fastest.get(int(r["batch"]), 0), float(r["ops_per_s"]))
            pts = list(fastest.items())
            if pts:
                ax.plot(*zip(*sorted(pts)), color=color, linewidth=2, marker="o", markersize=6,
                        markeredgecolor=SURFACE, label=label)
        ax.set(xscale="log", yscale="log")
        ax.minorticks_off()
        ax.set_title(op, color=INK, loc="left", fontsize=11)
        ax.set_xlabel("batch size", color=MUTED)
    axes[0].set_ylabel("operations per second", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, labelcolor=INK)
    fig.suptitle("ML-KEM-768 throughput on the GPU", x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "throughput.png", dpi=160)
    md += ["", "![throughput](throughput.png)"]

data = stages("gpu_stages.csv") or stages("cpu_stages.csv")
if data:
    where = "GPU" if stages("gpu_stages.csv") else "CPU"
    # Shares come from timing each stage alone, times how often it runs. They ignore memory traffic
    # and compiler merging between stages, so they are an estimate.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, sharex=True, facecolor=SURFACE)
    md += ["", f"Estimated share of time per stage in ML-KEM-768 ({where}).", "", "| Stage | keygen | encaps | decaps |",
           "|---|---|---|---|"]
    share = {op: [t * n[op] for _, t, n in data] for op in OPS}
    share = {op: [100 * v / sum(vs) for v in vs] for op, vs in share.items()}
    for ax, op in zip(axes, OPS):
        style(ax)
        ax.grid(False, axis="y")
        bars = ax.barh([d[0] for d in data], share[op], color=COLORS[0], height=0.6)
        ax.bar_label(bars, fmt="%.0f%%", padding=4, color=INK, fontsize=9)
        ax.set_title(op, color=INK, loc="left", fontsize=11)
        ax.set_xlabel("% of time", color=MUTED)
        ax.margins(x=0.18)
    axes[0].invert_yaxis()
    fig.suptitle(f"Where the time goes in ML-KEM-768 ({where}, estimated)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "stages.png", dpi=160)
    for i, d in enumerate(data):
        md.append(f"| {d[0]} | " + " | ".join(f"{share[op][i]:.0f}%" for op in OPS) + " |")
    md += ["", "![stages](stages.png)"]

(OUT / "report.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
