#!/usr/bin/env python3
"""由 results/ 下的 CSV/JSON 生成 README 图表。"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "eval"
TABLES = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

C0, C1, C2, C3 = "#2f6f9f", "#d9822b", "#4c9a5b", "#8c5aa8"
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 200, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.labelsize": 10,
})


def load_csv(name):
    return np.genfromtxt(EVAL / name, delimiter=",", names=True)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cdf(err_cm):
    x = np.sort(err_cm)
    y = np.arange(1, len(x) + 1) / len(x) * 100
    return x, y


def frac_below(err_cm, thr):
    return float((err_cm <= thr).mean() * 100)


def fig_precision_cdf():
    series = [
        ("office0, 1000 non-map frames", load_csv("office0_odd1000.csv"), C0, "-", 1.6),
        ("office0, all 2000 frames", load_csv("office0_all2000.csv"), C0, "--", 1.0),
        ("office1, 200 frames (low light)", load_csv("office1_200.csv"), C1, "-", 1.3),
        ("office2, 200 frames", load_csv("office2_200.csv"), C2, "-", 1.3),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, xmax in zip(axes, (20, 4)):
        for label, d, color, ls, lw in series:
            x, y = cdf(d["trans_err_m"] * 100)
            ax.plot(x, y, ls, color=color, lw=lw, label=label)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 101)
        ax.set_xlabel("translation error [cm]")
        ax.set_ylabel("frames below threshold [%]")
        ax.axvline(2, color="0.5", ls=":", lw=0.9)
    axes[0].set_title("(a) full range, x = 0-20 cm")
    axes[1].set_title("(b) zoom, x = 0-4 cm")
    short = ["office0 (non-map)", "office0 (all)", "office1", "office2"]
    txt = []
    for name, (label, d, color, _, _) in zip(short, series):
        e = d["trans_err_m"] * 100
        txt.append(f"{name}: {frac_below(e, 2):.1f}% < 2 cm")
    axes[1].text(2.05, 3, "\n".join(txt), fontsize=8.5, color="0.25", va="bottom",
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=2.5))
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_precision_cdf.png", bbox_inches="tight")
    plt.close(fig)


def fig_error_by_frame():
    d = load_csv("office0_odd1000.csv")
    frame, err = d["frame"], d["trans_err_m"] * 100
    med = np.median(err)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.axvspan(1519, 1585, color=C1, alpha=0.12)
    ax.scatter(frame, err, s=7, color=C0, alpha=0.55, linewidths=0)
    ax.axhline(med, color="0.3", ls="--", lw=1.0)
    ax.text(20, med * 1.25, f"median {med:.2f} cm", fontsize=8.5, color="0.3")
    ax.text(1552, 13.0, "frames 1519-1585\nlow-texture segment\n14 of 19 errors > 5 cm",
            fontsize=8, ha="center", color=C1)
    ax.set_yscale("log")
    ax.set_xlabel("frame index (non-map frames only)")
    ax.set_ylabel("translation error [cm, log]")
    ax.set_title("office0, 1000 non-map queries")
    fig.tight_layout()
    fig.savefig(FIG / "fig_error_by_frame.png", bbox_inches="tight")
    plt.close(fig)


def fig_scene_comparison():
    scenes = [("office0", "office0_200.json"), ("office1", "office1_200.json"),
              ("office2", "office2_200.json")]
    j = [load_json(EVAL / f) for _, f in scenes]
    names = [s for s, _ in scenes]
    med = [x["med_cm"] for x in j]
    p90 = [x["p90_cm"] for x in j]
    rot = [x["med_rot"] for x in j]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    b1 = ax.bar(x - w / 2, med, w, color=C0, label="median")
    b2 = ax.bar(x + w / 2, p90, w, color=C0, alpha=0.45, label="90th percentile")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.2f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, [f"{n}\n{d['n_map']:,} map pts\nrot {rr:.2f}$^\\circ$"
                      for n, d, rr in zip(names, j, rot)])
    ax.set_ylabel("translation error [cm]")
    ax.set_ylim(0, 3.3)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Replica office0-2, 200 queries each")
    fig.tight_layout()
    fig.savefig(FIG / "fig_scene_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_latency_breakdown():
    off = load_json(EVAL / "office0_odd1000.json")["timings_ms"]
    on = load_json(EVAL / "online_office0_200.json")["timings_ms"]
    disk = load_json(EVAL / "online_office0_200_disk.json")["timings_ms"]
    rows = [
        ("offline\n(features from H5)", [("descriptor I/O", off["feat"], C3),
                                         ("match", off["match"], C0), ("PnP", off["pnp"], C2)]),
        ("online\n(image in memory)", [("SuperPoint forward", on["forward"], C1),
                                       ("match", on["match"], C0), ("PnP", on["pnp"], C2)]),
        ("online\n(JPEG from disk)", [("JPEG decode*", disk["decode"], "0.75"),
                                      ("SuperPoint forward", disk["forward"], C1),
                                      ("match", disk["match"], C0), ("PnP", disk["pnp"], C2)]),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    handles = {}
    for i, (label, parts) in enumerate(rows):
        left = 0
        for name, val, color in parts:
            ax.barh(i, val, left=left, color=color, height=0.55,
                    edgecolor="white", linewidth=0.8)
            handles.setdefault(name, color)
            if val > 4:
                ax.text(left + val / 2, i, f"{name}\n{val:.1f}", ha="center", va="center",
                        fontsize=7.5, color="white" if color != "0.75" else "0.2")
            left += val
        ax.text(left + 0.8, i, f"$\\Sigma$ {left:.1f} ms", va="center", fontsize=8.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("latency per frame [ms]")
    ax.set_xlim(0, 84)
    order = ["JPEG decode*", "SuperPoint forward", "descriptor I/O", "match", "PnP"]
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=handles[k]) for k in order if k in handles],
              [k for k in order if k in handles], ncol=5, fontsize=7.5, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.set_title("latency breakdown, 200 frames, single thread", pad=8)
    fig.text(0.5, -0.06, "segments are per-stage medians; their sum differs from the per-frame median total "
             "(21.6 / 33.3 / 75.9 ms). *9p network mount, not airborne cost.",
             ha="center", fontsize=7, color="0.45")
    fig.tight_layout()
    fig.savefig(FIG / "fig_latency_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def fig_retrieval_scaling():
    scenes = ["office0", "office1", "office2"]
    ret = [load_json(TABLES / f"retrieval_{s}.json") for s in scenes]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    ax = axes[0]
    full_n = [r["rows"]["full"]["n"] for r in ret]
    k5_n = [r["rows"]["k5"]["n"] for r in ret]
    full_ms = [r["rows"]["full"]["ms"] for r in ret]
    k5_ms = [r["rows"]["k5"]["ms"] for r in ret]
    for i, s in enumerate(scenes):
        ax.plot([full_n[i], k5_n[i]], [full_ms[i], k5_ms[i]], "-o", color=[C0, C1, C2][i],
                ms=5, lw=1.2, label=f"{s} (map {full_n[i]:,} pts)")
    ax.set_xscale("log")
    ax.set_xlabel("candidate map points (log)")
    ax.set_ylabel("match + PnP [ms]")
    ax.set_title("(a) native map size")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")

    ax = axes[1]
    sc = ret[0]["rows"]["scale"]
    labels = ["full map", "retrieval top-5"]
    vals = [sc["match_full_ms"], sc["match_sub_ms"]]
    bars = ax.bar(labels, vals, color=[C0, C1], width=0.55)
    for r, v, n in zip(bars, vals, [sc["n_full"], sc["n_sub"]]):
        ax.annotate(f"{v:.1f} ms\n{n:,} pts", (r.get_x() + r.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_ylim(0, sc["match_full_ms"] * 1.28)
    ax.set_ylabel("match time [ms]")
    ax.set_title(f"(b) synthetic x{sc['rep']} map")
    fig.tight_layout()
    fig.savefig(FIG / "fig_retrieval_scaling.png", bbox_inches="tight")
    plt.close(fig)


def fig_robustness():
    names = ["clean", "keypoint noise\n1 px", "30% outlier\ncorrespondences",
             "map point noise\n2 cm"]
    files = ["robust_clean.json", "robust_kp1px.json", "robust_out30.json", "robust_map2cm.json"]
    j = [load_json(TABLES / f) for f in files]
    med = [x["med_cm"] for x in j]
    p90 = [x["p90_cm"] for x in j]
    inl = [x["med_inlier"] * 100 for x in j]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    b1 = ax.bar(x - w / 2, med, w, color=C0, label="median")
    b2 = ax.bar(x + w / 2, p90, w, color=C0, alpha=0.45, label="90th percentile")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.2f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8)
    for i, v in enumerate(inl):
        names[i] = f"{names[i]}\n(inliers {v:.0f}%)"
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylabel("translation error [cm]")
    ax.set_ylim(0, 9.2)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("office0, 50 frames per condition")
    fig.tight_layout()
    fig.savefig(FIG / "fig_robustness.png", bbox_inches="tight")
    plt.close(fig)


def fig_semantic():
    t = load_json(TABLES / "text_retrieval.json")
    groups = [("16 core classes", t["core"]["5"], t["rand_core"]["5"]),
              ("all 26 classes", t["all"]["5"], t["rand_all"]["5"])]
    x = np.arange(len(groups))
    w = 0.34
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    b1 = ax.bar(x - w / 2, [g[1] for g in groups], w, color=C2, label="text retrieval")
    b2 = ax.bar(x + w / 2, [g[2] for g in groups], w, color="0.7", label="random baseline")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.1f}%", (r.get_x() + r.get_width() / 2, r.get_height()),
                        xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylabel("Recall@5 [%]")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("office0, Recall@5")
    fig.tight_layout()
    fig.savefig(FIG / "fig_semantic_r5.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_precision_cdf()
    fig_error_by_frame()
    fig_scene_comparison()
    fig_latency_breakdown()
    fig_retrieval_scaling()
    fig_robustness()
    fig_semantic()
    print("figures written to", FIG)
    for p in sorted(FIG.glob("fig_*.png")):
        print(f"  {p.name}  {p.stat().st_size / 1024:.0f} KB")
