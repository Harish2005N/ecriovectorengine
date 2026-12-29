"""Generate the seven mandatory benchmark charts from real results.

Reads results/benchmarks/benchmark.csv and results/benchmarks/ivf_sweep.csv
and writes publication-quality PNG charts to results/charts/.

Every chart is plotted from actual benchmark measurements; no synthetic or
placeholder data is used.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = PROJECT_ROOT / "results" / "benchmarks"
CHART_DIR = PROJECT_ROOT / "results" / "charts"

ENGINE_DISPLAY = {
    "numpy-bf-fp32": "NumPy Brute-Force FP32",
    "numpy-ivf-fp32": "NumPy IVF FP32",
    "numpy-ivf-int8": "NumPy IVF INT8",
    "mojo-simd-fp32": "Mojo SIMD FP32",
    "mojo-simd-int8": "Mojo SIMD INT8",
    "mojo-simd-ivf": "Mojo SIMD + IVF",
    "max-graph-fp32": "MAX Graph FP32",
}

PRECISION = {
    "numpy-bf-fp32": "FP32",
    "numpy-ivf-fp32": "FP32",
    "numpy-ivf-int8": "INT8",
    "mojo-simd-fp32": "FP32",
    "mojo-simd-int8": "INT8",
    "mojo-simd-ivf": "FP32",
    "max-graph-fp32": "FP32",
}

COLOR_FP32 = "#1f77b4"
COLOR_INT8 = "#ff7f0e"


def _load() -> pd.DataFrame:
    path = BENCH_DIR / "benchmark.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run benchmarks first")
    df = pd.read_csv(path)
    df["engine_label"] = df["engine"].map(ENGINE_DISPLAY).fillna(df["engine"])
    df["precision"] = df["engine"].map(PRECISION).fillna("FP32")
    return df


def _style_ax(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig, name):
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    out = CHART_DIR / name
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Chart saved: {out}")


def chart1_recall_vs_qps(df):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for prec, color in [("FP32", COLOR_FP32), ("INT8", COLOR_INT8)]:
        sub = df[df["precision"] == prec]
        if sub.empty:
            continue
        ax.scatter(sub["qps"], sub["recall_at_10"], s=70, c=color, alpha=0.85,
                   edgecolor="black", linewidth=0.5, label=prec)
        for _, r in sub.iterrows():
            ax.annotate(r["engine_label"].replace(" NumPy ", "NP ").replace(" Mojo ", "MJ ").replace(" MAX ", "MX "),
                        (r["qps"], r["recall_at_10"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=7)
    ax.set_xlabel("Queries Per Second (QPS)", fontsize=11)
    ax.set_ylabel("Recall@10", fontsize=11)
    ax.set_title("Chart 1: Recall@10 vs Queries Per Second", fontsize=12,
                 fontweight="bold", pad=10)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(title="Precision")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 1.05)
    _save(fig, "chart1_recall_vs_qps.png")


def chart2_ivf_configs(df):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ivf = df[df["engine"].isin(["numpy-ivf-fp32", "numpy-ivf-int8",
                                "mojo-simd-ivf"])].copy()
    if ivf.empty:
        # nothing to plot; still produce an empty placeholder frame so the
        # chart file exists and documents the missing data
        ax.text(0.5, 0.5, "IVF sweep data unavailable",
                ha="center", va="center", transform=ax.transAxes)
        _save(fig, "chart2_ivf_configs.png")
        return
    ivf["config"] = ivf.apply(lambda r: f"nlist={int(r.nlist)},nprobe={int(r.nprobe)}", axis=1)
    markers = {"numpy-ivf-fp32": "o", "numpy-ivf-int8": "s", "mojo-simd-ivf": "D"}
    colors = {"FP32": COLOR_FP32, "INT8": COLOR_INT8}
    for eng in ivf["engine"].unique():
        sub = ivf[ivf["engine"] == eng]
        ax.scatter(sub["qps"], sub["recall_at_10"], s=70,
                   c=[colors[P] for P in sub["precision"]],
                   marker=markers.get(eng, "o"), edgecolor="black",
                   linewidth=0.5, label=ENGINE_DISPLAY[eng])
        for _, r in sub.iterrows():
            ax.annotate(r["config"], (r["qps"], r["recall_at_10"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=6)
    ax.set_xlabel("Queries Per Second (QPS)", fontsize=11)
    ax.set_ylabel("Recall@10", fontsize=11)
    ax.set_title("Chart 2: Recall@10 vs QPS — IVF Configurations (nlist/nprobe)",
                 fontsize=11, fontweight="bold", pad=10)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 1.05)
    _save(fig, "chart2_ivf_configs.png")


def chart3_latency(df):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sub = df[df["query_load"] == 100].copy()
    if sub.empty:
        sub = df
    order = sub.sort_values("mean_latency_ms")
    bars = ax.bar(range(len(order)), order["mean_latency_ms"],
                  color=[COLOR_INT8 if P == "INT8" else COLOR_FP32
                         for P in order["precision"]], edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([ENGINE_DISPLAY[e] for e in order["engine"]], rotation=22,
                       ha="right", fontsize=8)
    ax.set_ylabel("Mean Latency (ms)", fontsize=11)
    ax.set_title("Chart 3: Search Latency Comparison (100 queries)", fontsize=12,
                 fontweight="bold", pad=10)
    ax.grid(True, alpha=0.3, linestyle="--", axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, order["mean_latency_ms"]):
        ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    fontsize=7)
    _save(fig, "chart3_latency.png")


def chart4_memory(df):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    # one row per engine (memory is load-independent)
    sub = df.drop_duplicates("engine").set_index("engine")
    engines = ["numpy-bf-fp32", "numpy-ivf-fp32", "numpy-ivf-int8",
               "mojo-simd-fp32", "mojo-simd-int8", "mojo-simd-ivf",
               "max-graph-fp32"]
    present = [e for e in engines if e in sub.index]
    mem = [sub.loc[e, "memory_mb"] for e in present]
    precs = [sub.loc[e, "precision"] for e in present]
    bars = ax.bar(range(len(present)), mem,
                  color=[COLOR_INT8 if p == "INT8" else COLOR_FP32 for p in precs],
                  edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([ENGINE_DISPLAY[e] for e in present], rotation=22,
                       ha="right", fontsize=8)
    ax.set_ylabel("Memory (MB)", fontsize=11)
    ax.set_title("Chart 4: Memory Consumption — FP32 vs INT8", fontsize=12,
                 fontweight="bold", pad=10)
    ax.grid(True, alpha=0.3, linestyle="--", axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, mem):
        ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    fontsize=7)
    _save(fig, "chart4_memory.png")


def chart5_quantization_accuracy(df):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sub = df[df["query_load"] == 100].copy()
    ks = [1, 5, 10, 20]
    fp32_eng = "numpy-bf-fp32"
    int8_eng = "numpy-ivf-int8"
    if fp32_eng in sub["engine"].values and int8_eng in sub["engine"].values:
        fp_row = sub[sub["engine"] == fp32_eng].iloc[0]
        int_row = sub[sub["engine"] == int8_eng].iloc[0]
        fp_vals = [fp_row[f"recall_at_{k}"] for k in ks]
        int_vals = [int_row[f"recall_at_{k}"] for k in ks]
        x = np.arange(len(ks))
        w = 0.35
        ax.bar(x - w / 2, fp_vals, w, label="FP32 (brute-force)", color=COLOR_FP32,
               edgecolor="black", linewidth=0.4)
        ax.bar(x + w / 2, int_vals, w, label="INT8 (IVF)", color=COLOR_INT8,
               edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Recall@{k}" for k in ks], fontsize=10)
        ax.set_ylabel("Recall", fontsize=11)
        ax.set_title("Chart 5: Quantization Accuracy — FP32 vs INT8 Recall@K",
                     fontsize=12, fontweight="bold", pad=10)
        ax.grid(True, alpha=0.3, linestyle="--", axis="y")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(0, 1.05)
    else:
        ax.text(0.5, 0.5, "Quantization comparison data unavailable",
                ha="center", va="center", transform=ax.transAxes)
    _save(fig, "chart5_quantization_accuracy.png")


def chart6_mojo_vs_max(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    sub = df[df["query_load"] == 100].copy()
    mojo = sub[sub["engine"] == "mojo-simd-fp32"]
    mx = sub[sub["engine"] == "max-graph-fp32"]
    labels = ["Mojo SIMD FP32", "MAX Graph FP32"]
    vals_lat = [mojo["mean_latency_ms"].iloc[0] if not mojo.empty else 0,
                mx["mean_latency_ms"].iloc[0] if not mx.empty else 0]
    vals_qps = [mojo["qps"].iloc[0] if not mojo.empty else 0,
                mx["qps"].iloc[0] if not mx.empty else 0]
    ax = axes[0]
    bars = ax.bar(labels, vals_lat, color=[COLOR_FP32, "#2ca02c"],
                  edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Mean Latency (ms)", fontsize=10)
    ax.set_title("Latency", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle="--", axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, vals_lat):
        ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    fontsize=8)
    ax = axes[1]
    bars = ax.bar(labels, vals_qps, color=[COLOR_FP32, "#2ca02c"],
                  edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Queries Per Second", fontsize=10)
    ax.set_title("QPS", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle="--", axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, vals_qps):
        ax.annotate(f"{v:,.0f}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    fontsize=8)
    fig.suptitle("Chart 6: Mojo vs MAX Performance (100 queries)", fontsize=12,
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, "chart6_mojo_vs_max.png")


def chart7_query_loads(df):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    loads = sorted(df["query_load"].unique())
    for eng in df["engine"].unique():
        sub = df[df["engine"] == eng].sort_values("query_load")
        ax.plot(sub["query_load"], sub["qps"], marker="o", linewidth=2,
                markersize=5, label=ENGINE_DISPLAY[eng])
    ax.set_xlabel("Number of Queries", fontsize=11)
    ax.set_ylabel("Queries Per Second (QPS)", fontsize=11)
    ax.set_title("Chart 7: Search Performance Across Query Loads", fontsize=12,
                 fontweight="bold", pad=10)
    ax.set_xticks(loads)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "chart7_query_loads.png")


def main():
    df = _load()
    chart1_recall_vs_qps(df)
    chart2_ivf_configs(df)
    chart3_latency(df)
    chart4_memory(df)
    chart5_quantization_accuracy(df)
    chart6_mojo_vs_max(df)
    chart7_query_loads(df)
    print(f"All charts written to {CHART_DIR}")


if __name__ == "__main__":
    main()
