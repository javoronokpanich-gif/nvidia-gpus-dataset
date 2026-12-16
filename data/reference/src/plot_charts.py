from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "nvidia_gpus.csv"
CHARTS_DIR = BASE_DIR / "charts"

ARCH_ORDER = ["Pascal", "Turing", "Ampere", "Ada Lovelace", "Blackwell"]


def generate_charts(data_path=DATA_PATH, charts_dir=CHARTS_DIR):
    df = pd.read_csv(data_path)
    charts_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    arch_stats = (
        df.groupby("architecture")[["rel_perf_index", "perf_per_100w"]]
        .mean()
        .reindex(ARCH_ORDER)
    )
    fig, ax1 = plt.subplots(figsize=(9, 5))
    x = range(len(arch_stats))
    bars = ax1.bar(x, arch_stats["rel_perf_index"], width=0.55, color="#76b900", label="Mean Relative Performance")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(arch_stats.index)
    ax1.set_ylabel("Mean Relative Performance (RTX 4090 = 100)")
    ax1.set_title("NVIDIA GeForce: Performance & Efficiency by Architecture")

    ax2 = ax1.twinx()
    ax2.plot(list(x), arch_stats["perf_per_100w"], color="#1f2937", marker="o", linewidth=2.2, label="Mean Perf per 100W")
    ax2.set_ylabel("Mean Performance per 100W")

    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=9)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(charts_dir / "architecture_performance_efficiency.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"desktop": "#76b900", "laptop": "#2563eb"}
    for ff, grp in df.groupby("form_factor"):
        ax.scatter(grp["tdp_watts"], grp["rel_perf_index"], s=65, alpha=0.85, color=colors.get(ff, "#555555"), label=ff.capitalize())

    for _, row in df.nlargest(4, "rel_perf_index").iterrows():
        ax.annotate(row["model_name"].replace("GeForce ", ""), (row["tdp_watts"], row["rel_perf_index"]), xytext=(5, 4), textcoords="offset points", fontsize=8)

    ax.set_xlabel("TDP (Watts)")
    ax.set_ylabel("Relative Performance Index (RTX 4090 = 100)")
    ax.set_title("NVIDIA GeForce: TDP vs Relative Performance (Desktop vs Laptop)")
    ax.legend(title="Form Factor")
    fig.tight_layout()
    fig.savefig(charts_dir / "tdp_vs_performance.png", dpi=150)
    plt.close(fig)

    top_val = df.dropna(subset=["perf_per_100usd"]).nlargest(10, "perf_per_100usd").sort_values("perf_per_100usd")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(top_val["model_name"].str.replace("GeForce ", "", regex=False), top_val["perf_per_100usd"], color="#0ea5e9")
    ax.set_xlabel("Performance per $100 MSRP")
    ax.set_title("Top 10 NVIDIA GeForce GPUs by Value (Performance per $100 MSRP)")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.15, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, top_val["perf_per_100usd"].max() * 1.15)
    fig.tight_layout()
    fig.savefig(charts_dir / "top10_value_per_100usd.png", dpi=150)
    plt.close(fig)

    return sorted(p.name for p in charts_dir.glob("*.png"))
