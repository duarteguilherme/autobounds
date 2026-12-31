"""Summarize paired coverage, including missed intervals in the denominator."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path("reports")


def summarize():
    data = pd.concat(pd.read_csv(BASE / f"ci-{name}.csv")
                     for name in ["gradient", "frontdoor", "boundary"])
    assert not data.duplicated(["case", "method", "draw"]).any()
    assert (data.groupby(["case", "draw"]).method.nunique() == 4).all()
    rows = []
    for (case, method), d in data.groupby(["case", "method"]):
        assert len(d) == 1000
        ok = d.valid
        coverage = d.covered.mean()
        rows.append(dict(case=case, method=method, n_datasets=len(d),
                         returned=ok.mean(), coverage=coverage,
                         mcse=np.sqrt(coverage*(1-coverage)/len(d)),
                         conditional_coverage=d.loc[ok, "covered"].mean(),
                         mean_width=d.width.mean(), mean_ms=d.ms.mean(),
                         anchor_repair=d.anchor_repair.mean(),
                         subsample_repair=d.repair_rate.mean(),
                         dropped_or_unresolved=d.unresolved.mean(),
                         rejections=d.rejected.eq(True).sum() if method=="repair" else None))
    df = pd.DataFrame(rows)
    df.to_csv(BASE / "ci-summary.csv", index=False, float_format="%.8g")
    return df


def plot(df):
    grid = [1, 2, 5, 10, 20, 30, 50, 100]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.7), sharey=True)
    palette = [("CP", "CP projection", "#116451", "o"),
               ("KL", "KL projection", "#799923", "x"),
               ("ordinary", "Ordinary subsampling", "#bf521d", "s"),
               ("repair", "KL-repaired subsampling", "#234898", "o")]
    for ax, name in zip(axes, ["rare outcome", "rare arm", "weak overlap"]):
        ax.axhline(95, color="#66778a", ls="--", lw=1)
        for method, label, color, marker in palette:
            y = df[df.method == method].set_index("case").coverage
            ax.plot(grid, [100*y[f"{name} {i}"] for i in grid], color=color,
                    label=label, marker=marker, lw=2, ms=4)
        ax.set_title(name.capitalize(), loc="left", weight="bold")
        ax.set_xscale("log")
        ax.set_xticks(grid, labels=grid)
        ax.minorticks_off()
        ax.set_ylim(28, 103)
        ax.set_yticks([30, 50, 70, 90, 95, 100])
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Whole-set coverage (%)")
    fig.subplots_adjust(bottom=.21, top=.75, left=.068, right=.985, wspace=.11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.055, .93), ncol=4, frameon=False)
    fig.text(.06, .95, "Coverage at a nominal 95% across 1,000 datasets per design",
             weight="bold", fontsize=15)
    fig.text(.5, .085, "Expected observations in the sparse cell or arm (log scale)",
             ha="center", fontsize=11)
    fig.text(.5, .022, "Sample size 1,000. Each subsampling method uses 1,000 draws. "
             "The dashed line marks 95%.", ha="center", color="#495466")
    fig.savefig(BASE / "ci-sparsity.png", dpi=150)


if __name__ == "__main__":
    plot(summarize())
