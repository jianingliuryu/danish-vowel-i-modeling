"""Redraw the published two-panel consistency figure from saved aggregate data.

Usage:
    python fig_all_systems_revised.py --data fig_all_systems_data.csv --out figures

Panel (a): original nine-label lexical counts, with 95% Wilson intervals.
Panel (b): original all-target TTS vowel-quality rates, without intervals.
The panels use different scoring procedures; compare absolute rates only
within each panel. No model predictions or experimental results are changed.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

BINS = ["0-.20", ".20-.40", ".40-.60", ".60-.80", ".80-1.00"]
TICKS = ["0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1"]
# Colour, marker, linestyle, linewidth, marker size.
STYLE = {
    "CharCNN":      ("#333333", "*", "-", 1.8, 8),
    "XLM-R":        ("#96918C", "P", "-", 1.5, 5.5),
    "SVM":          ("#B0A79A", "X", ":", 1.4, 5.5),
    "8B Base":      ("#963F4D", "o", "-", 1.2, 4.7),
    "Munin 8B":     ("#69816B", "s", "-.", 1.2, 4.7),
    "14B Base":     ("#805365", "D", "-", 1.2, 4.7),
    "8B Instruct":  ("#C8916B", "^", "--", 1.2, 5),
    "14B Instruct": ("#9C8042", "v", "--", 1.2, 5),
}
# Original values from fig_all_systems.py / Table tab:consistency-bins-tts.
TTS = {
    "CharCNN":       [33.2, 34.4, 18.1, 17.4, 2.4],
    "Chatterbox v2": [35.7, 28.5, 27.5, 25.3, 14.8],
    "Røst 500M":     [42.1, 28.6, 34.9, 32.6, 16.5],
    "Chatterbox v3": [52.2, 47.3, 36.0, 35.1, 20.4],
    "Røst 350M":     [58.8, 55.4, 56.3, 51.9, 42.8],
}
TTS_STYLE = {
    "CharCNN":       STYLE["CharCNN"],
    "Chatterbox v2": ("#C8916B", "o", "-", 1.5, 5),
    "Røst 500M":     ("#69816B", "s", "--", 1.5, 5),
    "Chatterbox v3": ("#963F4D", "^", "-", 1.5, 5.5),
    "Røst 350M":     ("#9C8042", "D", "--", 1.5, 5),
}


def wilson(k, n, z=1.96):
    p = np.divide(k, n, out=np.full(n.shape, np.nan, dtype=float), where=n > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        den = 1 + z**2 / n
        mid = (p + z**2 / (2*n)) / den
        half = z*np.sqrt(p*(1-p)/n + z**2/(4*n**2))/den
    return p, mid-half, mid+half


def read_data(path):
    tab = pd.read_csv(path, dtype={"system": str, "bin": str})
    required = {"system", "bin", "n", "errors"}
    if not required.issubset(tab.columns):
        raise ValueError(f"CSV missing columns: {required-set(tab.columns)}")
    if tab.duplicated(["system", "bin"]).any():
        raise ValueError("Duplicate system/bin rows in CSV.")
    for col in ["n", "errors"]:
        tab[col] = pd.to_numeric(tab[col], errors="raise")
        if not np.isfinite(tab[col]).all() or (tab[col] % 1 != 0).any():
            raise ValueError(f"Invalid counts: {col}")
    if ((tab.n < 0) | (tab.errors < 0) | (tab.errors > tab.n)).any():
        raise ValueError("Invalid error/sample counts.")
    for system, group in tab.groupby("system"):
        if set(group.bin) != set(BINS):
            raise ValueError(f"Unexpected or missing consistency bins for {system}.")
    unknown = set(tab.system) - set(STYLE)
    if unknown:
        raise ValueError(f"Unknown systems: {unknown}")
    if "CharCNN" not in set(tab.system):
        raise ValueError("Missing CharCNN reference.")
    return tab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="fig_all_systems_data.csv")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--no-tts", action="store_true")
    args = parser.parse_args()
    tab = read_data(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(BINS))

    if args.no_tts:
        fig, axa = plt.subplots(figsize=(3.55, 3.25), layout="constrained")
        axes = [axa]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.25),
                                 sharey=True, layout="constrained")
        axa = axes[0]

    names = [s for s in STYLE if s in set(tab.system) and s != "CharCNN"]
    names.append("CharCNN")
    for name in names:
        c, mk, ls, lw, ms = STYLE[name]
        d = tab[tab.system == name].set_index("bin").loc[BINS]
        p, lo, hi = wilson(d.errors.to_numpy(dtype=float), d.n.to_numpy(dtype=float))
        axa.errorbar(x, 100*p,
                     yerr=np.maximum(0, [100*(p-lo), 100*(hi-p)]),
                     color=c, marker=mk, linestyle=ls, linewidth=lw,
                     markersize=ms, elinewidth=0.8, capsize=1.5,
                     label=name, zorder=4 if name == "CharCNN" else 3)
    axa.set_title("(a) Lexical prediction (nine labels)", loc="left")
    handles, labels = axa.get_legend_handles_labels()
    order = [labels.index("CharCNN")] + [i for i, n in enumerate(labels) if n != "CharCNN"]
    axa.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper right", ncols=2 if len(order)>5 else 1,
               columnspacing=0.9, handlelength=1.6, handletextpad=0.4)

    if not args.no_tts:
        axb = axes[1]
        for name, (c, mk, ls, lw, ms) in TTS_STYLE.items():
            axb.plot(x, TTS[name], color=c, marker=mk, linestyle=ls,
                     linewidth=lw, markersize=ms, label=name,
                     zorder=4 if name == "CharCNN" else 3)
        axb.set_title("(b) Text-to-speech (vowel quality)", loc="left")
        axb.legend(loc="upper right", handlelength=1.8, handletextpad=0.4)

    for ax in axes:
        ax.set_xticks(x, TICKS)
        ax.set_ylim(0, 90)
        ax.yaxis.set_major_locator(MultipleLocator(20))
        ax.margins(x=0.075)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#C9C5C0", linestyle="--", linewidth=0.55, alpha=0.7)
    axa.set_ylabel("Error rate (%)")
    if args.no_tts:
        axa.set_xlabel("Consistency of the gold pronunciation")
    else:
        fig.supxlabel("Consistency of the gold pronunciation", fontsize=10)

    pdf = out / "fig_all_systems.pdf"
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()
