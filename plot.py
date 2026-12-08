import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE = {
    "noisy":      dict(label="Noisy input", color="gray", marker="x", linestyle="--"),
    "wiener":     dict(label="Wiener", color="tab:green", marker="^"),
    "pretrained": dict(label="DeepFilterNet3 (pretrained)", color="tab:blue", marker="o"),
    "finetuned":  dict(label="DeepFilterNet3 (fine-tuned)", color="tab:orange", marker="s"),
}
PANELS = [("segsnr", "Segmental SNR gain", "output − input (dB)"),
          ("pesq", "PESQ", "predicted quality, 1–4.6"),
          ("stoi", "STOI", "intelligibility, 0–1")]

plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.titleweight": "bold", "axes.grid": True,
                     "grid.color": "lightgray", "axes.spines.top": False, "axes.spines.right": False})


def main():
    base = Path(sys.argv[1])
    d = defaultdict(dict)  # (noise, snr) -> system -> metrics
    for r in csv.DictReader(open(base / "metrics.csv")):
        d[(r["noise"], float(r["snr_in"]))][r["system"]] = {k: float(r[k]) for k, _, _ in PANELS}
    files = sorted({n for n, _ in d})
    snrs = sorted({s for _, s in d})

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), constrained_layout=True)
    for ax, (key, title, unit) in zip(axes, PANELS):
        for system, st in STYLE.items():
            v = np.array([[d[(n, s)][system][key] - (d[(n, s)]["noisy"][key] if key == "segsnr" else 0.0)
                           for n in files] for s in snrs])  # [snr, noise file]
            ax.plot(snrs, v.mean(axis=1), linewidth=2.5, markersize=8, **st)
        ax.set_xticks(snrs)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xlabel("Input SNR (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=14)
    fig.savefig(base / "scores_3metrics.pdf")
    print(f"wrote {base}/scores_3metrics.pdf")


if __name__ == "__main__":
    main()
