"""Generate report tables and plots from the saved experiment outputs."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def table(path, caption, label, header, rows):
    text = (
        "\\begin{table}[h]\n\\caption{"
        + caption
        + "}\n\\label{"
        + label
        + "}\n\\centering\\small\n\\begin{tabular}{"
        + "l"
        + "r" * (len(header) - 1)
        + "}\n\\toprule\n"
    )
    text += " & ".join(header) + " \\\\\n\\midrule\n"
    for row in rows:
        text += " & ".join(map(str, row)) + " \\\\\n"
    text += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    Path(path).write_text(text)


def main():
    r = json.loads(Path("final_results.json").read_text())["experiments"]
    cv = json.loads(Path("cv_results.json").read_text())
    table(
        "cv_table.tex",
        "Five-fold development validation: mean $\\pm$ sample standard deviation, in percent. Folds share the same fixed model settings.",
        "tab:cv",
        ["Model", "Accuracy", "Recall", "F1"],
        [
            [m]
            + [
                f"{np.mean([z[k] for z in cv[m]])*100:.3f} $\\pm$ {np.std([z[k] for z in cv[m]],ddof=1)*100:.3f}"
                for k in ["accuracy", "recall", "f1"]
            ]
            for m in cv
        ],
    )
    table(
        "test_table.tex",
        "Reserved random test: all rates in percent; phishing is positive. FP and FN are counts.",
        "tab:test",
        ["Model", "Accuracy", "Recall", "F1", "FPR", "FP", "FN"],
        [
            [m]
            + [f"{v[k]*100:.3f}" for k in ["accuracy", "recall", "f1", "fpr"]]
            + [v["fp"], v["fn"]]
            for m, v in r["random_test_all"]["models"].items()
        ],
    )
    table(
        "host_table.tex",
        "Hostname-disjoint holdout: 38,256 URLs, no shared hostname strings. Rates are percentages.",
        "tab:host",
        ["Model", "Accuracy", "Recall", "FPR", "FP", "FN"],
        [
            [m]
            + [f"{v[k]*100:.3f}" for k in ["accuracy", "recall", "fpr"]]
            + [v["fp"], v["fn"]]
            for m, v in r["hostname_holdout_all"]["models"].items()
        ],
    )
    table(
        "ranking_table.tex",
        "Random-test score ranking metrics (unit interval) and positive predictive value at threshold 0.5.",
        "tab:ranking",
        ["Model", "ROC-AUC", "AP", "Precision (\\%)"],
        [
            [
                m,
                f"{v['roc_auc']:.5f}",
                f"{v['average_precision']:.5f}",
                f"{v['precision']*100:.3f}",
            ]
            for m, v in r["random_test_all"]["models"].items()
        ],
    )
    fig, axs = plt.subplots(2, 1, figsize=(3.35, 3.5), layout="constrained")
    for ax, s, title in zip(
        axs,
        ["random_test", "hostname_holdout"],
        ["Reserved random test", "Hostname-disjoint holdout"],
    ):
        x = np.arange(3)
        ms = ["LR", "RF", "XGB"]
        ax.bar(
            x - 0.18,
            [r[s + "_all"]["models"][m]["recall"] * 100 for m in ms],
            0.36,
            label="All features",
            color="#235a80",
        )
        ax.bar(
            x + 0.18,
            [r[s + "_no_https"]["models"][m]["recall"] * 100 for m in ms],
            0.36,
            label="Without HTTPS",
            color="#c68438",
        )
        ax.set_xticks(x, ms)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Phishing recall (%)", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axs[0].legend(fontsize=7, loc="lower right")
    fig.savefig("ablation.pdf")
    fig.savefig("ablation.png", dpi=200)


if __name__ == "__main__":
    main()
