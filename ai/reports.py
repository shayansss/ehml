"""Print EHML results and save figures without an interactive display."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import LogLocator, MaxNLocator

plt.switch_backend("Agg")
PLOT_STYLE = {"font.size": 14, "axes.titlesize": 17, "axes.labelsize": 17}


def plot_transformations(distributions):
    """Compare pooled feature and target distributions for Figure 6."""

    titles = (
        "Original Data",
        "Normalization Transformation",
        "Yeo-Johnson Transformation",
        "Cube-Root Transformation",
        "Full Transformation",
    )
    colors = ("blue", "green", "magenta", "purple", "red")
    with plt.rc_context(PLOT_STYLE), sns.axes_style("white"):
        fig, axes = plt.subplots(2, 5, figsize=(21, 8))
        for row, key in enumerate(("node_features", "targets")):
            label = key.replace("_", " ").title()
            fig.text(1.0, (0.73, 0.29)[row], label, va="center", rotation=-90)
            for col, data in enumerate(distributions):
                ax = axes[row, col]
                ax.hist(
                    np.asarray(data[key]).ravel(),
                    bins=50,
                    color=colors[col],
                    alpha=0.7,
                )
                ax.set_yscale("log")
                if row == 0:
                    ax.set_title(titles[col], color=colors[col], y=1.05)
                else:
                    ax.set_xlabel("Value", fontsize=14)
                if col == 0:
                    ax.set_ylabel("Count", fontsize=14)
        fig.tight_layout()
        fig.savefig("transformation.pdf", bbox_inches="tight")
        plt.close(fig)
    print("Saved transformation.pdf")


def plot_validation(loss_labels):
    """Compare the six methods at a common MSE scale in Figures 7 and 8."""

    with plt.rc_context(PLOT_STYLE):
        for model_type in ("combined", "gnn"):
            fig, axes = plt.subplots(4, 2, figsize=(10, 14))
            for exp_num, ax in enumerate(axes.flat, start=1):
                for loss, label in loss_labels.items():
                    path = (
                        Path("res")
                        / f"params_{loss}_{exp_num}_{model_type}.pkl"
                    )
                    with path.open("rb") as file:
                        data = pickle.load(file)
                    errors = data["mse_valid"]
                    marker = "o" if len(errors) == 1 else None
                    ax.plot(errors, label=label, marker=marker)
                passes = data["num_message_passings"]
                ratio = data["compression_ratio"]
                ax.set_title(f"#Message passings: {passes} | CR:{ratio}")
                if exp_num >= 7:
                    ax.set_xlabel("Epoch")
                if exp_num % 2:
                    ax.set_ylabel("Validation error")
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
                ax.set_ylim(0.02, 20)
                ax.xaxis.set_major_locator(
                    MaxNLocator(integer=True, min_n_ticks=1)
                )
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=3)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            fig.savefig(f"{model_type}.pdf")
            plt.close(fig)
            print(f"Saved {model_type}.pdf")


def _print_mse(table, loss_labels):
    """Print one row per training method with grouped model headings."""

    labeled = table.rename(index={**loss_labels, "mse": "L2 loss"})
    print(labeled.to_string(float_format="{:.2f}".format))


def knee_results(results, loss_labels):
    """Print paired knee MSEs and use the same values for Figure 9."""

    rows = []
    for (ratio, passes), groups in results.items():
        columns = {}
        for label, scores in groups.items():
            columns[label, "With AE"] = scores["combined"]
            columns[label, "Without AE"] = scores["gnn"]
        table = pd.DataFrame(columns, index=list(loss_labels)).round(2)
        print(f"\nKnee MSE (ratio {ratio}, {passes} message passes)")
        _print_mse(table, loss_labels)

        for (augmentation, ae), values in table.items():
            for loss, mse in values.items():
                rows.append(
                    {
                        "Augmentation": "Yes"
                        if augmentation == "With augmentation"
                        else "No",
                        "AE": "Yes" if ae == "With AE" else "No",
                        "Loss": loss_labels[loss],
                        "MSE": mse,
                    }
                )
    with sns.axes_style("darkgrid"), sns.plotting_context(font_scale=0.9):
        grid = sns.catplot(
            data=pd.DataFrame(rows),
            kind="box",
            x="Loss",
            y="MSE",
            col="AE",
            row="Augmentation",
        )
        grid.set(yscale="log")
        grid.tick_params(axis="x", rotation=30)
        grid.figure.tight_layout()
        grid.figure.savefig("3d_boxplot.pdf")
        plt.close(grid.figure)
    print("Saved 3d_boxplot.pdf")


def tissue_results(results, loss_labels):
    """Print tissue MSEs grouped by message passes and compression ratio."""

    for passes, groups in results.items():
        columns = {}
        for ratio, scores in groups.items():
            label = f"Ratio {ratio}"
            columns[label, "Without AE"] = scores["gnn"]
            columns[label, "With AE"] = scores["combined"]
        table = pd.DataFrame(columns, index=list(loss_labels)).round(2)
        print(f"\nTissue MSE ({passes} message passes)")
        _print_mse(table, loss_labels)


def get_time_data(model_dir, scale):
    """Return per-simulation minutes and seconds alongside raw seconds."""

    folder = Path("gnn_datasets") / model_dir
    hf = pd.read_csv(folder / "time_hf.csv", header=None)
    lf = pd.read_csv(folder / "time_lf.csv", header=None)
    raw = pd.concat([hf, lf], axis=1)
    raw.index = pd.RangeIndex(1, len(hf) + 1, name=scale)
    raw.columns = pd.Index(["High", "Low"], name="Model fidelity")
    seconds = raw.astype(int)
    details = pd.concat(
        [
            seconds["High"] // 60,
            seconds["High"] % 60,
            seconds["Low"] // 60,
            seconds["Low"] % 60,
        ],
        axis=1,
    )
    details.columns = pd.MultiIndex.from_product([raw.columns, ["Min", "Sec"]])
    return details, raw


def runtimes():
    """Summarize raw run times in minutes with sample standard deviations."""

    scales = {
        "Simple_3D": "Small-scale simulation",
        "knee": "Large-scale simulation",
    }
    columns = {}
    for model_dir, scale in scales.items():
        details, raw = get_time_data(model_dir, scale)
        print(f"\n{scale}")
        print(details.rename_axis("Case").to_string())
        minutes = raw / 60
        means = minutes.mean().map("{:.2f}".format)
        deviations = minutes.std().map("{:.2f}".format)
        columns[scale] = means + " +/- " + deviations

    print("\nRuntime in minutes (mean +/- sample standard deviation)")
    print(pd.DataFrame(columns).reset_index().to_string(index=False))
