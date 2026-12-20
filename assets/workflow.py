"""Create the EHML workflow diagram for the README.

The meshes are schematic. The central panel summarizes training options
evaluated across experiments.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUTPUT = Path(__file__).with_suffix(".png")
INK = "#17283b"
GREY = "#536477"
PALE = "#dae2e9"
BLUE = "#286f9b"
TEAL = "#087f79"
LIGHT = "#78b4ad"
ORANGE = "#b46b35"


def arrow(ax, x1, x2, y, color=GREY):
    ax.add_patch(FancyArrowPatch(
        (x1, y), (x2, y), arrowstyle="-|>", mutation_scale=12,
        linewidth=1.5, color=color,
        shrinkA=0, shrinkB=0,
    ))


def box(ax, x, width, edge, face):
    ax.add_patch(FancyBboxPatch(
        (x, 0.30), width, 1.94,
        boxstyle="round,pad=0.035,rounding_size=0.09",
        linewidth=1.15, edgecolor=edge, facecolor=face,
    ))


def label(ax, x, y, value, size=10, color=GREY, bold=False):
    ax.text(x, y, value, ha="center", va="center", color=color, fontsize=size,
            weight="bold" if bold else "normal", linespacing=1.23)


def tissue(ax, cx):
    """Three visible faces of a small hexahedral tissue mesh."""
    def line(u, v, w):
        u, v, w = np.broadcast_arrays(u, v, w)
        x = cx + 1.02 * (u - 0.5) + 0.38 * (v - 0.5)
        y = 0.85 + 0.27 * v + 0.48 * w
        ax.plot(x, y, color=BLUE, lw=0.76, solid_capstyle="round")

    for u in np.linspace(0, 1, 7):
        line(u, 0, [0, 1])
        line(u, [0, 1], 1)
    for v in np.linspace(0, 1, 4):
        line([0, 1], v, 1)
        line(1, v, [0, 1])
    for w in np.linspace(0, 1, 4):
        line([0, 1], 0, w)
        line(1, [0, 1], w)


def knee(ax, cx):
    """Frontal schematic of femoral and tibial cartilage in section."""
    def strip(x, y, thickness):
        dx, dy = np.gradient(x), np.gradient(y)
        scale = thickness / np.hypot(dx, dy)
        a, b = -dy * scale, dx * scale
        for t in (0, 0.5, 1):
            ax.plot(x + a * t, y + b * t, color=BLUE, lw=0.8)
        ax.plot(np.stack((x, x + a)), np.stack((y, y + b)), color=BLUE, lw=0.66)

    for sign in (-1, 1):
        angle = np.linspace(-1.06, 1.51, 14)
        x = cx + sign * (0.445 + 0.42 * np.sin(angle))
        y = 1.59 - 0.5 * np.cos(angle)
        strip(x, y, sign * 0.14)
        u = np.linspace(-1, 1, 10)
        strip(cx + sign * (0.445 + 0.36 * u), 1.025 + 0.094 * u**2, -sign * 0.152)


def augment(ax, x, y):
    """Show an original mesh and a rotated version."""
    for angle, color, style in [(0, LIGHT, "--"), (0.46, TEAL, "-")]:
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        for t in (-0.126, 0, 0.126):
            for line in ([[t, t], [-0.126, 0.126]], [[-0.126, 0.126], [t, t]]):
                dx, dy = rotation @ line
                ax.plot(x + dx, y + dy, color=color, ls=style, lw=0.82)


def transform(ax, x, y):
    """Cube-root transform against the identity."""
    u = np.linspace(-1, 1, 201)
    ax.plot(x + 0.18*u, y + 0.15*u, color=LIGHT, lw=0.9, ls="--")
    ax.plot(x + 0.18*u, y + 0.15*np.cbrt(u), color=TEAL, lw=1.3)
    ax.plot([x-0.20, x+0.20], [y, y], color=LIGHT, lw=0.55)
    ax.plot([x, x], [y-0.17, y+0.17], color=LIGHT, lw=0.55)


def autoencoder(ax, x, y):
    """Show the encoder bottleneck and reconstruction."""
    layers = []
    for dx, count in zip((-0.18, 0, 0.18), (4, 2, 4)):
        ys = y + 0.096 * (np.arange(count) - (count - 1) / 2)
        layers.append(np.column_stack((np.full(count, x + dx), ys)))
    for left, right in zip(layers, layers[1:]):
        for a in left:
            for b in right:
                ax.plot(*np.stack([a, b]).T, color=LIGHT, lw=0.65)
    ax.scatter(*np.vstack(layers).T, s=9, color=TEAL, edgecolors="white", lw=0.3, zorder=3)


def losses(ax, x, y):
    """Highlight the largest nodal error in a schematic set of losses."""
    heights = np.array([0.11, 0.20, 0.08, 0.30, 0.155])
    ax.bar(x + 0.078*np.arange(-2, 3), heights, width=0.054, bottom=y-0.15,
           color=[LIGHT, TEAL, LIGHT, "#065953", TEAL])


def subgraph(ax, x, y):
    """Highlight the center node of a sampled neighborhood."""
    xy = np.array([
        [-0.20, 0.06], [-0.055, 0.15], [-0.11, -0.10], [0.02, 0],
        [0.14, 0.12], [0.12, -0.14], [0.21, 0.00],
    ]) + [x, y]
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (2, 3),
             (2, 5), (3, 4), (3, 5), (4, 5), (4, 6), (5, 6)]
    for a, b in edges:
        ax.plot(*xy[[a, b]].T, color=TEAL if 3 in (a, b) else LIGHT, lw=0.7)
    ax.scatter(*xy.T, c=[LIGHT, TEAL, TEAL, ORANGE, TEAL, TEAL, LIGHT],
               s=[9, 9, 9, 18, 9, 9, 9], edgecolors="white", lw=0.3, zorder=3)


def nested_loop(ax, x, y):
    """Outer batch preparation and inner optimization loop."""
    for w, h, color in [(0.19, 0.137, TEAL), (0.098, 0.060, LIGHT)]:
        ax.add_patch(FancyBboxPatch(
            (x-w, y-h), 2*w, 2*h, boxstyle="round,pad=0,rounding_size=0.045",
            edgecolor=color, facecolor="none", lw=0.95,
        ))
        ax.plot(x, y+h, color=color, marker=">", ms=3.4)
        ax.plot(x, y-h, color=color, marker="<", ms=3.4)


def extensions(ax):
    box(ax, 3.26, 5.57, "#9ccbc5", "#f2f9f8")
    label(ax, 6.045, 1.96, "EHML extensions to GNN training", 11.7, TEAL, True)
    columns = [
        (3.635, [
            (augment, "Physics-constrained\naugmentation"),
            (transform, "Feature preprocessing\n(Yeo–Johnson, cube root)"),
            (autoencoder, "Denoising autoencoder\nfor feature compression"),
        ]),
        (6.355, [
            (losses, "Cost-sensitive\nloss functions"),
            (subgraph, "Static and dynamic\nsubgraph resampling"),
            (nested_loop, "Memory-efficient\nnested training loop"),
        ]),
    ]
    for x, methods in columns:
        for y, (draw, caption) in zip((1.515, 1.045, 0.575), methods):
            draw(ax, x, y)
            ax.text(x + 0.34, y, caption, va="center", color=GREY,
                    fontsize=9.4, linespacing=1.12)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(12, 4.12))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 12), ylim=(0, 4.12))
    ax.axis("off")
    ax.text(0.42, 3.70, "EHML", fontsize=33, weight="bold", color=INK, va="center")
    ax.text(2.31, 3.70, "From tissue-scale training to knee-scale prediction",
            fontsize=16, weight="bold", color=INK, va="center")
    for y in (3.20, 2.53):
        ax.plot([0.42, 11.58], [y, y], color=PALE, linewidth=1)

    ax.text(0.46, 2.865, "HML CORE", fontsize=9.5, weight="bold", color=ORANGE, va="center")
    label(ax, 2.92, 2.865, "Low-fidelity FEM", 11.4, BLUE, True)
    arrow(ax, 4.13, 4.84, 2.865)
    label(ax, 6.16, 2.865, "Neural network", 11.4, TEAL, True)
    arrow(ax, 7.47, 8.18, 2.865, TEAL)
    label(ax, 9.91, 2.865, "High-fidelity prediction", 11.4, INK, True)

    box(ax, 0.46, 2.13, "#afc9d8", "#f4f8fa")
    label(ax, 1.525, 1.96, "Tissue simulations", 11.5, BLUE, True)
    tissue(ax, 1.525)
    label(ax, 1.525, 0.565, "Paired LF and HF data", 9.8)
    arrow(ax, 2.68, 3.17, 1.27)

    extensions(ax)

    arrow(ax, 8.92, 9.41, 1.27, TEAL)
    label(ax, 10.535, 1.96, "Knee prediction", 11.5, INK, True)
    knee(ax, 10.535)
    label(ax, 10.535, 0.565, "No retraining", 10.5, TEAL, True)

    fig.savefig(OUTPUT, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
