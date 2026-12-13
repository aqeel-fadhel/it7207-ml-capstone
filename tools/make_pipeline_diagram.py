"""Draw the workflow diagram (Figure 1 in the report): data preparation to cloud inference.

Run:  python tools/make_pipeline_diagram.py
Writes reports/figures/fig0_pipeline.png (and .svg). Numbers in the boxes are the
recorded results in reports/results/. The figure number is given by the report caption,
not inside the image.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "reports" / "figures" / "fig0_pipeline"

W, H = 2.55, 1.5           # box size
GAP = 0.22
COLS = [0.35 + i * (W + GAP) for i in range(5)]
RIGHT = COLS[-1] + W + 0.25
LANES = {                  # name: (y_bottom, height, fill, edge, title)
    "nb": (7.6, 2.2, "#e8f0fb", "#3d6fb6", "SageMaker notebook instance"),
    "s3": (5.35, 2.0, "#e6f4ea", "#2e8540", "Amazon S3"),
    "sm": (2.6, 2.5, "#fdf0e2", "#c26a00", "SageMaker AI"),
    "cl": (0.1, 2.2, "#f1ecf8", "#6b4fa0", "Client and evaluation (in the notebook)"),
}
INK = "#333333"


def box_y(lane):
    y0, h, *_ = LANES[lane]
    return y0 + (h - 0.4 - H) / 2  # room for the lane title


def box(ax, col, lane, title, body):
    x, y = COLS[col], box_y(lane)
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=LANES[lane][3], lw=2.0, zorder=2))
    ax.text(x + W / 2, y + H - 0.28, title, ha="center", va="center",
            fontsize=13.5, fontweight="bold", color="#1f1f1f", zorder=3)
    ax.text(x + W / 2, y + (H - 0.5) / 2, body, ha="center", va="center",
            fontsize=12, color=INK, linespacing=1.3, zorder=3)
    return {"l": (x, y + H / 2), "r": (x + W, y + H / 2),
            "t": (x + W / 2, y + H), "b": (x + W / 2, y), "x": x, "y": y}


def label(ax, x, y, text):
    ax.text(x, y, text, fontsize=11, style="italic", color=INK, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)


def arrow(ax, p, q, text=None, style="-|>", dashed=False, lx=0.0, ly=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=18, lw=1.8,
                                 color=INK, linestyle="--" if dashed else "-",
                                 zorder=1, shrinkA=2, shrinkB=2))
    if text:
        label(ax, (p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, text)


def path(ax, points, start_head=False):
    """Right-angled line through points, arrowhead at the end (and start if asked)."""
    xs, ys = zip(*points)
    ax.plot(xs[1:-1] if start_head else xs[:-1], ys[1:-1] if start_head else ys[:-1],
            color=INK, lw=1.8, zorder=1, solid_joinstyle="miter")
    ax.plot(xs, ys, color=INK, lw=1.8, zorder=1)
    arrow(ax, points[-2], points[-1])
    if start_head:
        arrow(ax, points[1], points[0])


def main():
    fig, ax = plt.subplots(figsize=(14.5, 10))
    ax.set_xlim(0, RIGHT + 0.1)
    ax.set_ylim(0, 9.9)
    ax.axis("off")

    for y0, h, fill, edge, title in LANES.values():
        ax.add_patch(FancyBboxPatch((0.1, y0), RIGHT - 0.1, h, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc=fill, ec=edge, lw=1.2, zorder=0))
        ax.text(0.35, y0 + h - 0.24, title, fontsize=13.5, fontweight="bold", color=edge, va="center")

    # Notebook: data preparation and model selection
    a = box(ax, 0, "nb", "1. Dataset", "AI4I 2020, 10,000 rows\nchecksum verified")
    b = box(ax, 1, "nb", "2. Split", "70/15/15 stratified\ntest set kept aside")
    c = box(ax, 2, "nb", "3. Features", "+ power, temp. gap\nranges fit on train")
    d = box(ax, 3, "nb", "4. Select", "validation F1\n0.71 -> 0.78")
    e = box(ax, 4, "nb", "5. Package", "v1.0.0 model\n+ metadata")
    for p, q in [(a, b), (b, c), (c, d), (d, e)]:
        arrow(ax, p["r"], q["l"])

    # S3
    s1 = box(ax, 1, "s3", "Prepared data", "train + validation\nCSV, label first")
    s2 = box(ax, 2, "s3", "Model artifact", "model.tar.gz\n69.6 KB")
    s3 = box(ax, 4, "s3", "Batch files", "test inputs (no labels)\npredictions .out")
    arrow(ax, b["b"], s1["t"], "upload")
    arrow(ax, e["b"], s3["t"], "test inputs", dashed=True)

    # SageMaker
    m1 = box(ax, 1, "sm", "6. Training job", "XGBoost 1.7-1\n124 s billable")
    m2 = box(ax, 2, "sm", "7. Model", "from saved artifact\nno retraining")
    m3 = box(ax, 3, "sm", "8a. Endpoint", "InService in 211 s\nmedian 11.8 ms")
    m4 = box(ax, 4, "sm", "8b. Batch Transform", "1,500 rows\n291 s in total")
    arrow(ax, s1["b"], m1["t"], "read")
    arrow(ax, (m1["x"] + W, m1["y"] + H - 0.2), (s2["x"], s2["y"] + 0.2), "writes", lx=0.05, ly=0.1)
    arrow(ax, s2["b"], m2["t"], "deploy")
    arrow(ax, m2["r"], m3["l"])
    top = m2["y"] + H + 0.22                              # above the boxes, below the lane title
    path(ax, [(m2["x"] + W - 0.35, m2["y"] + H), (m2["x"] + W - 0.35, top),
              (m4["x"] + 0.45, top), (m4["x"] + 0.45, m4["y"] + H)])
    arrow(ax, s3["b"], m4["t"], style="<|-|>")

    # Client and evaluation
    k1 = box(ax, 0, "cl", "Technician", "6 readings\n(JSON)")
    k2 = box(ax, 1, "cl", "9. Client", "checks inputs,\nsaved preprocessing")
    k3 = box(ax, 2, "cl", "Prediction", "class + score\n+ version 1.0.0")
    k4 = box(ax, 3, "cl", "10. Evaluate", "test F1 0.833\nmatches saved model")
    k5 = box(ax, 4, "cl", "11. Clean up", "recreated, deleted\nEndpoints (0)")
    for p, q in [(k1, k2), (k2, k3), (k4, k5)]:
        arrow(ax, p["r"], q["l"])
    # client <-> endpoint: right-angled route through the gap between the lanes
    gap_y = (LANES["cl"][0] + LANES["cl"][1] + LANES["sm"][0]) / 2
    path(ax, [(k2["x"] + W - 0.45, k2["y"] + H), (k2["x"] + W - 0.45, gap_y),
              (m3["x"] + 0.45, gap_y), (m3["x"] + 0.45, m3["y"])], start_head=True)
    label(ax, (k2["x"] + W + m3["x"]) / 2 + 0.2, gap_y, "InvokeEndpoint (CSV)")
    arrow(ax, (m3["x"] + W - 0.8, m3["y"]), (k4["x"] + W - 0.8, k4["y"] + H))
    path(ax, [(m4["x"] + 0.45, m4["y"]), (m4["x"] + 0.45, gap_y),
              (k4["x"] + W - 0.25, gap_y), (k4["x"] + W - 0.25, k4["y"] + H)])
    label(ax, m4["x"] + 0.45, gap_y, "predictions")

    fig.tight_layout(pad=0.3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, facecolor="white", bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".svg"), facecolor="white", bbox_inches="tight")
    print("Saved", OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
