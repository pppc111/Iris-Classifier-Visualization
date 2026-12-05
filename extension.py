from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from tasks import _draw_observations_3d, _draw_plane, _draw_probability_probes


def main():
    """任务 4：生成三维叠加图与固定两项特征的概率曲线。
    读取 Iris 中的 versicolor 和 virginica，拟合二分类逻辑回归。
    左图叠加决策平面、概率探针和空心实测点，右图固定萼片宽度与花瓣长度，只改变花瓣宽度。两图的编号对应相同的三个查询点。
    将图保存到 outputs/task4_extension.png，并在终端打印查询结果。
    """
    iris = load_iris()
    mask = iris.target > 0
    X = iris.data[mask][:, [1, 2, 3]]
    y = iris.target[mask]
    model = LogisticRegression(max_iter=1000).fit(X, y)

    w2, w3, w4 = model.coef_[0]
    x2, x3 = 3.0, 5.0
    x4_tie = -(w2 * x2 + w3 * x3 + model.intercept_[0]) / w4

    selected_widths = np.array([1.20, x4_tie, 1.90])
    three_probes = np.column_stack((
        np.full_like(selected_widths, x2),
        np.full_like(selected_widths, x3),
        selected_widths,
    ))
    virginica_col = list(model.classes_).index(2)
    probability = model.predict_proba(three_probes)[:, virginica_col]

    fig = plt.figure(figsize=(12, 5.8), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=(1.4, 1))
    ax = fig.add_subplot(grid[0, 0], projection="3d")
    profile_ax = fig.add_subplot(grid[0, 1])

    _draw_plane(ax, model, X)
    _draw_probability_probes(
        ax, model, X, counts=(11, 15, 11), size=7, alpha=1.0,
    )
    _draw_observations_3d(ax, X, y, hollow_black=True)

    ax.plot(
        *three_probes.T, color="black", linewidth=1.4,
        marker="o", markerfacecolor="white", markeredgecolor="black",
        markersize=5, zorder=20,
    )
    for number, (a, b, c) in enumerate(three_probes, start=1):
        ax.text(a, b, c, f"  {number}", fontweight="bold", zorder=21,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))

    handles, _ = ax.get_legend_handles_labels()
    plane_key = Patch(
        facecolor="slategray", alpha=0.35, label="P(virginica) = 0.5",
    )
    ax.legend(handles=[plane_key, *handles], loc="upper left")
    ax.set_title("Decision plane and probability probes")

    widths = np.linspace(X[:, 2].min(), X[:, 2].max(), 240)
    profile = np.column_stack((
        np.full_like(widths, x2),
        np.full_like(widths, x3),
        widths,
    ))
    profile_q = model.predict_proba(profile)[:, virginica_col]

    profile_ax.plot(widths, profile_q, color="#22486b", linewidth=2.3)
    profile_ax.axhline(0.5, color="slategray", linestyle="--", linewidth=1)
    profile_ax.axvline(x4_tie, color="slategray", linestyle="--", linewidth=1)
    profile_ax.scatter(
        selected_widths, probability, s=30,
        facecolors="white", edgecolors="black", zorder=3,
    )
    for number, (width, q) in enumerate(
        zip(selected_widths, probability), start=1,
    ):
        profile_ax.annotate(
            f"{number}   {width:.2f} cm, {q:.0%}",
            (width, q), xytext=(7, -14), textcoords="offset points",
            fontsize=9,
        )

    profile_ax.set(
        title="Fixed sepal width 3.00 cm\nFixed petal length 5.00 cm",
        xlabel="Petal width (cm)", ylabel="P(virginica)", ylim=(0, 1),
    )
    profile_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    profile_ax.grid(alpha=0.22)

    outfile = Path(__file__).resolve().parent / "outputs" / "task4_extension.png"
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=160)
    plt.close(fig)

    for row, q in zip(three_probes, probability):
        print(f"x2={row[0]:.2f}, x3={row[1]:.2f}, x4={row[2]:.5f} cm: q={q:.4f}")
    print("Saved", outfile)


if __name__ == "__main__":
    main()