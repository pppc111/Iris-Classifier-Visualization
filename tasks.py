"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap

SPECIES = ("setosa", "versicolor", "virginica")
POINT_COLORS = ("#2166ac", "#b35806", "#762a83")
REGION_COLORS = ("#deebf7", "#fee8c8", "#efedf5")

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """任务 1A：绘制二维预测区域，并在背景上叠加实测样本。
    xx、yy 是花瓣长宽的坐标网格，region 是每个网格位置的预测类别。
    X 是实测花瓣长宽，y 是真实类别。图直接画到传入的 ax 上。
    """
    ax.pcolormesh(
        xx, yy, region, shading="nearest", vmin=-0.5, vmax=2.5,
        cmap=ListedColormap(REGION_COLORS),
    )
    for class_id, name in enumerate(SPECIES):
        rows = X[y == class_id]
        ax.scatter(
            rows[:, 0], rows[:, 1], s=27, c=POINT_COLORS[class_id],
            edgecolors="white", linewidths=0.45, label=name,
        )
    ax.set(
        xlabel="Petal length (cm)", ylabel="Petal width (cm)",
        xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),
        title="Predicted regions and measured flowers",
    )
    ax.legend(title="Observed species", loc="upper left")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """任务 1B：为每个物种画一张二维概率图，并标出探针 A。
    probabilities 的最后一维按 class_names 的顺序存放类别概率。
    axes 中每个子图显示一个类别，所有色条使用相同的 0 到 1 范围。
    """
    levels = np.linspace(0.0, 1.0, 21)
    for index, (ax, name) in enumerate(zip(axes, class_names)):
        field = ax.contourf(
            xx, yy, probabilities[..., index], levels=levels, cmap="viridis"
        )
        ax.scatter(
            5.0, 1.2,
            marker="D", s=45,
            facecolors="white", edgecolors="black",
            zorder=5,
        )
        ax.annotate(
            "A", xy=(5.0, 1.2),
            xytext=(6, 6), textcoords="offset points",
            color="black", fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
            zorder=6,
        )
        ax.set(
            title=name, xlabel="Petal length (cm)", ylabel="Petal width (cm)",
            xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),
        )
        ax.figure.colorbar(field, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1],
                           label="Predicted probability")


# Task #2, slides 50–52 — binary decision plane
def _draw_observations_3d(ax, X, y, *, hollow_black=False):
    """在三维坐标轴上绘制实测花朵，并设置坐标范围和观察角度。
    X 的三列依次是萼片宽度、花瓣长度、花瓣宽度，单位为厘米。
    y 区分类别：1 画三角形，2 画正方形。hollow_black 为 True 时，
    两类标记都改为空心黑框，保留原来的形状。
    """
    for class_id in (1, 2):
        rows = X[y == class_id]
        color = POINT_COLORS[class_id]
        ax.scatter(
            *rows.T,s=28,
            marker="^" if class_id == 1 else "s",
            facecolors="none" if hollow_black else color,
            edgecolors="black" if hollow_black else color,
            linewidths=0.9,depthshade=False,
            label=f"Observed {SPECIES[class_id]}",
        )
    ax.set(
        xlabel="Sepal width (cm)", ylabel="Petal length (cm)",
        zlabel="Petal width (cm)",
        xlim=(X[:, 0].min(), X[:, 0].max()),
        ylim=(X[:, 1].min(), X[:, 1].max()),
        zlim=(X[:, 2].min(), X[:, 2].max()),
    )
    ax.view_init(elev=24, azim=-57)


def _draw_plane(ax, model, X):
    """用已拟合的二分类模型在 ax 上绘制概率为 0.5 的灰色决策平面。
    从模型读取系数和截距，在萼片宽度与花瓣长度的网格上解出花瓣宽度。
    X 提供三个轴的实测范围，超出花瓣宽度范围的网格点跳过不画。
    """
    w2, w3, w4 = model.coef_[0]
    bias = model.intercept_[0]
    x2, x3 = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 61),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 61),
    )
    x4 = -(w2 * x2 + w3 * x3 + bias) / w4
    visible = (x4 >= X[:, 2].min()) & (x4 <= X[:, 2].max())
    ax.plot_surface(x2, x3, np.where(visible, x4, np.nan),
                    color="slategray", alpha=0.35, linewidth=0)


def plot_boundary_3d(ax, model, X, y):
    """任务 2：叠加三维决策平面和两类实心实测点，添加标题与图例。
    model 使用原始厘米坐标拟合。X、y 分别是实测特征与真实类别。
    """
    _draw_plane(ax, model, X)
    _draw_observations_3d(ax, X, y)
    ax.set_title("Decision plane: P(virginica) = 0.5")
    ax.legend(loc="upper left")


# Task #3, slide 53 — probabilities in 3D
def _draw_probability_probes(ax, model, X, counts, size=11, alpha=0.72):
    """在三维网格上查询 virginica 的概率，并用颜色画出结果。
    X 提供三轴的取值范围，counts 指定每个轴取多少个网格值。
    size 和 alpha 分别控制探针点的大小和透明度。概率列按模型的
    classes_ 查找，散点与色条使用相同的 0 到 1 概率范围。
    """
    axes_values = [
        np.linspace(X[:, j].min(), X[:, j].max(), count)
        for j, count in enumerate(counts)
    ]
    grids = np.meshgrid(*axes_values, indexing="ij")
    probes = np.column_stack([grid.ravel() for grid in grids])
    virginica_col = list(model.classes_).index(2)
    q = model.predict_proba(probes)[:, virginica_col]
    points = ax.scatter(
        *probes.T, c=q, cmap="viridis", vmin=0, vmax=1,
        s=size, alpha=alpha, depthshade=False, linewidths=0,
    )
    scale = ScalarMappable(norm=points.norm, cmap=points.cmap)
    ax.figure.colorbar(
        scale, ax=ax, pad=0.12, shrink=0.67,
        ticks=[0, 0.25, 0.5, 0.75, 1], format="%.2f",label="P(virginica)",
    )


def plot_probability_3d(ax, model, X, y):
    """任务 3：在 ax 上画 1815 个概率探针，并叠加空心黑框实测点。
    model 用于预测探针的 virginica 概率。X 提供实测坐标和网格范围，y 决定每个实测点使用三角形还是正方形。
    """
    _draw_probability_probes(ax, model, X, counts=(11, 15, 11))
    _draw_observations_3d(ax, X, y, hollow_black=True)
    ax.set_title("Virginica probability at 3D probes")
    ax.legend(loc="upper left")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    """任务 4 的可选接口，用于按保存的模型状态绘制一帧学习动画。
    state 提供该帧的权重和偏置，grid 和 shape 描述预测网格，X、y 提供实测样本及类别。当前项目采用三维叠加扩展，此接口未实现。
    """
    raise NotImplementedError("Optional TODO: learning animation")
