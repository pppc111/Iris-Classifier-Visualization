"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.cm import ScalarMappable  # 导入颜色映射对象，用于生成与散点颜色一致的概率色条。
from matplotlib.colors import ListedColormap  # 导入离散色图工具，为三个类别指定固定的背景颜色。

SPECIES = ("setosa", "versicolor", "virginica")  # 按类别编号 0、1、2 保存三种鸢尾花的名称。
POINT_COLORS = ("#2166ac", "#b35806", "#762a83")  # 依次指定三类实测样本的蓝色、棕色和紫色。
REGION_COLORS = ("#deebf7", "#fee8c8", "#efedf5")  # 为三类预测区域设置较浅的背景色，方便看清样本。

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):  # 任务 1A：接收坐标轴、二维网格、预测类别和实测数据，绘制分类区域
    """任务 1A：绘制二维预测区域，并在背景上叠加实测样本。
    xx、yy 是花瓣长宽的坐标网格，region 是每个网格位置的预测类别。
    X 是实测花瓣长宽，y 是真实类别。图直接画到传入的 ax 上。
    """
    ax.pcolormesh(  # 用网格色块绘制模型预测的二维分类区域
        xx, yy, region, shading="nearest", vmin=-0.5, vmax=2.5,  # 传入坐标和类别矩阵；按最近网格点着色，并将 0、1、2 对应到三段颜色。-0.5~2.5分三段
        cmap=ListedColormap(REGION_COLORS),  # 将预设的三种浅色组成离散色图
    )
    for class_id, name in enumerate(SPECIES):  # 依次取得每个物种的类别编号和名称
        rows = X[y == class_id]  # 利用布尔索引筛选当前类别的所有实测特征[长，宽]
        ax.scatter(  # 在当前坐标轴上叠加散点
            rows[:, 0], rows[:, 1], s=27, c=POINT_COLORS[class_id],  # 第0列长度为x、第1列宽度为y，设置点面积和该类别的颜色
            edgecolors="white", linewidths=0.45, label=name,  # 设置白色细边框，物种名作为图例标签
        )
    ax.set(  # 统一设置坐标轴的标签、范围或标题
        xlabel="Petal length (cm)", ylabel="Petal width (cm)",  # 标明横轴为花瓣长度、纵轴为花瓣宽度，单位均为厘米
        xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),  # 使用完整网格范围作为横纵轴范围，保证不同模型的视图一致
        title="Predicted regions and measured flowers",  # 设置标题，说明图中包含预测区域和实测花朵
    )
    ax.legend(title="Observed species", loc="upper left")  # 左上角图例(标题，位置)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):  # 任务 1B：为每个类别分别绘制二维预测概率图
    """任务 1B：为每个物种画一张二维概率图，并标出探针 A。
    probabilities 的最后一维按 class_names 的顺序存放类别概率。
    axes 中每个子图显示一个类别，所有色条使用相同的 0 到 1 范围。
    """
    levels = np.linspace(0.0, 1.0, 21)  # 在 0~1 等距生成 21 个等值线边界，形成 20 个填色区间
    for index, (ax, name) in enumerate(zip(axes, class_names)):  # zip将每个子图与物种名配对打包，并取得对应的概率列索引
        field = ax.contourf(  # 绘制填色等值线图，并保存结果供色条使用
            xx, yy, probabilities[..., index], levels=levels, cmap="viridis"  # 提取当前物种在整个网格上的概率，按统一分级和 viridis 色图填色
        )
        ax.scatter(  # 在当前坐标轴上叠加散点
            5.0, 1.2,  # 将探针 A 放在花瓣长 5.0 cm、宽 1.2 cm 的位置
            marker="D", s=45,  # 将探针标记设为菱形，点面积设为 45 平方磅
            facecolors="white", edgecolors="black",  # 使用白色填充和黑色边框
            zorder=5,  # 将探针标记放在较高绘制层级，避免被背景覆盖
        )
        ax.annotate(  # 为探针添加文字说明
            "A", xy=(5.0, 1.2),  # 在指定的花瓣坐标处标注字母 A
            xytext=(6, 6), textcoords="offset points",  # 将文字相对探针向右、向上各偏移 6 磅
            color="black", fontweight="bold",  # 使用黑色加粗文字
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5),  # 在文字后添加无边框白底，并留出少量内边距
            zorder=6,  # 让文字显示在探针和背景之上
        )
        ax.set(  # 统一设置坐标轴的标签、范围或标题
            title=name, xlabel="Petal length (cm)", ylabel="Petal width (cm)",  # 用物种名作为子图标题，并标明花瓣长宽及厘米单位
            xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),  # 使用完整网格范围作为横纵轴范围，保证不同模型的视图一致
        )
        ax.figure.colorbar(field, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1],  # 为当前概率图添加色条，统一显示 0 到 1 的五个刻度
                           label="Predicted probability")  # 将色条标签设为预测概率

# Task #2, slides 50–52 — binary decision plane
def _draw_observations_3d(ax, X, y, *, hollow_black=False):  # 定义三维实测点绘制工具；hollow_black 必须用关键字传入，默认绘制实心点
    """在三维坐标轴上绘制实测花朵，并设置坐标范围和观察角度。
    X 的三列依次是萼片宽度、花瓣长度、花瓣宽度，单位为厘米。
    y 区分类别：1 画三角形，2 画正方形。hollow_black 为 True 时，
    两类标记都改为空心黑框，保留原来的形状。
    """
    for class_id in (1, 2):  # 只遍历 versicolor（1）和 virginica（2）两类
        rows = X[y == class_id]  # 利用布尔索引筛选当前类别的所有实测特征
        color = POINT_COLORS[class_id]  # 取得当前类别对应的实测点颜色
        ax.scatter(  # 在当前坐标轴上叠加散点
            *rows.T,s=28,  # 将转置后的三列特征展开为三维坐标，并设置点面积     (n_samples,3)(花萼宽，花瓣长，花瓣宽)->(3,n_samples),即第0行：全部x，以此类推
            marker="^" if class_id == 1 else "s",  # 用三角形^表示 versicolor，用正方形s表示 virginica
            facecolors="none" if hollow_black else color,  # 空心模式不填充，否则使用类别颜色填充
            edgecolors="black" if hollow_black else color,  # 空心模式使用黑色边框，否则边框与类别颜色一致
            linewidths=0.9,depthshade=False,  # 设置边框线宽，并关闭三维深度阴影以保持颜色一致
            label=f"Observed {SPECIES[class_id]}",  # 生成包含当前物种名称的实测点图例标签
        )
    ax.set(  # 统一设置坐标轴的标签、范围或标题
        xlabel="Sepal width (cm)", ylabel="Petal length (cm)",  # 设置 x 轴为萼片宽度、y 轴为花瓣长度，单位均为厘米
        zlabel="Petal width (cm)",  # 设置 z 轴为花瓣宽度，单位为厘米
        xlim=(X[:, 0].min(), X[:, 0].max()),  # 将 x 轴范围设为实测萼片宽度的最小值到最大值
        ylim=(X[:, 1].min(), X[:, 1].max()),  # 将 y 轴范围设为实测花瓣长度的最小值到最大值
        zlim=(X[:, 2].min(), X[:, 2].max()),  # 将 z 轴范围设为实测花瓣宽度的最小值到最大值
    )
    ax.view_init(elev=24, azim=-57)  # 设置观察仰角为 24 度、方位角为 -57 度，统一三维视角


def _draw_plane(ax, model, X):  # 定义辅助函数，根据已拟合的逻辑回归模型绘制决策平面
    """用已拟合的二分类模型在 ax 上绘制概率为 0.5 的灰色决策平面。
    从模型读取系数和截距，在萼片宽度与花瓣长度的网格上解出花瓣宽度。
    X 提供三个轴的实测范围，超出花瓣宽度范围的网格点跳过不画。
    """
    # w2*x2 + w3*x3 + w4*x4 + b = 0,为 0.5 处
    w2, w3, w4 = model.coef_[0]  # 读取萼片宽度、花瓣长度和花瓣宽度对应的三个回归系数
    bias = model.intercept_[0]  # 读取二分类逻辑回归模型的截距
    x2, x3 = np.meshgrid(  # 在萼片宽度和花瓣长度两个方向上构造二维坐标网格
        np.linspace(X[:, 0].min(), X[:, 0].max(), 61),  # 在实测萼片宽度范围内等距取 61 个值，奇数好算对称
        np.linspace(X[:, 1].min(), X[:, 1].max(), 61),  # 在实测花瓣长度范围内等距取 61 个值
    )
    x4 = -(w2 * x2 + w3 * x3 + bias) / w4  # 由 w2*x2+w3*x3+w4*x4+bias=0 解出花瓣宽度；此时两类概率均为 0.5
    visible = (x4 >= X[:, 2].min()) & (x4 <= X[:, 2].max())  # 标记花瓣宽度处于实测范围内的平面网格点
    ax.plot_surface(x2, x3, np.where(visible, x4, np.nan),  # 绘制三维曲面；将超出显示范围的位置设为 NaN，使其不参与绘制
                    color="slategray", alpha=0.35, linewidth=0)  # 将平面设为半透明灰色，取消曲面网格线


def plot_boundary_3d(ax, model, X, y):  # 任务 2：组合决策平面与实测样本，形成三维分类边界图
    """任务 2：叠加三维决策平面和两类实心实测点，添加标题与图例。
    model 使用原始厘米坐标拟合。X、y 分别是实测特征与真实类别。
    """
    _draw_plane(ax, model, X)  # 根据模型系数绘制 P(virginica)=0.5 的决策平面
    _draw_observations_3d(ax, X, y)  # 叠加两类实心实测点，并统一三维坐标与观察角度
    ax.set_title("Decision plane: P(virginica) = 0.5")  # 标题说明灰色平面对应 virginica 概率为 0.5
    ax.legend(loc="upper left")  # 在左上角显示两类实测点的图例


# Task #3, slide 53 — probabilities in 3D
def _draw_probability_probes(ax, model, X, counts, size=11, alpha=0.72):  # 定义概率探针绘制工具，允许设置三轴采样数、点面积和透明度
    """在三维网格上查询 virginica 的概率，并用颜色画出结果。
    X 提供三轴的取值范围，counts 指定每个轴取多少个网格值。
    size 和 alpha 分别控制探针点的大小和透明度。概率列按模型的
    classes_ 查找，散点与色条使用相同的 0 到 1 概率范围。
    """
    axes_values = [  # 构造列表，保存三个特征轴各自的等距采样值
        np.linspace(X[:, j].min(), X[:, j].max(), count)  # 在第 j 个特征的实测范围内等距取 count 个值
        for j, count in enumerate(counts)  # 依次读取每个特征的列索引和所需采样数量
    ]
    grids = np.meshgrid(*axes_values, indexing="ij")  # 拆开列表，组合三轴采样值，按输入轴顺序生成三维坐标网格。grids[0]->花萼宽，以此类推
    probes = np.column_stack([grid.ravel() for grid in grids])  # 将三个网格分别展平并按列拼接，每一行表示一个三维探针(x2,x3,x4)
    virginica_col = list(model.classes_).index(2)  # 根据模型类别顺序查找 virginica（类别 2）对应的概率列->在 predict_proba 结果里是第几列
    q = model.predict_proba(probes)[:, virginica_col]  # 批量计算所有探针属于 virginica 的预测概率
    points = ax.scatter(  # 绘制三维概率散点，并保存散点对象以复用颜色映射
        *probes.T, c=q, cmap="viridis", vmin=0, vmax=1,  # 展开探针三维坐标，以概率着色，并固定颜色范围为 0 到 1
        s=size, alpha=alpha, depthshade=False, linewidths=0,  # 设置点面积、透明度；关闭深度阴影和边框
    )
    scale = ScalarMappable(norm=points.norm, cmap=points.cmap)  # 复用散点的归一化规则和色图，构造色条映射对象
    ax.figure.colorbar(  # 在当前三维子图旁添加概率色条
        scale, ax=ax, pad=0.12, shrink=0.67,  # 使用统一颜色映射，设置色条与图的间距及相对长度
        ticks=[0, 0.25, 0.5, 0.75, 1], format="%.2f",label="P(virginica)",  # 设置五个概率刻度，保留两位小数，并标明 virginica 概率
    )


def plot_probability_3d(ax, model, X, y):  # 任务 3：组合三维概率探针和实测点，展示概率的空间分布
    """任务 3：在 ax 上画 1815 个概率探针，并叠加空心黑框实测点。
    model 用于预测探针的 virginica 概率。X 提供实测坐标和网格范围，y 决定每个实测点使用三角形还是正方形。
    """
    _draw_probability_probes(ax, model, X, counts=(11, 15, 11))  # 沿三轴分别取 11、15、11 个值，共绘制 1815 个概率探针
    _draw_observations_3d(ax, X, y, hollow_black=True)  # 叠加空心黑框实测点，用形状区分类别，并设置坐标与视角
    ax.set_title("Virginica probability at 3D probes")  # 设置标题，说明颜色表示三维探针上的 virginica 概率
    ax.legend(loc="upper left")  # 在左上角显示两类实测点的图例


# Task #4, slides 54–57 — replay saved classifier states
def draw_frame(ax, state, grid, shape, X, y):  # 根据一个已保存的模型状态绘制学习动画的一帧。
    """绘制当前训练轮次的二维分类区域，返回本帧的绘图对象。

    state 是字典，包含 weights（2×3）、biases（3）、mean、scale 和 epoch。
    mean、scale 必须来自原训练集拟合的 StandardScaler。
    grid 是原始厘米坐标的 N×2 网格，shape 是二维网格形状。
    X、y 是原始厘米坐标的实测样本及其真实类别。
    """
    weights = np.asarray(state["weights"])  # 读取当前轮次的权重；两行对应特征，三列对应物种。
    biases = np.asarray(state["biases"])  # 读取三个物种各自的偏置。
    standardized = (grid - state["mean"]) / state["scale"]  # 使用训练集的均值和标准差转换网格，避免验证集信息泄漏。
    scores = standardized @ weights + biases  # 计算每个网格点的三个类别得分，@ 表示矩阵乘法。
    region = scores.argmax(axis=1).reshape(shape)  # 最大得分类别即 softmax 最大概率类别，还原为二维区域。
    xx = grid[:, 0].reshape(shape)  # 将原始花瓣长度坐标还原为二维网格。
    yy = grid[:, 1].reshape(shape)  # 将原始花瓣宽度坐标还原为二维网格。
    ax.clear()  # 清除上一帧内容，防止背景、散点和图例不断叠加。
    plot_regions(ax, xx, yy, region, X, y)  # 复用任务 1A 的绘图函数，保持颜色、单位和坐标范围一致。
    ax.set_title(f"Saved-state replay | Epoch {state['epoch']}")  # 在标题中显示当前保存状态对应的训练轮次。
    return tuple(ax.collections) + (ax.title,)  # 返回当前帧的区域、样本散点和标题对象，供动画接口使用。
