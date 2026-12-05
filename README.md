# Iris 分类器可视化

本项目使用 Matplotlib 展示鸢尾花分类器的预测结果。二维实验用花瓣长度和花瓣宽度比较逻辑回归与随机森林，三维实验加入萼片宽度，展示逻辑回归的决策平面和 virginica 的预测概率。扩展实验固定萼片宽度和花瓣长度，观察花瓣宽度增加时预测类别在哪里切换。

## 运行方法

在包含 `main.py`、`tasks.py`、`extension.py` 和 `requirements.txt` 的仓库根目录执行：

```sh
python -m pip install -r requirements.txt
python -B main.py --completed
python -B extension.py
```

Iris 数据集随 scikit-learn 提供。第二条命令生成六张核心图，终端应显示 `Unfinished plotting calls: 0`。第三条命令生成任务四的图，并打印三个查询点的坐标和预测概率。七张 PNG 都保存在 `outputs/` 中。

## 实验结果

### 任务一：二维分类

从 Iris 的 150 个样本中按类别分层抽取 105 个训练样本和 45 个验证样本，随机种子为 42。两种模型使用相同的划分，输入由训练集拟合的标准化器转换，图中坐标仍用厘米。

| 模型 | 判对数 | 误分数 | 验证准确率 |
| --- | ---: | ---: | ---: |
| 逻辑回归 | 41 / 45 | 4 | 91.11% |
| 随机森林 | 43 / 45 | 2 | 95.56% |

逻辑回归的分类边界近似直线，随机森林的边界呈阶梯状。两种模型都正确识别了验证集中的 15 朵 setosa，误分出现在 versicolor 与 virginica 之间。

同一个探针 A 的花瓣长度为 5.0 cm、花瓣宽度为 1.2 cm。两个模型对它的预测如下：

| 模型 | setosa | versicolor | virginica | 预测类别 |
| --- | ---: | ---: | ---: | --- |
| 逻辑回归 | 0.013 | 0.847 | 0.140 | versicolor |
| 随机森林 | 0.000 | 0.380 | 0.620 | virginica |

### 任务二至四：三维决策平面与概率

三维逻辑回归用 100 个 versicolor 和 virginica 样本拟合，三个输入依次为萼片宽度、花瓣长度和花瓣宽度，单位都是厘米。任务二绘制 `P(virginica) = 0.5` 的决策平面，任务三用颜色展示 1,815 个探针的预测概率。

任务四将决策平面和概率探针叠加，并固定萼片宽度为 3.00 cm、花瓣长度为 5.00 cm。模型在花瓣宽度约 **1.5698 cm** 时给两类相同的概率。

| 花瓣宽度（cm） | P(virginica) | 概率较高的类别 |
| ---: | ---: | --- |
| 1.20 | 0.2888 | versicolor |
| 约 1.5698（临界值） | 0.5000 | 两类相同 |
| 1.90 | 0.6910 | virginica |

![左侧为三维决策平面和概率探针，右侧为固定两项特征时的预测概率曲线](outputs/task4_extension.png)

## 代码与图件

- [main.py](main.py) 加载数据、训练模型、计算验证准确率并生成任务一至三的图。
- [tasks.py](tasks.py) 实现二维分类区域、二维概率、三维决策平面和三维概率图。
- [extension.py](extension.py) 生成任务四的双面板图。

| 任务 | 输出 |
| --- | --- |
| 1 · 逻辑回归 | [决策区域](outputs/logistic_regions.png) · [类别概率](outputs/logistic_probabilities.png) |
| 1 · 随机森林 | [决策区域](outputs/forest_regions.png) · [类别概率](outputs/forest_probabilities.png) |
| 2 · 三维边界 | [决策平面](outputs/boundary_3d.png) |
| 3 · 三维概率 | [三维概率探针](outputs/probability_3d.png) |
| 4 · 扩展 | [决策平面与概率曲线](outputs/task4_extension.png) |
