# neural-network

从零实现一个三层神经网络，识别 MNIST 手写数字。只用 NumPy，没有 PyTorch、TensorFlow，也没有自动求导。

这是 DeconstruX 的第二个项目，结构参考 Tariq Rashid 的《Make Your Own Neural Network》：第一部分讲原理，第二部分动手实现，页面还借用了第三部分的手写输入与网络内部视角。附录 B 的树莓派硬件实战没有包含。

- 原书：[Make Your Own Neural Network](https://www.amazon.com/dp/1530826608)
- 项目页面：<https://deconstrux.github.io/neural-network/>
- 仓库不包含原书文件。

## 它做什么

- 输入：28 × 28 的灰度图，拉平成 784 个数，缩放到 0.01–1.0。
- 隐藏层：100 个 sigmoid 神经元。
- 输出层：10 个 sigmoid 神经元，对应数字 0–9。
- 损失：输出与目标向量的平方误差。
- 训练：随机梯度下降，误差沿权重反向传播。
- 预测：取输出最大的那一类。

默认配置在测试集上得到 **97.49%** 准确率，与书里报告的结果接近。

## 快速开始

需要 Python 3.12 和 NumPy。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 训练：8 个 epoch，学习率 0.2
python -m neuralnet.train --epochs 8 --lr 0.2

# 导出权重与样例，供页面使用
python -m neuralnet.export_viz

# 打开页面
python -m http.server 8792 --directory web
```

然后访问 <http://127.0.0.1:8792/>。

第一次训练会自动从镜像下载 MNIST 到 `data/`，约 11 MB。数据不随仓库分发。

常用参数：

```bash
python -m neuralnet.train --hidden 100 --lr 0.2 --epochs 8 --batch-size 1 --seed 1
```

`--batch-size 1` 与书里的在线更新一致；大于 1 时使用小批量平均梯度。模型和指标保存到 `runs/<name>/`。

## 代码结构

| 路径 | 内容 |
| --- | --- |
| `neuralnet/network.py` | 网络、sigmoid、前向、反向传播、训练、保存与加载 |
| `neuralnet/data.py` | 下载与解析 MNIST IDX 文件，像素缩放，one-hot 目标 |
| `neuralnet/train.py` | 训练循环、命令行参数、准确率评估 |
| `neuralnet/experiments.py` | 学习率与隐藏节点对照实验 |
| `neuralnet/export_viz.py` | 导出权重、样例、指标给页面 |
| `tests/test_network.py` | 12 个单元测试，含有限差分梯度检验 |
| `web/` | 逐组件讲解页面、手写板、训练曲线 |

矩阵方向与书里一致：`w1` 是 100 × 784，`w2` 是 10 × 100。

## 与书里的实现差异

- **完整反向传播**：书里的短代码在计算隐藏层误差时省略了输出层的 sigmoid 导数因子。这里用完整链式法则，并用有限差分逐参数验证。
- **权重初始化**：均匀分布在 ±1/√fan_in 之间，偏置初始化为 0。
- **小批量**：默认为 1，保持与书一致的在线更新；`train_batch` 支持任意批量。
- **可视化页面**：书里没有。页面用同一套权重在浏览器里做前向计算，支持选择样本、悬停查看隐藏神经元权重、手写输入。

## 结果

训练配置：784-100-10，学习率 0.2，8 个 epoch，批量 1，随机种子 1。

| 指标 | 数值 |
| --- | --- |
| 参数 | 79,510 |
| 测试准确率 | 97.49% |
| 训练准确率 | 98.86% |
| 测试损失 | 0.0226 |
| 训练时间 | 37.6 秒（Apple Silicon CPU） |

对照实验使用 20,000 张训练图、2 个 epoch，结果在页面上可视化：

| 学习率 | 0.03 | 0.05 | 0.1 | 0.2 | 0.4 |
| --- | --- | --- | --- | --- | --- |
| 测试准确率 | 90.81% | 91.76% | 92.78% | 93.93% | 94.71% |

| 隐藏节点 | 10 | 30 | 100 | 300 |
| --- | --- | --- | --- | --- |
| 测试准确率 | 89.91% | 93.03% | 93.93% | 94.20% |

## 测试

```bash
python -m unittest discover -s tests
```

测试覆盖 sigmoid 边界、手工前向、有限差分梯度、单步损失下降、批量梯度与单样本均值一致、XOR 收敛、模型保存加载、像素缩放和 one-hot 编码。

## 许可

MIT，见 [LICENSE](LICENSE)。
