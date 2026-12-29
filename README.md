# 基于 ReChorus 的 SelfGNN 复现与图噪声实验

机器学习理论课期末作业 · 序列推荐 · PyTorch

我们在 ReChorus 2.0 中复现 SelfGNN，用用户的历史交互预测下一件物品。实验围绕两个问题展开。加入分时图后，SelfGNN 在什么数据集上优于 GRU4Rec 和 SASRec？如果只有图中的连边受到干扰，自增强学习（SAL）还能改善排序吗？

[课程报告（PDF）](SelfGNN课程报告.pdf) · [目录结构](#目录结构) · [代码归属](#代码归属) · [模型实现](src/models/sequential/SelfGNN.py) · [CPU 主实验](results/selfgnn_rerun/summary.csv) · [配对消融](results/selfgnn_rerun/ablation_paired.csv) · [图噪声实验](results/selfgnn_noise/noise_summary.csv) · [运行步骤](#运行步骤)

## 目录结构

本组新增的 Python 代码共 **6 个文件**，包括 1 个模型、4 个实验脚本和 1 个测试文件。阅读代码时，建议先看 [SelfGNN.py](src/models/sequential/SelfGNN.py)，再看 [批量实验入口](scripts/run_selfgnn_experiments.py)。下图展开与课程作业有关的文件，省略其他框架模型和本地缓存。

```text
ReChorus/
├── README.md                            本组改写的项目说明
├── SelfGNN课程报告.pdf                  课程报告全文
├── LICENSE                              上游 MIT 许可证
├── .gitignore                           本组补充本地文件忽略规则
├── requirements.txt                     本组维护的实验依赖清单
├── assets/
│   └── selfgnn.png                      本组绘制的模型结构图
├── src/
│   ├── main.py                          原版训练与评测入口
│   ├── exp.py                           原版实验工具
│   ├── helpers/                         原版数据读取与训练组件
│   │   ├── SeqReader.py
│   │   └── BaseRunner.py
│   ├── models/
│   │   ├── BaseModel.py                 原版模型基类
│   │   └── sequential/
│   │       ├── SelfGNN.py               本组新增 · 核心模型
│   │       ├── GRU4Rec.py               原版基线
│   │       └── SASRec.py                原版基线
│   └── utils/                           原版工具函数和网络层
├── scripts/                             本组新增 · 实验流程
│   ├── prepare_selfgnn_data.py
│   ├── prepare_selfgnn_noise.py
│   ├── run_selfgnn_experiments.py
│   └── plot_selfgnn_results.py
├── tests/
│   └── test_selfgnn.py                  本组新增 · 单元测试
├── data/
│   ├── Grocery_and_Gourmet_Food/        上游提供的 train、dev、test 三份 CSV
│   └── selfgnn_prepared/                本地生成，不随仓库提交
└── results/                             本组实验产物
    ├── selfgnn_rerun/                   CPU 主实验与消融，对应报告 4.1
    ├── selfgnn_noise/                   MPS 图噪声实验，对应报告 4.2
    └── selfgnn/                         MPS 主实验，提供零噪声对照
```

## 代码归属

本项目基于 [ReChorus 2.0 的 c164ec4 版本](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5)。与该版本对照，`src/` 中原有的 72 个文件均保持不变，唯一新增的文件是 `src/models/sequential/SelfGNN.py`。

### 本组编写的代码

| 文件 | 本组完成的工作 |
| --- | --- |
| [SelfGNN.py](src/models/sequential/SelfGNN.py) | 参考 SelfGNN 论文及作者实现，用 PyTorch 实现分时图传播、时间段与实例级编码、候选打分和 SAL 损失，接入 ReChorus 的序列推荐接口。 |
| [prepare_selfgnn_data.py](scripts/prepare_selfgnn_data.py) | 读取 Amazon 已有划分，处理 MovieLens 原始评分，生成各模型共用的固定负例并记录数据校验值。 |
| [prepare_selfgnn_noise.py](scripts/prepare_selfgnn_noise.py) | 按时间窗构造三档嵌套随机边，排除已知交互，单独保存附加边，保留原有行为序列。 |
| [run_selfgnn_experiments.py](scripts/run_selfgnn_experiments.py) | 设置模型参数、随机种子和消融条件，调用原版训练入口，汇总测试指标并计算同种子差值。 |
| [plot_selfgnn_results.py](scripts/plot_selfgnn_results.py) | 从训练日志和指标表绘制验证曲线、模型对比图和图噪声实验图。 |
| [test_selfgnn.py](tests/test_selfgnn.py) | 验证构图边界、候选顺序与序列填充、SAL 梯度、权重保存和加载。 |

SelfGNN 的模型设计与 SAL 方法来自[原论文](https://doi.org/10.1145/3626772.3657716)。本组在复现之外设计了[仅扰动训练图的对照实验](#小组扩展实验)，在各档噪声下比较开启和关闭 SAL 的结果。

### 直接沿用的框架代码

| 上游文件 | 在本实验中的作用 |
| --- | --- |
| [main.py](src/main.py)、[BaseModel.py](src/models/BaseModel.py) | 框架负责加载模型。本组的 SelfGNN 继承其中的 `SequentialModel`，复用序列样本和批次接口。 |
| [SeqReader.py](src/helpers/SeqReader.py)、[BaseRunner.py](src/helpers/BaseRunner.py) | 框架组织用户历史并执行训练、验证、权重选择和指标计算。 |
| [GRU4Rec.py](src/models/sequential/GRU4Rec.py)、[SASRec.py](src/models/sequential/SASRec.py) | 两个对比模型直接使用上游实现，本组通过实验脚本设置参数。 |
| [utils/](src/utils/)、[其余框架源码](src/) | 沿用上游工具与其他模型。课程实验只调用上面列出的三个模型。 |

本组还改写了 README、[requirements.txt](requirements.txt) 和 [.gitignore](.gitignore)，新增了[结构图](assets/selfgnn.png)。提交版省略了部分上游文档、预处理笔记本及未使用的元数据。数据文件与实验结果单独列在目录树中，不计入上述 6 个代码文件。

## 主实验结果

下表对应报告第 4.1 节。两套数据、四种配置、三个随机种子共 **24 次 CPU 训练**。表中为测试集 NDCG@10 的均值 ± 样本标准差，数值越高，说明真实物品在前十名中的排序表现越好。

| 数据集 | GRU4Rec | SASRec | SelfGNN | SelfGNN 关闭 SAL |
| --- | ---: | ---: | ---: | ---: |
| Amazon Grocery | 0.1791 ± 0.0029 | 0.2479 ± 0.0020 | **0.2583 ± 0.0078** | 0.2556 ± 0.0046 |
| MovieLens-1M | 0.3096 ± 0.0028 | **0.4096 ± 0.0089** | 0.3802 ± 0.0029 | 0.3851 ± 0.0097 |

在 Amazon Grocery 上，SelfGNN 比 SASRec 高约 0.0105。在 MovieLens-1M 上，SASRec 排名第一。按相同种子配对，开启 SAL 后两个数据集的平均变化分别为 +0.0027 和 −0.0050。各组内不同种子的变化方向也有差别，三次运行不足以说明 SAL 有稳定收益。

[逐次结果](results/selfgnn_rerun/runs.csv)包含最佳轮次、耗时、验证和测试指标。[完整汇总](results/selfgnn_rerun/summary.csv)还列出 HR@10、HR@20 和 NDCG@20。表中差值使用舍入前的均值计算。

## 模型实现

![SelfGNN 先聚合各时间窗的交互，再编码用户历史并对候选打分。虚线为训练时的 SAL 分支，商品和分数仅作示意。](assets/selfgnn.png)

[SelfGNN.py](src/models/sequential/SelfGNN.py) 继承框架的 SequentialModel。以下各步对应报告第 2 节。

| 模块 | 实现入口 | 计算过程 |
| --- | --- | --- |
| 分时建图 | `_register_training_graph`、`_graph_states` | 将训练时间跨度等分成三个窗口，窗内去重，用户和物品双向聚合邻居信息。 |
| 时间段建模 | `_interval_encode` | 用 GRU 和多头自注意力编码各窗的短期向量，得到长期用户与物品表示。 |
| 实例级建模 | `_history_vectors`、`forward` | 将物品向量与位置嵌入相加，汇聚有效历史，再将长期偏好与近期历史相加，对候选做内积打分。 |
| SAL 与损失 | `_sample_sal_pairs`、`_sal_loss`、`loss` | 在同一窗口采样边对，用加权长期分差约束短期分差。关闭 SAL 时跳过采样，保留主任务。 |

时间段编码遵循论文的 GRU 描述，作者公开实现使用 LSTM。本项目使用框架的逐交互样本和固定候选评测，结果适合在本项目的统一设置下比较。

## 小组扩展实验

原论文通过替换序列中的物品考察噪声影响。我们设计了另一组对照实验，**固定用户历史、监督样本和评测候选，只向 Amazon 训练图添加随机边**。每档噪声下，完整模型与关闭 SAL 的模型使用同一张图和相同训练种子。新增边排除所有已知交互，小比例噪声边集合包含在大比例集合中。

| 新增边比例 | 新增边数 | SelfGNN | 关闭 SAL | 开启 SAL 后的变化 |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0 | 0.2639 | 0.2602 | +0.0037 |
| 5% | 6,094 | 0.2591 | 0.2570 | +0.0021 |
| 10% | 12,189 | 0.2575 | 0.2580 | −0.0005 |
| 20% | 24,378 | 0.2605 | 0.2623 | −0.0019 |

本表对应报告第 4.2 节，指标为三种子的平均测试 NDCG@10。**整张表使用 Apple MPS 结果**，零噪声对照取自[同期主实验](results/selfgnn/summary.csv)，其余三档共新增 18 次训练。SAL 的平均收益随噪声比例上升而减小。随机误连只模拟一种扰动，结论限于本次设置。

[噪声对比图](results/selfgnn_noise/noise_comparison.png) · [噪声边校验记录](results/selfgnn_noise/noise_audit.json) · [原 MPS 环境](results/selfgnn/environment.json)

## 运行步骤

以下命令均在仓库根目录执行。只查看报告数据可直接打开上面的 CSV，无需安装依赖。

### 1. 安装环境并测试

建议使用 Python 3.11 或 3.12。建立虚拟环境后，macOS 和 Linux 执行以下命令。Windows PowerShell 将第二行换成 `.\.venv\Scripts\Activate.ps1`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "torch>=2.2,<3"
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

[requirements.txt](requirements.txt) 列出除 PyTorch 外的实验依赖。Linux 和 Windows 如需 CPU 专用包，可在安装 torch 的命令末尾加 `--index-url https://download.pytorch.org/whl/cpu`。[四项测试](tests/test_selfgnn.py)无需下载数据，覆盖训练图边界、候选重排与填充、SAL 梯度和权重保存加载。

### 2. 准备数据

仓库保留了 [Amazon 原始划分](data/Grocery_and_Gourmet_Food/)。首次运行时，从 GroupLens 下载 [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) 的压缩包，无需解压。已有 ml-1m.zip 可跳过下载命令。

```bash
python -c "from urllib.request import urlretrieve; urlretrieve('https://files.grouplens.org/datasets/movielens/ml-1m.zip', 'ml-1m.zip')"
python scripts/prepare_selfgnn_data.py --movielens-zip ml-1m.zip
```

[预处理脚本](scripts/prepare_selfgnn_data.py)在 `data/selfgnn_prepared/` 下为每个数据集生成 train.csv、dev.csv 和 test.csv。已有这六个文件可跳过本步。可用生成的 data_audit.json 对照[原实验数据校验记录](results/selfgnn/data_audit.json)。

| 数据集参数 | 训练行数 | 验证行数 | 测试行数 | 划分方式 |
| --- | ---: | ---: | ---: | --- |
| `Grocery_and_Gourmet_Food` | 121,892 | 14,681 | 14,681 | 沿用框架的按用户划分，末次交互用于测试，倒数第二次用于验证。 |
| `ML_1MTOPK` | 568,731 | 2,589 | 2,877 | 保留评分至少为 4 的交互，进行 5-core 过滤，按时间跨度的 80% 和 90% 切分，仅评测训练中已出现的用户和物品。 |

每条评测样本含 1 个正例和 99 个固定负例，排除用户已知正反馈，所有模型共享候选。训练时每个正例动态采样 1 个负例。Amazon 按用户独立划分，不同用户的训练与评测时间可能重叠。

### 3. 先跑通一个模型

```bash
python scripts/run_selfgnn_experiments.py --datasets Grocery_and_Gourmet_Food --models SelfGNN --seeds 42 --epochs 1 --output local_runs/quick
```

运行结束后检查 `local_runs/quick/summary.csv`。这一步只训练一轮，用于验证流程，结果不参与报告统计。

### 4. 复跑主实验与消融

```bash
python scripts/run_selfgnn_experiments.py --output local_runs/main
python scripts/plot_selfgnn_results.py --main local_runs/main --main-only
```

默认使用 CPU，种子为 42、2024、2026。每次训练 5 轮，Adam 学习率为 0.001，批大小 1024，嵌入维度 32，历史长度上限 20。SelfGNN 使用一层图传播、双头注意力、0.2 的边丢弃率，每窗每批采样 32 个边对，SAL 权重为 0.1。按验证集 NDCG@10 选择最佳权重，汇总加载该权重后的测试结果。

| 本地输出 | 用途 |
| --- | --- |
| `local_runs/main/summary.csv` | 各配置的均值和样本标准差 |
| `local_runs/main/runs.csv` | 24 次训练的逐次结果 |
| `local_runs/main/ablation_paired.csv` | 同种子下完整模型减去关闭 SAL 的指标 |
| `local_runs/main/runs/<数据集>/<模型>/<种子>/` | 运行参数、训练日志、最佳权重和最终结果 |

### 5. 复跑图噪声实验

先完成第 4 步，绘图时需要同一设备上的零噪声对照。

```bash
python scripts/prepare_selfgnn_noise.py
python scripts/run_selfgnn_experiments.py --datasets Grocery_and_Gourmet_Food --models SelfGNN SelfGNN-noSAL --noise-sweep data/selfgnn_prepared/noise --output local_runs/noise
python scripts/plot_selfgnn_results.py --main local_runs/main --noise local_runs/noise
```

[噪声生成脚本](scripts/prepare_selfgnn_noise.py)生成三档附加边。[绘图脚本](scripts/plot_selfgnn_results.py)将零噪声对照与各档结果合并到 `local_runs/noise/noise_summary.csv`，并生成 noise_comparison.png。上述命令复跑的是 CPU 版本，可能与报告中的 MPS 数值不同。

### 复跑注意事项

- 保留命令中的 `--output`，将新结果与报告中的存档分开。省略该参数会写入 `results/selfgnn_rerun/`。
- 在同一路径用相同命令重启，脚本会跳过已保存结果和最佳权重的任务。更改模型参数或数据后，请指定新的输出目录。更新数据或更换环境后加 `--regenerate` 重建读取缓存。
- 仓库保留汇总表、逐次指标和校验记录。预处理数据、缓存、训练日志与权重由上述命令在本地生成。

## 来源与许可

- Liu、Xia、Huang，[SelfGNN: Self-Supervised Graph Neural Networks for Sequential Recommendation](https://doi.org/10.1145/3626772.3657716)，SIGIR 2024。[作者实现](https://github.com/HKUDS/SelfGNN/tree/daee5a33a09a521ca0f3721cf8731099f66b3f20)
- [ReChorus 2.0 上游版本](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5)，保留原项目 [MIT 许可证](LICENSE)。
- 基线论文见 [GRU4Rec](https://arxiv.org/abs/1511.06939) 和 [SASRec](https://arxiv.org/abs/1808.09781)。
