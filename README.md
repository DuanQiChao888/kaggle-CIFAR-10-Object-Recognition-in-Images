# CIFAR-10 · 单卡训练与 Kaggle 图像分类

在 [Kaggle CIFAR-10](https://www.kaggle.com/competitions/cifar-10) 的十类图像上训练分类器。默认的 [CompactNet](fast_model.py) 有 **326.5 万个参数**，单张显卡即可训练。仓库也保留了原来的双分支 ResNet34 + Transformer 和历史提交。

**Kaggle 赛后提交准确率为 95.17%**，比旧模型的 91.12% 提高了 **4.05 个百分点**。Public Score 和 Private Score 均为 `0.95170`。

| 评估方式 | 结果 | 数据与模型 |
| --- | ---: | --- |
| Kaggle 赛后评分 | **95.17%** | 使用全量 50,000 张训练图重新训练两个模型，生成 [300,000 条预测](submissions/cifar10_ensemble.csv) |
| 本地分层验证 | **94.64%** | 每个模型使用 45,000 张训练图，融合后正确分类 4,732 / 5,000 张 |

比赛已于 2014 年结束，赛后提交不计入正式排名。[最终榜单](https://www.kaggle.com/competitions/cifar-10/leaderboard)的 231 支队伍中，只有一支队伍的得分高于本次成绩。第一名和第二名分别为 95.53% 和 94.74%。

[评分记录](reports/kaggle.json) 包含提交编号 `60674075`、历史榜单对照分数和文件校验值。

### 离线核对提交文件

在仓库根目录执行 `python verify_submission.py`。脚本只用 Python 标准库，依次核对 CSV 表头、从 1 到 300,000 的连续图像编号和十类标签，再将文件的 SHA-256 与评分记录比对。无需下载图片、安装 PyTorch 或使用 GPU。通过检查表示文件与当时获评的版本一致，准确率来自 Kaggle 的赛后评分。

![单卡训练曲线和验证集混淆矩阵](reports/validation.png)

## 训练和预测带来了多少变化

训练集每个类别随机留出 500 张，其余共 45,000 张参与训练。划分种子固定为 2026，训练种子独立设置。所有模型训练 40 轮，每一行都使用按水平翻转验证准确率选出的同一组权重进行三种推理。表中数字是验证集准确率。

| 训练配置 | 最佳轮次 | 原图 | 原图与翻转 | 再加平移 |
| --- | ---: | ---: | ---: | ---: |
| 基础训练，种子 42 | 39 | 92.72% | 93.34% | 93.48% |
| 增强训练，种子 42 | 38 | 93.34% | 94.16% | 94.20% |
| 增强训练，种子 73 | 38 | 93.32% | 94.12% | 94.10% |
| 两组增强模型平均 | 38 / 38 | 94.26% | 94.48% | **94.64%** |

- 基础训练和增强训练共用相同网络、批大小 512、随机裁剪、水平翻转及 AdamW 优化器。初始预热后，学习率从 0.003 按余弦衰减。入口卷积的白化滤波器由训练部分的 1,024 张图估计。
- 增强训练加入随机遮挡、0.15 标签平滑及参数指数移动平均。固定种子 42 且使用相同翻转推理时，准确率提高 **0.82 个百分点**，多识别出 41 张。
- 融合时对分类分数取平均。`--tta shift` 对原图及上下左右各平移 1 个像素的版本分别做翻转。原图组权重 1/2，四个平移组各占 1/8。相较双模型翻转，多识别出 8 张，前向计算量约为 5 倍。
- 268 个误判中，37 张猫被判为狗，34 张狗被判为猫。查看[完整混淆矩阵](reports/validation.json)或[逐轮记录](reports/history.csv)。图中的曲线从第 5 轮开始，矩阵每行是真实类别，每列是预测类别。

选轮次和比较推理方式使用了同一份验证集。分数只用于比较本仓库配置，无法据此推算 Kaggle 排名。原双分支模型使用不同的划分，没有参与本表对照。

## 复现验证

实测环境为 Python 3.10、PyTorch 2.11.0、Torchvision 0.26.0、CUDA 12.6 和一张 RTX 3090，使用 BF16 混合精度。默认将训练图像放入显存。全量训练时 PyTorch 分配显存峰值约 1.72 GiB，显卡驱动和其他进程另计。无 CUDA 时自动使用 CPU，也可指定 `--device cpu`。不同环境的结果可能略有差异。

在仓库根目录安装与设备匹配的 PyTorch 和 Torchvision，然后安装其余依赖。单元测试使用合成小样本，无需下载竞赛数据。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

训练数据有两种读取方式，任选一种。复现实测使用第一种。

1. 从 [CIFAR-10 官网](https://www.cs.toronto.edu/`kriz/cifar.html) 下载 binary version。将五个 `data_batch_*.bin` 放入 `data/cifar-10-batches-bin/`。训练和验证只读取这五个训练批次。5 万个标签已与 Kaggle 的 `trainLabels.csv` 逐行核对。
2. 从 [Kaggle 数据页](https://www.kaggle.com/competitions/cifar-10/data) 获取训练 PNG 和标签。解压为 `data/train/1.png` 至 `data/train/50000.png`，标签放在 `data/trainLabels.csv`。两个格式同时存在时优先使用二进制批次。

```bash
python train.py --data data --out runs/plain42 --recipe plain --seed 42
python train.py --data data --out runs/enhanced42 --seed 42
python train.py --data data --out runs/enhanced73 --seed 73
python predict.py --data data --validate --tta shift --checkpoints runs/enhanced42/best.pt runs/enhanced73/best.pt
```

每次训练需使用新的输出目录。`config.json` 保存训练配置和数据指纹，`history.jsonl` 记录各轮损失与指标。`--validate` 会检查数据内容、顺序及划分种子，并拒绝已用全量数据训练的权重。可改为 `--tta none` 或 `--tta flip`。如需从已发布的报告重绘图表，安装 Matplotlib 后执行 `python plot_results.py`。

## 用 50,000 张图重训并导出

将 Kaggle 的 `test.7z` 解压为 `data/test/1.png` 至 `data/test/300000.png`。可在 `data/` 放入 `sampleSubmission.csv` 以校验提交顺序。

```bash
python train.py --data data --out runs/full42 --seed 42 --full
python train.py --data data --out runs/full73 --seed 73 --full
python predict.py --data data --output runs/cifar10_ensemble.csv --tta shift --checkpoints runs/full42/final.pt runs/full73/final.pt
```

两个模型各从头训练 40 轮，保存最后一轮的平均权重。预测按数字 ID 读取，核对图像数量、尺寸、类别映射和行数。只有全部通过后才生成目标 CSV。原始图像和模型权重不随 Git 仓库分发。

## 原双分支模型与历史成绩

[cifar10_pred.py](cifar10_pred.py) 保留两个 ResNet34 分支和 Transformer 融合层，共 44,996,490 个参数。脚本默认使用单卡，支持 `--gpus 0` 切换为 CPU 和 `--gpus N` 指定卡数。训练需要 Kaggle 的 PNG 目录，使用旧权重预测只需要 `test/`。输出写入 `runs/dual/`。如需自动下载，可另装 kagglehub 和 7z 并显式使用 `--download`。

```bash
python cifar10_pred.py --data data
python cifar10_pred.py --data data --predict-only --checkpoint cifar10_train_valid_model.pth
```

旧版双分支模型的 Kaggle 最佳准确率为 **91.12%**，同样来自赛后提交。以下保留[原提交文件](cifar10_submission.csv)和历史截图。

![原双分支模型的历史 Kaggle 截图](https://github.com/user-attachments/assets/eed43712-5e84-44d9-9f4e-8532445cd9ea)
