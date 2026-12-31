![CIFAR-10 十类图像分类，赛后准确率 95.17%，本地验证准确率 94.64%](docs/cover.svg)

# CIFAR-10 图像分类

[预测文件](submissions/cifar10_ensemble.csv) · [评分记录](reports/kaggle.json) · [训练指南](TRAINING.md) · [验证报告](reports/validation.json) · [比赛](https://www.kaggle.com/competitions/cifar-10)

两个不同随机种子的 [CompactNet](fast_model.py) 各有 **326.5 万个参数**。每个模型用一张显卡训练 40 轮，推理时融合原图、翻转和平移后的分类分数。赛后准确率达到 **95.17%**，比原双分支模型提高 **4.05 个百分点**。

| 评估 | 准确率 | 模型权重 |
| --- | ---: | --- |
| 赛后 | **95.17%** | 双模型 `final.pt` |
| 验证 | **94.64%** | 双模型 `best.pt` |
| [旧版](TRAINING.md#原双分支模型与历史成绩) | 91.12% | 双分支模型 |

比赛已于 2014 年结束。本次提交的公开榜与私榜分数均为 `0.95170`，没有正式排名。[最终榜单](https://www.kaggle.com/competitions/cifar-10/leaderboard)中有一支队伍的分数更高，这个比较仅供参考。

## 离线核验

在仓库根目录执行第一条命令即可核对已评分的预测文件。后两条命令适用于你自己导出的 CSV。只需 Python 标准库，无需图片、显卡或 PyTorch。

```bash
# 核对归档文件与 Kaggle 评分记录
python verify_submission.py

# 只检查格式、连续编号和十类标签
python verify_submission.py runs/cifar10_ensemble.csv

# 额外要求文件与已评分版本逐字节一致
python verify_submission.py runs/cifar10_ensemble.csv --match-scored
```

[校验脚本](verify_submission.py)会检查从 1 到 300,000 的图像编号。格式检查允许预测值不同。严格模式对比 SHA-256，换行符变化也会导致校验失败。

## 哪些图片容易分错

![训练曲线及验证集混淆矩阵。5000 张图中 4732 张分类正确，猫与狗最容易混淆](reports/validation.png)

在 5,000 张验证图像的 268 个误判中，**37 张猫被判成狗，34 张狗被判成猫**，两者合计占全部错误的 26.5%。矩阵每行表示真实类别，每列表示预测类别，左图从第 5 轮开始。[完整混淆矩阵](reports/validation.json) · [逐轮指标](reports/history.csv)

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

选轮次和比较推理方式使用了同一份验证集。分数只用于比较本仓库配置，无法据此推算 Kaggle 排名。原双分支模型使用不同的划分，没有参与本表对照。

## 复现实验

在装好匹配版本的 PyTorch 和 Torchvision 后，按[数据准备说明](TRAINING.md#复现验证)放置 CIFAR-10 二进制批次或 Kaggle PNG。下列命令用其中 45,000 张训练、5,000 张验证。

```bash
python -m pip install -r requirements.txt
python train.py --data data --out runs/enhanced42 --seed 42
python train.py --data data --out runs/enhanced73 --seed 73
python predict.py --data data --validate --tta shift --checkpoints runs/enhanced42/best.pt runs/enhanced73/best.pt
```

要生成 Kaggle 测试集的 30 万条预测，请[用全部 50,000 张图片重新训练并导出](TRAINING.md#用-50000-张图重训并导出)。验证命令会拒绝使用全量训练权重。仓库不含训练图片和模型权重。

---

其他 Kaggle 项目 · [Ames 房价预测](https://github.com/DuanQiChao888/kaggle-house-price-forecast) · [MABe 行为识别](https://github.com/DuanQiChao888/MABe-Pose-Ensemble/blob/main/README.zh-CN.md)
