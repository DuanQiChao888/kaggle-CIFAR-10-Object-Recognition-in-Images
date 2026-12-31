<picture><img src="docs/cover.svg" width="100%" alt="CIFAR-10 图像分类"></picture>

<p align="center">
  <a href="https://www.kaggle.com/competitions/cifar-10"><picture><img src="docs/compass.svg" alt="" width="24" align="absmiddle"></picture> <strong>比赛</strong></a> &#160; &#160; <a href="TRAINING.md"><picture><img src="docs/book.svg" alt="" width="24" align="absmiddle"></picture> <strong>训练指南</strong></a> &#160; &#160; <a href="submissions/cifar10_ensemble.csv"><picture><img src="docs/chest.svg" alt="" width="24" align="absmiddle"></picture> <strong>预测文件</strong></a>
</p>

**CIFAR-10 图像分类**　单卡训练两组 CompactNet，融合原图、翻转和平移后的分类分数。

<a href="reports/kaggle.json" title="查看 Kaggle 评分记录"><picture><img src="docs/achievements.svg" width="100%" alt="赛后准确率 95.17%，本地验证准确率 94.64%"></picture></a>

[公开榜与私榜](reports/kaggle.json)得分相同，比[旧版双分支模型](TRAINING.md#原双分支模型与历史成绩)提高 **4.05 个百分点**。这次提交在比赛结束后完成，没有正式排名。

### 哪些类别最容易混淆？

![268 次误判中，猫被判成狗 37 次，狗被判成猫 34 次，其余 197 次](docs/errors.svg)

**一格代表一次误判，箭头从真实类别指向预测类别。** 验证集的 5,000 张图中有 4,732 张分类正确。余下 268 张里，猫和狗互相混淆了 **71 次，占全部错误的 26.5%**。

<details>
<summary><strong>查看训练曲线、混淆矩阵和推理对照</strong></summary>

![训练曲线与验证集混淆矩阵](reports/validation.png)

赛后提交的两个模型使用全部 50,000 张训练图片，准确率为 **95.17%**。上图来自单独的验证实验，准确率为 **94.64%**。左图从第 5 轮开始。右图每行表示真实类别，每列表示预测类别。[混淆矩阵数据](reports/validation.json) · [逐轮指标](reports/history.csv)

[CompactNet](fast_model.py) 每个模型有 326.5 万个参数，两组增强模型分别用种子 42 和 73 训练。训练集每个类别随机留出 500 张，其余共 45,000 张参与训练。划分种子固定为 2026，训练种子独立设置。所有模型训练 40 轮，每一行都使用按水平翻转验证准确率选出的同一组权重进行三种推理。表中数字是验证集准确率。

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

</details>

### 核验与复现

在仓库根目录运行[离线校验](verify_submission.py)，检查已评分的 30 万条预测。只需 Python 标准库。

```bash
python verify_submission.py
```

<details>
<summary><strong>检查自己的预测文件</strong></summary>

```bash
# 只检查格式、连续编号和十类标签
python verify_submission.py runs/cifar10_ensemble.csv

# 额外要求文件与已评分版本逐字节一致
python verify_submission.py runs/cifar10_ensemble.csv --match-scored
```

[校验脚本](verify_submission.py)会检查从 1 到 300,000 的图像编号。格式检查允许预测值不同。严格模式对比 SHA-256，换行符变化也会导致校验失败。

</details>

<details>
<summary><strong>复现分层验证或用全部图片训练</strong></summary>

在装好匹配版本的 PyTorch 和 Torchvision 后，按[数据准备说明](TRAINING.md#复现验证)放置 CIFAR-10 二进制批次或 Kaggle PNG。下列命令用其中 45,000 张训练、5,000 张验证。

```bash
python -m pip install -r requirements.txt
python train.py --data data --out runs/enhanced42 --seed 42
python train.py --data data --out runs/enhanced73 --seed 73
python predict.py --data data --validate --tta shift --checkpoints runs/enhanced42/best.pt runs/enhanced73/best.pt
```

要生成 Kaggle 测试集的 30 万条预测，请[用全部 50,000 张图片重新训练并导出](TRAINING.md#用-50000-张图重训并导出)。验证命令会拒绝使用全量训练权重。仓库不含训练图片和模型权重。


[最终榜单](https://www.kaggle.com/competitions/cifar-10/leaderboard)仅供历史对照。

</details>

---

其他 Kaggle 项目 · [Ames 房价预测](https://github.com/DuanQiChao888/kaggle-house-price-forecast) · [MABe 行为识别](https://github.com/DuanQiChao888/MABe-Pose-Ensemble/blob/main/README.zh-CN.md)
