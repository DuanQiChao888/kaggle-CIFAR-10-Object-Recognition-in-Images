# CIFAR-10 训练与推理指南

[返回项目](README.md) · [数据读取](cifar_data.py) · [训练脚本](train.py) · [预测脚本](predict.py) · [验证报告](reports/validation.json)

## 复现验证

实测环境为 Python 3.10、PyTorch 2.11.0、Torchvision 0.26.0、CUDA 12.6 和一张 RTX 3090，使用 BF16 混合精度。默认将训练图像放入显存。全量训练时 PyTorch 分配显存峰值约 1.72 GiB，显卡驱动和其他进程另计。无 CUDA 时自动使用 CPU，也可指定 `--device cpu`。不同环境的结果可能略有差异。

在仓库根目录安装与设备匹配的 PyTorch 和 Torchvision，然后安装其余依赖。单元测试使用合成小样本，无需下载竞赛数据。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

训练数据有两种读取方式，任选一种。复现实测使用第一种。

1. 从 [CIFAR-10 官网](https://www.cs.toronto.edu/~kriz/cifar.html) 下载 binary version。将五个 `data_batch_*.bin` 放入 `data/cifar-10-batches-bin/`。训练和验证只读取这五个训练批次。5 万个标签已与 Kaggle 的 `trainLabels.csv` 逐行核对。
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
python verify_submission.py runs/cifar10_ensemble.csv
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
