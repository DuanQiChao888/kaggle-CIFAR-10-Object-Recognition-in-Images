# Kaggle CIFAR-10 图像分类预测

本仓库当前提交的是一个用于 Kaggle CIFAR-10 图像分类竞赛的 PyTorch 训练与预测脚本。脚本会读取 CIFAR-10 竞赛数据，整理训练集与验证集，训练双分支 ResNet34 + Transformer 融合模型，并生成可提交到 Kaggle 的预测文件。

> 说明：准确率0.91120，排名17左右
> <img width="1932" height="553" alt="image" src="https://github.com/user-attachments/assets/eed43712-5e84-44d9-9f4e-8532445cd9ea" />


## 文件说明

- `cifar10_pred.py`：主脚本，包含数据检查、数据整理、模型定义、训练、验证、预测和提交文件生成流程。
- `cifar10_submission.csv`：已经生成的 Kaggle 提交文件，格式为 `id,label`。
- `.gitignore`：忽略本地数据集、Kaggle 凭据、缓存目录和模型权重文件，避免把大文件或敏感信息提交到 GitHub。

## 模型结构

脚本中的模型为 `DualEyeTransformerNet`，主要结构如下：

- 左右两个 `CifarResNet34Eye` 分支分别提取图像特征。
- 将左眼、右眼和融合特征投影为 token。
- 使用多头注意力生成抽象 token。
- 使用 Transformer Encoder 进行特征融合。
- 最后通过分类器输出 10 个 CIFAR-10 类别的预测结果。

## 环境依赖

建议使用 Python 3.10 或更新版本，并安装以下依赖：

```bash
pip install torch torchvision pandas d2l kagglehub
```

如果需要脚本自动下载 Kaggle CIFAR-10 竞赛数据，还需要：

- 已配置 Kaggle API token：`.kaggle/kaggle.json`
- 系统可用 `7z` 命令，用于解压 `train.7z` 和 `test.7z`

当前脚本默认要求至少 8 张 CUDA GPU。如果运行环境 GPU 数量不足，需要先修改 `cifar10_pred.py` 中的 `get_devices(max_gpus=8, required_gpus=8)` 配置。

## 数据准备

脚本会按以下顺序寻找完整的 Kaggle CIFAR-10 数据集：

1. 环境变量 `CIFAR10_DATA_DIR` 指向的目录
2. `../data/cifar-10`
3. `./data/cifar-10`
4. `./01_Data/03_Kaggle_CIFAR10`
5. `./cifar-10`

数据目录需要满足以下结构：

```text
cifar-10/
  trainLabels.csv
  train/
    1.png
    2.png
    ...
  test/
    1.png
    2.png
    ...
```

如果本地没有数据，但仓库根目录下存在 `.kaggle/kaggle.json`，脚本会尝试使用 `kagglehub` 自动下载并解压 Kaggle CIFAR-10 竞赛数据。

## 运行方式

完整训练、验证并生成提交文件：

```bash
python cifar10_pred.py
```

可通过环境变量调整训练轮数和验证策略：

```bash
NUM_EPOCHS=80 EARLY_STOPPING_PATIENCE=15 RUN_VALIDATION=1 python cifar10_pred.py
```

如果本地已经有训练好的 `cifar10_train_valid_model.pth`，可以只加载模型并预测：

```bash
PREDICT_ONLY=1 python cifar10_pred.py
```

## 输出文件

脚本运行后会生成：

- `cifar10_best_valid_model.pth`：验证集效果最好的模型权重。
- `cifar10_train_valid_model.pth`：使用训练集和验证集合并训练后的最终模型权重。
- `cifar10_submission.csv`：Kaggle 提交文件。

其中 `.pth` 模型文件通常超过 GitHub 普通仓库的单文件大小限制，因此本仓库没有提交模型权重。如果需要保存模型权重到 GitHub，建议额外配置 Git LFS。

## 注意事项

- 不要提交 `.kaggle/kaggle.json`，其中包含 Kaggle API 凭据。
- 不要直接提交完整 CIFAR-10 数据集，数据文件较大且可以通过 Kaggle 重新获取。
- `cifar10_submission.csv` 已包含当前脚本生成的预测结果，可以直接用于 Kaggle 提交。
