"""Original dual-eye CIFAR-10 baseline for Kaggle PNGs.

Load a previous run with --predict-only --checkpoint cifar10_train_valid_model.pth.
Imports have no training, download or directory preparation side effects.
"""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision

BASE_DIR = Path(__file__).resolve().parent
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog",
           "frog", "horse", "ship", "truck")
FINAL_MODEL = "cifar10_train_valid_model.pth"
VALID_MODEL = "cifar10_best_valid_model.pth"


def is_cifar10_kaggle_dir(data_dir):
    """检查目录是否满足当前脚本需要的Kaggle CIFAR10格式。"""
    if data_dir is None:
        return False
    data_dir = Path(data_dir).expanduser()
    train_dir = data_dir / 'train'
    test_dir = data_dir / 'test'
    return (
        (data_dir / 'trainLabels.csv').exists()
        and train_dir.is_dir()
        and test_dir.is_dir()
        and sum(1 for _ in train_dir.glob('*.png')) == 50000
        and sum(1 for _ in test_dir.glob('*.png')) == 300000
    )


def extract_archive(archive_path, output_dir):
    """使用7z解压Kaggle提供的train.7z/test.7z。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ['7z', 'x', str(archive_path), f'-o{output_dir}', '-y'],
        check=True,
    )


def download_and_prepare_kaggle_cifar10():
    """用kagglehub下载完整竞赛数据，并整理成脚本需要的目录结构。"""
    prepared_dir = BASE_DIR / 'data' / 'cifar-10'
    raw_dir = BASE_DIR / 'data' / 'cifar-10-raw'
    if is_cifar10_kaggle_dir(prepared_dir):
        return prepared_dir.resolve()

    os.environ.setdefault('KAGGLEHUB_CACHE', str(BASE_DIR / '.cache' / 'kagglehub'))
    project_kaggle_dir = BASE_DIR / '.kaggle'
    if (project_kaggle_dir / 'kaggle.json').exists():
        os.environ.setdefault('KAGGLE_CONFIG_DIR', str(project_kaggle_dir))

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            '缺少kagglehub，请先运行: python -m pip install --user kagglehub'
        ) from exc

    raw_dir.mkdir(parents=True, exist_ok=True)
    download_path = Path(
        kagglehub.competition_download('cifar-10', output_dir=str(raw_dir))
    )
    source_dir = download_path if download_path.is_dir() else raw_dir

    labels_path = source_dir / 'trainLabels.csv'
    train_archive = source_dir / 'train.7z'
    test_archive = source_dir / 'test.7z'
    missing_files = [
        str(path) for path in [labels_path, train_archive, test_archive]
        if not path.exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            'kagglehub已下载，但没有找到完整CIFAR-10竞赛文件: '
            + ', '.join(missing_files)
        )

    prepared_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(labels_path, prepared_dir / 'trainLabels.csv')
    extract_archive(train_archive, prepared_dir)
    extract_archive(test_archive, prepared_dir)

    if not is_cifar10_kaggle_dir(prepared_dir):
        raise FileNotFoundError(
            '数据已下载但解压后的目录结构不正确，请检查: '
            + str(prepared_dir)
        )
    return prepared_dir.resolve()


def data_root(args):
    if args.download:
        return download_and_prepare_kaggle_cifar10()
    candidates = [args.data] if args.data else [
        BASE_DIR.parent / "data/cifar-10", BASE_DIR / "data/cifar-10",
        BASE_DIR / "01_Data/03_Kaggle_CIFAR10", BASE_DIR / "cifar-10",
    ]
    for root in candidates:
        root = root.expanduser()
        if (root / "test").is_dir() and (args.predict_only or (
                (root / "trainLabels.csv").is_file() and (root / "train").is_dir())):
            return root
    raise FileNotFoundError("Set CIFAR10_DATA_DIR or --data to the Kaggle PNG root, "
                            "or use --download to prepare data/cifar-10.")


def training_split(root):
    """Preserve the original validation set, even if the CSV is out of order."""
    with (root / "trainLabels.csv").open(encoding="utf-8-sig", newline="") as f:
        samples = sorted((int(row["id"]), CLASSES.index(row["label"]))
                         for row in csv.DictReader(f))
    if len(samples) != 50000 or any(i != n for n, (i, _) in enumerate(samples, 1)):
        raise ValueError("Expected each train ID from 1 to 50000 exactly once")
    counts = [0] * len(CLASSES)
    train, valid = [], []
    for idx, label in samples:
        counts[label] += 1
        subset = valid if counts[label] <= 500 else train
        subset.append((idx, label))
    if counts != [5000] * len(CLASSES):
        raise ValueError("Expected 5000 samples of each class")
    return train, valid


# The legacy weights depend on these specific normalization constants.
transform_train = torchvision.transforms.Compose([
    torchvision.transforms.Resize(40),
    torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    torchvision.transforms.RandomResizedCrop(32,scale=(0.64,1.0),ratio=(1.0,1.0)),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.4914,0.4822,0.4465],
                                   [0.2023,0.1994,0.2010]),
    torchvision.transforms.RandomErasing(p=0.25, scale=(0.02, 0.16), ratio=(0.3, 3.3)) ])

transform_test = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.4914,0.4822,0.4465],
                                    [0.2023,0.1994,0.2010]) ])


class KagglePNGs(Dataset):
    """Select files by numeric ID, ignoring stale train_valid_test copies."""
    def __init__(self, folder, samples=None, augment=False):
        self.folder = folder
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return 300000 if self.samples is None else len(self.samples)

    def __getitem__(self, index):
        # For test images, return the submission ID in place of the label.
        idx, target = (index + 1, index + 1) if self.samples is None else self.samples[index]
        path = self.folder / f"{idx}.png"
        with Image.open(path) as image:
            if image.size != (32, 32):
                raise ValueError(f"Expected a 32x32 image: {path}")
            image = image.convert("RGB")
        if self.augment:
            return (transform_train(image), transform_train(image)), target
        # The model sends a single unaugmented tensor to both eyes.
        return transform_test(image), target


# 模型：双眼 ResNet34 + Transformer 脑
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = nn.Identity()

    def forward(self, X):
        Y = self.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        Y = Y + self.shortcut(X)
        return self.relu(Y)


class CifarResNet34Eye(nn.Module):
    """适配 32x32 CIFAR 图像的 ResNet34 特征提取器。"""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True))
        self.layer1 = self._make_layer(64, 64, 3, stride=1)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)
        self.layer4 = self._make_layer(256, 512, 3, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = [ResidualBlock(in_channels, out_channels, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, X):
        X = self.stem(X)
        X = self.layer1(X)
        X = self.layer2(X)
        X = self.layer3(X)
        X = self.layer4(X)
        return torch.flatten(self.pool(X), 1)


class DualEyeTransformerNet(nn.Module):
    def __init__(self, num_classes=10, embed_dim=256, num_heads=8,
                 brain_layers=2, num_abstract_tokens=10, dropout=0.1):
        super().__init__()
        self.left_eye = CifarResNet34Eye()
        self.right_eye = CifarResNet34Eye()
        self.left_proj = nn.Linear(512, embed_dim)
        self.right_proj = nn.Linear(512, embed_dim)
        self.fusion_proj = nn.Sequential(
            nn.Linear(1024, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout))
        self.abstract_queries = nn.Parameter(
            torch.randn(num_abstract_tokens, embed_dim) * 0.02)
        self.abstract_attention = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(
            torch.randn(1, 2 + num_abstract_tokens, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.brain = nn.TransformerEncoder(encoder_layer, num_layers=brain_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes))

    def forward(self, X):
        if isinstance(X, (list, tuple)):
            left_x, right_x = X
        else:
            left_x, right_x = X, X
        left_feat = self.left_eye(left_x)
        right_feat = self.right_eye(right_x)
        fused_feat = torch.cat((left_feat, right_feat), dim=1)

        left_token = self.left_proj(left_feat)
        right_token = self.right_proj(right_feat)
        fused_token = self.fusion_proj(fused_feat)
        memory = torch.stack((left_token, right_token, fused_token), dim=1)

        queries = self.abstract_queries.unsqueeze(0).expand(left_x.shape[0], -1, -1)
        abstract_tokens, _ = self.abstract_attention(
            query=queries, key=memory, value=memory, need_weights=False)
        cls_token = self.cls_token.expand(abstract_tokens.shape[0], -1, -1)
        tokens = torch.cat((cls_token, fused_token.unsqueeze(1), abstract_tokens), dim=1)
        tokens = tokens + self.pos_embed[:, :tokens.shape[1], :]
        brain_out = self.brain(tokens)
        return self.classifier(self.norm(brain_out[:, 0]))


def get_net():
    num_classes = 10
    net = DualEyeTransformerNet(num_classes=num_classes)
    return net


def unwrap_net(net):
    return net.module if isinstance(net, nn.DataParallel) else net


def save_model_checkpoint(net, checkpoint_path, classes, **metadata):
    torch.save({
        'model_state_dict': unwrap_net(net).state_dict(),
        'classes': classes,
        **metadata,
    }, checkpoint_path)


def load_checkpoint(net, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint.get("classes", CLASSES)) != CLASSES:
        raise ValueError("Checkpoint class order does not match the CIFAR-10 baseline")
    net.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)


def build_model(args, checkpoint=None):
    net = get_net()
    if checkpoint is not None:
        load_checkpoint(net, checkpoint)
        print(f"Loaded {checkpoint}", flush=True)
    net.to(args.device)
    if args.gpus > 1:
        net = nn.DataParallel(net, device_ids=list(range(args.gpus)))
    return net


@torch.inference_mode()
def evaluate(net, loader, device):
    net.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        pred = net(images.to(device, non_blocking=True)).argmax(1)
        correct += (pred == labels.to(device, non_blocking=True)).sum()
    return correct.item() / len(loader.dataset)


def train(net, loader, valid, epochs, args):
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_epoch, best_acc = 0, -1.0
    for epoch in range(1, epochs + 1):
        net.train()
        total_loss = torch.zeros((), device=args.device)
        correct = torch.zeros((), dtype=torch.long, device=args.device)
        seen = 0
        for views, labels in loader:
            views = tuple(x.to(args.device, non_blocking=True) for x in views)
            labels = labels.to(args.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = net(views)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            seen += labels.numel()
            total_loss += loss.detach() * labels.numel()
            correct += (logits.detach().argmax(1) == labels).sum()
        schedule.step()
        log = (f"epoch {epoch}/{epochs} loss={total_loss.item()/seen:.4f} "
               f"train_acc={correct.item()/seen:.4f}")
        if valid is not None:
            acc = evaluate(net, valid, args.device)
            if acc > best_acc + 1e-4:
                best_epoch, best_acc = epoch, acc
                save_model_checkpoint(net, args.out / VALID_MODEL, list(CLASSES),
                                      epoch=epoch, best_valid_acc=acc, num_epochs=epochs)
            log += f" valid_acc={acc:.4f} best={best_acc:.4f} @ {best_epoch}"
        print(log, flush=True)
        if valid is not None and epoch - best_epoch >= args.patience:
            break
    return best_epoch, best_acc


@torch.inference_mode()
def predict(net, loader, device, path):
    net.eval()
    tmp = path.with_suffix(".csv.tmp")
    count = 0
    try:
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("id", "label"))
            for images, ids in loader:
                predictions = net(images.to(device, non_blocking=True)).argmax(1).tolist()
                for idx, label in zip(ids.tolist(), predictions, strict=True):
                    count += 1
                    if count != idx:
                        raise ValueError(f"Unexpected test ID {idx}, expected {count}")
                    writer.writerow((idx, CLASSES[label]))
        if count != 300000:
            raise ValueError(f"Expected 300000 test predictions, got {count}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved {count} predictions to {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, default=os.getenv("CIFAR10_DATA_DIR"))
    source.add_argument("--download", action="store_true", help="Use kagglehub and 7z")
    parser.add_argument("--out", type=Path, default=Path("runs/dual"))
    parser.add_argument("--epochs", type=int, default=os.getenv("NUM_EPOCHS", "80"))
    parser.add_argument("--patience", type=int, default=os.getenv("EARLY_STOPPING_PATIENCE", "15"))
    parser.add_argument("--validation", action=argparse.BooleanOptionalAction,
                        default=os.getenv("RUN_VALIDATION", "1") == "1")
    parser.add_argument("--predict-only", action="store_true",
                        default=os.getenv("PREDICT_ONLY", "0") == "1")
    parser.add_argument("--checkpoint", type=Path, help="Existing weights for --predict-only")
    parser.add_argument("--gpus", type=int, default=int(torch.cuda.is_available()),
                        help="Number of visible CUDA devices to use (0 for CPU)")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-size", type=int, help="Total batch size (default 64 per device)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not 0 <= args.gpus <= torch.cuda.device_count():
        parser.error("Invalid GPU count. Use --gpus 0 to run on CPU.")
    args.device = torch.device("cuda:0" if args.gpus else "cpu")
    if args.workers is None:
        args.workers = min(8, os.cpu_count() or 0) if args.gpus else 0
    if args.batch_size is None:
        args.batch_size = 64 * max(args.gpus, 1)
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.workers < 0:
        parser.error("epochs, patience and batch size must be positive and workers nonnegative")
    if args.checkpoint and not args.predict_only:
        parser.error("--checkpoint requires --predict-only")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = data_root(args)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    options = dict(batch_size=args.batch_size, num_workers=args.workers,
                   pin_memory=bool(args.gpus), persistent_workers=args.workers > 0)
    print(f"data={root} device={args.device} gpus={args.gpus} batch_size={args.batch_size}")
    if args.predict_only:
        checkpoint = args.checkpoint or args.out / FINAL_MODEL
        if args.checkpoint is None and not checkpoint.exists() and Path(FINAL_MODEL).is_file():
            checkpoint = Path(FINAL_MODEL)
        net = build_model(args, checkpoint)
    else:
        train_set, valid_set = training_split(root)
        epochs, best_acc = args.epochs, None
        if args.validation:
            train_loader = DataLoader(KagglePNGs(root / "train", train_set, True),
                                      shuffle=True, **options)
            valid_loader = DataLoader(KagglePNGs(root / "train", valid_set), **options)
            epochs, best_acc = train(build_model(args), train_loader, valid_loader, epochs, args)
            del train_loader, valid_loader
        print(f"Retraining from scratch on all 50000 images for {epochs} epochs")
        net = build_model(args)
        full_loader = DataLoader(KagglePNGs(root / "train", train_set + valid_set, True),
                                 shuffle=True, **options)
        train(net, full_loader, None, epochs, args)
        del full_loader
        save_model_checkpoint(net, args.out / FINAL_MODEL, list(CLASSES), num_epochs=epochs,
                              validation_best_epoch=epochs if args.validation else None,
                              validation_best_acc=best_acc)
    test_loader = DataLoader(KagglePNGs(root / "test"), **options)
    predict(net, test_loader, args.device, args.out / "cifar10_submission.csv")


if __name__ == "__main__":
    main()
