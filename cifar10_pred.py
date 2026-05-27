import collections
import math
import os
import shutil
import subprocess
import pandas as pd
import torch 
import torchvision
from torch import nn
from d2l import torch as d2l
from pathlib import Path


# 我们提供包含前1000个训练图像和5个随即测试图像的数据集的小规模样本
# cifar10_tiny是cifar10中每一个类把前面一千个训练图片拿出来，测试是每一个类挑五个图片
d2l.DATA_HUB['cifar10_tiny'] = (d2l.DATA_URL + 'kaggle_cifar10_tiny.zip',
                               '2068874e4b9a9f0fb07ebe0ad2b29754449ccacd')
demo = False
BASE_DIR = Path(__file__).resolve().parent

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
        return str(prepared_dir.resolve())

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
    return str(prepared_dir.resolve())

def get_local_data_dir():
    """优先使用完整 Kaggle CIFAR-10 竞赛数据集。"""
    candidates = [
        os.environ.get('CIFAR10_DATA_DIR'),
        BASE_DIR.parent / 'data' / 'cifar-10',
        BASE_DIR / 'data' / 'cifar-10',
        BASE_DIR / '01_Data' / '03_Kaggle_CIFAR10',
        BASE_DIR / 'cifar-10',
    ]
    for data_dir in candidates:
        if is_cifar10_kaggle_dir(data_dir):
            return str(Path(data_dir).expanduser().resolve())

    try:
        return download_and_prepare_kaggle_cifar10()
    except Exception as exc:
        download_error = exc

    checked_dirs = [str(data_dir) for data_dir in candidates if data_dir]
    raise FileNotFoundError(
        '未找到完整 Kaggle CIFAR-10 竞赛数据集。请把数据解压成如下结构：\n'
        '  cifar-10/trainLabels.csv\n'
        '  cifar-10/train/*.png\n'
        '  cifar-10/test/*.png\n'
        '然后放到上面任一检查目录，或设置环境变量 CIFAR10_DATA_DIR 指向该目录。\n'
        '也可以把Kaggle API token放到 .kaggle/kaggle.json 后重新运行，脚本会用kagglehub自动下载。\n'
        '已检查目录: ' + ', '.join(checked_dirs) + '\n'
        '自动下载失败原因: ' + repr(download_error)
    )

data_dir = d2l.download_extract('cifar10_tiny') if demo else get_local_data_dir()
print(f'当前使用数据集目录: {data_dir}, demo={demo}')

def get_devices(max_gpus=8, required_gpus=8):
    """强制使用GPU；如果检测不到足够GPU，直接报错。"""
    if not torch.cuda.is_available():
        raise RuntimeError(
            '当前环境没有检测到GPU，训练已停止。请先确认 nvidia-smi 可用，'
            '并且当前容器/运行环境已经启用GPU，例如 Docker 需要使用 --gpus all。'
        )
    available_gpus = torch.cuda.device_count()
    if available_gpus < required_gpus:
        raise RuntimeError(
            f'当前只检测到 {available_gpus} 张GPU，但脚本要求至少 {required_gpus} 张GPU。'
            '请检查 CUDA_VISIBLE_DEVICES、容器GPU权限或运行平台的GPU配置。'
        )
    num_gpus = min(max_gpus, available_gpus)
    return [torch.device(f'cuda:{i}') for i in range(num_gpus)]


devices = get_devices(max_gpus=8, required_gpus=8)
print(f'当前脚本启用多GPU训练，使用 {len(devices)} 张GPU: {devices}')


# 整理数据集
def read_csv_labels(fname):
    """读取 'fname' 来给标签字典返回一个文件名。"""
    with open(fname, 'r') as f:
        lines = f.readlines()[1:] # 一行一行读进来，每一行为列表中一个元素
    tokens = [l.rstrip().split(',') for l in lines] # 遍历列表每一个元素，切分
    return dict(((name, label) for name, label in tokens))

labels = read_csv_labels(os.path.join(data_dir,'trainLabels.csv'))
labels


# 将验证集从原始的训练集中拆分出来
# train文件夹下有所有train的图片，test文件夹下有所有test图片
# 把train文件夹下所有类的图片创建一个类名文件夹，然后搬到对应文件夹下
def copyfile(filename, target_dir):
    """将文件复制到目标目录"""
    os.makedirs(target_dir, exist_ok=True)
    shutil.copy(filename, target_dir)
    
def reorg_train_valid(data_dir, labels, valid_ratio):
    n = collections.Counter(labels.values()).most_common()[-1][1]
    n_valid_per_label = max(1,math.floor(n * valid_ratio))
    label_count = {}
    for train_file in sorted(os.listdir(os.path.join(data_dir,'train')), key=lambda x: int(x.split('.')[0])):
        label = labels[train_file.split('.')[0]]
        fname = os.path.join(data_dir,'train',train_file)
        copyfile(fname,os.path.join(data_dir,'train_valid_test','train_valid',label)) 
        if label not in label_count or label_count[label] < n_valid_per_label:                           
            copyfile(fname,os.path.join(data_dir,'train_valid_test','valid',label))
            label_count[label] = label_count.get(label,0) + 1
        else:
            copyfile(fname,os.path.join(data_dir,'train_valid_test','train',label))  
    return n_valid_per_label

# 在预测期间整理测试集，以方便读取
def reorg_test(data_dir):
    for test_file in sorted(os.listdir(os.path.join(data_dir,'test')), key=lambda x: int(x.split('.')[0])):
        copyfile(os.path.join(data_dir,'test',test_file),
                os.path.join(data_dir,'train_valid_test','test','unknown')) # unknown为 test文件夹里面的一个文件夹   
        


# 调用前面定义的函数，前面只是定义函数，这里是调用
def reorg_cifar10_data(data_dir,valid_ratio,force_reorg=False):
    reorg_dir = os.path.join(data_dir, 'train_valid_test')
    expected_dirs = [
        os.path.join(reorg_dir, 'train'),
        os.path.join(reorg_dir, 'valid'),
        os.path.join(reorg_dir, 'train_valid'),
    ]
    if not force_reorg and all(os.path.isdir(path) for path in expected_dirs):
        print(f'检测到已整理的数据目录，跳过重新复制: {reorg_dir}')
        return
    if os.path.exists(reorg_dir):
        shutil.rmtree(reorg_dir)
    labels = read_csv_labels(os.path.join(data_dir,'trainLabels.csv'))
    reorg_train_valid(data_dir,labels,valid_ratio)
    
per_gpu_batch_size = 32 if demo else 64
batch_size = per_gpu_batch_size * len(devices) if devices[0].type == 'cuda' else per_gpu_batch_size
valid_ratio = 0.1 # train 数据里面百分之九十用来训练，剩下百分之十用来验证  
force_reorg = False
reorg_cifar10_data(data_dir, valid_ratio, force_reorg)


# 图像增广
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

class DualViewDataset(torch.utils.data.Dataset):
    """为同一张图片生成左右眼两个视角。"""
    def __init__(self, dataset, left_transform, right_transform):
        self.dataset = dataset
        self.left_transform = left_transform
        self.right_transform = right_transform
        self.classes = dataset.classes
        self.samples = dataset.samples

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        if isinstance(sample, (tuple, list)):
            path, target = sample
        else:
            path, target = sample, 0
        img = self.dataset.loader(str(path))
        left_img = self.left_transform(img)
        right_img = self.right_transform(img)
        return (left_img, right_img), target


class FlatImageDataset(torch.utils.data.Dataset):
    """读取Kaggle测试集这种没有类别子目录的图片目录。"""
    def __init__(self, image_dir, transform=None):
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.classes = ['unknown']
        paths = sorted(
            self.image_dir.glob('*.png'),
            key=lambda path: int(path.stem),
        )
        self.samples = [(path, 0) for path in paths]
        self.loader = torchvision.datasets.folder.default_loader

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        img = self.loader(str(path))
        if self.transform is not None:
            img = self.transform(img)
        return img, target

# 读取由原始图像组成的数据集
train_base_ds, train_valid_base_ds = [
    torchvision.datasets.ImageFolder(
        os.path.join(data_dir,'train_valid_test',folder)) for folder in ['train','train_valid'] ]

valid_base_ds = torchvision.datasets.ImageFolder(
    os.path.join(data_dir,'train_valid_test','valid'))
test_base_ds = FlatImageDataset(os.path.join(data_dir, 'test'))

train_ds = DualViewDataset(train_base_ds, transform_train, transform_train)
train_valid_ds = DualViewDataset(train_valid_base_ds, transform_train, transform_train)
valid_ds = DualViewDataset(valid_base_ds, transform_test, transform_test)
test_ds = DualViewDataset(test_base_ds, transform_test, transform_test)


# 指定上面定义的所有图像增广操作
num_workers = min(8, os.cpu_count() or 0) if devices[0].type == 'cuda' else 0
pin_memory = devices[0].type == 'cuda'
train_iter, train_valid_iter = [
    torch.utils.data.DataLoader(dataset,batch_size,shuffle=True,drop_last=True,
                                num_workers=num_workers,pin_memory=pin_memory)
    for dataset in (train_ds, train_valid_ds) ]

valid_iter = torch.utils.data.DataLoader(valid_ds,batch_size,shuffle=False,drop_last=False,
                                         num_workers=num_workers,pin_memory=pin_memory)
test_iter = torch.utils.data.DataLoader(test_ds,batch_size,shuffle=False,drop_last=False,
                                        num_workers=num_workers,pin_memory=pin_memory)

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

loss = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.1)


def unwrap_net(net):
    return net.module if isinstance(net, nn.DataParallel) else net


def save_model_checkpoint(net, checkpoint_path, classes, **metadata):
    torch.save({
        'model_state_dict': unwrap_net(net).state_dict(),
        'classes': classes,
        **metadata,
    }, checkpoint_path)


# 训练函数
def to_device(data, device):
    if isinstance(data, (list, tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device)


def accuracy(y_hat, y):
    return (y_hat.argmax(dim=1) == y).type(torch.float32).sum().item()


def train_batch(net, features, labels, loss, trainer, device):
    features = to_device(features, device)
    labels = labels.to(device)
    trainer.zero_grad()
    y_hat = net(features)
    l = loss(y_hat, labels)
    l.mean().backward()
    trainer.step()
    return l.sum().item(), accuracy(y_hat, labels)


def evaluate_accuracy(net, data_iter, device):
    net.eval()
    metric = d2l.Accumulator(2)
    with torch.no_grad():
        for features, labels in data_iter:
            features = to_device(features, device)
            labels = labels.to(device)
            y_hat = net(features)
            metric.add(accuracy(y_hat, labels), labels.numel())
    return metric[0] / metric[1]


def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices,
          checkpoint_path=None, checkpoint_classes=None,
          early_stopping_patience=None):
    net = net.to(devices[0])
    if devices[0].type == 'cuda' and len(devices) > 1:
        net = nn.DataParallel(net, device_ids=[device.index for device in devices])
    trainer = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(trainer, T_max=num_epochs)
    timer = d2l.Timer()
    best_valid_acc, best_epoch, stale_epochs = -1.0, None, 0
    total_examples, epochs_run = 0, 0
    last_train_loss, last_train_acc, last_valid_acc = None, None, None
    for epoch in range(num_epochs):
        net.train()
        metric = d2l.Accumulator(3)
        for i,(features,labels) in enumerate(train_iter):
            timer.start()
            l, acc = train_batch(net,features,labels,loss,trainer,devices[0])
            metric.add(l,acc,labels.shape[0])
            total_examples += labels.shape[0]
            timer.stop()
        epochs_run = epoch + 1
        last_train_loss = metric[0] / metric[2]
        last_train_acc = metric[1] / metric[2]
        log = (f'epoch {epochs_run:03d}/{num_epochs}: '
               f'train loss {last_train_loss:.3f}, '
               f'train acc {last_train_acc:.3f}')
        if valid_iter is not None:
            last_valid_acc = evaluate_accuracy(net,valid_iter,devices[0])
            improved = last_valid_acc > best_valid_acc + 1e-4
            if improved:
                best_valid_acc = last_valid_acc
                best_epoch = epochs_run
                stale_epochs = 0
                if checkpoint_path is not None:
                    save_model_checkpoint(
                        net, checkpoint_path, checkpoint_classes,
                        epoch=epochs_run,
                        best_valid_acc=best_valid_acc,
                        num_epochs=num_epochs,
                    )
            else:
                stale_epochs += 1
            log += (f', valid acc {last_valid_acc:.3f}, '
                    f'best valid acc {best_valid_acc:.3f} @ epoch {best_epoch}')
        print(log, flush=True)
        scheduler.step()
        if (valid_iter is not None and early_stopping_patience is not None
                and stale_epochs >= early_stopping_patience):
            print(f'early stop: valid acc 连续 {early_stopping_patience} 个 epoch 未提升',
                  flush=True)
            break
    measures = (f'train loss {last_train_loss:.3f},'
                f'train acc {last_train_acc:.3f}')
    if valid_iter is not None:
        measures += f', valid acc {last_valid_acc:.3f}, best valid acc {best_valid_acc:.3f} @ epoch {best_epoch}'
    examples_per_sec = total_examples / timer.sum() if timer.sum() > 0 else 0
    print(measures + f'\n{examples_per_sec:.1f}'
          f' examples/sec on {str(devices)}')
    info = {
        'epochs_run': epochs_run,
        'best_epoch': best_epoch,
        'best_valid_acc': best_valid_acc if best_epoch is not None else None,
    }
    return net, info
    

# 训练和验证模型
num_epochs = int(os.environ.get('NUM_EPOCHS', 20 if demo else 80))
early_stopping_patience = int(os.environ.get('EARLY_STOPPING_PATIENCE', 5 if demo else 15))
lr, wd = 3e-4, 1e-4
run_validation = os.environ.get('RUN_VALIDATION', '1') == '1'
predict_only = os.environ.get('PREDICT_ONLY', '0') == '1'
checkpoint_path = 'cifar10_train_valid_model.pth'
best_valid_checkpoint_path = 'cifar10_best_valid_model.pth'
final_num_epochs = num_epochs
best_valid_acc = None

print(
    f'训练配置: num_epochs={num_epochs}, '
    f'early_stopping_patience={early_stopping_patience}, '
    f'run_validation={run_validation}, predict_only={predict_only}'
)

if predict_only:
    print('PREDICT_ONLY=1: 跳过训练和验证，直接加载 checkpoint 预测')
elif run_validation:
    net = get_net()
    net, valid_info = train(
        net, train_iter, valid_iter, num_epochs, lr, wd, devices,
        checkpoint_path=best_valid_checkpoint_path,
        checkpoint_classes=train_valid_ds.classes,
        early_stopping_patience=early_stopping_patience,
    )
    if valid_info['best_epoch'] is not None:
        final_num_epochs = valid_info['best_epoch']
        best_valid_acc = valid_info['best_valid_acc']
        print(
            f'验证集最佳结果: valid acc {best_valid_acc:.3f} '
            f'@ epoch {final_num_epochs}'
        )
    del net
    if devices[0].type == 'cuda':
        torch.cuda.empty_cache()
else:
    print('跳过验证阶段；如需开启验证请设置 RUN_VALIDATION=1')

# 对测试集进行分类并提交结果
net, preds = get_net(), []
if predict_only:
    checkpoint = torch.load(checkpoint_path, map_location=devices[0])
    net.load_state_dict(checkpoint['model_state_dict'])
    net = net.to(devices[0])
    if devices[0].type == 'cuda' and len(devices) > 1:
        net = nn.DataParallel(net, device_ids=[device.index for device in devices])
    print(f'已从 {checkpoint_path} 加载模型，直接预测测试集')
else:
    print(f'最终 train+valid 训练使用 {final_num_epochs} 个 epoch')
    net, final_info = train(net, train_valid_iter, None, final_num_epochs, lr, wd, devices)
    save_model_checkpoint(
        net, checkpoint_path, train_valid_ds.classes,
        num_epochs=final_num_epochs,
        validation_best_epoch=final_num_epochs if run_validation else None,
        validation_best_acc=best_valid_acc,
    )
    print(f'模型已保存到 {checkpoint_path}')
net.eval()
for X, _ in test_iter:
    with torch.no_grad():
        X = to_device(X, devices[0])
        y_hat = net(X)
        preds.extend(y_hat.argmax(dim=1).type(torch.int32).cpu().numpy())
test_ids = [int(Path(path).stem) for path, _ in test_ds.samples]
if len(preds) != len(test_ids):
    raise RuntimeError(f'预测数量 {len(preds)} 与测试图片数量 {len(test_ids)} 不一致')
df = pd.DataFrame({'id':test_ids,'label':preds})
df['label'] = df['label'].apply(lambda x: train_valid_ds.classes[x])
df = df.sort_values('id')
df.to_csv('cifar10_submission.csv',index=False)
